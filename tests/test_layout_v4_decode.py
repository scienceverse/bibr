"""PP-DocLayoutV4 postprocessing in numpy: quads, reading-order decode, reference parity.

The reference is ``PPDocLayoutV4ImageProcessor.post_process_object_detection``
as released in transformers 5.26.0. The recorded fixture below pins bibr's port
to it on installs without the torch extra (the locked transformers predates
PP-DocLayoutV4); the live comparison runs whenever the installed transformers
has the released processor.

Regenerate the fixture with transformers 5.26 or later::

    python tests/test_layout_v4_decode.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bibr.exceptions import ConfigurationError
from bibr.layout_base import _check_label_map
from bibr.layout_onnx import decode_detections_v4, decode_reading_order, quad_corners
from bibr.layout_utils import _CORRECT_ID2LABEL

FIXTURE = Path(__file__).parent / "fixtures" / "layout" / "pp_doclayout_v4_reference_decode.json"
SEEDS = range(16)


def v4_case(seed: int):
    """Deterministic raw V4 outputs (legacy ``RandomState``: stable across numpy versions).

    Covers one-box pages, single-label and 25-label heads, sparse and dense
    successor graphs (dense ones are full of cycles), exact Borda ties and the
    three thresholds bibr and the reference use.
    """
    rng = np.random.RandomState(seed)
    batch = 1 + seed % 2
    queries = (1, 2, 6, 12, 24, 30)[seed % 6]
    classes = 25 if seed % 3 else 4
    logits = rng.normal(0, 2.5, size=(batch, queries, classes)).astype(np.float32)
    boxes = rng.uniform(0.2, 0.8, size=(batch, queries, 10)).astype(np.float32)
    relative = rng.normal(0, 3, size=(batch, queries, queries)).astype(np.float32)
    relative = ((relative - relative.transpose(0, 2, 1)) / 2).astype(np.float32)
    if seed % 4 == 0:
        relative = np.round(relative)
    density = (0.05, 0.15, 0.5)[seed % 3]
    positive = rng.uniform(size=(batch, queries, queries)) < density
    successor = np.where(
        positive,
        rng.uniform(0.1, 5, size=(batch, queries, queries)),
        -rng.uniform(0.1, 5, size=(batch, queries, queries)),
    ).astype(np.float32)
    diagonal = np.arange(queries)
    successor[:, diagonal, diagonal] = -1e4
    sizes = [(int(rng.randint(500, 3000)), int(rng.randint(400, 2500))) for _ in range(batch)]
    threshold = (0.3, 0.5, 0.05)[seed % 3]
    return logits, boxes, relative, successor, sizes, threshold


def _as_record(result: dict) -> dict:
    return {
        "labels": [int(v) for v in result["labels"]],
        "order_seq": [int(v) for v in result["order_seq"]],
        "scores": [round(float(v), 6) for v in result["scores"]],
        "boxes": [[round(float(v), 2) for v in box] for box in result["boxes"]],
    }


# -- reading order ------------------------------------------------------------


def _no_edges(n: int) -> np.ndarray:
    return np.full((n, n), -3.0, dtype=np.float32)


def test_successor_chain_sets_the_order():
    successor = _no_edges(4)
    for i, j in ((2, 0), (0, 3), (3, 1)):
        successor[i, j] = 2.0
    ranks = decode_reading_order(np.zeros((4, 4), np.float32), successor)
    assert ranks.tolist() == [1, 3, 0, 2]


def test_a_cycle_loses_its_weakest_edge():
    successor = _no_edges(3)
    successor[0, 1], successor[1, 2], successor[2, 0] = 3.0, 2.0, 0.5
    ranks = decode_reading_order(np.zeros((3, 3), np.float32), successor)
    assert ranks.tolist() == [0, 1, 2]
    successor[1, 2] = 0.1  # now 1 -> 2 is the weakest: 2, 0, 1
    assert decode_reading_order(np.zeros((3, 3), np.float32), successor).tolist() == [1, 2, 0]


def test_overlapping_cycles_lose_the_weakest_edge_of_the_first_cycle_only():
    """PaddleX's rule, not the weakest edge of the whole strongly connected component.

    0 -> 1 -> 0 is the first cycle the search meets, and it loses 1 -> 0 (2.0).
    That also opens 0 -> 2 -> 1 -> 0, so 2 -> 1 (1.0) survives and 2 is read
    before 1. Dropping the weakest edge of the component {0, 1, 2} would take
    2 -> 1 as well and leave 1 and 2 to the index tie-break.
    """
    successor = _no_edges(3)
    successor[0, 1], successor[0, 2], successor[1, 0], successor[2, 1] = 3.0, 4.0, 2.0, 1.0
    ranks = decode_reading_order(np.zeros((3, 3), np.float32), successor)
    assert ranks.tolist() == [0, 2, 1]


def test_a_long_successor_chain_does_not_hit_the_recursion_limit():
    n = 2000
    successor = _no_edges(n)
    successor[np.arange(n - 1), np.arange(1, n)] = 2.0
    successor[n - 1, 0] = 0.5  # closes the chain into one cycle; the weakest edge goes
    assert decode_reading_order(np.zeros((n, n), np.float32), successor).tolist() == list(range(n))


def test_components_follow_their_mean_relative_vote():
    """Two unlinked chains: the one the relative head reads first comes first."""
    successor = _no_edges(4)
    successor[0, 1] = successor[2, 3] = 2.0
    relative = np.zeros((4, 4), np.float32)
    for early in (2, 3):
        for late in (0, 1):
            relative[early, late], relative[late, early] = 5.0, -5.0
    assert decode_reading_order(relative, successor).tolist() == [2, 3, 0, 1]


def test_borda_ties_go_to_the_smaller_index():
    successor = _no_edges(3)
    successor[0, 2] = successor[1, 2] = 2.0  # 0 and 1 both precede 2
    assert decode_reading_order(np.zeros((3, 3), np.float32), successor).tolist() == [0, 1, 2]
    relative = np.zeros((3, 3), np.float32)
    relative[1, 0], relative[0, 1] = 2.0, -2.0  # 1 reads before 0
    assert decode_reading_order(relative, successor).tolist() == [1, 0, 2]


def test_nan_relative_scores_do_not_fail_the_page():
    """fp16 overflow can turn the relative head into NaN; the reference raises there."""
    successor = _no_edges(3)
    successor[0, 2] = successor[1, 2] = 2.0
    relative = np.full((3, 3), np.nan, dtype=np.float32)
    assert decode_reading_order(relative, successor).tolist() == [0, 1, 2]


def test_trivial_pages():
    assert decode_reading_order(np.zeros((0, 0), np.float32), np.zeros((0, 0))).tolist() == []
    assert decode_reading_order(np.zeros((1, 1), np.float32), np.zeros((1, 1))).tolist() == [0]


# -- quads and the decode -----------------------------------------------------


def test_quad_corners_are_center_plus_shifted_offsets():
    quad = np.array([0.5, 0.5, 0.4, 0.4, 0.6, 0.45, 0.6, 0.6, 0.4, 0.55], dtype=np.float32)
    corners = quad_corners(quad[None])[0]
    np.testing.assert_allclose(
        corners, [[0.4, 0.4], [0.6, 0.45], [0.6, 0.6], [0.4, 0.55]], atol=1e-6
    )
    with pytest.raises(ValueError, match="10 coordinates"):
        quad_corners(np.zeros((1, 4), np.float32))


def test_boxes_enclose_the_quad_and_a_repeated_query_keeps_one_rank():
    # Three queries, so the flat top-k (k = queries) has room for query 0
    # under two labels plus query 1; query 2 stays below the threshold.
    logits = np.full((1, 3, 3), -9.0, dtype=np.float32)
    logits[0, 0, 0] = logits[0, 0, 2] = 3.0
    logits[0, 1, 1] = 2.0
    boxes = np.full((1, 3, 10), 0.5, dtype=np.float32)
    boxes[0, 0] = [0.5, 0.5, 0.4, 0.4, 0.6, 0.45, 0.6, 0.6, 0.4, 0.55]
    boxes[0, 1] = [0.3, 0.8, 0.45, 0.45, 0.55, 0.45, 0.55, 0.55, 0.45, 0.55]
    successor = _no_edges(3)
    successor[1, 0] = 4.0  # query 1 directly precedes query 0
    (result,) = decode_detections_v4(
        logits, boxes, np.zeros((1, 3, 3), np.float32), successor[None], [(1000, 500)], 0.5
    )
    assert result["order_seq"].tolist() == [0, 1, 1]
    assert result["labels"].tolist()[0] == 1
    assert sorted(result["labels"].tolist()[1:]) == [0, 2]
    np.testing.assert_allclose(result["boxes"][0], [125, 750, 175, 850], atol=1e-3)
    np.testing.assert_allclose(result["boxes"][1], [200, 400, 300, 600], atol=1e-3)
    np.testing.assert_allclose(result["boxes"][1], result["boxes"][2])
    assert result["polygon_points"].shape == (3, 4, 2)


def test_nothing_above_threshold_is_an_empty_page():
    logits = np.full((1, 3, 2), -9.0, dtype=np.float32)
    (result,) = decode_detections_v4(
        logits,
        np.full((1, 3, 10), 0.5, np.float32),
        np.zeros((1, 3, 3), np.float32),
        np.zeros((1, 3, 3), np.float32),
        [(100, 100)],
        0.3,
    )
    assert all(len(v) == 0 for v in result.values())
    assert result["boxes"].shape == (0, 4)


@pytest.mark.parametrize("seed", SEEDS)
def test_decode_matches_the_recorded_reference(seed):
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"][str(seed)]
    logits, boxes, relative, successor, sizes, threshold = v4_case(seed)
    ours = decode_detections_v4(logits, boxes, relative, successor, sizes, threshold)
    assert len(ours) == len(expected)
    for got, want in zip(ours, expected, strict=True):
        assert got["order_seq"].tolist() == want["order_seq"]
        assert got["labels"].tolist() == want["labels"]
        np.testing.assert_allclose(got["scores"], want["scores"], atol=2e-6)
        np.testing.assert_allclose(
            got["boxes"].reshape(-1, 4), want["boxes"] or np.zeros((0, 4)), atol=0.01
        )


def test_decode_matches_the_live_reference():
    """Same comparison against the installed processor, when there is one."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    proc_cls = getattr(transformers, "PPDocLayoutV4ImageProcessor", None)
    if proc_cls is None or not hasattr(proc_cls, "_find_cycle"):
        # Before 5.26 the processor broke cycles by strongly connected component.
        pytest.skip("transformers without the released PPDocLayoutV4 processor")
    from tests import onnx_fixtures as fx

    proc = proc_cls()
    for seed in range(40):
        logits, boxes, relative, successor, sizes, threshold = v4_case(seed)
        reference = proc.post_process_object_detection(
            fx.fake_hf_v4_outputs(logits, boxes, relative, successor),
            threshold=threshold,
            target_sizes=sizes,
        )
        ours = decode_detections_v4(logits, boxes, relative, successor, sizes, threshold)
        for ref, got in zip(reference, ours, strict=True):
            np.testing.assert_array_equal(got["order_seq"], ref["order_seq"].numpy())
            np.testing.assert_array_equal(got["labels"], ref["labels"].numpy())
            np.testing.assert_allclose(got["scores"], ref["scores"].numpy(), atol=1e-6)
            np.testing.assert_allclose(got["boxes"], ref["boxes"].numpy(), atol=1e-3)
            np.testing.assert_allclose(
                got["polygon_points"], ref["polygon_points"].numpy(), atol=1e-3
            )


# -- label map ------------------------------------------------------------------


def test_label_map_check_accepts_bibrs_labels_and_refuses_others():
    _check_label_map(None, "a V3 bundle")
    _check_label_map({str(k): v for k, v in _CORRECT_ID2LABEL.items()}, "a V4 manifest")
    swapped = dict(_CORRECT_ID2LABEL)
    swapped[18], swapped[19] = swapped[19], swapped[18]
    with pytest.raises(ConfigurationError, match=r"ids \[18, 19\]"):
        _check_label_map(swapped, "a reordered checkpoint")
    with pytest.raises(ConfigurationError):
        _check_label_map({**_CORRECT_ID2LABEL, 25: "stamp"}, "an extended checkpoint")


def _record() -> None:
    """Rewrite the fixture from the installed transformers' V4 processor."""
    import transformers

    from tests import onnx_fixtures as fx

    proc = transformers.PPDocLayoutV4ImageProcessor()
    cases = {}
    for seed in SEEDS:
        logits, boxes, relative, successor, sizes, threshold = v4_case(seed)
        reference = proc.post_process_object_detection(
            fx.fake_hf_v4_outputs(logits, boxes, relative, successor),
            threshold=threshold,
            target_sizes=sizes,
        )
        cases[str(seed)] = [
            _as_record({k: v.numpy() for k, v in result.items()}) for result in reference
        ]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference": "PPDocLayoutV4ImageProcessor.post_process_object_detection from "
        f"transformers {transformers.__version__}",
        "inputs": "tests/test_layout_v4_decode.py::v4_case(seed)",
        "cases": cases,
    }
    FIXTURE.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")


if __name__ == "__main__":
    _record()


# ---------------------------------------------------------------------------
# Rescue of uncovered low-scoring text (PP-DocLayoutV4)
# ---------------------------------------------------------------------------

_ABSTRACT, _IMAGE, _TEXT = 0, 14, 22


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def _quad(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    """V4 box parameters of an axis-aligned rectangle (normalised page units)."""
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return [cx, cy, *[v for x, y in corners for v in (x - cx + 0.5, y - cy + 0.5)]]


def _rescue_page(rows: dict[int, tuple[dict[int, float], tuple[float, float, float, float]]]):
    """One page of 10 queries; ``rows`` maps a query to its label scores and box."""
    queries = 10
    logits = np.full((1, queries, 25), -9.0, dtype=np.float32)
    boxes = np.tile(np.asarray(_quad(0.0, 0.0, 0.01, 0.01), np.float32), (1, queries, 1))
    for query, (label_scores, box) in rows.items():
        for label, p in label_scores.items():
            logits[0, query, label] = _logit(p)
        boxes[0, query] = _quad(*box)
    return logits, boxes, np.zeros((1, queries, queries), np.float32), _no_edges(queries)[None]


def _decode_rescue(rows, rescue_threshold=0.15):
    logits, boxes, relative, successor = _rescue_page(rows)
    (result,) = decode_detections_v4(
        logits,
        boxes,
        relative,
        successor,
        [(1000, 1000)],
        0.3,
        rescue_threshold=rescue_threshold,
        id2label=_CORRECT_ID2LABEL,
    )
    return result


def test_an_uncovered_low_scoring_paragraph_is_rescued_as_abstract():
    # The opening paragraph of a structured abstract, as V4 scored it on a
    # Psychological Medicine paper: text 0.24, abstract 0.15, nothing else on it.
    result = _decode_rescue(
        {
            0: ({_ABSTRACT: 0.95}, (0.1, 0.4, 0.9, 0.7)),
            1: ({_TEXT: 0.24, _ABSTRACT: 0.16}, (0.1, 0.2, 0.9, 0.35)),
        }
    )

    assert sorted(result["labels"].tolist()) == [_ABSTRACT, _ABSTRACT]
    assert result["rescued"].tolist().count(True) == 1
    rescued = int(np.flatnonzero(result["rescued"])[0])
    np.testing.assert_allclose(result["boxes"][rescued], [100, 200, 900, 350], atol=1e-3)
    assert result["scores"][rescued] == pytest.approx(0.16, abs=1e-4)


def test_a_low_scoring_paragraph_keeps_its_best_text_label_without_an_abstract_score():
    result = _decode_rescue(
        {
            0: ({_TEXT: 0.95}, (0.1, 0.4, 0.9, 0.7)),
            1: ({_TEXT: 0.18, _ABSTRACT: 0.11}, (0.1, 0.2, 0.9, 0.35)),
        }
    )

    assert result["rescued"].tolist().count(True) == 1
    assert result["labels"][result["rescued"]].tolist() == [_TEXT]


@pytest.mark.parametrize(
    "rows",
    [
        # Below the rescue threshold.
        {1: ({_TEXT: 0.12}, (0.1, 0.2, 0.9, 0.35))},
        # Not a text-like label.
        {1: ({_IMAGE: 0.25}, (0.1, 0.2, 0.9, 0.35))},
        # A duplicate of a kept box: most of it lies inside one.
        {1: ({_TEXT: 0.25}, (0.15, 0.45, 0.85, 0.65))},
        # A small box over part of a kept one is not new text either.
        {1: ({_TEXT: 0.25}, (0.1, 0.65, 0.9, 0.8))},
    ],
)
def test_low_scoring_rows_that_are_not_uncovered_text_stay_out(rows):
    rows = {0: ({_TEXT: 0.95}, (0.1, 0.4, 0.9, 0.7)), **rows}

    result = _decode_rescue(rows)

    assert not result["rescued"].any()
    assert result["labels"].tolist() == [_TEXT]


def test_two_low_scoring_boxes_on_the_same_text_give_one_region():
    result = _decode_rescue(
        {
            0: ({_TEXT: 0.95}, (0.1, 0.6, 0.9, 0.9)),
            1: ({_TEXT: 0.25}, (0.1, 0.2, 0.9, 0.35)),
            2: ({_TEXT: 0.2}, (0.1, 0.21, 0.9, 0.36)),
        }
    )

    assert result["rescued"].tolist().count(True) == 1
    assert result["scores"][result["rescued"]][0] == pytest.approx(0.25, abs=1e-4)


def test_no_rescue_without_a_threshold_or_at_the_detection_threshold():
    rows = {
        0: ({_TEXT: 0.95}, (0.1, 0.4, 0.9, 0.7)),
        1: ({_TEXT: 0.24}, (0.1, 0.2, 0.9, 0.35)),
    }

    for rescue_threshold in (None, 0.3):
        result = _decode_rescue(rows, rescue_threshold=rescue_threshold)
        assert result["labels"].tolist() == [_TEXT]
        assert not result["rescued"].any()


def test_postprocess_keeps_a_rescued_row_below_the_threshold():
    from tests.test_layout_utils import _bare_detector

    det = _bare_detector()
    result = {
        "scores": np.array([0.95, 0.16, 0.2]),
        "labels": np.array([_ABSTRACT, _ABSTRACT, _TEXT]),
        "boxes": np.array(
            [[100, 400, 900, 700], [100, 200, 900, 350], [100, 750, 900, 800]], dtype=float
        ),
        "order_seq": np.array([1, 0, 2]),
        "rescued": np.array([False, True, False]),
    }

    regions = det._postprocess(result, 1000, 1000)

    assert [(r["label"], r["bbox_2d"][1]) for r in regions] == [
        ("abstract", 200),
        ("abstract", 400),
    ]

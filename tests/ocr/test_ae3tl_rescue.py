"""Tests for Phase 2.2 AE3-TL table rescue, strengthened gate, row suppression, superscripts, and rotated classes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from bibr.config import GlobalSettings
from bibr.ocr.table_tsr import (
    TableObject,
    _page_objects_at,
    decode_table_objects,
    reason_to_keep_text_layer,
)
from bibr.ocr.text_layer import TextLayerRead, _fill_region, _PageText, _read_page
from bibr.ocr.text_layer_quality import PageGateResult
from bibr.pipeline.ocr_specialists import run_table_specialist
from bibr.processing_warnings import ProcessingWarning, WarningCode


def _objs(dets: list[tuple[int, float, tuple[float, float, float, float]]]) -> list[TableObject]:
    return [TableObject(cls, score, *box) for cls, score, box in dets]


def _glyphs(word: str, x: float, y: float, *, w: float = 6.0, h: float = 10.0):
    return [(ch, (x + w * k, y, x + w * (k + 1) - 1.0, y + h)) for k, ch in enumerate(word)]


def _make_page_with_table_chars(
    chars: list[tuple[str, tuple[float, float, float, float]]],
) -> _PageText:
    return _PageText(
        index=0,
        crop_box=(0.0, 0.0, 612.0, 792.0),
        rotation=0,
        char_count=len(chars) + 200,
        invisible=False,
        records=[],
        chars=chars,
        lines=[],
    )


def _paper(*pages, warnings=(), ok_pages=None):
    return SimpleNamespace(
        path=Path("paper.pdf"),
        layout_results=[list(regions) for regions in pages],
        page_images=[Image.new("RGB", (600, 800), "white") for _ in pages],
        page_indices=list(range(len(pages))),
        pdf_inspection=SimpleNamespace(
            pages=[
                SimpleNamespace(
                    index=i,
                    text_layer_ok=(True if ok_pages is None else i in ok_pages),
                )
                for i in range(len(pages))
            ]
        ),
        warnings=list(warnings),
    )


def _stage(recognizer):
    resources = SimpleNamespace(ensure_table_tsr=MagicMock(return_value=recognizer))
    return SimpleNamespace(settings=GlobalSettings(), resources=resources, scratch={})


def _on_page(dets, box=(100.0, 100.0, 900.0, 400.0)):
    x, y, width, height = box[0], box[1], box[2] - box[0], box[3] - box[1]
    return [
        TableObject(
            cls,
            score,
            (x + x0 * width) / 1000.0,
            (y + y0 * height) / 1000.0,
            (x + x1 * width) / 1000.0,
            (y + y1 * height) / 1000.0,
        )
        for cls, score, (x0, y0, x1, y1) in dets
    ]


_SIMPLE_DETS = [
    (1, 0.99, (0.00, 0.00, 0.33, 1.00)),
    (1, 0.99, (0.33, 0.00, 0.67, 1.00)),
    (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
    (2, 0.99, (0.00, 0.00, 1.00, 0.33)),
    (2, 0.99, (0.00, 0.33, 1.00, 0.67)),
    (2, 0.99, (0.00, 0.67, 1.00, 1.00)),
    (3, 0.95, (0.00, 0.00, 1.00, 0.33)),
]


def _rescue_region(*, failed_by_exception: bool = False):
    words = [
        ("Group", 120.0, 120.0, 220.0, 150.0),
        ("Mean", 400.0, 120.0, 480.0, 150.0),
        ("p", 700.0, 120.0, 730.0, 150.0),
        ("A", 120.0, 220.0, 160.0, 250.0),
        ("12.4", 400.0, 220.0, 460.0, 250.0),
        ("0.02", 700.0, 220.0, 760.0, 250.0),
        ("B", 120.0, 320.0, 160.0, 350.0),
        ("15.8", 400.0, 320.0, 460.0, 350.0),
        ("<0.001", 700.0, 320.0, 790.0, 350.0),
    ]
    region = {
        "index": 0,
        "label": "table",
        "task_type": "table",
        "bbox_2d": [100, 100, 900, 400],
        "content": "",
        "_text_layer_kind": "unread",
        "_text_layer_unread": True,
        "_text_layer_table_tsr_meta": {
            "words_turned": words,
            "crop_bbox": [100.0, 100.0, 900.0, 400.0],
            "turn": 0,
            "page_index": 0,
            "region_index": 0,
            "rescue_candidate": True,
            "failure_reason": "builder_exception" if failed_by_exception else "builder_failed",
        },
    }
    if failed_by_exception:
        region["_text_layer_read_error"] = True
    return region


class TestAe3tlTableRescue:
    def test_fill_region_captures_provisional_rescue_payload_and_counters(self, monkeypatch):
        from bibr.ocr import text_layer, text_layer_tables

        chars = (
            _glyphs("Group", 120, 120)
            + [(" ", (0, 0, 0, 0))]
            + _glyphs("Mean", 400, 120)
            + [(" ", (0, 0, 0, 0))]
            + _glyphs("A", 120, 150)
            + [(" ", (0, 0, 0, 0))]
            + _glyphs("12.4", 400, 150)
        )
        page = _make_page_with_table_chars(chars)
        monkeypatch.setattr(text_layer, "_judge", lambda *_a, **_kw: PageGateResult(None))
        monkeypatch.setattr(text_layer_tables, "build_table_structure", lambda *_a, **_kw: None)

        table_fail = {
            "index": 0,
            "label": "table",
            "task_type": "table",
            "bbox_2d": [100, 100, 500, 200],
        }
        table_missing = {"index": 1, "label": "table", "task_type": "table"}
        table_empty = {
            "index": 2,
            "label": "table",
            "task_type": "table",
            "bbox_2d": [600, 600, 900, 700],
        }

        result = TextLayerRead(
            layout_results=[[table_fail, table_missing, table_empty]], pages=[], warnings=[]
        )
        verdict = _read_page(
            page, [table_fail, table_missing, table_empty], result, min_printable_ratio=0.85
        )

        assert verdict.ok
        assert table_fail["_text_layer_unread"] is True
        assert table_fail["_text_layer_kind"] == "unread"
        assert table_fail["content"] == ""
        meta = table_fail.get("_text_layer_table_tsr_meta")
        assert isinstance(meta, dict)
        assert meta["rescue_candidate"] is True
        assert meta["crop_bbox"] == [96.5, 100.0, 503.5, 200.0]
        assert meta["page_index"] == 0
        assert meta["region_index"] == 0
        assert [w[0] for w in meta["words_turned"]] == ["Group", "Mean", "A", "12.4"]

        assert "_text_layer_table_tsr_meta" not in table_missing
        assert "_text_layer_table_tsr_meta" not in table_empty
        assert result.table_stats["missing_bbox"] == 1
        assert result.table_stats["no_visible_glyphs"] == 1
        assert result.table_stats["builder_failed"] == 1
        assert result.table_stats["rescue_candidate"] == 1

    def test_builder_exception_preserves_provisional_rescue_payload(self, monkeypatch):
        from bibr.ocr import text_layer, text_layer_tables

        chars = _glyphs("Var", 120, 120) + [(" ", (0, 0, 0, 0))] + _glyphs("10.5", 400, 120)
        page = _make_page_with_table_chars(chars)
        monkeypatch.setattr(text_layer, "_judge", lambda *_a, **_kw: PageGateResult(None))

        def explode(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(text_layer_tables, "build_table_structure", explode)

        region = {
            "index": 0,
            "label": "table",
            "task_type": "table",
            "bbox_2d": [100, 100, 500, 200],
        }
        result = TextLayerRead(layout_results=[[region]], pages=[], warnings=[])
        verdict = _read_page(page, [region], result, min_printable_ratio=0.85)

        assert verdict.ok
        assert region["_text_layer_unread"] is True
        assert region["_text_layer_read_error"] is True
        meta = region["_text_layer_table_tsr_meta"]
        assert meta["rescue_candidate"] is True
        assert meta["failure_reason"] == "builder_exception"
        assert result.table_stats["builder_exception"] == 1
        assert result.table_stats["rescue_candidate"] == 1
        assert any(w.code == WarningCode.TEXT_LAYER_READ_ERROR for w in result.warnings)

    def test_unusable_page_or_region_clears_rescue_payload(self, monkeypatch):
        from bibr.ocr import text_layer, text_layer_tables

        chars = _glyphs("Var", 120, 120) + [(" ", (0, 0, 0, 0))] + _glyphs("10.5", 400, 120)
        page = _make_page_with_table_chars(chars)
        monkeypatch.setattr(text_layer_tables, "build_table_structure", lambda *_a, **_kw: None)
        monkeypatch.setattr(text_layer, "_judge", lambda *_a, **_kw: PageGateResult("corrupt_text"))

        region = {
            "index": 0,
            "label": "table",
            "task_type": "table",
            "bbox_2d": [100, 100, 500, 200],
        }
        result = TextLayerRead(layout_results=[[region]], pages=[], warnings=[])
        verdict = _read_page(page, [region], result, min_printable_ratio=0.85)

        assert not verdict.ok
        assert "_text_layer_table_tsr_meta" not in region
        assert result.table_stats["page_unusable_dropped"] == 1
        assert result.table_stats["rescue_candidate"] == 0

        # Region-level usability rejection must never attach a rescue payload either.
        bad_chars = [("\ufffd", (120 + 6 * k, 120, 125 + 6 * k, 130)) for k in range(10)] + _glyphs(
            "ab", 200, 120
        )
        bad_page = _make_page_with_table_chars(bad_chars)
        bad_region = {
            "index": 0,
            "label": "table",
            "task_type": "table",
            "bbox_2d": [100, 100, 500, 200],
        }
        from collections import Counter

        stats: Counter = Counter()
        assert (
            _fill_region(bad_page, bad_region, min_printable_ratio=0.85, table_stats=stats)
            == "rejected"
        )
        assert bad_region["_native_gate"] == "usability"
        assert "_text_layer_table_tsr_meta" not in bad_region
        assert stats["usability_rejected"] == 1

    async def test_run_table_specialist_promotes_rescue_atomically_and_reconciles_warnings(self):
        region = _rescue_region()
        unread_warn = ProcessingWarning(
            WarningCode.TEXT_LAYER_REGION_UNREAD,
            "page 1: 1 region(s) have no usable text in the PDF text layer and are empty without OCR (table x1)",
        )
        fs = _paper([region], warnings=[unread_warn])
        ctx = _stage(SimpleNamespace(recognize=lambda page, turn: _on_page(_SIMPLE_DETS)))

        incomplete = await run_table_specialist(ctx, [fs])

        assert incomplete == set()
        assert region["_tsr_gate"] == "accept"
        assert region["_text_layer_kind"] == "table_tsr"
        assert region["_native_text_used"] is True
        assert region["_text_layer_table"] is True
        assert region["_text_layer_table_rescued"] is True
        assert "_text_layer_unread" not in region
        assert "_text_layer_table_tsr_meta" not in region
        assert region["_text_layer_table_header_rows"] == 1
        assert region["_text_layer_table_rows"] == [
            ["Group", "Mean", "p"],
            ["A", "12.4", "0.02"],
            ["B", "15.8", "<0.001"],
        ]
        assert "<table>" in region["content"]
        assert not fs.warnings
        stats = ctx.scratch["table_specialist_stats"]
        assert (stats["rescue_attempted"], stats["rescue_promoted"], stats["rescue_rejected"]) == (
            1,
            1,
            0,
        )

    async def test_run_table_specialist_reconciles_read_error_warning_on_exception_rescue(self):
        region = _rescue_region(failed_by_exception=True)
        err_warn = ProcessingWarning(
            WarningCode.TEXT_LAYER_READ_ERROR,
            "page 1: reading 1 region(s) from the PDF text layer failed inside bibr and they are empty (table x1)",
        )
        fs = _paper([region], warnings=[err_warn])
        ctx = _stage(SimpleNamespace(recognize=lambda page, turn: _on_page(_SIMPLE_DETS)))

        assert await run_table_specialist(ctx, [fs]) == set()
        assert region["_text_layer_table_rescued"] is True
        assert "_text_layer_read_error" not in region
        assert not fs.warnings

    async def test_rejected_or_errored_rescue_preserves_unread_state(self):
        # 1. Rejected rescue (empty detections -> no_grid) stays unread!
        rejected = _rescue_region()
        unread_warn = ProcessingWarning(
            WarningCode.TEXT_LAYER_REGION_UNREAD,
            "page 1: 1 region(s) have no usable text in the PDF text layer and are empty without OCR (table x1)",
        )
        fs_rej = _paper([rejected], warnings=[unread_warn])
        ctx_rej = _stage(SimpleNamespace(recognize=lambda page, turn: []))

        assert await run_table_specialist(ctx_rej, [fs_rej]) == set()
        assert rejected["_tsr_gate"] == "reject:no_grid"
        assert rejected["content"] == ""
        assert rejected["_text_layer_unread"] is True
        assert rejected["_text_layer_kind"] == "unread"
        assert not rejected.get("_native_text_used")
        assert not rejected.get("_text_layer_table")
        assert len(fs_rej.warnings) == 1
        assert ctx_rej.scratch["table_specialist_stats"]["rescue_rejected"] == 1

        # 2. Inference error/timeout on rescue stays unread and marks file incomplete!
        errored = _rescue_region()
        fs_err = _paper([errored], warnings=[unread_warn])

        def boom(*_args, **_kwargs):
            raise TimeoutError("timed out")

        ctx_err = _stage(SimpleNamespace(recognize=boom))
        assert await run_table_specialist(ctx_err, [fs_err]) == {id(fs_err)}
        assert errored["_tsr_gate"] == "error"
        assert errored["content"] == ""
        assert errored["_text_layer_unread"] is True
        assert errored["_text_layer_kind"] == "unread"
        assert not errored.get("_native_text_used")
        assert ctx_err.scratch["table_specialist_stats"]["rescue_errors"] == 1

        # 3. Missing model leaves rescue untouched and unread!
        missing = _rescue_region()
        fs_miss = _paper([missing], warnings=[unread_warn])
        assert await run_table_specialist(_stage(None), [fs_miss]) == {id(fs_miss)}
        assert missing["content"] == ""
        assert missing["_text_layer_unread"] is True

        # 4. Page failing usability gate is never entered into AE3-TL even with rescue meta!
        unusable_region = _rescue_region()
        fs_bad = _paper([unusable_region], ok_pages=set())
        rec = SimpleNamespace(recognize=MagicMock(return_value=_on_page(_SIMPLE_DETS)))
        assert await run_table_specialist(_stage(rec), [fs_bad]) == set()
        rec.recognize.assert_not_called()
        assert unusable_region["_text_layer_unread"] is True


class TestStrengthenedAcceptanceGate:
    def test_missing_comparison_operator_in_text_heavy_table_is_doubtful(self):
        # Text-heavy table where >95% of characters survive, but "<" is left outside all columns!
        dets = [
            (1, 0.99, (0.00, 0.00, 0.55, 1.00)),
            (1, 0.99, (0.56, 0.00, 0.78, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.30)),
            (2, 0.99, (0.00, 0.31, 1.00, 0.65)),
            (2, 0.99, (0.00, 0.66, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.30)),
        ]
        words = [
            ("Comprehensive clinical outcome measure", 0.02, 0.05, 0.52, 0.20),
            ("Effect", 0.58, 0.05, 0.72, 0.20),
            ("Primary neurological recovery score at week twelve", 0.02, 0.40, 0.52, 0.55),
            ("0.001", 0.60, 0.40, 0.72, 0.55),
            ("<", 0.96, 0.40, 0.99, 0.55),  # >0.12 away from col 1 -> unassigned!
            ("Secondary functional independence score at follow-up", 0.02, 0.75, 0.52, 0.90),
            ("0.042", 0.60, 0.75, 0.72, 0.90),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.kept > 0.95
        assert pred.operators_lost >= 1
        assert pred.doubtful
        assert reason_to_keep_text_layer(pred) is None

    def test_operator_split_across_adjacent_columns_is_doubtful(self):
        # "<" lands in col 1 while "0.001" lands in col 2 (100% char retention!).
        dets = [
            (1, 0.99, (0.00, 0.00, 0.50, 1.00)),
            (1, 0.99, (0.51, 0.00, 0.69, 1.00)),
            (1, 0.99, (0.70, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.48)),
            (2, 0.99, (0.00, 0.50, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.48)),
        ]
        words = [
            ("Measure", 0.05, 0.10, 0.30, 0.30),
            ("Stat", 0.55, 0.10, 0.65, 0.30),
            ("p-value", 0.75, 0.10, 0.92, 0.30),
            ("Score", 0.05, 0.65, 0.25, 0.80),
            ("<", 0.66, 0.65, 0.685, 0.80),
            ("0.001", 0.705, 0.65, 0.85, 0.80),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.kept == 1.0
        assert pred.operators_lost >= 1
        assert pred.doubtful
        assert reason_to_keep_text_layer(pred) is None

    def test_missing_body_number_in_text_heavy_table_is_rejected(self):
        dets = [
            (1, 0.99, (0.00, 0.00, 0.55, 1.00)),
            (1, 0.99, (0.56, 0.00, 0.76, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.30)),
            (2, 0.99, (0.00, 0.31, 1.00, 0.65)),
            (2, 0.99, (0.00, 0.66, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.30)),
        ]
        words = [
            ("Comprehensive clinical outcome description", 0.02, 0.05, 0.52, 0.20),
            ("Mean", 0.58, 0.05, 0.72, 0.20),
            ("Long verbal description for first study cohort", 0.02, 0.40, 0.52, 0.55),
            ("14.2", 0.60, 0.40, 0.72, 0.55),
            ("0.03", 0.94, 0.40, 0.99, 0.55),  # outside cols -> lost to note!
            ("Long verbal description for second study cohort", 0.02, 0.75, 0.52, 0.90),
            ("18.9", 0.60, 0.75, 0.72, 0.90),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.kept > 0.90
        assert pred.numbers_lost >= 1
        assert reason_to_keep_text_layer(pred) == "numbers_lost"

    def test_body_numeric_row_displaced_into_note_below_last_row_is_rejected(self):
        # 4-col table where col 3 is numeric; model stops row boxes above row 3, pushing
        # a real data row ("Cohort C | Low | Mild | 0.015") into below_note.
        dets = [
            (1, 0.99, (0.00, 0.00, 0.25, 1.00)),
            (1, 0.99, (0.25, 0.00, 0.50, 1.00)),
            (1, 0.99, (0.50, 0.00, 0.75, 1.00)),
            (1, 0.99, (0.75, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.22)),
            (2, 0.99, (0.00, 0.23, 1.00, 0.45)),
            (2, 0.99, (0.00, 0.46, 1.00, 0.68)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.22)),
        ]
        words = [
            ("Cohort", 0.02, 0.05, 0.18, 0.15),
            ("Risk", 0.28, 0.05, 0.40, 0.15),
            ("Grade", 0.53, 0.05, 0.68, 0.15),
            ("p", 0.80, 0.05, 0.85, 0.15),
            ("Cohort A", 0.02, 0.28, 0.20, 0.38),
            ("Low", 0.28, 0.28, 0.38, 0.38),
            ("Mild", 0.53, 0.28, 0.65, 0.38),
            ("0.04", 0.80, 0.28, 0.90, 0.38),
            ("Cohort B", 0.02, 0.52, 0.20, 0.62),
            ("High", 0.28, 0.52, 0.38, 0.62),
            ("Severe", 0.53, 0.52, 0.68, 0.62),
            ("0.02", 0.80, 0.52, 0.90, 0.62),
            # Displaced data row sitting below rows[-1][1] = 0.68!
            ("Cohort C", 0.02, 0.78, 0.20, 0.88),
            ("Mid", 0.28, 0.78, 0.38, 0.88),
            ("Moderate", 0.53, 0.78, 0.70, 0.88),
            ("0.015", 0.80, 0.78, 0.92, 0.88),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert (pred.numbers, pred.numbers_below) == (2, 1)
        assert reason_to_keep_text_layer(pred) == "numbers_lost"

    def test_dropped_superscript_word_is_doubtful(self):
        dets = [
            (1, 0.99, (0.00, 0.00, 0.55, 1.00)),
            (1, 0.99, (0.56, 0.00, 0.75, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.48)),
            (2, 0.99, (0.00, 0.50, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.48)),
        ]
        words = [
            ("Long clinical measure name", 0.02, 0.10, 0.50, 0.30),
            ("Value", 0.58, 0.10, 0.72, 0.30),
            ("Baseline score description", 0.02, 0.60, 0.50, 0.80),
            ("12.4", 0.58, 0.60, 0.70, 0.80),
            ("a", 0.95, 0.58, 0.98, 0.70),  # superscript outside cols -> dropped!
        ]
        htmls = [None, None, None, None, "<sup>a</sup>"]
        pred = decode_table_objects(_objs(dets), words, words_html=htmls)
        assert pred.kept > 0.95
        assert pred.superscripts_lost >= 1
        assert pred.doubtful
        assert reason_to_keep_text_layer(pred) is None

    def test_same_body_line_split_across_disjoint_rows_is_doubtful(self):
        # Row boundary cuts between "Treatment" and "18.7" on the same printed line,
        # while the upper row also owns another printed line so post-NMS cannot merge it.
        dets = [
            (1, 0.99, (0.00, 0.00, 0.40, 1.00)),
            (1, 0.99, (0.40, 0.00, 0.70, 1.00)),
            (1, 0.99, (0.70, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.22)),
            (2, 0.99, (0.00, 0.22, 1.00, 0.56)),
            (2, 0.99, (0.00, 0.56, 1.00, 0.80)),
            (2, 0.99, (0.00, 0.80, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.22)),
        ]
        words = [
            ("Group", 0.05, 0.06, 0.20, 0.14),
            ("Mean", 0.45, 0.06, 0.58, 0.14),
            ("p", 0.78, 0.06, 0.84, 0.14),
            # Row 1 owns two distinct lines ("Control" + "Treatment" stub shifted slightly up),
            # while "18.7" and "0.01" of the "Treatment" line fall into Row 2!
            ("Control", 0.05, 0.26, 0.22, 0.32),
            ("12.4", 0.45, 0.26, 0.58, 0.32),
            ("0.04", 0.78, 0.26, 0.88, 0.32),
            ("Treatment", 0.05, 0.52, 0.25, 0.58),
            ("18.7", 0.45, 0.54, 0.58, 0.60),
            ("0.01", 0.78, 0.54, 0.88, 0.60),
            ("Placebo", 0.05, 0.85, 0.22, 0.91),
            ("10.1", 0.45, 0.85, 0.58, 0.91),
            ("0.30", 0.78, 0.85, 0.88, 0.91),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.numbers_displaced >= 1
        assert pred.numbers_below == 0
        assert pred.doubtful
        assert reason_to_keep_text_layer(pred) is None

    @pytest.mark.parametrize(
        ("beside", "below", "reason"),
        [(1, 0, None), (2, 0, "numbers_lost"), (0, 1, None), (1, 1, "numbers_lost")],
    )
    def test_a_tenth_of_the_numbers_may_stand_in_no_cell(self, beside, below, reason):
        """A stray number is no reason for the weaker reading, a column without a box is."""
        lefts = (0.00, 0.15, 0.30, 0.45)
        dets = [
            *((1, 0.99, (x, 0.00, x + 0.13, 1.00)) for x in lefts),
            *((2, 0.99, (0.0, i / 16, 1.0, (i + 0.95) / 16)) for i in range(13)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.06)),
        ]
        table = [("Pond", "Season", "Weather", "Herons")]
        table += [("Mill pond", "Summer", "Light rain", f"{i}.5") for i in range(12)]
        tops = [i / 16 + 0.01 for i in range(13)]
        if below:
            table.append(("Last pond", "Winter", "Heavy snow", "9.3"))
            tops.append(0.93)
        words = [
            (text, x + 0.01, y, x + 0.12, y + 0.04)
            for row, y in zip(table, tops, strict=True)
            for text, x in zip(row, lefts, strict=True)
        ]
        words += [("0.7", 0.90, y, 0.94, y + 0.04) for y in tops[1 : beside + 1]]
        pred = decode_table_objects(_objs(dets), words)
        assert (pred.numbers, pred.numbers_lost, pred.numbers_below) == (12 + beside, beside, below)
        assert pred.kept > 0.95
        assert pred.doubtful
        assert reason_to_keep_text_layer(pred) == reason

    def test_missing_value_dash_next_to_number_column_is_not_false_operator_split(self):
        dets = [
            (1, 0.99, (0.00, 0.00, 0.35, 1.00)),
            (1, 0.99, (0.35, 0.00, 0.65, 1.00)),
            (1, 0.99, (0.65, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.48)),
            (2, 0.99, (0.00, 0.50, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.48)),
        ]
        words = [
            ("Group", 0.05, 0.10, 0.20, 0.25),
            ("Col1", 0.45, 0.10, 0.55, 0.25),
            ("Col2", 0.70, 0.10, 0.85, 0.25),
            ("B", 0.05, 0.60, 0.10, 0.70),
            ("-", 0.50, 0.60, 0.53, 0.70),
            ("20.5", 0.68, 0.60, 0.80, 0.70),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.operators_lost == 0
        assert reason_to_keep_text_layer(pred) is None


class TestPostNmsOverlappingRowsAndSuperscripts:
    @staticmethod
    def _decode_rows(words, row_bounds):
        dets = [(1, 0.99, (i / 3, 0.0, (i + 1) / 3, 1.0)) for i in range(3)]
        dets.extend((2, 0.99, (0.0, lo, 1.0, hi)) for lo, hi in row_bounds)
        dets.append((3, 0.99, (0.0, 0.0, 1.0, row_bounds[0][1])))
        return decode_table_objects(_objs(dets), words)

    @staticmethod
    def _line_words(lines, height=0.05):
        return [
            (text, col / 3 + 0.02, y, col / 3 + 0.20, y + height)
            for y, cells in lines
            for col, text in enumerate(cells)
            if text
        ]

    def test_overlapping_partial_line_box_rejoins_words_into_owner_row(self):
        words = self._line_words(
            [
                (0.05, ["Status", "n", "%"]),
                (0.25, ["Single", "139", "38.4"]),
                (0.75, ["Divorced", "3", "0.8"]),
            ]
        )
        words += [
            ("Married", 0.02, 0.47, 0.20, 0.52),
            ("167", 0.35, 0.49, 0.53, 0.54),
            ("46.1", 0.69, 0.49, 0.87, 0.54),
        ]
        pred = self._decode_rows(
            words, [(0.0, 0.2), (0.2, 0.4), (0.4, 0.505), (0.505, 0.65), (0.65, 1.0)]
        )
        assert pred.n_row_boxes == 5
        assert pred.n_lines_rejoined == 1
        assert pred.n_rows == 4
        assert pred.rebuilt is not None
        assert pred.rebuilt.grid[1:] == [
            ["Single", "139", "38.4"],
            ["Married", "167", "46.1"],
            ["Divorced", "3", "0.8"],
        ]

    def test_empty_overlapping_row_box_suppressed_without_spawning_phantom_row(self):
        grid = [
            ["Group", "n", "p"],
            ["Male", "434", "63.5"],
            ["Female", "250", "36.5"],
            ["Age", "21.2", "2.3"],
        ]
        words = self._line_words(zip([0.05, 0.28, 0.58, 0.85], grid, strict=True), height=0.04)
        laid_over = (0.36, 0.56)
        bounds = [(0.0, 0.18), (0.18, 0.45), laid_over, (0.50, 0.72), (0.72, 1.0)]
        pred = self._decode_rows(words, bounds)
        assert pred.n_row_boxes == 5
        assert pred.n_rows == 4
        assert pred.rebuilt is not None and pred.rebuilt.grid == grid

    def test_offset_row_boxes_holding_multiple_lines_preserve_group_label(self):
        grid = [
            ["Sport", "n", "%"],
            ["Aesthetic", "96", "14.0"],
            ["Weekly training hours", "", ""],
            ["Under", "74", "10.8"],
            ["Over", "60", "8.8"],
        ]
        words = self._line_words(
            [(0.05, grid[0]), (0.20, grid[1]), (0.56, grid[3]), (0.80, grid[4])]
        )
        words += [
            ("Weekly", 0.02, 0.405, 0.10, 0.455),
            ("training", 0.11, 0.405, 0.20, 0.455),
            ("hours", 0.21, 0.395, 0.28, 0.445),
        ]
        pred = self._decode_rows(
            words, [(0.0, 0.15), (0.15, 0.32), (0.32, 0.425), (0.425, 0.70), (0.70, 1.0)]
        )
        assert pred.n_row_boxes == 5
        assert pred.n_lines_rejoined == 0

    def test_tall_header_never_collapses_normal_body_rows_while_superscripts_attach(self):
        # One tall header (height=0.12) must NEVER make normal body rows (height=0.04)
        # count as "small marks", while genuinely small superscripts ("a", "*") strictly
        # in the upper band of a body line attach cleanly without spawning phantom rows!
        dets = [(1, 0.99, (c / 3, 0.0, (c + 1) / 3, 1.0)) for c in range(3)]
        dets += [
            (2, 0.99, (0.0, 0.00, 1.0, 0.20)),
            (2, 0.99, (0.0, 0.25, 1.0, 0.45)),
            (2, 0.99, (0.0, 0.50, 1.0, 0.70)),
            (2, 0.99, (0.0, 0.75, 1.0, 0.95)),
            (3, 0.95, (0.0, 0.00, 1.0, 0.20)),
        ]
        words = [
            # Tall header row (height 0.12 -> 0.72 * 0.12 = 0.0864 > body height 0.04!)
            ("Measure", 0.03, 0.04, 0.25, 0.16),
            ("Mean", 0.38, 0.04, 0.55, 0.16),
            ("p-value", 0.70, 0.04, 0.90, 0.16),
            # Body row 1 with superscript "a" sitting above the upper band of "Age" (gap between rows!)
            ("Age", 0.03, 0.30, 0.12, 0.34),
            (
                "a",
                0.125,
                0.275,
                0.145,
                0.298,
            ),  # height 0.023 <= 0.72*0.04, yc=0.2865 in upper band!
            ("31.2", 0.38, 0.30, 0.50, 0.34),
            ("0.002", 0.70, 0.30, 0.82, 0.34),
            ("*", 0.825, 0.275, 0.84, 0.298),
            # Body row 2
            ("BMI", 0.03, 0.55, 0.12, 0.59),
            ("24.8", 0.38, 0.55, 0.50, 0.59),
            ("0.041", 0.70, 0.55, 0.82, 0.59),
            # Body row 3
            ("Score", 0.03, 0.80, 0.16, 0.84),
            ("88.1", 0.38, 0.80, 0.50, 0.84),
            ("0.110", 0.70, 0.80, 0.82, 0.84),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.rebuilt is not None
        assert pred.n_rows == 4
        assert pred.rebuilt.grid == [
            ["Measure", "Mean", "p-value"],
            ["Age a", "31.2", "0.002 *"],
            ["BMI", "24.8", "0.041"],
            ["Score", "88.1", "0.110"],
        ]
        assert reason_to_keep_text_layer(pred) is None


class TestRotatedClasses8To15:
    def test_page_objects_at_extracts_rotated_structure_classes_and_ignores_non_structure(self):
        logits = np.full((1, 20, 16), -8.0, dtype=np.float32)
        boxes = np.zeros((1, 20, 4), dtype=np.float32)
        for q, cls in enumerate((0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)):
            logits[0, q, cls] = 4.0
            boxes[0, q] = [0.5, 0.5, 0.2, 0.2]
        # Unsure rotated column (cls 9, sigmoid(-1.5) ≈ 0.182 >= 0.10) is preserved.
        logits[0, 12, 9] = -1.5
        boxes[0, 12] = [0.4, 0.4, 0.1, 0.1]
        # Below unsure threshold (sigmoid(-3.0) ≈ 0.047 < 0.10) is dropped.
        logits[0, 13, 9] = -3.0

        found = _page_objects_at(logits, boxes, 0)
        assert [obj.cls for obj in found] == [9, 10, 11, 12, 13, 9]

    @pytest.mark.parametrize("rot_turn", [1, -1])
    def test_decode_rotated_classes_at_turn_zero_inverse_transforms_cleanly(self, rot_turn):
        # Build upright ground-truth boxes & words, then rotate them into the unrotated
        # page crop frame (inverse of _rotate_crop_box) and tag detections with +8 classes!
        def to_rotated(x0: float, y0: float, x1: float, y1: float):
            if rot_turn > 0:
                # Inverse of (1 - v1, u0, 1 - v0, u1) is (v0, 1 - u1, v1, 1 - u0)
                return (y0, 1.0 - x1, y1, 1.0 - x0)
            # Inverse of (v0, 1 - u1, v1, 1 - u0) is (1 - v1, u0, 1 - v0, u1)
            return (1.0 - y1, x0, 1.0 - y0, x1)

        up_dets = [
            (1, 0.99, (0.00, 0.00, 0.33, 1.00)),
            (1, 0.99, (0.33, 0.00, 0.67, 1.00)),
            (1, 0.99, (0.67, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.25)),
            (2, 0.99, (0.00, 0.25, 1.00, 0.50)),
            (2, 0.99, (0.00, 0.50, 1.00, 0.75)),
            (2, 0.99, (0.00, 0.75, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.25)),
            (5, 0.95, (0.33, 0.00, 1.00, 0.25)),
        ]
        up_words = [
            ("Var", 0.05, 0.05, 0.20, 0.18),
            ("Treatment", 0.45, 0.05, 0.85, 0.18),
            ("Age", 0.05, 0.30, 0.20, 0.42),
            ("32.1", 0.40, 0.30, 0.55, 0.42),
            ("0.01", 0.75, 0.30, 0.90, 0.42),
            ("BMI", 0.05, 0.55, 0.20, 0.68),
            ("24.5", 0.40, 0.55, 0.55, 0.68),
            ("<0.001", 0.72, 0.55, 0.92, 0.68),
            ("Score", 0.05, 0.80, 0.22, 0.92),
            ("88.0", 0.40, 0.80, 0.55, 0.92),
            ("0.20", 0.75, 0.80, 0.90, 0.92),
        ]
        rot_dets = [(cls + 8, sc, to_rotated(*box)) for cls, sc, box in up_dets]
        rot_words = [(txt, *to_rotated(x0, y0, x1, y1)) for txt, x0, y0, x1, y1 in up_words]
        htmls = [None] * len(rot_words)
        htmls[2] = "Age<sup>a</sup>"
        rot_words[2] = ("Agea", *rot_words[2][1:])

        pred = decode_table_objects(_objs(rot_dets), rot_words, words_html=htmls)
        assert pred.rotated_classes_used is True
        assert pred.rebuilt is not None
        assert (pred.n_rows, pred.n_cols, pred.rebuilt.header_rows) == (4, 3, 1)
        assert '<th colspan="2">Treatment</th>' in pred.rebuilt.html
        assert "Age<sup>a</sup>" in pred.rebuilt.html
        assert pred.rebuilt.grid == [
            ["Var", "Treatment", "Treatment"],
            ["Agea", "32.1", "0.01"],
            ["BMI", "24.5", "<0.001"],
            ["Score", "88.0", "0.20"],
        ]
        assert reason_to_keep_text_layer(pred) is None

    def test_upright_detections_win_over_stray_rotated_noise(self):
        dets = [
            *_SIMPLE_DETS,
            (9, 0.60, (0.0, 0.1, 1.0, 0.3)),
            (10, 0.60, (0.1, 0.0, 0.3, 1.0)),
        ]
        words = [
            ("Group", 0.05, 0.10, 0.25, 0.22),
            ("Mean", 0.40, 0.10, 0.55, 0.22),
            ("p", 0.75, 0.10, 0.82, 0.22),
            ("A", 0.05, 0.42, 0.15, 0.55),
            ("10.0", 0.40, 0.42, 0.55, 0.55),
            ("0.05", 0.75, 0.42, 0.88, 0.55),
            ("B", 0.05, 0.75, 0.15, 0.88),
            ("12.0", 0.40, 0.75, 0.55, 0.88),
            ("0.01", 0.75, 0.75, 0.88, 0.88),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.rotated_classes_used is False
        assert pred.rebuilt is not None
        assert pred.rebuilt.grid[1] == ["A", "10.0", "0.05"]

    def test_upright_table_with_horizontal_words_and_no_upright_rows_is_never_rotated(self):
        # Upright matrix with 5 upright columns, 0 upright rows, horizontal multi-char words,
        # and stray rotated classes (9/10/11) from narrow sideways headers (10.7769_gesec.v7i3.557).
        dets = [
            (1, 0.65, (0.02, 0.05, 0.18, 0.95)),
            (1, 0.60, (0.20, 0.05, 0.38, 0.95)),
            (1, 0.60, (0.40, 0.05, 0.58, 0.95)),
            (1, 0.60, (0.60, 0.05, 0.78, 0.95)),
            (1, 0.60, (0.80, 0.05, 0.97, 0.95)),
            (9, 0.85, (0.02, 0.05, 0.97, 0.25)),
            (9, 0.80, (0.02, 0.25, 0.97, 0.95)),
            (10, 0.55, (0.75, 0.05, 0.85, 0.95)),
            (10, 0.55, (0.85, 0.05, 0.97, 0.95)),
            (11, 0.55, (0.02, 0.05, 0.18, 0.95)),
        ]
        words = [
            ("Legislacao", 0.02, 0.10, 0.15, 0.13),
            ("Potenciais", 0.02, 0.35, 0.14, 0.38),
            ("ampliacao", 0.02, 0.40, 0.14, 0.43),
            ("interfaces", 0.02, 0.45, 0.14, 0.48),
            ("Tecnologias", 0.02, 0.70, 0.15, 0.73),
            ("informacao", 0.02, 0.75, 0.15, 0.78),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.rotated_classes_used is False
        assert pred.rebuilt is None
        assert reason_to_keep_text_layer(pred) == "no_grid"


class TestPhase2Ae3tlRegressionFixes:
    def test_split_decimal_word_boxes_joining_in_cell_not_flagged_as_numbers_lost(self):
        # PDF text layer splits "<." and "001" into adjacent words that join cleanly into
        # "p <.001" inside one cell (10.1162_opmi.a.365 Table 2).
        dets = [
            (1, 0.99, (0.00, 0.00, 0.45, 1.00)),
            (1, 0.99, (0.45, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.45)),
            (2, 0.99, (0.00, 0.48, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.45)),
        ]
        words = [
            ("Contrast", 0.04, 0.12, 0.30, 0.28),
            ("Result", 0.50, 0.12, 0.70, 0.28),
            ("SEMD-SYNTS > SEMS-SYNTD", 0.04, 0.62, 0.42, 0.78),
            ("z = 8.33,", 0.48, 0.62, 0.68, 0.78),
            ("p", 0.70, 0.62, 0.73, 0.78),
            ("<.", 0.74, 0.62, 0.77, 0.78),
            ("001", 0.771, 0.62, 0.85, 0.78),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.kept == 1.0
        assert pred.numbers_lost == 0
        assert pred.operators_lost == 0
        assert reason_to_keep_text_layer(pred) is None

    def test_centered_multirow_stub_straddling_intact_rows_not_flagged_as_displaced(self):
        # Vertically-centered multi-row group stub ("Knowledge Protection") straddles the
        # row boundary between intact data rows while a rowspanning numeric cell covers both
        # rows and the shared numeric row already carries col-0 text (10.5539_ijbm.v13n4p127).
        dets = [
            (1, 0.99, (0.00, 0.00, 0.28, 1.00)),
            (1, 0.99, (0.28, 0.00, 0.50, 1.00)),
            (1, 0.99, (0.50, 0.00, 0.75, 1.00)),
            (1, 0.99, (0.75, 0.00, 1.00, 1.00)),
            (2, 0.99, (0.00, 0.00, 1.00, 0.20)),
            (2, 0.99, (0.00, 0.20, 1.00, 0.46)),
            (2, 0.99, (0.00, 0.46, 1.00, 0.72)),
            (2, 0.99, (0.00, 0.72, 1.00, 1.00)),
            (3, 0.95, (0.00, 0.00, 1.00, 0.20)),
            (5, 0.95, (0.50, 0.20, 0.75, 1.00)),
        ]
        words = [
            ("Variable", 0.03, 0.06, 0.20, 0.14),
            ("Item", 0.32, 0.06, 0.42, 0.14),
            ("Alpha", 0.55, 0.06, 0.68, 0.14),
            ("CRI", 0.80, 0.06, 0.90, 0.14),
            # Row 1 intact data
            ("KR5", 0.32, 0.28, 0.42, 0.34),
            # Vertically centered group label + summary straddling boundary at 0.46:
            # "Protection", "0.914" (rowspan 1..3), "0.915" sit in row 1; "Knowledge" dips into row 2.
            ("Knowledge", 0.02, 0.445, 0.12, 0.485),
            ("Protection", 0.13, 0.425, 0.24, 0.455),
            ("0.914", 0.55, 0.425, 0.68, 0.455),
            ("0.915", 0.80, 0.425, 0.92, 0.455),
            # Row 2 intact data
            ("KR6", 0.32, 0.58, 0.42, 0.64),
            # Row 3 intact data
            ("KR7", 0.32, 0.82, 0.42, 0.88),
        ]
        pred = decode_table_objects(_objs(dets), words)
        assert pred.numbers_displaced == 0
        assert reason_to_keep_text_layer(pred) is None

    def test_xheight_words_beside_ascender_descender_word_keep_base_line_band(self):
        # Line ["Silence", "as", "a", "strategy"] has NO absorbed superscript: x-height
        # words ("as", "a") must stay in the line's median vertical band so a tall word
        # ("strategy") does not push the band across a stray row box boundary
        # (10.35631_ijlgc.1041001).
        from bibr.ocr.table_tsr import _table_printed_lines_with_bands

        words = [
            ("Silence", 0.50, 0.6168, 0.56, 0.6274),
            ("as", 0.57, 0.6168, 0.60, 0.6274),
            ("a", 0.61, 0.6168, 0.63, 0.6274),
            ("strategy", 0.69, 0.6138, 0.77, 0.6319),
        ]
        lines, bands = _table_printed_lines_with_bands(words)
        assert len(lines) == 1
        assert [w[0] for w in lines[0]] == ["Silence", "as", "a", "strategy"]
        assert bands[0] == pytest.approx((0.6168, 0.6274), abs=1e-4)

    @pytest.mark.parametrize(
        ("orig", "corrupted", "expect_num_loss", "expect_op_loss"),
        [
            ("0.12", "0.21", True, False),
            ("1.23", "12.3", True, False),
            ("<=.05", "<.05", False, True),
            ("≤.05", "<.05", False, True),
            (">=.05", ">.05", False, True),
            ("=.05", "<.05", False, True),
        ],
    )
    def test_fidelity_gate_catches_digit_swaps_decimal_shifts_and_comparator_weakening(
        self, orig, corrupted, expect_num_loss, expect_op_loss
    ):
        from bibr.ocr.table_tsr import _compute_fidelity_diagnostics

        rows = [(0.0, 0.45, 0.99), (0.48, 1.0, 0.99)]
        cols = [(0.0, 0.45, 0.99), (0.45, 1.0, 0.99)]
        w_hdr0 = ("Var", 0.05, 0.1, 0.25, 0.25)
        w_hdr1 = ("Val", 0.55, 0.1, 0.75, 0.25)
        w_stub = ("Row1", 0.05, 0.6, 0.25, 0.75)
        w_val = (orig, 0.55, 0.6, 0.80, 0.75)
        unique_cells = [(0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 0, 0), (1, 1, 1, 1)]
        assigned = [[w_hdr0], [w_hdr1], [w_stub], [w_val]]
        cell_text = {
            (0, 0, 0, 0): "Var",
            (0, 0, 1, 1): "Val",
            (1, 1, 0, 0): "Row1",
            (1, 1, 1, 1): corrupted,
        }
        nums_lost, ops_lost, sups_lost, displaced, below = _compute_fidelity_diagnostics(
            rows=rows,
            cols=cols,
            n_hdr=1,
            table_words=[w_hdr0, w_hdr1, w_stub, w_val],
            below_note=[],
            unique_cells=unique_cells,
            assigned=assigned,
            cell_text=cell_text,
            cell_html=cell_text,
            grid=[["Var", "Val"], ["Row1", corrupted]],
            markup={},
        )
        assert (nums_lost > 0) is expect_num_loss
        assert (ops_lost > 0) is expect_op_loss
        assert sups_lost == 0
        assert displaced == below == 0

    def test_rotation_aspect_uses_physical_crop_pixels_and_requires_vertical_words(self):
        from bibr.ocr.table_tsr import crop_pixel_size

        # Wide upright crop (1000 px wide x 200 px tall): a 40x12 px horizontal word has
        # normalized dx=0.04 < dy=0.06, which must STILL read as horizontal in pixel space!
        assert crop_pixel_size((0.0, 0.0, 1000.0, 200.0), (1000, 1000), turn=0) == (1000.0, 200.0)
        assert crop_pixel_size((0.0, 0.0, 1000.0, 200.0), (1000, 1000), turn=1) == (200.0, 1000.0)

        rot_only_dets = [
            (9, 0.90, (0.02, 0.05, 0.98, 0.45)),
            (9, 0.90, (0.02, 0.50, 0.98, 0.95)),
            (10, 0.90, (0.02, 0.05, 0.45, 0.95)),
            (10, 0.90, (0.50, 0.05, 0.98, 0.95)),
            (11, 0.90, (0.02, 0.05, 0.45, 0.95)),
        ]
        # Normalized dy (0.06) > dx (0.04), but physical px width=40 > height=12!
        wide_crop_words = [
            ("Group", 0.05, 0.10, 0.09, 0.16),
            ("Mean", 0.55, 0.10, 0.59, 0.16),
            ("Alpha", 0.05, 0.60, 0.09, 0.66),
            ("12.4", 0.55, 0.60, 0.59, 0.66),
        ]
        pred_wide = decode_table_objects(
            _objs(rot_only_dets), wide_crop_words, crop_size=(1000.0, 200.0)
        )
        assert pred_wide.rotated_classes_used is False
        assert pred_wide.rebuilt is None

        # Zero qualifying words (all tokens < 3 chars) must NEVER permit rotated promotion.
        short_words = [
            ("A", 0.05, 0.10, 0.07, 0.30),
            ("B", 0.55, 0.10, 0.57, 0.30),
            ("1", 0.05, 0.60, 0.07, 0.80),
            ("2", 0.55, 0.60, 0.57, 0.80),
        ]
        pred_short = decode_table_objects(_objs(rot_only_dets), short_words)
        assert pred_short.rotated_classes_used is False
        assert pred_short.rebuilt is None

"""Disk cache behavior when a text-layer specialist falls back."""

from unittest.mock import patch

import pytest
from PIL import Image

from bibr.ocr.formula_mfr import MfrPrediction
from bibr.ocr.table_tsr import TableObject
from bibr.ocr.text_layer_tables import RebuiltTable
from bibr.pipeline.context import RunConfig
from bibr.pipeline.stages.ocr import OcrStage
from bibr.processing_warnings import WarningCode
from bibr.serve.final_results import is_final_result
from tests.pipeline.test_ocr_cache import _ctx, _fs, _ocr_rm

_FORMULA = MfrPrediction("y = a + bx", "y = a + bx", n_tokens=6, hit_eos=True)
_TABLE = RebuiltTable("<table><tr><th>A</th></tr><tr><td>1</td></tr></table>", [["A"], ["1"]], 1)
# A column, two rows and the header, as shares of the page.
_OBJECTS = [
    TableObject(1, 0.99, 0.1, 0.4, 0.9, 0.6),
    TableObject(2, 0.99, 0.1, 0.4, 0.9, 0.5),
    TableObject(2, 0.99, 0.1, 0.5, 0.9, 0.6),
    TableObject(3, 0.99, 0.1, 0.4, 0.9, 0.5),
]
_UPGRADED = ["formula_latex", "table_tsr"]
_PLAIN = ["formula_plain", "table_rebuilt"]


def _paper(name):
    fs = _fs(f"{name}.pdf", file_hash=name)
    fs.page_images = [Image.new("RGB", (600, 800), "white")]
    fs.page_indices = [0]
    fs.text_layer_read = True
    fs.layout_results = [
        [
            {
                "label": "display_formula",
                "task_type": "formula",
                "bbox_2d": [150, 200, 820, 260],
                "content": _FORMULA.latex,
                "_native_text_used": True,
                "_formula_source": "text_layer",
                "_text_layer_kind": "formula_plain",
            },
            {
                "label": "table",
                "task_type": "table",
                "bbox_2d": [100, 400, 900, 600],
                "content": _TABLE.html,
                "_native_text_used": True,
                "_text_layer_table": True,
                "_text_layer_kind": "table_rebuilt",
                "_text_layer_table_rows": _TABLE.grid,
                "_text_layer_table_header_rows": 1,
                "_text_layer_table_tsr_meta": {
                    "words_turned": [("A", 150, 420, 200, 450), ("1", 150, 520, 200, 550)],
                    "crop_bbox": [100, 400, 900, 600],
                },
            },
        ]
    ]
    return fs


def _context(tmp_path, *names):
    ctx = _ctx(
        [_paper(n) for n in names], resources=_ocr_rm(), config=RunConfig(ocr_backend="text-layer")
    )
    ctx.settings.cache.ocr = True
    ctx.settings.cache.ocr_dir = str(tmp_path)
    ctx.settings.ocr.formula_specialist = "auto"
    ctx.settings.ocr.table_specialist = "auto"
    formula = ctx.resources.ensure_formula_mfr.return_value
    table = ctx.resources.ensure_table_tsr.return_value
    formula.recognize.return_value = _FORMULA
    table.recognize.return_value = _OBJECTS
    return ctx, formula, table


def _readings(ctx):
    return [[r.text_layer_kind for r in fs.ocr_regions[0]] for fs in ctx.file_states]


def _final(fs):
    return is_final_result({"extraction": {"warnings": [w.to_dict() for w in fs.warnings]}})


@pytest.mark.parametrize("failure", ["formula", "table", None])
async def test_cache_retries_only_unrecovered_specialist_errors_after_batch_failure(
    tmp_path, failure
):
    files = ("first", "accepted", "rejected")
    ctx, formula, table = _context(tmp_path, *files)
    formula.recognize_batch.side_effect = table.recognize_batch.side_effect = RuntimeError("batch")
    formula.recognize.side_effect = [
        RuntimeError("internal detail") if failure == "formula" else _FORMULA,
        _FORMULA,
        MfrPrediction("x{", "x{", n_tokens=2, hit_eos=True),
    ]
    # A page on which the model finds no table is a decision, not an error.
    table.recognize.side_effect = [
        RuntimeError("internal detail") if failure == "table" else _OBJECTS,
        _OBJECTS,
        [],
    ]
    await OcrStage().run(ctx)
    assert formula.recognize_batch.call_count == table.recognize_batch.call_count == 1
    assert formula.recognize.call_count == table.recognize.call_count == 3
    first = {
        "formula": ["formula_plain", "table_tsr"],
        "table": ["formula_latex", "table_rebuilt"],
        None: _UPGRADED,
    }[failure]
    assert _readings(ctx) == [first, _UPGRADED, _PLAIN]
    assert [_final(fs) for fs in ctx.file_states] == [failure is None, True, True]
    if failure:
        [warning] = ctx.file_states[0].warnings
        assert warning.code == WarningCode.OCR_SPECIALIST_FAILED
        assert failure in warning.message
        assert "internal detail" not in warning.message

    retry, formula, table = _context(tmp_path, *files)
    await OcrStage().run(retry)
    assert _readings(retry) == [_UPGRADED, _UPGRADED, _PLAIN]
    assert all(_final(fs) for fs in retry.file_states)
    assert formula.recognize.call_count == table.recognize.call_count == int(failure is not None)
    formula.recognize_batch.assert_not_called()
    table.recognize_batch.assert_not_called()


async def test_the_cache_keeps_which_tables_are_doubtful(tmp_path):
    for from_cache in (False, True):
        ctx, _, table = _context(tmp_path, "one")
        table.recognize.return_value = [o._replace(score=0.6) for o in _OBJECTS]
        await OcrStage().run(ctx)
        [formula_region, table_region] = ctx.file_states[0].ocr_regions[0]
        assert table_region.text_layer_table_doubtful is True
        assert formula_region.text_layer_table_doubtful is None
        assert table.recognize.called != from_cache


@pytest.mark.parametrize(
    ("crop", "first"),
    [
        ("bibr.ocr.formula_mfr.crop_excluding_formula_numbers", ["formula_plain", "table_tsr"]),
        ("bibr.ocr.table_tsr.padded_table_box", ["formula_latex", "table_rebuilt"]),
    ],
)
async def test_cache_retries_specialist_crop_failure(tmp_path, crop, first):
    ctx, _, _ = _context(tmp_path, "one")
    with patch(crop, side_effect=RuntimeError("crop")):
        await OcrStage().run(ctx)
    assert _readings(ctx) == [first]

    retry, _, _ = _context(tmp_path, "one")
    await OcrStage().run(retry)
    assert _readings(retry) == [_UPGRADED]


async def test_two_missing_models_trigger_one_retry_warning(tmp_path):
    ctx, _, _ = _context(tmp_path, "one")
    ctx.resources.ensure_formula_mfr.return_value = None
    ctx.resources.ensure_table_tsr.return_value = None
    await OcrStage().run(ctx)
    assert _readings(ctx) == [_PLAIN]
    [warning] = ctx.file_states[0].warnings
    assert warning.code == WarningCode.OCR_SPECIALIST_FAILED
    assert "formula and table" in warning.message
    assert not _final(ctx.file_states[0])

    retry, _, _ = _context(tmp_path, "one")
    await OcrStage().run(retry)
    assert _readings(retry) == [_UPGRADED]
    assert _final(retry.file_states[0])


async def test_bad_image_does_not_prevent_other_files_from_finishing(tmp_path):
    ctx, _, _ = _context(tmp_path, "bad", "good")
    image = ctx.file_states[0].page_images[0]
    with patch.object(image, "load", side_effect=OSError("cannot load image")):
        await OcrStage().run(ctx)
    assert _readings(ctx) == [_PLAIN, _UPGRADED]
    assert [_final(fs) for fs in ctx.file_states] == [False, True]


async def test_incomplete_batch_is_retried_before_predictions_can_shift_between_files(tmp_path):
    ctx, formula, table = _context(tmp_path, "first", "second")
    formula.recognize_batch.return_value = [MfrPrediction("x{", "x{", n_tokens=2, hit_eos=True)]
    table.recognize_batch.return_value = [[]]
    await OcrStage().run(ctx)
    assert formula.recognize.call_count == table.recognize.call_count == 2
    assert _readings(ctx) == [_UPGRADED, _UPGRADED]
    assert all(_final(fs) for fs in ctx.file_states)

"""rebuild_runaway_tables: a table whose OCR hit its token limit is read from the text layer."""

from bibr.ocr.text_layer import rebuild_runaway_tables
from tests.test_native_text_thorough import make_pdf_with_text

_ROWS = [
    ("Database", "Query", "Results"),
    ("PubMed", "edentulous jaw", "16"),
    ("Embase", "all-on-four implants", "42"),
    ("Scopus", "zygomatic implants", "7"),
]


def _pdf() -> bytes:
    cells = []
    for row, values in enumerate(_ROWS):
        for col, value in enumerate(values):
            cells.append((value, 72 + 160 * col, 700 - 20 * row))
    cells.append(("A paragraph below the table on the same page.", 72, 400))
    return make_pdf_with_text([cells])


def _table(finish_reason: str) -> dict:
    return {
        "label": "table",
        "bbox_2d": [0, 140, 1000, 260],
        "content": "<table><tr><td>Database</td><td>Query</td></tr></table>",
        "_ocr_finish_reason": finish_reason,
    }


def test_a_table_cut_off_at_the_token_limit_is_read_from_the_text_layer():
    table = _table("length")
    assert rebuild_runaway_tables(_pdf(), [[table]], [0]) == 1
    for values in _ROWS:
        for value in values:
            assert value in table["content"]
    assert "paragraph below" not in table["content"]
    assert table["_text_layer_kind"] == "table_rebuilt"


def test_a_table_the_model_finished_is_left_as_read():
    table = _table("stop")
    before = dict(table)
    assert rebuild_runaway_tables(_pdf(), [[table]], [0]) == 0
    assert table == before


def test_a_page_without_a_text_layer_keeps_the_ocr():
    from tests.test_native_text_thorough import make_empty_pdf

    table = _table("length")
    before = dict(table)
    assert rebuild_runaway_tables(make_empty_pdf(), [[table]], [0]) == 0
    assert table == before


def test_the_ocr_stage_rebuilds_from_the_files_pdf_bytes():
    from pathlib import Path

    from bibr.pipeline.stages.ocr import OcrStage
    from bibr.pipeline.state import FileState

    fs = FileState(path=Path("paper.pdf"))
    fs.pdf_bytes = _pdf()
    fs.page_indices = [0]
    pages = [[_table("length")]]
    OcrStage._rebuild_runaway_tables(fs, pages)
    assert "zygomatic implants" in pages[0][0]["content"]

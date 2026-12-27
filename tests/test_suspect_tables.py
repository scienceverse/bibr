"""One finding of the result names the tables whose values may stand in the wrong place."""

from __future__ import annotations

from pathlib import Path

from bibr.export import export_paper_to_json
from bibr.input.file import InputFile, InputFormat
from bibr.models import PaperMetadata
from bibr.ocr.types import OcrRegionResult
from bibr.paper import Paper
from bibr.structure.pdf_parser import PDFParser

_SURE = {"_text_layer_kind": "table_tsr", "_text_layer_table_doubtful": False}
_DOUBTFUL = {"_text_layer_kind": "table_tsr", "_text_layer_table_doubtful": True}
_WORDS_ONLY = {"_text_layer_kind": "table_rebuilt", "_text_layer_table_doubtful": True}


def _table(caption, reading, value="1", more=()):
    """A page with a table, its *caption* (or none) and *more* rows."""
    grid = [["Item", "Mean"], ["Age", value], ["Score", "2"], *more]
    rows = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in grid)
    table = {
        "index": 1,
        "label": "table",
        "content": f"<table>{rows}</table>",
        "bbox_2d": [100, 150, 900, 400],
        "_text_layer_table_rows": grid,
        "_text_layer_table_header_rows": 1,
        **reading,
    }
    title = {
        "index": 0,
        "label": "figure_title",
        "content": caption,
        "bbox_2d": [100, 100, 900, 130],
    }
    return [title, table] if caption else [table]


def _export(*pages):
    paper = Paper(
        input_file=InputFile(
            path=Path("paper.pdf"),
            file_hash="hash",
            input_format=InputFormat(
                file_extension=".pdf", detected_mime_type="application/pdf", file_type="pdf"
            ),
        ),
        metadata=PaperMetadata(title="Paper", doi=""),
        contents=PDFParser(list(pages)).parse(),
    )
    return export_paper_to_json(paper)


def _finding(exported):
    validation = exported["extraction"]["validation"]
    found = [issue for issue in validation["issues"] if issue["code"] == "VAL_TABLE_SUSPECT"]
    assert len(found) <= 1
    assert validation["promotable"]
    return found[0] if found else None


def test_the_finding_names_the_tables_by_number_page_and_id():
    exported = _export(
        _table("Table 1. Sure", _SURE),
        _table("Table 2. Doubtful", _DOUBTFUL),
        _table("Table S3. Read from the positions of its words", _WORDS_ONLY),
        _table(None, _DOUBTFUL),
    )
    finding = _finding(exported)
    assert finding["message"] == (
        "check Table 2 (page 2), Table S3 (page 3) and the table with table_id 4 (page 4) "
        "against the PDF: some values may stand in the wrong row or column"
    )
    assert finding["evidence_ids"] == ["table:2", "table:3", "table:4"]
    assert [row["label"] for row in exported["table"]] == ["1", "2", "S3", None]
    assert (finding["severity"], finding["blocking"], finding["count"]) == ("warning", False, 3)


def test_one_table_and_none():
    assert _finding(_export(_table("Table 7. Doubtful", _DOUBTFUL)))["message"].startswith(
        "check Table 7 (page 1) against the PDF: "
    )
    assert _finding(_export(_table("Table 1. Sure", _SURE))) is None
    # A table of an OCR model or of a file with markup has no such reading.
    assert _finding(_export(_table("Table 1. Marked up", {}))) is None


def test_a_table_over_two_pages_is_named_when_one_part_is_doubtful():
    first, second = _table("Table 1. Long", _SURE), _table("Table 1. (continued)", _DOUBTFUL, "3")
    exported = _export(first, second)
    assert [len(row["contents"]) for row in exported["table"]] == [5]
    assert _finding(exported)["evidence_ids"] == ["table:1"]


def test_a_table_that_took_in_the_declarations_below_it_is_named():
    declarations = [
        ["Data availability", ""],
        ["The data are available from the authors.", ""],
        ["Authors' contributions", ""],
        ["AB wrote the paper.", ""],
        ["Conflicts of interest", ""],
        ["None declared.", ""],
    ]
    exported = _export(_table(None, _DOUBTFUL, more=declarations))
    assert [row["contents"] for row in exported["table"]] == [
        [["Item", "Mean"], ["Age", "1"], ["Score", "2"]]
    ]
    assert _finding(exported)["evidence_ids"] == ["table:1"]


def test_the_reading_survives_the_ocr_cache():
    for reading, doubtful in ((_DOUBTFUL, True), (_SURE, False), ({}, None)):
        region = OcrRegionResult.from_dict(_table(None, reading)[0])
        assert region.text_layer_table_doubtful is doubtful
        assert OcrRegionResult.from_dict(region.to_dict()).text_layer_table_doubtful is doubtful

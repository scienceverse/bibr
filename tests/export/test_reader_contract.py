"""What a program that reads bibr's JSON should get out of one small export.

``valid/reader_contract.json`` is an invented three-page paper that went through
bibr's own parser and exporter. ``expected/reader_contract.json`` says what to
read in it: the header, row count and p-values of each table, the p-value in the
text, and the references. The tests below check that the two agree, so that
Metacheck (R), pytacheck (Python) and any other reader can copy both files and
assert the same readings.

If bibr's output changes on purpose, rewrite the export with

    uv run python -m tests.export.test_reader_contract

and compare it with ``expected/reader_contract.json``. That file is written by
hand from the tables as printed, so it can disagree with the code. Projects that
keep a copy need the new files too.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path

from bibr.export.json_export import _export_paper_payload
from bibr.extract.equation_extractor import EquationExtractor
from bibr.extract.ref_extractor import _map_bib_text_ids
from bibr.models import PaperAuthor, PaperMetadata, PaperReference
from bibr.ocr.otsl import decode_otsl
from bibr.paper import Paper
from bibr.pipeline.stages.post_parse import _classify_sections, _link_citations
from bibr.structure.pdf_parser import PDFParser
from tests.export.conftest import _input_file, _strip_nondeterministic, extraction_block

ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "schema_conformance"
EXAMPLE = ROOT / "valid" / "reader_contract.json"
EXPECTED = ROOT / "expected" / "reader_contract.json"

# The tables as the OCR model writes them. <fcel> starts a cell, <lcel> widens the
# cell to its left, <ucel> lengthens the cell above and <nl> ends a row. Nothing here
# says which rows are the header: bibr decides that.
SORTING_TIMES = (
    "<fcel>Buttons<fcel>Daylight<lcel><fcel>Lamplight<lcel><fcel>Comparison<lcel><nl>"
    "<ucel><fcel>M<fcel>SD<fcel>M<fcel>SD<fcel>t<fcel>p<nl>"
    "<fcel>Red<fcel>12.40<fcel>2.10<fcel>15.80<fcel>2.60<fcel>5.57<fcel><.001<nl>"
    "<fcel>Blue<fcel>13.00<fcel>2.40<fcel>14.40<fcel>2.53<fcel>2.20<fcel>.032<nl>"
    "<fcel>Clear<fcel>16.10<fcel>3.00<fcel>16.40<fcel>3.10<fcel>0.38<fcel>.705<nl>"
)
REGRESSION = (
    "<fcel>Predictor<fcel>b<fcel>SE<fcel>p<nl>"
    "<fcel>Age<fcel>0.19<fcel>0.07<fcel>.009<nl>"
    "<fcel>Practice<fcel>-0.41<fcel>0.11<fcel><.001<nl>"
)
# One table on two pages. The second page prints the header again.
ERRORS = (
    "<fcel>Block<fcel>Difference<fcel>t<fcel>p<nl>"
    "<fcel>1<fcel>1.9<fcel>2.37<fcel>.021<nl>"
    "<fcel>2<fcel>1.6<fcel>2.02<fcel>.048<nl>"
)
ERRORS_CONTINUED = (
    "<fcel>Block<fcel>Difference<fcel>t<fcel>p<nl>"
    "<fcel>3<fcel>1.1<fcel>1.50<fcel>.139<nl>"
    "<fcel>4<fcel>0.8<fcel>1.14<fcel>.259<nl>"
)

ABSTRACT = "Sixty invented people sorted buttons, half by daylight and half by lamplight."


def _pages() -> list[list[dict]]:
    """The paper as the layout and OCR steps hand it to the parser.

    Each region is (kind, content, top, bottom), in thousandths of the page height.
    """
    pages = [
        [
            ("doc_title", "Sorting Buttons by Lamplight: An Invented Study", 60, 110),
            ("paragraph_title", "Abstract", 130, 150),
            ("text", ABSTRACT, 155, 190),
            ("paragraph_title", "Introduction", 210, 230),
            (
                "text",
                "Poor light slows sorting by hand (Otterly, 2019). "
                "Practice makes up for some of it (Badgerov & Marmotte, 2021).",
                235,
                290,
            ),
            ("paragraph_title", "Results", 310, 330),
            (
                "text",
                "Sorting took longer by lamplight, t(58) = 2.41, p = .019 (Figure 1). "
                "Table 1 compares the buttons, Table 2 gives the regression "
                "and Table 3 lists the errors in each block.",
                335,
                400,
            ),
            ("figure_title", "Table 1. Sorting time in seconds by light.", 430, 450),
            ("table", decode_otsl(SORTING_TIMES).html, 455, 600),
        ],
        [
            ("figure_title", "Table 2. Regression of sorting time.", 60, 80),
            ("table", decode_otsl(REGRESSION).html, 85, 200),
            ("image", "", 230, 480),
            ("figure_title", "Figure 1. Sorting time by light.", 490, 510),
            ("figure_title", "Table 3. Difference in errors by block.", 720, 740),
            ("table", decode_otsl(ERRORS).html, 745, 930),
        ],
        [
            ("figure_title", "Table 3 (continued)", 60, 80),
            ("table", decode_otsl(ERRORS_CONTINUED).html, 85, 200),
            ("paragraph_title", "References", 230, 250),
            (
                "reference_content",
                "Otterly, C. (2019). Sorting buttons by hand.",
                260,
                270,
            ),
            (
                "reference_content",
                "Journal of Invented Results, 4(2), 11-19. https://doi.org/10.1234/jir.2019.011 "
                "Badgerov, D., & Marmotte, E. (2021). Practice and the quick sorter. "
                "Journal of Invented Results, 6(1), 40-52. https://doi.org/10.1234/jir.2021.040 "
                "Marmotte, E. (1998). A drawer of buttons. Invented Press.",
                275,
                350,
            ),
        ],
    ]
    return [
        [
            {"index": i, "label": kind, "content": content, "bbox_2d": [100, top, 900, bottom]}
            for i, (kind, content, top, bottom) in enumerate(page)
        ]
        for page in pages
    ]


def _references() -> list[PaperReference]:
    """The reference list as parsed, before bibr links it to the text.

    The parser found no title in the second and third entries, and the layout put
    both into one box that opens with the end of the first. bibr finds a
    reference's text row by its title, or by the authors the row opens with, so
    these two keep ``text_id`` null.
    """
    return [
        PaperReference(
            bib_id=1,
            title="Sorting buttons by hand",
            authors="Otterly, C.",
            year=2019,
            container="Journal of Invented Results",
            volume="4",
            issue="2",
            first_page="11",
            last_page="19",
            doi="10.1234/jir.2019.011",
            bib_type="journal_article",
        ),
        PaperReference(
            bib_id=2,
            title="",
            authors="Badgerov, D., & Marmotte, E.",
            year=2021,
            container="Journal of Invented Results",
            volume="6",
            issue="1",
            first_page="40",
            last_page="52",
            doi="10.1234/jir.2021.040",
            bib_type="journal_article",
        ),
        PaperReference(
            bib_id=3,
            title="",
            authors="Marmotte, E.",
            year=1998,
            container=None,
            volume=None,
            first_page=None,
            publisher="Invented Press",
            bib_type="book",
        ),
    ]


async def _export() -> dict:
    """Run the pages through bibr's parser, linkers and exporter.

    The steps that need a downloaded model are left out: the page regions, the
    sentence breaks and the parsed references are given.
    """
    parser = PDFParser(_pages())
    contents = parser.parse()
    sentences = [re.split(r"(?<=[.]) (?=[A-Z])", t) for t in parser.assembler.segmentable_texts]
    parser.apply_segmentation(contents, sentences)
    parser.create_content_sections(contents)
    await _classify_sections(contents, parser.layout_hints, no_llm=True, llm_client=None)

    metadata = PaperMetadata(
        doi="10.1234/jir.2026.001",
        title=contents.detected_title,
        abstract=ABSTRACT,
        authors=[PaperAuthor(author_id=1, given="Ada", family="Vole", affiliation="")],
        references=_references(),
    )
    _map_bib_text_ids(metadata.references, contents)
    contents.equations = EquationExtractor().extract_from_sentences(
        contents.sentences, contents.sections
    )
    await _link_citations(contents, metadata, "reader-contract", llm_client=None)
    contents.finalize_text()

    source = replace(_input_file(), path=Path("reader_contract.pdf"), sha256="5e" * 32)
    paper = Paper(input_file=source, metadata=metadata, contents=contents)
    paper.extraction = extraction_block()
    return _export_paper_payload(paper)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _p_value(printed: str) -> dict:
    comparison = printed[0] if printed[0] in "<>" else "="
    return {"comparison": comparison, "value": float(printed.lstrip("<>="))}


def _p_values_in_cells(rows: list[list[str]]) -> list[dict]:
    """The cells of the p columns, row by row. The first row is the header."""
    header, *data = rows
    p_columns = [i for i, name in enumerate(header) if name.split(" / ")[-1] == "p"]
    return [_p_value(row[i]) for row in data for i in p_columns]


def _cited_bib_ids(export: dict) -> list[int]:
    return [x["target_id"] for x in export["xref"] if x["xref_type"] == "bib"]


def _readings(export: dict) -> dict:
    """Read the export as the format describes it, in the shape of the expected file."""
    listed = {row["bib_id"] for row in export["bib"]}
    cited = _cited_bib_ids(export)
    return {
        "tables": [
            {
                "table_id": table["table_id"],
                "label": table["label"],
                "header": table["contents"][0],
                "data_rows": len(table["contents"]) - 1,
                "p_values": _p_values_in_cells(table["contents"]),
            }
            for table in export["table"]
        ],
        "text_p_values": [
            _p_value(stat["comp"] + stat["rhs"]) for stat in export["stat"] if stat["lhs"] == "p"
        ],
        "references": [
            {
                "bib_id": row["bib_id"],
                "doi": row["doi"],
                "has_text_row": row["text_id"] is not None,
            }
            for row in export["bib"]
        ],
        "cited_bib_ids": sorted(listed.intersection(cited)),
        "citations_without_reference": sum(bib_id not in listed for bib_id in cited),
    }


async def test_the_example_is_what_bibr_writes():
    assert _strip_nondeterministic(await _export()) == _strip_nondeterministic(_load(EXAMPLE))


def test_the_example_gives_the_expected_readings():
    expected = _load(EXPECTED)
    del expected["about"]
    assert _readings(_load(EXAMPLE)) == expected


def test_header_rows_counts_rows_of_html():
    """bibr joins the printed header rows into one row of ``contents``.

    Per ``TableExport.html`` in Schema v13, a table continued across pages keeps
    one ``<table>`` element per printed piece (each with its printed header
    rows), while ``contents`` merges all pieces under a single flattened header.
    """
    tables = _load(EXAMPLE)["table"]
    assert [table["header_rows"] for table in tables] == [2, 1, 1]
    assert [len(re.findall(r"<table\b", table["html"])) for table in tables] == [1, 1, 2]
    for table in tables:
        pieces = len(re.findall(r"<table\b", table["html"]))
        html_rows = len(re.findall(r"<tr\b", table["html"]))
        assert html_rows - len(table["contents"]) == pieces * table["header_rows"] - 1


def test_the_example_exposes_common_misreadings():
    """Each of these mistakes must change a reading, or the example is no use."""
    export = _load(EXAMPLE)
    cited = set(_cited_bib_ids(export))

    # Taking ``header_rows`` rows of ``contents`` for the header loses a data row.
    sorting_times = export["table"][0]
    header, *data = sorting_times["contents"]
    skipped = [header, *data[sorting_times["header_rows"] - 1 :]]
    assert _p_values_in_cells(skipped) == _p_values_in_cells([header, *data])[1:]

    # Joining ``bib`` to ``text`` drops references, one of them cited.
    without_text_row = {row["bib_id"] for row in export["bib"] if row["text_id"] is None}
    assert without_text_row == {2, 3}
    assert without_text_row & cited == {2}

    # Taking every xref for a citation makes Table 3 a citation of reference 3.
    assert {xref["target_id"] for xref in export["xref"]} - cited == {3}


def _regenerate() -> None:
    """Rewrite ``valid/reader_contract.json`` (run this module)."""
    payload = asyncio.run(_export())
    EXAMPLE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    _regenerate()

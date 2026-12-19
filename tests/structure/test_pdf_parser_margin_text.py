"""Statements, footnotes and epigraphs the layout model boxed as page furniture."""

from __future__ import annotations

from bibr.structure.pdf_parser import PDFParser


def _region(index: int, label: str, content: str, y: int) -> dict:
    return {
        "index": index,
        "label": label,
        "native_label": label,
        "content": content,
        "bbox_2d": [80, y, 480, y + 20],
    }


def _page(n: int, *extra: dict) -> list[dict]:
    return [
        _region(0, "header", "Journal of Invented Studies", 40),
        _region(
            1, "text", f"Body paragraph on page {n} describing the procedure in some detail.", 200
        ),
        *extra,
        _region(
            9, "footer", f"Author et al. Journal of Invented Studies DOI: 10.9999/jis.{n}", 960
        ),
    ]


def _footnotes(pages: list[list[dict]]) -> list[str]:
    parser = PDFParser(pages)
    parser.parse()
    return [" ".join(record[0].split()) for record in parser._footnotes]


def test_a_column_foot_statement_labelled_footer_is_kept():
    statement = _region(
        5, "footer", "Competing interests. The authors report no competing interests.", 900
    )
    kept = _footnotes([_page(1), _page(2, statement), _page(3)])
    assert kept == ["Competing interests. The authors report no competing interests."]


def test_a_marked_footnote_and_an_unmarked_thanks_line_are_kept():
    marked = _region(5, "footer", "2 Word frequency counts every inflected form of the word.", 900)
    thanks = _region(6, "footer", "We thank the reviewers for suggesting this extra analysis.", 930)
    kept = _footnotes([_page(1, marked), _page(2, thanks), _page(3)])
    assert kept == [
        "2 Word frequency counts every inflected form of the word.",
        "We thank the reviewers for suggesting this extra analysis.",
    ]


def test_a_footnote_with_a_link_at_a_page_top_is_kept():
    link = _region(5, "header", "4Analysis code: https://github.com/example/tool", 60)
    assert _footnotes([_page(1), _page(2, link)]) == [
        "4Analysis code: https://github.com/example/tool"
    ]


def test_an_epigraph_labelled_header_is_kept():
    quote = _region(
        5, "header", "“A quoted line of verse that opens the paper and sets its theme.”", 70
    )
    assert _footnotes([_page(1, quote), _page(2)]) == [
        "“A quoted line of verse that opens the paper and sets its theme.”"
    ]


def test_running_heads_and_one_off_furniture_stay_furniture():
    licence = _region(
        5, "footer", "This is an open access article under the terms of the licence.", 930
    )
    dates = _region(
        6, "footer", "Received 3 March 2026; accepted 9 May 2026; published 1 June 2026.", 950
    )
    assert _footnotes([_page(1, licence, dates), _page(2), _page(3)]) == []

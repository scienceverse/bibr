"""A table caption at the top of a page, which the layout model boxes as a page header."""

import pytest

from bibr.structure.pdf_parser import PDFParser

_TABLE_HTML = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
_MORE_ROWS = "<table><tr><th>A</th><th>B</th></tr><tr><td>3</td><td>4</td></tr></table>"


def _region(label, content, bbox):
    return {"index": 0, "label": label, "native_label": label, "content": content, "bbox_2d": bbox}


def _parse(pages):
    parser = PDFParser(pages)
    contents = parser.parse()
    texts = [text for text, _, _, needs_seg, _ in parser._deferred_texts if needs_seg]
    parser.apply_segmentation(contents, [[text] for text in texts])
    parser.create_content_sections(contents)
    return parser, contents


@pytest.mark.parametrize(
    "caption",
    [
        "TABLE 4 | Illustrative quotations supporting Theme 3.",
        "TABLE 2 Quality assessment of TAS across selected facilities.",
        "Table 3. Search strategy for CINAHL and PubMed.",
    ],
)
def test_a_caption_boxed_as_a_page_header_captions_the_table_under_it(caption):
    """10.1111_hex.70997, 10.1111_jocn.70514, 10.3389_fpsyg.2026.1830779."""
    _parser, contents = _parse(
        [
            [
                _region("header", caption, [70, 40, 700, 55]),
                _region("table", _TABLE_HTML, [70, 62, 920, 700]),
                _region(
                    "text",
                    "Body text after the table, long enough to be prose.",
                    [70, 720, 920, 760],
                ),
            ]
        ]
    )
    assert [table.caption for table in contents.tables] == [caption]
    assert contents.tables[0].label is not None


def test_a_continued_caption_boxed_as_a_page_header_joins_the_table():
    """10.1111_hex.70997 page 7: "TABLE 2 | (Continued)" where the running head is."""
    _parser, contents = _parse(
        [
            [
                _region("figure_title", "TABLE 2 | Themes and quotations.", [70, 100, 700, 115]),
                _region("table", _TABLE_HTML, [70, 120, 920, 900]),
            ],
            [
                _region("header", "TABLE 2 | (Continued)", [70, 40, 240, 55]),
                _region("table", _MORE_ROWS, [70, 62, 920, 700]),
            ],
        ]
    )
    assert len(contents.tables) == 1
    assert contents.tables[0].label == "2"
    assert [part.page_number for part in contents.tables[0].parts] == [1, 2]


@pytest.mark.parametrize(
    "header",
    [
        "Journal of Clinical Nursing, 2026",
        "SMITH ET AL.",
        "Table of contents",
        "Tables and figures in health research 12 (2026) 100667",
    ],
)
def test_a_running_head_stays_page_furniture(header):
    parser, contents = _parse(
        [
            [
                _region("header", header, [70, 40, 700, 55]),
                _region("figure_title", "Table 1. The sample.", [70, 80, 700, 95]),
                _region("table", _TABLE_HTML, [70, 100, 920, 700]),
            ]
        ]
    )
    assert [table.caption for table in contents.tables] == ["Table 1. The sample."]
    assert header in " ".join(parser.detected_headers)


def test_a_header_that_reads_as_a_caption_on_a_page_without_a_table_stays_furniture():
    parser, contents = _parse(
        [
            [
                _region("header", "TABLE 2 | (Continued)", [70, 40, 240, 55]),
                _region(
                    "text",
                    "Body text on a page with no table, long enough to be prose.",
                    [70, 80, 920, 300],
                ),
            ]
        ]
    )
    assert contents.tables == []
    assert "TABLE 2 | (Continued)" in " ".join(parser.detected_headers)

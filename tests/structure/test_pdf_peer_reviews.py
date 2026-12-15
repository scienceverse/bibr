"""Published PDF review reports live alongside their article, outside its prose."""

import pytest

from bibr.structure.pdf_parser import PDFParser

_REFERENCES = [
    ("paragraph_title", "References"),
    ("reference_content", "Jones N. Evolution of photosynthesis. (2025)."),
]
_COVER = [
    ("doc_title", "Open Peer Review"),
    ("doc_title", "Current Peer Review Status:"),
    ("paragraph_title", "Version 2"),
]
_REPORT = [
    ("text", "Reviewer Report\u00a003 August 2026"),
    ("text", "https://doi.org/10.1000/referee.1"),
    ("text", "This is an open access peer review report."),
    ("text", "Consider sharing the code at https://example.org/archive."),
]


def _parse(*pages):
    parser = PDFParser(
        [
            [
                {
                    "index": i,
                    "label": label,
                    "content": text,
                    "bbox_2d": [60, 100 + 50 * i, 800, 124 + 50 * i],
                }
                for i, (label, text) in enumerate(page)
            ]
            for page in pages
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    return contents


def test_appended_reports_and_replies_are_separate_from_article_text_links_and_xrefs():
    contents = _parse(
        _REFERENCES,
        [("header", "Running title"), *_COVER, *_REPORT],
        [
            ("text", "Author Response 15 Sep 2026"),
            ("text", "We thank the reviewer and revised Figure 1."),
            ("text", "Reviewer Report 30 September 2026 https://doi.org/10.1000/referee.2"),
            ("text", "Methods are clear."),
            ("text", "https://doi.org/10.1000/another.article"),
        ],
    )

    assert [s.text for s in contents.sentences] == [_REFERENCES[1][1]]
    assert not contents.links
    assert not contents.xrefs
    assert [(r.review_type, r.date, r.doi) for r in contents.reviews] == [
        ("referee_report", "2026-08-03", "10.1000/referee.1"),
        ("author_response", "2026-09-15", None),
        ("referee_report", "2026-09-30", "10.1000/referee.2"),
    ]
    assert contents.reviews[0].url == _REPORT[1][1]
    assert [r.review_text_id for r in contents.review_texts] == [1, 2, 3, 4, 5]
    assert [(r.review_id, r.paragraph_id) for r in contents.review_texts] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 1),
        (3, 2),
    ]
    assert contents.review_texts[1].text == _REPORT[3][1]
    assert contents.review_texts[-1].text == "https://doi.org/10.1000/another.article"


@pytest.mark.parametrize(
    "pages",
    [
        [_COVER + _REPORT, _REFERENCES],
        [[("paragraph_title", "Methods")], _COVER + _REPORT],
        [_REFERENCES, _COVER + _REPORT[1:]],
        [_REFERENCES, _COVER + [_REPORT[0], _REPORT[3]]],
        [_REFERENCES, [("paragraph_title", "Appendix"), *_COVER, *_REPORT]],
        [_REFERENCES, _REPORT],
    ],
)
def test_status_panel_or_mention_in_appendix_does_not_remove_article_text(pages):
    contents = _parse(*pages)
    assert not contents.reviews
    assert not contents.review_texts
    assert any("Consider sharing" in s.text for s in contents.sentences)

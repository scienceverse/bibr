"""Tests for running-header detection in ``PDFParser._mark_running_headers``.

The layout model occasionally tags running headers (an author line at the top
of every page, a banner, a journal name) as ``doc_title`` or
``paragraph_title``. Without de-duplication these become section breaks and
swallow the body — see eyecolor.pdf, where a page-2 author-line ``doc_title``
swallowed the entire Introduction.
"""

import pytest

from bibr.structure.pdf_parser import PDFParser


def _heading(label: str, content: str, y: int = 100) -> dict:
    return {
        "label": label,
        "content": content,
        "bbox_2d": [50, y, 500, y + 30],
    }


def _text(content: str, y: int = 200) -> dict:
    return {
        "label": "text",
        "content": content,
        "bbox_2d": [50, y, 500, y + 50],
    }


def test_short_declaration_answers_are_body_text_even_when_repeated_at_page_edges():
    parser = PDFParser(
        [
            [
                _heading("paragraph_title", "Data availability", y=850),
                _text("Not applicable.", y=900),
            ],
            [
                _heading("paragraph_title", "Consent for publication", y=160),
                _text("Not applicable.", y=210),
                _heading("paragraph_title", "Funding", y=300),
                _heading("paragraph_title", "None", y=335),
            ],
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    headings = {section.section_id: section.header for section in contents.sections}
    assert [(headings[s.section_id], s.text) for s in contents.sentences] == [
        ("Data availability", "Not applicable."),
        ("Consent for publication", "Not applicable."),
        ("Funding", "None"),
    ]


def _rows_around_a_table_break(note: str, label: str) -> tuple[PDFParser, list[str]]:
    """The text of two pages whose table goes on over the page, with *note* between its parts."""
    table = "<table><tr><td>Reeds</td><td>12</td></tr></table>"
    parser = PDFParser(
        [
            [
                _heading("paragraph_title", "Results", y=100),
                _text("The width of the bank helps to determine which", y=140),
                {"label": "table", "content": table, "bbox_2d": [50, 300, 500, 850]},
                {"label": label, "content": note, "bbox_2d": [420, 856, 500, 870]},
            ],
            [
                {"label": "table", "content": table, "bbox_2d": [50, 100, 500, 400]},
                _text("birds nest there. Herons came first.", y=450),
            ],
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[t] for t in parser.assembler.segmentable_texts])
    return parser, [s.text for s in contents.sentences]


@pytest.mark.parametrize("label", ["text", "vision_footnote", "footnote", "paragraph_title"])
@pytest.mark.parametrize(
    "note",
    [
        "(Continues)",
        "(Continued )",
        "Continued...",
        "(table continues)",
        "[Continued on next page]",
        "(continued from the previous page)",
        "(Continued to the next page)",
        "(Continued on following page)",
        "(continua)",
        "(See figure on next page.)",
    ],
)
def test_a_note_that_a_table_goes_on_is_no_text_of_the_paper(note, label):
    """It cut the sentence that runs around the table in two."""
    parser, rows = _rows_around_a_table_break(note, label)
    assert rows == [
        "The width of the bank helps to determine which birds nest there. Herons came first."
    ]
    assert parser.detected_headers == [note]


@pytest.mark.parametrize(
    "text",
    ["The survey continues.", "Continued flooding is likely.", "See figure on the left."],
)
def test_a_sentence_about_something_that_goes_on_stays(text):
    parser, rows = _rows_around_a_table_break(text, "text")
    assert any(row.endswith(text) for row in rows)
    assert not parser.detected_headers


def test_front_declarations_do_not_join_to_publication_dates_or_keywords():
    rows = [
        "Received: 2 June 2024 | Accepted: 3 June 2025",
        "Funding: The Science Council, grant number 321",
        "Keywords: trust, health, community",
    ]
    parser = PDFParser([[_text(t, 125 + 70 * i) for i, t in enumerate(rows)]])
    contents = parser.parse()
    parser.apply_segmentation(contents, [[v] for v in parser.assembler.segmentable_texts])
    assert [s.text for s in contents.sentences] == rows


def _column_declaration(start, continuation, next_label, left=55):
    parser = PDFParser(
        [
            [
                {"label": "text", "content": start, "bbox_2d": [53, 780, 295, 886]},
                {"label": "text", "content": "RESEARCH ARTICLE", "bbox_2d": [315, 120, 600, 145]},
                _heading("doc_title", "A test of the method"),
                _text("The introduction starts here."),
            ],
            [
                {"label": "text", "content": continuation, "bbox_2d": [left, 110, left + 240, 178]},
                {"label": "text", "content": next_label, "bbox_2d": [55, 190, 295, 250]},
            ],
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    return contents.sentences


def test_author_sidebar_follows_its_column_onto_the_next_page():
    rows = _column_declaration(
        "Funding: The work received support from the",
        "Science Council (grant 42).",
        "Competing interests: None.",
    )
    (funding,) = [row for row in rows if "Science Council" in row.text]
    assert funding.text == "Funding: The work received support from the Science Council (grant 42)."
    assert [source.page_no for source in funding.provenance] == [1, 2]
    assert any(row.text == "Competing interests: None." and row.page_number == 2 for row in rows)


@pytest.mark.parametrize(
    ("start", "tail", "label", "left"),
    [
        ("Funding: None", "Further details.", "Competing interests: None.", 55),
        ("Funding: The Council", "Editor: Jane Doe.", "Data availability: Open.", 55),
        ("Funding: The Council", "Text in another column.", "Data availability: Open.", 470),
        ("Funding: The Council", "Some prose.", "The story continues.", 55),
    ],
)
def test_author_sidebar_never_eats_the_article_type_or_unrelated_text(start, tail, label, left):
    rows = _column_declaration(start, tail, label, left)
    assert any(row.text == start for row in rows)
    assert any(row.text == tail and row.page_number == 2 for row in rows)


def test_subsequent_doc_title_demoted_to_running_header():
    """First doc_title on page 1 is the title; later doc_titles are running headers."""
    pages = [
        [_heading("doc_title", "The Real Paper Title"), _text("Body of page 1.")],
        [_heading("doc_title", "Author A, Author B, Author C"), _text("Page 2 body.")],
        [_heading("doc_title", "Author A, Author B, Author C"), _text("Page 3 body.")],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    # Page-1 first doc_title (the real title) stays.
    assert (0, 0) not in parser._running_header_regions
    # Subsequent doc_titles are demoted.
    assert (1, 0) in parser._running_header_regions
    assert (2, 0) in parser._running_header_regions


def test_repeating_paragraph_title_demoted_via_multipage_heuristic():
    """Same heading text on multiple pages = running header."""
    pages = [
        [_heading("paragraph_title", "Journal of Examples")],
        [_heading("paragraph_title", "Journal of Examples")],
        [_heading("paragraph_title", "Methods")],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    # "Journal of Examples" appears on 2 pages → demoted on both.
    assert (0, 0) in parser._running_header_regions
    assert (1, 0) in parser._running_header_regions
    # "Methods" appears once → kept.
    assert (2, 0) not in parser._running_header_regions


def test_title_repeated_as_a_running_head_survives_on_page_one():
    """The printed title is not a running header just because it repeats."""
    title = "Serum Electrolyte Levels and Body Mass Index in Adults"
    pages = [
        [_heading("doc_title", title), _text("Body of page 1.")],
        [_heading("paragraph_title", title), _text("Page 2 body.")],
        [_heading("paragraph_title", title), _text("Page 3 body.")],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (0, 0) not in parser._running_header_regions
    assert (1, 0) in parser._running_header_regions
    assert (2, 0) in parser._running_header_regions


def test_repeated_page_one_furniture_stays_demoted():
    """The page-1 reprieve does not extend to banners, mastheads or copyright.

    These repeat on page 1 as well and are never the article title, so keeping
    the first occurrence would only hand front matter a spurious seed.
    """
    for banner in (
        "OPEN ACCESS",
        "Journal of Examples",
        "Copyright 2024 The Authors. All rights reserved.",
    ):
        pages = [
            [_heading("paragraph_title", banner), _text("Body of page 1.")],
            [_heading("paragraph_title", banner), _text("Page 2 body.")],
        ]
        parser = PDFParser(json_result=pages)
        parser._mark_running_headers()

        assert (0, 0) in parser._running_header_regions, banner
        assert (1, 0) in parser._running_header_regions, banner


def test_unique_paragraph_titles_kept():
    """Paragraph titles that appear once each are real section headings."""
    pages = [
        [_heading("doc_title", "The Title")],
        [
            _heading("paragraph_title", "Methods"),
            _heading("paragraph_title", "Results"),
        ],
        [_heading("paragraph_title", "Discussion")],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    # No subsequent doc_title and no repeats → nothing demoted.
    assert parser._running_header_regions == set()


def test_repeating_body_text_demoted_as_running_header():
    """A body-text region whose content repeats across pages is a running header.

    Regression: eyecolor.pdf's wide-letter-spaced running header
    ("Sexual imprinting & eye color DeBruine et al. preprint v.2") is tagged
    ``text`` by GLM-OCR, not a heading, so it bypassed the heading-only
    detection and leaked into the References block, corrupting segmentation.
    The banner sits in the top margin band, like real page furniture.
    """
    header = "Sexual imprinting & eye color DeBruine et al. preprint v.2"
    pages = [
        [
            _heading("paragraph_title", "References"),
            _text("Smith, J. (2020). A real reference. Journal of Examples, 1, 1-9."),
        ],
        [
            _text(header, y=40),
            _text("Jones, A. (2019). Another reference here. Journal of Things, 2, 10-20."),
        ],
        [
            _text(header, y=40),
            _text("Brown, B. (2018). A third reference here. Journal of Stuff, 3, 21-30."),
        ],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    # The repeated body-text header is demoted on every page it appears.
    assert (1, 0) in parser._running_header_regions
    assert (2, 0) in parser._running_header_regions
    # Unique reference body text is never demoted.
    assert (0, 1) not in parser._running_header_regions
    assert (1, 1) not in parser._running_header_regions
    assert (2, 1) not in parser._running_header_regions


def test_repeating_body_text_with_whitespace_noise_still_demoted():
    """Reflowed running headers (word-per-line / odd spacing) still de-dupe.

    The same header is OCR'd with different internal whitespace on different
    pages; whitespace-normalized comparison must still recognise the repeat.
    The banner sits in the top margin band, like real page furniture.
    """
    pages = [
        [_text("Running  Header\nWith Spacing", y=40)],
        [_text("Running Header With  Spacing", y=40)],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    assert (0, 0) in parser._running_header_regions
    assert (1, 0) in parser._running_header_regions


def test_long_repeated_body_block_not_demoted():
    """A long repeated body region is left alone — only short furniture is demoted.

    Guards against demoting a genuine repeated paragraph; furniture lines are
    short, real paragraphs are not.
    """
    long_para = (
        "This is a long body paragraph that, by some quirk of the source "
        "document, happens to appear verbatim on two different pages. It is "
        "far longer than any running header or page footer would ever be, so "
        "the running-header detector must not mistake it for page furniture."
    )
    pages = [[_text(long_para)], [_text(long_para)]]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()
    assert parser._running_header_regions == set()


def test_repeated_body_header_diverted_from_reference_content():
    """End-to-end: the repeated body-text header must not reach section content.

    The banner sits in the top margin band, like real page furniture.
    """
    header = "Sexual imprinting & eye color DeBruine et al. preprint v.2"
    pages = [
        [
            _heading("paragraph_title", "References"),
            _text("Smith, J. (2020). A real reference. Journal of Examples, 1, 1-9."),
        ],
        [
            _text(header, y=40),
            _text("Jones, A. (2019). Another reference here. Journal of Things, 2, 10-20."),
        ],
        [
            _text(header, y=40),
            _text("Brown, B. (2018). A third reference here. Journal of Stuff, 3, 21-30."),
        ],
    ]
    parser = PDFParser(json_result=pages)
    parser.parse()
    # Diverted to structural metadata, not body content.
    assert any("Sexual imprinting" in h for h in parser.detected_headers)
    # Absent from the deferred body text that becomes reference sentences.
    deferred = " ".join(t[0] for t in parser._deferred_texts)
    assert "Sexual imprinting" not in deferred


def test_full_parse_eyecolor_style_running_header_does_not_split_body():
    """End-to-end: a page-2 author-line doc_title should not become a section."""
    pages = [
        [
            _heading("doc_title", "Positive sexual imprinting for human eye color"),
            _text("DeBruine et al. preprint v.2"),
        ],
        [
            _heading("doc_title", "Lisa M. DeBruine, Benedict C. Jones, Anthony C. Little"),
            _text("Human romantic partners tend to have similar physical traits."),
            _text("This is the introduction body."),
        ],
        [_heading("paragraph_title", "METHODS"), _text("Method body sentence.")],
    ]
    parser = PDFParser(json_result=pages)
    contents = parser.parse()
    headers = [s.header for s in contents.sections]
    # The real title and METHODS should still appear.
    assert "Positive sexual imprinting for human eye color" in headers
    assert "METHODS" in headers
    # The author-line running header must NOT have become a section.
    assert "Lisa M. DeBruine, Benedict C. Jones, Anthony C. Little" not in headers


def test_repeated_mid_page_section_headings_are_not_running_headers():
    """Multi-study papers legitimately repeat Method/Results per study.

    Repetition alone used to demote them, deleting the headings and folding
    their body text into the preceding Study section — so the export had no
    METHODS and no RESULTS at all.
    """
    pages = [
        [_heading("paragraph_title", "Study 1", y=380), _text("Study 1 intro.", y=430)],
        [_heading("paragraph_title", "Method", y=300), _text("Study 1 method.", y=350)],
        [_heading("paragraph_title", "Results", y=300), _text("Study 1 results.", y=350)],
        [_heading("paragraph_title", "Study 2", y=380), _text("Study 2 intro.", y=430)],
        [_heading("paragraph_title", "Method", y=300), _text("Study 2 method.", y=350)],
        [_heading("paragraph_title", "Results", y=300), _text("Study 2 results.", y=350)],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert not parser._running_header_regions


def test_repeated_heading_in_the_margin_band_is_still_demoted():
    """The geometry gate must not stop demoting genuine page furniture."""
    pages = [
        [_heading("paragraph_title", "Journal of Examples", y=20), _text("Page 1 body.")],
        [_heading("paragraph_title", "Journal of Examples", y=20), _text("Page 2 body.")],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (0, 0) in parser._running_header_regions
    assert (1, 0) in parser._running_header_regions


def test_footer_band_repeats_are_demoted():
    pages = [
        [_text("Page 1 body.", y=300), _heading("paragraph_title", "Preprint 2026", y=940)],
        [_text("Page 2 body.", y=300), _heading("paragraph_title", "Preprint 2026", y=940)],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    # The page-1 occurrence keeps its existing title reprieve; the repeat in
    # the footer band is demoted.
    assert (1, 1) in parser._running_header_regions


def test_repeated_mid_column_body_sentence_is_not_a_running_header():
    """A short body sentence repeated mid-column on two pages stays in the body.

    Two-study papers legitimately repeat boilerplate (analysis notes, table
    notes) mid-column; repetition alone must not divert it to headers.
    """
    repeated = "All analyses were conducted in R (R Core Team, 2021)."
    pages = [
        [
            _heading("paragraph_title", "Method", y=300),
            _text(repeated, y=500),
            _text("Participants were 120 students.", y=560),
        ],
        [
            _heading("paragraph_title", "Method", y=300),
            _text(repeated, y=500),
            _text("Participants were 200 adults.", y=560),
        ],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (0, 1) not in parser._running_header_regions
    assert (1, 1) not in parser._running_header_regions


def test_repeated_mid_column_body_sentence_survives_full_parse():
    """End-to-end: the repeated mid-column sentence reaches the body text."""
    repeated = "All analyses were conducted in R (R Core Team, 2021)."
    pages = [
        [
            _heading("paragraph_title", "Method", y=300),
            _text(repeated, y=500),
            _text("Participants were 120 students.", y=560),
        ],
        [
            _heading("paragraph_title", "Method", y=300),
            _text(repeated, y=500),
            _text("Participants were 200 adults.", y=560),
        ],
    ]
    parser = PDFParser(json_result=pages)
    parser.parse()
    deferred = " ".join(t[0] for t in parser._deferred_texts)

    assert deferred.count(repeated) == 2
    assert repeated not in parser.detected_headers


def test_questions_and_answers_printed_in_two_places_are_text():
    """Rows that repeat together were taken for a chart legend printed with each figure."""
    rows = ["Did you see a heron today?", "Yes, from the bank", "No"]
    pages = [
        [_text("The survey for spring.", y=300), *_rows_at(rows, 541)],
        [_text("The survey for autumn.", y=300), *_rows_at(rows, 428)],
    ]
    parser = PDFParser(json_result=pages)
    parser.parse()

    assert not parser._running_header_regions
    text = " ".join(t[0] for t in parser._deferred_texts)
    assert [text.count(row) for row in rows] == [2, 2, 2]


def _rows_at(rows: list[str], y: int) -> list[dict]:
    return [_text(row, y=y + 60 * i) for i, row in enumerate(rows)]


@pytest.mark.parametrize(
    ("tops", "is_running_head"),
    [
        # The same height of two pages. A third place in the margin goes with them.
        ([40, 40], True),
        ([40, 45], True),
        ([40, 70, 40], True),
        ([870, 870], True),
        # At the top or bottom of a page by chance.
        ([40, 500], False),
        ([40, 870], False),
        ([870, 40], False),
        ([40, 46], False),
        ([500, 500], False),
        ([40, 500, 500], False),
    ],
)
def test_a_running_head_stands_at_the_same_height_of_two_pages(tops, is_running_head):
    row = "The authors have nothing to report."
    pages = [[_text(row, y=y), _text(f"Text of page {y}.", y=300)] for y in tops]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    places = {(page, 0) for page in range(len(tops))} if is_running_head else set()
    assert parser._running_header_regions == places


def test_two_places_on_one_page_are_no_running_head():
    row = "No, for this reason:"
    pages = [[_text(row, y=40), _text(row, y=42)], [_text(row, y=300)]]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert not parser._running_header_regions


def test_repeated_rows_without_a_box_are_running_heads():
    pages = [[{"label": "text", "content": "River Studies, preprint"}] for _ in range(2)]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert parser._running_header_regions == {(0, 0), (1, 0)}


@pytest.mark.parametrize("label", ["doc_title", "paragraph_title", "text"])
def test_a_title_page_printed_again_keeps_its_rows_on_the_first_page(label):
    """A manuscript can print its title page again before the supplement. The byline
    and the addresses count as repeated rows then, and were missing on both pages."""
    title = "Listening and Reading in Early School Years"
    byline = "Ana Lindqvist a,*, Bo Okafor b"
    address = "a Department of Psychology, University of Riverton"
    rows = [_text(byline, y=250), _text(address, y=320)]
    question = "How often do you read?"
    pages = [
        [_heading("doc_title", title, y=120), *rows, _text("Word count: 10472", y=530)],
        [_text("Children learn to read in several steps.", y=300), _text(question, y=400)],
        [_heading(label, title, y=120), *rows, _text(question, y=480)],
    ]
    parser = PDFParser(json_result=pages)
    parser.parse()

    assert {(0, 1), (0, 2), (1, 1), (2, 3)}.isdisjoint(parser._running_header_regions)
    assert {(2, 1), (2, 2)} <= parser._running_header_regions
    text = " ".join(t[0] for t in parser._deferred_texts)
    assert (text.count(byline), text.count(address)) == (1, 1)


def test_a_row_of_the_first_page_stays_below_another_title():
    row = "Please read this page first."
    pages = [
        [_heading("doc_title", "Reading in School", y=120), _text(row, y=400)],
        [_heading("doc_title", "The Questionnaire", y=300), _text(row, y=500)],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert {(0, 1), (1, 1)}.isdisjoint(parser._running_header_regions)


def _sidebar_pages(sidebar_heading: str) -> list[list[dict]]:
    """A magazine article: a boxed sidebar headed by a mid-page ``doc_title`` on page 3."""
    return [
        [
            _heading("doc_title", "Nudge Your Customers Toward Better Choices", y=80),
            _text("Defaults are the options a customer gets without acting.", y=200),
        ],
        [
            _heading("paragraph_title", "Mass Defaults", y=300),
            _text("Mass defaults apply to every customer alike.", y=350),
        ],
        [
            _text("Most firms set them once and never revisit them.", y=300),
            _heading("doc_title", sidebar_heading, y=538),
            _text("Sometimes the best default is no default at all.", y=600),
        ],
    ]


def test_mid_page_doc_title_on_a_later_page_is_a_sidebar_heading():
    """Every later-page doc_title used to be demoted, which dropped the sidebar
    heading and merged the sidebar into the section around it."""
    sidebar = "When No Default Is Your Best Option"
    parser = PDFParser(json_result=_sidebar_pages(sidebar))
    parser._mark_running_headers()

    assert (2, 1) not in parser._running_header_regions

    full = PDFParser(json_result=_sidebar_pages(sidebar))
    contents = full.parse()
    sidebar_section = next(s for s in contents.sections if s.header == sidebar)
    by_section = {text: section_id for text, _page, section_id, *_ in full._deferred_texts}
    assert by_section["Sometimes the best default is no default at all."] == (
        sidebar_section.section_id
    )
    assert by_section["Most firms set them once and never revisit them."] != (
        sidebar_section.section_id
    )


def test_later_page_doc_title_in_the_margin_band_stays_demoted():
    pages = _sidebar_pages("Harvard Business Review")
    pages[2][1] = _heading("doc_title", "Harvard Business Review", y=20)
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (2, 1) in parser._running_header_regions


def test_title_behind_a_cover_sheet_stays_demoted_mid_page():
    """A submission cover sheet prints the title; the article page repeats it mid-page."""
    pages = [
        [
            _heading("doc_title", "Supplier Opportunism in Buyer-Supplier NPD", y=150),
            _text("Manuscript ID DS-2026-0001. Manuscript type: Original Article.", y=300),
        ],
        [
            _heading("doc_title", "SUPPLIER OPPORTUNISM IN BUYER-SUPPLIER NPD:", y=420),
            _text("Collaborating with a supplier exposes the buyer to opportunism.", y=520),
        ],
    ]
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (1, 0) in parser._running_header_regions


def test_mid_page_doc_title_repeated_on_later_pages_stays_demoted():
    pages = _sidebar_pages("Author A, Author B, Author C")
    pages.append(
        [
            _heading("doc_title", "Author A, Author B, Author C", y=450),
            _text("Page 4 body.", y=520),
        ]
    )
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert {(2, 1), (3, 0)} <= parser._running_header_regions


def test_mid_page_copyright_doc_title_on_a_later_page_stays_demoted():
    pages = _sidebar_pages(
        "Copyright 2026 Harvard Business School Publishing. All rights reserved."
    )
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (2, 1) in parser._running_header_regions


_TRANSLATED_TITLE = "Mémoire de l’humidité du sol dans les pâturages d’altitude"


def _two_language_pages(record_rows: list[dict]) -> list[list[dict]]:
    """An article printed with its title and front matter again in a second language.

    Page 2 ends the body, then a mid-page ``doc_title`` heads *record_rows*.
    """
    return [
        [
            _heading("doc_title", "Soil Moisture Memory in Upland Pastures", y=150),
            _text("Ada Field and Ben Moor", y=200),
            {
                "label": "abstract",
                "content": "Pastures keep the moisture of a wet spring well into summer.",
                "bbox_2d": [50, 260, 500, 360],
            },
            _text("Upland pastures dry out late in the season.", y=420),
        ],
        [
            _text("We thank the farmers who let us sample their fields.", y=150),
            _heading("doc_title", _TRANSLATED_TITLE, y=420),
            *record_rows,
        ],
    ]


@pytest.mark.parametrize(
    "record_rows",
    [
        [
            _heading("paragraph_title", "Résumé", y=470),
            _text("Les pâturages gardent l’humidité d’un printemps humide.", y=500),
        ],
        [
            _text("Les pâturages gardent l’humidité d’un printemps humide.", y=470),
            _text("Mots-clés : sol · pâturage · été", y=560),
        ],
        [
            {
                "label": "abstract",
                "content": "Les pâturages gardent l’humidité d’un printemps humide.",
                "bbox_2d": [50, 470, 500, 560],
            }
        ],
        [
            _heading("paragraph_title", "A. Field", y=470),
            _text("Upland Soil Institute, Northtown. E-mail: a.field@example.org", y=500),
        ],
    ],
    ids=["abstract-heading", "keywords-lead-in", "abstract-region", "byline-e-mail"],
)
def test_later_page_title_heading_its_own_record_stays_demoted(record_rows):
    """Kept as a sidebar heading, the translated title opened a second title
    section and front matter could not choose between the two records."""
    parser = PDFParser(json_result=_two_language_pages(record_rows))
    parser._mark_running_headers()

    assert (1, 1) in parser._running_header_regions

    contents = PDFParser(json_result=_two_language_pages(record_rows)).parse()
    assert not any(s.header == _TRANSLATED_TITLE for s in contents.sections)


def test_sidebar_prose_that_mentions_an_abstract_keeps_its_heading():
    pages = _sidebar_pages("When No Default Is Your Best Option")
    pages[2][2] = _text("Abstract defaults rarely help a customer decide.", y=600)
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (2, 1) not in parser._running_header_regions


@pytest.mark.parametrize(
    "lead_in",
    [
        "キーワード：土壌・牧草地・夏",
        "摘 要",
        "キ ー ワ ー ド: 土壌",
        "Palabras claves: suelo, pastizal",
        "Schlüsselwörter: Boden · Weide",
    ],
    ids=["fullwidth-colon", "spaced-cjk-heading", "spaced-cjk-lead-in", "es-variant", "de-variant"],
)
def test_record_lead_in_forms_keep_the_title_demoted(lead_in):
    parser = PDFParser(json_result=_two_language_pages([_text(lead_in, y=470)]))
    parser._mark_running_headers()

    assert (1, 1) in parser._running_header_regions


def test_title_split_across_doc_title_regions_stays_demoted_whole():
    """The scan used to stop at the title's second region and keep the first."""
    pages = _two_language_pages(
        [
            _heading("doc_title", "dans les pâturages d’altitude", y=450),
            _heading("paragraph_title", "Résumé", y=490),
            _text("Les pâturages gardent l’humidité d’un printemps humide.", y=520),
        ]
    )
    pages[1][1] = _heading("doc_title", "Mémoire de l’humidité du sol", y=420)
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert {(1, 1), (1, 2)} <= parser._running_header_regions


def test_sidebar_heading_before_another_title_record_keeps_its_heading():
    """Only the doc_title rows directly after a title continue it."""
    pages = _two_language_pages(
        [
            _text("Sometimes the best default is no default at all.", y=470),
            _heading("doc_title", _TRANSLATED_TITLE, y=560),
            _heading("paragraph_title", "Résumé", y=600),
        ]
    )
    pages[1][1] = _heading("doc_title", "When No Default Is Your Best Option", y=420)
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert (1, 1) not in parser._running_header_regions
    assert (1, 3) in parser._running_header_regions


# A preprint server banner: the rights line plus the licence and DOI lines, one
# region of about 340 characters at the top of every page.
_PREPRINT_BANNER = (
    "Example preprint doi: https://doi.org/10.0000/2026.01.01.000001; this version posted "
    "January 1, 2026. The copyright holder for this preprint (which was not certified by "
    "peer review) is the author/funder, who has granted the server a license to display "
    "the preprint in perpetuity. It is made available under a CC-BY 4.0 International license."
)


def _banner(y1: int = 0, y2: int = 36) -> dict:
    return {"label": "text", "content": _PREPRINT_BANNER, "bbox_2d": [50, y1, 950, y2]}


def _banner_pages(banner_pages: set[int], *, y1: int = 0, y2: int = 36) -> list[list[dict]]:
    pages = [
        [_heading("doc_title", "A Cohort Study of Venous Disease", y=120)],
        [_heading("paragraph_title", "Data availability", y=300)],
        [_heading("paragraph_title", "References", y=300)],
    ]
    bodies = [
        "Participants were recruited from three hospitals.",
        "Data are available from the authors on request.",
        "Smith, J. (2020). A real reference. Journal of Examples, 1, 1-9.",
    ]
    for page_idx, page in enumerate(pages):
        if page_idx in banner_pages:
            page.insert(0, _banner(y1, y2))
        page.append(_text(bodies[page_idx], y=400))
    return pages


def test_long_preprint_banner_in_the_margin_band_is_demoted():
    """The banner is longer than the 200-character furniture cap, so it was
    never counted and its ``text``-labelled copies landed in the body."""
    assert len(_PREPRINT_BANNER) > 300
    parser = PDFParser(json_result=_banner_pages({1, 2}))
    parser._mark_running_headers()

    assert {(1, 0), (2, 0)} <= parser._running_header_regions

    full = PDFParser(json_result=_banner_pages({1, 2}))
    full.parse()
    deferred = " ".join(t[0] for t in full._deferred_texts)
    assert "copyright holder" not in deferred
    assert "Data are available from the authors on request." in deferred


def test_long_repeated_region_in_mid_page_is_kept():
    parser = PDFParser(json_result=_banner_pages({1, 2}, y1=400, y2=436))
    parser._mark_running_headers()

    assert not {(1, 0), (2, 0)} & parser._running_header_regions


def test_long_repeated_paragraph_reaching_into_the_band_is_kept():
    """A manuscript that prints its body twice: the same paragraph starts at the
    top of two pages, inside the band, and runs down the page."""
    parser = PDFParser(json_result=_banner_pages({1, 2}, y1=91, y2=437))
    parser._mark_running_headers()

    assert not {(1, 0), (2, 0)} & parser._running_header_regions


def test_long_band_region_on_one_page_only_is_kept():
    parser = PDFParser(json_result=_banner_pages({1}))
    parser._mark_running_headers()

    assert (1, 0) not in parser._running_header_regions


def test_long_repeated_region_without_geometry_is_kept():
    """A missing bbox falls back to demotion only for short rows."""
    pages = _banner_pages({1, 2})
    for page in (pages[1], pages[2]):
        page[0] = {"label": "text", "content": _PREPRINT_BANNER}
    parser = PDFParser(json_result=pages)
    parser._mark_running_headers()

    assert not {(1, 0), (2, 0)} & parser._running_header_regions


def _headed_pages(opening, heads):
    """A page with a title, then one page for each (label, content, x, y) at its top."""
    pages = [[_heading("doc_title", opening, y=60), _text("The opening text.")]]
    for number, (label, content, x, y) in enumerate(heads, start=2):
        head = {"label": label, "content": content, "bbox_2d": [x, y, x + 140, y + 15]}
        pages.append([head, _text(f"Body text of page {number} runs on.")])
    return pages


def _headers(pages):
    return [section.header for section in PDFParser(pages).parse().sections[1:]]


def test_running_head_boxed_as_a_heading_on_one_page_opens_no_section():
    """It opens a header or a caption at the same place of the other pages."""
    head = "Ford and Nadarevic"
    lines = f"{head} \r\nJournal of Cognition"
    pages = _headed_pages(
        "Memory for Faces",
        [
            ("paragraph_title", head, 738, 47),
            ("header", lines, 737, 46),
            ("figure_title", lines, 737, 47),
        ],
    )

    assert _headers(pages) == ["Memory for Faces"]


@pytest.mark.parametrize("name", ["The Doctrine of Good Faith", "Study 1"])
def test_heading_at_the_top_of_a_page_stays_when_later_running_heads_name_it(name):
    """The running head stands over the line where the text starts."""
    pages = _headed_pages(
        "Property and Public Power",
        [
            ("paragraph_title", name, 50, 70),
            ("header", name, 50, 45),
            ("header", name, 50, 45),
        ],
    )

    assert _headers(pages) == ["Property and Public Power", name]


def test_heading_printed_once_more_in_the_margin_stays():
    """A line on one other page is no running head."""
    pages = _headed_pages(
        "Memory for Faces",
        [("paragraph_title", "Faces in the wild", 50, 46), ("header", "Faces in the wild", 50, 46)],
    )

    assert _headers(pages) == ["Memory for Faces", "Faces in the wild"]


def test_title_behind_a_disclaimer_page_is_no_running_head():
    title = "Memory for Faces"
    pages = _headed_pages(
        "Disclaimer: This is an unedited manuscript.", [("doc_title", title, 50, 60)]
    )

    assert _headers(pages)[-1] == title


def test_title_in_the_place_of_the_running_heads_stays():
    title = "Memory for Faces"
    pages = _headed_pages(title, [("header", title, 50, 60), ("header", title, 50, 60)])

    assert _headers(pages) == [title]


def test_section_name_in_the_place_of_a_running_head_stays_a_heading():
    pages = _headed_pages(
        "Memory for Faces",
        [("paragraph_title", "Methods", 50, 46), *[("header", "Methods", 50, 46)] * 3],
    )

    assert _headers(pages) == ["Memory for Faces", "Methods"]


def test_copyright_line_is_not_a_heading():
    parser = PDFParser(
        [
            [_heading("doc_title", "Memory for Faces", y=80), _text("The opening text.")],
            [
                _heading("paragraph_title", "Additional information", y=200),
                _text("Correspondence should be addressed to the first author.", y=250),
                _heading("paragraph_title", "© The Author(s) 2026", y=700),
            ],
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])

    assert [section.header for section in contents.sections[1:]] == [
        "Memory for Faces",
        "Additional information",
    ]
    assert contents.sentences[-1].text == "© The Author(s) 2026"


@pytest.mark.parametrize(
    ("printed", "header", "answer"),
    [
        ("Acknowledgements None.", "Acknowledgements", "None."),
        ("Funding NA.", "Funding", "NA."),
        ("Funding information None", "Funding information", "None"),
        (
            "Ethical approval and consent to participate Not applicable.",
            "Ethical approval and consent to participate",
            "Not applicable.",
        ),
    ],
)
def test_answer_printed_behind_a_heading_is_its_text(printed, header, answer):
    parser = PDFParser(
        [
            [
                _heading("paragraph_title", printed, y=200),
                _heading("paragraph_title", "References", y=300),
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])

    assert [section.header for section in contents.sections[1:]] == [header, "References"]
    assert [(s.section_id, s.text) for s in contents.sentences] == [
        (contents.sections[1].section_id, answer)
    ]


@pytest.mark.parametrize(
    "printed",
    [
        "Reasons to choose None",
        "When Informed Consent Is Not Required",
        "ETHICS APPROVAL WAS NOT REQUIRED",
        "Funding not available",
        "Results Not Available",
    ],
)
def test_heading_that_ends_like_an_answer_is_left_alone(printed):
    contents = PDFParser([[_heading("paragraph_title", printed), _text("Body text.")]]).parse()

    assert [section.header for section in contents.sections[1:]] == [printed]


def _rows_of_a_page(sentences, boxed):
    """The rows of a page whose text holds ``sentences``, with one of them boxed as a heading."""
    parser = PDFParser(
        [
            [
                _heading("paragraph_title", "Introduction", y=70),
                _text(" ".join(sentences), y=110),
                _heading("paragraph_title", boxed, y=300),
                _text("The next paragraph runs on.", y=400),
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    return [sentence.text for sentence in contents.sentences]


def test_pull_quote_is_read_once():
    quote = (
        "Managers across every industry repeatedly overlook how small frontline teams adapt "
        "when strategy collides with daily reality."
    )
    rows = _rows_of_a_page(["First sentence here.", quote], quote)

    assert rows == [f"First sentence here. {quote}", "The next paragraph runs on."]


@pytest.mark.parametrize(
    "line",
    [
        "To what extent do early writers and later writers differ in their account of ownership?",
        "Hypothesis 2: Early writers and later writers do not differ in their account of ownership.",
        # Too short to be a quote; the text can hold the words by chance.
        "Data access.",
    ],
)
def test_line_over_its_own_text_is_kept_when_the_page_prints_it_before(line):
    rows = _rows_of_a_page(["We had two aims.", line], line)

    assert rows == [f"We had two aims. {line}", line, "The next paragraph runs on."]


def test_pull_quote_in_paragraph_title_is_not_duplicated_in_body_text():
    pull_quote = (
        "Managers across every industry repeatedly overlook how small frontline teams adapt "
        "when strategy collides with daily reality."
    )
    parser = PDFParser(
        [
            [
                {
                    "index": 0,
                    "label": "doc_title",
                    "content": "Magazine Feature Article",
                    "bbox_2d": [50, 20, 950, 60],
                },
                {
                    "index": 1,
                    "label": "paragraph_title",
                    "content": "Introduction",
                    "bbox_2d": [50, 70, 500, 100],
                },
                {
                    "index": 2,
                    "label": "text",
                    "content": f"First sentence here. {pull_quote}",
                    "bbox_2d": [50, 110, 550, 250],
                },
                {
                    "index": 3,
                    "label": "paragraph_title",
                    "content": pull_quote,
                    "bbox_2d": [600, 140, 950, 240],
                },
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [[t] for t in parser.assembler.segmentable_texts])

    occurrences = sum(pull_quote in sentence.text for sentence in contents.sentences)
    assert occurrences == 1


BOLD = (11.0, 7, True, False)  # points, weight, upright, centred


def _named_page(number: int, *boxes: tuple[str, int, tuple]) -> list[dict]:
    """A page of text with these headings: words, height on the page, type."""
    text = f"Page {number} of the text says what was done with the data."
    page = [
        _text(text, y=600),
        {**_text(f"Page {number}.", y=800), "_print_style": (10.0, 4, True)},
    ]
    headings = [
        {**_heading("paragraph_title", words, y=y), "_print_style": style}
        for words, y, style in boxes
    ]
    return sorted([*page, *headings], key=lambda region: region["bbox_2d"][1])


def _names(*pages: list[dict]) -> list[str]:
    contents = PDFParser(list(pages)).parse()
    return [section.header for section in contents.sections if section.level > 0]


def test_the_name_of_a_part_at_the_top_of_two_pages_is_no_running_head():
    """The parts of a second and third study have the names of the first one's."""
    name = "Coding of the answers"
    pages = [
        page
        for n, y in enumerate((60, 60, 300))
        for page in (
            _named_page(2 * n + 1, (f"Study {n + 1}", 200, BOLD)),
            _named_page(2 * n + 2, (name, y, BOLD)),
        )
    ]
    pages[3][1]["content"] = "Write to jane@example.org for the data."
    assert _names(*pages) == ["Study 1", name, "Study 2", name, "Study 3", name]


@pytest.mark.parametrize(
    ("style", "heights"),
    [
        ((8.0, 4, True, False), (60, 60)),  # not in the type of the headings
        (BOLD, (60, 60, 60)),  # at the same place of three pages
    ],
)
def test_a_running_head_boxed_as_a_heading_is_told_by_its_print_and_place(style, heights):
    pages = [
        _named_page(n, (f"Part {n}", 300, BOLD), ("Coding of answers", y, style))
        for n, y in enumerate(heights, start=2)
    ]
    first = _named_page(1, ("Part 1", 300, BOLD))
    assert "Coding of answers" not in _names(first, *pages)


def _text_page(number: int, top: int, bottom: int) -> list[dict]:
    """A page of text with a heading, and the heights at which its first and last box begin."""
    return [
        _text(f"Page {number} begins with this sentence.", y=top),
        {**_heading("paragraph_title", f"Part {number}", y=300), "_print_style": BOLD},
        _text(f"And page {number} ends with that one.", y=bottom),
    ]


@pytest.mark.parametrize("name", ["References", "Coding of answers"])
@pytest.mark.parametrize(
    ("top", "bottom", "heights", "stays"),
    [
        (60, 800, (60, 60), True),
        (66, 800, (60, 60), True),  # a box isn't drawn more exactly than that
        (100, 800, (60, 60), False),  # above the text of the other pages
        (60, 854, (880, 880), True),
        (60, 800, (880, 880), False),  # below it
        (60, 800, (60, 60, 60), False),  # at the same place of three pages
    ],
)
def test_a_heading_between_the_lines_can_have_a_type_of_its_own(name, top, bottom, heights, stays):
    """A supplement prints a second list of references, with a heading set like text."""
    pages = [_text_page(n, top, bottom) for n in range(1, 5)]
    pages += [_named_page(n, (name, y, (10.0, 4, True))) for n, y in enumerate(heights, start=5)]
    assert _names(*pages) == ["Part 1", "Part 2", "Part 3", "Part 4", *[name] * 2 * stays]


def test_a_repeated_heading_without_a_place_is_a_running_head():
    pages = [_text_page(n, 60, 800) for n in range(1, 5)]
    for page in pages[1:3]:
        page.insert(0, {**_heading("paragraph_title", "Coding of answers"), "bbox_2d": None})
    assert _names(*pages) == ["Part 1", "Part 2", "Part 3", "Part 4"]


def test_the_name_of_a_box_at_the_top_of_a_page_needs_the_type_of_a_heading():
    """The layout model calls it a title. The text after the box would count as part of it."""
    cover = [{**_heading("doc_title", "A study of made-up data", y=100), "_print_style": BOLD}]
    pages = [_text_page(n, 60, 800) for n in range(2, 6)]
    box = _named_page(6, ("What this study adds", 60, (10.0, 4, True)))
    box[0]["label"] = "doc_title"
    names = _names([*cover, _text("Jane Doe")], *pages, box)
    assert names == ["A study of made-up data", "Part 2", "Part 3", "Part 4", "Part 5"]


def test_running_heads_boxed_as_headings_are_no_lines_of_the_text():
    """Left and right pages have a head each, so no page has the same one as the next."""
    heads = ["Doe and Roe", "Answers in made-up data"] * 2
    pages = [_text_page(n, 100, 800) for n in range(1, 6)]
    for page, words in zip(pages[1:], heads, strict=True):
        page.insert(0, {**_heading("paragraph_title", words, y=60), "_print_style": (8.0, 4, True)})
    assert _names(*pages) == [f"Part {n}" for n in range(1, 6)]


@pytest.mark.parametrize("label", ["doc_title", "paragraph_title"])
@pytest.mark.parametrize(
    ("below", "stays"), [("The text begins here.", True), ("jane@example.org", False)]
)
def test_a_title_printed_again_over_the_text_stays_a_heading(label: str, below: str, stays: bool):
    title = "A study of made-up data"
    cover = [{**_heading("doc_title", title, y=100), "_print_style": BOLD}, _text("Jane Doe")]
    again = _named_page(3, (title, 60, BOLD))
    again[0]["label"] = label
    again.insert(1, _text(below, y=100))
    pages = [
        _named_page(2, ("Abstract", 60, BOLD)),
        again,
        _named_page(4, ("Method", 300, BOLD)),
        _named_page(5, ("Results", 300, BOLD)),
    ]
    names = [title, "Abstract", *[title] * stays, "Method", "Results"]
    assert _names(cover, *pages) == names


@pytest.mark.parametrize(
    ("styles", "below", "stays"),
    [
        ([BOLD], "These answers say more about made-up data.", True),
        # One heading in two boxes, the second one in the type of the text.
        ([BOLD, (10.0, 4, True)], "These answers say more about made-up data.", True),
        ([(10.0, 4, True), BOLD], "These answers say more about made-up data.", True),
        # The title in another language, larger than the headings.
        ([(16.0, 7, True, True)], "Nous avons posé des questions.", False),
        ([BOLD], "Summary: We asked about made-up data.", False),
    ],
)
def test_text_that_the_layout_model_takes_for_an_abstract_keeps_its_heading(styles, below, stays):
    page = _named_page(4)
    page[:0] = [
        {**_heading("doc_title", f"What part {n} means", y=200 + 40 * n), "_print_style": style}
        for n, style in enumerate(styles)
    ]
    page.insert(len(styles), {**_text(below, y=300), "label": "abstract"})
    names = _names(
        [_heading("doc_title", "A study of made-up data", y=100), _text("Jane Doe")],
        _named_page(2, ("Abstract", 60, BOLD), ("Method", 300, BOLD)),
        _named_page(3, ("Results", 300, BOLD)),
        page,
    )
    wanted = [f"What part {n} means" for n in range(len(styles))] if stays else []
    assert names == ["A study of made-up data", "Abstract", "Method", "Results", *wanted]

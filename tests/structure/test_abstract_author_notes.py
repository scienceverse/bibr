"""Author notes and key-message boxes printed beside the abstract (V4 layouts).

PP-DocLayoutV4 labels a Springer (Adis) author's address ``text`` and the bare
name ``paragraph_title``, where PP-DocLayoutV3 boxes both as footnotes; and it
labels a point of a BMJ key-messages box ``abstract``. None of them is
abstract text.
"""

import pytest

from bibr.structure.pdf_parser import PDFParser


def _region(label, content, top):
    return {"label": label, "content": content, "bbox_2d": [100, top, 900, top + 30]}


def _parse(pages):
    parser = PDFParser(pages)
    parser.parse()
    return parser


def _section_of(parser, needle):
    (entry,) = [e for e in parser.assembler.entries if needle in e.text]
    return next(s for s in parser.sections if s.section_id == entry.section_id)


def _in_text(parser, needle):
    return any(needle in e.text for e in parser.assembler.entries)


def _springer_page():
    return [
        _region("paragraph_title", "ABSTRACT", 100),
        _region("text", "Introduction: Dimethyl fumarate showed favorable benefit-risk.", 140),
        _region("text", "Methods: Randomized patients received DMF twice daily.", 180),
        _region(
            "text",
            "Supplementary Information The online version contains supplementary material "
            "available at https://doi.org/10.1007/s40120-023-00470-x.",
            220,
        ),
        _region("paragraph_title", "L. Amezcua", 260),
        _region(
            "text",
            "L. Amezcua Multiple Sclerosis Comprehensive Care Center, University of "
            "Southern California, Los Angeles, CA, USA",
            300,
        ),
        _region(
            "text",
            "A. A. Tahami Monfared (✉) · Q. Zhang Eisai Inc., 200 Metro Blvd, "
            "Nutley, NJ 07110, USA",
            340,
        ),
        _region("text", "Results: Of 1736 patients enrolled in ENDORSE, 125 were young.", 380),
        _region("text", "S. L. Shankar (&) 133 Boston Post Road, Weston, MA 02493, USA", 420),
    ]


def test_author_notes_inside_the_abstract_are_footnotes():
    parser = _parse([_springer_page()])

    assert _section_of(parser, "Randomized patients").header == "ABSTRACT"
    # The bare name opened no section, so the rest of the abstract stays in it.
    assert _section_of(parser, "1736 patients").header == "ABSTRACT"
    assert all(s.header != "L. Amezcua" for s in parser.sections)
    abstract_entries = [
        e.text
        for e in parser.assembler.entries
        if _section_of(parser, "Randomized patients").section_id == e.section_id
    ]
    assert not any("University" in t or "Eisai" in t or "Boston" in t for t in abstract_entries)
    assert not any("online version" in t for t in abstract_entries)
    footnotes = [text for text, *_ in parser._footnotes]
    assert any("Southern California" in t for t in footnotes)
    assert any("Eisai" in t for t in footnotes)
    assert any(t == "L. Amezcua" for t in footnotes)


def _article_with_box_under_the_abstract(box):
    return [
        [
            _region("doc_title", "Outcomes of dissection in older patients", 60),
            _region("abstract", "Conclusions Dissection may not provide a benefit.", 140),
            _region("text", "Keywords Neoplasms · Dissection · Recurrence", 180),
            _region("reference", box, 700),
        ],
        [
            _region("paragraph_title", "Introduction", 60),
            _region("text", "Dissection is sometimes omitted in older patients.", 100),
            _region("paragraph_title", "References", 400),
            _region("reference", "1. Smith J, Jones A. A trial. Lancet 2020; 1: 1-9.", 430),
        ],
    ]


def test_numbered_addresses_labelled_reference_do_not_open_the_reference_list():
    """The layout model reads numbered addresses under the abstract as a numbered list.

    The References section then opened on page 1, the printed heading joined it, and
    the addresses became the first references.
    """
    parser = _parse(
        _article_with_box_under_the_abstract(
            "1 Department of Surgery, Tohoku University, Sendai, Japan\r\n"
            "2 Department of Surgery, Tokai University, Isehara, Japan"
        )
    )

    assert not _in_text(parser, "Tohoku")
    assert any("Tohoku" in text for text, *_ in parser._footnotes)
    references = _section_of(parser, "A trial.")
    assert not references.header_is_synthetic
    assert [e.text for e in parser.assembler.entries if e.section_id == references.section_id] == [
        "1. Smith J, Jones A. A trial. Lancet 2020; 1: 1-9."
    ]


@pytest.mark.parametrize(
    ("box", "heading_follows"),
    [
        ("1. Brown K. Surgery at the University of Leeds. BMJ 2019; 2: 3-4.", True),
        ("1. Brown K. Surgery in older patients. BMJ; in press.", True),
        ("1. Brown K. Surgery in older patients. University of Leeds Press.", False),
    ],
    ids=["a year", "no institution", "no printed heading"],
)
def test_a_reference_under_the_abstract_still_opens_the_reference_list(box, heading_follows):
    pages = _article_with_box_under_the_abstract(box)
    if not heading_follows:
        pages[1] = [region for region in pages[1] if region["content"] != "References"]

    assert _section_of(_parse(pages), "Brown K").header == "References"


def test_a_lettered_heading_in_the_abstract_is_still_a_heading():
    parser = _parse(
        [
            [
                _region("paragraph_title", "Abstract", 100),
                _region("paragraph_title", "A. Background", 140),
                _region("text", "B. Methods were developed at the University of Leeds.", 180),
            ]
        ]
    )

    assert any(s.header == "A. Background" for s in parser.sections)
    assert _section_of(parser, "University of Leeds").header == "A. Background"


def test_name_led_text_outside_the_abstract_is_body_text():
    parser = _parse(
        [
            [_region("paragraph_title", "Methods", 100)],
            [
                _region(
                    "text",
                    "J. Smith Department of Psychology, University of Leeds, collected the data.",
                    100,
                )
            ],
        ]
    )

    assert _section_of(parser, "collected the data").header == "Methods"


def test_a_key_message_box_point_labelled_abstract_stays_in_the_box():
    parser = _parse(
        [
            [
                _region("paragraph_title", "ABSTRACT", 100),
                _region(
                    "abstract", "Background Current clinical rating scales miss symptoms.", 140
                ),
                _region("paragraph_title", "WHAT THIS STUDY ADDS", 180),
                _region("abstract", "Neuropsychiatric symptoms occur early on in FTD.", 220),
                _region("paragraph_title", "INTRODUCTION", 260),
                _region("text", "Frontotemporal dementia is a heterogeneous disease.", 300),
            ]
        ]
    )

    assert _section_of(parser, "rating scales").header == "ABSTRACT"
    assert _section_of(parser, "occur early on").header == "WHAT THIS STUDY ADDS"
    assert _in_text(parser, "occur early on")

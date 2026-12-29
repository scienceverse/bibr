"""Section-hint reuse matches printed aliases, not just the literal name.

A printed "Literature Cited" / "5 References" / "Bibliography" heading must
own the reference hint's entries instead of standing empty beside a synthetic
"References" section (and likewise "Abstract:" / a front-page "Summary" for
abstracts). The alias must be adjacent to the hint region: a later
"Summary", "Author summary" or "Supplementary references" is its own section.
"""

import pytest

from bibr.structure.pdf_parser import PDFParser


def _parse(pages):
    parser = PDFParser(pages)
    contents = parser.parse()
    return parser, contents


def _printed_sections(parser):
    return [s for s in parser.sections if s.section_id != 0]


def test_printed_alias_heading_owns_reference_entries():
    """Heading-first: alias headings reuse the hint section (no synthetic)."""
    for heading in (
        "Literature Cited",
        "5 References",
        "Bibliography",
        "References:",
        "Reference List",
    ):
        parser, _ = _parse(
            [
                [
                    {
                        "label": "paragraph_title",
                        "content": heading,
                        "bbox_2d": [100, 80, 900, 110],
                    },
                    {
                        "label": "reference_content",
                        "content": "Smith, J. (2020). A paper.",
                        "bbox_2d": [100, 150, 900, 200],
                    },
                ]
            ]
        )
        sections = _printed_sections(parser)
        assert len(sections) == 1, (heading, sections)
        assert sections[0].header == heading
        assert sections[0].header_is_synthetic is False
        entries = [e for e in parser.assembler.entries if "Smith" in e.text]
        assert len(entries) == 1
        assert entries[0].section_id == sections[0].section_id


def test_hint_first_alias_heading_reuses_hint_section():
    """Hint-first: a later alias heading joins the hint's section."""
    parser, _ = _parse(
        [
            [
                {
                    "label": "reference_content",
                    "content": "Smith, J. (2020). A paper.",
                    "bbox_2d": [100, 150, 900, 200],
                },
                {
                    "label": "paragraph_title",
                    "content": "Literature Cited",
                    "bbox_2d": [100, 80, 900, 110],
                },
                {
                    "label": "reference_content",
                    "content": "Jones, A. (2021). Other.",
                    "bbox_2d": [100, 210, 900, 260],
                },
            ]
        ]
    )
    sections = _printed_sections(parser)
    assert len(sections) == 1
    assert sections[0].header_is_synthetic is False
    assert {e.section_id for e in parser.assembler.entries} == {sections[0].section_id}


def test_printed_alias_heading_owns_abstract_entries():
    """Heading-first for abstracts: 'Abstract:' and 'Summary' own the hint."""
    for heading in ("Abstract:", "Summary"):
        parser, _ = _parse(
            [
                [
                    {
                        "label": "paragraph_title",
                        "content": heading,
                        "bbox_2d": [100, 80, 900, 110],
                    },
                    {
                        "label": "abstract",
                        "content": "We study things here.",
                        "bbox_2d": [100, 150, 900, 200],
                    },
                ]
            ]
        )
        sections = _printed_sections(parser)
        assert len(sections) == 1, (heading, sections)
        assert sections[0].header_is_synthetic is False


def test_unrelated_heading_does_not_capture_hint():
    """Guard: a hint still opens its own section past unrelated headings."""
    parser, _ = _parse(
        [
            [
                {
                    "label": "paragraph_title",
                    "content": "Discussion",
                    "bbox_2d": [100, 80, 900, 110],
                },
                {
                    "label": "reference_content",
                    "content": "Smith, J. (2020). A paper.",
                    "bbox_2d": [100, 150, 900, 200],
                },
            ]
        ]
    )
    sections = _printed_sections(parser)
    assert [(s.header, s.header_is_synthetic) for s in sections] == [
        ("Discussion", False),
        ("References", True),
    ]
    entries = [e for e in parser.assembler.entries if "Smith" in e.text]
    assert entries[0].section_id == sections[1].section_id


def _region(label, content, y):
    return {"label": label, "content": content, "bbox_2d": [100, y, 900, y + 30]}


def _headers(parser):
    return [s.header for s in _printed_sections(parser)]


def _entry_headers(parser):
    header = {s.section_id: s.header for s in parser.sections}
    return [(header[e.section_id], e.text) for e in parser.assembler.entries]


def test_discussion_summary_subsection_stays_out_of_the_abstract():
    """BMJ-style 'Discussion > Summary' after an abstract hint region."""
    parser, _ = _parse(
        [
            [
                _region("doc_title", "A Study of Things", 60),
                _region("abstract", "We studied things. They were interesting.", 100),
                _region("paragraph_title", "Introduction", 220),
                _region("text", "Things matter.", 250),
            ],
            [
                _region("paragraph_title", "Discussion", 60),
                _region("text", "We found effects.", 90),
                _region("paragraph_title", "Summary", 130),
                _region("text", "In summary, the main finding replicates.", 160),
            ],
        ]
    )
    assert "Summary" in _headers(parser)
    assert ("Summary", "In summary, the main finding replicates.") in _entry_headers(parser)


def test_author_summary_after_abstract_hint_is_its_own_section():
    """PLOS 'Author summary' directly after the abstract region."""
    parser, _ = _parse(
        [
            [
                _region("doc_title", "A Study of Things", 60),
                _region("abstract", "We studied things. They were interesting.", 100),
                _region("paragraph_title", "Author summary", 200),
                _region("text", "Plain-language: things are interesting to everyone.", 230),
                _region("paragraph_title", "Introduction", 300),
            ]
        ]
    )
    assert _headers(parser)[1:3] == ["Abstract", "Author summary"]
    assert (
        "Author summary",
        "Plain-language: things are interesting to everyone.",
    ) in _entry_headers(parser)


def test_summary_heading_after_abstract_hint_is_not_folded_in():
    """Hint-first: only a literal or 'abstract' alias reuses the abstract hint."""
    parser, _ = _parse(
        [
            [
                _region("doc_title", "A Study of Things", 60),
                _region("abstract", "We studied things.", 100),
                _region("paragraph_title", "Summary", 200),
                _region("text", "A lay summary follows.", 230),
            ]
        ]
    )
    assert "Summary" in _headers(parser)
    assert ("Summary", "A lay summary follows.") in _entry_headers(parser)


def test_supplementary_references_are_not_folded_into_references():
    """Hint-first: 'Supplementary references' right after the list stays apart."""
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "References", 60),
                _region("reference_content", "Smith, J. (2020). A paper.", 100),
                _region("paragraph_title", "Supplementary references", 200),
                _region("text", "Jones, A. (2021). Other.", 240),
            ]
        ]
    )
    assert _headers(parser) == ["References", "Supplementary references"]
    assert ("Supplementary references", "Jones, A. (2021). Other.") in _entry_headers(parser)


def test_non_adjacent_alias_heading_does_not_capture_a_later_hint():
    """Heading-first reuse needs the alias heading to be the current section."""
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "Literature Cited", 60),
                _region("text", "This list was compiled in 2020.", 100),
                _region("paragraph_title", "Appendix A", 200),
                _region("reference_content", "Smith, J. (2020). A paper.", 240),
            ]
        ]
    )
    assert [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)] == [
        ("Literature Cited", False),
        ("Appendix A", False),
        ("References", True),
    ]


def test_bilingual_resumen_does_not_take_the_english_abstract():
    """'Resumen' is not an alias: the English 'Abstract' heading keeps its text."""
    parser, _ = _parse(
        [
            [
                _region("doc_title", "Un estudio", 60),
                _region("paragraph_title", "Resumen", 100),
                _region("text", "Estudiamos cosas.", 130),
                _region("paragraph_title", "Abstract", 200),
                _region("abstract", "We studied things.", 230),
            ]
        ]
    )
    assert ("Abstract", "We studied things.") in _entry_headers(parser)
    assert ("Resumen", "Estudiamos cosas.") in _entry_headers(parser)


def test_alias_heading_does_not_reuse_a_hint_section_that_is_not_current():
    """Hint-first reuse needs the matching hint section itself to be current."""
    parser, _ = _parse(
        [
            [
                _region("reference_content", "Smith, J. (2020). A paper.", 60),
                _region("abstract", "We studied things.", 200),
                _region("paragraph_title", "Literature Cited", 300),
                _region("text", "Jones, A. (2021). Other.", 340),
            ]
        ]
    )
    assert ("Literature Cited", "Jones, A. (2021). Other.") in _entry_headers(parser)


def test_summary_heading_before_a_later_page_abstract_region_is_not_reused():
    """'Summary' names the abstract only on the front page."""
    parser, _ = _parse(
        [
            [_region("doc_title", "A Study of Things", 60), _region("text", "Body.", 100)],
            [
                _region("paragraph_title", "Summary", 60),
                _region("abstract", "We studied things again.", 100),
            ],
        ]
    )
    assert [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)][1:] == [
        ("Summary", False),
        ("Abstract", True),
    ]


def test_non_english_reference_heading_owns_the_reference_entries():
    """A printed "BIBLIOGRAFIA" holds the entries instead of standing empty (#108, #124)."""
    for heading in ("BIBLIOGRAFIA", "Literaturverzeichnis", "Riferimenti bibliografici"):
        parser, _ = _parse(
            [
                [
                    _region("paragraph_title", heading, 60),
                    _region("reference_content", "Rossi M. Adenomatosi polmonare. 1978.", 100),
                ]
            ]
        )
        assert [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)] == [
            (heading, False)
        ], heading


def test_front_page_abstract_heading_in_another_language_leaves_the_region_to_the_hint():
    """ "RIASSUNTO" does not take the abstract region: the synthetic twin holds
    it, and post-parse dedup keeps the populated section."""
    parser, _ = _parse(
        [
            [
                _region("doc_title", "Causa inconsueta di lesioni", 40),
                _region("paragraph_title", "RIASSUNTO", 100),
                _region("abstract", "In questa nota gli Autori descrivono un caso.", 130),
            ]
        ]
    )
    assert [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)][1:] == [
        ("RIASSUNTO", False),
        ("Abstract", True),
    ]


def _lancet_back_matter(contributors_text):
    return [
        [
            _region("paragraph_title", "Discussion", 60),
            _region("text", "The trial shows a benefit of radiotherapy.", 100),
            _region("paragraph_title", "Contributors", 700),
            _region("reference", contributors_text, 720),
        ],
        [
            _region("text", "(MP, MW, and DCW).", 60),
            _region("paragraph_title", "Declaration of interests", 200),
            _region("text", "MDJ has received consultancy fees.", 230),
            _region("paragraph_title", "References", 400),
            _region("reference_content", "1 Smith J, Jones A. A trial. Lancet 2020; 1: 1-9.", 430),
            _region("reference_content", "2 Brown K, et al. Another trial. BMJ 2021; 2: 3-4.", 470),
        ],
    ]


def test_back_matter_paragraph_labelled_reference_stays_in_its_section():
    """A "Contributors" paragraph the layout model labels ``reference`` (#124).

    It must not open the References section: the paragraph would become a
    bibliography entry and the reference list would move ahead of the
    remaining back matter.
    """
    parser, _ = _parse(
        _lancet_back_matter("The writing group members are listed in the byline. MDJ was the chief")
    )
    sections = _printed_sections(parser)
    assert [(s.header, s.header_is_synthetic) for s in sections] == [
        ("Discussion", False),
        ("Contributors", False),
        ("Declaration of interests", False),
        ("References", False),
    ]
    entries = _entry_headers(parser)
    assert ("Contributors", "(MP, MW, and DCW).") in entries
    assert any(h == "Contributors" and t.startswith("The writing group") for h, t in entries)
    assert [t for h, t in entries if h == "References"][0].startswith("1 Smith J")


def test_a_list_of_orcid_ids_labelled_reference_is_no_list_of_references():
    """The digits of an iD are no year ("1623"), so its box stays below "ORCID"."""
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "Discussion", 60),
                _region("text", "The trial shows a benefit of radiotherapy.", 100),
                _region("paragraph_title", "ORCID", 600),
                _region("reference_content", "Ada Kell http://orcid.org/0000-0002-1825-0097", 630),
                _region(
                    "reference_content",
                    "Bo Moss http://orcid.org/0009-0003-4901-8551\r\n"
                    "Cy Orr http://orcid.org/0000-0002-1623-\r\n1634",
                    660,
                ),
                _region("paragraph_title", "References", 720),
                _region(
                    "reference_content", "1 Smith J, Jones A. A trial. Lancet 2020; 1: 1.", 750
                ),
            ]
        ]
    )
    entries = _entry_headers(parser)
    ids = " ".join(text for header, text in entries if header == "ORCID")
    assert [name in ids for name in ("Ada Kell", "Bo Moss", "Cy Orr")] == [True] * 3
    assert [text[:9] for header, text in entries if header == "References"] == ["1 Smith J"]


def test_reference_region_with_entry_signals_still_opens_references():
    """A ``reference`` region that reads like entries keeps opening the References section."""
    parser, _ = _parse(_lancet_back_matter("1 Smith J, et al. An early trial. Lancet 2019; 1: 1."))
    headers = [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)]
    assert ("Contributors", False) in headers
    entries = _entry_headers(parser)
    assert not any(h == "Contributors" and t.startswith("1 Smith") for h, t in entries)


def _intervening_prose(*, supplement=False, heading="Cite this article"):
    cite = "Smith, J. (2022). Recommended citation. doi:10.1234/abc"
    paragraph = (
        "Each observer received the list in random order and recorded every response "
        "before advancing to the next item."
    )
    pages = [
        [
            *([_region("paragraph_title", heading, 60)] if heading else []),
            _region("reference_content", cite, 100),
            _region("text", "A Study of Tides", 200),
        ],
        [
            _region("paragraph_title", "Appendix A" if supplement else "Introduction", 60),
            _region("text", paragraph, 100),
            _region("text", paragraph + " This was the first study.", 230),
        ],
        [
            _region("paragraph_title", "Methods", 60),
            _region("text", paragraph + " The order varied.", 100),
            _region("text", paragraph + " No responses were missing.", 230),
        ],
        [
            _region("paragraph_title", "Références bibliographiques", 60),
            _region("reference_content", "Jones, K. (2021). Another article.", 100),
        ],
    ]
    return _parse(pages)[0], cite


def test_source_followed_by_main_article_does_not_open_the_reference_list():
    parser, cite = _intervening_prose()
    assert ("Cite this article", cite) in _entry_headers(parser)
    assert ("Références bibliographiques", "Jones, K. (2021). Another article.") in _entry_headers(
        parser
    )


def test_a_paper_that_opens_with_its_own_citation_does_not_open_with_its_references():
    """An accepted manuscript prints "Smith, J. (2022). ..." above its title."""
    parser, _cite = _intervening_prose(heading=None)
    assert [text for header, text in _entry_headers(parser) if "éférences" in header] == [
        "Jones, K. (2021). Another article."
    ]
    assert [s.header for s in _printed_sections(parser)] == [
        "Introduction",
        "Methods",
        "Références bibliographiques",
    ]


def test_appendix_with_its_own_methods_does_not_displace_earlier_references():
    parser, cite = _intervening_prose(supplement=True)
    assert ("Cite this article", cite) not in _entry_headers(parser)


@pytest.mark.parametrize(
    "link",
    [
        "https://www.norland.example/doi/abs/10.1234/56",
        "DOI: 10.1234/shelf.56",
        "tides-of-the-shelf.html Accessed 28 August 2023",
    ],
)
def test_a_web_address_labelled_heading_does_not_end_the_reference_list(link):
    entries = [
        "Kell, A. (2019). Dunes. Shelf Letters, 1, 1-9.",
        "Moss, B. (2020). Tides. Shelf Letters, 2, 1-9.",
    ]
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "References", 60),
                _region("reference_content", entries[0], 100),
                _region("paragraph_title", link, 130),
                _region("text", entries[1], 160),
            ]
        ]
    )
    assert [s.header for s in _printed_sections(parser)] == ["References"]
    text = " ".join(text for header, text in _entry_headers(parser) if header == "References")
    assert [part in text for part in (*entries, link)] == [True] * 3


def test_reference_region_without_a_later_printed_heading_opens_references():
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "Discussion", 60),
                _region("reference_content", "Smith J, Jones A. A paper on trials", 100),
            ]
        ]
    )
    assert [(s.header, s.header_is_synthetic) for s in _printed_sections(parser)] == [
        ("Discussion", False),
        ("References", True),
    ]


def test_empty_reference_region_after_a_singular_reference_heading_opens_references():
    """A printed "Reference" heading names the list even though it classifies as nothing.

    osf_p736e: the list runs from a singular "Reference" heading over five pages,
    an empty ``reference`` region opens each later page, and the supplement prints
    its own "References" much later. The region must open the References section
    instead of being read as prose of "Reference"; otherwise the list stays untyped
    and only the supplement's references are parsed.
    """
    parser, _ = _parse(
        [
            [
                _region("paragraph_title", "Acknowledgments", 60),
                _region("text", "The authors thank the participants.", 100),
                _region("paragraph_title", "Reference", 200),
                _region(
                    "text",
                    "Areh, I., & Umek, P. (2007). Predicting recall. Studia Psychologica.",
                    240,
                ),
            ],
            [
                _region("reference", "", 40),
                _region("text", "Evans, J. R., & Fisher, R. P. (2011). Eyewitness memory.", 60),
                _region("paragraph_title", "Data Availability Statement", 300),
                _region("text", "This research is part of a larger project.", 340),
            ],
            [
                _region("paragraph_title", "Supplementary Material", 60),
                _region("text", "Additional analyses follow.", 100),
                _region("paragraph_title", "References", 400),
                _region("text", "Ashton, M. C., & Lee, K. (2009). The HEXACO-60.", 440),
            ],
        ]
    )
    # The supplement's printed "References" takes over the section the region opened.
    assert _headers(parser) == [
        "Acknowledgments",
        "Reference",
        "References",
        "Data Availability Statement",
        "Supplementary Material",
    ]
    entries = _entry_headers(parser)
    assert ("References", "Evans, J. R., & Fisher, R. P. (2011). Eyewitness memory.") in entries
    assert not any(h == "Reference" and t.startswith("Evans") for h, t in entries)


def _abstract_page(extra=()):
    return [
        {"label": "paragraph_title", "content": "Abstract", "bbox_2d": [100, 300, 900, 330]},
        {
            "label": "abstract",
            "content": "Young children struggle in situations involving mere possibility.",
            "bbox_2d": [100, 340, 900, 500],
        },
        *extra,
    ]


def _section_of(parser, needle):
    (entry,) = [e for e in parser.assembler.entries if needle in e.text]
    return next(s for s in parser.sections if s.section_id == entry.section_id)


def test_an_abstract_continued_on_the_next_page_stays_in_the_abstract():
    parser, _ = _parse(
        [
            _abstract_page(),
            [
                {
                    "label": "abstract",
                    "content": "Conclusion. The effect held in every age group.",
                    "bbox_2d": [100, 80, 900, 200],
                }
            ],
        ]
    )

    assert _section_of(parser, "every age group").header == "Abstract"


@pytest.mark.parametrize("heading", ["Introduction", "Boats and lakes"])
def test_a_region_labelled_abstract_pages_later_is_body_text(heading):
    parser, _ = _parse(
        [
            _abstract_page(),
            [
                {
                    "label": "paragraph_title",
                    "content": heading,
                    "bbox_2d": [100, 80, 900, 110],
                },
                {
                    "label": "text",
                    "content": "Reasoning about possibility develops slowly in childhood.",
                    "bbox_2d": [100, 120, 900, 300],
                },
            ],
            [
                {
                    "label": "abstract",
                    "content": "This leads to the novel prediction that representing identity matters.",
                    "bbox_2d": [100, 80, 900, 200],
                }
            ],
        ]
    )

    assert _section_of(parser, "mere possibility").header == "Abstract"
    assert _section_of(parser, "novel prediction").header == heading


@pytest.mark.parametrize(
    "headings",
    [
        ["Introduction"],
        ["1. Introduction"],
        # The title a second time, as APA style asks for.
        ["How children learn to count boats"],
        ["How children learn to count boats", "Introduction"],
        ["Introduction", "Counting by eye"],
    ],
)
def test_text_labelled_abstract_below_the_introduction_belongs_to_its_heading(headings):
    title = {
        "label": "doc_title",
        "content": "How children learn to count boats",
        "bbox_2d": [100, 80, 900, 130],
    }
    # The layout model can find the abstract where no heading is printed.
    for abstract in (_abstract_page(), _abstract_page()[1:]):
        parser, _ = _parse(
            [
                [title, *abstract],
                [
                    *(
                        {
                            "label": "paragraph_title",
                            "content": heading,
                            "bbox_2d": [100, 150 + 40 * row, 900, 180 + 40 * row],
                        }
                        for row, heading in enumerate(headings)
                    ),
                    {
                        "label": "abstract",
                        "content": "Reasoning about possibility develops slowly in childhood.",
                        "bbox_2d": [100, 240, 900, 400],
                    },
                ],
            ]
        )

        assert _section_of(parser, "mere possibility").header == "Abstract"
        assert _section_of(parser, "develops slowly").header == headings[-1]


_LONG_TITLE = "How the children of two small towns learn to count boats"


@pytest.mark.parametrize(
    ("title", "label", "heading", "section"),
    [
        # The authors were read as a part of the title, or its last line was not.
        (f"{_LONG_TITLE} Jane Doe1, John Roe2", "paragraph_title", _LONG_TITLE, _LONG_TITLE),
        (_LONG_TITLE, "paragraph_title", f"{_LONG_TITLE} and ships on lakes", None),
        # The layout model took a heading for a title.
        (_LONG_TITLE, "doc_title", "What teachers can do", "What teachers can do"),
        (_LONG_TITLE, "paragraph_title", "What teachers can do", "Abstract"),
    ],
)
def test_text_labelled_abstract_below_a_title_belongs_to_it(title, label, heading, section):
    bold = (11.0, 7, True, False)
    names = ("Methods", "Results")
    parser, _ = _parse(
        [
            [
                {"label": "doc_title", "content": title, "bbox_2d": [100, 80, 900, 130]},
                *_abstract_page(),
            ],
            [
                {
                    "label": label,
                    "content": heading,
                    "bbox_2d": [100, 150, 900, 180],
                    "_print_style": bold,
                },
                {
                    "label": "abstract",
                    "content": "Reasoning about possibility develops slowly in childhood.",
                    "bbox_2d": [100, 240, 900, 400],
                },
            ],
            [
                region
                for row, name in enumerate(names)
                for region in (
                    {
                        "label": "paragraph_title",
                        "content": name,
                        "bbox_2d": [100, 150 + 200 * row, 900, 180 + 200 * row],
                        "_print_style": bold,
                    },
                    {
                        "label": "text",
                        "content": f"The {name.lower()} stand here. They are short.",
                        "bbox_2d": [100, 200 + 200 * row, 900, 300 + 200 * row],
                    },
                )
            ],
        ]
    )

    assert _section_of(parser, "mere possibility").header == "Abstract"
    assert _section_of(parser, "develops slowly").header == (section or heading)


def test_the_background_of_an_abstract_does_not_open_the_text():
    heading, body = _abstract_page()
    parser, _ = _parse(
        [
            [
                heading,
                {
                    "label": "paragraph_title",
                    "content": "Background",
                    "bbox_2d": [100, 332, 900, 338],
                },
                body,
                {
                    "label": "paragraph_title",
                    "content": "Conclusion",
                    "bbox_2d": [100, 520, 900, 550],
                },
                {
                    "label": "text",
                    "content": "They learn to do so late.",
                    "bbox_2d": [100, 560, 900, 590],
                },
            ],
            [
                {
                    "label": "abstract",
                    "content": "Key point: The effect held in every age group.",
                    "bbox_2d": [100, 80, 900, 200],
                }
            ],
        ]
    )

    assert _section_of(parser, "learn to do so").header == "Conclusion"
    assert _section_of(parser, "every age group").header == "Abstract"


async def test_printed_riassunto_owns_summary_without_synthetic_abstract():
    """The layout region under "RIASSUNTO" opened an "Abstract" of its own; the empty
    printed heading lost its type to it (#108)."""
    from bibr.clients.skipped import SkippedLlmClient
    from bibr.config import snapshot_settings
    from bibr.paper_contents import CanonicalSection
    from bibr.pipeline.stages.post_parse import (
        _attach_front_matter_resolution,
        _classify_sections,
        _normalize_section_structure,
    )

    summary = "Gli autori descrivono un raro caso clinico di iperplasia bronchiale focale."
    parser, contents = _parse(
        [
            [
                _region("doc_title", "Causa rara di noduli polmonari: uno studio clinico", 40),
                _region("paragraph_title", "RIASSUNTO", 100),
                _region("abstract", summary, 140),
                _region("paragraph_title", "DISCUSSIONE E CONCLUSIONI", 300),
                _region("text", "Il quadro clinico conferma i rilievi della letteratura.", 340),
            ]
        ]
    )
    texts = [text for text, _, _, needs_seg, _ in parser._deferred_texts if needs_seg]
    parser.apply_segmentation(contents, [[text] for text in texts])
    parser.create_content_sections(contents)

    settings = snapshot_settings()
    await _classify_sections(contents, None, no_llm=True, llm_client=None, settings=settings)
    _attach_front_matter_resolution(contents, metadata_llm_active=False, settings=settings)
    await _normalize_section_structure(
        contents,
        no_llm=False,
        llm_client=SkippedLlmClient(),
        file_hash="riassunto-case",
        settings=settings,
    )

    abstracts = [
        section
        for section in contents.sections
        if section.level > 0 and section.section_type == CanonicalSection.ABSTRACT
    ]
    assert len(abstracts) == 1
    assert abstracts[0].header == "RIASSUNTO"
    assert abstracts[0].header_is_synthetic is False
    assert summary in contents.sections_text.get(abstracts[0].section_id, "")
    assert not any(
        section.header_is_synthetic and section.header == "Abstract"
        for section in contents.sections
    )


@pytest.mark.parametrize(
    "printed, extra",
    [
        ("Graphical abstract", None),
        ("Significance Statement", None),
        # A second printed heading: the text can be either one's.
        ("RESUMEN", "abstract"),
        # The printed heading does not stand empty.
        ("RESUMEN", "figure"),
        ("RESUMEN", "subsection"),
        ("RESUMEN", "between"),
    ],
)
def test_the_abstract_keeps_its_name_when_the_empty_heading_is_not_its_own(printed, extra):
    from bibr.paper_contents import CanonicalSection, PaperContents, PaperFigure, PaperSection
    from bibr.pipeline.stages.post_parse import _join_empty_heading

    abstract = CanonicalSection.ABSTRACT
    sections = [
        PaperSection(1, printed, 1, 0, abstract, 1.0, "exact_alias"),
        PaperSection(2, "Abstract", 1, 0, abstract, 1.0, "exact_alias", header_is_synthetic=True),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    contents = PaperContents(sentences=[], sections=sections, tables=[], links=[], sections_text={})
    if extra == "abstract":
        sections.insert(2, PaperSection(4, "ABSTRACT", 1, 0, abstract, 1.0, "exact_alias"))
    elif extra == "figure":
        contents.figures = [PaperFigure(1, 5, None, "Fig. 1", _body_section_id=1)]
    elif extra == "subsection":
        sections[2].parent_section_id = 1
    elif extra == "between":
        sections.insert(1, sections.pop())
    before = [(s.section_id, s.header) for s in sections]

    _join_empty_heading(contents, {2, 3})

    assert [(s.section_id, s.header) for s in contents.sections] == before


@pytest.mark.parametrize(
    ("printed", "populated", "joined"),
    [
        ("1. Introduction", {2, 3}, True),
        ("Einleitung", {2, 3}, True),
        # Text of its own, or the heading of another part.
        ("1. Introduction", {1, 2, 3}, False),
        ("Theoretical background", {2, 3}, False),
    ],
)
def test_a_supplied_introduction_takes_the_empty_heading_above_it(printed, populated, joined):
    from bibr.paper_contents import (
        CanonicalSection,
        PaperContents,
        PaperSection,
        PaperURLLink,
        RegionSummary,
    )
    from bibr.pipeline.stages.post_parse import _join_empty_heading

    intro = CanonicalSection.INTRODUCTION
    sections = [
        PaperSection(1, printed, 1, 0, intro, 1.0, "exact_alias"),
        PaperSection(2, "Introduction", 1, 0, intro, 0.9, "positional", header_is_synthetic=True),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    contents = PaperContents(sentences=[], sections=sections, tables=[], links=[], sections_text={})
    # The heading is a region of the page, and can be a link itself.
    contents.links = [PaperURLLink("https://example.org", 1)]
    contents.region_summaries = [RegionSummary(1, 0, "paragraph_title", None, section_id=1)]

    _join_empty_heading(contents, populated)

    held = [item.section_id for item in (*contents.links, *contents.region_summaries)]
    assert held == ([2, 2] if joined else [1, 1])
    got = [(s.section_id, s.header, s.header_is_synthetic) for s in contents.sections[:-1]]
    supplied = (2, "Introduction", True)
    assert got == ([(2, printed, False)] if joined else [(1, printed, False), supplied])

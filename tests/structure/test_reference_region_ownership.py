"""Reference layout ownership regressions using synthetic page fragments."""

from __future__ import annotations

import pytest


def _region(index: int, label: str, content: str, bbox: list[int]) -> dict:
    return {
        "index": index,
        "native_label": label,
        "label": label,
        "content": content,
        "bbox_2d": bbox,
    }


def _parse(pages: list[list[dict]]):
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(pages)
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])
    return contents


def _section_texts(contents, header: str) -> list[str]:
    section_ids = {section.section_id for section in contents.sections if section.header == header}
    return [sentence.text for sentence in contents.sentences if sentence.section_id in section_ids]


def test_aggregate_over_running_header_and_text_labelled_entries_yields_each_source_once():
    rows = [
        "Clark, J. (2012). First study. Journal of Testing, 2, 10.",
        "Hayes, R. (2017). Second study. Journal of Testing, 4, 12.",
        "Rao, C. (2024). Third study. Journal of Testing, 9, 14.",
    ]
    header = "Journal of Testing | Volume 8 | https://example.org/issue"
    contents = _parse(
        [
            [_region(0, "paragraph_title", "References", [60, 800, 250, 830])],
            [
                _region(0, "header", header, [60, 10, 880, 70]),
                _region(1, "reference", header + "\n" + "\n".join(rows), [60, 30, 880, 550]),
                *[
                    _region(i + 2, "text", row, [60, 100 + 120 * i, 880, 200 + 120 * i])
                    for i, row in enumerate(rows)
                ],
            ],
        ]
    )
    assert _section_texts(contents, "References") == rows
    assert not any("example.org" in row.text for row in contents.sentences)
    assert any("example.org" in row for row in contents.detected_headers)


def test_text_boxes_in_a_reference_rectangle_require_independent_bibliographic_cues():
    rows = [
        f"Observations in {year} suggested that confidence was increasing."
        for year in (2014, 2016, 2018)
    ]
    contents = _parse(
        [
            [
                _region(0, "reference", "\n".join(rows), [60, 30, 880, 550]),
                *[
                    _region(i + 1, "text", row, [60, 100 + 120 * i, 880, 200 + 120 * i])
                    for i, row in enumerate(rows)
                ],
            ]
        ]
    )
    assert any("2014" in s.text and "2018" in s.text for s in contents.sentences)


@pytest.mark.parametrize(
    ("note", "header"),
    [
        ("© 2025 The Authors. See https://creativecommons.org/licenses/by/4.0/.", "Copyright"),
        ("This is an open-access article distributed under the terms of CC BY.", "Copyright"),
        ("Corresponding author: Alex Smith, University of Oslo.", "Author information"),
        (
            "Alex Smith is a researcher at the lab. https://orcid.org/0000-0001-2345-6789",
            "Author information",
        ),
    ],
)
def test_publisher_and_author_notes_leave_the_reference_list(note, header):
    source = "Brown, D. (2007). Copyright and open access journals. Journal of Testing, 6, 9."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [50, 20, 200, 80]),
                _region(1, "reference_content", source, [50, 100, 900, 200]),
                _region(2, "text", note, [50, 250, 900, 380]),
            ]
        ]
    )
    assert _section_texts(contents, "References") == [source]
    assert _section_texts(contents, header) == [note]


@pytest.mark.parametrize(
    "source",
    [
        "Copyright law in Canada. (2022). Journal of Testing, 7, 45.",
        "Rao, C. (2019). Creative Commons. https://creativecommons.org/licenses/by/4.0/.",
        "Alex Smith is a researcher. (2012). Paper presented at the Forum.",
        "Corresponding author effects on peer review. (2023).",
    ],
)
def test_citations_containing_ownership_or_author_terms_remain_sources(source):
    from bibr.structure.reference_boundaries import terminal_reference_header

    assert terminal_reference_header(source) is None


def test_endnotes_keep_reference_children_and_bibliography_drops_page_envelopes():
    pages = [
        [
            _region(0, "paragraph_title", "Endnotes", [100, 100, 300, 130]),
            _region(1, "reference", "1 First note.\n2 Second note.", [100, 150, 900, 240]),
            _region(2, "reference_content", "1 First note.", [100, 150, 900, 190]),
            _region(3, "reference_content", "2 Second note.", [100, 195, 900, 240]),
        ],
        [
            _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
            _region(
                1,
                "reference",
                "Lau, Ernst 1927. A.\nLipmann, Otto 1907. B.",
                [100, 150, 900, 260],
            ),
            _region(
                2,
                "reference_content",
                "Lau, Ernst 1927. A.",
                [100, 150, 900, 200],
            ),
            _region(
                3,
                "reference_content",
                "Lipmann, Otto 1907. B.",
                [100, 205, 900, 260],
            ),
        ],
    ]

    contents = _parse(pages)

    assert _section_texts(contents, "Endnotes") == ["1 First note.", "2 Second note."]
    assert _section_texts(contents, "References") == [
        "Lau, Ernst 1927. A.",
        "Lipmann, Otto 1907. B.",
    ]
    assert len(contents.region_summaries) == 8
    assert [summary.label for summary in contents.region_summaries].count("reference") == 2


def test_reference_envelope_without_children_remains_text_source():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(
                    1,
                    "reference",
                    "Lau, Ernst 1927. The sole detected reference.",
                    [100, 150, 900, 240],
                ),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "Lau, Ernst 1927. The sole detected reference."
    ]


def _numbered_columns():
    page = []
    entries = [f"{i}. A. Author. Paper {i}. J Clin 5, 120–128 (2021)." for i in range(1, 7)]
    for i, entry in enumerate(entries):
        x = 70 if i < 3 else 520
        y = 520 + (i % 3) * 70
        if i == 3:
            page.append(
                _region(len(page), "reference", "\n".join(entries[3:]), [510, 510, 980, 740])
            )
        if i == 1:
            entry = "., \n" + entry
        page.append(_region(len(page), "footnote", entry, [x, y, x + 400, y + 60]))
    return page, entries


def test_numbered_footnotes_continue_into_a_reference_envelope_in_the_next_column():
    page, entries = _numbered_columns()
    contents = _parse([page])
    assert _section_texts(contents, "References") == entries
    assert [r.label for r in contents.region_summaries].count("footnote") == 6


@pytest.mark.parametrize("reason", ["no_overlap", "broken_numbers", "plain_notes"])
def test_numbered_footnotes_are_not_claimed_on_numbering_alone(reason):
    page, entries = _numbered_columns()
    if reason == "no_overlap":
        page[3]["bbox_2d"] = [70, 50, 900, 400]
    elif reason == "broken_numbers":
        page[2]["content"] = "8. Smith. J Clin 5, 25 (1980)."
    else:
        for region in page:
            region["content"] = region["content"].replace("5, 120–128 (2021)", "in 2021")
    contents = _parse([page])
    assert not any(row.startswith("1.") for row in _section_texts(contents, "References"))


def test_dated_footnote_column_under_references_keeps_sources_but_not_regular_notes():
    entries = [
        "Tan J, Singh T. Prediction. J Res. 2019;7(2):125.",
        "PubMed Abstract | Publisher Full Text",
        "Green AT, Doe RJ. Follow-up. J Res. 2020;8:350.",
        "Morgan C. Progress. J Res. 2021;9:390.",
    ]
    page = [_region(0, "paragraph_title", "References", [80, 510, 200, 540])]
    for i, entry in enumerate(entries + ["* These authors contributed equally."]):
        page.append(_region(i + 1, "footnote", entry, [80, 550 + i * 70, 460, 610 + i * 70]))
    assert _section_texts(_parse([page]), "References") == entries
    page[0]["content"] = "Notes"
    assert not _section_texts(_parse([page]), "References")


def test_reference_envelope_and_one_child_with_different_texts_are_both_kept():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(
                    1,
                    "reference",
                    "Lau, Ernst 1927. The aggregate reference.",
                    [100, 150, 900, 240],
                ),
                _region(
                    2,
                    "reference_content",
                    "Lau, Ernst 1927. The child reference.",
                    [100, 150, 900, 200],
                ),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "Lau, Ernst 1927. The aggregate reference.",
        "Lau, Ernst 1927. The child reference.",
    ]


def test_reference_envelope_with_one_child_holding_its_text_is_emitted_once():
    entry = "Lau, Ernst 1927. The sole detected reference."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference", entry, [100, 150, 900, 240]),
                _region(2, "reference_content", entry, [100, 150, 900, 200]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [entry]


_ENTRIES = [
    "Adams, A. (2001). One. J, 1.",
    "Baker, B. (2002). Two. J, 2.",
    "Clark, C. (2003). Three. J, 3.",
    "Dunn, D. (2004). Four. J, 4.",
]


def test_reference_envelope_with_entry_boxes_for_only_some_entries_keeps_every_entry():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference", "\n".join(_ENTRIES), [100, 150, 900, 500]),
                _region(2, "reference_content", _ENTRIES[0], [100, 150, 900, 190]),
                _region(3, "reference_content", _ENTRIES[1], [100, 195, 900, 235]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == ["\n".join(_ENTRIES)]
    # The shadowed entry boxes still feed the layout-anchor tiers.
    assert [(summary.label, summary.content) for summary in contents.region_summaries[1:]] == [
        ("reference", "\n".join(_ENTRIES)),
        ("reference_content", _ENTRIES[0]),
        ("reference_content", _ENTRIES[1]),
    ]


def test_reference_envelope_keeps_entry_boxes_it_does_not_hold():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                # truncated aggregate read: holds the first two entries only
                _region(1, "reference", "\n".join(_ENTRIES[:2]), [100, 150, 900, 500]),
                _region(2, "reference_content", _ENTRIES[1], [100, 195, 900, 235]),
                _region(3, "reference_content", _ENTRIES[2], [100, 240, 900, 280]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "\n".join(_ENTRIES[:2]),
        _ENTRIES[2],
    ]


def _noisy(text: str) -> str:
    """A second OCR read of *text*: "rn" for "m", which makes it one char longer."""
    return text.replace("m", "rn", 1)


@pytest.mark.parametrize(
    ("envelope", "children"),
    [
        ("\n".join(_noisy(e) for e in _ENTRIES), _ENTRIES),
        ("\n".join(_ENTRIES), [_noisy(e) for e in _ENTRIES]),
    ],
    ids=["envelope-read-longer", "entry-reads-longer"],
)
def test_reference_envelope_read_apart_from_its_entry_boxes_is_emitted_once(envelope, children):
    # A scanned page OCRs every box on its own, so the aggregate read and the
    # entry reads differ by a character here and there, in either direction.
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference", envelope, [100, 150, 900, 500]),
                *(
                    _region(
                        2 + i, "reference_content", child, [100, 150 + 45 * i, 900, 190 + 45 * i]
                    )
                    for i, child in enumerate(children)
                ),
            ]
        ]
    )

    assert _section_texts(contents, "References") == children


def test_entry_box_outside_the_envelope_is_not_judged_by_its_text():
    # "PubMed" is an entry of its own in the other column. The aggregate box's
    # text contains the word, but only the entry boxes inside it are its copies.
    envelope = "Adams, A. (2001). One. J, 1.\nDoe, J. (2020). Searching PubMed. J, 2, 3-4."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference", envelope, [100, 150, 480, 400]),
                _region(2, "reference_content", _ENTRIES[0], [100, 150, 480, 190]),
                _region(3, "reference_content", "PubMed", [520, 150, 900, 190]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [envelope, "PubMed"]


def test_long_reference_envelope_keeps_the_one_entry_without_a_box():
    from tests.reference_fixtures import REFERENCE_LIST, read_again

    # Eleven of twelve entries have a box. The aggregate read, noisier than the
    # entry reads, holds the twelfth, so it stays and the entry boxes it
    # repeats are hidden: every entry is emitted once.
    envelope = "\n".join(read_again(entry) for entry in REFERENCE_LIST)
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 60, 300, 90]),
                _region(1, "reference", envelope, [100, 100, 900, 100 + 45 * len(REFERENCE_LIST)]),
                *(
                    _region(
                        2 + i, "reference_content", entry, [100, 100 + 45 * i, 900, 140 + 45 * i]
                    )
                    for i, entry in enumerate(REFERENCE_LIST)
                    if i != 2
                ),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [envelope]


def test_noncontained_reference_children_do_not_shadow_envelope():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference", "Aggregate.", [100, 150, 400, 260]),
                _region(2, "reference_content", "Child one.", [500, 150, 900, 200]),
                _region(3, "reference_content", "Child two.", [500, 205, 900, 260]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "Aggregate.",
        "Child one.",
        "Child two.",
    ]


def test_publisher_note_ends_reference_section_before_affiliation_tail():
    publisher_note = (
        "Publisher’s Note Springer Nature remains neutral with regard to jurisdictional "
        "claims in published maps and institutional affiliations."
    )
    affiliation = "Chair of Romance Cultural Studies Saarland University 66123 Saarbrücken Germany."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(
                    1, "reference_content", "Bühler, Charlotte 1922. First.", [100, 150, 900, 190]
                ),
                _region(
                    2, "reference_content", "Bühring, Gerald 2007. Second.", [100, 195, 900, 235]
                ),
                _region(3, "reference_content", publisher_note, [100, 800, 900, 850]),
            ],
            [
                _region(0, "reference_content", affiliation, [100, 100, 900, 150]),
            ],
        ]
    )

    assert _section_texts(contents, "References") == [
        "Bühler, Charlotte 1922. First.",
        "Bühring, Gerald 2007. Second.",
    ]
    assert _section_texts(contents, "Publisher's Note") == [publisher_note, affiliation]


def test_bare_publisher_note_text_does_not_end_references():
    title = "Publisher's Note"
    later_ref = "Doe, John 2022. A later source."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference_content", "Smith, Jane 2021. First.", [100, 150, 900, 190]),
                _region(2, "text", title, [100, 195, 900, 235]),
                _region(3, "reference_content", later_ref, [100, 240, 900, 280]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "Smith, Jane 2021. First.",
        title,
        later_ref,
    ]
    assert _section_texts(contents, "Publisher's Note") == []


def test_reference_title_mentioning_publisher_note_does_not_end_section():
    title = "Publisher's note on economic institutions in transition economies. (2022)."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 100, 300, 130]),
                _region(1, "reference_content", "Smith, Jane 2021. First.", [100, 150, 900, 190]),
                _region(2, "text", title, [100, 195, 900, 235]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [
        "Smith, Jane 2021. First.",
        title,
    ]
    assert _section_texts(contents, "Publisher's Note") == []


@pytest.mark.parametrize("label", ["text", "reference_content"])
def test_standalone_supplement_statement_ends_references(label):
    note = (
        "Supplementary Material: This article contains supplementary "
        "material (https://doi.org/10.1000/example)."
    )
    title = "Supplementary Material: a survey of author practices. (2022)."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [80, 60, 300, 90]),
                _region(1, "reference_content", title, [80, 105, 900, 150]),
                _region(2, label, note, [80, 200, 900, 240]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [title]
    assert _section_texts(contents, "Supplementary Material") == [note]
    assert len(contents.links) == 1


@pytest.mark.parametrize("label", ["text", "reference_content"])
def test_back_page_keyword_list_ends_references_but_a_title_does_not(label):
    title = "Keywords in research, indexing, and discovery. Smith J. 2025."
    words = "KEY WORDS libraries, search engines,\r\ncitation indexes"
    notice = "APPENDIX For supplementary data, see the online version."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [80, 60, 300, 90]),
                _region(1, "reference_content", title, [80, 105, 900, 150]),
                _region(2, label, words, [80, 200, 900, 240]),
                _region(3, "text", notice, [80, 250, 900, 280]),
            ]
        ]
    )
    assert _section_texts(contents, "References") == [title]
    assert [" ".join(s.split()) for s in _section_texts(contents, "Keywords")] == [
        " ".join(words.split())
    ]
    assert _section_texts(contents, "Appendix") == [notice]


def test_supporting_file_envelope_uses_children_once_after_references():
    note = "Additional supporting information can be found online in the supplement."
    file = "Supporting File 1: the-measurements.csv."
    source = "Brown A. The effects of heat. (2023)."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [80, 60, 300, 90]),
                _region(1, "reference_content", source, [80, 105, 900, 150]),
                _region(2, "paragraph_title", "Supporting Information", [80, 170, 400, 200]),
                _region(3, "reference", f"{note}\n{file}", [80, 215, 690, 325]),
                _region(4, "text", note, [80, 215, 900, 255]),
                _region(5, "reference_content", file, [80, 280, 690, 325]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [source]
    assert _section_texts(contents, "Supporting Information") == [note, file]


def test_supplement_statement_before_unheaded_bibliography_does_not_hide_entries():
    note = "Additional supporting information can be found online."
    source = "Brown A. The effects of heat. (2023)."
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "Supporting Information", [80, 60, 300, 90]),
                _region(1, "text", note, [80, 105, 900, 150]),
                _region(2, "reference_content", source, [80, 200, 900, 240]),
            ]
        ]
    )
    assert _section_texts(contents, "Supporting Information") == [note]
    assert _section_texts(contents, "References") == [source]


def _native_table(rows):
    return {
        **_region(1, "table", "<table>rebuilt</table>", [80, 110, 900, 590]),
        "_native_text_used": True,
        "_text_layer_table_rows": rows,
        "_text_layer_table_header_rows": 1,
    }


_CONTRIBUTIONS = [
    ["Authors’ Contributions", ""],
    ["Conceptualization:", "A.B."],
    ["Data curation: C.D.", ""],
    ["Project administration: EF", ""],
    ["Methodology: AB", ""],
]


def test_native_table_around_credit_list_preserves_neighboring_declarations():
    rows = [
        ["Study data", "are available from the repository [9]."],
        *_CONTRIBUTIONS,
        ["Conf licts of Interest None declared.", ""],
        ["Multimedia Appendix 1", ""],
        ["Survey materials.", ""],
    ]
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "Data Availability", [80, 60, 390, 95]),
                _native_table(rows),
                _region(2, "paragraph_title", "References", [80, 610, 300, 640]),
                _region(3, "reference_content", "Jones N. 2025. Title.", [80, 650, 900, 700]),
            ]
        ]
    )
    assert not contents.tables
    assert _section_texts(contents, "Data Availability") == [
        "Study data are available from the repository [9]."
    ]
    assert _section_texts(contents, "Authors' Contributions") == [
        "Conceptualization: A.B.",
        "Data curation: C.D.",
        "Project administration: EF",
        "Methodology: AB",
    ]
    assert _section_texts(contents, "Conflicts of Interest") == ["None declared."]
    assert _section_texts(contents, "Multimedia Appendix 1") == ["Survey materials."]
    assert _section_texts(contents, "References") == ["Jones N. 2025. Title."]


def test_spanning_contribution_rows_are_read_once():
    rows = [
        ["", "Authors’ Contributions", ""],
        ["Data curation: AB"] * 3,
        ["", "Writing: CD", ""],
        ["Formal analysis: AB, CD"] * 3,
        ["Conf licts of Interest"] * 3,
        ["None declared."] * 3,
    ]
    contents = _parse(
        [[_region(0, "paragraph_title", "Funding", [80, 60, 390, 95]), _native_table(rows)]]
    )
    assert not contents.tables
    assert _section_texts(contents, "Authors' Contributions") == [
        "Data curation: AB",
        "Writing: CD",
        "Formal analysis: AB, CD",
    ]
    assert _section_texts(contents, "Conflicts of Interest") == ["None declared."]


@pytest.mark.parametrize(
    ("header", "rows"),
    [
        ("Methods", _CONTRIBUTIONS),
        ("Data Availability", [[role, "2024"] for role, _ in _CONTRIBUTIONS]),
        ("Funding", [[role] * 3 for role, _ in _CONTRIBUTIONS] + [["Total", "5", "10"]]),
        ("Data Availability", [["Variable"], ["Value: 5"], ["Range: 6"], ["Measure: 8"]]),
    ],
)
def test_real_tables_retain_table_ownership(header, rows):
    contents = _parse(
        [[_region(0, "paragraph_title", header, [80, 60, 390, 95]), _native_table(rows)]]
    )
    assert len(contents.tables) == 1
    assert not _section_texts(contents, "Authors' Contributions")


def test_table_ending_in_prose_keeps_only_its_grid_and_restores_declarations():
    rows = [
        ["Name", "Meaning"],
        ["SD", "Standard deviation"],
        ["SE", "Standard error"],
        ["Authors’ contributions"] * 2,
        ["A and B designed the study."] * 2,
        ["Funding", ""],
        ["No funding."] * 2,
        ["Data availability"] * 2,
        ["Data may be obtained upon reasonable request."] * 2,
    ]
    table = _native_table(rows)
    table["content"] = (
        "<table><thead><tr><th>Name</th><th>Meaning</th></tr></thead><tbody>"
        "<tr><td>SD</td><td>Standard deviation</td></tr>"
        "<tr><td>SE</td><td>Standard error</td></tr>"
        + "".join(f'<tr><td colspan="2">{line}</td></tr>' for line, _ in rows[3:])
        + "</tbody></table>"
    )
    contents = _parse([[_region(0, "paragraph_title", "Discussion", [80, 65, 390, 95]), table]])
    assert len(contents.tables) == 1
    kept = contents.tables[0]
    assert len(kept.df) == 2
    assert "Standard error" in kept.tbl_html
    assert "Funding" not in kept.tbl_html
    assert _section_texts(contents, "Authors' contributions") == ["A and B designed the study."]
    assert _section_texts(contents, "Funding") == ["No funding."]
    assert _section_texts(contents, "Data availability") == [
        "Data may be obtained upon reasonable request."
    ]


# A review copy's diagonal stamp crosses the aggregate box, which reads it
# whole, and the entry boxes, which read a few of its words on lines of their
# own. The text layer runs the aggregate's entries together ("…om.1043.12 Thorn").
_STAMP = "Notice: this copy and its contents are private, meant for peer review purposes only, and not to be disclosed."
_STAMPED_ENTRIES = [
    "11 Lind J, Abbot A, Toms F. A privacy-protecting data platform. Open Med. 2020;10:e1043. "
    "doi: 10.1000/om.1043.",
    "12 Thorn J, Tamm C, Holl S, Mize M. Linked records of thrombosis after infection. "
    "Circ Res. 2021;128:2017-36. doi: 10.1000/cr.2017.",
    "13 Clay T, Gask M, Mead T. Recent respiratory infection and venous thrombosis. "
    "Int J Epi. 2011;40:819-27. doi: 10.1000/ije.819.",
]


def test_watermark_words_around_an_entry_box_do_not_keep_it_beside_the_aggregate():
    envelope = _STAMP + "\n" + "".join(_STAMPED_ENTRIES)
    stamped_child = "ts contents are\nview purposes\nosed.\n" + _STAMPED_ENTRIES[1][3:]
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 60, 300, 90]),
                _region(1, "reference", envelope, [100, 100, 900, 400]),
                _region(2, "reference_content", stamped_child, [100, 150, 900, 230]),
                _region(3, "reference_content", _STAMPED_ENTRIES[2][3:], [100, 240, 900, 300]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [envelope]


def test_entry_box_whose_short_first_line_the_aggregate_lacks_is_kept():
    # The entry box reaches above the aggregate box, whose read starts below
    # the entry's first line: that line is text only the entry box has.
    envelope = "".join(_STAMPED_ENTRIES[1:])
    child = "Rees P, Pyle Q,\n" + _STAMPED_ENTRIES[1][3:]
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "References", [100, 60, 300, 90]),
                _region(1, "reference", envelope, [100, 120, 900, 400]),
                _region(2, "reference_content", child, [100, 100, 900, 230]),
            ]
        ]
    )

    assert _section_texts(contents, "References") == [envelope, child]

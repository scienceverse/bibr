"""RefLocator keeps the paper's own reference list when the page layout hides or doubles it.

Each case is a dev-set scan or native PDF whose list the locator took from the
wrong place or missed (texts shortened from the real rows):

* Two scanned papers: the first page opens with the end of
  the previous article, whose list sits above this paper's title under the
  same "References" heading.
* A scanned journal note: "Bibliography.—1." is printed run-in inside the
  closing section, so no section is headed by it.
* A native PDF: the layout model read the hanging-indent list as
  two tables, so the "References" heading heads no rows.
* A scanned French report: "BIBLIOGRAPHIE." is printed on a line of its own
  inside the closing section, and the OCR misread it.
* A scanned newsletter: the next item is printed right below a numbered list,
  under the same "References" heading.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bibr.extract.ref_locator import RefLocator
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    PaperTable,
)


def _contents(sections, rows, *, tables=None, layout_hints=None) -> PaperContents:
    """PaperContents from ``(header, type)`` sections and ``(section_id, page, text)`` rows."""
    paper_sections = [PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN)]
    for section_id, (header, section_type) in enumerate(sections, start=1):
        paper_sections.append(PaperSection(section_id, header, 1, 0, section_type))
    sentences = [
        PaperSentence(
            text_id=text_id,
            text=text,
            section_id=section_id,
            paragraph_id=text_id,
            page_number=page,
        )
        for text_id, (section_id, page, text) in enumerate(rows, start=1)
    ]
    return PaperContents(
        sentences=sentences,
        sections=paper_sections,
        tables=tables or [],
        links=[],
        sections_text={s.section_id: "" for s in paper_sections},
        layout_hints=layout_hints or [],
    )


def _texts(ref_df: pd.DataFrame) -> list[str]:
    return ref_df["text"].tolist()


def _numbered_sources():
    return [
        "1. Lewis C. New techniques. J Phys. 2022;7(2):112–119.",
        "2. City survey. Accessed May 3, 2021. https://example.org/stats",
        "3. Pineda J. Regression. 2020. https://doi.org/10.1234/abc",
        "4. Kong S. Measurement. London Press. 2003.",
        "5. Watts P. Screening. J Health. 2019;77:25.",
    ]


@pytest.mark.parametrize("heading", ["Notes", "ENDNOTES"])
def test_numbered_bibliography_under_notes_supersedes_misclassified_body(heading):
    rows = _numbered_sources()
    contents = _contents(
        [("Key points", CanonicalSection.REFERENCES), (heading, CanonicalSection.ENDNOTE)],
        [(1, 1, "Early detection improves prognosis.")] + [(2, 6, row) for row in rows],
    )
    assert _texts(RefLocator(contents).collect_reference_rows()) == rows
    assert contents.sections[1].section_type != CanonicalSection.REFERENCES
    assert contents.sections[2].section_type == CanonicalSection.REFERENCES
    assert "numbered_bibliography_in_notes" in contents.reference_boundary_reason_flags


@pytest.mark.parametrize(
    "rows",
    [
        _numbered_sources()[:3],
        _numbered_sources() + ["7. Davis B. A letter. 1995."],
        [f"{i}. The survey wave in 200{i} covered this point." for i in range(1, 8)],
        [f"{i}. Follow the documentation at https://doi.org/10.1234/data{i}" for i in range(1, 8)],
    ],
)
def test_notes_require_a_continuous_list_of_dated_sources(rows):
    contents = _contents(
        [("Notes", CanonicalSection.ENDNOTE)],
        [(1, 2, row) for row in rows],
    )
    with pytest.raises(ValueError):
        RefLocator(contents).collect_reference_rows()
    assert contents.sections[1].section_type == CanonicalSection.ENDNOTE


def test_explicit_bibliography_wins_over_notes():
    contents = _contents(
        [("Notes", CanonicalSection.ENDNOTE), ("Bibliography", CanonicalSection.REFERENCES)],
        [(1, 2, row) for row in _numbered_sources()] + [(2, 3, "Wall A. Growth. 2005.")],
    )
    assert _texts(RefLocator(contents).collect_reference_rows()) == ["Wall A. Growth. 2005."]
    assert contents.sections[1].section_type == CanonicalSection.ENDNOTE


# --- the previous article's list above the title ---------------------------


def test_previous_articles_list_above_the_title_is_dropped():
    """The first scan: the page-1 rows under "References" belong to the article before."""
    contents = _contents(
        [
            ("References", CanonicalSection.REFERENCES),
            ("Community mental health services in Malaysia", CanonicalSection.TITLE),
            ("Comment", CanonicalSection.UNKNOWN),
        ],
        [
            (0, 1, "The model evolving in Oman may represent an alternative."),
            (1, 1, "WHO/UNICEF (1978) Alma-Ata Declaration 1978. Geneva: WHO."),
            (1, 1, "WIG, N. N. et al (1980) Community reactions to mental disorders."),
            (1, 1, "Psychiatric Bulletin (1992), 16, 648 650"),
            (2, 1, "MOHD. RAZALI SALLEH, Lecturer in Psychiatry"),
            (2, 1, "The need to confine and restrain psychotic patients."),
            (3, 3, "The current ratio is one of the lowest (Tan & Lipton, 1988)."),
            (
                1,
                3,
                "ANDREWS, G. (1991) Psychiatry in Australia. Psychiatric Bulletin, 15, 446-449.",
            ),
            (1, 3, "TAN, E. S. & LIPTON, G. (1988) Mental Health Services. Manila: WHO."),
        ],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [
        "ANDREWS, G. (1991) Psychiatry in Australia. Psychiatric Bulletin, 15, 446-449.",
        "TAN, E. S. & LIPTON, G. (1988) Mental Health Services. Manila: WHO.",
    ]
    assert contents.reference_boundary_reason_flags == ["preceding_article_rows_dropped"]


def test_title_opening_uses_text_order_even_with_duplicate_frame_labels():
    contents = _contents(
        [("A Title", CanonicalSection.TITLE)],
        [(1, 1, "Author"), (1, 2, "Continuation")],
    )
    contents.sentences_df.sort_values("text_id", ascending=False, inplace=True)
    contents.sentences_df.index = [9, 9]
    assert RefLocator(contents)._article_opening() == (1, 1)


def test_list_only_above_the_title_gives_way_to_the_papers_own_list():
    """The second scan: the paper's single entry sits under a singular "Reference" heading."""
    contents = _contents(
        [
            ("References", CanonicalSection.REFERENCES),
            ("Remark on strongly additive set functions", CanonicalSection.TITLE),
            ("Reference", CanonicalSection.UNKNOWN),
        ],
        [
            (1, 1, "[1] K. Fan, Fixed-point and minimax theorems, Proc. Nat. Acad. 38 (1952)."),
            (1, 1, "[2] J. L. Kelley, General Topology, Princeton 1955."),
            (2, 1, "by J. Kisyński (Warszawa)"),
            (2, 1, "A set function with values in an abelian group is called additive if"),
            (2, 4, "Thus the proof of our theorem is completed."),
            (3, 4, "[1] P. R. Halmos, Measure Theory, New York 1950."),
        ],
        layout_hints=[("reference_content", 1)],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == ["[1] P. R. Halmos, Measure Theory, New York 1950."]


def test_rows_above_a_title_on_a_later_page_are_kept():
    """Only the first page can open with another article: a later title changes nothing."""
    contents = _contents(
        [
            ("References", CanonicalSection.REFERENCES),
            ("A Title Printed on Page Two", CanonicalSection.TITLE),
        ],
        [
            (1, 1, "Smith, J. (2019). Choice. Journal of Econ, 1, 1-2."),
            (2, 2, "Body text of the paper."),
        ],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == ["Smith, J. (2019). Choice. Journal of Econ, 1, 1-2."]
    assert contents.reference_boundary_reason_flags == []


# --- a run-in heading -------------------------------------------------------

_RUN_IN_ROWS = [
    (1, 5, "8. The results obtained will also possess a greater validity."),
    (1, 5, "Bibliography.&mdash;1."),
    (1, 5, "Dreyer, Georges, and Walker, E. W. Ainley : Proc. Roy. Soc., 1914, B., p. 319."),
    (1, 5, "2."),
    (1, 5, "Ostwald, Wo., and Dernoscheck, A. : Z. Chem. Ind. Kolloide, 1910, S. 297."),
    (1, 5, "3."),
    (1, 5, "Arrhenius, Svante:\r\nAnwendung der physikalischen Chemie, Berlin, 1904."),
    (1, 5, "4."),
    (1, 5, "Fraser, J. R., and Elliott. R. H. : Ibid., p. 249."),
    (1, 5, "THE special annual service for members of the\r\nUniversity will be held."),
    (1, 5, "The possibility of cheapening radium is foreshadowed by a scheme."),
]


def test_run_in_bibliography_heading_opens_the_list():
    """The journal note: the list starts after the heading and ends at the next news item."""
    contents = _contents([("Conclusions.", CanonicalSection.DISCUSSION)], _RUN_IN_ROWS)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == ["1."] + [text for _, _, text in _RUN_IN_ROWS[2:9]]
    assert contents.reference_boundary_reason_flags == ["run_in_reference_heading"]
    # The section the heading sits in stays a body section.
    assert contents.sections[1].section_type == CanonicalSection.DISCUSSION


@pytest.mark.parametrize(
    "row",
    [
        "References: see the supplementary material.",
        "references. 1. Smith, J. (2019). Choice.",
        "References to earlier work, 1990, 1995 and 2001, are given below.",
    ],
)
def test_prose_about_references_is_not_a_run_in_heading(row):
    rows = [
        (1, 1, row),
        (1, 1, "Smith, J. 1990. A title. Journal 1, 1-2."),
        (1, 1, "Jones, K. 1995. A title. Journal 2, 3-4."),
        (1, 1, "Brown, L. 2001. A title. Journal 3, 5-6."),
    ]
    contents = _contents([("Discussion", CanonicalSection.DISCUSSION)], rows)

    with pytest.raises(ValueError, match="No reference section found"):
        RefLocator(contents).collect_reference_rows()


# --- a list read as tables ---------------------------------------------------


def _table(table_id: int, rows: list[list[str]], *, body_section_id: int, page: int) -> PaperTable:
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return PaperTable(
        table_id=table_id,
        df=df,
        tbl_html="<table/>",
        section_id=10 + table_id,
        page_number=page,
        _body_section_id=body_section_id,
    )


def test_reference_list_read_as_tables_becomes_rows():
    """The native PDF: the "References" heading heads no rows; its tables hold the entries."""
    tables = [
        _table(
            4,
            [
                ["Abramson, A. S. 1962:", "The Vowels and Tones of Standard Thai, Bloomington"],
                ["Basbøll, H. 1968:", '"The phoneme system of Advanced Standard Copenhagen"'],
                ["Brink, L. and J. Lund 1974:", "Udtaleforskelle i Danmark, Copenhagen"],
            ],
            body_section_id=2,
            page=20,
        ),
        _table(
            5,
            [
                ["Maack, A. 1949:", '"Die spezifische Lautdauer deutscher Sonanten"'],
                ["Reinholt Petersen, N.", '1974: "The influence of tongue height"'],
            ],
            body_section_id=2,
            page=21,
        ),
    ]
    contents = _contents(
        [
            ("5.3 Short and long vowels", CanonicalSection.RESULTS),
            ("References", CanonicalSection.UNKNOWN),
        ],
        [(1, 19, "Long vowels are longer than short vowels at every height.")],
        tables=tables,
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [
        "Abramson, A. S. 1962: The Vowels and Tones of Standard Thai, Bloomington",
        'Basbøll, H. 1968: "The phoneme system of Advanced Standard Copenhagen"',
        "Brink, L. and J. Lund 1974: Udtaleforskelle i Danmark, Copenhagen",
        'Maack, A. 1949: "Die spezifische Lautdauer deutscher Sonanten"',
        'Reinholt Petersen, N. 1974: "The influence of tongue height"',
    ]
    assert ref_df["page_number"].tolist() == [20, 20, 20, 21, 21]
    assert not set(ref_df["text_id"]) & {s.text_id for s in contents.sentences}
    assert contents.sections[2].section_type == CanonicalSection.REFERENCES
    assert contents.reference_boundary_reason_flags == ["reference_table_rows"]


def test_data_table_under_an_empty_references_heading_is_not_a_list():
    tables = [
        _table(
            1,
            [
                ["", "short", "long"],
                ["i", "9.5", "14.4"],
                ["e", "10.4", "14.7"],
                ["a", "13.2", "16.9"],
            ],
            body_section_id=2,
            page=20,
        )
    ]
    contents = _contents(
        [("Results", CanonicalSection.RESULTS), ("References", CanonicalSection.REFERENCES)],
        [(1, 19, "Durations are given in table 1.")],
        tables=tables,
    )

    with pytest.raises(ValueError, match="No reference section found"):
        RefLocator(contents).collect_reference_rows()


# --- a heading row the OCR misread --------------------------------------------

_MISREAD_ROWS = [
    (1, 15, "La P.S. est hostile à la nationalisation du secteur, dans sa sphère."),
    (1, 15, "BIBLIOGRfU'HIE."),
    (1, 15, "Rapport sur les Assurances, présenté au gouvernement, Bruxelles 1940."),
    (1, 15, "L'Assurance en Belgique, quelques problèmes actuels, Jacques Basyn, 1947."),
    (1, 15, "Rapport de la Commission des Assurances Privées, Bruxelles 1958."),
    (1, 15, "Le Recueil Financier, 65ème année, tome II, Edition E. Bruylant, Bruxelles 1958."),
    (1, 16, "Les bénéfices des compagnies d'assurance sur la Vie en Belgique."),
    (1, 16, "D'intéressantes considérations sur les bénéfices ont paru, en mars 1955."),
]


def _misread_contents(heading: str) -> PaperContents:
    rows = [_MISREAD_ROWS[0], (1, 15, heading), *_MISREAD_ROWS[2:]]
    return _contents([("En résumé", CanonicalSection.UNKNOWN)], rows)


@pytest.mark.parametrize("heading", ["BIBLIOGRfU'HIE.", "BIBLIOGRAPHI€.", "BIBLIOGRAPHIE."])
def test_misread_bibliography_heading_row_opens_the_list(heading):
    """The French report: the list starts after the heading and ends at the next annex title."""
    contents = _misread_contents(heading)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [text for _, _, text in _MISREAD_ROWS[2:6]]
    assert contents.reference_boundary_reason_flags == ["misread_reference_heading"]
    assert contents.sections[1].section_type == CanonicalSection.UNKNOWN


@pytest.mark.parametrize(
    "heading",
    [
        "BIOGRAPHIE.",  # three edits from BIBLIOGRAPHIE
        "PREFERENCES",  # one edit from REFERENCES, but another first letter
        "BIBLIOGRAPHIQUE.",  # two edits from BIBLIOGRAPHIE, but two letters longer
        "Bibliogrfu'hie.",  # not set in capitals
        "BIBLIOGRfU'HIE ET SOURCES.",  # not a word on its own
    ],
)
def test_other_heading_rows_do_not_open_a_list(heading):
    contents = _misread_contents(heading)

    with pytest.raises(ValueError, match="No reference section found"):
        RefLocator(contents).collect_reference_rows()


def test_misread_heading_needs_three_dated_rows_after_it():
    rows = _MISREAD_ROWS[:4] + _MISREAD_ROWS[6:]
    contents = _contents([("En résumé", CanonicalSection.UNKNOWN)], rows)

    with pytest.raises(ValueError, match="No reference section found"):
        RefLocator(contents).collect_reference_rows()


def test_last_misread_heading_with_a_list_opens_it():
    """An earlier annex under a misread heading of its own: the list closest to the end is taken."""
    annex = [
        (1, 12, "BIBLIOGRAPHI€."),
        (1, 12, "Statistiques des assurances, Bruxelles 1950."),
        (1, 12, "Annuaire des assurances, Bruxelles 1951."),
        (1, 12, "Rapport annuel de l'Office de Contrôle, Bruxelles 1952."),
        (1, 13, "La seconde partie traite des compagnies étrangères."),
    ]
    contents = _contents([("En résumé", CanonicalSection.UNKNOWN)], annex + _MISREAD_ROWS)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [text for _, _, text in _MISREAD_ROWS[2:6]]


# --- the next item below a numbered list ---------------------------------------

_NEWSLETTER_LIST = [
    "1. Baars AJ et al (1992) Lead intoxication in cattle: a case report.",
    "2. Lund LJ and Brown JRH (1989) Lead Poisoning from contaminated feed Vet Rec 125;536.",
    "3. Report of the Chief Veterinary Officer Annual Report 1989 HMSO.",
    "5. Sharma RP, Street JC, Shupe JL and Bourcier DR (1982) J Dairy Sci 65;972.",
    "4. MAFF News Releases November 1989 - February 1990 MAFF London.",
    "6. In Mineral Tolerance of Domestic Animals 1990 Lead Nat Acad of Sciences.",
    "7. Hathaway SC (1993) Risk Assessment procedures used by the Codex. Food Control 4;189-201.",
]
_NEWS_ITEM = [
    "November 13, 1998 Consent Decree Entered in Animal Drug GMP Case",
    "On October 20, 1998, the U.S. District Court incorporated into an order a Consent Decree.",
    "Under the Consent Decree, the firm and its president are permanently restrained.",
]


def _regioned_contents(rows: list[tuple]) -> PaperContents:
    """A "References" section of ``(text, region label, region index[, page])`` rows.

    A row is on page 4 unless it names its page; a row labelled None has no layout region.
    """
    pages = [row[3] if len(row) > 3 else 4 for row in rows]
    contents = _contents(
        [("References", CanonicalSection.REFERENCES)],
        [(1, page, row[0]) for row, page in zip(rows, pages, strict=True)],
    )
    for sentence, row, page in zip(contents.sentences, rows, pages, strict=True):
        if row[1] is not None:
            sentence.region_meta = {
                "region_type": row[1],
                "region_page": page,
                "region_index": row[2],
            }
    return contents


def _newsletter_rows(
    news_item: list[str],
    news_label: str | None = "text",
    *,
    news_index: int = 10,
    list_label: str | None = "reference_content",
    last_label: str | None = None,
) -> list[tuple]:
    """The numbered list (entry 7 in region 7) and the news item below it (in *news_index*)."""
    rows: list[tuple] = [
        (text, list_label, index) for index, text in enumerate(_NEWSLETTER_LIST, 1)
    ]
    if last_label is not None:
        rows[-1] = (rows[-1][0], last_label, rows[-1][2])
    return rows + [(text, news_label, news_index) for text in news_item]


def test_next_item_below_a_complete_numbered_list_is_cut():
    """The newsletter: the list prints 1 to 7 (4 and 5 swapped) and ends where the news item starts."""
    contents = _regioned_contents(_newsletter_rows(_NEWS_ITEM))

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == _NEWSLETTER_LIST
    assert contents.reference_boundary_reason_flags == ["numbered_list_end_trimmed"]


@pytest.mark.parametrize(
    "rows",
    [
        # The last entry's tail after a column break starts in lower case.
        _newsletter_rows(["and advisory bodies. Food Control 4;189-201.", "Received 2 May 1998."]),
        # One row after the list: it may still be the last entry's tail.
        _newsletter_rows(_NEWS_ITEM[:1]),
        # The layout read the rows below as part of the list.
        _newsletter_rows(_NEWS_ITEM, news_label="reference_content"),
        # The printed numbers skip one: the list may go on.
        [row for row in _newsletter_rows(_NEWS_ITEM) if not row[0].startswith("6.")],
        # Two numbered entries are too few to call the list complete.
        [row for row in _newsletter_rows(_NEWS_ITEM) if row[0][:2] in {"1.", "2."} or row[2] == 10],
        # The layout did not read the last entry as part of the list.
        _newsletter_rows(_NEWS_ITEM, last_label="text"),
        # The rows below sit in the last entry's own region.
        _newsletter_rows(_NEWS_ITEM, news_index=7),
        # No layout region is known for the rows below.
        _newsletter_rows(_NEWS_ITEM, news_label=None),
        # No layout region is known for the list.
        _newsletter_rows(_NEWS_ITEM, list_label=None),
    ],
)
def test_rows_below_a_numbered_list_are_kept_without_a_clear_end(rows):
    contents = _regioned_contents(rows)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[0] for row in rows]
    assert "numbered_list_end_trimmed" not in contents.reference_boundary_reason_flags


def _broken_last_entry_rows(head: str, tail: str, *, tail_page: int) -> list[tuple]:
    """Entries 1 to 6, then entry 7 whose tail and a copyright line sit in regions read as text."""
    rows: list[tuple] = [
        (text, "reference_content", index) for index, text in enumerate(_NEWSLETTER_LIST[:6], 1)
    ]
    return rows + [
        (head, "reference_content", 7),
        (tail, "text", 10, tail_page),
        ("Copyright 1998 by the Association. All rights reserved.", "text", 11, tail_page),
    ]


@pytest.mark.parametrize(
    "rows",
    [
        # The last entry breaks off mid-title and its tail goes on over the page in a capital.
        _broken_last_entry_rows(
            "7. Hathaway SC (1993) Risk Assessment procedures used by the Codex",
            "Alimentarius Commission and its advisory bodies. Food Control 4;189-201.",
            tail_page=5,
        ),
        # The same break at a column on the same page.
        _broken_last_entry_rows(
            "7. Hathaway SC (1993) Risk Assessment procedures used by the Codex",
            "Alimentarius Commission and its advisory bodies. Food Control 4;189-201.",
            tail_page=4,
        ),
        # The title ends on a full stop and the journal is printed over the page.
        _broken_last_entry_rows(
            "7. Hathaway SC (1993) Risk Assessment procedures used by the Codex Commission.",
            "Food Control 4;189-201.",
            tail_page=5,
        ),
    ],
)
def test_last_entrys_tail_opening_in_a_capital_is_kept(rows):
    """A Title Case title or a journal name after the break is the entry's own tail, not what follows."""
    contents = _regioned_contents(rows)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[0] for row in rows]
    assert "numbered_list_end_trimmed" not in contents.reference_boundary_reason_flags


# --- a numbered list appended by an appendix or supplement ---------------------------


def _own_list(count: int = 6, page: int = 4) -> list[tuple[int, int, str]]:
    return [
        (1, page, f"{n}. Author{n} A. Study number {n}. J Exampl. 20{10 + n};{n}:1–9.")
        for n in range(1, count + 1)
    ]


def _appended_list(count: int = 4, page: int = 5) -> list[tuple[int, int, str]]:
    return [
        (1, page, f"{n}. Writer{n} B. Screened publication {n}. Exampl Rev. 2019;{n}:10–19.")
        for n in range(1, count + 1)
    ]


def _appended_contents(rows, appendix=("Appendix 1: Screened publications", "appendix")):
    sections = [("References", CanonicalSection.REFERENCES)]
    if appendix is not None:
        header, kind = appendix
        sections.append(
            (header, CanonicalSection.APPENDIX if kind == "appendix" else CanonicalSection.UNKNOWN)
        )
    return _contents(sections, rows)


def test_numbered_list_of_an_appendix_is_cut_from_the_references():
    tail = (1, 4, "Unnumbered last entry C. Its number was lost. J Exampl. 2020;7:70–79.")
    title = (1, 5, "Screened publications of the review")
    contents = _appended_contents([*_own_list(), tail, title, *_appended_list()])

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[2] for row in [*_own_list(), tail]]
    assert "appended_numbered_list_trimmed" in contents.reference_boundary_reason_flags


@pytest.mark.parametrize("unknown_page", [None, float("nan"), float("inf")])
def test_restart_on_an_unknown_page_cannot_prove_an_appendix_boundary(unknown_page):
    own, appendix = _own_list(), _appended_list()
    rows = [*own, *appendix]
    contents = _appended_contents(rows)
    contents.sentences_df["page_number"] = [4] * len(own) + [unknown_page] * len(appendix)

    assert _texts(RefLocator(contents).collect_reference_rows()) == [row[2] for row in rows]


def test_supplement_reference_list_is_cut_by_its_heading():
    contents = _appended_contents(
        [*_own_list(), *_appended_list(page=9)], appendix=("SI References", "unknown")
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[2] for row in _own_list()]


@pytest.mark.parametrize(
    "rows, appendix",
    [
        # No appendix or supplement heading: a list printed twice (two scripts) is one list.
        ([*_own_list(), *_appended_list()], None),
        # The numbering restarts on the same page: numbered parts of one bibliography.
        ([*_own_list(), *_appended_list(page=4)], ("Appendix A", "appendix")),
        # The restart does not count on to 3.
        ([*_own_list(), *_appended_list(count=2)], ("Appendix A", "appendix")),
        # A short first list is no evidence of a finished bibliography.
        ([*_own_list(count=4), *_appended_list(count=4)], ("Appendix A", "appendix")),
    ],
)
def test_restarted_numbering_without_an_appended_part_is_kept(rows, appendix):
    contents = _appended_contents(rows, appendix=appendix)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[2] for row in rows]
    assert "appended_numbered_list_trimmed" not in contents.reference_boundary_reason_flags


def test_appendix_heading_before_the_references_does_not_cut():
    rows = [(2, page, text) for _, page, text in [*_own_list(), *_appended_list()]]
    contents = _contents(
        [("Appendix A", CanonicalSection.APPENDIX), ("References", CanonicalSection.REFERENCES)],
        rows,
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert len(ref_df) == len(rows)


# --- the article's own citation printed below the list ------------------------------


_FAMILY_NAMES = ["Adams", "Baker", "Clark", "Davis", "Evans", "Fisher", "Green", "Hughes"]


def _dated_entries(count: int = 5, *, numbered: bool = False) -> list[str]:
    return [
        f"{f'{n}. ' if numbered else ''}{family}, A. B. (20{10 + n}). Study number {n}. "
        f"Journal of Examples, {n}(2), 10–19."
        for n, family in enumerate(_FAMILY_NAMES[:count], start=1)
    ]


def _reference_section(texts: list[str]) -> PaperContents:
    return _contents(
        [("References", CanonicalSection.REFERENCES)], [(1, 9, text) for text in texts]
    )


@pytest.mark.parametrize(
    "block",
    [
        # The cue on a row of its own, then the citation and the dates.
        [
            "TO CITE THIS ARTICLE:",
            "Writer, C., & Other, D. (2026). The article itself.",
            "Journal of Examples, 9(1): 36, pp.1–25. DOI: https://doi.org/10.5555/example.1",
            "Submitted: 20 July 2024 Accepted: 22 June 2026 Published: 03 July 2026",
        ],
        # The cue and the citation on one row.
        ["Cite this article as: Writer C, Other D. The article itself. J Exampl 2026;9:36."],
        ["How to cite this paper: Writer C, Other D. The article itself. J Exampl. 2026;9:36."],
        [
            "Please cite as:",
            "Writer C, Other D",
            "The article itself",
            "J Exampl 2026;9:e36 URL: https://example.org/2026/1/e36 doi: 10.5555/example.1",
        ],
        # A Spanish label in capitals, with no colon before the citation.
        ["FORMA DE CITAR Writer C. El artículo mismo. Rev Ejemplos. 2026;22:e5975."],
        ["FORMA DE CITAR", "Writer C. El artículo mismo. Rev Ejemplos. 2026;22:e5975."],
    ],
)
@pytest.mark.parametrize("numbered", [False, True])
def test_own_citation_block_below_the_list_is_cut(block, numbered):
    entries = _dated_entries(numbered=numbered)
    contents = _reference_section([*entries, *block])

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == entries
    assert "terminal_boundary_trimmed" in contents.reference_boundary_reason_flags


def test_citation_cue_inside_the_list_keeps_the_entries_after_it():
    """A sidebar read between two columns of the list: the list goes on after it."""
    entries = _dated_entries(8)
    numbered = _dated_entries(8, numbered=True)
    cue = "To cite this article: Writer C, Other D. The article itself. J Exampl. 2026;9:36."
    for texts in ([*entries[:4], cue, *entries[4:]], [*numbered[:4], cue, *numbered[4:]]):
        contents = _reference_section(texts)

        ref_df = RefLocator(contents).collect_reference_rows()

        assert _texts(ref_df) == texts


def test_entry_that_mentions_citing_is_not_a_cue():
    entries = _dated_entries()
    entry = "Citation practices in ecology: how to cite this and that (2019). Ecol Notes 4:1–9."
    contents = _reference_section([*entries, entry])

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [*entries, entry]


# --- the head of the list filed outside the reference section -------------------------


def _apa(family: str, year: int = 2015) -> str:
    return f"{family}, A. B. ({year}). A study of things. Journal of Examples, 4(2), 10–19."


_LIST_FAMILIES = ["Clark", "Davis", "Evans", "Fisher", "Green", "Hughes"]
_CLOSING = [
    (1, 7, "The findings hold across both samples."),
    (1, 7, "Further work should test the remaining conditions."),
]


def _headed(head_rows, families=_LIST_FAMILIES, *, list_page=8):
    """A closing section whose last rows are *head_rows*, then the references section."""
    rows = [*_CLOSING, *head_rows, *[(2, list_page, _apa(family)) for family in families]]
    return _contents(
        [("Conclusion", CanonicalSection.DISCUSSION), ("References", CanonicalSection.REFERENCES)],
        rows,
    )


def test_alphabetical_list_head_above_the_section_is_reclaimed():
    head = [
        (1, 7, "Adams, A. B. (2011)."),
        (1, 7, "A study printed on three rows."),
        (1, 7, "Journal of Examples, 1(2), 10–19."),
        (1, 7, _apa("Adams", 2013)),
        (1, 8, _apa("Baker")),
    ]
    contents = _headed(head)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [row[2] for row in head] + [_apa(f) for f in _LIST_FAMILIES]
    assert "list_head_reclaimed" in contents.reference_boundary_reason_flags


def test_list_head_written_with_full_given_names_is_reclaimed():
    def entry(family: str) -> str:
        return f"{family}, Maria. A Book of Things. London: Example Press, 2015."

    head = [
        (1, 7, "Adams, Maria and Joan Wells."),
        (1, 7, "“An article in quotation marks.” Journal of Examples 12 (2011): 10–19."),
        (1, 7, entry("Baker")),
        (1, 7, "—— “A second work by the same author.” Example Review 3 (2014): 1–9."),
    ]
    rows = [*_CLOSING, *head, *[(2, 8, entry(family)) for family in _LIST_FAMILIES]]
    contents = _contents(
        [("Conclusion", CanonicalSection.DISCUSSION), ("References", CanonicalSection.REFERENCES)],
        rows,
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df)[: len(head)] == [row[2] for row in head]
    assert len(ref_df) == len(head) + len(_LIST_FAMILIES)


def test_single_head_entry_is_reclaimed_with_its_other_rows():
    head = [
        (1, 7, "Abad Ruiz, C., Baker, F., and Wells, V. (2026)."),
        (1, 7, "A title on the row below its authors. J. Exampl. 18, 1–9."),
    ]
    contents = _headed(head)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df)[:2] == [row[2] for row in head]


@pytest.mark.parametrize(
    "above",
    [
        # Prose that opens on "Word, Name" and cites a year.
        ["Additionally, Puyvelde and colleagues (2014) set up a comparable study."],
        # A contribution statement: a colon after the initials, as no entry of the list has.
        ["Adams, A. B.: conceptualization and writing. Baker, C.: analysis (grant 2019-11)."],
        # Entries of another list: not in this list's order.
        [_apa("Young"), _apa("Zimmer")],
        # Entries cut off from the list by more rows than one entry has.
        [
            _apa("Adams"),
            "SUPPLEMENTARY TABLE 1 Doses applied.",
            "SUPPLEMENTARY TABLE 2 Primer sequences.",
            "SUPPLEMENTARY TABLE 3 Soil properties.",
            "SUPPLEMENTARY FIGURE 1 Rarefaction curves.",
            "SUPPLEMENTARY FIGURE 2 Venn diagrams.",
        ],
    ],
)
def test_rows_above_the_list_that_are_not_its_head_are_left(above):
    contents = _headed([(1, 7, text) for text in above])

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [_apa(family) for family in _LIST_FAMILIES]
    assert "list_head_reclaimed" not in contents.reference_boundary_reason_flags


def test_unsorted_list_reclaims_no_head():
    contents = _headed(
        [(1, 7, _apa("Adams")), (1, 7, _apa("Baker"))],
        families=["Young", "Clark", "Wells", "Davis", "Smith", "Evans"],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert len(ref_df) == 6


def test_sentence_inside_a_paragraph_is_not_an_entry_start():
    """Only a row that opens its paragraph opens an entry."""
    contents = _headed([(1, 7, "It was first described in the north."), (1, 7, _apa("Baker"))])
    closing = [s for s in contents.sentences if s.section_id == 1]
    for sentence in closing:
        sentence.paragraph_id = closing[0].paragraph_id

    ref_df = RefLocator(contents).collect_reference_rows()

    assert len(ref_df) == len(_LIST_FAMILIES)


def _numbered(numbers, *, shape="{}. ") -> list[str]:
    return [
        f"{shape.format(n)}A. B. Writer{n}, C. Other, A study of things. J. Exampl. {n}, 10–19 (2015)."
        for n in numbers
    ]


def _footnoted(note_numbers, *, note_page=7, shape="{}. ", list_numbers=range(4, 12)):
    """A list that opens at 4 on page 8, and footnotes holding numbered entries."""
    notes = _numbered(note_numbers, shape=shape)
    sections = [
        ("Acknowledgments", CanonicalSection.ACKNOWLEDGMENT),
        ("References", CanonicalSection.REFERENCES),
        *[(f"Footnote {i}", CanonicalSection.FOOTNOTE) for i in range(1, len(notes) + 1)],
    ]
    rows = [
        (1, 7, "We thank the reviewers."),
        *[(2, 8, text) for text in _numbered(list_numbers)],
        *[(3 + i, note_page, text) for i, text in enumerate(notes)],
    ]
    return _contents(sections, rows)


def test_numbered_list_head_boxed_as_footnotes_is_reclaimed():
    contents = _footnoted([1, 2, 3])

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == _numbered(range(1, 12))
    assert "list_head_reclaimed" in contents.reference_boundary_reason_flags


@pytest.mark.parametrize(
    "kwargs",
    [
        {"note_numbers": [1, 3]},  # entry 2 is nowhere
        {"note_numbers": [1, 2, 3], "shape": "[{}] "},  # numbered another way
        {"note_numbers": [1, 2, 3], "note_page": 5},  # not beside the list
        {"note_numbers": [1, 2, 2, 3]},  # two rows claim one number
        {"note_numbers": [1, 2, 3], "list_numbers": [4, 9, 10, 11, 12, 13, 14, 15]},
    ],
)
def test_numbered_footnotes_that_do_not_complete_the_list_are_left(kwargs):
    contents = _footnoted(**kwargs)

    ref_df = RefLocator(contents).collect_reference_rows()

    assert len(ref_df) == 8
    assert "list_head_reclaimed" not in contents.reference_boundary_reason_flags


def test_asterisk_marked_first_reference_does_not_reclaim_publisher_note() -> None:
    """Meta-analysis entries marked with a leading asterisk are already complete starts."""
    contents = _contents(
        [
            ("Publisher’s note", CanonicalSection.ENDNOTE),
            ("References", CanonicalSection.REFERENCES),
        ],
        [
            (
                1,
                11,
                "Any product that may be evaluated in this article is not guaranteed by the publisher.",
            ),
            (
                2,
                11,
                "∗Ada, E. (2016). Creative drama in early childhood. Kastamonu University.",
            ),
            (
                2,
                11,
                "Alexander, P. A. (2020). Quality systematic reviews. Rev. Educ. Res. 90, 6–23.",
            ),
        ],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert _texts(ref_df) == [
        "∗Ada, E. (2016). Creative drama in early childhood. Kastamonu University.",
        "Alexander, P. A. (2020). Quality systematic reviews. Rev. Educ. Res. 90, 6–23.",
    ]

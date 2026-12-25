"""Affiliation values after the reconcilers: cleaning, grounded re-join, folded dedup.

The author LLM returns one "; "-joined affiliation string per author, and the
numbered reconciler overwrites it with the printed definition. Both copy what
the page prints around the institution, and "; " is also a printed character.
The cases below are modelled on real tester and development papers (synthetic
institutions where the real text is not needed).
"""

import re
from collections.abc import Sequence

import pandas as pd
import pytest

from bibr.extract.core_metadata import (
    CoreMetadataExtractor,
    _clean_affiliation_value,
    _reconcile_affiliation_notes,
    _reconcile_back_matter_affiliations,
)
from bibr.extract.research_integrity import affiliation_key, collect_affiliations
from bibr.paper import PaperAuthor


def _author(author_id: int, given: str, family: str, affiliation: str = "") -> PaperAuthor:
    return PaperAuthor(author_id=author_id, given=given, family=family, affiliation=affiliation)


def _frame(*rows: tuple[int, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text_id": list(range(len(rows))),
            "page_number": [page for page, _ in rows],
            "text": [text for _, text in rows],
        }
    )


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # JNS/AMA house style: the list's connective before the next marker.
        (
            "Department of Neurological Surgery, Houston\r\nMethodist Hospital, Houston, "
            "Texas; and",
            "Department of Neurological Surgery, Houston Methodist Hospital, Houston, Texas",
        ),
        # A footnote definition ending in the corresponding author's address.
        (
            "Usher Institute, University of\r\nEdinburgh, Edinburgh, UK. E-mail: "
            "someone@example.ac.uk",
            "Usher Institute, University of Edinburgh, Edinburgh, UK",
        ),
        (
            "Department of Psychology, Example University, 00185 Rome, Italy; name@example.com",
            "Department of Psychology, Example University, 00185 Rome, Italy",
        ),
        (
            "Max Planck Institute for Example Research, Tel.: +49 89 1234",
            "Max Planck Institute for Example Research",
        ),
        (
            "Icahn School of Medicine \r\nat Mount Sinai, New York, NY, USA.",
            "Icahn School of Medicine at Mount Sinai, New York, NY, USA",
        ),
        # BMC / Springer pointers to the end-of-article list.
        (
            "Example University of Norway, Tromsø, Norway\r\nFull list of author information "
            "is available at the end of the article",
            "Example University of Norway, Tromsø, Norway",
        ),
        (
            "Department of Health, Example University; Extended author information available "
            "on the last page of the article",
            "Department of Health, Example University",
        ),
        (
            "School of Health Sciences, Example University, UK |",
            "School of Health Sciences, Example University, UK",
        ),
        ("Example Systems †", "Example Systems"),
        # PLOS marks equal contribution with a yin-yang sign after the last affiliation.
        ("Example University, Lagos, Nigeria ☯", "Example University, Lagos, Nigeria"),
        (
            "Example University, Lagos, Nigeria\n☯ These authors contributed equally to this "
            "work.\n* name@example.com",
            "Example University, Lagos, Nigeria",
        ),
        (
            "Example University, Lagos, Nigeria. These authors contributed equally to this work.",
            "Example University, Lagos, Nigeria",
        ),
        ("☯These authors contributed equally to this work.", ""),
        # Markers the LLM copied.
        (
            "1 Department of Radiology, Example Hospital",
            "Department of Radiology, Example Hospital",
        ),
        (
            "2. NIHR Example Research Centre, Bristol, UK.",
            "NIHR Example Research Centre, Bristol, UK",
        ),
        ("1Department of Physics, Example University", "Department of Physics, Example University"),
        ("a School of Chemistry, Example University", "School of Chemistry, Example University"),
        ("and", ""),
        # Must survive as printed. The numbered lists recognise the bare note by its words.
        ("These authors contributed equally", "These authors contributed equally"),
        (
            "Tel Aviv-Yaffo Academic College, Yaffo, Israel",
            "Tel Aviv-Yaffo Academic College, Yaffo, Israel",
        ),
        ("Department of X & Y, University Z", "Department of X & Y, University Z"),
        ("3M Company, St Paul, MN, USA", "3M Company, St Paul, MN, USA"),
        ("Example University, Boston, MA, U.S.A.", "Example University, Boston, MA, U.S.A."),
    ],
)
def test_affiliation_values_lose_what_is_printed_around_the_institution(raw, clean):
    assert _clean_affiliation_value(raw) == clean


def test_a_printed_inner_semicolon_is_not_a_second_affiliation():
    """One printed affiliation "..., Cambridge, MA, USA; Basel, Switzerland": the
    "; " split made "Basel, Switzerland" a row of its own for 11 authors."""
    printed = (
        "1 Disease Area Research, Example Biomedical Research, Cambridge, MA, USA; "
        "Basel, Switzerland"
    )
    frame = _frame((1, "Ann Lee1, Bo Chen1"), (1, printed))
    copied = (
        "Disease Area Research, Example Biomedical Research, Cambridge, MA, USA; Basel, Switzerland"
    )
    authors = [_author(1, "Ann", "Lee", copied), _author(2, "Bo", "Chen", copied)]

    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    texts, author_ids = collect_affiliations(authors)
    assert texts == [
        "Disease Area Research, Example Biomedical Research, Cambridge, MA, USA, Basel, Switzerland"
    ]
    assert author_ids == [[1, 2]]


def test_separately_printed_affiliations_stay_separate():
    """ "Example Systems" is not an institution word, but it was printed on its
    own, so it is the author's second affiliation and not a fragment."""
    frame = _frame(
        (1, "Ann Lee1,2"),
        (1, "1 Institute of Example Models, Example City, USA"),
        (1, "2 Example Systems"),
    )
    authors = [
        _author(1, "Ann", "Lee", "Institute of Example Models, Example City, USA; Example Systems")
    ]

    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Institute of Example Models, Example City, USA; Example Systems"
    )


def test_connective_and_contact_tails_never_become_affiliations():
    """World Neurosurgery and EMBO Reports styles, through the numbered reconciler:
    the export had an affiliation "and", and an e-mail in another author's row."""
    frame = _frame(
        (1, "Ann Lee1 and Bo Chen1,2"),
        (
            1,
            "From the 1 Department of Neurological Surgery, Houston\r\nMethodist Hospital, "
            "Houston, Texas; and 2 Department of Neurological Surgery, Example College of "
            "Medicine, Houston, Texas.",
        ),
    )
    authors = [_author(1, "Ann", "Lee", "x"), _author(2, "Bo", "Chen", "y")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    texts, author_ids = collect_affiliations(authors)
    assert texts == [
        "Department of Neurological Surgery, Houston Methodist Hospital, Houston, Texas",
        "Department of Neurological Surgery, Example College of Medicine, Houston, Texas",
    ]
    assert author_ids == [[1, 2], [2]]

    frame = _frame(
        (1, "Ann Lee1 and Bo Chen2"),
        (
            1,
            "1 Department of Example Studies, Example University, Edinburgh, UK. "
            "2 Usher Institute, University of\r\nEdinburgh, Edinburgh, UK. E-mail: "
            "someone@example.ac.uk",
        ),
    )
    authors = [_author(1, "Ann", "Lee"), _author(2, "Bo", "Chen")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert (
        authors[0].affiliation == "Department of Example Studies, Example University, Edinburgh, UK"
    )
    assert authors[1].affiliation == "Usher Institute, University of Edinburgh, Edinburgh, UK"


def test_llm_markers_emails_and_marker_only_parts_are_dropped():
    frame = _frame(
        (1, "Ann Lee1,2"),
        (1, "1 Department of Psychology, Example University, Rome, Italy; name@example.com"),
    )
    authors = [
        _author(
            1,
            "Ann",
            "Lee",
            "1 Department of Psychology, Example University, Rome, Italy; name@example.com; "
            "2; 3; 2 Department of Psychology, Example University, Rome, Italy.",
        )
    ]

    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == "Department of Psychology, Example University, Rome, Italy"


def test_a_remark_of_the_model_is_no_affiliation():
    frame = _frame((1, "Ann Lee1, Bo Yang2"), (1, "Note Institute, Lake University, York, UK"))
    authors = [
        _author(1, "Ann", "Lee", "(Note: Paper just says '1' - wait, no affiliation is listed)"),
        _author(2, "Bo", "Yang", "Note Institute, Lake University, York, UK"),
    ]

    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert [a.affiliation for a in authors] == ["", "Note Institute, Lake University, York, UK"]


def test_variants_of_one_institution_are_one_row():
    """Exact-string dedup listed the same institution twice: once as the
    reconciler copied it (line breaks, "LondonUK"), once as the LLM wrote it."""
    authors = [
        _author(1, "A", "B", "Department of Epidemiology, University College London,\r\nLondonUK"),
        _author(2, "C", "D", "Department of Epidemiology, University College London, London, UK"),
        _author(3, "E", "F", "Department of Public Health & Primary Care, Universität Bern"),
        _author(4, "G", "H", "Department of Public Health and Primary Care, Universitat Bern"),
    ]

    texts, author_ids = collect_affiliations(authors)

    assert texts == [
        "Department of Epidemiology, University College London, London, UK",
        "Department of Public Health & Primary Care, Universität Bern",
    ]
    assert author_ids == [[1, 2], [3, 4]]


def test_the_folded_key_keeps_different_institutions_and_other_scripts_apart():
    assert affiliation_key("Department of Nursing, University A") != affiliation_key(
        "Department of Nursing, University B"
    )
    assert affiliation_key("東京大学医学部") == "東京大学医学部"


# ── grounding: affiliation text the paper does not print ──────────────────


def test_an_affiliation_printed_nowhere_in_the_paper_is_dropped():
    """RSC-style: the definitions were page-1 footnotes outside the LLM's
    context, and it answered with a university the paper never prints."""
    frame = _frame(
        (1, "Ann Lee a and Bo Chen b"),
        (1, "a School of Mechanical Engineering, Qinghai University, Xining 810016, China"),
        (1, "b Faculty of Materials, Example University of Technology, Beijing, China"),
    )
    authors = [
        _author(
            1,
            "Ann",
            "Lee",
            "a School of Materials Science and Engineering, Liaocheng University, "
            "Liaocheng 252059, P. R. China",
        ),
        _author(2, "Bo", "Chen", "Faculty of Materials, Example University of Technology, Beijing"),
    ]

    dropped = CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == ""
    assert authors[1].affiliation == (
        "Faculty of Materials, Example University of Technology, Beijing"
    )
    assert dropped == [
        (
            1,
            "School of Materials Science and Engineering, Liaocheng University, "
            "Liaocheng 252059, P. R. China",
        )
    ]


def test_an_unprinted_component_is_pruned_from_a_printed_affiliation():
    """World-knowledge completion: "University at Buffalo" became "University at
    Buffalo, State University of New York", which the paper does not print."""
    frame = _frame(
        (1, "Ann Lee3"),
        (
            10,
            "3 Department of Epidemiology, School of Public Health, University at Buffalo, "
            "Buffalo, NY, USA.",
        ),
    )
    authors = [
        _author(
            1,
            "Ann",
            "Lee",
            "Department of Epidemiology, School of Public Health, University at Buffalo, "
            "State University of New York, Buffalo, NY, USA",
        )
    ]

    dropped = CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Department of Epidemiology, School of Public Health, University at Buffalo, "
        "Buffalo, NY, USA"
    )
    assert dropped == [(1, "State University of New York")]


def test_ocr_typos_and_text_only_the_llm_saw_are_grounded():
    """The LLM silently corrects an OCR typo ("Universily"); an author table the
    LLM context carried is not in the sentence frame. Neither is an invention."""
    frame = _frame((1, "Ann Lee, Department of Physics, Universily of Exampleton, UK"))
    authors = [
        _author(1, "Ann", "Lee", "Department of Physics, University of Exampleton, UK"),
        _author(2, "Bo", "Chen", "Institute of Table Studies, Example Hospital, Paris"),
    ]

    dropped = CoreMetadataExtractor._normalize_author_affiliations(
        authors, frame, context_text="Bo Chen | Institute of Table Studies, Example Hospital"
    )

    assert dropped == []
    assert authors[0].affiliation == "Department of Physics, University of Exampleton, UK"
    assert authors[1].affiliation == "Institute of Table Studies, Example Hospital, Paris"


async def test_the_extractor_warns_about_dropped_affiliations():
    from unittest import mock

    from bibr.paper_contents import PaperContents
    from bibr.schemas import AuthorLLM, CoreMetadataLLM

    frame = pd.DataFrame(
        {
            "section_name": ["Title", "Title"],
            "page_number": [1, 1],
            "text": ["A Study of Things", "Ann Lee and Bo Chen, Example University, Utrecht"],
        }
    )
    contents = mock.Mock(spec=PaperContents)
    contents.sentences_df = frame
    contents.detected_headers = []
    contents.detected_footers = []
    contents.layout_hints = []
    contents.sections = []
    contents.sentences = []
    contents.processing_warnings = []
    locator = mock.MagicMock()
    locator.get_cutoff_index.return_value = 2
    locator.collect_core_metadata_rows.return_value = frame.copy()
    llm_client = mock.MagicMock()
    llm_client.extract_core_metadata = mock.AsyncMock(
        return_value=CoreMetadataLLM(
            title="A Study of Things",
            authors=[
                AuthorLLM(given="Ann", family="Lee", affiliation="Example University, Utrecht"),
                AuthorLLM(given="Bo", family="Chen", affiliation="Invented Polder University"),
            ],
            keywords=[],
        )
    )
    extractor = CoreMetadataExtractor(
        contents, llm_client=llm_client, locator=locator, email_harvester=mock.MagicMock()
    )

    metadata = await extractor.extract()

    assert [author.affiliation for author in metadata.authors] == [
        "Example University, Utrecht",
        "",
    ]
    issues = [i for i in extractor.validation_issues if i.code == "VAL_AFFILIATION_UNGROUNDED"]
    assert len(issues) == 1
    assert issues[0].evidence_ids == ("author:2",)
    assert "Invented Polder University" in issues[0].message


# ── numbered reconciler: byline markers and end-of-article lists ─────────


def _sectioned_frame(*rows: tuple[int, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text_id": list(range(len(rows))),
            "page_number": [page for page, _, _ in rows],
            "section_type": [section for _, section, _ in rows],
            "text": [text for _, _, text in rows],
        }
    )


def test_symbols_between_name_and_number_do_not_block_the_marker():
    """medRxiv style "Moe#*1", "Vance%5*": those authors kept the LLM value
    while their co-authors got the printed one."""
    frame = _frame(
        (1, "Ann Moe#*1, Bo Lund#2,4, Cy Rossi%1 and Di Vance%5*"),
        (1, "1 Department of Example Research, Example Institute, Cambridge, MA, USA"),
        (1, "2 Preclinical Unit, Example Pharma, Basel, Switzerland"),
        (1, "4 Fellowship Program, Example Pharma, Basel, Switzerland"),
        (1, "5 Department of Medicine, Example School of Medicine, New York, NY, USA"),
    )
    authors = [
        _author(1, "Ann", "Moe", "llm"),
        _author(2, "Bo", "Lund", "llm"),
        _author(3, "Cy", "Rossi", "llm"),
        _author(4, "Di", "Vance", "llm"),
    ]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert [author.affiliation for author in authors] == [
        "Department of Example Research, Example Institute, Cambridge, MA, USA",
        "Preclinical Unit, Example Pharma, Basel, Switzerland; "
        "Fellowship Program, Example Pharma, Basel, Switzerland",
        "Department of Example Research, Example Institute, Cambridge, MA, USA",
        "Department of Medicine, Example School of Medicine, New York, NY, USA",
    ]


@pytest.mark.parametrize(
    ("given", "family", "byline"),
    [
        # The LLM drops the period the byline prints.
        ("Robyn A", "Frankel", "Robyn A. Frankel1,2 and Bo Chen1"),
        # A degree between the name and the numbers.
        ("Robyn", "Frankel", "Robyn Frankel MSci1,2*, Bo Chen PhD1"),
        ("Robyn", "Frankel", "Robyn Frankel, MD,1,2 and Bo Chen, MD1"),
        # BMJ: an ORCID icon was dropped and left a comma before the numbers.
        ("Robyn", "Frankel", "Robyn Frankel ,1,2 Bo Chen 1"),
    ],
)
def test_name_variants_degrees_and_a_comma_do_not_block_the_marker(given, family, byline):
    frame = _frame(
        (1, byline),
        (1, "1 Department of Psychology, Example University, Toronto, ON, Canada"),
        (1, "2 Example Research Institute, Toronto, ON, Canada"),
    )
    authors = [_author(1, given, family, "llm"), _author(2, "Bo", "Chen", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Department of Psychology, Example University, Toronto, ON, Canada; "
        "Example Research Institute, Toronto, ON, Canada"
    )
    assert authors[1].affiliation == (
        "Department of Psychology, Example University, Toronto, ON, Canada"
    )


def test_a_name_that_only_starts_like_the_author_is_not_their_marker():
    frame = _frame(
        (1, "Ann Leeba1 and Bo Chen2"),
        (1, "1 Department of Psychology, Example University, Toronto, ON, Canada"),
        (1, "2 Example Research Institute, Toronto, ON, Canada"),
    )
    authors = [_author(1, "Ann", "Lee", "llm"), _author(2, "Bo", "Chen", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "llm"


def test_an_end_of_article_list_typed_acknowledgment_fills_only_open_markers():
    """BMC: page 1 defines the corresponding author's markers and points to the
    end of the article; that block was typed acknowledgment, so marker 3 stayed
    open and the LLM's guess was exported."""
    frame = _sectioned_frame(
        (1, "title", "Erik Berg1,2* and Cato Moe3"),
        (
            1,
            "footnote",
            "* Correspondence: someone@example.no 1 Nordland Example Hospital, Bodø, Norway\r\n"
            "2 Example Arctic University of Norway, Tromsø, Norway\r\nFull list of author "
            "information is available at the end of the article",
        ),
        (9, "acknowledgment", "3 Nord Example University, Bodø, Norway."),
        (9, "acknowledgment", "1 Somewhere Else University, Oslo, Norway."),
    )
    authors = [_author(1, "Erik", "Berg", "guess A"), _author(2, "Cato", "Moe", "guess B")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[1].affiliation == "Nord Example University, Bodø, Norway"
    assert authors[0].affiliation == (
        "Nordland Example Hospital, Bodø, Norway; Example Arctic University of Norway, "
        "Tromsø, Norway"
    )


def test_the_late_tier_is_not_read_for_body_sections():
    frame = _sectioned_frame(
        (1, "title", "Erik Berg3"),
        (5, "results", "3 Department of Example Results, Example University, Oslo, Norway"),
    )
    authors = [_author(1, "Erik", "Berg", "Example University, Oslo")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "Example University, Oslo"


def _headed_frame(*rows: tuple[int, str, str | None, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text_id": list(range(len(rows))),
            "page_number": [page for page, _, _, _ in rows],
            "section_type": [section for _, section, _, _ in rows],
            "section_name": [name for _, _, name, _ in rows],
            "text": [text for _, _, _, text in rows],
        }
    )


@pytest.mark.parametrize(
    "heading",
    [
        "Author details",
        "Author information",
        "Authors\u2019 affiliations:",
        "Affiliations",
        "Authors and Affiliations",
        "Information about the authors",
    ],
)
def test_an_end_of_article_list_is_read_under_its_own_heading_whatever_its_type(heading):
    """A run with no LLM types the "Author details" section unknown. Page 1
    defines nothing here, so every author stayed without an affiliation."""
    frame = _headed_frame(
        (1, "title", None, "Erik Berg1* , Cato Moe2,3 and Ann Lee3"),
        (
            1,
            "footnote",
            None,
            "Full list of author information is available at the end of the article",
        ),
        (13, "unknown", heading, "1 Example Care Unit, Example University, Oslo, Norway."),
        (13, "unknown", heading, "2 Department of Example Research, Nord College, Bodø, Norway."),
        (13, "unknown", heading, "3 Example Brookes University, Oxford, UK."),
    )
    authors = [_author(1, "Erik", "Berg"), _author(2, "Cato", "Moe"), _author(3, "Ann", "Lee")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert [author.affiliation for author in authors] == [
        "Example Care Unit, Example University, Oslo, Norway",
        "Department of Example Research, Nord College, Bodø, Norway; "
        "Example Brookes University, Oxford, UK",
        "Example Brookes University, Oxford, UK",
    ]


def test_biographies_under_the_author_heading_define_no_marker():
    """ "Authors' information" also opens biographical notes, which mention a
    number mid-sentence and never open with a marker."""
    frame = _headed_frame(
        (1, "title", None, "Erik Berg3"),
        (
            9,
            "unknown",
            "Authors' information",
            "EB leads 3 Example University departments and is professor at the Example "
            "Hospital, Oslo, Norway.",
        ),
    )
    authors = [_author(1, "Erik", "Berg", "kept")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "kept"


def test_an_unknown_section_with_another_heading_stays_unread():
    frame = _headed_frame(
        (1, "title", None, "Erik Berg3"),
        (5, "unknown", "Experiment 2", "3 University departments of Example College took part."),
    )
    authors = [_author(1, "Erik", "Berg", "kept")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "kept"


# ── #107: markers glued to the institution ────────────────────────────────

_GLUED_BYLINE = (
    "Ann Hale∗,†,1 , Bo Chen†,1,2 , Cy Holt†,1,3 , Di\r\n"
    "Berg†,1,4 , Ed Nair1 , Flo Kale1 , Gus Amin5 , Hal Thorn3"
)
_GLUED_DEFINITIONS = (
    "1 Institute of Example Models, 2University of Example Valley, "
    "3Example Tech\r\n4Northfield University 5Example Systems †"
)


def test_glued_markers_bound_each_definition():
    """One spaced "1 " and glued "2University", "3Example", ...: definition 1 ran
    to the end of the line and became every marker-1 author's affiliation."""
    frame = _frame((1, _GLUED_BYLINE), (1, _GLUED_DEFINITIONS))
    authors = [
        _author(1, "Ann", "Hale"),
        _author(2, "Bo", "Chen"),
        _author(3, "Cy", "Holt"),
        _author(4, "Di", "Berg"),
        _author(5, "Ed", "Nair"),
        _author(6, "Flo", "Kale"),
        _author(7, "Gus", "Amin", "Example Systems"),
        _author(8, "Hal", "Thorn", "Example Tech"),
    ]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    texts, author_ids = collect_affiliations(authors)
    assert texts == [
        "Institute of Example Models",
        "University of Example Valley",
        "Northfield University",
        "Example Systems",
        "Example Tech",
    ]
    # "Example Tech" carries no institution word, so marker 3 does not resolve
    # and Holt keeps no reconciled value; Thorn keeps the LLM's.
    assert author_ids == [[1, 2, 4, 5, 6], [2], [4], [7], [8]]


def test_a_definition_that_runs_into_another_never_overwrites_the_llm_value():
    """Backstop: no author uses marker 2, so "2University" does not bound
    definition 1, which then holds two institutions and is not used."""
    frame = _frame(
        (1, "Ann Lee1 and Bo Chen3"),
        (1, "1 Institute of Example Models, 2University of Example, 3 Example College, UK"),
    )
    authors = [
        _author(1, "Ann", "Lee", "Institute of Example Models"),
        _author(2, "Bo", "Chen", "Example College, UK"),
    ]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "Institute of Example Models"
    assert authors[1].affiliation == "Example College, UK"


def test_accented_department_and_a_hyphenated_street_number_do_not_compete():
    frame = _frame(
        (1, "Nia Jones1, Bo Yang2"),
        (1, "1Département de Biologie, Québec, Canada. 2City Hospital, 10-1 North Road, York, UK."),
    )
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Département de Biologie, Québec, Canada",
        "City Hospital, 10-1 North Road, York, UK",
    ]


def test_a_digit_glued_to_a_word_that_is_not_a_marker_stays_text():
    """ "3D Printing" and "3M" are not glued markers even when the byline uses 3."""
    frame = _frame(
        (1, "Ann Lee1 and Bo Chen3"),
        (1, "1 Example University, 3D Printing Laboratory, 3M Company, St Paul, MN, USA"),
        (1, "3 Other College, Oxford, UK"),
    )
    authors = [_author(1, "Ann", "Lee"), _author(2, "Bo", "Chen")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Example University, 3D Printing Laboratory, 3M Company, St Paul, MN, USA"
    )
    assert authors[1].affiliation == "Other College, Oxford, UK"


# ── #117: first-page affiliation footnotes in the author context ──────────


def _footnote_extractor(frame: pd.DataFrame) -> CoreMetadataExtractor:
    extractor = object.__new__(CoreMetadataExtractor)
    extractor.sentences_df = frame
    return extractor


def test_first_page_affiliation_footnotes_are_collected():
    frame = _sectioned_frame(
        (1, "title", "A Study of Things"),
        (1, "footnote", "a Department of Psychology, Example University, Utrecht, The Netherlands"),
        (1, "footnote", "© 2024 The Authors. Published by Example Press."),
        (1, "footnote", "Received 1 May 2024; accepted 2 June 2024"),
        (1, "footnote", "Correspondence to: Ann Lee, Example University, Utrecht"),
        (1, "footnote", "b School of Medicine, Other College, Leeds, UK. E-mail: bo@example.org"),
        (2, "footnote", "c Institute of Elsewhere, Page Two University, Delft"),
        (1, "introduction", "d Center for Results, Body Text University, Bonn"),
    )

    found = _footnote_extractor(frame)._front_page_footnote_affiliations("Ann Lee and Bo Chen")

    assert found == [
        "a Department of Psychology, Example University, Utrecht, The Netherlands",
        "b School of Medicine, Other College, Leeds, UK. E-mail: bo@example.org",
    ]


def test_footnotes_already_in_the_context_or_over_budget_are_not_added():
    long_tail = ", ".join(["Example Street"] * 200)
    frame = _sectioned_frame(
        (1, "footnote", "Department of Psychology, Example University, Utrecht"),
        (1, "footnote", f"School of Medicine, Other College, {long_tail}"),
        (1, "footnote", "Institute of Later, Third University, Delft"),
    )
    extractor = _footnote_extractor(frame)

    found = extractor._front_page_footnote_affiliations(
        "Ann Lee\nDepartment of Psychology, Example University, Utrecht"
    )

    assert found == []
    assert extractor._front_page_footnote_affiliations("") == [
        "Department of Psychology, Example University, Utrecht"
    ]


async def test_the_author_llm_sees_the_first_page_affiliation_footnotes():
    from unittest import mock

    from bibr.paper_contents import PaperContents
    from bibr.schemas import AuthorLLM, CoreMetadataLLM

    frame = pd.DataFrame(
        {
            "section_name": ["Title", "Title", "Footnote"],
            "section_type": ["title", "title", "footnote"],
            "page_number": [1, 1, 1],
            "text": [
                "A Study of Things",
                "Ann Lee and Bo Chen",
                "Department of Psychology, Example University, Utrecht, The Netherlands",
            ],
        }
    )
    contents = mock.Mock(spec=PaperContents)
    contents.sentences_df = frame
    contents.detected_headers = []
    contents.detected_footers = []
    contents.layout_hints = []
    contents.sections = []
    contents.sentences = []
    contents.processing_warnings = []
    locator = mock.MagicMock()
    locator.get_cutoff_index.return_value = 2
    locator.collect_core_metadata_rows.return_value = frame.iloc[:2].copy()
    llm_client = mock.MagicMock()
    llm_client.extract_core_metadata = mock.AsyncMock(
        return_value=CoreMetadataLLM(
            title="A Study of Things",
            authors=[AuthorLLM(given="Ann", family="Lee"), AuthorLLM(given="Bo", family="Chen")],
            keywords=[],
        )
    )
    extractor = CoreMetadataExtractor(
        contents, llm_client=llm_client, locator=locator, email_harvester=mock.MagicMock()
    )

    await extractor.extract()

    authors_text = llm_client.extract_core_metadata.await_args.kwargs["authors_text"]
    assert authors_text.endswith(
        "\n\n[Affiliation footnotes printed on the first page]\n"
        "Department of Psychology, Example University, Utrecht, The Netherlands"
    )


def test_a_glued_marker_before_an_acronym_bounds_the_definition():
    """ "..., South Korea, 5E.T.S. de Ingenieria ...": the glued 5 before an
    acronym ended nothing, so definition 4 ran into definition 5."""
    frame = _frame(
        (1, "Ann Lee3,4 and Bo Chen5"),
        (
            1,
            "3 Example Business School, Example University, Asan, South Korea, "
            "4Korea Example Institute of Science and Technology, College of Business, "
            "Seoul, South Korea, 5E.T.S. de Ingenieria Example, Technical University "
            "of Example, Madrid, Spain",
        ),
    )
    authors = [_author(1, "Ann", "Lee"), _author(2, "Bo", "Chen")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Example Business School, Example University, Asan, South Korea; "
        "Korea Example Institute of Science and Technology, College of Business, "
        "Seoul, South Korea"
    )
    assert authors[1].affiliation == (
        "E.T.S. de Ingenieria Example, Technical University of Example, Madrid, Spain"
    )


# ── review follow-ups: negative cases ─────────────────────────────────────


def test_a_correspondence_address_is_not_a_byline_marker():
    frame = _frame(
        (1, "Jane Doe* and John Smith"),
        (1, "Department of Psychology, Example University, Cambridge, MA, USA"),
        (1, "*Correspondence: Jane Doe, 77 Massachusetts Avenue, Cambridge, MA 02139, USA"),
    )
    llm = "Department of Psychology, Example University, Cambridge, MA, USA"
    authors = [_author(1, "Jane", "Doe", llm), _author(2, "John", "Smith", llm)]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert [author.affiliation for author in authors] == [llm, llm]


def test_an_email_address_is_not_a_byline_marker():
    frame = _frame(
        (1, "Jane A. Doe and John Smith"),
        (1, "1 Department of Psychology, Example University, Boston, MA, USA"),
        (1, "2 Department of Biology, Other University, Boston, MA, USA"),
        (1, "E-mail: jane.doe2@example.com"),
    )
    llm = "Department of Psychology, Example University, Boston, MA, USA"
    authors = [_author(1, "Jane", "Doe", llm)]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == llm


def test_the_late_tier_does_not_rescue_a_number_page_one_defines_twice():
    """A combined issue restarts its numbering: page 1 defines 1 twice, so
    the author is not reconciled, and a later page must not decide."""
    frame = _sectioned_frame(
        (1, "title", "Jane Doe1"),
        (1, "title", "1 Department of Chemistry, Alpha University, Oslo, Norway"),
        (1, "title", "Next article. Ola Nordmann1"),
        (1, "title", "1 Department of Physics, Beta University, Bergen, Norway"),
        (2, "unknown", "1 Department of Geology, Gamma University, Tromso, Norway"),
    )
    authors = [_author(1, "Jane", "Doe", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "llm"


def test_the_late_tier_does_not_read_body_prose():
    llm = "Department of Psychology, Example University, Leeds, UK"
    frame = _sectioned_frame(
        (1, "title", "Jane Doe1,2"),
        (1, "title", "1 Department of Psychology, Example University, Leeds, UK"),
        (1, "title", "2 These authors contributed equally"),
        (
            3,
            "unknown",
            "In Experiment 2 University students were recruited from the participant pool.",
        ),
    )
    authors = [_author(1, "Jane", "Doe", llm)]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == llm


def test_an_expanded_abbreviation_is_grounded_and_a_translation_is_not():
    frame = _frame(
        (1, "Ann Lee, Dept. of Psychology, Univ. of Toronto, Toronto, ON, Canada"),
        (1, "Bo Chen, Institut fur Example, Universitat Wien, Wien, Austria"),
    )
    authors = [
        _author(1, "Ann", "Lee", "Department of Psychology, University of Toronto, Toronto, ON"),
        _author(2, "Bo", "Chen", "University of Vienna, Vienna, Austria"),
    ]

    dropped = CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == "Department of Psychology, University of Toronto, Toronto, ON"
    assert authors[1].affiliation == ""
    assert dropped == [(2, "University of Vienna, Vienna, Austria")]


def test_a_run_of_symbols_after_a_name_is_matched_in_linear_time():
    import time

    frame = _frame((1, "Jane Doe " + "* " * 40 + "Notes"))
    authors = [_author(1, "Jane", "Doe", "llm")]

    started = time.perf_counter()
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert time.perf_counter() - started < 0.1
    assert authors[0].affiliation == "llm"


def test_a_number_that_is_part_of_the_name_is_not_a_marker():
    assert _clean_affiliation_value("12 de Octubre University Hospital, Madrid, Spain") == (
        "12 de Octubre University Hospital, Madrid, Spain"
    )
    assert _clean_affiliation_value("12 Department of Surgery, Example Hospital") == (
        "Department of Surgery, Example Hospital"
    )


@pytest.mark.parametrize("gap", [",\r\n", ",  ", ", "])
def test_a_contact_line_split_across_lines_is_not_a_byline_marker(gap):
    frame = _frame(
        (1, "Jane Doe and John Smith"),
        (1, f"Correspondence: Jane Doe{gap}77 Massachusetts Avenue, Cambridge, MA 02139, USA"),
    )
    authors = [_author(1, "Jane", "Doe", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "llm"


def test_dotted_initials_from_the_model_still_match_the_byline():
    frame = _frame(
        (1, "J.A. Doe1 and Bo Chen2"),
        (1, "1 Department of Psychology, Example University, Leeds, UK"),
        (1, "2 Department of Biology, Other University, York, UK"),
    )
    authors = [_author(1, "J.A.", "Doe", "llm"), _author(2, "Bo", "Chen", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "Department of Psychology, Example University, Leeds, UK"


@pytest.mark.parametrize(
    "contact",
    [
        "*Correspondence: Jane Doe ,2 Main Street, Springfield, USA",
        "Correspondence to Jane Doe,2 Main Street, Springfield, USA",
        "Jane Doe,2 Main Street, Springfield, USA; jane.doe@example.org",
    ],
)
def test_a_contact_line_with_a_stray_comma_does_not_overwrite_the_value(contact):
    llm = "Department of Chemistry, Example University, Oslo, Norway"
    frame = _frame(
        (1, "Jane Doe* and John Smith2"),
        (1, "2 Department of Biology, Other University, Bergen, Norway"),
        (1, contact),
    )
    authors = [_author(1, "Jane", "Doe", llm), _author(2, "John", "Smith", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == llm
    assert authors[1].affiliation == "Department of Biology, Other University, Bergen, Norway"


def test_a_glued_stray_comma_in_the_byline_is_still_a_marker():
    frame = _frame(
        (1, "Jane Doe ,1,2 John Roe 2"),
        (1, "1 Department of Chemistry, Example University, Oslo, Norway"),
        (1, "2 Department of Biology, Other University, Bergen, Norway"),
    )
    authors = [_author(1, "Jane", "Doe", "llm"), _author(2, "John", "Roe", "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == (
        "Department of Chemistry, Example University, Oslo, Norway; "
        "Department of Biology, Other University, Bergen, Norway"
    )
    assert authors[1].affiliation == "Department of Biology, Other University, Bergen, Norway"


@pytest.mark.parametrize(
    ("given", "family", "byline"),
    [
        ("Kristen", "St. John", "Kristen St. John1"),
        ("Th.", "Muller", "Th. Muller1"),
        ("J.-P.", "Martin", "J.-P. Martin1"),
        ("Ma. Cristina", "Santos", "Ma. Cristina Santos1"),
        ("Kristen", "St John", "Kristen St. John1"),
    ],
)
def test_a_name_with_an_abbreviated_token_matches_the_byline(given, family, byline):
    frame = _frame(
        (1, f"{byline} and Bo Chen2"),
        (1, "1 Department of Biology, Example University, Oslo, Norway"),
        (1, "2 Department of Physics, Other University, Bergen, Norway"),
    )
    authors = [_author(1, given, family, "llm")]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == "Department of Biology, Example University, Oslo, Norway"


@pytest.mark.parametrize("section", ["acknowledgment", "funding"])
def test_the_late_tier_does_not_read_acknowledgment_prose(section):
    llm = "Department of Psychology, Example University, Leeds, UK"
    frame = _sectioned_frame(
        (1, "title", "Jane Doe1,2"),
        (1, "title", "1 Department of Psychology, Example University, Leeds, UK"),
        (1, "title", "2 These authors contributed equally"),
        (3, section, "We thank the 2 University hospitals in Oslo for access."),
    )
    authors = [_author(1, "Jane", "Doe", llm)]

    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)

    assert authors[0].affiliation == llm


def test_full_name_notes_allow_groups_after_a_contact_and_orcid():
    authors = [
        _author(1, "Nia", "Jones"),
        _author(2, "Bo", "Yang"),
        _author(3, "Jo", "Young"),
        _author(4, "Beth", "West"),
    ]
    frame = _sectioned_frame(
        (4, "footnote", "*Corresponding author: Nia Jones, Lake University, York, UK."),
        (
            4,
            "footnote",
            "E-mail: nia@example.org. https://orcid.org/1234-5678-9876-123X "
            "Bo Yang, Jo Young and Beth West, City Hospital, York, UK. "
            "https://orcid.org/1234-5678-9876-1234",
        ),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK",
        *["City Hospital, York, UK"] * 3,
    ]


def test_late_author_heading_and_decomposed_accents():
    authors = [_author(1, "Jo", "Mu\u0308ller"), _author(2, "Bo", "Yang")]
    frame = _headed_frame(
        (1, "title", "", "An example"),
        (
            6,
            "endnote",
            "Corresponding Authors",
            "Jo Müller − Lake University, York, UK; Email: jo@example.uk",
        ),
        (6, "unknown", "Authors", "Bo Yang – City Hospital, York, UK"),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK",
        "City Hospital, York, UK",
    ]


@pytest.mark.parametrize(
    "heading", ["Author affiliations", "Nia Jones orcid.org/1234-5678-9876-123X"]
)
def test_orcid_directory_assigns_the_following_address_in_the_same_section(heading):
    authors = [_author(1, "NIA", "JONES"), _author(2, "Bo", "Yang")]
    frame = _headed_frame(
        (1, "title", "", "An example"),
        (5, "unknown", heading, "Nia Jones orcid.org/1234-5678-9876-123X"),
        (5, "unknown", heading, "Lake University, York, UK"),
        (6, "unknown", heading, "Bo Yang https://orcid.org/1234-5678-9876-1234"),
        (6, "unknown", heading, "Hill College, London, UK"),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK",
        "Hill College, London, UK",
    ]


@pytest.mark.parametrize(
    ("heading", "after_name", "last_heading"),
    [
        ("References", [], "References"),
        ("Affiliations", ["Contact the editorial office."], "Affiliations"),
        ("Affiliations", [], "Funding"),
        ("Affiliations", ["The authors received a grant."], "Affiliations"),
        ("Affiliations", ["She is a professor at City Hospital, Leeds, UK."], "Affiliations"),
    ],
)
def test_orcid_directory_does_not_skip_rows_or_borrow_another_sections_text(
    heading, after_name, last_heading
):
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    frame = _headed_frame(
        (1, "title", "", "An example"),
        (5, "unknown", heading, "Nia Jones orcid.org/1234-5678-9876-123X"),
        (5, "unknown", heading, "Lake University, York, UK"),
        (5, "unknown", heading, "Bo Yang orcid.org/1234-5678-9876-1234"),
        *((5, "unknown", heading, text) for text in after_name),
        (5, "unknown", last_heading, "Hill College, London, UK"),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert not any(a.affiliation for a in authors)


@pytest.mark.parametrize(
    ("page", "kind", "heading"), [(4, "footnote", ""), (9, "endnote", "Article information")]
)
def test_a_complete_initials_directory_can_assign_multiple_institutions(page, kind, heading):
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    frame = _headed_frame(
        (3, "title", "", "An example"),
        (
            page,
            kind,
            heading,
            "From the Lake University, York, UK (NJ, BY); Hill College, London, UK (NJ).",
        ),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK; Hill College, London, UK",
        "Lake University, York, UK",
    ]


@pytest.mark.parametrize(
    "line",
    [
        "Nia Jones and Bo Yang, Lake University, York, UK.",
        "Lake University, York, UK (NJ, BY); Hill College, London, UK (SC).",
        "Funding from Lake University, York, UK (NJ, BY).",
        "The study was conducted at Lake University, York, UK (NJ, BY).",
    ],
)
def test_unlabelled_second_page_notes_require_a_complete_initials_directory(line):
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    frame = _sectioned_frame((1, "title", "An example"), (2, "footnote", line))
    _reconcile_affiliation_notes(authors, frame)
    assert not any(a.affiliation for a in authors)


def test_initials_group_multiple_institutions_and_stop_before_correspondence():
    authors = [_author(1, "Nia-Jean", "Ølsen"), _author(2, "B.", "Yang"), _author(3, "Jo", "Reed")]
    frame = _sectioned_frame(
        (1, "title", "An example"),
        (
            7,
            "unknown",
            "Authors’ Affiliations: Lake University, York, UK; and City Hospital, York, UK (NJO, BY); "
            "and Hill College, London, UK (J.R.). Address correspondence to: Jo Reed, London.",
        ),
    )
    _reconcile_affiliation_notes(authors, frame)
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)
    shared = "Lake University, York, UK; City Hospital, York, UK"
    assert [a.affiliation for a in authors] == [shared, shared, "Hill College, London, UK"]


def test_initials_account_for_the_whole_byline_in_a_front_footnote():
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    frame = _sectioned_frame(
        (
            1,
            "footnote",
            "DOI: 10.1234/abc. Lake University, York, UK (NJ, BY). Contact: Nia Jones.",
        ),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == ["Lake University, York, UK"] * 2


@pytest.mark.parametrize(
    ("section", "note"),
    [
        ("unknown", "Nia Jones and Bo Yang, Lake University, York, UK"),
        ("footnote", "Nia Jones, Lake University, York, UK"),
        ("footnote", "Nia Jones and Bo Yang, contributed equally at Lake University, York, UK"),
        ("footnote", "Funding from Lake University, York, UK (NJ, BY, JR)."),
        ("footnote", "Lake University, York, UK (NJ, BY)."),
        ("footnote", "Lake University, York, UK (NJ, BY, JR, NHS)."),
    ],
)
def test_do_not_guess_affiliations_from_prose_or_incomplete_evidence(section, note):
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang"), _author(3, "Jo", "Reed")]
    _reconcile_affiliation_notes(authors, _sectioned_frame((1, section, note)))
    assert not any(a.affiliation for a in authors)


def test_even_a_labelled_list_cannot_resolve_ambiguous_initials():
    authors = [
        _author(1, "Nia", "Jones"),
        _author(2, "Bo", "Yang"),
        _author(3, "Jo", "Reed"),
        _author(4, "Jay", "Roth"),
    ]
    frame = _sectioned_frame(
        (1, "footnote", "Affiliations: Lake University, York, UK (NJ, BY, JR)."),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert not any(a.affiliation for a in authors)


_AT_LAKE, _AT_CITY, _AT_HILL = (
    "Lake University, York, UK",
    "City Hospital, Leeds, UK",
    "Hill College, London",
)


@pytest.mark.parametrize(
    ("page", "kind", "label", "names"),
    [
        # JAMA: family names at the end of the article, "(B. Yang)" where two share one.
        (9, "unknown", "Author Affiliations: ", ("Jones, B. Yang", "J. Yang", "Reed, Jones")),
        # The CDC's journal: initials and family names in a note on page 1.
        (
            1,
            "footnote",
            "Author affiliations: ",
            ("N.A. Jones, B. Yang", "J. Yang", "J. Reed, N.A. Jones"),
        ),
        (9, "unknown", "Affiliations: ", ("Jones and B. Yang", "Jo Yang", "Reed, Jones")),
    ],
)
def test_a_labelled_list_names_the_people_of_each_address_in_brackets(page, kind, label, names):
    authors = [
        _author(1, "Nia A.", "Jones"),
        _author(2, "Bo", "Yang"),
        _author(3, "Jo", "Yang"),
        _author(4, "Jo", "Reed"),
    ]
    listed = "; ".join(
        f"{a} ({n})" for a, n in zip((_AT_LAKE, _AT_CITY, _AT_HILL), names, strict=True)
    )
    frame = _headed_frame((1, "title", "", "An example"), (page, kind, "", f"{label}{listed}."))
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [
        f"{_AT_LAKE}; {_AT_HILL}",
        _AT_LAKE,
        _AT_CITY,
        _AT_HILL,
    ]


def test_a_list_in_brackets_goes_on_in_the_next_column():
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang"), _author(3, "Jo", "Reed")]
    frame = _headed_frame(
        (1, "footnote", "", f"Author affiliations: {_AT_LAKE} (N. Jones); City"),
        (1, "footnote", "", f"Hospital, Leeds, UK (B. Yang); {_AT_HILL} (J. Reed)"),
    )
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == [_AT_LAKE, _AT_CITY, _AT_HILL]


@pytest.mark.parametrize(
    ("label", "names", "expected"),
    [
        (
            "Author Affiliations: ",
            ("Jones", "Yang"),
            ["", "", ""],
        ),  # which Yang? one link is no list
        ("Author Affiliations: ", ("Jones", "Novak, J. Yang"), [_AT_LAKE, "", _AT_CITY]),
        ("", ("Jones", "B. Yang, J. Yang"), ["", "", ""]),  # nothing says what the list is
    ],
)
def test_a_name_in_brackets_that_fits_no_author_or_two_gets_no_address(label, names, expected):
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang"), _author(3, "Jo", "Yang")]
    text = f"{label}{_AT_LAKE} ({names[0]}); {_AT_CITY} ({names[1]})."
    _reconcile_affiliation_notes(authors, _headed_frame((1, "footnote", "", text)))
    assert [a.affiliation for a in authors] == expected


def test_a_byline_printed_twice_takes_the_addresses_of_the_second_copy():
    from bibr.schemas import AuthorLLM

    first = [AuthorLLM(given="Nia", family="Jones"), AuthorLLM(given="Bo", family="Yang")]
    second = [
        AuthorLLM(given="Nia", family="Jones", affiliation=_AT_LAKE),
        AuthorLLM(given="Bo", family="Yang", affiliation=_AT_CITY),
    ]
    for printed in ([*first, *second], [*second, *first]):
        authors = CoreMetadataExtractor._convert_llm_authors(printed)
        assert [(a.author_id, a.family, a.affiliation) for a in authors] == [
            (1, "Jones", _AT_LAKE),
            (2, "Yang", _AT_CITY),
        ]


def test_do_not_overwrite_existing_links_or_resolve_competing_addresses():
    frame = _sectioned_frame(
        (1, "footnote", "Nia Jones and Bo Yang, Lake University, York, UK"),
        (1, "footnote", "Nia Jones, Hill College, London, UK"),
    )
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    _reconcile_affiliation_notes(authors, frame)
    assert [a.affiliation for a in authors] == ["", ""]
    authors[0].affiliation = "Existing"
    _reconcile_affiliation_notes(authors, frame.iloc[:1])
    assert [a.affiliation for a in authors] == ["Existing", ""]


_BACK_MATTER_NOTE = "*Author affiliations can be found in the back matter of this article"
_PAGE_1_ADDRESS = "Lake Institute, Lake University, 12 Main Street, York, UK"


def _byline_with_one_address() -> list[PaperAuthor]:
    """Every author with the corresponding author's address, as page 1 alone reads."""
    names = [("NIA B.", "JONES"), ("ZOË K. L.", "MÜLLER"), ("BO", "YANG"), ("KIT", "LANE-POE")]
    authors = [
        _author(i, given, family, _PAGE_1_ADDRESS) for i, (given, family) in enumerate(names, 1)
    ]
    authors[0].corresponding = True
    return authors


def _back_matter_frame(*rows: tuple[int, str, str], note: str = _BACK_MATTER_NOTE) -> pd.DataFrame:
    return _headed_frame(
        (1, "unknown", "", note),
        (1, "unknown", "CORRESPONDING AUTHOR:", f"Nia B. Jones {_PAGE_1_ADDRESS}"),
        (8, "coi", "COMPETING INTERESTS", "The authors have no competing interests."),
        *((page, "endnote", heading, text) for page, heading, text in rows),
        (10, "references", "REFERENCES", "Yang, B. (2020). Hill College, London, UK."),
    )


def test_each_author_gets_the_address_the_back_matter_lists_under_their_name():
    authors = _byline_with_one_address()
    heading = "AUTHOR AFFILIATIONS"
    frame = _back_matter_frame(
        # Two affiliations; then a degree, unspaced initials and what the ORCID link leaves.
        (
            8,
            heading,
            "Nia B. Jones orcid.org/0000-0001-0000-0001 Lake University, York, UK; "
            "Hill College, London, UK",
        ),
        (8, heading, "Zoë K.L. Müller, MD, PhD orcid.org/0000-0001-0000-0002"),
        (8, heading, ".g"),
        (8, heading, "uy urarorc.org--- City Hospital, Leeds, UK"),
        # The list runs over the page: a running foot, and a name printed twice.
        (8, heading, "Jones et al. Example Journal DOI: 10.9999/example.1"),
        (9, heading, "Bo Yang orcid.org/0000-0001-0000-0003"),
        (9, heading, "Bo Yang orcid.org/0000-0001-0000-0003 Moor Institute, Bath, UK"),
        # A name without an ORCID was read as a heading.
        (9, "Kit Lane-Poe", "Lake University, York, UK"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK; Hill College, London, UK",
        "City Hospital, Leeds, UK",
        "Moor Institute, Bath, UK",
        "Lake University, York, UK",
    ]


@pytest.mark.parametrize(
    ("printed", "address"),
    [
        # A capital letter outside A to Z and À to Þ is one too.
        ("Łódź University, Łódź, Poland", "Łódź University, Łódź, Poland"),
        ("İzmir Hospital, İzmir, Turkey", "İzmir Hospital, İzmir, Turkey"),
        (".g šorarc.org Žilina University, Slovakia", "Žilina University, Slovakia"),
        # Better no address than one without its first word.
        ("de Moor University, Leeds, UK", ""),
    ],
)
def test_only_what_an_orcid_link_leaves_comes_off_a_back_matter_address(printed, address):
    authors = _byline_with_one_address()[:2]
    frame = _back_matter_frame(
        (8, "Affiliations", "Nia B. Jones orcid.org/0000-0001-0000-0001 Hill College, York, UK"),
        (8, "Affiliations", f"Zoë K.L. Müller orcid.org/0000-0001-0000-0002 {printed}"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == ["Hill College, York, UK", address]


def test_the_back_matter_list_may_consist_of_headings_and_print_the_family_name_first():
    authors = _byline_with_one_address()[:2]
    frame = _back_matter_frame(
        (8, "Jones Nia B. orcid.org/0000-0001-0000-0001", "Lake University, York, UK"),
        (8, "Müller Zoë K. L. orcid.org/0000-0001-0000-0002", "City Hospital, Leeds, UK"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK",
        "City Hospital, Leeds, UK",
    ]


def test_a_back_matter_name_without_an_orcid_may_share_the_row_with_its_address():
    authors = _byline_with_one_address()
    heading = "AUTHOR AFFILIATIONS"
    frame = _back_matter_frame(
        # The address under the first name was not read, and the next one is not theirs.
        (8, heading, "Nia B. Jones orcid.org/0000-0001-0000-0001"),
        (8, heading, "Zoë K.L. Müller City Hospital, Leeds, UK"),
        (8, heading, "Bo Yang Brain and Cognition, KU Leuven, Leuven, Belgium"),
        (8, heading, "Kit Lane-Poe thanks the Moor Institute, Bath, UK"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        _PAGE_1_ADDRESS,
        "City Hospital, Leeds, UK",
        "Brain and Cognition, KU Leuven, Leuven, Belgium",
        "",
    ]


def test_an_author_missing_from_the_back_matter_list_keeps_no_foreign_address():
    authors = _byline_with_one_address()
    heading = "AUTHOR AFFILIATIONS"
    frame = _back_matter_frame(
        # Two names read into one row: the address belongs to the second.
        (
            8,
            heading,
            "Zoë K. L. Müller orcid.org/0000-0001-0000-0002 Bo Yang orcid.org/0000-0001-0000-0003",
        ),
        (8, heading, "Moor Institute, Bath, UK"),
        # An address whose name is not in the byline, and one whose name was not read.
        (8, heading, "Kit Lane-Poe orcid.org/0000-0001-0000-0004"),
        (8, heading, "Ada Unlisted orcid.org/0000-0001-0000-0005"),
        (8, heading, "Hill College, London, UK"),
        (8, heading, "City Hospital, Leeds, UK"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    # The address on page 1 is the corresponding author's.
    assert [a.affiliation for a in authors] == [_PAGE_1_ADDRESS, "", "Moor Institute, Bath, UK", ""]


def test_a_back_matter_list_that_adds_a_job_title_leaves_the_address_as_it_is():
    authors = _byline_with_one_address()[:2]
    frame = _back_matter_frame(
        (8, "Affiliations", "Nia B. Jones orcid.org/0000-0001-0000-0001"),
        (8, "Affiliations", f"Professor and Director, {_PAGE_1_ADDRESS}"),
        (8, "Affiliations", "Zoë K. L. Müller orcid.org/0000-0001-0000-0002"),
        (8, "Affiliations", f"Sleep Clinic, City Hospital, {_PAGE_1_ADDRESS}"),
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        _PAGE_1_ADDRESS,
        f"Sleep Clinic, City Hospital, {_PAGE_1_ADDRESS}",
    ]


@pytest.mark.parametrize(
    ("note", "heading", "name"),
    [
        # Page 1 does not refer to the list; its address may be everybody's.
        ("*Correspondence to the first author", "AUTHOR AFFILIATIONS", "Bo Yang"),
        # The names stand in another section, or are not in the byline.
        (_BACK_MATTER_NOTE, "AUTHOR CONTRIBUTIONS", "Bo Yang"),
        (_BACK_MATTER_NOTE, "AUTHOR AFFILIATIONS", "Ada Unlisted"),
        # Two authors could be meant.
        (_BACK_MATTER_NOTE, "AUTHOR AFFILIATIONS", "K. Lane-Poe"),
    ],
)
def test_without_a_readable_back_matter_list_nothing_changes(note, heading, name):
    authors = [*_byline_with_one_address(), _author(5, "KAY", "LANE-POE", _PAGE_1_ADDRESS)]
    frame = _back_matter_frame(
        (8, heading, f"{name} orcid.org/0000-0001-0000-0003 Moor Institute, Bath, UK"), note=note
    )
    _reconcile_back_matter_affiliations(authors, frame)
    assert {a.affiliation for a in authors} == {_PAGE_1_ADDRESS}


async def test_the_extractor_reads_the_back_matter_list():
    from unittest import mock

    from bibr.paper_contents import PaperContents
    from bibr.schemas import AuthorLLM, CoreMetadataLLM

    heading = "AUTHOR AFFILIATIONS"
    frame = _headed_frame(
        (1, "title", "Title", "A Study of Things"),
        (1, "title", "Title", f"Nia Jones and Bo Yang, {_PAGE_1_ADDRESS}. {_BACK_MATTER_NOTE}"),
        (8, "endnote", heading, "Nia Jones orcid.org/0000-0001-0000-0001 Hill College, York, UK"),
        (8, "endnote", heading, "Bo Yang orcid.org/0000-0001-0000-0002 Moor Institute, Bath, UK"),
    )
    contents = mock.Mock(spec=PaperContents)
    contents.sentences_df = frame
    contents.detected_headers = contents.detected_footers = contents.layout_hints = []
    contents.sections = contents.sentences = []
    contents.processing_warnings = []
    locator = mock.MagicMock()
    locator.get_cutoff_index.return_value = 2
    locator.collect_core_metadata_rows.return_value = frame.iloc[:2].copy()
    llm_client = mock.MagicMock()
    llm_client.extract_core_metadata = mock.AsyncMock(
        return_value=CoreMetadataLLM(
            title="A Study of Things",
            authors=[
                AuthorLLM(given="Nia", family="Jones", affiliation=_PAGE_1_ADDRESS),
                AuthorLLM(given="Bo", family="Yang", affiliation=_PAGE_1_ADDRESS),
            ],
            keywords=[],
        )
    )
    extractor = CoreMetadataExtractor(
        contents, llm_client=llm_client, locator=locator, email_harvester=mock.MagicMock()
    )

    metadata = await extractor.extract()

    assert [author.affiliation for author in metadata.authors] == [
        "Hill College, York, UK",
        "Moor Institute, Bath, UK",
    ]


def test_a_single_author_keeps_the_address_on_page_1():
    [author] = _byline_with_one_address()[:1]
    frame = _back_matter_frame(
        (8, "AUTHOR AFFILIATIONS", "Nia B. Jones orcid.org/0000-0001-0000-0001 Lake University, UK")
    )
    _reconcile_back_matter_affiliations([author], frame)
    assert author.affiliation == _PAGE_1_ADDRESS


def test_deferred_affiliation_footnote_requires_a_pointer_and_a_complete_list():
    frame = _sectioned_frame(
        (1, "title", "Nia Jones1,3, Bo Yang 2,3 and Kit Lane1"),
        (1, "footnote", "A full list of affiliations appears at the end of the paper."),
        (
            8,
            "footnote",
            "1 Lake University, York, UK. 2City Hospital, York, UK. "
            "3These authors contributed equally: Nia Jones, Bo Yang.",
        ),
    )
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang"), _author(3, "Kit", "Lane")]
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame.drop(1))
    assert not any(a.affiliation for a in authors)
    incomplete = frame.copy()
    incomplete.loc[2, "text"] = "1 Lake University, York, UK. 2City Hospital, York, UK."
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, incomplete)
    assert not any(a.affiliation for a in authors)
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame)
    assert [a.affiliation for a in authors] == [
        "Lake University, York, UK",
        "City Hospital, York, UK",
        "Lake University, York, UK",
    ]


def test_an_equal_contribution_note_with_a_place_shaped_tail_is_not_an_affiliation():
    frame = _frame((1, "Lake University, York, UK"))
    authors = [
        _author(
            1,
            "Nia",
            "Jones",
            "Lake University, York, UK; These authors contributed equally: Nia Jones, Bo Yang, Kit Lane",
        )
    ]
    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)
    assert authors[0].affiliation == "Lake University, York, UK"


def test_parse_affiliation_strips_leading_symbol_prefixed_roles():
    from bibr.extract.affiliation_rules import parse_affiliation

    p1 = parse_affiliation("†Research Assistant, University of Leeds, Leeds, UK")
    assert p1["institution"] == "University of Leeds"
    assert p1["city"] == "Leeds"
    assert p1["country"] == "UK"
    assert p1["department"] is None

    p2 = parse_affiliation("*Senior Lecturer, University of Manchester, Manchester, UK")
    assert p2["institution"] == "University of Manchester"
    assert p2["city"] == "Manchester"
    assert p2["country"] == "UK"
    assert p2["department"] is None


def _numbered(
    byline: str, *rows: tuple[int, str | None, str], front: str = "", footers: Sequence[str] = ()
) -> list[str]:
    """What the authors of *byline* ("Ada Kell1, Bo Lund2") get from (page, section, text) rows."""
    names = [re.sub(r"[\d,]", "", name).split() for name in re.split(r", (?=[A-Z])| and ", byline)]
    authors = [_author(n, *name) for n, name in enumerate(names, start=1)]
    kinds = {"Footnote 1": "footnote", "References": "references", "Study sites": "method"}
    # The classifier takes the list for an acknowledgment as well.
    kinds["Acknowledgments"] = kinds["Author information"] = "acknowledgment"
    kinds["Additional information"] = "endnote"
    frame = _headed_frame(
        (1, "title", "A Study of Tides", byline),
        (1, "title", "A Study of Tides", front),
        *((page, name and kinds.get(name, "unknown"), name, text) for page, name, text in rows),
    )
    CoreMetadataExtractor._reconcile_numbered_affiliations(authors, frame, footers)
    return [author.affiliation for author in authors]


_LAKE = "Lake University, Oslo, Norway"
_HILL = "Hill College, Leeds, UK"
_BAY = "Bay Hospital, Bergen, Norway"


def test_a_house_number_behind_a_comma_is_not_the_next_marker():
    street = "West Institute, Level 1, 8 Harbour Street, Perth, WA 6009, Australia"
    byline = "Ada Kell1, Bo Lund2 and Cy Moe8"
    rows = [(1, None, f"1 {street}"), (1, None, f"2 {_HILL}"), (1, None, f"8 {_BAY}")]
    assert _numbered(byline, *rows) == [street, _HILL, _BAY]
    # A list set in one line counts up by one behind its commas, also when its first marker is
    # on another line. Behind a semicolon any number is a marker.
    assert _numbered("Ada Kell1 and Bo Lund2", (1, None, f"1 {_LAKE}, 2 {_HILL}")) == [_LAKE, _HILL]
    rows = [(1, None, "1 Lake University,"), (1, None, f"Oslo, Norway, 2 {_HILL}")]
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == ["Lake University", _HILL]
    assert _numbered("Ada Kell1 and Bo Lund3", (1, None, f"1 {_LAKE}; 3 {_HILL}")) == [_LAKE, _HILL]


@pytest.mark.parametrize("second", ["2 icddr,b, Dhaka, Bangladesh", "2 İzmir University, Turkey"])
def test_an_unrecognised_marker_does_not_hide_the_ones_after_it(second):
    line = f"1 {_LAKE}, {second}, 3 {_HILL}, 4 {_BAY}"
    byline = "Ada Kell1, Bo Lund2, Cy Moe3 and Di Roth4"
    assert _numbered(byline, (1, None, line))[1:] == ["", _HILL, _BAY]
    # Where the text has lost marker 2, only the one after it goes with it.
    line = line.replace(second, second[2:])
    assert _numbered(byline, (1, None, line))[1:] == ["", "", _BAY]


@pytest.mark.parametrize(
    "institution",
    [
        "2nd Department of Medicine, Lake University, Oslo, Norway",
        "3R Imaging Network, Oslo, Norway",
    ],
)
@pytest.mark.parametrize("page", [1, 9])
def test_an_institution_that_opens_with_a_figure_is_defined_by_the_number_before_it(
    institution, page
):
    rows = [(page, "Author details", f"1 {_HILL}"), (page, "Author details", f"2 {institution}")]
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [_HILL, institution]


def test_an_ordinal_in_a_street_defines_nothing():
    street = "Institute of Seas, 2 3rd Ring Road, Beijing, China"
    rows = [(1, None, f"1 {street}"), (1, None, f"2 {_HILL}")]
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [street, _HILL]


def test_an_end_of_article_list_that_narrow_columns_broke_up_is_read_whole():
    byline = "Ada Kell1, Bo Lund2, Cy Moe3, Di Roth4 and Ed Voss5"
    rows = [
        f"1 {_LAKE}",
        "2CAS Key Laboratory of Tides, Institute of Seas, Qingdao, China",
        "3 Hill College,",
        "Leeds, UK",
        _BAY,  # printed "4 Bay Hospital, ..."
        "5 Nord University, School of Fisheries,",
        "Bergen, Norway",
        "Publisher's Note",
        "The publisher remains neutral with regard to claims in maps, Norway",
    ]
    assert _numbered(byline, *((9, "Author details", row) for row in rows)) == [
        _LAKE,
        "CAS Key Laboratory of Tides, Institute of Seas, Qingdao, China",
        _HILL,
        _BAY,
        "Nord University, School of Fisheries, Bergen, Norway",
    ]


@pytest.mark.parametrize(
    ("rows", "affiliations"),
    [
        # Two rows for one lost number, and a remark below the last definition.
        (
            [f"1 {_LAKE}", _HILL, _BAY, "3 Nord University, Bergen, Norway", "All rights reserved"],
            [_LAKE, "", "Nord University, Bergen, Norway"],
        ),
        # What comes behind "GA" is no part of it, and "All rights reserved" is no place.
        (
            ["1 University of Georgia, Athens, GA", "Received 4 May", f"2 {_HILL}"]
            + ["3 Bay Hospital,", "All rights reserved"],
            ["University of Georgia, Athens, GA", _HILL, "Bay Hospital"],
        ),
        # A row in place of definition 2 that is not a whole affiliation.
        ([f"1 {_LAKE}", "Hosted by Hill College", f"3 {_BAY}"], [_LAKE, "", _BAY]),
        ([f"1 {_LAKE}", "Printed in Leeds, UK", f"3 {_BAY}"], [_LAKE, "", _BAY]),
        # The name of the institution opens with a figure.
        (["3SC Institute, Bergen, Norway", f"1 {_LAKE}", f"2 {_HILL}"], [_LAKE, _HILL, ""]),
        # Text of another section below the heading: a definition takes three more rows at most.
        (
            ["1 Department of", *["tides, waves,"] * 3, _LAKE, f"2 {_HILL}", f"3 {_BAY}"],
            ["", _HILL, _BAY],
        ),
        # The row without a marker is the rest of "Bay University Hospital".
        (
            ["1 Department of Seas, Bay University", "Hospital, Bergen, Norway", f"3 {_HILL}"],
            ["Department of Seas, Bay University", "", _HILL],
        ),
        # A definition that ends in a country is whole, whatever follows its comma.
        (
            [
                f"1 {_LAKE},",
                "Received: 4 May 2026",
                f"2 {_HILL}",
                "3D models were made at a school",
            ],
            [_LAKE, _HILL, ""],
        ),
    ],
)
def test_a_row_without_a_marker_is_not_guessed(rows, affiliations):
    byline = "Ada Kell1, Bo Lund2 and Cy Moe3"
    assert _numbered(byline, *((9, "Author details", row) for row in rows)) == affiliations


def test_a_row_in_place_of_two_definitions_is_neither():
    rows = [(9, "Author details", text) for text in (f"1 {_LAKE}", _HILL, f"4 {_BAY}")]
    assert _numbered("Ada Kell1, Bo Lund2 and Cy Moe4", *rows) == [_LAKE, "", _BAY]


@pytest.mark.parametrize(
    "broken",
    [
        ["1 Lake University,", "12", "Oslo, Norway"],  # around a page number
        ["1 Department of", "Seas, Lake University,", "Oslo, Norway"],
    ],
)
@pytest.mark.parametrize("heading", ["Author details", "Author information"])
def test_a_definition_that_breaks_off_goes_on_in_the_rows_before_the_next_marker(broken, heading):
    rows = [(9, heading, text) for text in (*broken, f"2 {_HILL}")]
    whole = " ".join(row for row in broken if row != "12")[2:]
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [whole, _HILL]


def test_rows_without_a_marker_count_only_under_the_heading_of_the_list():
    rows = [(9, "Acknowledgments", f"1 {_LAKE}"), (9, "Acknowledgments", _HILL)]
    rows.append((9, "Acknowledgments", f"3 {_BAY}"))
    assert _numbered("Ada Kell1, Bo Lund2 and Cy Moe3", *rows) == [_LAKE, "", _BAY]


def test_definitions_taken_for_footnotes_belong_to_the_list_on_their_page():
    rows = [(9, "Author details", f"1 {_LAKE}"), (9, "Footnote 1", f"2 {_HILL}")]
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [_LAKE, _HILL]
    rows[1] = (5, "Footnote 1", f"2 {_HILL}")
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [_LAKE, ""]


@pytest.mark.parametrize(
    ("note", "second"),
    [
        (f"1 {_BAY}", _HILL),  # a number that the list defines
        ("2 See Kell, Tides, Oxford University Press, Oxford, 1999.", ""),
        ("2 The tides were measured by Hill College, Leeds, UK.", ""),
        ("Visitors to the 2 Hill College, Leeds, UK", ""),
    ],
)
def test_a_footnote_of_the_text_beside_the_list_is_no_affiliation(note, second):
    rows = [(9, "Author details", f"1 {_LAKE}"), (9, "Footnote 1", note)]
    if second:
        rows.append((9, "Author details", f"2 {second}"))
    assert _numbered("Ada Kell1 and Bo Lund2", *rows) == [_LAKE, second]


_POINTER = "Full list of author information is available at the end of the article"
_WORKS = [
    (8, "References", "1 Kell A. Tides of Norway. Oslo: University Press; 2020."),
    (8, "References", "2 Institute of Seas. Report on tides. Bergen, Norway; 2021."),
    (8, "References", "3 Moe C. Tides at school. Sea 2020;4:1-9."),
]


@pytest.mark.parametrize(
    "pointer",
    [
        "For numbered affiliations see end of article",
        "A full list of affiliations appears at the end of the paper",
        _POINTER,
        "Extended author information available on the last page of the article",
    ],
)
@pytest.mark.parametrize("section", ["References", "© The Author(s) 2026"])
def test_a_front_page_pointer_leads_to_a_list_under_no_heading(pointer, section):
    byline = "Ada Kell1, Bo Lund2 and Cy Moe3"
    rows = [*_WORKS, *((9, section, f"{n} {x}") for n, x in enumerate((_LAKE, _HILL, _BAY), 1))]
    assert _numbered(byline, *rows, front=pointer) == [_LAKE, _HILL, _BAY]
    assert _numbered(byline, *rows) == ["", "", ""]
    # One row that cannot be read leaves its own author open. Without the last one the rows
    # are no list for this byline.
    rows[4] = (9, section, "ii ???")
    assert _numbered(byline, *rows, front=pointer) == [_LAKE, "", _BAY]
    assert _numbered(byline, *rows[:5], front=pointer) == ["", "", ""]


@pytest.mark.parametrize("section", ["Additional information", None])
def test_nature_prints_the_pointer_in_a_footer_and_the_list_among_its_end_notes(section):
    byline = "Ada Kell1, Bo Lund2,3 and Cy Moe3"
    pointer = "A full list of affiliations appears at the end of the paper. e-mail: a.kell@lake.no"
    rows = [
        (9, "Additional information", "Correspondence should be addressed to Ada Kell."),
        (9, section, f"1 {_LAKE}."),
        (9, section, f"2{_HILL}."),
        (9, section, "3These authors contributed equally: Bo Lund, Cy Moe."),
    ]
    assert _numbered(byline, *_WORKS, *rows) == ["", "", ""]
    assert _numbered(byline, *_WORKS, *rows, footers=["1", pointer]) == [_LAKE, _HILL, ""]
    # npj journals set the whole list as one paragraph.
    whole = (9, section, " ".join(text for *_, text in rows[1:]))
    assert _numbered(byline, *_WORKS, whole, footers=[pointer]) == [_LAKE, _HILL, ""]


def test_a_heading_read_as_a_loose_line_announces_the_list_on_its_page():
    # BMJ journals print the list in the last column of the discussion.
    byline = "Ada Kell1, Bo Lund2 and Cy Moe3"
    pointer = "For numbered affiliations see end of article"
    rows = [
        *((7, "Study sites", f"{n} {x}") for n, x in enumerate((_LAKE, _HILL, _BAY), 1)),
        *_WORKS,
    ]
    heading = "Author affiliations"
    assert _numbered(byline, *rows, front=pointer) == ["", "", ""]
    assert _numbered(byline, *rows, (7, None, heading), front=pointer) == [_LAKE, _HILL, _BAY]
    assert _numbered(byline, *rows, (7, None, heading)) == ["", "", ""]
    assert _numbered(byline, *rows, (6, None, heading), front=pointer) == ["", "", ""]


def test_a_list_under_no_heading_is_read_almost_whole_or_not_at_all():
    def listed(*definitions):
        rows = [(9, "References", f"{n} {x}") for n, x in enumerate(definitions, 1)]
        return [*_WORKS, *((*row[:2], "ii ???") if "?" in row[2] else row for row in rows)]

    four = "Ada Kell1, Bo Lund2, Cy Moe3 and Di Roth4"
    assert _numbered(four, *listed(_LAKE, _HILL, _BAY), front=_POINTER) == [""] * 4
    five = f"{four}, Ed Voss5"
    assert _numbered(five, *listed(_LAKE, "?", _HILL, "?", _BAY), front=_POINTER) == [""] * 5


def test_a_list_under_no_heading_ends_where_its_count_does():
    byline = "Ada Kell1, Bo Lund2 and Cy Moe3"
    rows = [
        *_WORKS,
        *((9, "References", f"{n} {x}") for n, x in enumerate((_LAKE, _HILL, _BAY), 1)),
    ]
    rows.append((9, "References", "2 Nord University, Bergen, Norway"))
    assert _numbered(byline, *rows, front=_POINTER) == [_LAKE, _HILL, _BAY]
    rows[4:5] = [(9, "References", "The journal is open."), (9, "References", "Rights reserved.")]
    assert _numbered(byline, *rows, front=_POINTER) == ["", "", ""]


def test_other_numbered_rows_are_not_the_list_a_pointer_announces():
    byline = "Ada Kell1, Bo Lund2 and Cy Moe3"
    assert _numbered(byline, *_WORKS, front=_POINTER) == ["", "", ""]
    # Study sites, printed ahead of the references or, as in Nature, behind them.
    sites = [(7, "Study sites", f"{n} {x}") for n, x in enumerate((_BAY, _HILL, _LAKE), 1)]
    centres = [(page, "Centres", text) for page, _, text in sites]
    assert _numbered(byline, *centres, *_WORKS, front=_POINTER) == ["", "", ""]
    assert _numbered(byline, *_WORKS, *sites, front=_POINTER) == ["", "", ""]
    # A list under its own heading is the one, also when a definition is missing.
    listed = [(9, "Author details", f"1 {_LAKE}"), (9, "Author details", f"2 {_HILL}")]
    assert _numbered(byline, *_WORKS, *listed, *centres, front=_POINTER) == [_LAKE, _HILL, ""]
    # That heading on page 1 is over the pointer itself, not over a list.
    front = (1, "Author details", "The authors work at sea.")
    assert _numbered(byline, front, *_WORKS, *centres, front=_POINTER) == [_BAY, _HILL, _LAKE]


def test_a_pointer_leads_to_a_footnote_with_the_whole_list():
    # Every number is accounted for, so the addresses need no country.
    note = "1 University of Georgia, Athens, GA; 2 Hill College, Boston, MA"
    byline = "Ada Kell1 and Bo Lund2"
    georgia, hill = "University of Georgia, Athens, GA", "Hill College, Boston, MA"
    assert _numbered(byline, (5, "Footnote 1", note), front=_POINTER) == [georgia, hill]
    # It fills only what a list under its own heading leaves open, and one number is no list.
    listed = (9, "Author details", f"1 {_LAKE}")
    assert _numbered(byline, (5, "Footnote 1", note), listed, front=_POINTER) == [_LAKE, hill]
    note = (5, "Footnote 1", f"1 {_LAKE}")
    assert _numbered("Ada Kell1 and Bo Lund1", note, front=_POINTER) == ["", ""]


def test_a_comment_that_repeats_its_byline_over_the_addresses_defines_the_numbers():
    rows = [
        (3, "Ada Kell1 & Bo Lund1,2", f"1 {_LAKE}"),
        (3, "Ada Kell1 & Bo Lund1,2", f"2 {_HILL}"),
    ]
    assert _numbered("Ada Kell and Bo Lund", *rows) == [_LAKE, f"{_LAKE}; {_HILL}"]
    # A heading that names one author of two is not the byline.
    rows = [(3, "Ada Kell1", text) for _, _, text in rows]
    assert _numbered("Ada Kell and Bo Lund", *rows) == ["", ""]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#117: affiliations printed in the margin column of page 1, with the authors' "
        "names in brackets behind them, reach no author"
    ),
)
async def test_margin_column_affiliations_with_bracketed_names_reach_their_authors():
    """The Lancet prints "Institution (Prof A B Name PhD, C D Name MD); ..." beside the abstract."""
    from bibr.schemas import AuthorLLM, CoreMetadataLLM
    from tests.layout_pages import ReadingLlmClient, post_parse_pages, region

    title = "Long-Term Outcomes of Therapy in Adults"
    medicine = "Department of Medicine, Northbridge University, Northbridge, UK"
    health = "School of Public Health, Southwell College, Southwell, UK"
    page = [
        region("doc_title", title, (260, 80, 940, 140)),
        region("text", "Alice B Smith, Carol D Jones, Edward F Brown", (260, 150, 940, 190)),
        region("paragraph_title", "Summary", (260, 210, 940, 230)),
        region(
            "text",
            "Background We conducted a multicentre randomised trial across forty hospitals.",
            (260, 240, 940, 420),
        ),
        region(
            "text",
            f"{medicine} (Prof A B Smith PhD, C D Jones MD); {health} (E F Brown PhD)",
            (40, 440, 230, 880),
        ),
        region("paragraph_title", "Introduction", (260, 500, 940, 520)),
        region(
            "text",
            "Long-term outcomes after therapy remain uncertain in adults.",
            (260, 530, 940, 800),
        ),
    ]

    def answer(_text: str, authors_text: str) -> CoreMetadataLLM:
        def printed(affiliation: str) -> str:
            return affiliation if affiliation in authors_text else ""

        return CoreMetadataLLM(
            title=title,
            authors=[
                AuthorLLM(given="Alice B", family="Smith", affiliation=printed(medicine)),
                AuthorLLM(given="Carol D", family="Jones", affiliation=printed(medicine)),
                AuthorLLM(given="Edward F", family="Brown", affiliation=printed(health)),
            ],
        )

    paper = await post_parse_pages([page], llm_client=ReadingLlmClient(answer))

    assert [author.family for author in paper.metadata.authors] == ["Smith", "Jones", "Brown"]
    assert [author.affiliation for author in paper.metadata.authors] == [medicine, medicine, health]


def test_llm_reasoning_note_is_rejected_as_affiliation():
    frame = _frame((1, "Department of Physics, University of Leeds. 1 Some note."))
    authors = [
        _author(
            1,
            "Jane",
            "Doe",
            "(Note: Paper just says '1' - wait, no affiliation is listed on page 1)",
        ),
        _author(
            2,
            "John",
            "Roe",
            "(Note: Paper just says '1' - wait, maybe Department of Physics, University of Leeds)",
        ),
    ]

    CoreMetadataExtractor._normalize_author_affiliations(authors, frame)

    assert authors[0].affiliation == ""
    assert not authors[1].affiliation.startswith("(Note:")

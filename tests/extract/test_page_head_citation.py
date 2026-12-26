"""The volume, issue, pages and journal a paper prints in its running heads.

Every line is one a journal prints, with made-up names and numbers where the
real ones don't matter.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bibr.extract.page_head_citation import (
    PrintedLocator,
    apply_page_heads,
    choose_page_head,
    read_locators,
    read_page_heads,
)
from bibr.input.file import InputFile
from bibr.models import PaperAuthor, PaperMetadata
from bibr.paper import Paper
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence
from bibr.pipeline.stages.post_parse import _read_page_heads


def _read(line: str) -> list[tuple]:
    return [
        (found.volume, found.issue, found.first_page, found.last_page, found.year)
        for found in read_locators(line)
    ]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("BMC Psychology (2026) 14:1934", ("14", None, "1934", None, 2026)),
        ("Moreau and Okafor Trials (2026) 27:88 Page 2 of 14", ("27", None, "88", None, 2026)),
        ("Metabolomics (2027) 23:1", ("23", None, "1", None, 2027)),
        (
            "European Heart Journal - Digital Health (2026) 7, ztag193",
            ("7", None, "ztag193", None, 2026),
        ),
        ("Regenerative Therapy 34 (2027) 101209", ("34", None, "101209", None, 2027)),
        ("Phys. Med. Biol. 71 (2026) 125001 (14pp)", ("71", None, "125001", None, 2026)),
        ("Cognition 12 (2019) 345–360", ("12", None, "345", "360", 2019)),
        ("J. Clin. Med. 2026, 15, 9561 2 of 20", ("15", None, "9561", None, 2026)),
        ("Brain Communications, 2026, 8(6), fcag439", ("8", "6", "fcag439", None, 2026)),
        ("BMJ Open 2026;16:e122811. doi:10.5555/x", ("16", None, "e122811", None, 2026)),
        ("Korean J Med Educ 2026 Dec; 38(4): 316-323", ("38", "4", "316", "323", 2026)),
        ("J Korean Med Sci. 2026 Nov 30;41(46):e290", ("41", "46", "e290", None, 2026)),
        ("Int J 2026;30(Suppl 2):S100-106", ("30", "Suppl 2", "S100", "106", 2026)),
        ("Aquaculture Nutrition, 2026; 2026:4378460", ("2026", None, "4378460", None, 2026)),
        ("Medicine 2026;105:49(e51782).", ("105", "49", "e51782", None, 2026)),
        (
            "Vascular Health and Risk Management 2026:22 638981",
            ("22", None, "638981", None, 2026),
        ),
        ("Risk Management 2026:22 1234–1250", ("22", None, "1234", "1250", 2026)),
        ("Otori et al., Sci. Adv. 12, eaek0033 (2026)", ("12", None, "eaek0033", None, 2026)),
        ("Vivarium 64, 3–4 (2026), 211–230", ("64", "3–4", "211", "230", 2026)),
        ("Vivarium 64, 3–4 (2026) 211–230", ("64", "3–4", "211", "230", 2026)),
        ("Polar Records 45, nos. 3–4 (2026): 211–230", ("45", "3–4", "211", "230", 2026)),
        ("Zeitschrift für Eis 45, Heft 3 (2026), 211–230", ("45", "3", "211", "230", 2026)),
        ("Revista de Hielo, vol. 45, núm. 3 (2026), pp. 211-230", ("45", "3", "211", "230", 2026)),
        ("Revista de Gelo, vol. 45, n.º 3 (2026), pp. 211-230", ("45", "3", "211", "230", 2026)),
        # A title that ends in a number is not a volume before its issue.
        ("Ice atlas 3. NeuroImage 206 (2026) 116189", ("206", None, "116189", None, 2026)),
        ("Ice sheets 2. Nat. Methods 22, 2258–2263 (2026)", ("22", None, "2258", "2263", 2026)),
        (
            "Ross et al., 2026, iScience 29, 118292 December 22, 2026",
            ("29", None, "118292", None, 2026),
        ),
        ("Molecular Medicine REPORTS 35: 30, 2027", ("35", None, "30", None, 2027)),
        ("JMIR Form Res 2026 | vol. 10 | e96104 | p. 1", ("10", None, "e96104", None, 2026)),
        (
            "MEDICAL EDUCATION ONLINE 2026, VOL. 31, NO. 1, 2769635",
            ("31", "1", "2769635", None, 2026),
        ),
        ("PNAS 2026 Vol. 123 No. 49 e2621377123", ("123", "49", "e2621377123", None, 2026)),
        ("2026 • Vol. 16 • 04325", ("16", None, "04325", None, 2026)),
        ("Imaging Neuroscience, Volume 4, 2026", ("4", None, None, None, 2026)),
        (
            "Nature Aging | Volume 6 | December 2026 | 1234–1245",
            ("6", None, "1234", "1245", 2026),
        ),
        ("Cureus 18(11): e120323. DOI 10.5555/x", ("18", "11", "e120323", None, None)),
        # The issue stands between the volume and the year or the pages.
        (
            "Neural Systems, Vol. 36, No. 3 (2026) 2650012 (15 pages)",
            ("36", "3", "2650012", None, 2026),
        ),
        ("Jurnal Psikologi, Vol. 12 No. 3 (2026): 211-230", ("12", "3", "211", "230", 2026)),
        ("J. Glaciol., Vol. 45, No. 3, 211–230 (2026)", ("45", "3", "211", "230", 2026)),
        ("J. Glaciol., Vol. 45, No. 3: 211-230, 2026", ("45", "3", "211", "230", 2026)),
        ("Health Science Reports 9, no. 3 (2026): e73524", ("9", "3", "e73524", None, 2026)),
        ("Arch Med Sci 2026; 22, 3: 433–438", ("22", "3", "433", "438", 2026)),
        ("Adv Clin Exp Med 2026, 35, 3, 345–351", ("35", "3", "345", "351", 2026)),
        ("Psihologijske teme, 35 (2026), 3, 427-445", ("35", "3", "427", "445", 2026)),
        ("tijdschrift voor psychiatrie 68 (2026) 3, 211-220", ("68", "3", "211", "220", 2026)),
        ("Central European History 98, 3 (2026), 211–230", ("98", "3", "211", "230", 2026)),
        ("Glacier Letters 98, 3 (2026): 211–230. https://x", ("98", "3", "211", "230", 2026)),
        ("JHEP 03 (2026) 045", ("3", None, "045", None, 2026)),
        ("Journal of Glaciology, 53:3, 332-345, DOI: 10.5555/x", ("53", "3", "332", "345", None)),
        (
            "Journal of Glaciology, Volume 45, Issue 3, 2026, Pages 211-230, https://x",
            ("45", "3", "211", "230", 2026),
        ),
        ("Glacier Letters (2026) 194, pp123–130", ("194", None, "123", "130", 2026)),
        ("Glacier Letters Vol. 45, Issue 3: 211-230. https://x", ("45", "3", "211", "230", None)),
        ("HemaSphere (2026) 10:3(e521)", ("10", "3", "e521", None, 2026)),
        ("Atmos. Chem. Phys., 26, 1234–1250, 2026", ("26", None, "1234", "1250", 2026)),
        # A last page can be shortened, and the dash can be a minus sign.
        ("Korean J Med Educ 2026; 38(4): 316-23", ("38", "4", "316", "323", 2026)),
        ("J. Am. Chem. Soc. 2026, 148, 1234\u22121250", ("148", None, "1234", "1250", 2026)),
    ],
)
def test_the_forms_journals_print(line, expected):
    assert _read(line) == [expected]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # The pages of the PDF after the article number.
        ("Journal of Cognition, 9(1): 12, pp. 1–20. DOI: https://x", ("9", "1", "12", None)),
        ("Annals of Global Health. 2026; 92(1): 134, 1–10.", ("92", "1", "134", None)),
        (
            "Journal of Open Psychology Data, 14: 11, pp. 1–21. DOI: https://x",
            ("14", None, "11", None),
        ),
        # ... and instead of it.
        ("SLEEP Advances, 2026, 7, 1–16", ("7", None, None, None)),
        ("J. Am. Chem. Soc. 2026, 148, 1\u221216", ("148", None, None, None)),
        # A bare number at the end is the number of the printed page.
        ("Vascular Health 2026 Vol. 40 7", ("40", None, None, None)),
        ("Nature | Vol 649 | 4 January 2026 | 47", ("649", None, None, None)),
        ("JAMA December 15, 2026 Volume 336, Number 23 2345", ("336", "23", None, None)),
        ("Moreau et al. / Glacier Letters 50 (2026) 3 of 35", ("50", None, None, None)),
        ("Journal of Glaciology, Vol. 36, No. 3 (2026) 45", ("36", "3", None, None)),
        # ... or the issue.
        ("tijdschrift voor psychiatrie 57 (2026) 3", ("57", None, None, None)),
        ("Journal of Glaciology, 45, 3, 2026", ("45", None, None, None)),
        ("Medical Education Online, 31:1, 2769635, DOI: 10.5555/x", ("31", "1", "2769635", None)),
        ("Journal of Glaciology, 53:1, 1-15, DOI: 10.5555/x", ("53", "1", None, None)),
    ],
)
def test_the_pages_of_the_pdf_are_not_the_place_in_the_volume(line, expected):
    assert [found[:4] for found in _read(line)] == [expected]


@pytest.mark.parametrize(
    "line",
    [
        "Page 2 of 15",
        "PLOS One | https://doi.org/10.1371/journal.pone.0364748 December 18, 2026 1 / 20",
        "Received: 4 May 2026 | Accepted: 22 October 2026",
        "JPGN Reports. 2026;1–5.",
        "Plant Biotechnology Journal, 2026; 0:1–20",
        "Autism 0(0) 1–14 © The Author(s) 2026",
        "© 2026 The Authors. Published under a CC BY 4.0 license.",
        "https://doi.org/10.1007/s11306-026-02567-6",
        "Vascular Health and Risk Management 2026:22 7",
        "Aquaculture Nutrition, 2026",
        "Data collected at 10:30, 12 March 2026",
        "Sensors 2023, 1, 0",
        # The second number of a double volume or issue.
        "Cancer Genetics 306–307 (2026) 237–239",
        "Microbial Risk Analysis 27–28 (2026) 100317",
        "Polar Records 45:3–4 (2026), 211–230",
        # The issue, in words the forms don't know.
        "Buz Dergisi, Cilt 45, Sayı 3 (2026), 211-230",
        "Zeitschrift für Eis, 45. Jg., H. 3 (2026), 211–230",
        "Revista de Hielo, vol. XLV, 3 (2026), pp. 211-230",
        # The issue inside an old DOI.
        "https://doi.org/10.1002/(SICI)1097-0193(1999)8:4<194::AID-HBM4>3.0.CO;2-C",
        "",
    ],
)
def test_lines_without_a_place_in_a_volume(line):
    assert _read(line) == []


def _choose(*lines, doi="10.5555/own.1", journal="BMC Psychology", year=2026):
    return choose_page_head(read_page_heads(lines), doi=doi, journal=journal, year=year)


def test_a_head_that_names_the_journal_is_the_papers():
    found = _choose("Moreau and Okafor BMC Psychology (2026) 14:1934")
    assert (found.volume, found.first_page) == ("14", "1934")
    assert _choose("ORIGINAL ARTICLE BMC Psychology (2026) 14:1934") == found
    assert (
        _choose("J. Clin. Med. 2026, 15, 9561", journal="Journal of Clinical Medicine").volume
        == "15"
    )


def test_a_head_of_another_journal_needs_the_doi_or_a_second_page():
    line = "Glacier Letters (2026) 3:17"
    assert _choose(line) is None
    assert _choose(line, line).volume == "3"
    assert _choose(f"{line} https://doi.org/10.5555/own.1").volume == "3"
    assert _choose(f"{line} https://doi.org/10.5555/other.2") is None
    assert _choose(f"{line} https://doi.org/10.5555/own.12") is None
    assert _choose(f"{line} https://doi.org/10.5555/ own.1").volume == "3"


def test_the_only_head_counts_when_no_journal_is_known():
    line = "Psychiatry Investig 2026;23(12):1583-1593"
    assert _choose(line, journal=None).last_page == "1593"
    # Without a date of publication nothing speaks for it, and with another DOI it is another paper.
    assert _choose(line, journal=None, year=None) is None
    assert _choose(f"{line}. doi:10.5555/other.2", journal=None) is None


@pytest.mark.parametrize(
    "line",
    [
        "Reprinted from BMC Psychology (2025) 13:77",
        "See related article, BMC Psychology (2026) 14:1900",
        "Correction to: BMC Psychology (2026) 14:12",
        "This is a commentary on BMC Psychology (2026) 14:12",
        "Linked Comment: BMC Psychology (2026) 14:9",
        "Companion paper: BMC Psychology (2026) 14:1900",
        "For the original article see BMC Psychology (2026) 14:12",
    ],
)
def test_a_line_about_another_work_is_left_out(line):
    assert read_page_heads([line, line]) == ()
    assert _choose(line, "BMC Psychology (2026) 14:1934").first_page == "1934"


def test_the_year_must_be_the_papers():
    assert _choose("BMC Psychology (2021) 9:12", "BMC Psychology (2021) 9:12") is None
    # The volume of a paper published in December can be the next year's.
    assert _choose("BMC Psychology (2027) 15:12").volume == "15"
    assert _choose("BMC Psychology (2021) 9:12", year=None).volume == "9"


def test_two_volumes_that_qualify_alike_settle_nothing():
    lines = ("BMC Psychology (2026) 14:1934", "BMC Psychology (2026) 13:20")
    assert _choose(*lines) is None
    # The line with the paper's DOI decides.
    assert _choose(lines[1], f"{lines[0]} doi: 10.5555/own.1").volume == "14"


def test_running_page_numbers_are_not_taken_for_the_first_page():
    found = _choose("BMC Psychology 14 (2026) 211", "BMC Psychology 14 (2026) 213")
    assert (found.volume, found.first_page) == ("14", None)


def test_the_article_number_comes_from_another_head_than_the_page_count():
    found = _choose(
        "SLEEP Advances, 2026, 7, 1–16",
        "SLEEP Advances, 2026, 7, zpag135",
        "SLEEP Advances, 2026, Vol. 7, No. 4",
        journal="SLEEP Advances",
    )
    assert found == PrintedLocator("7", "4", "zpag135")


# ── Filling ─────────────────────────────────────────────────────────────


def _paper(*heads, authors=(), **fields) -> Paper:
    values = {"title": "Glaciers", "doi": "10.5555/own.1", "published": "2026-11-02", **fields}
    metadata = PaperMetadata(
        authors=[
            PaperAuthor(author_id=index, given="A", family=family, affiliation="")
            for index, family in enumerate(authors, start=1)
        ],
        **values,
    )
    contents = PaperContents(
        sentences=[],
        sections=[PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN)],
        tables=[],
        links=[],
        sections_text={},
        detected_headers=list(heads),
    )
    _read_page_heads(contents, SimpleNamespace(SELF_CITATION_METADATA=True))
    return Paper(input_file=InputFile(path="paper.pdf"), contents=contents, metadata=metadata)


def _place(paper) -> tuple:
    metadata = paper.metadata
    return metadata.volume, metadata.issue, metadata.first_page, metadata.last_page


def test_the_empty_fields_are_filled():
    paper = _paper("BMC Psychology (2026) 14:1934", journal="BMC Psychology")
    assert apply_page_heads(paper) == ["volume", "first_page"]
    assert _place(paper) == ("14", None, "1934", None)


def _manuscript(*rows, headers=(), **fields) -> Paper:
    """An author manuscript with ``(text, page, paragraph_id)`` rows."""
    paper = _paper(*headers, **{"published": None, **fields})
    paper.contents.sentences = [
        PaperSentence(index, text, 0, paragraph, page_number=page)
        for index, (text, page, paragraph) in enumerate(rows, start=1)
    ]
    _read_page_heads(paper.contents, SimpleNamespace(SELF_CITATION_METADATA=True))
    return paper


_MANUSCRIPT = "Published in final edited form as: Polar Rec. 2026 October ; 9(2): 101–120. "


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Polar Rec. 2026 October ; 9(2): 101–120.", ("9", "2", "101", "120")),
        ("Lancet Ice. 2026 May 30; 407(10544): e217–e226.", ("407", "10544", "e217", "e226")),
        ("IEEE Ice. 2026 ; 14: 53501–53512.", ("14", None, "53501", "53512")),
        ("Polar Rec. 2026 July 01; 301: 124509.", ("301", None, "124509", None)),
        ("Polar Rec. 2026 June ; 51(6): 678.e1–678.e8.", ("51", "6", "678.e1", "678.e8")),
        ("Ice Suppl Ser. 2026 August ; 78(5 Suppl 1): S1–S12.", ("78", "5 Suppl 1", "S1", "S12")),
        # The first article of a volume, and one that has a single page.
        ("Polar Rec. 2026 January ; 9(1): 1–12.", ("9", "1", "1", "12")),
        ("Polar Rec. 2026 January ; 9(1): 15–15.", ("9", "1", "15", "15")),
        # An article number stands there as a range, too.
        ("Lancet Ice. 2026 December ; 8(12): 101070–101070.", ("8", "12", "101070", None)),
        # What PubMed Central doesn't know is left out.
        ("Rare Glaciers. 2026 March ; 5: .", ("5", None, None, None)),
        ("Rare Glaciers. 2026 December ; 2(3): .", ("2", "3", None, None)),
        # The number of the manuscript is no page.
        ("Polar Rec. 2026 June ; 51(6): S0363-5023(26)00012-3.", ("51", "6", None, None)),
    ],
)
def test_an_author_manuscript_says_where_it_was_published(printed, expected):
    row = f"Published in final edited form as: {printed} doi:10.5555/own.1."
    paper = _manuscript(("Author manuscript", 1, 1), (row, 1, 2), ("Glaciers", 1, 3))
    apply_page_heads(paper)
    assert _place(paper) == expected
    assert paper.metadata.journal == printed.split(". 2026")[0]
    assert paper.metadata.published == "2026"


@pytest.mark.parametrize(
    ("printed", "journal"),
    [
        ("Polar Rec (Oslo 1976)", "Polar Rec"),
        ("Polar Rec (1985)", "Polar Rec"),
        ("Polar Rec (Oslo)", "Polar Rec"),
        ("Glaciers 2000", "Glaciers 2000"),
    ],
)
def test_the_name_of_a_manuscripts_journal_can_hold_a_place_or_a_year(printed, journal):
    line = f"Published in final edited form as: {printed}. 2026 May 01; 42(5): 301–308. "
    foot = f"{printed}. Author manuscript; available in PMC 2027 June 11."
    for headers, published in [((), None), ([foot, foot], None), ((), "2026-05-01")]:
        paper = _manuscript(
            (f"{line}doi:10.5555/own.1.", 1, 1), headers=headers, published=published
        )
        apply_page_heads(paper)
        assert _place(paper) == ("42", "5", "301", "308")
        assert paper.metadata.journal == journal
        assert paper.metadata.published == (published or "2026")


def test_a_year_behind_the_name_in_another_page_head_is_not_read_as_part_of_it():
    paper = _paper(*["Glaciers 2000 2026; 9(2): 101–120"] * 2, journal=None)
    apply_page_heads(paper)
    assert _place(paper) == ("9", "2", "101", "120")
    assert not paper.metadata.journal


def test_a_manuscript_in_no_volume_yet_has_no_pages():
    line = "Published in final edited form as: Polar Rec. 2026 ; 0(0): 1–10. doi:10.5555/own.1."
    paper = _manuscript((line, 1, 1))
    assert apply_page_heads(paper) == ["journal"]
    assert _place(paper) == (None, None, None, None)


@pytest.mark.parametrize("server", ["ArXiv", "bioRxiv", "medRxiv", "Res Sq"])
def test_a_preprint_has_no_journal(server):
    foot = f"{server}. Author manuscript; available in PMC 2026 June 11."
    assert apply_page_heads(_manuscript(headers=[foot, foot])) == []


def test_the_line_of_an_author_manuscript_in_two_rows_or_in_the_page_head():
    in_two = _manuscript((_MANUSCRIPT, 1, 2), ("doi:10.5555/own.1.", 1, 2))
    as_head = _manuscript(headers=[f"{_MANUSCRIPT}doi:10.5555/own.1."])
    for paper in (in_two, as_head):
        apply_page_heads(paper)
        assert _place(paper) == ("9", "2", "101", "120")


_FOOT = "Polar Rec. Author manuscript; available in PMC 2026 June 11."


@pytest.mark.parametrize(
    "head",
    [
        _FOOT,
        f"HHS Public Access Author manuscript {_FOOT}",
        f"Europe PMC Funders Group Author Manuscript {_FOOT}",
    ],
)
def test_every_page_of_an_author_manuscript_names_its_journal(head):
    paper = _manuscript(headers=[head, head])
    assert apply_page_heads(paper) == ["journal"]
    assert paper.metadata.journal == "Polar Rec"
    # The day it was made public is not the day it was published.
    assert paper.metadata.published is None
    assert apply_page_heads(_manuscript(headers=[head], journal="Polar Record")) == []

    both = _manuscript((f"{_MANUSCRIPT}doi:10.5555/own.1.", 1, 1), headers=[head, head])
    assert apply_page_heads(both)[:2] == ["journal", "published"]
    assert _place(both) == ("9", "2", "101", "120")


def test_only_the_first_page_says_where_an_author_manuscript_was_published():
    line = f"{_MANUSCRIPT}doi:10.5555/own.1."
    for rows in [
        [("Glaciers", 1, 1), (line, 2, 2)],
        [(f"Glaciers. {line}", 1, 1)],
        # A manuscript that is not in an issue yet.
        [("Published in final edited form as: Polar Rec. ; : 1359105. doi:10.5555/own.1.", 1, 1)],
        # The line of another paper.
        [(f"{_MANUSCRIPT}doi:10.5555/other.1.", 1, 1)],
    ]:
        paper = _manuscript(*rows)
        assert apply_page_heads(paper) == []


def test_a_date_that_was_found_stays():
    line = (f"{_MANUSCRIPT}doi:10.5555/own.1.", 1, 1)
    paper = _manuscript(line, published="2026-08-14")
    assert "published" not in apply_page_heads(paper)
    assert paper.metadata.published == "2026-08-14"


def test_a_value_is_never_replaced_and_a_disagreement_takes_nothing():
    head = "Korean J Med Educ 2026 Dec; 38(4): 316-323"
    paper = _paper(head, journal="Korean Journal of Medical Education", volume="38")
    assert apply_page_heads(paper) == ["issue", "first_page", "last_page"]
    paper = _paper(head, journal="Korean Journal of Medical Education", volume="37")
    assert apply_page_heads(paper) == []
    assert _place(paper) == ("37", None, None, None)


def test_an_issue_printed_in_the_place_of_the_page():
    paper = _paper("Medicine (2026) 105:49", journal="Medicine", volume="105", issue="49")
    assert apply_page_heads(paper) == []
    assert _place(paper) == ("105", "49", None, None)


def test_the_journal_medicine_prints_its_issue_in_the_place_of_the_page():
    """Without the citation line of page 1, its heads alone would give page 49."""
    paper = _paper("Lu et al. • Medicine (2026) 105:49", journal="Medicine")
    assert apply_page_heads(paper) == ["volume", "issue"]
    assert _place(paper) == ("105", "49", None, None)


def test_the_text_of_a_template_is_nothing():
    for head in ("JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2021", "VOLUME 9, 2021"):
        paper = _paper(head, head, head, published="2022-03-01")
        assert apply_page_heads(paper) == []


def test_the_setting_and_declared_metadata_turn_it_off():
    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
        detected_footers=["BMC Psychology (2026) 14:1934"],
    )
    _read_page_heads(contents, SimpleNamespace(SELF_CITATION_METADATA=False))
    assert contents.page_heads == ()
    contents.preparsed_metadata = PaperMetadata(title="Glaciers", doi="")
    _read_page_heads(contents, SimpleNamespace(SELF_CITATION_METADATA=True))
    assert contents.page_heads == ()
    contents.preparsed_metadata = None
    _read_page_heads(contents, SimpleNamespace(SELF_CITATION_METADATA=True))
    assert len(contents.page_heads) == 1


@pytest.mark.parametrize(
    ("head", "journal"),
    [
        ("J. Clin. Med. 2026, 15, 9561", "J. Clin. Med."),
        ("J Korean Med Sci. 2026 Nov 30;41(46):e290", "J Korean Med Sci"),
        ("Jiang et al., Sci. Adv. 12, eaei9139 (2026)", "Sci. Adv."),
        ("1528 Psychiatry Investig 2026;23(12):1521-1530", "Psychiatry Investig"),
        ("Original Article Psychiatry Investig 2026;23(12):1521-1530", "Psychiatry Investig"),
        ("Journal of Medical Case Reports (2026) 20:345", "Journal of Medical Case Reports"),
        (
            "pISSN 2383-6415 · eISSN 2383-6423 J Korean Biol Nurs Sci 2026;28(4):500-511",
            "J Korean Biol Nurs Sci",
        ),
        (
            "Vascular Health and Risk Management 2026:22 638981",
            "Vascular Health and Risk Management",
        ),
        ("Rockefeller University Press J. Exp. Med. 2027 Vol. 224 No. 1 e20251149", "J. Exp. Med."),
        ("e-ISSN 1643-3750 © Med Sci Monit, 2026; 32: e955555", "Med Sci Monit"),
        ("Copyright © 2026 American College of Ice. J Bar Med 2026;12:345-350", None),
        ("Journal of Ice © 2026 American Ice Association 2026, Vol. 111, No. 3, 345–367", None),
        ("Copyright 2026 by the American Ice Association 2026, Vol. 111, No. 3, 345–367", None),
        ("Journal of Glaciology, Vol. 36, No. 3 (2026) 211-230", "Journal of Glaciology"),
        ("Jurnal Psikologi, Volume 12, Number 3 (2026), 211-230", "Jurnal Psikologi"),
        ("Publishing Research Quarterly (2026) 42:123–135", "Publishing Research Quarterly"),
        ("Blood Press Monit 2026;31:12–18", "Blood Press Monit"),
        ("Editorial Psychiatry Investig 2026;23(12):1521-1530", "Psychiatry Investig"),
        ("Invited Review J Clin Neurol 2026;22(3):211-230", "J Clin Neurol"),
        ("Review of Glacier Studies 2026;22(3):211-230", "Review of Glacier Studies"),
        ("Review and Expositor 2026, Vol. 123(1) 12–25", "Review and Expositor"),
        ("REVIEW Journal of Glaciology (2026) 273:123–145", "Journal of Glaciology"),
        (
            "Review Journal of Autism and Developmental Disorders (2026) 13:123–145",
            "Review Journal of Autism and Developmental Disorders",
        ),
        (
            "Publications of the Astronomical Society of Japan (2026) 78, 123–140",
            "Publications of the Astronomical Society of Japan",
        ),
        ("AERA Open January-December 2026, Vol. 12, No. 1, pp. 1–16", "AERA Open"),
        ("AERA Open Jan.–Dec. 2026, Vol. 12, No. 1, pp. 1–16", "AERA Open"),
        ("Sci. Mar. 2026, 90(1), e123", "Sci. Mar."),
        ("March 2026 | Volume 12 | Article 643093", None),
        ("Dec. 2026 | Volume 12 | Article 643093", None),
        ("Spring 2026, Vol. 12, No. 3", None),
        ("Publications in Ice Studies 2026;22(3):211-230", "Publications in Ice Studies"),
        # The kind of article, or the first word of the name.
        ("REVIEW JOURNAL OF ICE STUDIES (2026) 13:123–145", None),
        ("A. Hennert, B.A. Lind/Neuropsychologia 40 (2026) 1737–1743", "Neuropsychologia"),
        (
            "IEEE/ACM TRANSACTIONS ON NETWORKING, VOL. 34, NO. 1, FEBRUARY 2026",
            "IEEE/ACM TRANSACTIONS ON NETWORKING",
        ),
        ("J. Hennert et al. / Cognitive Science 50 (2026) e70297", "Cognitive Science"),
        # The authors' names stand before the journal's: where they end is not clear.
        ("Moreau and Okafor Glacier Letters (2026) 3:17", None),
        ("What melts first? Glacier Letters (2026) 3:17", None),
    ],
)
def test_the_journal_is_read_when_the_extraction_found_none(head, journal):
    paper = _paper(head, head, authors=("Moreau", "Okafor"))
    filled = apply_page_heads(paper)
    assert paper.metadata.journal == journal
    assert ("journal" in filled) is (journal is not None)
    assert "volume" in filled


def test_a_journal_that_was_found_stays():
    paper = _paper("J. Clin. Med. 2026, 15, 9561", journal="Journal of Clinical Medicine")
    assert apply_page_heads(paper) == ["volume", "first_page"]
    assert paper.metadata.journal == "Journal of Clinical Medicine"

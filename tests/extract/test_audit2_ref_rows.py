"""A reference's row (``text_id``) and its text fields after a line break.

Rows from real papers (W3154309365, W3001627138, W2042250854, W2529702590):
two references must not share one row, or the citation linker reads that
row's printed number on both and links neither.
"""

from bibr.extract.ref_extractor import (
    _finalize_reference_fields,
    _is_stub_reference,
    _map_bib_text_ids,
)
from bibr.paper import PaperReference
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSection, PaperSentence


def _contents(rows: list[str]) -> PaperContents:
    sections = [
        PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
        PaperSection(
            section_id=1,
            header="References",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.REFERENCES,
        ),
    ]
    sentences = [
        PaperSentence(text_id=100 + i, text=row, section_id=1, paragraph_id=i)
        for i, row in enumerate(rows)
    ]
    return PaperContents(
        sentences=sentences, sections=sections, tables=[], links=[], sections_text={}
    )


def _refs(*titles: str) -> list[PaperReference]:
    return [
        PaperReference(
            bib_id=i + 1,
            title=t,
            authors=None,
            year=None,
            container=None,
            volume=None,
            first_page=None,
        )
        for i, t in enumerate(titles)
    ]


def test_two_works_of_one_title_get_their_own_rows():
    contents = _contents(
        [
            "2. Perk, J. European guidelines on cardiovascular disease prevention. 2012.",
            "3. Korea Centers for Disease Control and Prevention. Available online: https://a.kr",
            "4. Go, A.S. Heart disease and stroke statistics. Circulation 2013.",
            "5. Korea Centers for Disease Control and Prevention. Available online: http://b.kr",
        ]
    )
    refs = _refs(
        "European guidelines on cardiovascular disease prevention",
        "Korea Centers for Disease Control and Prevention",
        "Heart disease and stroke statistics",
        "Korea Centers for Disease Control and Prevention",
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 101, 102, 103]


def test_a_short_title_inside_a_longer_one_takes_its_own_row():
    contents = _contents(
        [
            "Beiker S (2012) Legal aspects of autonomous driving. Santa Clara Law Rev 52:1145",
            "Bonnefon J-F (2016) The social dilemma of autonomous vehicles. Science 352:1573",
            "Wachenfeld W (2016) Autonomous driving. Springer, Berlin",
        ]
    )
    refs = _refs(
        "Legal aspects of autonomous driving",
        "The social dilemma of autonomous vehicles",
        "Autonomous driving",
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 101, 102]


def test_a_title_listed_before_the_longer_title_holding_it():
    contents = _contents(
        [
            "Ministry of Education. (1998). Special Education 2000 update. Wellington.",
            "Ministry of Education. (1997). Special Education 2000. Wellington.",
        ]
    )
    refs = _refs("Special Education 2000", "Special Education 2000 update")
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [101, 100]


def test_a_title_wrapped_at_a_line_break_matches_its_row():
    contents = _contents(
        [
            "Chua ASM (2003) Production of polyhydroxyalkanoates (PHA) by activated sludge "
            "treating municipal wastewater. Water Sci Technol 47:1",
            "Mino T (2003) Production of polyhydroxyalkanoates by activated sludge treating a "
            "paper mill wastewater. Water Res 12:3",
        ]
    )
    refs = _refs(
        "Production of polyhydroxyalkanoates (PHA) by activated sludge treating municipal "
        "wastewater",
        "Production of polyhydroxyalkanoates by activated sludge\ntreating a paper mill wastewater",
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 101]


def test_a_sentence_holding_several_citations_is_still_shared():
    contents = _contents(
        [
            "9. Voir : Rapport : Colloques régionaux sur la violence; Politique "
            "d'intervention en matière de violence conjugale.",
        ]
    )
    refs = _refs(
        "Rapport : Colloques régionaux sur la violence",
        "Politique d'intervention en matière de violence conjugale",
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 100]


def _authored_refs(*entries: tuple[str | None, str]) -> list[PaperReference]:
    refs = _refs(*(title for _authors, title in entries))
    for ref, (authors, _title) in zip(refs, entries, strict=True):
        ref.authors = authors
    return refs


def test_an_entry_without_a_title_takes_the_row_between_its_neighbours():
    contents = _contents(
        [
            "[6] Nash R, Conner B. Barriers in medical education. Discov Educ. 2022;1:4.",
            "[7] Americans with Disabilities Act of 1990. Pub L No. 101-336, 104 Stat 327. 1990.",
            ", 8. L. Riva, S. Yuan, X. Yin, Nature 586, 113 (2020).",
            "[9] Meeks LM, Case B. Removing barriers and facilitating access. Acad Med. 2019.",
        ]
    )
    refs = _authored_refs(
        ("Nash R, Conner B", "Barriers in medical education"),
        ("Americans with Disabilities Act of 1990", ""),
        ("L. Riva, S. Yuan, X. Yin", ""),
        ("Meeks LM, Case B", "Removing barriers and facilitating access"),
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 101, 102, 103]


def test_an_entry_broken_over_two_rows_takes_the_row_it_opens_in():
    contents = _contents(
        [
            "1. Li X, Luo X, Chen S, Chen J, Deng X, Zhong J, Zhang H, Wen Z, Gu Y, Cheng Y. "
            "Retinoic acid inhibits carcinoma progression",
            "by targeting myeloid cells and inhibiting angiogenesis. Int Immunopharmacol. "
            "2023;121:110413. https://doi.org/10.1016/j.intimp.2023.110413",
            "2. Tsuchiya H, Oura S. Involvement of MAFB in suppression. Int J Mol Sci. 2018.",
            "3. Lead in the drinking water of schools and in the",
            "soil of playgrounds near former smelters. Report of a working group. Geneva: "
            "World Health Organization; 2021. Available from: https://www.who.int/publications",
        ]
    )
    refs = _authored_refs(
        (
            "Li X, Luo X, Chen S, Chen J, Deng X, Zhong J, Zhang H, Wen Z, Gu Y, Cheng Y",
            "Retinoic acid inhibits carcinoma progression by targeting myeloid cells and "
            "inhibiting angiogenesis",
        ),
        ("Tsuchiya H, Oura S", "Involvement of MAFB in suppression"),
        (
            None,
            "Lead in the drinking water of schools and in the soil of playgrounds near former "
            "smelters",
        ),
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 102, 103]


def test_an_entry_whose_row_cannot_be_told_gets_none():
    contents = _contents(
        [
            "1. Adams P. A first study of sleep. Sleep. 2001;1:1.",
            "Li X, editor. London: Academic Press; 2001.",
            "2. Brown K. Notes. 2004.",
            "3. Clark L. A third study of sleep. Sleep. 2003;3:3.",
            "4. Li X. Notes. 2002.",
            "5. Li X. Notes. 2005.",
            "6. Evans T. A sixth study of sleep. Sleep. 2006;6:6.",
        ]
    )
    refs = _authored_refs(
        ("Adams P", "A first study of sleep"),
        ("Dunn S", ""),  # neither row before the next entry opens with this name
        ("Clark L", "A third study of sleep"),
        ("Li X", ""),  # two rows do
        ("Evans T", "A sixth study of sleep"),
        ("Brown K", ""),  # its row stands before the entry above
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, None, 103, None, 106, None]


def test_an_entry_whose_authors_run_on_into_a_second_row_takes_the_first():
    contents = _contents(
        [
            "1. Adams P. A first study of sleep. Sleep. 2001;1:1.",
            "2. Li X, Luo X, Chen S, Chen J, Deng X, Zhong J, Zhang H, Wen Z, Huang Q,",
            "Gu Y, Cheng Y. Sleep. 2002;2:2.",
        ]
    )
    refs = _authored_refs(
        ("Adams P", "A first study of sleep"),
        (
            "Li X, Luo X, Chen S, Chen J, Deng X, Zhong J, Zhang H, Wen Z, Huang Q, Gu Y, Cheng Y",
            "",
        ),
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, 101]


def test_an_entry_takes_no_row_that_stands_after_the_next_entry():
    contents = _contents(
        [
            "1. Adams P. A first study of sleep. Sleep. 2001;1:1. 2. Li X. Sleep. 2002;2:2.",
            "3. Brown K. A third study of sleep. Sleep. 2003;3:3.",
            "4. Li X. Sleep. 2004;4:4.",
        ]
    )
    refs = _authored_refs(
        ("Adams P", "A first study of sleep"),
        ("Li X", ""),
        ("Brown K", "A third study of sleep"),
        ("Li X", ""),
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [100, None, 101, 102]


def test_works_of_one_byline_do_not_swap_rows_in_a_list_without_titles():
    # The box of nos. 1 and 2 opens with no. 1, so the only row that opens with
    # the byline of no. 2 is that of no. 3.
    perdew = "J. P. Perdew, K. Burke, and M. Ernzerhof"
    contents = _contents(
        [
            f"[1] L. Hedin, Phys. Rev. 139, A796 (1965). [2] {perdew}, Phys. Rev. Lett. 77 (1996).",
            f"[3] {perdew}, Phys. Rev. Lett. 78, 1396 (1997).",
            "[4] S. Grimme, J. Comput. Chem. 27, 1787 (2006).",
        ]
    )
    for later in (perdew, f"{perdew}, Phys"):
        refs = _authored_refs(("L. Hedin", ""), (perdew, ""), (later, ""), ("S. Grimme", ""))
        _map_bib_text_ids(refs, contents)
        assert [r.text_id for r in refs] == [100, None, None, 102]


def test_an_entry_without_a_title_takes_no_row_of_another_entry():
    # The foot of the page was read before its head, so the rows of the last two
    # entries stand before the row of the second.
    contents = _contents(
        [
            "3. Li X. A third study of sleep. Sleep. 2003;3:3.",
            "4. Clark L. A fourth study of sleep. Sleep. 2004;4:4.",
            "Sleep 2001. Continued from the page before.",
            "2. Brown K. A second study of sleep. Sleep. 2002;2:2.",
        ]
    )
    refs = _authored_refs(
        ("Li X", ""),
        ("Brown K", "A second study of sleep"),
        ("Li X", "A third study of sleep"),
        ("Clark L", "A fourth study of sleep"),
    )
    _map_bib_text_ids(refs, contents)
    assert [r.text_id for r in refs] == [None, 103, 100, 101]


def test_text_fields_lose_the_line_break_of_a_wrapped_reference():
    segment = (
        "Fox, N.A. (2010). Error-related responses are enhanced in children with\n"
        "obsessive-compulsive disorder. Social\nCognition and Social Development. Cambridge\n"
        "University Press."
    )
    fields = _finalize_reference_fields(
        {
            "title": "Error-related responses are enhanced in children with\n"
            "obsessive-compulsive disorder",
            "authors": "Fox, N.A.,\nDean, J.",
            "container": "Social\nCognition and Social Development",
            "publisher": "Cambridge\nUniversity Press",
            "year": 2010,
        },
        segment,
    )
    assert fields["title"] == (
        "Error-related responses are enhanced in children with obsessive-compulsive disorder"
    )
    assert fields["authors"] == "Fox, N.A., Dean, J."
    assert fields["container"] == "Social Cognition and Social Development"
    assert fields["publisher"] == "Cambridge University Press"


def test_orcid_only_yearless_entry_is_dropped_as_stub_reference():
    orcid_entry = PaperReference(
        bib_id=1,
        title="http://orcid.org/0000-0002-1234-5678",
        authors="Bariki Mchome",
        year=None,
        container=None,
        volume=None,
        first_page=None,
        url="http://orcid.org/0000-0002-1234-5678",
    )
    assert _is_stub_reference(orcid_entry)

    # A real reference that happens to carry a year, non-ORCID URL, publisher, or genuine title is kept.
    dated_orcid = orcid_entry.model_copy(update={"year": 2024})
    assert not _is_stub_reference(dated_orcid)
    other_url = orcid_entry.model_copy(
        update={"title": "Registry note", "url": "https://example.org/note"}
    )
    assert not _is_stub_reference(other_url)
    titled_orcid = orcid_entry.model_copy(update={"title": "Longitudinal survey design handbook"})
    assert not _is_stub_reference(titled_orcid)
    published_orcid = orcid_entry.model_copy(update={"publisher": "Academic Press"})
    assert not _is_stub_reference(published_orcid)
    repeated_name_orcid = orcid_entry.model_copy(
        update={"title": "Bariki Mchome ORCID http://orcid.org/0000-0002-1234-5678"}
    )
    assert _is_stub_reference(repeated_name_orcid)

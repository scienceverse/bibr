"""Location and target checks for clickable labels in PDF prose."""

import pytest

from bibr.export.spans import SpanLocator, url_span
from bibr.models import PaperMetadata, PaperReference
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    PaperURLLink,
    PaperXref,
    Provenance,
)
from bibr.structure.annotation_links import reanchor_printed_links
from bibr.structure.pdf_anchors import add_pdf_anchor_links
from bibr.structure.pdf_parser import PDFParser

DOI = "10.1234/Article"
DATA = "https://example.org/study/data"


def _row(anchor, target=DATA, **kwargs):
    return {"page": 2, "anchor": anchor, "uri": target, **kwargs}


def _contents(text, *rows, section=CanonicalSection.UNKNOWN, header="Methods", url=None):
    return PaperContents(
        sentences=[PaperSentence(1, text, 1, 1, 2)],
        sections=[PaperSection(1, header, 1, 0, section)],
        sections_text={1: text},
        links=[PaperURLLink(url, 1, 1, 1)] if url else [],
        pdf_uri_links=list(rows),
        tables=[],
    )


def _add(contents, **kwargs):
    return add_pdf_anchor_links(contents, PaperMetadata(doi=DOI, title="Example", **kwargs))


@pytest.mark.parametrize("reverse", [True, False])
def test_ambiguous_destinations_are_rejected_before_updating_any_collection(reverse):
    def competing(label, suffixes):
        return [_row(label, DATA + suffix) for suffix in sorted(suffixes, reverse=reverse)]

    printed = _contents(
        f"Available at {DATA}.",
        *competing(DATA, ["?view_only=a", "?view_only=b"]),
        url=DATA,
    )
    assert _add(printed) == 0
    assert printed.links[0].url == DATA
    listed = _contents(
        "S2 Table. Observations (XLSX)",
        *competing("S2 Table", ["", "/other"]),
        header="Supporting information",
    )
    assert _add(listed) == 0
    assert not listed.supplements


@pytest.mark.parametrize("conflict", [True, False])
def test_overlapping_pdf_rectangles_must_agree_on_one_destination(conflict):
    paper = _contents(
        "See the science archive and repository.",
        _row("archive", DATA + "/alt" if conflict else DATA),
        _row("science archive"),
        _row("repository", DATA + "/other"),
    )
    _add(paper)
    assert [link.link_text for link in paper.links] == (
        ["repository"] if conflict else ["science archive", "repository"]
    )


def test_segment_break_inside_a_clickable_file_name_keeps_the_whole_label():
    parser = PDFParser(json_result=[])
    text = "Files follow. Appendix 2 Flow diagram.png (diagram)."
    parser.assembler.append(text, 2, 1, True)
    segments = [["Files follow. ", "Appendix 2 ", "Flow diagram.png (diagram)."]]
    contents = _contents(text, _row("Appendix 2 Flow\r\ndiagram.png"))
    parser.apply_segmentation(contents, segments)
    assert [s.text for s in contents.sentences] == ["Files follow.", text[14:]]
    assert len(segments[0]) == 3
    assert _add(contents) == 1
    link = contents.links[0]
    assert link.text_id == contents.sentences[1].text_id
    assert link.link_text == "Appendix 2 Flow diagram.png"
    assert contents.sentences[1].text[link.start : link.end] == link.link_text


@pytest.mark.parametrize(
    ("left", "right", "label", "page", "uri"),
    [
        ("Read this.", "Next item.", "Read this. Next item.", 2, DATA),
        ("Paper 1", "New results", "Paper 1 New results", 3, DATA),
        ("Link text", "Other title", "Link text", 2, DATA),
        ("Group 2", "Field data", "Group 2 Field data", 2, "mailto:lab@example.org"),
        ("Group 2", "Field data", "Group 2 Field data", 2, ""),
    ],
)
def test_link_break_repair_is_limited_to_words_in_a_single_web_label(left, right, label, page, uri):
    parser = PDFParser(json_result=[])
    text = f"{left} {right}"
    parser.assembler.append(text, 2, 1, True)
    contents = _contents(text, {"page": page, "anchor": label, "uri": uri})
    parser.apply_segmentation(contents, [[left, right]])
    assert [s.text for s in contents.sentences] == [left, right]


def test_two_occurrences_of_the_same_label_get_their_own_verified_spans():
    text = "Data are here, and scripts are here."
    data = _row("here", before="Data are ", after=", and scripts")
    code = _row("here", DATA + "/code", before="scripts are ", after=".")
    paper = _contents(text, code, data, data)
    assert _add(paper) == 2
    assert _add(paper) == 0
    assert [link.url for link in paper.links] == [DATA, DATA + "/code"]
    locator = SpanLocator({1: text}, shared=False)
    for i, link in zip((text.index("here"), text.rindex("here")), paper.links, strict=True):
        assert link.link_text == "here"
        assert url_span(locator, link, link.url) == (i, i + 4)
    # An obsolete hint cannot attach this link to a different word.
    assert url_span(SpanLocator({1: "here"}, shared=False), paper.links[1], DATA) is None


def test_cleaning_markup_before_a_url_cannot_mask_the_next_linked_accession():
    text = "Records at " + DATA + ", ID-0045."
    paper = _contents(text, _row("ID-0045", "https://archive.example.org/ID-0045"), url=DATA)
    link = paper.links[0]
    link.start = text.index(DATA) + 4
    link.end = link.start + len(DATA)
    reanchor_printed_links(paper.links, {1: text})
    assert text[link.start : link.end] == DATA
    assert _add(paper) == 1
    assert paper.links[1].link_text == "ID-0045"


def test_reanchoring_distinguishes_repeated_addresses_from_a_longer_url():
    text = f"{DATA}/file and {DATA} or {DATA}."
    links = [
        PaperURLLink(DATA, 1, 1, 1, start=i, end=i + len(DATA)) for i in [1, text.rindex(DATA)]
    ]
    reanchor_printed_links(links, {1: text})
    assert [link.start for link in links] == [text.index(DATA, 1), text.rindex(DATA)]
    reanchor_printed_links(links, {1: f"{DATA}/file and {DATA}."})
    assert all(link.start is link.end is None for link in links)


def test_wrapped_label_keeps_the_spelling_in_the_text_row():
    paper = _contents("See the meta-analysis materials.", _row("meta-\r\nanalysis materials"))
    assert _add(paper) == 1
    assert paper.links[0].link_text == "meta-analysis materials"
    assert (paper.links[0].text_id, paper.links[0].paragraph_id) == (1, 1)


def test_link_immediately_before_a_numeric_citation_needs_exact_evidence():
    text = "Code is available at GitHub12."
    paper = _contents(text, _row("GitHub", before="available at ", after="12."))
    assert _add(paper) == 0  # Could just be a longer identifier.
    i = text.index("12")
    paper.xrefs.append(PaperXref(1, "bib", "12", 1, start=i, end=i + 2))
    assert _add(paper) == 1
    (link,) = paper.links
    assert link.link_text == "GitHub"
    assert (link.start, link.end) == (text.index("GitHub"), i)


def test_same_page_paragraph_geometry_breaks_a_tie_between_two_columns():
    row = _row("archive", bbox=[620, 290, 715, 310])
    paper = _contents("See archive.", row)
    paper.sentences[0].provenance = [Provenance(2, (50, 180, 445, 330))]
    paper.sentences.append(
        PaperSentence(
            2,
            "See archive.",
            1,
            2,
            1,
            provenance=[Provenance(1), Provenance(2, (540, 100, 970, 330))],
        )
    )
    assert _add(paper) == 1
    assert paper.links[0].text_id == 2


@pytest.mark.parametrize(
    ("text", "rows"),
    [
        ("See the archive.", [_row("archive", page=3)]),
        ("See the archive.", [_row("archive", bbox=[75, 90, 150, 100], page=1)]),
        ("See the archive.", [_row("archive"), _row("archive", DATA + "/s"), _row("archive")]),
        ("One archive, another archive.", [_row("archive")]),
        ("The archives have moved.", [_row("archive")]),
        ("We stored it here.", [_row("here")]),
        ("Smith et al. (2022).", [_row("Smith et al. (2022)")]),
        ("See CrossRef.", [_row("CrossRef")]),
        ("See the appendix.", [_row("appendix", "https://example.org/p/10.1234/article#appendix")]),
        ("See the appendix.", [_row("appendix", "https://example.org/p/10.1234/article/full")]),
        ("DOI link https://doi.org/10.1234/example.", [_row("https://doi.org/10.1234/example")]),
        ("No hyperlinks.", [{"page": 2, "uri": DATA}]),
    ],
)
def test_missing_or_ambiguous_evidence_is_not_a_link(text, rows):
    paper = _contents(text, *rows)
    assert _add(paper) == 0
    assert not paper.links


@pytest.mark.parametrize(
    "target",
    [
        None,
        "",
        "mailto:abc@example.org",
        "file:///tmp/x",
        "javascript:void(0)",
        "http://host",
        "https://[bad",
        "https://test_case.py",
        "https://example.org:bad",
        "https://name@example.org/data",
        "https://example.org/\x00x",
        "https://example.org/\nfile",
    ],
)
def test_rejects_non_web_and_malformed_targets(target):
    assert _add(_contents("Research materials", _row("materials", target))) == 0


def test_correspondence_uri_needs_the_printed_address_on_its_page():
    uri = "mailto:first.last+data@uni.edu"
    text = "Contact first.last+data @uni.edu for the data."
    paper = _contents(text, _row("", uri), _row("first.last", uri))
    assert _add(paper) == 1
    assert _add(paper) == 0
    (link,) = paper.links
    assert link.url == uri
    assert text[link.start : link.end] == link.link_text == "first.last+data @uni.edu"
    assert link.text_id == 1
    assert _add(_contents(text, _row("", uri), section=CanonicalSection.REFERENCES)) == 0
    assert _add(_contents(text, _row("", uri), section=CanonicalSection.TITLE)) == 0
    labelled = _contents("*Correspondence: " + text, _row("", uri), section=CanonicalSection.TITLE)
    assert _add(labelled) == 1
    assert labelled.links[0].link_text == "first.last+data @uni.edu"
    assert _add(_contents(text, {"page": 1, "uri": uri})) == 0
    for other in (
        uri + "?subject=text",
        uri.replace("first.", ""),
        uri + "%0a",
        uri + ",cc@uni.edu",
    ):
        assert _add(_contents(text, _row("", other))) == 0
    assert _add(_contents(text + text, _row("", uri))) == 0


def test_reservations_in_a_path_and_in_query_values_survive_target_cleanup():
    target = "https://example.org/a%2Fb/c%2Dd?q=x%3Dy&amp;b=2"
    paper = _contents("Research materials", _row("materials", target))
    assert _add(paper) == 1
    assert paper.links[0].url == "https://example.org/a%2Fb/c-d?q=x%3Dy&b=2"


def test_bare_host_as_label_for_a_record_is_not_a_duplicate_of_an_existing_url():
    paper = _contents("Available on example.org.", _row("example.org"))
    assert _add(paper) == 1
    assert paper.links[0].url == DATA
    paper = _contents("Available on example.org.", _row("example.org"), url=DATA)
    assert _add(paper) == 0


def test_annotation_on_a_schemeless_address_does_not_duplicate_a_completed_link():
    shown = "example.org/my-project"
    text = f"Data at {shown}."
    paper = _contents(text, _row(shown, "http://" + shown), url="https://" + shown)
    link = paper.links[0]
    link.link_text, link.completed = shown, True
    link.start, link.end = text.index(shown), text.index(shown) + len(shown)
    assert _add(paper) == 0
    assert len(paper.links) == 1


def test_label_does_not_make_a_second_link_inside_a_printed_url():
    text = f"Use {DATA}."
    paper = _contents(text, _row("study", DATA + "/extra"), url=DATA)
    paper.links[0].start, paper.links[0].end = text.index(DATA), text.index(DATA) + len(DATA)
    assert _add(paper) == 0


def test_a_file_in_a_supplement_inventory_is_distinct_from_a_link_in_prose():
    listing = "S2 Table. Observations (XLSX)"
    paper = _contents(listing, _row("S2 Table"), header="Supporting information")
    for _ in range(2):
        assert _add(paper) == 0
        assert [(a.label, a.text_id, a.url) for a in paper.supplements] == [("S2 Table", 1, DATA)]
    paper = _contents("Find observations in S2 Table.", _row("S2 Table"))
    assert _add(paper) == 1
    assert not paper.supplements


def test_word_anchor_to_own_doi_landing_or_icmje_disclosure_is_blocked():
    blocked_rows = [
        (
            "See online supplementary figure 1.",
            _row("online supplementary figure 1", f"https://dx.doi.org/{DOI}"),
        ),
        ("See appendix.", _row("appendix", f"https://doi.org/{DOI}#suppl")),
        ("Full text.", _row("Full text", f"https://doi.org/{DOI}/full")),
        (
            "Complete the ICMJE form.",
            _row("ICMJE form", "https://www.icmje.org/coi_disclosure.pdf"),
        ),
        ("See disclosure.", _row("disclosure", "http://icmje.org/disclosure-of-interest/")),
    ]
    for text, row in blocked_rows:
        paper = _contents(text, row)
        assert _add(paper) == 0
        assert not paper.links

    suppl_url = f"https://doi.org/{DOI}?goto=supporting-info"
    allowed = _contents("See supporting info.", _row("supporting info", suppl_url))
    assert _add(allowed) == 1
    assert [link.url for link in allowed.links] == [suppl_url]


def test_clickable_suppl_file_url_routes_generic_anchors_to_supplements_only():
    si_pdf = f"https://pubs.example.org/doi/suppl/{DOI}/suppl_file/article_si_001.pdf"
    si_pdf_2 = f"https://pubs.example.org/doi/suppl/{DOI}/suppl_file/article_si_003.pdf"
    si_mov = f"https://pubs.example.org/doi/suppl/{DOI}/suppl_file/article_si_002.mp4"

    generic = _contents(
        "The Supporting Information (PDF) is available.",
        _row("Supporting Information", si_pdf),
        _row("PDF", si_pdf_2, before="Supporting Information ("),
        header="Results",
    )
    assert _add(generic) == 0
    assert not generic.links
    assert [(s.label, s.url, s.text_id) for s in generic.supplements] == [
        ("Supporting Information", si_pdf, None),
        ("PDF", si_pdf_2, None),
    ]

    narrative = _contents(
        "All missing outcomes were imputed as described in the Supporting Information.",
        _row("Supporting Information", si_pdf),
        header="Results",
    )
    assert _add(narrative) == 0
    assert [(s.label, s.text_id, s.caption) for s in narrative.supplements] == [
        ("Supporting Information", None, None)
    ]

    leading_narrative = _contents(
        "Supporting Information (PDF) describes the protocols.",
        _row("Supporting Information", si_pdf),
        header="Results",
    )
    assert _add(leading_narrative) == 0
    assert [(s.label, s.text_id, s.caption) for s in leading_narrative.supplements] == [
        ("Supporting Information", None, None)
    ]

    listing_outside = _contents(
        "Supporting Information: Trial protocols (PDF).",
        _row("Supporting Information", si_pdf),
        header="Results",
    )
    assert _add(listing_outside) == 0
    assert [(s.label, s.text_id, s.caption) for s in listing_outside.supplements] == [
        ("Supporting Information", 1, "Supporting Information: Trial protocols (PDF).")
    ]

    listing_with_details = _contents(
        "Supporting Information: Experimental details (PDF).",
        _row("Supporting Information", si_pdf),
        header="Results",
    )
    assert _add(listing_with_details) == 0
    assert [(s.label, s.text_id, s.caption) for s in listing_with_details.supplements] == [
        ("Supporting Information", 1, "Supporting Information: Experimental details (PDF).")
    ]

    specific = _contents(
        "See Movie 1 and Figure S4.",
        _row("Movie 1", si_mov),
        _row("Figure S4", si_pdf),
        header="Results",
    )
    assert _add(specific) == 2
    assert not specific.supplements

    under_header = _contents(
        "Observational dataset (PDF).",
        _row("PDF", DATA + ".pdf", before="Observational dataset ("),
        header="Supporting information",
    )
    assert _add(under_header) == 0
    assert not under_header.links
    assert [(s.label, s.url, s.text_id) for s in under_header.supplements] == [
        ("Supporting information", DATA + ".pdf", 1)
    ]

    upgraded = PaperContents(
        sentences=[
            PaperSentence(
                text_id=1,
                text="All missing outcomes were imputed as described in the Supporting Information.",
                section_id=1,
                paragraph_id=1,
                page_number=2,
            ),
            PaperSentence(
                text_id=2,
                text="S1 Table. Trial outcomes (PDF).",
                section_id=2,
                paragraph_id=2,
                page_number=2,
            ),
        ],
        sections=[
            PaperSection(1, "Results", 1, 0, CanonicalSection.RESULTS),
            PaperSection(2, "Supporting information", 1, 0, CanonicalSection.UNKNOWN),
        ],
        sections_text={},
        links=[],
        pdf_uri_links=[
            _row("Supporting Information", si_pdf),
            _row("S1 Table", si_pdf),
        ],
        tables=[],
    )
    assert _add(upgraded) == 0
    assert not upgraded.links
    assert [(s.label, s.url, s.text_id, s.caption) for s in upgraded.supplements] == [
        ("S1 Table", si_pdf, 2, "S1 Table. Trial outcomes (PDF).")
    ]


def test_publication_license_is_distinct_from_an_illustration_credit():
    row = _row("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    notice = _contents("This work is distributed under CC BY 4.0.", row)
    credit = _contents("Diagram adapted from a source under CC BY 4.0.", row)
    assert _add(notice) == 0
    assert _add(credit) == 1


def test_title_display_math_reference_sections_notes_and_bib_xrefs_are_not_sources():
    text = "Data archive"
    row = _row("archive")
    for section in (CanonicalSection.REFERENCES, CanonicalSection.TITLE):
        assert _add(_contents(text, row, section=section)) == 0
    paper = _contents(text, row)
    paper.sentences[0].is_display_formula = True
    assert _add(paper) == 0
    paper.sentences[0].is_display_formula = False
    ref = PaperReference(
        bib_id=1,
        title="Example",
        first_page=None,
        volume=None,
        authors=None,
        year=None,
        container=None,
        text_id=1,
    )
    assert _add(paper, references=[ref]) == 0
    paper.xrefs.append(PaperXref(1, "bib", "archive", 1, start=5, end=12))
    assert _add(paper) == 0


@pytest.mark.parametrize(
    ("printed", "extracted", "target", "expected", "after"),
    [
        (DATA, DATA[:-2], DATA, DATA, ""),
        (DATA, DATA + "15", DATA, DATA, "\r\n15. Author, A."),
        (DATA, DATA + "9", DATA, DATA + "9", "9"),
        (DATA, DATA, DATA + "?utm_source=paper", DATA, ""),
        (DATA, DATA, "https://other.example.org/study/data", DATA, ""),
        (DATA, DATA, DATA.replace("data", "da-ta"), DATA, ""),
        (DATA, DATA, DATA + "?view_only=abc", DATA + "?view_only=abc", ""),
        (DATA, DATA.replace("data", "da%09ta"), DATA.replace("data", "da%09ta"), DATA, ""),
        (DATA + "?k5id", DATA + "?k5id", DATA + "?k=id", DATA + "?k=id", ""),
        (DATA + "?k%3Did", DATA + "?k%3Did", DATA + "?k%3Did", DATA + "?k%3Did", ""),
        ("https://doi.org/" + DATA, "https://doi.org/" + DATA, DATA, DATA, ""),
    ],
)
def test_corrections_require_the_same_printed_address(printed, extracted, target, expected, after):
    paper = _contents(
        "Materials at " + printed + after, _row(printed, target, after=after), url=extracted
    )
    _add(paper)
    assert [x.url for x in paper.links] == [expected]
    if extracted != expected:
        assert paper.links[0].link_text == printed


def test_ambiguous_prefix_and_unrelated_placements_do_not_overwrite_addresses():
    start = DATA[:-2]
    paper = _contents(f"Link {start} and link {DATA}.", _row(DATA), url=start)
    _add(paper)
    assert paper.links[0].url == start
    paper = _contents("Link " + start, _row(DATA), url=start)
    _add(paper)
    assert paper.links[0].url == start


def test_column_break_after_a_dot_in_an_archived_address():
    before = "We used the archived record at "
    first = "https://archive.example.org/2020/https://public.gov"
    full = first + ".au/projects/1"
    row = _row(first + ".\r\nau/projects/1", full, before=before)
    paper = _contents(before + first + ".", row, url=first)
    _add(paper)
    (link,) = paper.links
    assert link.url == full
    assert link.link_text == first + "."
    assert paper.sentences[0].text[link.start : link.end] == link.link_text
    other = _contents("An unrelated sentence " + first + ".", row, url=first)
    _add(other)
    assert other.links[0].url == first


def test_version_number_stays_unless_confirmed_as_a_separate_citation():
    printed = DATA + ".21"
    text = "Data at " + printed
    paper = _contents(text, _row(DATA, after=".\r\n21 See also"), url=printed)
    _add(paper)
    assert paper.links[0].url == printed
    paper.xrefs.append(PaperXref(1, "bib", "21", 1, start=len(text) - 2, end=len(text)))
    _add(paper)
    assert paper.links[0].url == DATA
    assert paper.links[0].end == len(text) - 3


def test_terminal_digits_are_a_citation_only_with_independent_evidence():
    target = DATA + "/1234"
    text = "Dataset " + target + "105."
    paper = _contents(text, _row(target, target, after="105. Next"), url=target + "105")
    _add(paper)
    assert paper.links[0].url == target + "105"
    paper.sentences.append(PaperSentence(2, text, 1, 2, 2))
    start, end = text.index(target), len(text) - 1
    paper.links[0].start, paper.links[0].end = start, end
    paper.links.append(PaperURLLink(target + "105", 1, 2, 2, start=start, end=end))
    for tid in (1, 2):
        paper.xrefs.append(PaperXref(tid, "bib", "105", tid, start=end - 3, end=end))
    _add(paper)
    assert [link.url for link in paper.links] == [target, target]
    assert [link.end for link in paper.links] == [end - 3, end - 3]

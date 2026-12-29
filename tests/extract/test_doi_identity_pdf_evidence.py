"""The DOI candidate pool with the PDF's own evidence: text layer, links, metadata."""

from __future__ import annotations

import pytest

from bibr.extract.doi_identity import (
    AGREEMENT_ONLY,
    HIDDEN_TEXT,
    HIDDEN_TEXT_AGREEMENT,
    LINE_JOIN_OVERRUN,
    collect_doi_candidates,
    doi_sha256,
    select_doi_candidates,
)
from bibr.extract.pdf_doi_evidence import (
    HiddenDoi,
    LinkDoi,
    MetadataDoi,
    PdfDoiEvidence,
    TextLayerLine,
    read_pdf_doi_evidence,
)
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    RegionSummary,
)
from bibr.pipeline.artifacts import ArtifactDisposition, disposition_for_issues
from bibr.pipeline.identity import ExpectedIdentity
from tests.extract.pdf_builder import Page, TextRun, build_pdf

# A point in the right page margin, outside every layout region below.
_MARGIN = (970.0, 500.0)


def _contents(
    rows: list[tuple[CanonicalSection, str, int]],
    *,
    headers: list[str] | None = None,
    footers: list[str] | None = None,
    regions: list[RegionSummary] | None = None,
) -> PaperContents:
    sections = [PaperSection(0, "Root", 0, None, CanonicalSection.TITLE)]
    sentences = []
    for index, (section_type, text, page) in enumerate(rows, start=1):
        sections.append(PaperSection(index, section_type.value, 1, 0, section_type))
        sentences.append(
            PaperSentence(
                text_id=index,
                text=text,
                section_id=index,
                paragraph_id=index,
                page_number=page,
                region_meta={"region_type": "text", "region_page": page, "region_index": index},
            )
        )
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={},
        detected_headers=list(headers or []),
        detected_footers=list(footers or []),
        region_summaries=list(regions or []),
    )


def _line(page: int, text: str, *, at=_MARGIN, next_text: str = "") -> TextLayerLine:
    return TextLayerLine(page, text, tuple(at for _ in text), next_text)


def _evidence(lines=(), links=(), metadata=(), hidden=()) -> PdfDoiEvidence:
    return PdfDoiEvidence((1, 2), tuple(lines), tuple(links), tuple(metadata), tuple(hidden))


def _info(doi: str) -> MetadataDoi:
    return MetadataDoi("pdf_info", "doi", doi)


def _select(contents, evidence=None):
    candidates = collect_doi_candidates(contents, evidence)
    return candidates, select_doi_candidates(candidates)


_TITLE_ONLY = [(CanonicalSection.TITLE, "A study of examples", 1)]


def _article_end(
    *,
    doi="10.1234/own",
    bbox=(630, 620, 900, 640),
    cited="https://doi.org/10.5678/cited",
    header=None,
):
    line = "https://doi.org/" + doi
    entry = "5. Authors. Title. Journal 2020;1:1-10. " + cited
    return _contents(
        [*_TITLE_ONLY, (CanonicalSection.REFERENCES, entry + " " + line, 5)],
        headers=[header] if header else [],
        regions=[
            RegionSummary(5, 1, "reference", (500, 300, 900, 600), section_id=2),
            RegionSummary(5, 2, "text", (500, 540, 900, 597), section_id=2, content=entry),
            RegionSummary(5, 3, "text", bbox, section_id=2, content=line),
        ],
    )


def test_standalone_publisher_line_below_completed_bibliography_survives_sentence_join():
    candidates, selection = _select(_article_end())
    assert selection.selected.normalized == "10.1234/own"
    assert selection.selected.source_kind == "publication_region"
    assert selection.selected.region_index == 3
    assert [c.rejection_reason for c in candidates[:2]] == ["reference_candidate"] * 2


@pytest.mark.parametrize(
    "change",
    [
        {"cited": ""},
        {"cited": "https://doi.org/10.1234/own"},
        {"bbox": (630, 580, 900, 600)},  # inside the bibliography
        {"bbox": (630, 602, 900, 622)},  # no line gap
        {"bbox": (500, 620, 780, 640)},  # continuation of the entry
        {"doi": "10.5281/zenodo.12345"},
        {"doi": "10.1234/example.s001"},
    ],
)
def test_no_article_doi_from_a_reference_tail_or_component(change):
    _, selection = _select(_article_end(**change))
    assert selection.selected is None


def test_detached_end_line_never_competes_with_an_article_doi():
    candidates, selection = _select(_article_end(header="DOI: 10.1234/confirmed"))
    assert selection.selected.normalized == "10.1234/confirmed"
    assert not any(c.source_kind == "publication_region" for c in candidates)


@pytest.mark.parametrize(
    ("gap", "continuation", "repeat", "expected"),
    [
        (6, True, 1, None),
        (6, False, 1, "10.1234/own"),
        (60, True, 1, "10.1234/own"),
        (6, True, 2, "10.1234/own"),
    ],
)
def test_hanging_reference_tail_at_page_break_can_be_mislabelled_a_footer(
    gap, continuation, repeat, expected
):
    line = "https://doi.org/10.1234/own"
    regions = [
        RegionSummary(4, 1, "text", (100, 800, 900, 850), section_id=2),
        RegionSummary(4, 2, "footer", (150, 850 + gap, 450, 870 + gap), content=line),
    ]
    if continuation:
        regions.append(RegionSummary(5, 1, "text", (100, 50, 900, 100), section_id=2))
    contents = _contents(
        [*_TITLE_ONLY, (CanonicalSection.REFERENCES, "Author, A. A reference.", 4)],
        footers=[line] * repeat,
        regions=regions,
    )
    candidates, selection = _select(contents)
    if expected is None:
        assert selection.selected is None
        assert candidates[0].rejection_reason == "reference_candidate"
    else:
        assert selection.selected.normalized == expected


_CITED = "of the town. https://doi.org/10.1234/cited"


def _in_margin(line: str, *pages: int, label: str = "header", last: int = 30) -> PaperContents:
    """A paper of *last* pages with this line in the margin of some *pages*."""
    regions = [RegionSummary(page, 1, label, None, content=line) for page in pages]
    regions += [RegionSummary(page, 2, "text", None) for page in range(1, last + 1)]
    lines = [line] * len(pages)
    return _contents(
        _TITLE_ONLY,
        headers=[] if label == "footer" else lines,
        footers=lines if label == "footer" else [],
        regions=regions,
    )


@pytest.mark.parametrize("line", [_CITED, "https://doi.org/10.1234/cited", "doi: 10.1234/cited"])
@pytest.mark.parametrize(
    ("pages", "label"),
    [
        ([6], "header"),
        ([29], "footer"),
        ([30], "header"),
        ([20, 28], "text"),  # in the references of the paper and of its supplement
    ],
)
def test_a_doi_in_the_margin_of_one_or_two_late_pages_is_that_of_a_cited_work(line, pages, label):
    """The layout model can take the first or last line of a page of references for a margin."""
    candidates, selection = _select(_in_margin(line, *pages, label=label))
    assert selection.selected is None
    assert {c.rejection_reason for c in candidates} == {"reference_candidate"}


@pytest.mark.parametrize(
    "contents",
    [
        _in_margin(_CITED, 5),  # behind some pages of a repository
        _in_margin(_CITED, 6, 8, 10),
        _in_margin(_CITED, 30, label="footer"),  # below the end of the paper
        _in_margin(_CITED, 12, 30, label="footer"),
        _in_margin(f"How to cite this article: Doe, J. Schools {_CITED}", 29, label="footer"),
    ],
)
def test_a_doi_in_the_margin_can_be_that_of_the_paper(contents):
    _, selection = _select(contents)
    assert selection.selected.normalized == "10.1234/cited"


def test_a_running_head_can_be_labelled_text_on_the_first_page():
    contents = _in_margin(_CITED, 1, 9)
    contents.region_summaries[0].label = "text"
    assert _select(contents)[1].selected.normalized == "10.1234/cited"


def test_a_doi_in_the_margin_of_a_file_without_pages_can_be_that_of_the_paper():
    contents = _in_margin(_CITED, 9)
    contents.region_summaries = []
    assert _select(contents)[1].selected.normalized == "10.1234/cited"


@pytest.mark.parametrize(
    ("first", "others"),
    [
        (_CITED, {1: "https://doi.org/10.1234/own"}),  # a cited work, and the paper
        # The number of the page stands behind the DOI.
        ("https://doi.org/10.1234/own 6", {n: f"https://doi.org/10.1234/own {n}" for n in (8, 9)}),
    ],
)
def test_the_doi_of_the_paper_is_found_among_the_lines_in_the_margins(first, others):
    contents = _in_margin(first, 6)
    for page, line in others.items():
        contents.detected_headers.append(line)
        contents.region_summaries.append(RegionSummary(page, 1, "header", None, content=line))
    assert _select(contents)[1].selected.normalized == "10.1234/own"


@pytest.mark.parametrize("doi", ["10.1073/pnas.XXXXXXXXXX", "10.1145/nnnnnnn.nnnnnnn"])
def test_the_placeholder_of_a_template_is_no_doi(doi):
    candidates, selection = _select(_in_margin(f"www.example.org/doi/{doi}", 1, 2, 4, 6))
    assert not candidates and selection.selected is None


def test_a_figure_in_the_margin_stays_a_component():
    candidates, _ = _select(_in_margin("https://doi.org/10.1234/example.g001", 9))
    assert [c.rejection_reason for c in candidates] == ["component_candidate"]


@pytest.mark.parametrize(
    ("heading", "label", "doi", "region", "selected"),
    [
        ("Access this article online", "DOI:", "10.1234/example.123", "image", True),
        ("Access this article online", "DOI:", "10.1234/example.123", "table", True),
        ("Access this article online", "DOI:", "10.1234/example.123", "reference", False),
        ("Access this article online", "DOI:", "10.1234/example.g001", "image", False),
        ("Access this article online", "DOI:", "10.5281/zenodo.144", "image", False),
        ("Access this article online", "Dataset DOI:", "10.1234/example.123", "image", False),
        ("Quick Response Code:", "DOI:", "10.1234/example.123", "image", False),
    ],
)
def test_qr_box_identified_by_its_printed_heading_and_doi_label(
    heading, label, doi, region, selected
):
    runs = [
        TextRun(100, 120, heading),
        TextRun(100, 108, "Website: https://example.org"),
        TextRun(100, 96, label),
        TextRun(100, 84, doi),
    ]
    evidence = read_pdf_doi_evidence(build_pdf([Page(runs)]), [1])
    box = RegionSummary(1, 2, region, (100, 800, 480, 930))
    _, selection = _select(_contents(_TITLE_ONLY, regions=[box]), evidence)
    if selected:
        assert selection.selected.normalized == doi
        assert selection.selected.region_type == "publication_metadata"
    else:
        assert selection.selected is None


@pytest.mark.parametrize(
    "parts",
    [
        ["https://doi.org/10.", "1234/some.2026.", "123456"],
        ["DOI: 10.", "1234/some.2026.123456"],
        ["https://doi.org/10.1234/", "some.2026.123456"],
    ],
)
def test_a_wrapped_margin_doi_keeps_its_printed_breaks_and_location(parts):
    runs = [TextRun(450, 700 - 12 * i, text) for i, text in enumerate(parts + ["Issue 4"])]
    evidence = read_pdf_doi_evidence(build_pdf([Page(runs)]), [1])
    (line,) = evidence.lines
    assert line.text == "\n".join(parts)
    assert len(line.centers) == len(line.text)
    assert line.centers.count(None) == len(parts) - 1
    assert line.next_text == "Issue 4"
    _, selection = _select(_contents(_TITLE_ONLY), evidence)
    assert selection.selected.normalized == "10.1234/some.2026.123456"
    assert selection.selected.raw == line.text[line.text.index("10.") :]

    refs = RegionSummary(page=1, index=2, label="reference", bbox=(700, 100, 990, 200))
    candidates, selection = _select(_contents(_TITLE_ONLY, regions=[refs]), evidence)
    assert selection.selected is None
    assert candidates[0].rejection_reason == "reference_candidate"


@pytest.mark.parametrize(
    ("prefix", "following", "x", "y"),
    [
        ("Row 10.", "1234/example.12", 80, 688),
        ("DOI: 10.", "1234/example.12", 280, 688),
        ("DOI: 10.", "1234/example.12", 80, 550),
        ("DOI: 10.", "1234/example.12 Details", 80, 688),
        ("DOI: 10.", "1234/example.12.", 80, 688),
        ("DOI: 10.1234/", "References", 80, 688),
    ],
)
def test_no_wrapped_doi_from_prose_different_columns_or_incomplete_suffix(prefix, following, x, y):
    pdf = build_pdf([Page([TextRun(80, 700, prefix), TextRun(x, y, following)])])
    assert not read_pdf_doi_evidence(pdf, [1]).lines


@pytest.mark.parametrize(
    "banner",
    [
        "Example J: first published as 10.1234/banner.7 on 1 May 1999. Downloaded from "
        "https://example.org/",
        # The text layer may give the banner's phrases in reverse order.
        ".by guest on 1 May 2026 https://example.org/ Downloaded from 1 May 1999. "
        "10.1234/banner.7 on Example J: first published as",
    ],
)
def test_a_margin_banner_names_the_paper_the_parse_never_read(banner):
    candidates, selection = _select(_contents(_TITLE_ONLY), _evidence([_line(1, banner)]))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/banner.7"
    assert selection.selected.source_kind == "text_layer"
    assert selection.selected.marker_kind == "first_published_as"
    assert selection.selected.selection_tier == 3
    assert (selection.selected.page, selection.selected.region_index) == (1, None)
    assert selection.issues == ()


@pytest.mark.parametrize(
    ("label", "section_type", "rejection"),
    [
        ("reference_content", None, "reference_candidate"),
        ("table", None, "component_candidate"),
        ("image", None, "component_candidate"),
        ("text", CanonicalSection.REFERENCES, "reference_candidate"),
        ("text", CanonicalSection.TITLE, None),
    ],
)
def test_a_text_layer_doi_takes_the_context_of_its_layout_region(label, section_type, rejection):
    rows = [(CanonicalSection.TITLE, "A study of examples", 1)]
    if section_type is not None:
        rows.append((section_type, "Region text", 1))
    region = RegionSummary(
        page=1,
        index=4,
        label=label,
        bbox=(100.0, 400.0, 900.0, 600.0),
        section_id=2 if section_type is not None else None,
    )
    contents = _contents(rows, regions=[region])
    line = _line(1, "Prior work. https://doi.org/10.1234/inside.3", at=(500.0, 500.0))

    candidates = collect_doi_candidates(contents, _evidence([line]))

    [candidate] = [c for c in candidates if c.source_kind == "text_layer"]
    assert (candidate.page, candidate.region_index, candidate.region_type) == (1, 4, label)
    assert candidate.rejection_reason == rejection


def test_a_text_layer_doi_the_parse_already_holds_is_not_added_again():
    contents = _contents(
        [(CanonicalSection.TITLE, "https://doi.org/10.1234/abc.5", 1)],
        footers=["Example Journal | https://doi.org/10.1234/foot.6"],
    )
    lines = [
        _line(1, "https://doi.org/10.1234/abc.5"),
        # The pageless furniture holds this one for every page.
        _line(2, "Example Journal | https://doi.org/10.1234/foot.6"),
    ]

    candidates = collect_doi_candidates(contents, _evidence(lines))

    assert not [c for c in candidates if c.source_kind == "text_layer"]


def test_a_doi_printed_on_a_front_page_joins_even_when_a_later_page_repeats_it():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.DISCUSSION, "Data at https://doi.org/10.1234/own.9 as well.", 9),
        ]
    )
    without = select_doi_candidates(collect_doi_candidates(contents))

    _candidates, selection = _select(contents, _evidence([_line(1, "doi.org/10.1234/own.9")]))

    assert without.selected is None
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.9"
    assert selection.selected.source_kind == "text_layer"


def test_the_first_part_of_a_wrapped_doi_is_not_a_candidate():
    contents = _contents(
        [(CanonicalSection.TITLE, "Example 1: e0279. https://doi.org/10.1234/journal.pone.0279", 1)]
    )
    line = _line(1, "Example 1: e0279. https://doi.org/10.1234/journal.", next_text="pone.0279")

    candidates, selection = _select(contents, _evidence([line]))

    assert not [c for c in candidates if c.source_kind == "text_layer"]
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/journal.pone.0279"


@pytest.mark.parametrize("path", ["/-/DCSupplemental.", "/-/DC1", "?download=true"])
def test_wrapped_publisher_path_does_not_invalidate_an_independently_printed_doi(path):
    contents = _contents(_TITLE_ONLY, footers=["https://doi.org/10.1234/open.123456"])
    lines = [
        _line(1, "https://example.org/lookup/doi:10.1234/open.", next_text="123456" + path),
        _line(1, "https://doi.org/10.1234/open.123456"),
    ]
    candidates, selection = _select(contents, _evidence(lines))
    assert selection.selected.normalized == "10.1234/open.123456"
    assert not any(c.rejection_reason == LINE_JOIN_OVERRUN for c in candidates)


def test_a_partial_text_layer_reading_is_not_added():
    # The text layer lost the DOI's end mid-line; the parse read all of it.
    contents = _contents([(CanonicalSection.TITLE, "DOI: 10.1234/own.2020.004", 1)])
    line = _line(1, "DOI: 10.1234/own.2020\ufffd004 received", next_text="Accepted")

    candidates, selection = _select(contents, _evidence([line]))

    assert not [c for c in candidates if c.source_kind == "text_layer"]
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.2020.004"


def test_the_parse_reading_of_a_layout_region_wins_over_the_text_layer():
    # A scan's hidden text layer can garble what the OCR of the region read.
    region = RegionSummary(page=1, index=1, label="text", bbox=(100.0, 400.0, 900.0, 600.0))
    contents = _contents(
        [(CanonicalSection.TITLE, "DOI: 10.1234/own.2020.004", 1)], regions=[region]
    )
    line = _line(1, "DOI: 10.1234/own.2O20.OO4", at=(500.0, 500.0))

    candidates, selection = _select(contents, _evidence([line]))

    assert not [c for c in candidates if c.source_kind == "text_layer"]
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.2020.004"


@pytest.mark.parametrize(
    ("footer", "metadata", "overrun"),
    [
        # The parse glued the ISSN line under the DOI onto it.
        ("https://doi.org/10.1234/jex.2026.04.0061234-5678© 2026 The Authors.", (), True),
        # A digit run continued on the next line is a wrapped DOI, whatever the
        # document information says.
        ("https://doi.org/10.1234/jex.2026.04.0062468", (), False),
        ("https://doi.org/10.1234/jex.2026.04.0062468", (_info("10.1234/jex.2026.04.006"),), False),
    ],
)
def test_a_parsed_doi_that_ran_into_the_next_line_is_rejected(footer, metadata, overrun):
    contents = _contents(_TITLE_ONLY, footers=[footer])
    line = _line(
        1,
        "https://doi.org/10.1234/jex.2026.04.006",
        next_text="1234-5678© 2026 The Authors." if overrun else "2468",
    )

    candidates, selection = _select(contents, _evidence([line], metadata=metadata))

    [parsed] = [c for c in candidates if c.source_kind == "footer"]
    if overrun:
        assert parsed.rejection_reason == LINE_JOIN_OVERRUN
        assert selection.selected is not None
        assert selection.selected.normalized == "10.1234/jex.2026.04.006"
        assert selection.selected.source_kind == "text_layer"
    else:
        assert parsed.rejection_reason is None
        assert not [c for c in candidates if c.source_kind == "text_layer"]
        assert selection.selected is not None
        assert selection.selected.normalized == parsed.normalized


@pytest.mark.parametrize(
    "evidence",
    [
        _evidence(metadata=[_info("10.1234/second.2")]),
        _evidence(
            links=[
                LinkDoi(
                    1,
                    "10.1234/second.2",
                    "https://doi.org/10.1234/second.2",
                    (0, 0, 1, 1),
                    "Example Journal 11 (2026) 1-12",
                )
            ]
        ),
    ],
)
def test_links_and_document_information_never_break_a_tie(evidence):
    contents = _contents(
        [
            (CanonicalSection.TITLE, "See https://doi.org/10.1234/first.1 for the data.", 1),
            (CanonicalSection.TITLE, "https://doi.org/10.1234/second.2", 1),
        ]
    )

    _candidates, selection = _select(contents, evidence)

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


def test_link_and_metadata_dois_are_never_selected_alone():
    links = [
        LinkDoi(1, "10.1234/abc.5", "https://doi.org/10.1234/abc.5", (0, 0, 1, 1), "Example J 1"),
        LinkDoi(
            1,
            "10.1234/abc.5",
            "https://doi.org/10.1234/abc.5",
            (0, 0, 1, 1),
            "doi.org/10.1234/abc.5",
        ),
        LinkDoi(2, "10.1234/abc.5", "https://doi.org/10.1234/abc.5", (0, 0, 1, 1), "Example J 1"),
    ]
    metadata = [
        MetadataDoi("pdf_info", "Subject", "Example J 1 (2020) 1-2. doi:10.1234/abc.5"),
        _info("10.1234/abc.5"),
    ]

    candidates, selection = _select(
        _contents(_TITLE_ONLY), _evidence(links=links, metadata=metadata)
    )

    assert selection.selected is None
    assert {c.rejection_reason for c in candidates} == {AGREEMENT_ONLY}
    assert [(c.source_kind, c.page, c.semantic_context, c.marker_kind) for c in candidates] == [
        ("link_annotation", 1, "link_target", "link_uri"),
        ("link_annotation", 2, "link_target", "link_uri"),
        ("pdf_info", None, "pdf_metadata", "Subject"),
    ]


def test_a_link_over_the_printed_doi_is_marked_printed():
    link = LinkDoi(
        1,
        "10.1234/abc.5",
        "https://doi.org/10.1234/abc.5",
        (0, 0, 1, 1),
        "https://doi.org/10.1234/\nabc.5",
    )

    candidates = collect_doi_candidates(_contents(_TITLE_ONLY), _evidence(links=[link]))

    assert [c.semantic_context for c in candidates] == ["printed_link"]


def test_document_information_never_confirms_an_unlabelled_body_doi():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.INTRODUCTION, "As published at 10.1234/own.9 in full.", 5),
        ]
    )

    _candidates, selection = _select(contents, _evidence(metadata=[_info("10.1234/own.9")]))

    assert selection.selected is None


def test_document_information_never_picks_between_labelled_body_dois():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.DISCUSSION, "As shown before (doi: 10.1234/cited.2).", 7),
            (CanonicalSection.ACKNOWLEDGMENT, "Preprint doi: 10.1234/own.9.", 15),
        ]
    )

    _candidates, selection = _select(contents, _evidence(metadata=[_info("10.1234/own.9")]))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


@pytest.mark.parametrize(
    "text",
    [
        "Supplementary materials: https://doi.org/10.1234/own.9.supp",
        "Data are available at https://doi.org/10.5281/zenodo.1234",
        "[3] Smith J. Prior work. https://doi.org/10.1234/cited.3",
    ],
)
def test_document_information_never_revives_a_rejected_candidate(text):
    contents = _contents([(CanonicalSection.TITLE, text, 1)])
    [doi] = [c.normalized for c in collect_doi_candidates(contents)]

    candidates, selection = _select(contents, _evidence(metadata=[_info(doi)]))

    assert selection.selected is None
    assert candidates[0].rejection_reason is not None


def test_a_complete_text_layer_reading_beats_a_parse_that_lost_the_end():
    contents = _contents([(CanonicalSection.TITLE, "Published 2024. DOI: 10.1234/ABC/25.202.3", 1)])
    line = _line(1, "Published: 01.09.2024 DOI: 10.1234/ABC/25.202.33")

    _candidates, selection = _select(contents, _evidence([line]))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/abc/25.202.33"
    assert selection.selected.source_kind == "text_layer"


@pytest.mark.parametrize("parsed", [True, False])
def test_a_reading_run_into_an_invisible_neighbour_ends_at_the_unclosed_parenthesis(parsed):
    contents = _contents(_TITLE_ONLY, footers=["https://doi.org/10.1234/own.9"] if parsed else [])
    line = _line(1, "https://doi.org/10.1234/own.9(0123456789().,-volV)(0123456789().,-volV)")

    candidates, selection = _select(contents, _evidence([line]))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.9"
    assert selection.issues == ()
    readings = [c for c in candidates if c.source_kind == "text_layer"]
    assert [c.normalized for c in readings] == ([] if parsed else ["10.1234/own.9"])


@pytest.mark.parametrize(
    ("printed", "selected"),
    [
        # A check letter the parse lost: the complete printed reading wins.
        ("https://doi.org/10.1234/s1-2020-01838-x", "10.1234/s1-2020-01838-x"),
        # Text glued on after the DOI is not part of it.
        ("https://doi.org/10.1234/s1-2020-01838Received", "10.1234/s1-2020-01838"),
    ],
)
def test_a_longer_text_layer_reading_joins_only_for_an_end_the_parse_lost(printed, selected):
    contents = _contents([(CanonicalSection.TITLE, "https://doi.org/10.1234/s1-2020-01838", 1)])

    _candidates, selection = _select(contents, _evidence([_line(1, printed)]))

    assert selection.selected is not None
    assert selection.selected.normalized == selected


def test_without_pdf_evidence_the_pool_is_unchanged():
    contents = _contents(
        [(CanonicalSection.TITLE, "https://doi.org/10.1234/abc.5", 1)],
        headers=["Example J 1 (2020) doi:10.1234/abc.5"],
    )

    assert collect_doi_candidates(contents) == collect_doi_candidates(contents, None)
    assert collect_doi_candidates(contents, _evidence()) == collect_doi_candidates(contents)


# --- hidden text -----------------------------------------------------------------
#
# A white-on-white banner can carry a DOI the page never shows, even another
# paper's, left in a reused template. Here a paper that prints no DOI carries an
# APA postprint banner ("Not the version of record. Final article available at:
# https://doi.org/10.1037/cou0000324") whose DOI belongs to a different paper;
# the hidden-text rule strips it. Hidden text may agree with the paper's DOI,
# never name it.

_BANNER = "Final article available at: https://doi.org/10.1037/cou0000324"


def _hidden_rows(candidates):
    return [
        (c.source_kind, c.page, c.normalized, c.semantic_context, c.marker_kind, c.rejection_reason)
        for c in candidates
        if c.source_kind == HIDDEN_TEXT
    ]


def test_a_hidden_text_doi_never_names_the_paper_alone():
    candidates, selection = _select(
        _contents(_TITLE_ONLY), _evidence(hidden=[HiddenDoi(1, _BANNER), HiddenDoi(1, _BANNER)])
    )

    assert selection.selected is None
    assert selection.issues == ()
    assert _hidden_rows(selection.candidates) == [
        (HIDDEN_TEXT, 1, "10.1037/cou0000324", HIDDEN_TEXT, HIDDEN_TEXT, AGREEMENT_ONLY)
    ]
    assert _hidden_rows(candidates) == _hidden_rows(selection.candidates)


_OWN_DOI_ROWS = [
    (CanonicalSection.TITLE, "A study of examples", 1),
    (CanonicalSection.ABSTRACT, "https://doi.org/10.1234/own.9", 1),
]


@pytest.mark.parametrize(
    ("rows", "expected", "selected", "code"),
    [
        (
            _TITLE_ONLY,
            ExpectedIdentity("record-1", expected_doi="10.1037/cou0000324"),
            None,
            "VAL_EXPECTED_ID_MISSING",
        ),
        (
            _TITLE_ONLY,
            ExpectedIdentity("record-1", expected_doi_sha256=doi_sha256("10.1037/cou0000324")),
            None,
            "VAL_EXPECTED_ID_MISSING",
        ),
        (
            _TITLE_ONLY,
            ExpectedIdentity("record-1", doi_required=True),
            None,
            "VAL_EXPECTED_ID_MISSING",
        ),
        (
            _OWN_DOI_ROWS,
            ExpectedIdentity("record-1", expected_doi="10.1037/cou0000324"),
            "10.1234/own.9",
            "VAL_EXPECTED_ID_MISMATCH",
        ),
    ],
    ids=["expected-doi", "expected-doi-hash", "doi-required", "another-printed-doi"],
)
def test_a_queue_run_whose_doi_is_only_hidden_is_an_identity_conflict(
    rows, expected, selected, code
):
    """An expected DOI the PDF carries only in hidden text does not match it.

    The page prints no DOI of its own, and the white-on-white banner carries one
    the page never shows (another paper's, left in a reused template), so a
    queue run that expects the banner's DOI, or requires one, gets a blocking
    identity issue.
    """
    candidates = collect_doi_candidates(_contents(rows), _evidence(hidden=[HiddenDoi(1, _BANNER)]))

    selection = select_doi_candidates(candidates, expected)

    assert (selection.selected.normalized if selection.selected else None) == selected
    assert [(i.code, i.blocking) for i in selection.issues] == [(code, True)]
    assert disposition_for_issues(selection.issues) is ArtifactDisposition.IDENTITY_CONFLICT
    assert [row[5] for row in _hidden_rows(selection.candidates)] == [AGREEMENT_ONLY]


def test_a_hidden_text_doi_agrees_with_the_printed_one():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.ABSTRACT, "https://doi.org/10.1037/cou0000324", 1),
        ]
    )

    _candidates, selection = _select(contents, _evidence(hidden=[HiddenDoi(1, _BANNER)]))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1037/cou0000324"
    assert selection.selected.source_kind == "sentence"
    assert _hidden_rows(selection.candidates) == [
        (HIDDEN_TEXT, 1, "10.1037/cou0000324", HIDDEN_TEXT_AGREEMENT, HIDDEN_TEXT, AGREEMENT_ONLY)
    ]


def test_a_hidden_text_doi_that_names_another_doi_is_only_recorded():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.ABSTRACT, "https://doi.org/10.1234/own.9", 1),
        ]
    )

    _candidates, selection = _select(contents, _evidence(hidden=[HiddenDoi(1, _BANNER)]))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.9"
    assert [row[3] for row in _hidden_rows(selection.candidates)] == [HIDDEN_TEXT]


def test_hidden_text_never_breaks_a_tie():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "See https://doi.org/10.1234/first.1 for the data.", 1),
            (CanonicalSection.TITLE, "https://doi.org/10.1234/second.2", 1),
        ]
    )

    _candidates, selection = _select(
        contents, _evidence(hidden=[HiddenDoi(1, "https://doi.org/10.1234/second.2")])
    )

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert [row[3] for row in _hidden_rows(selection.candidates)] == [HIDDEN_TEXT]


def test_hidden_text_never_confirms_an_unlabelled_body_doi():
    contents = _contents(
        [
            (CanonicalSection.TITLE, "A study of examples", 1),
            (CanonicalSection.INTRODUCTION, "As published at 10.1234/own.9 in full.", 5),
        ]
    )

    _candidates, selection = _select(
        contents, _evidence(hidden=[HiddenDoi(1, "https://doi.org/10.1234/own.9")])
    )

    assert selection.selected is None


def test_hidden_text_never_rejects_a_cut_short_printed_doi():
    """A hidden longer DOI is no evidence that a printed one was cut by its box."""
    cut = "DOI: 10.1177/117793222311603\nBioinformatics and Biology Insights"
    contents = _contents(
        _TITLE_ONLY,
        headers=[cut],
        regions=[
            RegionSummary(
                page=1,
                index=0,
                label="header",
                bbox=None,
                content=cut,
                source="text_layer",
                native_text_edge_cut=True,
            )
        ],
    )

    candidates = collect_doi_candidates(
        contents, _evidence(hidden=[HiddenDoi(1, "https://doi.org/10.1177/11779322231160397")])
    )

    [printed] = [c for c in candidates if c.source_kind == "header"]
    assert printed.rejection_reason is None

from __future__ import annotations

import re

import pytest

from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
)
from bibr.pipeline.identity import ExpectedIdentity


def _contents(
    rows: list[tuple[str, CanonicalSection, str, int]],
    *,
    headers: list[str] | None = None,
    footers: list[str] | None = None,
) -> PaperContents:
    sections = [PaperSection(0, "Root", 0, None, CanonicalSection.TITLE)]
    sentences = []
    for index, (header, section_type, text, page) in enumerate(rows, start=1):
        sections.append(PaperSection(index, header, 1, 0, section_type))
        sentences.append(
            PaperSentence(
                text_id=index,
                text=text,
                section_id=index,
                paragraph_id=index,
                page_number=page,
                region_meta={
                    "region_type": "text",
                    "region_page": page,
                    "region_index": index + 10,
                },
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
    )


def test_candidate_collection_preserves_sentence_provenance_and_context():
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents(
        [
            (
                "Article",
                CanonicalSection.TITLE,
                "Article DOI: https://doi.org/10.1234/SELF.1",
                1,
            ),
            (
                "References",
                CanonicalSection.REFERENCES,
                "[1] Prior work. https://doi.org/10.9999/reference.1",
                7,
            ),
        ]
    )

    candidates = collect_doi_candidates(contents)

    own = next(c for c in candidates if c.normalized == "10.1234/self.1")
    ref = next(c for c in candidates if c.normalized == "10.9999/reference.1")
    assert (own.page, own.section_id, own.text_id) == (1, 1, 1)
    assert (own.region_index, own.region_type) == (11, "text")
    assert own.marker_kind == "article_doi"
    assert own.semantic_context == "article_self"
    assert own.selection_tier == 3
    assert ref.semantic_context == "reference"
    assert ref.rejection_reason == "reference_candidate"


def _ocr_region(label: str, content: str, top: int, *, native_label: str | None = None) -> dict:
    return {
        "native_label": native_label or label,
        "label": label,
        "content": content,
        "bbox_2d": [100, top, 900, top + 40],
    }


def _parse_ocr_pages(pages: list[list[dict]]) -> PaperContents:
    """OCR-stage post-processing, then the real parser and segmentation handoff."""
    from bibr.pipeline.stages.ocr import _postprocess_ocr_regions, _to_typed_regions
    from bibr.structure.pdf_parser import PDFParser

    for page in pages:
        for slot, region in enumerate(page):
            region["index"] = slot
    parser = PDFParser(_to_typed_regions(_postprocess_ocr_regions(pages)))
    contents = parser.parse()
    parser.apply_segmentation(
        contents,
        [re.split(r"(?<=[.!?])\s+", text) for text in parser.assembler.segmentable_texts],
    )
    parser.create_content_sections(contents)
    return contents


def _two_page_ocr_pages() -> list[list[dict]]:
    return [
        [
            _ocr_region("doc_title", "Tracing identifiers to layout regions", 60),
            _ocr_region("formula", "E = mc^2", 120, native_label="display_formula"),
            _ocr_region("text", "(1)", 120, native_label="formula_number"),
            # Layout slot 3; post-processing merges the equation number into
            # the formula and renumbers this region to index 2.
            _ocr_region("text", "https://doi.org/10.1234/self.1", 200),
            _ocr_region("text", "Received 1 January 2024; accepted 2 February 2024.", 260),
            _ocr_region("text", "The companion paper describes the data and", 900),
        ],
        [
            _ocr_region(
                "text",
                "the analysis code. It is cited as https://doi.org/10.5555/companion.2 here.",
                80,
            ),
        ],
    ]


def test_parsed_sentence_candidate_names_its_post_processing_region():
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _parse_ocr_pages(_two_page_ocr_pages())

    own = next(c for c in collect_doi_candidates(contents) if c.normalized == "10.1234/self.1")
    assert (own.source_kind, own.page, own.region_index) == ("sentence", 1, 2)
    # ``(page, region_index)`` is the RegionSummary key exported as the
    # ``page``/``index`` of an ``extraction.regions`` row.
    [region] = [
        summary
        for summary in contents.region_summaries
        if (summary.page, summary.index) == (own.page, own.region_index)
    ]
    assert region.content == "https://doi.org/10.1234/self.1"
    assert region.label == own.region_type == "text"


def test_sentence_continued_onto_a_later_page_has_no_region_index():
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _parse_ocr_pages(_two_page_ocr_pages())

    continued = next(
        c for c in collect_doi_candidates(contents) if c.normalized == "10.5555/companion.2"
    )
    # The paragraph began in region 4 of page 1; page 2 has no such region.
    assert continued.page == 2
    assert continued.region_index is None


def test_expected_identity_selects_only_visible_eligible_candidate():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1111/front", 1),
            ("Body", CanonicalSection.INTRODUCTION, "See 10.2222/other", 3),
        ]
    )
    expected = ExpectedIdentity(
        queue_record_id="record-1", expected_doi="10.2222/other", doi_required=True
    )

    selection = select_doi_candidates(collect_doi_candidates(contents), expected)

    assert selection.selected is not None
    assert selection.selected.normalized == "10.2222/other"
    assert selection.selected.selection_tier == 4
    assert selection.issues == ()


def test_expected_identity_is_never_fabricated_when_absent_from_source():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, "A paper with no DOI printed", 1)])
    expected = ExpectedIdentity(
        queue_record_id="record-1", expected_doi="10.1234/not-visible", doi_required=True
    )

    selection = select_doi_candidates(collect_doi_candidates(contents), expected)

    assert selection.selected is None
    assert all(c.normalized != expected.expected_doi for c in selection.candidates)
    assert [issue.code for issue in selection.issues] == ["VAL_EXPECTED_ID_MISSING"]
    assert selection.issues[0].blocking is True


def test_equal_tier_conflict_abstains_with_typed_ambiguity_issue():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1234/one", 1),
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1234/two", 1),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert selection.issues[0].blocking is False


def test_reference_repository_and_component_candidates_cannot_shadow_article_doi():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "References",
                CanonicalSection.REFERENCES,
                "[2] Prior article. https://doi.org/10.9999/reference",
                1,
            ),
            (
                "Data availability",
                CanonicalSection.OPEN_DATA,
                "Data are on Zenodo: https://doi.org/10.5281/zenodo.123",
                2,
            ),
            (
                "Figure 1",
                CanonicalSection.FIGURE,
                "doi:10.1371/journal.pone.0130688.g001",
                3,
            ),
            (
                "Article",
                CanonicalSection.TITLE,
                "Please cite as: https://doi.org/10.1016/j.nmni.2024.101483",
                1,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1016/j.nmni.2024.101483"
    rejected = {c.normalized: c.rejection_reason for c in selection.candidates}
    assert rejected["10.9999/reference"] == "reference_candidate"
    assert rejected["10.5281/zenodo.123"] == "data_or_code_candidate"
    assert rejected["10.1371/journal.pone.0130688.g001"] == "component_candidate"


def test_explicit_article_self_label_overrides_incidental_repository_words():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Title",
                CanonicalSection.TITLE,
                "Article DOI: 10.1234/paper.data reports the data analysis",
                1,
            )
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.semantic_context == "article_self"


def test_reference_doi_label_is_rejected_outside_references_section():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Front matter",
                CanonicalSection.TITLE,
                "Reference DOI: https://doi.org/10.1234/cited-work",
                1,
            )
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.marker_kind == "reference_doi"
    assert candidate.semantic_context == "reference"
    assert candidate.rejection_reason == "reference_candidate"


@pytest.mark.parametrize(
    ("label", "marker_kind"),
    [("Parent DOI", "parent_doi"), ("Component DOI", "component_doi")],
)
def test_parent_and_component_doi_labels_are_rejected_before_generic_doi(label, marker_kind):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Front matter", CanonicalSection.TITLE, f"{label}: 10.1234/parent", 1)])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.marker_kind == marker_kind
    assert candidate.semantic_context == "parent_or_component"
    assert candidate.rejection_reason == "component_candidate"


def test_incidental_data_word_does_not_reject_front_matter_article_doi():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Title",
                CanonicalSection.TITLE,
                "Data-driven science https://doi.org/10.1234/article",
                1,
            )
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/article"
    assert selection.selected.rejection_reason is None


def test_clear_data_availability_phrase_still_rejects_repository_doi():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Methods",
                CanonicalSection.METHODS,
                "Research data are available at https://doi.org/10.1234/dataset-record",
                5,
            )
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.rejection_reason == "data_or_code_candidate"


@pytest.mark.parametrize("label", ["Data DOI", "Dataset DOI", "Code DOI", "Repository DOI"])
def test_explicit_data_record_doi_label_is_rejected_before_generic_doi(label):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Front matter", CanonicalSection.TITLE, f"{label}: 10.1234/repository-record", 1)]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.marker_kind == "data_doi"
    assert candidate.semantic_context == "data_or_code"
    assert candidate.rejection_reason == "data_or_code_candidate"


@pytest.mark.parametrize(
    ("raw_doi", "normalized"),
    [
        ("10.1234/wrapped- 2024", "10.1234/wrapped-2024"),
        ("10.1371/journal. pone.0279511", "10.1371/journal.pone.0279511"),
        ("10.1136/ vetrec-2018-105253", "10.1136/vetrec-2018-105253"),
    ],
)
def test_candidate_receipt_preserves_exact_raw_spelling_while_normalizing(raw_doi, normalized):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, f"Article DOI: {raw_doi}", 1)])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.raw == raw_doi
    assert selection.selected.normalized == normalized


def test_truncated_journal_prefix_loses_to_full_article_doi():
    """Ladder, drop truncated prefixes — receipt shape of ``10.30574/wjarr.2022.14.3.0574``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Title",
                CanonicalSection.TITLE,
                "Article DOI: https://doi.org/10.30574/wjarr.2022.14.3.0574",
                1,
            )
        ],
        headers=["DOI: 10.30574/wjarr"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.30574/wjarr.2022.14.3.0574"
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert selection.issues[0].blocking is False


def test_supplement_path_extension_never_displaces_the_article_doi():
    """An MDPI ``/s1`` supplement is a component, never a longer spelling."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.3390/ijerph19148408", 1),
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.3390/ijerph19148408/s1", 1),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.3390/ijerph19148408"
    assert selection.issues == ()
    rejected = {c.normalized: c.rejection_reason for c in selection.candidates}
    assert rejected["10.3390/ijerph19148408/s1"] == "component_candidate"


def test_funder_registry_doi_is_rejected_before_selection():
    """Receipt shape of ``10.1371/journal.pone.0279511`` — a Funder Registry id."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1371/journal.pone.0279511", 1),
            (
                "Introduction",
                CanonicalSection.INTRODUCTION,
                "Funded by MCIN/AEI (10.13039/501100011033).",
                2,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1371/journal.pone.0279511"
    rejected = {c.normalized: c.rejection_reason for c in selection.candidates}
    assert rejected["10.13039/501100011033"] == "funder_registry_candidate"


def test_bare_co_tier_doi_loses_to_marked_front_matter_doi():
    """Ladder, prefer marked — an unlabelled front-matter DOI never outranks a marked one."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1371/journal.pone.0279511", 1),
            (
                "Introduction",
                CanonicalSection.INTRODUCTION,
                "Grant agreement (10.5555/501100011033).",
                2,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1371/journal.pone.0279511"
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


def test_footer_ocr_twin_does_not_suppress_page_one_sentence_doi():
    """Ladder, prefer body sources — receipt shape of ``10.3390/ijerph19148408``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Title", CanonicalSection.TITLE, "https://doi.org/10.3390/ijerph19148408", 1)],
        footers=["https://doi.org/10.3390/jeirph19148408"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.3390/ijerph19148408"
    assert selection.selected.source_kind == "sentence"


def test_reference_dois_in_headers_do_not_suppress_front_matter_doi():
    """Ladder, prefer body sources — receipt shape of ``10.1007/s12671-023-02077-9``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Title", CanonicalSection.TITLE, "https://doi.org/10.1007/s12671-023-02077-9", 1)],
        headers=[
            "https://doi.org/10.1212/WNL.00000000000008534",
            "https://doi.org/10.1126/sciadv.1700489",
        ],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1007/s12671-023-02077-9"


def test_footnote_reference_dois_lose_to_lowest_page_article_doi():
    """Ladder, prefer the lowest page — receipt shape of ``10.3389/fpsyg.2022.890524``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Front matter", CanonicalSection.UNKNOWN, "DOI 10.3389/fpsyg.2022.890524", 1),
            (
                "Notes",
                CanonicalSection.FOOTNOTE,
                "Zhang, Y. (2015). Cleaner production. doi: 10.1016/j.jclepro.2014.11.086",
                16,
            ),
            (
                "Notes",
                CanonicalSection.FOOTNOTE,
                "Cohen, J. (2006). Accounting policy. doi: 10.1016/j.jaccpubpol.2006.03.004",
                16,
            ),
        ],
        headers=["DOI 10.3389/fpsyg.2022.890524"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.3389/fpsyg.2022.890524"
    assert selection.selected.page == 1


def test_www_doi_org_label_separates_journal_and_article_dois():
    """Receipt shape of ``10.46654/rjmp.14033`` — the printed marker uses ``www.``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Title", CanonicalSection.TITLE, "Article DOI: www.doi.org/10.46654/RJMP.14033", 1)],
        headers=["Journal DOI: www.doi.org/10.46654/RJMP"],
    )

    candidates = collect_doi_candidates(contents)

    by_doi = {c.normalized: c for c in candidates}
    assert by_doi["10.46654/rjmp"].marker_kind == "journal_doi"
    assert by_doi["10.46654/rjmp.14033"].marker_kind == "article_doi"

    selection = select_doi_candidates(candidates)

    assert selection.selected is not None
    assert selection.selected.normalized == "10.46654/rjmp.14033"
    assert selection.issues == ()


def test_year_led_citation_header_names_the_paper():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Title", CanonicalSection.TITLE, "A paper title", 1)],
        headers=["2017. Proc Example Soc 2, 20:1-15. https://doi.org/10.1234/pes.v2i0.4064."],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/pes.v2i0.4064"
    assert selection.selected.source_kind == "header"


@pytest.mark.parametrize(
    "line",
    ["12. Smith J. Earlier work. https://doi.org/10.1234/ref", "[3] https://doi.org/10.1234/ref"],
)
def test_numbered_reference_line_in_furniture_is_still_rejected(line):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, "A paper title", 1)], footers=[line])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [c.rejection_reason for c in selection.candidates] == ["reference_candidate"]


@pytest.mark.parametrize(
    "label", ["✰ Related research article:", "Companion paper:", "LINKED ARTICLE:"]
)
def test_related_work_citation_on_front_page_cannot_override_the_article_doi(label):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    text = label + " A. Author et al. " + "On reasoning about examples " * 5 + "doi:10.1234/other"
    contents = _contents(
        [("Footnote", CanonicalSection.FOOTNOTE, text, 1)],
        footers=["https://doi.org/10.1234/self"],
    )
    candidates = collect_doi_candidates(contents)
    assert candidates[0].rejection_reason == "reference_candidate"
    assert select_doi_candidates(candidates).selected.normalized == "10.1234/self"


@pytest.mark.parametrize(
    "label", ["Related articles:", "Linked papers:", "Companion research articles:"]
)
def test_related_work_label_covers_multiple_dois_on_one_line(label):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    text = label + " doi:10.1234/first and doi:10.1234/second"
    contents = _contents(
        [("Footnote", CanonicalSection.FOOTNOTE, text, 1)],
        footers=["https://doi.org/10.1234/self"],
    )
    candidates = collect_doi_candidates(contents)
    assert [c.rejection_reason for c in candidates[:2]] == ["reference_candidate"] * 2
    assert select_doi_candidates(candidates).selected.normalized == "10.1234/self"


@pytest.mark.parametrize(
    "cue",
    [
        "Cite this article:",
        "Please cite as:",
        "Article DOI:",
        "This paper:",
        "Our DOI:",
        "DOI of this article:",
    ],
)
def test_a_new_self_label_ends_a_related_work_list(cue):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    text = f"Related paper: doi:10.1234/other. {cue} https://doi.org/10.1234/self"
    contents = _contents([("Title", CanonicalSection.TITLE, text, 1)])
    candidates = collect_doi_candidates(contents)
    assert candidates[0].rejection_reason == "reference_candidate"
    assert select_doi_candidates(candidates).selected.normalized == "10.1234/self"


@pytest.mark.parametrize(
    "line",
    [
        "Related article: see page 32. Article DOI: 10.1234/own",
        "Linked paper: see p. 27; DOI of this article: 10.1234/own",
        "Related article: see p. 27. How to cite this article: Research J. doi: 10.1234/own",
        "Trial registration: not applicable. DOI: 10.1234/own",
        "Study registration: none. This paper: 10.1234/own",
        "Study preregistration: N/A DOI: https://doi.org/10.1234/own",
    ],
)
def test_new_article_field_can_start_after_a_notice_without_its_own_doi(line):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, line, 1)])
    selected = select_doi_candidates(collect_doi_candidates(contents)).selected
    assert selected is not None and selected.normalized == "10.1234/own"


@pytest.mark.parametrize(
    "line",
    [
        "Related article: see page 32. DOI: 10.1234/other",
        "Companion article: Article DOI: 10.1234/other",
        "Related article: A. Author. Methods. Original article DOI: 10.1234/other",
        "Study registration: public registry. DOI: 10.1234/registration",
        "Protocol registration: DOI: 10.1234/other",
        "Trial registration: not applicable. DOI: 10.5281/zenodo.12345",
        "Trial registration: none. This paper: 10.1234/other.s001",
    ],
)
def test_ambiguous_notice_and_non_article_identifiers_still_abstain(line):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, line, 1)])
    assert select_doi_candidates(collect_doi_candidates(contents)).selected is None


@pytest.mark.parametrize(
    "label",
    ["Research Article:", "A study of health-related articles:", "Related work in education:"],
)
def test_related_work_must_be_a_leading_citation_label(label):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, label + " doi:10.1234/self", 1)])
    assert (
        select_doi_candidates(collect_doi_candidates(contents)).selected.normalized
        == "10.1234/self"
    )


@pytest.mark.parametrize("section", [CanonicalSection.REFERENCES, CanonicalSection.ACKNOWLEDGMENT])
def test_complete_publication_history_identifies_article_after_references(section):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    text = "Submitted 3 May 2024 Accepted 8 July 2024 Published 10 August 2024 10.1234/own"
    contents = _contents([("Back matter", section, text, 9)])
    selection = select_doi_candidates(collect_doi_candidates(contents))
    assert selection.selected.normalized == "10.1234/own"
    assert selection.selected.marker_kind == "publication_history"


@pytest.mark.parametrize(
    "text",
    [
        "Published 10 August 2024 10.1234/other",
        "A. Author. Submitted 3 May 2024 Accepted 8 July 2024 Published 10 August 2024 10.1234/other",
        "Submitted 3 May 2024 Accepted 8 July 2024 Published 10 August 2024 10.5281/zenodo.100",
        "Submitted 3 May 2024 Accepted 8 July 2024 Published 10 August 2024 10.1234/demo.g001",
    ],
)
def test_publication_history_does_not_elevate_citations_or_data(text):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("References", CanonicalSection.REFERENCES, text, 9)])
    assert select_doi_candidates(collect_doi_candidates(contents)).selected is None


def test_marker_gated_registrant_wrap_is_bridged():
    """Live text of ``10.1016/j.lanwpc.2023.100933`` wraps between ``10.`` and ``1016``."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Front matter",
                CanonicalSection.TITLE,
                "Published Online xxxhttps://doi.org/10. 1016/j.lanwpc.2023. 100933",
                1,
            )
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1016/j.lanwpc.2023.100933"


@pytest.mark.parametrize(
    "text",
    [
        "Row 10. 1016/j.made-up.2020.1 of the table",
        "See section 10. 1016/2020 for details",
    ],
)
def test_unmarked_ten_dot_break_is_never_bridged(text):
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents([("Body", CanonicalSection.RESULTS, text, 4)])

    assert collect_doi_candidates(contents) == ()


_APA_MASTHEAD = (
    "Journal of Experimental Psychology: General 2023, Vol. 152, No. 1, 1-20 "
    "© 2022 American Psychological Association ISSN: 0096-3445 "
    "https://doi.org/10.1037/xge0001234"
)
_APA_SUPPLEMENT_NOTE = "Supplemental materials: https://doi.org/10.1037/xge0001234.supp"


@pytest.mark.parametrize("masthead_in_header", [True, False])
def test_apa_supplemental_materials_doi_never_names_the_paper(masthead_in_header):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    rows = [("Footnote 1", CanonicalSection.FOOTNOTE, _APA_SUPPLEMENT_NOTE, 1)]
    if not masthead_in_header:
        rows.insert(0, ("Title", CanonicalSection.TITLE, _APA_MASTHEAD, 1))
    contents = _contents(rows, headers=[_APA_MASTHEAD] if masthead_in_header else None)

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1037/xge0001234"
    assert selection.issues == ()
    [supplement] = [c for c in selection.candidates if c.normalized.endswith(".supp")]
    assert supplement.marker_kind == "component_doi"
    assert supplement.rejection_reason == "component_candidate"


@pytest.mark.parametrize(
    "supplement_doi",
    [
        "10.1037/xge0001234.supp",
        "10.5194/acp-16-8389-2016-supplement",
        "10.1371/journal.pone.0130688.s003",
        "10.7717/peerj.5478/supp-1",
        "10.7717/peerj.5478/fig-1",
        "10.7717/peerj.5478/table-2",
    ],
)
def test_supplement_suffix_doi_is_a_component_candidate(supplement_doi):
    """Receipt shape of ``10.5194/acp-16-8389-2016``: the page-13 supplement won."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Appendix",
                CanonicalSection.APPENDIX,
                f"The supplement related to this article is available online at doi:{supplement_doi}.",
                13,
            )
        ],
        headers=["Atmos. Chem. Phys., 16, 8389-8403, 2016 doi:10.5194/acp-16-8389-2016"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.5194/acp-16-8389-2016"
    assert selection.issues == ()
    [supplement] = [c for c in selection.candidates if c.normalized == supplement_doi]
    assert supplement.rejection_reason == "component_candidate"


@pytest.mark.parametrize(
    ("text", "doi"),
    [
        ("BMJ 2013;346:f1049 doi: 10.1136/bmj.f1049", "10.1136/bmj.f1049"),
        ("Cite this as: BMJ 2014;348:g2276 doi: 10.1136/bmj.g2276", "10.1136/bmj.g2276"),
        (
            "Annals of Oncology 30 (Supplement 5): v1-v10, 2019. doi:10.1093/annonc/mdz239",
            "10.1093/annonc/mdz239",
        ),
        (
            "Annals of Oncology, Volume 30, Supplement 5, October 2019, doi:10.1093/annonc/mdz394",
            "10.1093/annonc/mdz394",
        ),
    ],
)
def test_article_doi_resembling_a_component_is_selected(text, doi):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, text, 1)])
    candidates = collect_doi_candidates(contents)

    selection = select_doi_candidates(candidates)
    expected = select_doi_candidates(
        candidates, ExpectedIdentity(queue_record_id="record-1", expected_doi=doi)
    )

    assert selection.selected is not None
    assert selection.selected.normalized == doi
    assert selection.selected.selection_tier == 3
    assert selection.issues == ()
    assert expected.selected is not None
    assert expected.selected.normalized == doi
    assert expected.issues == ()


def test_plos_figure_doi_on_page_one_is_still_a_component():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Title", CanonicalSection.TITLE, "https://doi.org/10.1371/journal.pone.0130688.g001", 1)]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.rejection_reason == "component_candidate"


@pytest.mark.parametrize(
    ("text", "doi"),
    [
        ("DOI: 10.31234/osf.io/abc12", "10.31234/osf.io/abc12"),
        ("https://doi.org/10.31235/osf.io/xyz98", "10.31235/osf.io/xyz98"),
        ("DOI: 10.31219/osf.io/qwe45", "10.31219/osf.io/qwe45"),
        ("DOI: 10.31234/osf.io/abc12_v1", "10.31234/osf.io/abc12_v1"),
    ],
)
def test_osf_hosted_preprint_doi_is_the_paper_doi(text, doi):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, text, 1)])
    candidates = collect_doi_candidates(contents)

    selection = select_doi_candidates(candidates)
    expected = select_doi_candidates(
        candidates,
        ExpectedIdentity(queue_record_id="record-1", expected_doi=doi, doi_required=True),
    )

    assert selection.selected is not None
    assert selection.selected.normalized == doi
    assert selection.selected.rejection_reason is None
    assert expected.selected is not None
    assert expected.selected.normalized == doi
    assert expected.issues == ()


@pytest.mark.parametrize(
    "doi",
    [
        "10.17605/OSF.IO/ABCDE",
        "10.6084/m9.figshare.1234567",
        "10.5061/dryad.abc123",
        "10.5281/zenodo.123",
    ],
)
def test_data_repository_registrant_doi_is_still_rejected(doi):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, f"DOI: {doi}", 1)])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.rejection_reason == "data_or_code_candidate"


@pytest.mark.parametrize(
    "heading", ["Trial Registration", "Study preregistration", "Protocol registration"]
)
def test_registration_in_an_abstract_cannot_displace_the_printed_article_doi(heading):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    text = heading + ": Public registry; https://doi.org/10.5678/trial.899"
    contents = _contents(
        [("Abstract", CanonicalSection.ABSTRACT, text, 1)],
        footers=["https://doi.org/10.1234/own"],
    )
    candidates = collect_doi_candidates(contents)
    assert candidates[0].rejection_reason == "data_or_code_candidate"
    assert select_doi_candidates(candidates).selected.normalized == "10.1234/own"


def test_repository_doi_beside_a_cited_doi_still_marks_a_software_citation():
    """eLife 79461: a Zenodo DOI next to Cutadapt's article DOI in Methods."""

    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents(
        [
            (
                "Methods",
                CanonicalSection.METHODS,
                "Reads were trimmed using TrimGalore (ver. 0.6.0, Cutadapt ver. 1.18; "
                "DOI:10.5281/zenodo.5127899, DOI:10.14806/ej.17.1.200).",
                6,
            )
        ]
    )

    rejected = {c.normalized: c.rejection_reason for c in collect_doi_candidates(contents)}

    assert rejected == {
        "10.5281/zenodo.5127899": "data_or_code_candidate",
        "10.14806/ej.17.1.200": "data_or_code_candidate",
    }


def test_repeated_running_header_doi_is_not_displaced_by_early_footnote_citation():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of things", 1),
            (
                "Notes",
                CanonicalSection.FOOTNOTE,
                "1 See Smith (2019), https://doi.org/10.2222/cited.1 for details.",
                2,
            ),
        ],
        headers=["https://doi.org/10.1111/own.123", "https://doi.org/10.1111/own.123"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert selection.issues[0].message == "Conflicting source-visible DOI candidates at tier 2"


@pytest.mark.parametrize(
    "rows",
    [
        [
            (
                "Methods",
                CanonicalSection.METHODS,
                "We used the stimuli of Smith et al. (2019; https://doi.org/10.1037/xge0000123).",
                5,
            )
        ],
        [
            (
                "Literatur",
                CanonicalSection.UNKNOWN,
                "Smith, J. (2019). A title. Journal, 1, 1-2. https://doi.org/10.1037/xge0000123",
                20,
            ),
            (
                "Literatur",
                CanonicalSection.UNKNOWN,
                "Doe, J. (2020). Other. Journal, 2, 3-4. "
                "https://doi.org/10.1016/j.cognition.2020.104",
                21,
            ),
        ],
        [
            (
                "A Theory of Attention",
                CanonicalSection.UNKNOWN,
                "We build on Smith et al. (2019; https://doi.org/10.1037/xge0000123).",
                3,
            ),
            ("Method", CanonicalSection.METHODS, "Participants were 120 adults.", 4),
        ],
    ],
    ids=["one-cited-doi", "unclassified-reference-list", "unclassified-intro-on-page-3"],
)
def test_untyped_body_doi_never_names_a_manuscript_without_its_own_doi(rows):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    candidates = collect_doi_candidates(_contents(rows))

    selection = select_doi_candidates(candidates)
    required = select_doi_candidates(
        candidates, ExpectedIdentity(queue_record_id="record-1", doi_required=True)
    )
    mismatched = select_doi_candidates(
        candidates,
        ExpectedIdentity(
            queue_record_id="record-1", expected_doi="10.9999/own.1", doi_required=True
        ),
    )

    assert {c.selection_tier for c in candidates} == {1}
    assert selection.selected is None
    assert selection.issues == ()
    assert required.selected is None
    assert [(i.code, i.blocking) for i in required.issues] == [("VAL_EXPECTED_ID_MISSING", True)]
    assert mismatched.selected is None
    assert [(i.code, i.blocking) for i in mismatched.issues] == [("VAL_EXPECTED_ID_MISSING", True)]


def test_lone_journal_doi_does_not_name_the_paper():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([], headers=["Journal DOI: www.doi.org/10.46654/RJMP"])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.semantic_context == "journal_identity"


def test_structured_article_doi_wins_over_component_dois_in_body_text():
    """eLife JATS: figure DOIs extend the article DOI with a number."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates
    from bibr.models import PaperMetadata

    contents = _contents(
        [
            ("Figure 1", CanonicalSection.UNKNOWN, "DOI: 10.7554/eLife.00013.005", None),
            ("Figure 2", CanonicalSection.UNKNOWN, "DOI: 10.7554/eLife.00013.006", None),
        ]
    )
    contents.preparsed_metadata = PaperMetadata(doi="10.7554/eLife.00013", title="")

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.7554/elife.00013"
    assert selection.selected.source_kind == "structured_metadata"
    # eLife's numbered DOIs are components: they never tie with the article's own.
    assert {c.rejection_reason for c in selection.candidates if c.source_kind == "sentence"} == {
        "component_candidate"
    }
    assert selection.issues == ()


_SICI_DOI = "10.1002/(SICI)1097-4679(199901)55:1<1::AID-JCLP1>3.0.CO;2-K"


def test_sici_doi_is_selected_whole():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, f"doi: {_SICI_DOI}", 1)])

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.raw == _SICI_DOI
    assert selection.selected.normalized == _SICI_DOI.casefold()


@pytest.mark.parametrize(
    ("text", "doi"),
    [
        ("https://doi.org/10.1234/abc.5<sup>1</sup>", "10.1234/abc.5"),
        ("<https://doi.org/10.1234/abc.5>", "10.1234/abc.5"),
        ("doi: 10.1016/S0140-6736(20)30183-5", "10.1016/s0140-6736(20)30183-5"),
    ],
)
def test_angle_brackets_join_a_doi_only_in_the_sici_shape(text, doi):
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents([("Title", CanonicalSection.TITLE, text, 1)])

    assert [c.normalized for c in collect_doi_candidates(contents)] == [doi]


@pytest.mark.parametrize(
    "caption",
    [
        "Figure 1. Rosette development in S. rosetta. DOI: 10.7554/eLife.00013.003",
        "Figure supplement 1. Frequency of rosette colonies. DOI: 10.7554/eLife.00013.004",
    ],
)
def test_labelled_caption_doi_stays_a_component(caption):
    """eLife PDFs print a numbered DOI under each figure; the suffix rule cannot see it."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    footer = "Alegado et al. eLife 2012;1:e00013. DOI: 10.7554/eLife.00013"
    contents = _contents(
        [("Results", CanonicalSection.RESULTS, caption, 3)], footers=[footer, footer]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.7554/elife.00013"
    assert selection.issues == ()
    [caption_candidate] = [c for c in selection.candidates if c.source_kind == "sentence"]
    assert caption_candidate.marker_kind == "explicit_doi"
    assert caption_candidate.rejection_reason == "component_candidate"


def _docx_contents(front: list[str], body_heading: str, body: list[str]):
    """Parse a DOCX and type its headings the way the no-LLM PostParse does."""

    import io

    docx = pytest.importorskip("docx")

    from bibr.input.docx_native import DocxParser
    from bibr.structure.section_classifier import classify_headers_batch

    document = docx.Document()
    for line in front:
        document.add_paragraph(line)
    document.add_heading("Abstract", level=1)
    document.add_paragraph("We studied attention in older adults.")
    document.add_heading(body_heading, level=1)
    for line in body:
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)

    parser = DocxParser(buffer.getvalue())
    contents = parser.parse()
    parser.apply_segmentation(contents, [[entry.text] for entry in parser.assembler.entries])
    contents.sentences = parser.sentences
    headed = [section for section in contents.sections if section.level > 0]
    for section, (section_type, _score) in zip(
        headed, classify_headers_batch([section.header for section in headed]), strict=True
    ):
        section.section_type = section_type
    return contents


_DOCX_TITLE_PAGE = ["Running head: ATTENTION", "Attention in Older Adults", "Jane Doe"]


@pytest.mark.parametrize(
    "doi_line",
    [
        "https://doi.org/10.1037/xge0001234",
        "10.1037/xge0001234",
        "This is the accepted manuscript of https://doi.org/10.1037/xge0001234",
    ],
)
def test_pageless_title_page_doi_names_the_paper(doi_line):
    """DOCX sentences have no page, so the block before the Abstract is the front matter."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _docx_contents(
        [*_DOCX_TITLE_PAGE, doi_line], "Method", ["Participants were 120 adults."]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1037/xge0001234"
    assert selection.selected.page is None
    assert selection.selected.semantic_context == "front_matter"
    assert selection.selected.selection_tier == 2


def test_pageless_body_doi_still_abstains():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _docx_contents(
        _DOCX_TITLE_PAGE,
        "Method",
        ["We used the stimuli of Smith et al. (2019; https://doi.org/10.1037/xge0000123)."],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert (candidate.semantic_context, candidate.selection_tier) == ("untyped", 1)


def test_pageless_input_without_a_classified_section_has_no_front_block():
    """Without a classified section nothing bounds the front block, so nothing counts."""

    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents(
        [
            ("Root text", CanonicalSection.UNKNOWN, "https://doi.org/10.1037/xge0001234", None),
            ("Body", CanonicalSection.UNKNOWN, "Participants were adults.", None),
        ]
    )

    [candidate] = collect_doi_candidates(contents)

    assert candidate.selection_tier == 1


def test_doi_candidate_regex_does_not_backtrack_on_an_unclosed_bracket():
    import time

    from bibr.utils.text import DOI_CANDIDATE_RE

    started = time.perf_counter()
    for text in ("doi: 10.1234/<" + ":" * 100_000, "doi: 10.1234/<" + "a::" * 33_000):
        assert DOI_CANDIDATE_RE.search(text) is None
    assert time.perf_counter() - started < 2.0


def test_a_doi_ending_in_a_slash_ran_on_into_the_next_field():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [], footers=["https://doi.org/10.1234/jex.2026.04.0061234-5678/\u00a9 2026 The Authors."]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    [candidate] = selection.candidates
    assert candidate.normalized == "10.1234/jex.2026.04.0061234-5678/"
    assert candidate.rejection_reason == "line_join_overrun"


@pytest.mark.parametrize(
    ("section_type", "page", "tier"),
    [
        (CanonicalSection.INTRODUCTION, 7, 1),
        (CanonicalSection.INTRODUCTION, 2, 3),
        (CanonicalSection.ABSTRACT, 3, 3),
    ],
)
def test_a_doi_label_outranks_other_candidates_only_in_the_front_matter(section_type, page, tier):
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _contents(
        [("Section", section_type, "As shown before (doi: 10.1234/cited.1).", page)]
    )

    [candidate] = collect_doi_candidates(contents)

    assert candidate.marker_kind == "explicit_doi"
    assert candidate.selection_tier == tier


def test_a_doi_label_in_the_running_footer_still_names_the_paper():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [("Introduction", CanonicalSection.INTRODUCTION, "Body text (doi: 10.1234/cited.1).", 7)],
        footers=["doi: 10.1234/own.9"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert (selection.selected.normalized, selection.selected.source_kind) == (
        "10.1234/own.9",
        "footer",
    )
    assert selection.selected.selection_tier == 3
    assert selection.issues == ()


def test_a_labelled_doi_outside_the_front_matter_names_the_paper_when_alone():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    own = (
        "The present work has been shared as a preprint on an example server, "
        "https://example.org/abc/, doi: 10.1234/own.9."
    )
    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            (
                "References",
                CanonicalSection.REFERENCES,
                "Doe J (2020). Prior work. doi: 10.1234/x.1",
                12,
            ),
            ("Acknowledgments", CanonicalSection.ACKNOWLEDGMENT, own, 15),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.9"
    assert (selection.selected.selection_tier, selection.selected.semantic_context) == (
        1,
        "labelled_body",
    )
    assert selection.issues == ()


def test_a_labelled_doi_outside_the_front_matter_never_beats_the_front_matter():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "https://doi.org/10.1234/own.1", 1),
            (
                "Discussion",
                CanonicalSection.DISCUSSION,
                "As shown before (doi: 10.1234/cited.2).",
                7,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.1"
    assert selection.issues == ()


def test_two_labelled_dois_outside_the_front_matter_are_ambiguous():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            (
                "Discussion",
                CanonicalSection.DISCUSSION,
                "As shown before (doi: 10.1234/cited.2).",
                7,
            ),
            (
                "Acknowledgments",
                CanonicalSection.ACKNOWLEDGMENT,
                "Preprint doi: 10.1234/own.9.",
                15,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


@pytest.mark.parametrize(
    ("text", "selected"),
    [
        # A figure's source note cites another work.
        (
            "From: Doe J, Roe R, The Example Group (2009). Reporting items. "
            "Example Med 6(7): e1000097. doi:10.1234/cited.3",
            None,
        ),
        # The article citing itself is still its own DOI.
        (
            "Cite this article: Doe J, Roe R (2020). A study of examples. "
            "Example J 1: 2. doi: 10.1234/own.9",
            "10.1234/own.9",
        ),
    ],
)
def test_a_labelled_doi_in_a_citation_is_a_cited_work(text, selected):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            ("Summary", CanonicalSection.UNKNOWN, text, 24),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert (selection.selected.normalized if selection.selected else None) == selected


def test_a_correction_notice_names_the_original_article_as_its_parent():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Correction",
                CanonicalSection.TITLE,
                "DOI of original article: 10.1234/original.1",
                1,
            ),
        ],
        footers=["https://doi.org/10.1234/notice.2"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    parent = next(c for c in selection.candidates if c.normalized == "10.1234/original.1")
    assert (parent.marker_kind, parent.rejection_reason) == ("parent_doi", "component_candidate")
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/notice.2"


@pytest.mark.parametrize(
    "tail",
    [
        "131-138. Doi: 10.1234/cited.5",
        "prevalence and predictors. Example J. (2018) 18:38-44. doi: 10.1234/cited.5",
        "DOI: 10.1234/cited.5, https://example.org/stable/5.",
    ],
)
def test_the_tail_of_a_reference_entry_is_a_cited_work(tail):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            ("Works", CanonicalSection.UNKNOWN, tail, 12),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    [candidate] = selection.candidates
    assert candidate.semantic_context == "cited_work"
    assert selection.selected is None


@pytest.mark.parametrize(
    "line",
    ["DOI: 10.1234/own.5", "doi:10.1234/own.5.", "DOI: https://doi.org/10.1234/own.5"],
)
def test_a_lone_doi_line_after_cover_pages_names_the_paper(line):
    # Two cover pages push the article's first page to page 3, where its DOI
    # line sits in an untyped section. A line holding only the labelled DOI is
    # not the tail of a reference entry.
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Root", CanonicalSection.UNKNOWN, "Downloaded from the repository on 1 May 2026.", 1),
            ("Article", CanonicalSection.UNKNOWN, "A study of examples", 3),
            ("Article", CanonicalSection.UNKNOWN, line, 3),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    [candidate] = selection.candidates
    assert candidate.semantic_context == "labelled_body"
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.5"


@pytest.mark.parametrize("page", [3, 5, 30])
@pytest.mark.parametrize("header", ["References", "4. References", "Bibliography"])
def test_a_doi_under_a_references_heading_is_a_reference_even_untyped(header, page):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            (
                header,
                CanonicalSection.UNKNOWN,
                "Journal of Examples, 88(1), 189-202. doi:10.1234/cited.6",
                page,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    [candidate] = selection.candidates
    assert candidate.rejection_reason == "reference_candidate"
    assert selection.selected is None


@pytest.mark.parametrize(
    "cite_box",
    [
        "Doe, J., & Roe, R. (2022). A study of examples. Journal of Examples, 11(1),"
        " 175-209. https://doi.org/10.1234/own.7",
        "Citation: Doe J and Roe R (2022) A study of examples. J. Examples 13:812345."
        " doi: 10.1234/own.7",
    ],
)
def test_a_page_one_cite_box_under_a_made_up_references_heading_names_the_paper(cite_box):
    # The layout labels a first-page "Cite as" box as reference text, and the
    # parser heads its section "References" although the page prints no such
    # heading. The paper's own DOI in the box still names it.
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            ("Title", CanonicalSection.TITLE, "A study of examples", 1),
            ("References", CanonicalSection.UNKNOWN, cite_box, 1),
            (
                "References",
                CanonicalSection.UNKNOWN,
                "Smith, J. (2019). Examples. Journal of Cases, 70, 1-10."
                " https://doi.org/10.1234/cited.8",
                27,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.7"
    cited = next(c for c in selection.candidates if c.normalized == "10.1234/cited.8")
    assert cited.rejection_reason == "reference_candidate"


def test_a_pnas_supplement_link_names_the_paper_without_its_supplement_path():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _contents(
        [
            (
                "Abstract",
                CanonicalSection.ABSTRACT,
                "This article contains supporting information online at "
                "https://www.pnas.org/lookup/suppl/doi:10.1073/pnas.2501823122/-/DCSupplemental.",
                1,
            ),
        ]
    )

    candidates = collect_doi_candidates(contents)
    selection = select_doi_candidates(candidates, None)

    assert {c.normalized for c in candidates} == {"10.1073/pnas.2501823122"}
    assert selection.selected is not None
    assert selection.selected.normalized == "10.1073/pnas.2501823122"


def _paragraph_contents(
    rows: list[tuple[int, CanonicalSection, int, str, int]],
    *,
    footers: list[str] | None = None,
) -> PaperContents:
    """Rows of (section_id, section type, paragraph_id, text, page), in text order."""

    sections = [PaperSection(0, "Root", 0, None, CanonicalSection.TITLE)]
    for section_id, section_type, *_ in rows:
        if all(section.section_id != section_id for section in sections):
            sections.append(PaperSection(section_id, section_type.value, 1, 0, section_type))
    sentences = [
        PaperSentence(
            text_id=index,
            text=text,
            section_id=section_id,
            paragraph_id=paragraph_id,
            page_number=page,
        )
        for index, (section_id, _type, paragraph_id, text, page) in enumerate(rows, start=1)
    ]
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={},
        detected_headers=[],
        detected_footers=list(footers or []),
    )


def _f1000_version_two(cue: str) -> PaperContents:
    """An F1000-family version 2: both version DOIs on page 1, the citation block on page 3."""

    return _paragraph_contents(
        [
            (
                1,
                CanonicalSection.TITLE,
                1,
                "First published: 08 Sep 2026, 6:335 https://doi.org/10.12345/openres.2386.1 v2",
                1,
            ),
            (
                1,
                CanonicalSection.TITLE,
                1,
                "Latest published: 28 Sep 2026, 6:335 https://doi.org/10.12345/openres.2386.2",
                1,
            ),
            (2, CanonicalSection.KEYWORDS, 2, f"{cue}: Doe J.", 3),
            (
                2,
                CanonicalSection.KEYWORDS,
                2,
                "A study of things [version 2; peer review: 1 approved]",
                3,
            ),
            (
                2,
                CanonicalSection.KEYWORDS,
                2,
                "Open Research 2026, 6:335 https://doi.org/10.12345/openres.2386.2",
                3,
            ),
            (
                2,
                CanonicalSection.KEYWORDS,
                2,
                "First published: 08 Sep 2026, 6:335 https://doi.org/10.12345/openres.2386.1",
                3,
            ),
        ]
    )


@pytest.mark.parametrize(
    ("tag", "second", "expected"),
    [
        ("[version 1; peer review: 1 approved]", "10.1234/demo.2", "10.1234/demo.1"),
        ("[version 2; referees: 1 approved]", "10.1234/demo.2", "10.1234/demo.2"),
        ("[version 3; peer review: awaiting review]", "10.1234/demo.2", None),
        ("[version 1; peer review: 1 approved]", "10.1234/different.2", None),
        ("[version 1; peer review: 1 approved]", "10.1234/demo.sequel", None),
        ("We used software version 2", "10.1234/demo.2", None),
    ],
)
def test_version_history_uses_the_printed_title_status_only_for_sibling_dois(tag, second, expected):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, tag, 1),
            (1, CanonicalSection.TITLE, 2, "First published: https://doi.org/10.1234/demo.1", 1),
            (1, CanonicalSection.TITLE, 2, "Latest published: https://doi.org/" + second, 1),
        ]
    )
    selection = select_doi_candidates(collect_doi_candidates(contents))
    if expected is None:
        assert selection.selected is None
    else:
        assert selection.selected.normalized == expected
        assert selection.selected.marker_kind == "printed_version"


@pytest.mark.parametrize(
    ("later", "expected", "marker"),
    [
        ("Publisher: https://doi.org/10.1234/demo.3", "10.1234/demo.3", "printed_version"),
        ("Publisher: https://doi.org/10.1234/demo.4", None, None),
        ("Publisher: https://doi.org/10.1234/other.3", None, None),
        ("How to cite this article: doi:10.1234/demo.4", "10.1234/demo.4", "explicit_doi"),
    ],
)
def test_version_history_requires_agreement_from_other_front_matter(later, expected, marker):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, "[version 3; peer review: 1 approved]", 1),
            (1, CanonicalSection.TITLE, 2, "First published: https://doi.org/10.1234/demo.3", 1),
            (1, CanonicalSection.TITLE, 2, "Latest published: https://doi.org/10.1234/demo.4", 1),
            (2, CanonicalSection.KEYWORDS, 3, later, 3),
        ]
    )
    selection = select_doi_candidates(collect_doi_candidates(contents))
    if expected is None:
        assert selection.selected is None
    else:
        assert selection.selected.normalized == expected
        assert selection.selected.marker_kind == marker
        assert selection.selected.page == (1 if marker == "printed_version" else 3)


def test_the_first_doi_after_a_how_to_cite_cue_names_the_paper():
    """Both version DOIs tie on page 1; the citation block names version 2 sentences later."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    candidates = collect_doi_candidates(_f1000_version_two("How to cite this article"))
    selection = select_doi_candidates(candidates)

    assert selection.selected is not None
    assert selection.selected.normalized == "10.12345/openres.2386.2"
    assert (selection.selected.page, selection.selected.marker_kind) == (3, "self_citation")
    assert selection.selected.selection_tier == 3
    assert selection.issues == ()
    # The block closes at its first DOI: the "First published" one after it stays tier 2.
    assert [c.selection_tier for c in candidates if c.normalized.endswith(".1")] == [2, 2]


def test_a_referee_report_citation_cue_promotes_nothing():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    selection = select_doi_candidates(
        collect_doi_candidates(_f1000_version_two("How to cite this report"))
    )

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert all(c.marker_kind != "self_citation" for c in selection.candidates)


def test_a_citation_cue_in_another_paragraph_promotes_nothing():
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, "How to cite this article: Doe J. A study.", 1),
            (1, CanonicalSection.TITLE, 2, "https://doi.org/10.1234/other.5", 1),
        ]
    )

    (candidate,) = collect_doi_candidates(contents)

    assert (candidate.marker_kind, candidate.selection_tier) == ("doi_url", 2)


def test_a_citation_line_names_the_paper_over_a_misread_footer_twin():
    """ "Citation: Journal (2019) …. https://doi.org/…" with OCR misreading the footer DOI."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (
                1,
                CanonicalSection.UNKNOWN,
                1,
                "Citation: World Neurosurg. (2019) 129:467-486. "
                "https://doi.org/10.1016/j.wneu.2019.01.166",
                1,
            ),
        ],
        footers=["https://doi.org/10.1016/4.wneu.2019.01.166"] * 3,
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1016/j.wneu.2019.01.166"
    assert selection.selected.marker_kind == "self_citation"


def test_a_cited_work_after_a_citation_cue_is_not_promoted():
    from bibr.extract.doi_identity import collect_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.METHODS, 1, "Please cite this article as follows.", 5),
            (
                1,
                CanonicalSection.METHODS,
                1,
                "Smith, J. (2019). A title. Journal, 1, 1-2. doi: 10.1037/xge0000123",
                5,
            ),
        ]
    )

    (candidate,) = collect_doi_candidates(contents)

    assert candidate.semantic_context == "cited_work"
    assert candidate.selection_tier == 1


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                (
                    2,
                    CanonicalSection.METHODS,
                    3,
                    "Models were fitted with brms (please cite as: Burkner, P. (2017). brms: "
                    "An R package. Journal of Statistical Software, 80(1), 1-28. "
                    "https://doi.org/10.18637/jss.v080.i01).",
                    5,
                )
            ],
            id="software-please-cite-as",
        ),
        pytest.param(
            [
                (
                    2,
                    CanonicalSection.METHODS,
                    3,
                    "If you use the task, please cite this paper as follows.",
                    6,
                ),
                (
                    2,
                    CanonicalSection.METHODS,
                    3,
                    "Jones A. The task. Behav Res Methods. 2018;50:1-9. "
                    "https://doi.org/10.3758/s13428-017-0001-1",
                    6,
                ),
            ],
            id="task-please-cite-this-paper",
        ),
        pytest.param(
            [
                (
                    3,
                    CanonicalSection.UNKNOWN,
                    9,
                    "Citation: Smith J. The companion protocol. Trials. 2018;19:1. "
                    "https://doi.org/10.1186/s13063-018-0001-1",
                    12,
                )
            ],
            id="back-matter-citation-line",
        ),
    ],
)
def test_a_weak_citation_cue_outside_the_front_matter_promotes_nothing(rows):
    """ "Please cite … as" or "Citation:" past page 2 names software or a companion paper."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    own = "10.1234/own.2020.1"
    contents = _paragraph_contents(
        [(1, CanonicalSection.TITLE, 1, f"https://doi.org/{own}", 1), *rows]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == own
    assert all(c.marker_kind != "self_citation" for c in selection.candidates)


def test_a_how_to_cite_block_on_the_last_page_still_names_the_paper():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, "https://doi.org/10.1234/linked.7", 1),
            (1, CanonicalSection.TITLE, 2, "https://doi.org/10.1234/own.8", 1),
            (
                5,
                CanonicalSection.UNKNOWN,
                9,
                "How to cite this article: Doe, J. (2026). A study. Journal, 1, 1-9. "
                "https://doi.org/10.1234/own.8",
                22,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert (selection.selected.normalized, selection.selected.page) == ("10.1234/own.8", 22)
    assert selection.selected.marker_kind == "self_citation"


@pytest.mark.parametrize(
    ("own_line", "linked_line", "selected"),
    [
        pytest.param(
            "DOI: 10.1234/own.2020.1",
            "This is a commentary on https://doi.org/10.1234/target.2019.9",
            "10.1234/own.2020.1",
            id="labelled-own-doi",
        ),
        pytest.param(
            "https://doi.org/10.1234/own.2020.1",
            "Commentary on: https://doi.org/10.1234/target.2019.9",
            None,
            id="own-doi-as-url",
        ),
        pytest.param(
            "https://doi.org/10.1234/own.2020.1",
            "See Comment page 12 https://doi.org/10.1234/target.2019.9",
            None,
            id="see-comment",
        ),
        pytest.param(
            "https://doi.org/10.1234/own.2020.1",
            "Linked: https://doi.org/10.1234/target.2019.9",
            None,
            id="linked-label",
        ),
    ],
)
def test_a_citation_block_ends_at_a_sentence_naming_another_work(own_line, linked_line, selected):
    """A reply's citation block prints no DOI; the next sentence names the target's."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, own_line, 1),
            (
                1,
                CanonicalSection.TITLE,
                2,
                "How to cite this article: Doe J. A reply. J Things 2020;1:1-2.",
                1,
            ),
            (1, CanonicalSection.TITLE, 2, linked_line, 1),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert (selection.selected.normalized if selection.selected else None) == selected
    assert all(c.marker_kind != "self_citation" for c in selection.candidates)


def test_a_related_inside_the_cited_title_does_not_end_the_citation_block():
    from bibr.extract.doi_identity import collect_doi_candidates

    rows = [
        (1, CanonicalSection.UNKNOWN, 1, "How to cite this article: Doe J.", 1),
        (1, CanonicalSection.UNKNOWN, 1, "Health-related quality of life in adults.", 1),
        (1, CanonicalSection.UNKNOWN, 1, "J Things 2020 https://doi.org/10.1234/x.9", 1),
    ]

    (candidate,) = collect_doi_candidates(_paragraph_contents(rows))

    assert candidate.marker_kind == "self_citation"


@pytest.mark.parametrize(("title_sentences", "promoted"), [(2, True), (3, False)])
def test_a_citation_block_runs_three_sentences_past_its_cue(title_sentences, promoted):
    from bibr.extract.doi_identity import collect_doi_candidates

    rows = [(1, CanonicalSection.UNKNOWN, 1, "Citation: Doe JH. 2018.", 1)]
    rows += [
        (1, CanonicalSection.UNKNOWN, 1, f"Part {index} of a title with full stops.", 1)
        for index in range(title_sentences)
    ]
    rows.append((1, CanonicalSection.UNKNOWN, 1, "PeerJ 6:e1234 https://doi.org/10.1234/x.9", 1))

    (candidate,) = collect_doi_candidates(_paragraph_contents(rows))

    assert (candidate.marker_kind == "self_citation") is promoted


def test_a_doi_both_the_body_and_the_running_footer_print_breaks_the_tie():
    """A first page printing the article DOI beside a linked Comment's DOI."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    own = "10.1016/S0140-6736(26)90001-1"
    contents = _paragraph_contents(
        [
            (
                1,
                CanonicalSection.INTRODUCTION,
                1,
                f"Published Online September 25, 2026 https://doi.org/{own}",
                1,
            ),
            (1, CanonicalSection.INTRODUCTION, 2, "See Online/Comment", 1),
            (
                1,
                CanonicalSection.INTRODUCTION,
                2,
                "https://doi.org/10.1016/S0140-6736(26)90002-3",
                1,
            ),
        ],
        footers=[f"www.example.com Vol 408 October 2026 https://doi.org/{own}"] * 4,
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == own.casefold()
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]
    assert selection.issues[0].message.endswith(
        f"resolved by source provenance to {own.casefold()}"
    )


def test_a_running_footer_misreading_the_doi_still_corroborates_it():
    """The footer repeats the DOI with "S0140" read as "50140"; one page prints it right."""

    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    own = "10.1016/S0140-6736(26)90001-1"
    contents = _paragraph_contents(
        [
            (1, CanonicalSection.INTRODUCTION, 1, f"Published Online https://doi.org/{own}", 1),
            (
                1,
                CanonicalSection.INTRODUCTION,
                2,
                "See Comment https://doi.org/10.1016/S0140-6736(26)90002-3",
                1,
            ),
        ],
        footers=["www.example.com Vol 408 https://doi.org/10.1016/50140-6736(26)90001-1"] * 4
        + [f"www.example.com Vol 408 https://doi.org/{own}"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == own.casefold()


def test_a_footer_printed_once_does_not_corroborate_a_linked_doi():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (
                1,
                CanonicalSection.INTRODUCTION,
                1,
                "Published Online https://doi.org/10.1234/own.1",
                1,
            ),
            (
                1,
                CanonicalSection.INTRODUCTION,
                2,
                "See Comment https://doi.org/10.1234/linked.2",
                1,
            ),
        ],
        footers=["See Comment page 12 https://doi.org/10.1234/linked.2"],
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


def test_a_tie_both_dois_of_which_are_corroborated_still_abstains():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, "https://doi.org/10.1234/one", 1),
            (1, CanonicalSection.TITLE, 2, "https://doi.org/10.1234/two", 1),
        ],
        footers=["https://doi.org/10.1234/one", "https://doi.org/10.1234/two"] * 2,
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is None
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]


# --- the DOI printed directly above the citation block ----------------------
#
# Some journals print the article's DOI once: after the reference list, on a
# line of its own above "Cite this article as: ...". The block prints no DOI
# after its cue, and the line sits in the reference list's section.

_LAST_REFERENCE = "17. Doe J, Roe R: A trial of things. J Example Stud 2011, 4:88."
_OWN_CITATION = "Doe et al.: A study of things. Journal of Examples 2012 7:15."


def _after_the_list(*rows: tuple[int, str]) -> PaperContents:
    """A reference on page 6, then rows of (paragraph_id, text), all in the list's section."""
    return _paragraph_contents(
        [
            (9, CanonicalSection.REFERENCES, 30, _LAST_REFERENCE, 6),
            *((9, CanonicalSection.REFERENCES, paragraph, text, 6) for paragraph, text in rows),
        ]
    )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                (31, "doi:10.1234/2222-3333-7-15"),
                (32, "Cite this article as:"),
                (32, _OWN_CITATION),
            ],
            id="doi-line-then-cue-line",
        ),
        pytest.param(
            [(31, "doi:10.1234/2222-3333-7-15 Cite this article as: " + _OWN_CITATION)],
            id="one-sentence",
        ),
        pytest.param(
            [
                (31, "DOI: 10.1234/2222-3333-7-15."),
                (31, "How to cite this article: " + _OWN_CITATION),
            ],
            id="how-to-cite",
        ),
    ],
)
def test_a_labelled_doi_directly_above_the_citation_block_names_the_paper(rows):
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    selection = select_doi_candidates(collect_doi_candidates(_after_the_list(*rows)))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/2222-3333-7-15"
    assert selection.selected.marker_kind == "self_citation"
    assert selection.selected.selection_tier == 3
    assert selection.issues == ()


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                (31, "doi:10.9999/cited.1"),
                (32, "Cite this article as: Doe et al.: A study. Journal of Examples 2010."),
                (32, "doi:10.1234/own.5"),
            ],
            id="the-block-prints-its-own-doi",
        ),
        pytest.param(
            [
                (31, "https://doi.org/10.9999/cited.1"),
                (32, "Cite this article as:"),
                (32, _OWN_CITATION),
            ],
            id="no-doi-label",
        ),
        pytest.param(
            [
                (31, "18. Roe R. A cited study. J Example Stud 2019;12:34-9. doi:10.9999/cited.1"),
                (32, "How to cite this article: " + _OWN_CITATION),
            ],
            id="the-doi-ends-a-reference-entry",
        ),
        pytest.param(
            [
                (31, "doi:10.9999/cited.1"),
                (32, "Publisher's note: the journal stays neutral."),
                (33, "Cite this article as: " + _OWN_CITATION),
            ],
            id="another-sentence-between",
        ),
        pytest.param(
            [(31, "doi:10.9999/cited.1"), (32, "Citation: " + _OWN_CITATION)],
            id="weak-cue",
        ),
        pytest.param(
            [(31, "doi:10.9999/cited.1"), (32, "How to cite this report: " + _OWN_CITATION)],
            id="a-referee-report",
        ),
        pytest.param(
            [(31, "Figure DOI: 10.9999/cited.1"), (32, "Cite this article as: " + _OWN_CITATION)],
            id="a-component-label",
        ),
    ],
)
def test_a_reference_doi_above_a_citation_block_stays_a_reference(rows):
    from bibr.extract.doi_identity import collect_doi_candidates

    candidates = collect_doi_candidates(_after_the_list(*rows))

    cited = next(c for c in candidates if c.normalized == "10.9999/cited.1")
    assert cited.rejection_reason is not None
    assert cited.selection_tier == 0


def test_the_doi_of_the_block_wins_over_the_one_above_its_cue():
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (9, CanonicalSection.REFERENCES, 30, _LAST_REFERENCE, 6),
            (9, CanonicalSection.REFERENCES, 30, "doi:10.9999/cited.1", 6),
            (
                10,
                CanonicalSection.UNKNOWN,
                31,
                "How to cite this article: Doe et al. A study. Journal of Examples 2010. "
                "https://doi.org/10.1234/own.5",
                6,
            ),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.5"


def test_a_front_page_doi_outranks_one_above_a_last_page_citation_block():
    """If the rule is ever wrong, the DOI the first page labels still names the paper."""
    from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates

    contents = _paragraph_contents(
        [
            (1, CanonicalSection.TITLE, 1, "DOI: 10.1234/own.1", 1),
            (9, CanonicalSection.REFERENCES, 30, _LAST_REFERENCE, 6),
            (9, CanonicalSection.REFERENCES, 31, "doi:10.9999/cited.1", 6),
            (9, CanonicalSection.REFERENCES, 32, "Cite this article as: " + _OWN_CITATION, 6),
        ]
    )

    selection = select_doi_candidates(collect_doi_candidates(contents))

    assert selection.selected is not None
    assert selection.selected.normalized == "10.1234/own.1"
    assert [issue.code for issue in selection.issues] == ["VAL_DOI_AMBIGUOUS"]

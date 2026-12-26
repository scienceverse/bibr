"""Standard mode's tagger answer in place of an abstention. Every title and name is invented."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from bibr.config import GlobalSettings
from bibr.extract.front_matter import collect_front_matter_candidates, resolve_front_matter
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSentence
from bibr.pipeline.identity import ExpectedIdentity
from bibr.run_mode import standard_settings

from .test_front_matter_record_agreement import _contents, _row, _two_abstracts
from .test_front_matter_record_agreement import _section as _titled_section
from .test_front_matter_section_reading import _contents as _section_contents
from .test_front_matter_section_reading import _root, _section

FIRST_TITLE = "Loneliness Among Older Immigrants in Urban Neighbourhoods"
SECOND_TITLE = "Social Technology Use and Loneliness During the Pandemic"
MASTHEAD = "JOURNAL OF INVENTED STUDIES"


def _standard():
    return standard_settings(GlobalSettings())


def _tagged(
    contents: PaperContents, title: str | None = FIRST_TITLE, authors: tuple[str, ...] = ("Lin",)
) -> PaperContents:
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(title=title),
        byline=SimpleNamespace(authors=[SimpleNamespace(family=family) for family in authors]),
    )
    return contents


def test_standard_mode_reads_the_record_the_tagger_answered_from():
    contents = _tagged(_two_abstracts(None))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selection_method == "tagger_record"
    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_record:front-matter-block-1" in resolution.reason_flags
    assert "multiple_plausible_blocks" not in resolution.reason_flags
    assert issues == ()


def test_standard_mode_selects_the_block_printing_the_tagger_title():
    # A rubric set as a layout title ahead of the article's own title page.
    contents = _contents(
        [
            _row(1, "Reviews of Regional Practice", y=60.0, label="doc_title"),
            _row(2, "Notes on the year in review for this journal.", y=100.0, label="abstract"),
            _row(3, SECOND_TITLE, y=300.0, label="doc_title"),
            _row(4, "Mei Lin, Jordan Smith", y=340.0),
            _row(5, "We surveyed adults about social technology use.", y=380.0, label="abstract"),
        ]
    )
    _tagged(contents, title=SECOND_TITLE)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selection_method == "tagger_record"
    assert resolution.selected_block_id == "front-matter-block-2"
    assert issues == ()


def test_two_blocks_with_bylines_keep_abstaining_in_standard_mode():
    contents = _tagged(_two_abstracts("Ana Reader, Bo Writer"))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "several_bylines" in resolution.reason_flags
    assert "multiple_plausible_blocks" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


CASES = (
    "G 2/08 Dosage regime/INVENTED RESPIRATORY [2010] OJ EPO 456",
    "Sample, In re 858 F 2d 731 (Fed Cir 1988)",
)


def _word_file(
    late: tuple[str, ...] = CASES,
    *,
    late_abstract: str | None = None,
    body_source: str = "exact_alias",
    asked: bool = True,
) -> PaperContents:
    """A Word file has no pages: a title page, a body, then *late* under a heading of its own."""
    sections = [
        _section(1, FIRST_TITLE, CanonicalSection.TITLE, source="title", score=1.0),
        _section(2, "Abstract", CanonicalSection.ABSTRACT, source="exact_alias", score=1.0),
        _section(3, "Introduction", CanonicalSection.INTRODUCTION, source=body_source, score=0.9),
        _section(4, "Further material"),
        _section(5, "Abstract", CanonicalSection.ABSTRACT, source="exact_alias", score=1.0),
    ]
    rows = [
        (1, "Mei Lin, Jordan Smith"),
        (2, "We interviewed older immigrants about loneliness."),
        (3, "Loneliness is common in later life."),
        *((4, text) for text in late),
        *([(5, late_abstract)] if late_abstract else []),
    ]
    contents = _section_contents(
        [_root(), *(replace(section, provenance=[]) for section in sections)],
        [
            PaperSentence(text_id=n, text=text, section_id=section_id, paragraph_id=n)
            for n, (section_id, text) in enumerate(rows, start=1)
        ],
        title=FIRST_TITLE,
    )
    contents.front_tagger_asked = asked
    return _tagged(contents)


def test_a_list_after_the_body_of_a_word_file_is_no_second_title_page():
    resolution, issues = resolve_front_matter(
        _word_file(), target_required=True, settings=_standard()
    )

    assert resolution.selected_block_id == "front-matter-block-1"
    assert resolution.selection_method == "unique_block"
    assert issues == ()


@pytest.mark.parametrize(
    "contents",
    [
        _word_file(
            (SECOND_TITLE.upper(), "Ana Reader, Bo Writer"),
            late_abstract="We surveyed adults about social technology use.",
        ),
        _word_file(body_source="model"),
        _word_file(asked=False),
    ],
    ids=["the next paper of a volume", "no heading names the body", "the tagger was not asked"],
)
def test_other_late_blocks_of_a_word_file_keep_abstaining(contents):
    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "several_bylines" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_disclosure_cover_requires_one_title_one_doi_and_one_complete_printed_byline():
    from bibr.extract.front_matter import (
        _select_tagger_record,
        collect_front_matter_candidates,
        group_front_matter_blocks,
    )

    contents = _tagged(
        _contents(
            [
                _row(1, "Published in final form. doi:10.1234/own", y=10.0),
                _row(2, "Bill Poole, Mira Moss", y=60.0),
                _row(
                    3,
                    f"Disclosures of competing interest {FIRST_TITLE} readers@example.org",
                    y=100.0,
                ),
                _row(4, FIRST_TITLE, y=10.0, label="doc_title", page=2),
                _row(5, "Ana Ruiz, Zoe Lin", y=10.0, page=3),
                _row(6, "Abstract", y=60.0, label="abstract", page=3),
            ]
        ),
        authors=("Lin", "Ruiz"),
    )
    candidates = tuple(
        replace(row, roles=frozenset({"title", "affiliation", "byline"}))
        if row.raw_text.startswith("Disclosures")
        else row
        for row in collect_front_matter_candidates(contents)
    )
    blocks = group_front_matter_blocks(candidates)

    def select(index=None, text=""):
        by_id = {
            row.candidate_id: replace(row, raw_text=text) if i == index else row
            for i, row in enumerate(candidates)
        }
        return _select_tagger_record(blocks, by_id, contents=contents, settings=_standard())

    abstain = (None, ("several_bylines",))
    assert select() == abstain
    contents.front_tagger_result.disclosure_cover = True
    assert select() == (blocks[1], ("tagger_record:front-matter-block-2", "disclosure_cover"))
    assert select(0, "doi:10.1234/own doi:10.1234/another") == abstain
    assert select(2, f"Disclosures for {SECOND_TITLE} readers@example.org") == abstain
    assert select(4, "Mira Moss, Zoe Lin") == abstain


def test_a_title_beside_another_blocks_byline_keeps_abstaining():
    # The tagger missed the first paper's title and read the second's: the one
    # byline and the first abstract belong to the first paper.
    contents = _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="paragraph_title"),
            _row(2, "Mei Lin, Jordan Smith", y=100.0),
            _row(3, "We interviewed older immigrants about loneliness.", y=140.0, label="abstract"),
            _row(4, SECOND_TITLE, y=300.0, label="doc_title"),
            _row(5, "We surveyed adults about social technology use.", y=340.0, label="abstract"),
        ]
    )
    _tagged(contents, title=SECOND_TITLE, authors=("Lin", "Smith"))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_title_outside_byline:front-matter-block-2" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


PT_TITLE = "Solidão entre os imigrantes idosos nos bairros da cidade"


def _translated_presentation(abstract: str) -> PaperContents:
    # An English record on page 1, its Portuguese title and abstract on page 2.
    return _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="paragraph_title"),
            _row(2, "Mei Lin, Jordan Smith", y=100.0),
            _row(3, abstract, y=140.0, label="abstract"),
            _row(4, PT_TITLE, y=60.0, label="doc_title", page=2),
            _row(
                5,
                "Entrevistamos os imigrantes idosos sobre a solidão nas cidades.",
                y=100.0,
                label="abstract",
                page=2,
            ),
        ]
    )


def test_a_translated_title_beside_the_byline_reads_the_bylined_record():
    contents = _tagged(
        _translated_presentation(
            "We interviewed the older immigrants of the city about their loneliness and "
            "the support of their families."
        ),
        title=PT_TITLE,
        authors=("Lin", "Smith"),
    )

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_title_translated:front-matter-block-2" in resolution.reason_flags
    assert issues == ()


def _translation_with_a_heading(heading: str) -> PaperContents:
    # The translated title and abstract, then the paper's dates under a heading.
    contents = _translated_presentation("We interviewed older immigrants about loneliness.")
    contents.sections.append(_titled_section(1, heading, bbox=(60.0, 200.0, 460.0, 215.0), page=2))
    contents.sentences.append(
        _row(6, "Received 4 May 2020 Accepted 9 June 2020", y=220.0, section_id=1, page=2)
    )
    return _tagged(contents, authors=("Lin", "Smith"))


def test_an_article_history_label_is_no_second_byline():
    contents = _translation_with_a_heading("ARTICLE HISTORY")

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "several_bylines" not in resolution.reason_flags
    assert issues == ()


def test_a_name_where_the_label_stands_is_a_second_byline():
    contents = _translation_with_a_heading("ARTHUR HOLLOWAY")

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "several_bylines" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


@pytest.mark.parametrize(
    "address",
    [
        "1Department of Psychology, Example University",
        "2 School of Social Sciences and Technology, Sample University",
        "1 Max Muster Institute for Research on Ageing, Sampletown",
        "1Example University, Sampletown",
    ],
)
def test_an_address_as_large_as_the_title_starts_no_second_record(address):
    # The title page of a manuscript: layout calls the numbered address a title,
    # and a person is named in a heading below it.
    contents = _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="doc_title"),
            _row(2, "Mei Lin1 and Jordan Smith2", y=100.0),
            _row(3, address, y=140.0, label="doc_title"),
            _row(4, "Correspondence should be addressed to Mei Lin.", y=240.0, section_id=1),
            _row(5, "We interviewed older immigrants.", y=60.0, label="abstract", page=2),
        ],
        sections=[
            _titled_section(0, "Root"),
            _titled_section(1, "Jordan Smith", bbox=(60.0, 200.0, 460.0, 215.0)),
        ],
    )
    _tagged(contents, authors=("Lin", "Smith"))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert resolution.selection_method == "unique_block"
    assert "several_bylines" not in resolution.reason_flags
    assert issues == ()


@pytest.mark.parametrize(
    "note",
    [
        "This manuscript is a preprint and is currently under review.",
        "This is a preprint which has not yet been peer-reviewed",
        "THIS PREPRINT HAS BEEN SUBMITTED FOR PEER REVIEW",
        "This draft is under review. Please do not cite it.",
        "This article is not the copy of record.",
        "Word count: 5297 (excluding abstract, tables and references)",
        "Word Count (main text): 4,100",
        "Title page and declarations",
        "©Example Society, 2026. This paper is not the copy of record.",
    ],
)
def test_a_note_as_large_as_the_title_starts_no_second_record(note):
    # Layout calls the note a title, and a person is named in a heading below it.
    contents = _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="doc_title"),
            _row(2, "Mei Lin1 and Jordan Smith2", y=100.0),
            _row(3, note, y=140.0, label="doc_title"),
            _row(4, "Correspondence should be addressed to Mei Lin.", y=240.0, section_id=1),
            _row(5, "We interviewed older immigrants.", y=60.0, label="abstract", page=2),
        ],
        sections=[
            _titled_section(0, "Root"),
            _titled_section(1, "Jordan Smith", bbox=(60.0, 200.0, 460.0, 215.0)),
        ],
    )
    _tagged(contents, authors=("Lin", "Smith"))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "several_bylines" not in resolution.reason_flags
    assert issues == ()


def test_a_title_below_a_copyright_line_still_starts_a_second_record():
    contents = _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="doc_title"),
            _row(2, "Mei Lin1 and Jordan Smith2", y=100.0),
            _row(3, "© 2026 The Authors\nHerons and Winter", y=140.0, label="doc_title"),
            _row(4, "Ada Moss, Omar Till", y=180.0),
        ]
    )

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_an_author_note_is_no_name():
    contents = _translation_with_a_heading("AUTHOR NOTE")

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "several_bylines" not in resolution.reason_flags
    assert issues == ()


@pytest.mark.parametrize(
    "title",
    [
        "12 Weeks of School Meals at Sample University",
        "5 University Hospitals in Transition: A Case Study",
        "Word Counts and Reading Time in School Books",
        "This Paper Is Too Long: How Editors Judge Manuscripts",
        "Peer Review in the Age of Preprints",
        "The Title Page and Its Readers",
        "Copyright and the School Library",
        "This Is a Preprint: How Fast Papers Spread",
        "21 Hospital Wards and One Infection Control Team",
    ],
)
def test_a_title_that_opens_with_a_number_stays_a_title(title):
    contents = _contents(
        [_row(1, title, y=60.0, label="doc_title"), _row(2, "Mei Lin, Jordan Smith", y=100.0)]
    )

    assert "title" in collect_front_matter_candidates(contents)[0].roles


def test_a_translated_title_printed_before_the_record_keeps_abstaining():
    # A title ahead of the one byline is the article before's, whatever its language.
    contents = _tagged(
        _contents(
            [
                _row(1, PT_TITLE, y=60.0, label="doc_title"),
                _row(
                    2,
                    "Entrevistamos os imigrantes idosos sobre a solidão nas cidades.",
                    y=100.0,
                    label="abstract",
                ),
                _row(3, FIRST_TITLE, y=60.0, label="paragraph_title", page=2),
                _row(4, "Mei Lin, Jordan Smith", y=100.0, page=2),
                _row(
                    5,
                    "We interviewed the older immigrants of the city about their loneliness.",
                    y=140.0,
                    label="abstract",
                    page=2,
                ),
            ]
        ),
        title=PT_TITLE,
        authors=("Lin", "Smith"),
    )

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_title_outside_byline:front-matter-block-1" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_tagged_authors_the_record_does_not_print_keep_abstaining():
    # The tagger took in a second byline that no block shows as one.
    contents = _tagged(_two_abstracts(None), authors=("Lin", "Smith", "Reader", "Writer"))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_authors_outside_record:front-matter-block-1" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_a_title_from_a_block_that_is_no_record_keeps_abstaining():
    # The end of the article before, its summary headed by its own title, ahead
    # of the page's article: neither block prints a byline or a layout title.
    contents = _contents(
        [
            _row(1, FIRST_TITLE, y=60.0, label="paragraph_title"),
            _row(2, "We interviewed older immigrants about loneliness.", y=100.0, label="abstract"),
            _row(3, SECOND_TITLE, y=300.0, label="paragraph_title"),
            _row(4, "We surveyed adults about social technology use.", y=340.0, label="abstract"),
        ]
    )
    _tagged(contents)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_title_outside_record:front-matter-block-1" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_a_tagger_answer_missing_a_title_or_an_author_keeps_abstaining():
    for title, authors in ((None, ("Lin",)), (FIRST_TITLE, ())):
        contents = _tagged(_two_abstracts(None), title=title, authors=authors)

        resolution, issues = resolve_front_matter(
            contents, target_required=True, settings=_standard()
        )

        assert resolution.selected_block_id is None
        assert "tagger_record_incomplete" in resolution.reason_flags
        assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_no_tagger_answer_keeps_abstaining():
    resolution, issues = resolve_front_matter(
        _two_abstracts(None), target_required=True, settings=_standard()
    )

    assert resolution.selected_block_id is None
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_a_tagger_title_no_block_prints_keeps_abstaining():
    contents = _tagged(_two_abstracts(None), title=MASTHEAD)

    resolution, _ = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_title_outside_blocks" in resolution.reason_flags


def test_the_llm_route_keeps_abstaining_with_a_tagger_answer():
    contents = _tagged(_two_abstracts(None))

    resolution, issues = resolve_front_matter(
        contents, target_required=True, settings=GlobalSettings()
    )

    assert resolution.selected_block_id is None
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_a_supplied_expected_identity_is_never_overridden():
    contents = _tagged(_two_abstracts(None))
    expected = ExpectedIdentity(queue_record_id="other", expected_title="A Different Paper")

    resolution, issues = resolve_front_matter(
        contents, expected_identity=expected, settings=_standard()
    )

    assert resolution.selected_block_id is None
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_an_error_in_the_fallback_abstains_as_before(monkeypatch):
    import bibr.extract.front_matter as front_matter

    def boom(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(front_matter, "_select_tagger_record", boom)

    resolution, issues = resolve_front_matter(
        _tagged(_two_abstracts(None)), target_required=True, settings=_standard()
    )

    assert resolution.selected_block_id is None
    assert "tagger_record_error" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


def test_standard_mode_reunites_v4_heading_split_byline_block():
    """When PP-DocLayoutV4 labels a single-author byline as a heading below the
    title, standard mode reunites the title block with its byline/abstract block
    instead of abstaining with VAL_METADATA_MULTI_ITEM."""
    from types import SimpleNamespace

    contents = _contents(
        [
            _row(
                1,
                "Psychological Drivers of Individual Differences in Risk Perception",
                y=60.0,
                label="doc_title",
                section_id=1,
            ),
            _row(
                2,
                "Psychological Science 2021, Vol. 32(10) doi:10.1177/0956797621998312",
                y=95.0,
                section_id=1,
            ),
            _row(3, "Renato Frey", y=140.0, label="doc_title", section_id=2),
            _row(
                4,
                "Department of Psychology, University of Basel, Switzerland",
                y=170.0,
                section_id=2,
            ),
            _row(
                5,
                "Abstract. What drives perceptions of novel risks and how malleable are they?",
                y=210.0,
                label="abstract",
                section_id=3,
            ),
        ]
    )
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(
            title="Psychological Drivers of Individual Differences in Risk Perception"
        ),
        byline=SimpleNamespace(authors=[SimpleNamespace(given="Renato", family="Frey")]),
    )

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert issues == ()
    assert resolution.selection_method == "tagger_record"
    assert resolution.selected_block_id == "front-matter-block-1"
    assert {1, 2, 3, 4, 5} <= resolution.allowed_text_ids

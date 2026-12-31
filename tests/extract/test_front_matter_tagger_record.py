"""Standard mode's tagger answer in place of an abstention. Every title and name is invented."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from bibr.config import GlobalSettings
from bibr.extract.front_matter import (
    collect_front_matter_candidates,
    resolve_front_matter,
    title_in_body_language,
)
from bibr.paper_contents import CanonicalSection, PaperContents, PaperSentence, RegionSummary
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


def test_two_titles_in_one_box_need_a_line_break_and_an_independent_language():
    en = "The quality of water in the lakes of Europe"
    it = "Uno studio sulla qualità delle acque dei laghi italiani"
    title = f"{en} {it}"
    intro = (
        "Lo studio delle acque dei laghi è un tema importante per la ricerca in Italia. "
        "I metodi utilizzati per la valutazione della qualità delle acque sono numerosi. "
        "Nella prima parte di questo lavoro si presenta una sintesi dei metodi più utilizzati."
    )
    section = _titled_section(1, "Introduzione", section_type=CanonicalSection.INTRODUCTION)
    contents = _contents([_row(1, intro, y=210, section_id=1)], sections=[section])
    region = RegionSummary(0, 0, "doc_title", None, content=title)
    contents.region_summaries = [region]
    assert title_in_body_language(title, contents) is None
    region.content = f"{en}\n{it}"
    assert title_in_body_language(title, contents) == it
    assert title_in_body_language(en, contents) is None
    section.section_type = CanonicalSection.ABSTRACT
    assert title_in_body_language(title, contents) is None


@pytest.mark.parametrize("second_key", ["††", "‡"])
def test_parallel_script_bylines_must_repeat_the_affiliation_pattern(second_key):
    title = "文章の長さと読みやすさの関係"
    contents = _contents(
        [
            _row(1, title, y=60, label="doc_title"),
            _row(2, "山下　花子†・田中　太郎††", y=105),
            _row(3, "文章の読みやすさと長さについて実験を行った。", y=140, label="abstract"),
            _row(
                4, "The Relationship Between Text Length and Readability", y=320, label="doc_title"
            ),
            _row(5, f"Hana Yamashita† and Taro Tanaka{second_key}", y=360),
            _row(
                6,
                "We studied the influence of sentence length on readability.",
                y=410,
                label="abstract",
            ),
        ]
    )
    _tagged(contents, title=title, authors=("山下", "田中"))
    resolution, _ = resolve_front_matter(contents, target_required=True, settings=_standard())
    if second_key == "††":
        assert resolution.selected_block_id == "front-matter-block-1"
        assert "parallel_keyed_bylines" in resolution.reason_flags
    else:
        assert resolution.selected_block_id is None


def test_standard_mode_reads_the_record_the_tagger_answered_from():
    contents = _tagged(_two_abstracts(None))

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selection_method == "tagger_record"
    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_record:front-matter-block-1" in resolution.reason_flags
    assert "multiple_plausible_blocks" not in resolution.reason_flags
    assert issues == ()


@pytest.mark.parametrize("mode", ["first", "primary"])
def test_an_llm_run_that_asks_the_tagger_reads_its_record(mode):
    """The title and authors are the tagger's then too, or the LLM reads the block that
    prints them. Without the rule ``--xl`` refused title pages in two languages."""
    settings = GlobalSettings()
    settings.ml.front_tagger_mode = mode
    contents = _two_languages(EN_BYLINE)
    _tagged_in_full(contents, ZH_TITLE, *ZH_NAMES)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=settings)

    assert resolution.selection_method == "tagger_record"
    assert resolution.selected_block_id == "front-matter-block-1"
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


def test_an_llm_run_without_the_tagger_keeps_abstaining():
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


ZH_TITLE = "城市社区老年移民孤独感的影响因素研究"
ZH_ABSTRACT = (
    "目的 了解城市社区老年移民的孤独感及其影响因素。方法 对三个社区的四百名老年人进行访谈。"
)
EN_ABSTRACT = "We interviewed the older immigrants of the city about their loneliness and families."


def _two_languages(*english, page: int = 1) -> PaperContents:
    # The Chinese title page, and below it the same again in English.
    rows = [
        _row(1, ZH_TITLE, y=60.0, label="doc_title"),
        _row(2, "赵敏1，钱小雨2，欧阳明2，孙一凡1，李静2", y=100.0),
        _row(3, ZH_ABSTRACT, y=140.0, label="abstract"),
        _row(4, FIRST_TITLE, y=300.0, label="doc_title", page=page),
    ]
    rows += [_row(5 + k, text, y=340.0 + 40 * k, page=page) for k, text in enumerate(english)]
    rows.append(_row(9, EN_ABSTRACT, y=600.0, label="abstract", page=page))
    return _contents(rows)


def _tagged_in_full(contents: PaperContents, title: str, *names: tuple[str, str]) -> PaperContents:
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(title=title),
        byline=SimpleNamespace(
            authors=[SimpleNamespace(given=given, family=family) for given, family in names]
        ),
    )
    return contents


ZH_NAMES = (("敏", "赵"), ("小雨", "钱"), ("明", "欧阳"), ("一凡", "孙"), ("静", "李"))
EN_BYLINE = "ZHAO Min1, QIAN Xiaoyu2, OUYANG Ming2, SUN Yifan1, LI Jing2"


def test_the_chinese_title_page_above_its_english_version():
    contents = _two_languages(EN_BYLINE)
    _tagged_in_full(contents, ZH_TITLE, *ZH_NAMES)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_byline_whole" in resolution.reason_flags
    assert issues == ()


def test_the_two_versions_in_a_word_file_which_has_no_pages():
    contents = _two_languages(EN_BYLINE)
    for sentence in contents.sentences:
        sentence.page_number, sentence.provenance = None, []
    _tagged_in_full(contents, ZH_TITLE, *ZH_NAMES)

    resolution, _issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_record_error" not in resolution.reason_flags


@pytest.mark.parametrize(
    ("english", "page", "names"),
    [
        # Two authors against five, or a page further on: another paper.
        ("Mei Lin1, Jordan Smith2", 1, ZH_NAMES),
        (EN_BYLINE, 3, ZH_NAMES),
        # The tagger read a name that the page does not print, or half a name.
        (EN_BYLINE, 1, (*ZH_NAMES, ("宁", "吴"))),
        (EN_BYLINE, 1, (*ZH_NAMES[1:], ("", "赵敏"))),
    ],
)
def test_another_paper_below_a_chinese_title_page(english, page, names):
    contents = _tagged_in_full(_two_languages(english, page=page), ZH_TITLE, *names)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


@pytest.mark.parametrize(("page", "chosen"), [(3, True), (2, False)])
def test_a_notice_behind_the_translated_abstract_names_nobody(page, chosen):
    # The names of a second paper stand on the page of its title.
    contents = _contents(
        [
            _row(1, DE_TITLE, y=60.0, label="doc_title"),
            _row(2, "Mei Lin1, Jordan Smith2", y=100.0),
            _row(3, DE_ABSTRACT, y=140.0, label="abstract"),
            _row(4, FIRST_TITLE, y=60.0, label="doc_title", page=2),
            _row(5, EN_ABSTRACT, y=100.0, label="abstract", page=2),
            _row(6, "Arthur Holloway, Emil Sample", y=400.0, page=page),
        ]
    )
    _tagged_in_full(contents, DE_TITLE, ("Mei", "Lin"), ("Jordan", "Smith"))

    resolution, _issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert (resolution.selected_block_id == "front-matter-block-1") is chosen


SOCIETY = "江城市老年医学会"


@pytest.mark.parametrize("read", [ZH_TITLE, FIRST_TITLE])
def test_a_guideline_that_names_nobody_in_two_languages(read):
    contents = _two_languages("Society of Geriatric Medicine in River City")
    contents.sentences[1].text = SOCIETY
    _tagged_in_full(contents, read)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    block = "front-matter-block-1" if read == ZH_TITLE else "front-matter-block-2"
    assert resolution.selected_block_id == block
    assert "tagger_names_nobody" in resolution.reason_flags
    assert issues == ()


@pytest.mark.parametrize("case", ["other pages", "names", "same language", "a third title"])
def test_two_papers_that_name_nobody(case):
    below = EN_BYLINE if case == "names" else "Society"
    contents = _two_languages(below, page=3 if case == "other pages" else 1)
    contents.sentences[1].text = SOCIETY
    if case == "same language":
        contents.sentences[3].text = "农村老年人睡眠质量的影响因素研究"
        contents.sentences[
            5
        ].text = "目的 了解农村老年人的睡眠质量。方法 对三个村的二百名老年人进行访谈。"
    if case == "a third title":
        contents.sentences.append(_row(20, SECOND_TITLE, y=700.0, label="doc_title"))
    _tagged_in_full(contents, ZH_TITLE)

    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "tagger_record_incomplete" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]


DE_TITLE = "Einsamkeit unter älteren Zugewanderten in städtischen Vierteln"
DE_ABSTRACT = (
    "Wir befragten die älteren Zugewanderten der Stadt zu ihrer Einsamkeit und ihren Familien."
)
DE_PROSE = (
    "Die Befragten lebten seit mehr als zwanzig Jahren in der Stadt, und die meisten von ihnen "
    "gaben an, dass sie ihre Nachbarn kaum kannten und nur selten Besuch von ihren Kindern hatten."
)


@pytest.mark.parametrize(
    ("heading", "chosen"),
    [
        # German nouns are printed in capitals, as names are.
        ("Klinische Präsentation", True),
        ("Arthur Holloway", False),
    ],
)
def test_a_german_heading_over_running_text_is_no_byline(heading, chosen):
    prose = chosen and DE_PROSE
    contents = _contents(
        [
            _row(1, DE_TITLE, y=60.0, label="doc_title"),
            _row(2, "Mei Lin1, Jordan Smith2", y=100.0),
            _row(3, DE_ABSTRACT, y=140.0, label="abstract"),
            _row(4, FIRST_TITLE, y=60.0, label="doc_title", page=2),
            _row(5, EN_ABSTRACT, y=100.0, label="abstract", page=2),
            _row(6, DE_PROSE, y=200.0, page=2),
            _row(8, prose or "Institute of Ageing, Sampletown", y=320.0, section_id=1, page=2),
        ]
    )
    contents.sections.append(_titled_section(1, heading, bbox=(60.0, 300.0, 460.0, 315.0), page=2))
    _tagged_in_full(contents, DE_TITLE, ("Mei", "Lin"), ("Jordan", "Smith"))

    resolution, _issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert (resolution.selected_block_id == "front-matter-block-1") is chosen


BYLINE = "Mei Lin1, Jordan Smith2, Arthur Holloway1"
NAMES = (("Mei", "Lin"), ("Jordan", "Smith"), ("Arthur", "Holloway"))
REFERENCES = CanonicalSection.REFERENCES


def _paper_with(
    title: str,
    *rows: str,
    page: int = 9,
    order: tuple[str, ...] = ("front", "body", "references", "later"),
    abstract: str | None = None,
    names: tuple[tuple[str, str], ...] = NAMES,
    byline: str = BYLINE,
) -> PaperContents:
    """A paper of several pages. *later* prints *title* and *rows*, and perhaps an *abstract*."""
    sections, sentences = [_root()], []

    def heading(text, kind, page, **more):
        sections.append(_section(len(sections), text, kind, page=page, top=60.0, **more))

    def row(text, label="text", page=1, y=None):
        n = len(sentences) + 1
        y = 90.0 + 40 * n if y is None else y
        section_id = sections[-1].section_id
        sentences.append(_row(n, text, y=y, label=label, section_id=section_id, page=page))

    for part in order:
        if part == "front":
            heading(FIRST_TITLE, CanonicalSection.TITLE, 1, source="title", score=1.0)
            row(byline)
            heading("Abstract", CanonicalSection.ABSTRACT, 1, source="exact_alias", score=1.0)
            row("We interviewed older immigrants about loneliness.", "abstract")
        elif part == "body":
            heading("Introduction", CanonicalSection.INTRODUCTION, 2, source="exact_alias")
            row("Loneliness is common in later life.", page=2)
        elif part == "references":
            heading("References", REFERENCES, 8, source="exact_alias")
            row("Example, A. (2001). Lakes. Journal of Lakes, 1, 1-9.", "reference", 8)
        else:
            heading(title, CanonicalSection.TITLE, page, source="model", score=0.9)
            for text in rows:
                row(text, page=page)
            if abstract:
                heading("Abstract", CanonicalSection.ABSTRACT, page, source="exact_alias")
                row(abstract, "abstract", page)
    contents = _section_contents(sections, sentences, title=FIRST_TITLE)
    return _tagged_in_full(contents, FIRST_TITLE, *names)


SUPPLEMENT = "Interview Questions and Further Results on Social Technology Use"
IN_THE_PAPER = ("front", "body", "later", "references")
TWO_LISTS = ("front", "body", "references", "later", "references")


@pytest.mark.parametrize(
    "contents",
    [
        # A supplement or an extended abstract, also with a list of references of its own.
        _paper_with(SUPPLEMENT, "Lin, Smith, & Holloway"),
        _paper_with(SUPPLEMENT, BYLINE, order=TWO_LISTS),
        _paper_with(SUPPLEMENT, BYLINE, abstract="We asked about technology."),
        # A note on the title page that names one author in full, and where to write to.
        _paper_with(
            "Conceptualization: ML, JS Writing: ML, AH",
            "Jordan Smith, e-mail: smith@lakes.org, address: Lake Road 1, Riverton, Lakeland",
            page=1,
            order=("front", "later", "body", "references"),
        ),
        # The reports of the reviewers, and the words that the participants read.
        _paper_with("Current Referee Status:", "Ana B. Reader, PhD"),
        _paper_with("Target Words: Tompel Dinken", "Big River, Old Town", order=IN_THE_PAPER),
        # Names with other letters, and a title page on which they stand behind a subtitle.
        _paper_with(
            SUPPLEMENT,
            "Øre, de Lake",
            order=TWO_LISTS,
            names=(("Mei", "Øre"), ("Jordan", "de Lake")),
            byline="Mei Øre1, Jordan de Lake2",
        ),
        _paper_with(
            SUPPLEMENT,
            "Lin, Smith, & Holloway",
            order=TWO_LISTS,
            byline="Interviews in three cities, a study by Mei Lin1 · Jordan Smith2 · Arthur Holloway1",
        ),
        # The author of a thesis.
        _paper_with(
            SUPPLEMENT,
            "Lin, M.",
            order=TWO_LISTS,
            names=NAMES[:1],
            byline="Mei Lin, Lake University",
        ),
    ],
    ids=[
        "names of the authors",
        "own references",
        "own abstract",
        "contact",
        "reviewer",
        "word list",
        "other letters",
        "names behind a subtitle",
        "one author",
    ],
)
def test_a_part_of_the_paper_is_no_second_paper(contents):
    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id == "front-matter-block-1"
    assert "tagger_byline_whole" in resolution.reason_flags
    assert issues == ()


@pytest.mark.parametrize(
    "contents",
    [
        # A paper of its own, also by the same people.
        _paper_with(SECOND_TITLE, "Ana Reader, Bo Writer", order=TWO_LISTS),
        _paper_with(SECOND_TITLE, BYLINE, abstract="We surveyed adults.", order=TWO_LISTS),
        # The first page of another paper behind this one.
        _paper_with(SECOND_TITLE, "Ana Reader, Bo Writer", abstract="We surveyed adults."),
        # One of the surnames is an author's.
        _paper_with(SECOND_TITLE, "Ana B. Smith, PhD", order=TWO_LISTS),
        _paper_with(SECOND_TITLE, "Mei Lin, Ana Reader", order=TWO_LISTS),
        _paper_with(
            SECOND_TITLE,
            "Mei Lin (address: Lake Road 1, Riverton), Ana Reader (address: Hill Road 2, Riverton)",
            order=TWO_LISTS,
        ),
        # Before the body, or where no list of references was found.
        _paper_with(
            SECOND_TITLE,
            "Ana Reader, Bo Writer",
            page=1,
            order=("front", "later", "body", "references"),
        ),
        _paper_with(SECOND_TITLE, "Ana Reader, Bo Writer", order=("front", "body", "later")),
    ],
    ids=[
        "two lists",
        "two papers by the same people",
        "first page of another",
        "one surname",
        "one author more",
        "addresses",
        "before the body",
        "no list",
    ],
)
def test_a_second_paper_keeps_abstaining(contents):
    resolution, issues = resolve_front_matter(contents, target_required=True, settings=_standard())

    assert resolution.selected_block_id is None
    assert "several_bylines" in resolution.reason_flags
    assert [issue.code for issue in issues] == ["VAL_METADATA_MULTI_ITEM"]

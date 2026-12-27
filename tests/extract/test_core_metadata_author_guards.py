"""Author-side guards on the core-metadata path.

Covers the fabrication guard (an author list absent from the model's own
input), the shared printed-marker stripper used by both grounding paths, the
email guard in the author sanitizer, the two last-resort recovery evidence
sources (title+byline composites and CRediT contribution lines), non-English
byline conjunctions, translator credits, names glued by the text layer, and
romanised bylines.
"""

from unittest import mock

import pandas as pd
import pytest

from bibr.extract.core_metadata import CoreMetadataExtractor
from bibr.paper import PaperAuthor
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
)
from bibr.schemas import AuthorLLM, AuthorsLLM, CoreMetadataLLM


def _candidate(
    candidate_id: str,
    text: str,
    *,
    roles: frozenset[str],
    text_ids: tuple[int, ...] = (),
    source_kind: str = "paragraph",
):
    from bibr.extract.front_matter import FrontMatterCandidate

    return FrontMatterCandidate(
        candidate_id=candidate_id,
        source_kind=source_kind,
        reading_order=int(candidate_id.removeprefix("c")),
        page=1,
        bbox=None,
        region_label="paragraph_title" if source_kind == "heading" else "text",
        font_size=None,
        font_bold=None,
        section_id=1,
        text_ids=text_ids,
        paragraph_id=None,
        raw_text=text,
        normalized_text=" ".join(text.casefold().split()),
        roles=roles,
    )


def _resolution(*candidates, selected_ids: tuple[str, ...] | None = None):
    from bibr.extract.front_matter import FrontMatterBlock, FrontMatterResolution

    selected_ids = selected_ids or tuple(candidate.candidate_id for candidate in candidates)
    block = FrontMatterBlock(
        block_id="selected",
        candidate_ids=selected_ids,
        title_candidate_ids=tuple(
            candidate.candidate_id for candidate in candidates if "title" in candidate.roles
        ),
    )
    allowed = frozenset(
        text_id
        for candidate in candidates
        if candidate.candidate_id in selected_ids
        for text_id in candidate.text_ids
    )
    return FrontMatterResolution(
        candidates=tuple(candidates),
        blocks=(block,),
        selected_block_id="selected",
        selection_method="unique_block",
        reason_flags=(),
        allowed_text_ids=allowed,
        allowed_section_ids=frozenset({1}),
    )


def _author(author_id: int, given: str, family: str, *, role: list[str] | None = None):
    return PaperAuthor(
        author_id=author_id,
        given=given,
        family=family,
        affiliation="",
        role=role or [],
    )


def _contents(
    *,
    sentences: list[PaperSentence] | None = None,
    sections: list[PaperSection] | None = None,
):
    sentences = sentences or []
    contents = mock.Mock(spec=PaperContents)
    contents.sentences_df = pd.DataFrame(
        {
            "text_id": [sentence.text_id for sentence in sentences] or [1],
            "section_name": ["Front matter"] * (len(sentences) or 1),
            "text": [sentence.text for sentence in sentences] or ["Front matter"],
            "page_number": [1] * (len(sentences) or 1),
        }
    )
    contents.sentences = sentences
    contents.sections = sections or []
    contents.detected_headers = []
    contents.detected_footers = []
    contents.layout_hints = []
    contents.processing_warnings = []
    return contents


def _extractor(resolution, llm_metadata, *, contents=None, recovered=None):
    contents = contents if contents is not None else _contents()
    llm_client = mock.MagicMock()
    llm_client.extract_core_metadata = mock.AsyncMock(return_value=llm_metadata)
    llm_client.extract_authors = mock.AsyncMock(
        return_value=AuthorsLLM(authors=list(recovered or []))
    )
    return CoreMetadataExtractor(
        contents,
        llm_client=llm_client,
        front_matter_resolution=resolution,
    )


# --------------------------------------------------------------------------
# 1. Fabrication guard
# --------------------------------------------------------------------------


def test_authors_are_reported_unchecked_when_no_byline_was_printed():
    from bibr.extract.core_metadata import assess_author_grounding, build_byline_group

    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    group = build_byline_group(_resolution(title))
    assert group.raw_texts == ()

    issues = assess_author_grounding([_author(1, "Anika Q", "Vexler")], group)

    assert [issue.code for issue in issues] == ["VAL_AUTHOR_UNCHECKED"]
    assert issues[0].count == 1
    assert "reason:no_printed_byline" in issues[0].evidence_ids
    assert "author:1" in issues[0].evidence_ids


@pytest.mark.parametrize(
    ("tagged", "second", "keep"),
    [(True, "Bo Yang", True), (False, "Bo Yang", False), (True, "Bo Young", False)],
)
def test_only_the_same_ordered_credit_list_confirms_a_tagger_byline(tagged, second, keep):
    title = _candidate("c1", "A study of tides", roles=frozenset({"title"}), text_ids=(1,))
    resolution = _resolution(title)
    contents = _contents(
        sentences=[
            PaperSentence(2, "Nia Jones: Conceptualization.", 1, 1),
            PaperSentence(3, f"{second}: Writing.", 1, 2),
        ],
        sections=[PaperSection(1, "Contributions", 1, None, CanonicalSection.AUTHOR_CONTRIBUTIONS)],
    )
    ext = _extractor(resolution, None, contents=contents)
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]
    retained = ext._drop_fabricated_authors(
        authors, "Nia Jonesa, Bo Yangb", resolution, tagged=tagged
    )
    assert retained == (authors if keep else [])


@pytest.mark.parametrize(
    ("context", "tagged", "keep"),
    [
        # Every name printed, each family name with its letter key glued on.
        ("A study of tides\nNia Jonesa*, Bo Yangb", True, True),
        ("A study of tides\nNia Jonesa,b and Bo Yangab", True, True),
        # An LLM answer gets no allowance for keys: it can invent a near name.
        ("A study of tides\nNia Jonesa*, Bo Yangb", False, False),
        # One name is not printed at all.
        ("A study of tides\nNia Jonesa and Bo Yeats", True, False),
        # More letters than a key holds: another surname.
        ("A study of tides\nNia Jonesberg, Bo Yangtze", True, False),
        # The given name must be printed in full before the keyed family name.
        ("A study of tides\nN. Jonesa, B. Yangb", True, False),
    ],
)
def test_a_tagger_byline_printed_under_glued_letter_keys_is_no_fabrication(context, tagged, keep):
    title = _candidate("c1", "A study of tides", roles=frozenset({"title"}), text_ids=(1,))
    resolution = _resolution(title)
    ext = _extractor(resolution, None, contents=_contents())
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]

    retained = ext._drop_fabricated_authors(authors, context, resolution, tagged=tagged)

    assert retained == (authors if keep else [])


def _keyed_byline() -> PaperSentence:
    """A row in which every name has a raised letter glued to it."""
    return PaperSentence(
        2,
        "Nia Jonesa, Bo Yangb",
        1,
        1,
        styled_source="Nia Jones<sup>a</sup>, Bo Yang<sup>b</sup>",
    )


@pytest.mark.parametrize(("second", "keep"), [("Yang", True), ("Yeats", True), (None, False)])
def test_names_under_raised_keys_are_printed_names(second, keep):
    # The row is no byline candidate, and in the plain text each name has a letter
    # too many. One name that is printed is enough, as without keys.
    title = _candidate("c1", "A study of tides", roles=frozenset({"title"}), text_ids=(1,))
    resolution = _resolution(title)
    ext = _extractor(resolution, None, contents=_contents(sentences=[_keyed_byline()]))
    authors = (
        [_author(1, "Nia", "Jones"), _author(2, "Bo", second)]
        if second
        else [_author(1, "Anika Q", "Vexler"), _author(2, "Thomas", "Henry")]
    )

    retained = ext._drop_fabricated_authors(
        authors, "A study of tides\nNia Jonesa, Bo Yangb", resolution
    )

    assert retained == (authors if keep else [])


def test_rows_outside_the_context_do_not_confirm_a_name():
    title = _candidate("c1", "A study of tides", roles=frozenset({"title"}), text_ids=(1,))
    resolution = _resolution(title)
    ext = _extractor(resolution, None, contents=_contents(sentences=[_keyed_byline()]))
    authors = [_author(1, "Nia", "Jones"), _author(2, "Bo", "Yang")]

    assert ext._drop_fabricated_authors(authors, "A study of tides", resolution) == []


@pytest.mark.parametrize("closing_text", ["Nia Jones, Bo Yang", ""])
async def test_authors_read_behind_the_text_are_checked_against_the_rows_there(closing_text):
    from bibr.config import snapshot_settings
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.schemas import TitleKeywordsLLM

    title = _candidate("c1", "A study of tides", roles=frozenset({"title"}), text_ids=(1,))
    contents = _contents()
    contents.front_tagger_result = TaggedFrontMatter(
        TitleKeywordsLLM(title="A study of tides", keywords=[]),
        AuthorsLLM(
            authors=[AuthorLLM(given="Nia", family="Jones"), AuthorLLM(given="Bo", family="Yang")]
        ),
        confidence={"title": 0.99, "authors": 0.99},
        closing_text=closing_text,
    )
    settings = snapshot_settings()
    settings.ml.front_tagger_mode = "only"
    llm_client = mock.MagicMock()
    llm_client.extract_authors = mock.AsyncMock(return_value=AuthorsLLM(authors=[]))
    extractor = CoreMetadataExtractor(
        contents,
        llm_client=llm_client,
        settings=settings,
        front_matter_resolution=_resolution(title),
    )

    metadata = await extractor.extract()

    # Printed on no page that was read, they would be names that nobody printed.
    read = ["Jones", "Yang"] if closing_text else []
    assert [author.family for author in metadata.authors] == read


async def test_an_llm_surname_ends_where_its_raised_key_begins():
    title = _candidate("c1", "A Study Of Tides", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate("c2", _keyed_byline().text, roles=frozenset({"byline"}), text_ids=(2,))
    ext = _extractor(
        _resolution(title, byline),
        CoreMetadataLLM(
            title="A Study Of Tides",
            authors=[
                AuthorLLM(given="Nia", family="Jonesa"),
                AuthorLLM(given="Bo", family="Yan"),
            ],
            keywords=[],
        ),
        contents=_contents(sentences=[_keyed_byline()]),
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Jones", "Yang"]
    (issue,) = [i for i in ext.validation_issues if "raised_key" in " ".join(i.evidence_ids)]
    assert issue.code == "VAL_AUTHOR_PARTITION_REPAIRED"
    assert issue.count == 2


async def test_the_words_of_the_front_matter_tagger_stay():
    title = _candidate("c1", "A Study Of Tides", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate("c2", _keyed_byline().text, roles=frozenset({"byline"}), text_ids=(2,))
    metadata = CoreMetadataLLM(
        title="A Study Of Tides", authors=[AuthorLLM(given="Nia", family="Jonesa")], keywords=[]
    )
    metadata._front_tagger_parts = frozenset({"authors"})
    ext = _extractor(
        _resolution(title, byline), metadata, contents=_contents(sentences=[_keyed_byline()])
    )

    assert [author.family for author in (await ext.extract()).authors] == ["Jonesa"]


def test_no_byline_and_no_authors_still_reports_a_code():
    from bibr.extract.core_metadata import assess_author_grounding, build_byline_group

    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))

    issues = assess_author_grounding([], build_byline_group(_resolution(title)))

    assert [issue.code for issue in issues] == ["VAL_AUTHOR_MISSING"]
    assert "reason:no_front_matter_byline" in issues[0].evidence_ids
    assert not issues[0].blocking


async def test_all_ungrounded_author_list_is_dropped():
    # The gesec shape: no byline reaches the selected block and the model
    # returns the prompt's illustrative names verbatim.
    title = _candidate(
        "c1",
        "APRESENTACAO E ANALISE DOS RESULTADOS",
        roles=frozenset({"title"}),
        text_ids=(1,),
    )
    resolution = _resolution(title)
    ext = _extractor(
        resolution,
        CoreMetadataLLM(
            title="APRESENTACAO E ANALISE DOS RESULTADOS",
            authors=[
                AuthorLLM(given="Anika Q", family="Vexler"),
                AuthorLLM(given="C.", family="Mboro"),
                AuthorLLM(given="Lisa A. M.", family="van der Quix"),
                AuthorLLM(given="Thomas", family="Henry"),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert metadata.authors == []
    assert "VAL_AUTHOR_FABRICATED" in [issue.code for issue in ext.validation_issues]


async def test_partially_grounded_author_list_survives():
    # All-or-nothing: one printed author is enough to keep the whole list, so a
    # real author printed outside the rendered block is never deleted.
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate("c2", "Regina Klein", roles=frozenset({"byline"}), text_ids=(2,))
    ext = _extractor(
        _resolution(title, byline),
        CoreMetadataLLM(
            title="A Study Of Something",
            authors=[
                AuthorLLM(given="Regina", family="Klein"),
                AuthorLLM(given="Luiz", family="Hardt"),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Klein", "Hardt"]
    assert "VAL_AUTHOR_FABRICATED" not in [issue.code for issue in ext.validation_issues]


async def test_printed_byline_blocks_the_drop_even_when_nothing_grounds():
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate(
        "c2",
        "Patrik Felipe Nazarioa , Luciana Ferreirab , Jorge Bothc",
        roles=frozenset({"byline"}),
        text_ids=(2,),
    )
    ext = _extractor(
        _resolution(title, byline),
        CoreMetadataLLM(
            title="A Study Of Something",
            authors=[
                AuthorLLM(given="Patrik Felipe", family="Nazario"),
                AuthorLLM(given="Luciana Ferreira", family=""),
                AuthorLLM(given="Jorge Both", family=""),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert len(metadata.authors) == 3
    assert "VAL_AUTHOR_FABRICATED" not in [issue.code for issue in ext.validation_issues]


async def test_surname_only_author_never_triggers_the_drop():
    # A family-only, non-organization author yields no comparable token variant,
    # so it can never be "grounded" — the guard must not read that as fabrication.
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    ext = _extractor(
        _resolution(title),
        CoreMetadataLLM(
            title="A Study Of Something",
            authors=[AuthorLLM(given="", family="Klein")],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Klein"]


def test_prompts_carry_no_invented_person_names():
    from bibr.clients import prompts

    invented = ("Vexler", "Mboro", "van der Quix", "Thomas Henry", "Anika")
    for name in invented:
        assert name not in prompts._AUTHORS_PROMPT, name
        assert name not in prompts._CORE_METADATA_PROMPT, name


# --------------------------------------------------------------------------
# 2 + 3. Shared printed-marker stripper
# --------------------------------------------------------------------------


def test_recovery_grounding_accepts_glued_letter_marker():
    from bibr.extract.core_metadata import grounded_authors_in_context

    grounded, rejected = grounded_authors_in_context(
        [_author(1, "Htin", "Aung"), _author(2, "Kyaw", "Myint")],
        "Htin AungA, Kyaw MyintB",
    )

    assert [author.family for author in grounded] == ["Aung", "Myint"]
    assert rejected == []


def test_marker_stripper_leaves_all_caps_and_ordinary_names_intact():
    from bibr.extract.core_metadata import _strip_attached_markers

    assert _strip_attached_markers("NIKOLAI DINEV") == "NIKOLAI DINEV"
    assert _strip_attached_markers("Alice McDonald") == "Alice McDonald"
    assert _strip_attached_markers("Kim H") == "Kim H"
    assert _strip_attached_markers("Htin AungA") == "Htin Aung"
    assert _strip_attached_markers("Kian Jafari1") == "Kian Jafari"


def test_observability_grounding_strips_glued_affiliation_digits():
    from bibr.extract.core_metadata import assess_author_grounding, build_byline_group

    candidate = _candidate(
        "c1",
        "Alice Example1, Bob Sample2",
        roles=frozenset({"byline"}),
        text_ids=(2,),
    )

    assert (
        assess_author_grounding(
            [_author(1, "Alice", "Example"), _author(2, "Bob", "Sample")],
            build_byline_group(_resolution(candidate)),
        )
        == ()
    )


# --------------------------------------------------------------------------
# 4. Email guard in the author sanitizer
# --------------------------------------------------------------------------


def test_author_sanitizer_drops_email_addresses():
    authors = CoreMetadataExtractor._convert_llm_authors(
        [
            AuthorLLM(given="Muhammad", family="Azzahid"),
            AuthorLLM(given="Muhammadazzahid21@gmail.com", family=""),
            AuthorLLM(given="", family="nengsih@uinjambi.ac.id"),
            AuthorLLM(given="Victor", family="Dirwan victordirwan@gmail.com"),
        ]
    )

    # Pure-address entries vanish; a name with an address glued to it keeps the name.
    assert [(author.given, author.family) for author in authors] == [
        ("Muhammad", "Azzahid"),
        ("Victor", "Dirwan"),
    ]


# --------------------------------------------------------------------------
# 5a. Composite title+byline records yield recovery evidence
# --------------------------------------------------------------------------


def test_composite_title_byline_record_yields_recovery_context():
    from bibr.extract.core_metadata import byline_recovery_context

    composite = _candidate(
        "c1",
        "EVALUATION OF SOIL QUALITY INDICATORS IN ORGANIC FERTILIZATION AS AN ALTERNATIVE "
        "TO SUSTAINABLE AGRICULTURE Mariana HRISTOVA*1 , Ana KATSAROVA2 , "
        "Veselina VASILEVA2 , Nikolai DINEV2",
        roles=frozenset({"title", "byline"}),
        text_ids=(2,),
    )

    context = byline_recovery_context(_resolution(composite))

    assert context is not None
    assert "Mariana HRISTOVA" in context
    assert "Nikolai DINEV" in context


def test_composite_title_only_record_yields_no_recovery_context():
    from bibr.extract.core_metadata import byline_recovery_context

    composite = _candidate(
        "c1",
        "EVALUATION OF SOIL QUALITY INDICATORS IN ORGANIC FERTILIZATION AS AN ALTERNATIVE "
        "TO SUSTAINABLE AGRICULTURE",
        roles=frozenset({"title", "byline"}),
        text_ids=(2,),
    )

    assert byline_recovery_context(_resolution(composite)) is None


def test_composite_recovery_evidence_does_not_change_expected_entries():
    # The composite record must not become an "expected author entry" — that
    # would report the title chunk as a missing author on every such paper.
    from bibr.extract.core_metadata import assess_author_grounding, build_byline_group

    composite = _candidate(
        "c1",
        "EVALUATION OF SOIL QUALITY INDICATORS IN ORGANIC FERTILIZATION AS AN ALTERNATIVE "
        "TO SUSTAINABLE AGRICULTURE Mariana HRISTOVA*1 , Ana KATSAROVA2",
        roles=frozenset({"title", "byline"}),
        text_ids=(2,),
    )
    group = build_byline_group(_resolution(composite))

    assert group.missing_inference_raw_texts == ()
    issues = assess_author_grounding(
        [_author(1, "Mariana", "Hristova"), _author(2, "Ana", "Katsarova")],
        group,
    )
    assert [issue.code for issue in issues] == []


# --------------------------------------------------------------------------
# 5b. CRediT last-resort harvest
# --------------------------------------------------------------------------


async def test_credit_lines_recover_authors_when_the_list_is_empty():
    sentences = [
        PaperSentence(
            text_id=47,
            text="Dalia Zayed: Writing - review & editing, Writing - original draft.",
            section_id=1,
            paragraph_id=1,
        ),
        PaperSentence(
            text_id=48,
            text="Mus'ab Banat: Writing - review & editing, Data curation.",
            section_id=1,
            paragraph_id=1,
        ),
        PaperSentence(
            text_id=49,
            text="Ala'a B. Al-Tammemi: Supervision, Conceptualization.",
            section_id=1,
            paragraph_id=1,
        ),
    ]
    sections = [
        PaperSection(
            1,
            "Credit Authorship Contribution Statement",
            2,
            None,
            CanonicalSection.AUTHOR_CONTRIBUTIONS,
            1.0,
        )
    ]
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    ext = _extractor(
        _resolution(title),
        CoreMetadataLLM(title="A Study Of Something", authors=[], keywords=[]),
        contents=_contents(sentences=sentences, sections=sections),
    )

    metadata = await ext.extract()

    assert [(author.given, author.family) for author in metadata.authors] == [
        ("Dalia", "Zayed"),
        ("Mus'ab", "Banat"),
        ("Ala'a B.", "Al-Tammemi"),
    ]
    assert "VAL_AUTHOR_CREDIT_RECOVERED" in [issue.code for issue in ext.validation_issues]


async def test_credit_harvest_never_overwrites_extracted_authors():
    sentences = [
        PaperSentence(
            text_id=47,
            text="Dalia Zayed: Writing - review & editing.",
            section_id=1,
            paragraph_id=1,
        ),
    ]
    sections = [
        PaperSection(
            1,
            "Credit Authorship Contribution Statement",
            2,
            None,
            CanonicalSection.AUTHOR_CONTRIBUTIONS,
            1.0,
        )
    ]
    byline = _candidate("c1", "Regina Klein", roles=frozenset({"byline"}), text_ids=(1,))
    ext = _extractor(
        _resolution(byline),
        CoreMetadataLLM(
            title="A Study",
            authors=[AuthorLLM(given="Regina", family="Klein")],
            keywords=[],
        ),
        contents=_contents(sentences=sentences, sections=sections),
    )

    metadata = await ext.extract()

    assert [(author.given, author.family) for author in metadata.authors] == [("Regina", "Klein")]


async def test_credit_harvest_ignores_role_first_contribution_lines():
    sentences = [
        PaperSentence(
            text_id=47,
            text="Conceptualization: D.Z. and M.B.; methodology: D.Z.",
            section_id=1,
            paragraph_id=1,
        ),
        PaperSentence(
            text_id=48,
            text="All authors have read and agreed to the published version.",
            section_id=1,
            paragraph_id=1,
        ),
    ]
    sections = [
        PaperSection(
            1,
            "Author Contributions",
            2,
            None,
            CanonicalSection.AUTHOR_CONTRIBUTIONS,
            1.0,
        )
    ]
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(1,))
    ext = _extractor(
        _resolution(title),
        CoreMetadataLLM(title="A Study Of Something", authors=[], keywords=[]),
        contents=_contents(sentences=sentences, sections=sections),
    )

    metadata = await ext.extract()

    assert metadata.authors == []


class TestBrokenDiacriticGrounding:
    """Broken PDF font encodings must not discard correctly extracted accented names.

    A spacing acute accent can follow a dotless i or be separated from a capital A. Generic Unicode normalization does not repair that encoding damage."""

    @staticmethod
    def _tokens(value):
        from bibr.extract.core_metadata import _name_tokens

        return _name_tokens(value)

    def test_spacing_accent_forms_ground_against_the_printed_name(self):
        # The exact strings from that paper's text layer.
        assert self._tokens("Marı´a A´ ngeles Cintado") == self._tokens("María Ángeles Cintado")
        assert self._tokens("Lucı´a Ca´rcel") == self._tokens("Lucía Cárcel")
        assert self._tokens("Gabriel Gonza´lez") == self._tokens("Gabriel González")

    def test_umlaut_and_slashed_letter_forms_also_ground(self):
        assert self._tokens("Jo¨rg Mu¨ller") == self._tokens("Jörg Müller")
        assert self._tokens("Łukasz Wis´niewski") == self._tokens("Łukasz Wiśniewski")

    def test_folding_does_not_dissolve_names_into_each_other(self):
        assert self._tokens("Smith") != self._tokens("Smyth")
        assert self._tokens("Hansen") != self._tokens("Hanson")

    def test_apostrophes_and_hyphens_survive_the_fold(self):
        assert self._tokens("O'Brien") == self._tokens("O’Brien") == ("o'brien",)
        assert self._tokens("Anne-Marie Smith-Jones") == ("anne-marie", "smith-jones")


def test_grounding_accepts_lowercase_affiliation_marker_lists():
    from bibr.extract.core_metadata import grounded_authors_in_context

    authors = [_author(1, "Kaisin", "Yee"), _author(2, "Hiang Khoon", "Tan")]
    grounded, rejected = grounded_authors_in_context(
        authors, "Kaisin Yeea,b,c and Hiang Khoon Tana,b,d,e,∗"
    )
    assert grounded == authors
    assert rejected == []

    # RSC style comma-before-single-letter markers ("Xiao Li,a Hao Wang,a") must
    # keep the final letter of each surname intact.
    rsc_authors = [
        _author(1, "Xiao", "Li"),
        _author(2, "Hao", "Wang"),
        _author(3, "Xuening", "Yang"),
        _author(4, "Xiaoguang", "Zhang"),
        _author(5, "Bin", "Ma"),
    ]
    rsc_grounded, rsc_rejected = grounded_authors_in_context(
        rsc_authors, "Xiao Li,a Hao Wang,a Xuening Yang,a Xiaoguang Zhang b and Bin Ma *a"
    )
    assert rsc_grounded == rsc_authors
    assert rsc_rejected == []


def test_byline_splits_on_bullet_and_pipe_separators():
    from bibr.extract.core_metadata import _split_byline_entries

    assert _split_byline_entries("Joseph L. Verheijde1 • Mohamed Y. Rady2 • Michael Potts3") == (
        ("joseph", "l", "verheijde"),
        ("mohamed", "y", "rady"),
        ("michael", "potts"),
    )
    assert _split_byline_entries("Wei-Chen Chen1 | Ranjan Maitra2") == (
        ("wei-chen", "chen"),
        ("ranjan", "maitra"),
    )


def test_split_line_merged_authors_does_not_split_middle_initials():
    from bibr.extract.core_metadata import _split_line_merged_authors

    author = _author(1, "Angus I. G.", "Ramsay")
    # Even when a line break fell between "Angus I." and "G. Ramsay", "I." is a middle
    # initial, not a family name — keep the author intact.
    out = _split_line_merged_authors([author], "Angus I.\nG. Ramsay")
    assert [(a.given, a.family) for a in out] == [("Angus I. G.", "Ramsay")]


# --------------------------------------------------------------------------
# 6. Byline conjunctions in other languages
# --------------------------------------------------------------------------


@pytest.mark.parametrize("conjunction", ["et", "en", "und", "og", "och", "dan", "ET"])
def test_byline_splits_on_locale_conjunctions(conjunction):
    from bibr.extract.core_metadata import _split_byline_entries

    entries = _split_byline_entries(
        f"Alice Martin, Bruno Petit, Chloe Van Dijk {conjunction} Denis Roux"
    )

    assert entries == (
        ("alice", "martin"),
        ("bruno", "petit"),
        ("chloe", "van", "dijk"),
        ("denis", "roux"),
    )


@pytest.mark.parametrize(
    ("byline", "expected"),
    [
        ("Ana Ruiz y Pablo Mora", (("ana", "ruiz"), ("pablo", "mora"))),
        ("Rita Lopes e Tiago Vaz", (("rita", "lopes"), ("tiago", "vaz"))),
        ("Anna Nowak i Jan Wrona", (("anna", "nowak"), ("jan", "wrona"))),
        # One person's two surnames: the right side is not a full name.
        (
            "Pablo Ruiz, Santiago Ramón y Cajal",
            (("pablo", "ruiz"), ("santiago", "ramon", "y", "cajal")),
        ),
        ("Joan Puig i Cadafalch", (("joan", "puig", "i", "cadafalch"),)),
        (
            "Maria da Silva e Souza, Tiago Vaz",
            (("maria", "da", "silva", "e", "souza"), ("tiago", "vaz")),
        ),
        # An upper-case letter is an initial, not a conjunction.
        ("Juan E Ruiz", (("juan", "e", "ruiz"),)),
    ],
)
def test_single_letter_conjunctions_split_only_between_full_names(byline, expected):
    from bibr.extract.core_metadata import _split_byline_entries

    assert _split_byline_entries(byline) == expected


def test_capitalised_given_names_are_not_conjunctions():
    from bibr.extract.core_metadata import _split_byline_entries

    assert _split_byline_entries("Dan Brown, Wei En Li") == (
        ("dan", "brown"),
        ("wei", "en", "li"),
    )


def test_french_byline_reports_every_missing_author():
    from bibr.extract.core_metadata import assess_author_grounding, build_byline_group

    byline = _candidate(
        "c1",
        "Alice Martin, Bruno Petit et Claire Dubois",
        roles=frozenset({"byline"}),
        text_ids=(1,),
    )

    issues = assess_author_grounding(
        [_author(1, "Alice", "Martin")], build_byline_group(_resolution(byline))
    )

    assert [issue.code for issue in issues] == ["VAL_AUTHOR_MISSING"]
    assert issues[0].count == 2


# --------------------------------------------------------------------------
# 7. Translator credits are not authors
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "credit",
    [
        "Traducción del alemán al español de",
        "Traducción realizada por",
        "Translated from the French by",
        "Traduit de l'anglais par",
        "Aus dem Englischen übersetzt von",
        "Tradução de",
        "Vertaald door",
        "Tradotto da",
    ],
)
def test_translator_credit_is_recognised(credit):
    from bibr.extract.core_metadata import _is_translator_credit, _name_tokens

    tokens = _name_tokens(f"Paula Serrano\n{credit} Tomás Ibarra-Luna")

    assert _is_translator_credit(_author(2, "Tomás", "Ibarra-Luna"), tokens)
    assert not _is_translator_credit(_author(1, "Paula", "Serrano"), tokens)


def test_translator_who_is_also_in_the_byline_stays():
    from bibr.extract.core_metadata import _is_translator_credit, _name_tokens

    tokens = _name_tokens("Paula Serrano, Tomás Ibarra-Luna\nTraducción de Tomás Ibarra-Luna")

    assert not _is_translator_credit(_author(2, "Tomás", "Ibarra-Luna"), tokens)


def test_title_ending_in_translation_does_not_make_a_translator():
    from bibr.extract.core_metadata import _is_translator_credit, _name_tokens

    tokens = _name_tokens("Barriers to Knowledge Translation Jane Roe, Sam Poe")

    assert not _is_translator_credit(_author(1, "Jane", "Roe"), tokens)


async def test_translator_credit_is_dropped_from_the_author_list():
    title = _candidate("c1", "Un Estudio De Algo", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate(
        "c2",
        "Paula Serrano Traducción del alemán al español de Tomás Ibarra-Luna tibarra@example.org",
        roles=frozenset({"byline"}),
        text_ids=(2,),
    )
    ext = _extractor(
        _resolution(title, byline),
        CoreMetadataLLM(
            title="Un Estudio De Algo",
            authors=[
                AuthorLLM(given="Paula", family="Serrano"),
                AuthorLLM(given="Tomás", family="Ibarra-Luna", email="tibarra@example.org"),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [(author.author_id, author.family) for author in metadata.authors] == [(1, "Serrano")]
    codes = [issue.code for issue in ext.validation_issues]
    assert "VAL_AUTHOR_TRANSLATOR_DROPPED" in codes
    # The credit line is not left behind as an unmatched byline name.
    assert "VAL_AUTHOR_MISSING" not in codes


# --------------------------------------------------------------------------
# 8. Names the text layer glued together
# --------------------------------------------------------------------------


def test_name_tokens_split_a_glued_join_but_keep_surname_prefixes():
    from bibr.extract.core_metadata import _name_tokens

    assert _name_tokens("Selin DenizAksoy1") == ("selin", "deniz", "aksoy")
    assert _name_tokens("Alice McDonald") == ("alice", "mcdonald")
    assert _name_tokens("Tyler DeKay1") == ("tyler", "dekay")
    assert _name_tokens("Ray VanderWeele") == ("ray", "vanderweele")


async def test_glued_initial_and_middle_name_move_back_to_given():
    byline = _candidate(
        "c1",
        "Kerem B.Yalcin1, Selin DenizAksoy1, Ece Tan2",
        roles=frozenset({"byline"}),
        text_ids=(1,),
    )
    sentences = [
        PaperSentence(
            text_id=90,
            text="Selin Deniz Aksoy: Writing - review & editing.",
            section_id=1,
            paragraph_id=1,
        ),
    ]
    ext = _extractor(
        _resolution(byline),
        CoreMetadataLLM(
            title="A Study",
            authors=[
                AuthorLLM(given="Kerem", family="B.Yalcin"),
                AuthorLLM(given="Selin", family="DenizAksoy"),
                AuthorLLM(given="Ece", family="Tan"),
            ],
            keywords=[],
        ),
        contents=_contents(sentences=sentences),
    )

    metadata = await ext.extract()

    assert [(author.given, author.family) for author in metadata.authors] == [
        ("Kerem B.", "Yalcin"),
        ("Selin Deniz", "Aksoy"),
        ("Ece", "Tan"),
    ]
    codes = [issue.code for issue in ext.validation_issues]
    assert codes.count("VAL_AUTHOR_PARTITION_REPAIRED") == 2
    assert "VAL_AUTHOR_UNGROUNDED" not in codes
    assert "VAL_AUTHOR_MISSING" not in codes


async def test_glued_join_without_a_spaced_printing_is_left_alone():
    byline = _candidate("c1", "Lee RoseMarie", roles=frozenset({"byline"}), text_ids=(1,))
    ext = _extractor(
        _resolution(byline),
        CoreMetadataLLM(
            title="A Study",
            authors=[AuthorLLM(given="Lee", family="RoseMarie")],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [(author.given, author.family) for author in metadata.authors] == [("Lee", "RoseMarie")]


# --------------------------------------------------------------------------
# 9. Romanised bylines
# --------------------------------------------------------------------------


def _cyrillic_byline_resolution(*extra):
    title = _candidate("c1", "Исследование Чего-То", roles=frozenset({"title"}), text_ids=(1,))
    byline = _candidate(
        "c2",
        "Н. О. Петрова, А. М. Смирнов\nE-mail: petrova@example.org",
        roles=frozenset({"byline"}),
        text_ids=(2,),
    )
    return _resolution(title, byline, *extra)


async def test_romanised_author_list_is_dropped_and_recovered_from_the_byline():
    ext = _extractor(
        _cyrillic_byline_resolution(),
        CoreMetadataLLM(
            title="Исследование Чего-То",
            authors=[
                AuthorLLM(given="N. O.", family="Petrova"),
                AuthorLLM(given="A. M.", family="Smirnov"),
            ],
            keywords=[],
        ),
        recovered=[
            AuthorLLM(given="Н. О.", family="Петрова"),
            AuthorLLM(given="А. М.", family="Смирнов"),
        ],
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Петрова", "Смирнов"]
    fabricated = [i for i in ext.validation_issues if i.code == "VAL_AUTHOR_FABRICATED"]
    assert len(fabricated) == 1
    assert "reason:authors_script_mismatch" in fabricated[0].evidence_ids


async def test_romanised_names_printed_in_the_context_are_kept():
    english = _candidate(
        "c3", "N. O. Petrova, A. M. Smirnov", roles=frozenset({"byline"}), text_ids=(3,)
    )
    ext = _extractor(
        _cyrillic_byline_resolution(english),
        CoreMetadataLLM(
            title="Исследование Чего-То",
            authors=[
                AuthorLLM(given="N. O.", family="Petrova"),
                AuthorLLM(given="A. M.", family="Smirnov"),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Petrova", "Smirnov"]
    assert "VAL_AUTHOR_FABRICATED" not in [issue.code for issue in ext.validation_issues]


async def test_same_script_names_that_fail_to_ground_are_kept():
    # A Cyrillic name that differs from the printed one (OCR, a dropped
    # letter) is a grounding failure, not a romanisation.
    ext = _extractor(
        _cyrillic_byline_resolution(),
        CoreMetadataLLM(
            title="Исследование Чего-То",
            authors=[
                AuthorLLM(given="Н. О.", family="Петров"),
                AuthorLLM(given="А. М.", family="Смирнова"),
            ],
            keywords=[],
        ),
    )

    metadata = await ext.extract()

    assert [author.family for author in metadata.authors] == ["Петров", "Смирнова"]
    assert "VAL_AUTHOR_FABRICATED" not in [issue.code for issue in ext.validation_issues]


@pytest.mark.parametrize(
    ("front_page", "tagged", "keep"),
    [
        # The tagger read the byline in the paper's own script on the front
        # page; the selected block is the translated presentation at the end.
        ("Нина ПЕТРОВА доктор наук, профессор", True, True),
        # A model's answer earns no such trust: it can write any script.
        ("Нина ПЕТРОВА доктор наук, профессор", False, False),
        # Not printed on the front page either: not a copied name.
        ("Исследование Чего-То", True, False),
    ],
)
def test_a_tagged_name_printed_on_the_front_page_is_no_romanisation(front_page, tagged, keep):
    title = _candidate("c1", "A Study Of Something", roles=frozenset({"title"}), text_ids=(5,))
    byline = _candidate("c2", "Nina PETROVA", roles=frozenset({"byline"}), text_ids=(6,))
    resolution = _resolution(title, byline)
    contents = _contents(
        sentences=[
            PaperSentence(1, front_page, 1, 1),
            PaperSentence(5, "A Study Of Something", 1, 2),
            PaperSentence(6, "Nina PETROVA", 1, 3),
        ]
    )
    ext = _extractor(resolution, None, contents=contents)
    authors = [_author(1, "Нина", "ПЕТРОВА")]

    retained = ext._drop_transliterated_authors(
        authors, "A Study Of Something\nNina PETROVA", resolution, tagged=tagged
    )

    assert retained == (authors if keep else [])

"""Tests for implicit section boundary detection."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.clients.prompts import prompt_text
from bibr.front_tagger.assemble import TaggedFrontMatter
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    Provenance,
)
from bibr.schemas import FrontMatterResult, FrontMatterSegment, TitleKeywordsLLM
from bibr.structure.implicit_sections import (
    _apply_boundaries,
    _apply_positional_abstract_fallback,
    _collect_front_matter,
    _detect_via_llm,
    _first_body_text_id,
    _owned_section_types,
    _rebuild_sections_text,
    _trim_bloated_abstract,
    detect_implicit_sections,
    introduce_below_repeated_title,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_contents(
    sections: list[PaperSection],
    sentences: list[PaperSentence],
    detected_title: str | None = "Paper Title",
) -> PaperContents:
    sections_text: dict[int, str] = {}
    for sec in sections:
        sec_sents = [s for s in sentences if s.section_id == sec.section_id]
        if sec_sents:
            sections_text[sec.section_id] = " ".join(s.text for s in sec_sents)
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text=sections_text,
        detected_title=detected_title,
    )


# ---------------------------------------------------------------------------
# TestFrontMatterSchemas
# ---------------------------------------------------------------------------


class TestFrontMatterSchemas:
    def test_valid_segment(self):
        seg = FrontMatterSegment(first_text_id=1, section_type="abstract")
        assert seg.first_text_id == 1
        assert seg.section_type == "abstract"

    def test_valid_result(self):
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=5, section_type="intro"),
            ]
        )
        assert len(result.segments) == 2

    def test_empty_segments(self):
        result = FrontMatterResult(segments=[])
        assert result.segments == []


async def test_implicit_sections_llm_receives_task_output_cap():
    client = MagicMock()
    client._cap_input.side_effect = lambda text: text
    client.invoke_structured = AsyncMock(return_value=FrontMatterResult(segments=[]))
    front_matter = [
        PaperSentence(text_id=1, text="One.", section_id=1, paragraph_id=1),
        PaperSentence(text_id=2, text="Two.", section_id=1, paragraph_id=1),
    ]

    await _detect_via_llm(client, front_matter, "hash")

    assert client.invoke_structured.await_args.kwargs["max_tokens"] == 4096


async def test_implicit_sections_llm_prompt_has_explicit_native_roles():
    client = MagicMock()
    client._cap_input.side_effect = lambda text: text
    client.invoke_structured = AsyncMock(return_value=FrontMatterResult(segments=[]))
    front_matter = [
        PaperSentence(text_id=1, text="Abstract prose.", section_id=1, paragraph_id=1),
    ]

    await _detect_via_llm(client, front_matter, "hash")

    messages = client.invoke_structured.await_args.args[1]
    parts = messages[0]["content"]
    assert [item["nuextract_role"] for item in parts] == ["instructions", "document"]
    assert "Abstract prose." not in parts[0]["text"]
    assert "Abstract prose." in parts[1]["text"]
    assert "above" not in parts[0]["text"].casefold()
    assert "below" not in parts[0]["text"].casefold()
    assert prompt_text(parts).endswith("---")


# ---------------------------------------------------------------------------
# TestCollectFrontMatter
# ---------------------------------------------------------------------------


class TestCollectFrontMatter:
    def test_collects_unknown_sections_before_methods(self):
        """Sentences in UNKNOWN sections before METHODS are front-matter."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Title text.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Abstract sentence 1.", section_id=1, paragraph_id=1),
            PaperSentence(text_id=2, text="Abstract sentence 2.", section_id=1, paragraph_id=1),
            PaperSentence(text_id=3, text="Methods paragraph.", section_id=2, paragraph_id=2),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        fm = _collect_front_matter(contents)
        fm_ids = {s.text_id for s in fm}
        # All sentences from title/unknown section before methods body section
        assert fm_ids == {0, 1, 2}
        assert 3 not in fm_ids

    def test_empty_when_all_sections_classified(self):
        """No front-matter when all sections have body types."""
        intro_sec = PaperSection(
            section_id=1,
            header="Introduction",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.INTRODUCTION,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Intro sentence.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Methods sentence.", section_id=2, paragraph_id=1),
        ]
        contents = _make_contents([intro_sec, methods_sec], sentences, detected_title=None)
        fm = _collect_front_matter(contents)
        assert fm == []

    def test_empty_when_no_body_section(self):
        """No front-matter when there's no classified body section to anchor against."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        sentences = [
            PaperSentence(text_id=0, text="Some text.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([title_sec], sentences)
        fm = _collect_front_matter(contents)
        assert fm == []

    def test_collects_title_section_sentences(self):
        """Sentences in the title section (matched by header) are included."""
        title_sec = PaperSection(
            section_id=1,
            header="My Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        results_sec = PaperSection(
            section_id=2,
            header="Results",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.RESULTS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Title.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Body of abstract.", section_id=1, paragraph_id=1),
            PaperSentence(text_id=2, text="Results text.", section_id=2, paragraph_id=2),
        ]
        contents = _make_contents(
            [title_sec, results_sec], sentences, detected_title="My Paper Title"
        )
        fm = _collect_front_matter(contents)
        assert {s.text_id for s in fm} == {0, 1}

    def test_excludes_sentences_after_first_body(self):
        """Sentences with text_id >= first body sentence are excluded."""
        unknown_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        intro_sec = PaperSection(
            section_id=2,
            header="Introduction",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.INTRODUCTION,
        )
        sentences = [
            PaperSentence(text_id=10, text="Front matter 1.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=11, text="Front matter 2.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=12, text="Intro sentence.", section_id=2, paragraph_id=1),
            PaperSentence(text_id=13, text="Also unknown.", section_id=1, paragraph_id=2),
        ]
        contents = _make_contents([unknown_sec, intro_sec], sentences)
        fm = _collect_front_matter(contents)
        # text_id=13 comes after the body anchor (text_id=12) so it is excluded
        assert {s.text_id for s in fm} == {10, 11}

    def test_selected_front_matter_uses_external_body_anchor(self):
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(1, "Selected abstract one.", 1, 1, page_number=1),
            PaperSentence(2, "Selected abstract two.", 1, 2, page_number=1),
            PaperSentence(10, "Body anchor outside selected membership.", 2, 3, page_number=2),
        ]
        contents = _make_contents([title, methods], sentences)

        front_matter = _collect_front_matter(contents, frozenset({1, 2}))

        assert _first_body_text_id(contents, after_text_id=2) == 10
        assert [sentence.text_id for sentence in front_matter] == [1, 2]

    def test_body_before_selected_block_cannot_anchor_selected_front_matter(self):
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(3, "Earlier adjacent body.", 2, 1, page_number=1),
            PaperSentence(5, "Selected front matter one.", 1, 2, page_number=1),
            PaperSentence(6, "Selected front matter two.", 1, 3, page_number=1),
        ]
        contents = _make_contents([title, methods], sentences)

        assert _collect_front_matter(contents, frozenset({5, 6})) == []


# ---------------------------------------------------------------------------
# TestApplyBoundaries
# ---------------------------------------------------------------------------


class TestApplyBoundaries:
    def _make_fm(self, text_ids: list[int], section_id: int = 1) -> list[PaperSentence]:
        return [
            PaperSentence(
                text_id=tid,
                text=f"Sentence {tid}.",
                section_id=section_id,
                paragraph_id=0,
            )
            for tid in text_ids
        ]

    def test_creates_abstract_and_intro_sections(self):
        """Boundaries create new sections and sentences are reassigned."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Abstract line 1.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Abstract line 2.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=2, text="Intro line.", section_id=1, paragraph_id=1),
            PaperSentence(text_id=3, text="Methods text.", section_id=2, paragraph_id=2),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        front_matter = [s for s in sentences if s.section_id == 1]

        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=0, section_type="abstract"),
                FrontMatterSegment(first_text_id=2, section_type="intro"),
            ]
        )
        applied = _apply_boundaries(contents, result, front_matter)

        assert applied is True

        # Both new sections should be in contents
        section_types = {s.section_type for s in contents.sections}
        assert CanonicalSection.ABSTRACT in section_types
        assert CanonicalSection.INTRODUCTION in section_types

        # Sentences should be reassigned
        abs_sec = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        intro_sec = next(
            s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION
        )
        assert sentences[0].section_id == abs_sec.section_id
        assert sentences[1].section_id == abs_sec.section_id
        assert sentences[2].section_id == intro_sec.section_id
        # Methods sentence unaffected
        assert sentences[3].section_id == 2
        # Implicitly created sections carry the "implicit" classification source.
        assert abs_sec.classification_source == "implicit"
        assert intro_sec.classification_source == "implicit"

    def test_explicit_intro_anchor_suppresses_only_duplicate_intro_segment(self):
        from types import SimpleNamespace

        unknown = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        introduction = PaperSection(2, "Introduction", 1, 0, CanonicalSection.INTRODUCTION)
        sentences = [
            PaperSentence(1, "Selected abstract one.", 1, 1, page_number=1),
            PaperSentence(2, "Selected abstract two.", 1, 2, page_number=1),
            PaperSentence(3, "Ambiguous selected prose.", 1, 3, page_number=1),
            PaperSentence(10, "Explicit introduction body.", 2, 4, page_number=2),
        ]
        contents = _make_contents([unknown, introduction], sentences)
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1, 2, 3}),
        )
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=3, section_type="intro"),
            ]
        )

        assert _apply_boundaries(contents, result, sentences[:3])

        abstract = next(
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.ABSTRACT
        )
        assert sentences[0].section_id == abstract.section_id
        assert sentences[1].section_id == abstract.section_id
        assert sentences[2].section_id == unknown.section_id
        assert [
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.INTRODUCTION
        ] == [introduction]

    def test_skips_duplicate_abstract(self):
        """Does not create abstract if one already exists."""
        existing_abs = PaperSection(
            section_id=1,
            header="Abstract",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.ABSTRACT,
        )
        unknown_sec = PaperSection(
            section_id=2,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        sentences = [
            PaperSentence(text_id=0, text="Abstract text.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Front matter.", section_id=2, paragraph_id=1),
        ]
        contents = _make_contents([existing_abs, unknown_sec], sentences)
        front_matter = [sentences[1]]  # only the unknown sentence

        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=1, section_type="abstract")]
        )
        applied = _apply_boundaries(contents, result, front_matter)

        # No new abstract created; existing one unchanged
        assert applied is False
        abstract_sections = [
            s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT
        ]
        assert len(abstract_sections) == 1
        assert abstract_sections[0].section_id == 1

    def test_rejects_invalid_text_ids(self):
        """Returns False when text_ids don't match front-matter."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Front matter.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        front_matter = [sentences[0]]

        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=99, section_type="abstract")  # invalid id
            ]
        )
        applied = _apply_boundaries(contents, result, front_matter)

        assert applied is False

    def test_rejects_non_ascending_text_ids(self):
        """Returns False when text_ids are not in ascending order."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="S0.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="S1.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=2, text="S2.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        front_matter = sentences[:]

        # first_text_ids are not ascending (5 then 3)
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=2, section_type="abstract"),
                FrontMatterSegment(first_text_id=0, section_type="intro"),
            ]
        )
        applied = _apply_boundaries(contents, result, front_matter)

        assert applied is False

    def test_rebuilds_sections_text(self):
        """sections_text is updated for old and new section IDs."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Abstract.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Methods text.", section_id=2, paragraph_id=1),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        front_matter = [sentences[0]]

        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=0, section_type="abstract")]
        )
        _apply_boundaries(contents, result, front_matter)

        abs_sec = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)

        # New abstract section should have text
        assert abs_sec.section_id in contents.sections_text
        assert "Abstract." in contents.sections_text[abs_sec.section_id]

        # Old section (id=1) lost all its sentences — should be empty or removed
        assert contents.sections_text.get(1, "") == ""

    def test_skips_keywords_and_metadata_segments(self):
        """keywords and metadata segments do not create new sections."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        methods_sec = PaperSection(
            section_id=2,
            header="Methods",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.METHODS,
        )
        sentences = [
            PaperSentence(text_id=0, text="Author affiliations.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Keywords: foo, bar.", section_id=1, paragraph_id=1),
        ]
        contents = _make_contents([title_sec, methods_sec], sentences)
        front_matter = sentences[:]

        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=0, section_type="metadata"),
                FrontMatterSegment(first_text_id=1, section_type="keywords"),
            ]
        )
        applied = _apply_boundaries(contents, result, front_matter)

        assert applied is False
        # No new sections were created
        assert len(contents.sections) == 2

    def test_empty_segments_returns_false(self):
        """FrontMatterResult with no segments returns False."""
        title_sec = PaperSection(
            section_id=1,
            header="Paper Title",
            level=0,
            parent_section_id=None,
            section_type=CanonicalSection.UNKNOWN,
        )
        sentences = [
            PaperSentence(text_id=0, text="Some text.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([title_sec], sentences)
        front_matter = sentences[:]

        result = FrontMatterResult(segments=[])
        applied = _apply_boundaries(contents, result, front_matter)
        assert applied is False

    def test_selected_ownership_rejects_boundary_from_adjacent_record(self):
        from types import SimpleNamespace

        title_sec = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        body_sec = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        selected = PaperSentence(1, "Selected record title.", 1, 1)
        adjacent = PaperSentence(2, "Adjacent record abstract.", 1, 2)
        contents = _make_contents([title_sec, body_sec], [selected, adjacent])
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1}),
        )
        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=2, section_type="abstract")]
        )

        applied = _apply_boundaries(contents, result, [selected, adjacent])

        assert applied is False
        assert adjacent.section_id == title_sec.section_id

    def test_selected_segment_never_mutates_unallowed_interior_id(self):
        from types import SimpleNamespace

        title_sec = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        body_sec = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        selected_start = PaperSentence(1, "Selected abstract.", 1, 1)
        adjacent_interior = PaperSentence(2, "Adjacent record evidence.", 1, 2)
        selected_intro = PaperSentence(3, "Selected introduction.", 1, 3)
        contents = _make_contents(
            [title_sec, body_sec], [selected_start, adjacent_interior, selected_intro]
        )
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1, 3}),
            allowed_section_ids=frozenset({1}),
        )
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=3, section_type="intro"),
            ]
        )

        assert _apply_boundaries(
            contents, result, [selected_start, adjacent_interior, selected_intro]
        )
        assert selected_start.section_id != title_sec.section_id
        assert adjacent_interior.section_id == title_sec.section_id
        assert selected_intro.section_id != title_sec.section_id

    def test_selected_segment_caps_unfiltered_input_at_first_real_body(self):
        from types import SimpleNamespace

        title_sec = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods_sec = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        selected_start = PaperSentence(1, "Selected abstract prose.", 1, 1, page_number=1)
        first_body = PaperSentence(3, "First real body row.", 2, 2, page_number=1)
        selected_spill = PaperSentence(
            4, "Selected title-section spill after body.", 1, 3, page_number=1
        )
        later_body = PaperSentence(10, "Later body row.", 2, 4, page_number=2)
        contents = _make_contents(
            [title_sec, methods_sec],
            [selected_start, first_body, selected_spill, later_body],
        )
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1, 4}),
        )
        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=1, section_type="abstract")]
        )

        assert _apply_boundaries(contents, result, [selected_start, selected_spill])
        assert selected_start.section_id != title_sec.section_id
        assert selected_spill.section_id == title_sec.section_id


# ---------------------------------------------------------------------------
# TestRebuildSectionsText
# ---------------------------------------------------------------------------


class TestRebuildSectionsText:
    def test_rebuilds_text_from_sentences(self):
        """Joining all sentences for affected section IDs."""
        sec = PaperSection(
            section_id=1,
            header="Abstract",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.ABSTRACT,
        )
        sentences = [
            PaperSentence(text_id=0, text="First.", section_id=1, paragraph_id=0),
            PaperSentence(text_id=1, text="Second.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([sec], sentences)
        # Corrupt the sections_text to verify it gets rebuilt
        contents.sections_text[1] = "stale data"

        _rebuild_sections_text(contents, {1})

        assert contents.sections_text[1] == "First. Second."

    def test_removes_entry_when_no_sentences(self):
        """An affected section with no sentences is removed from sections_text."""
        sec = PaperSection(
            section_id=1,
            header="Abstract",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.ABSTRACT,
        )
        sentences = [
            PaperSentence(text_id=0, text="Text in section 2.", section_id=2, paragraph_id=0),
        ]
        contents = _make_contents([sec], sentences)
        contents.sections_text[1] = "old text"

        _rebuild_sections_text(contents, {1})

        assert 1 not in contents.sections_text

    def test_invalidates_cached_dataframes(self):
        """sentences_df and text_df are cleared from __dict__."""
        sec = PaperSection(
            section_id=1,
            header="Intro",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.INTRODUCTION,
        )
        sentences = [
            PaperSentence(text_id=0, text="Hello.", section_id=1, paragraph_id=0),
        ]
        contents = _make_contents([sec], sentences)
        # Force the cached properties into __dict__
        _ = contents.sentences_df
        _ = contents.text_df
        assert "sentences_df" in contents.__dict__
        assert "text_df" in contents.__dict__

        _rebuild_sections_text(contents, {1})

        assert "sentences_df" not in contents.__dict__
        assert "text_df" not in contents.__dict__


# ---------------------------------------------------------------------------
# TestDetectImplicitSections
# ---------------------------------------------------------------------------


class TestDetectImplicitSections:
    """Orchestrator-level tests for detect_implicit_sections() with mocked LLM."""

    @staticmethod
    def _selected_resolution(*candidates):
        from bibr.extract.front_matter import FrontMatterBlock, FrontMatterResolution

        selected_ids = tuple(candidate.candidate_id for candidate in candidates)
        allowed_text_ids = frozenset(
            text_id for candidate in candidates for text_id in candidate.text_ids
        )
        allowed_section_ids = frozenset(
            candidate.section_id for candidate in candidates if candidate.section_id is not None
        )
        return FrontMatterResolution(
            candidates=candidates,
            blocks=(
                FrontMatterBlock(
                    block_id="selected",
                    candidate_ids=selected_ids,
                    title_candidate_ids=(),
                ),
            ),
            selected_block_id="selected",
            selection_method="test",
            reason_flags=(),
            allowed_text_ids=allowed_text_ids,
            allowed_section_ids=allowed_section_ids,
        )

    @staticmethod
    def _candidate(
        candidate_id,
        reading_order,
        section_id,
        text_ids,
        raw_text,
        *,
        roles=frozenset(),
        region_label="text",
    ):
        from bibr.extract.front_matter import FrontMatterCandidate

        return FrontMatterCandidate(
            candidate_id=candidate_id,
            source_kind="paragraph",
            reading_order=reading_order,
            page=1,
            bbox=None,
            region_label=region_label,
            font_size=None,
            font_bold=None,
            section_id=section_id,
            text_ids=tuple(text_ids),
            paragraph_id=reading_order,
            raw_text=raw_text,
            normalized_text=raw_text.casefold(),
            roles=frozenset(roles),
        )

    def _make_standard_contents(self) -> PaperContents:
        """Contents with a title section, a Methods body section, and front-matter sentences."""
        sections = [
            PaperSection(
                section_id=0,
                header="Root",
                level=0,
                parent_section_id=None,
                section_type=CanonicalSection.UNKNOWN,
            ),
            PaperSection(
                section_id=1,
                header="Paper Title",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.UNKNOWN,
            ),
            PaperSection(
                section_id=2,
                header="Method",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.METHODS,
            ),
        ]
        sentences = [
            PaperSentence(
                text_id=1, text="Abstract text.", section_id=1, paragraph_id=1, page_number=1
            ),
            PaperSentence(
                text_id=2, text="More abstract.", section_id=1, paragraph_id=2, page_number=1
            ),
            PaperSentence(
                text_id=3, text="Intro here.", section_id=1, paragraph_id=3, page_number=1
            ),
            PaperSentence(
                text_id=4, text="More intro.", section_id=1, paragraph_id=4, page_number=2
            ),
            PaperSentence(text_id=5, text="Method.", section_id=2, paragraph_id=5, page_number=2),
        ]
        return _make_contents(sections, sentences, detected_title="Paper Title")

    def test_skips_when_both_exist(self):
        """When both ABSTRACT and INTRODUCTION already exist, function is a no-op."""
        sections = [
            PaperSection(
                section_id=0,
                header="Root",
                level=0,
                parent_section_id=None,
                section_type=CanonicalSection.UNKNOWN,
            ),
            PaperSection(
                section_id=1,
                header="Abstract",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.ABSTRACT,
            ),
            PaperSection(
                section_id=2,
                header="Introduction",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.INTRODUCTION,
            ),
            PaperSection(
                section_id=3,
                header="Methods",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.METHODS,
            ),
        ]
        sentences = [
            PaperSentence(
                text_id=1, text="Abstract text.", section_id=1, paragraph_id=1, page_number=1
            ),
            PaperSentence(
                text_id=2, text="Intro text.", section_id=2, paragraph_id=2, page_number=1
            ),
            PaperSentence(
                text_id=3, text="Methods text.", section_id=3, paragraph_id=3, page_number=2
            ),
        ]
        contents = _make_contents(sections, sentences)

        initial_section_count = len(contents.sections)

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm", new_callable=AsyncMock
        ) as mock_detect:
            asyncio.run(detect_implicit_sections(contents))

        # LLM should never be called
        mock_detect.assert_not_called()
        # No new sections created
        assert len(contents.sections) == initial_section_count

    def test_falls_back_when_too_few_sentences(self):
        """When front-matter has < 2 sentences, uses positional fallback (no LLM)."""
        sections = [
            PaperSection(
                section_id=0,
                header="Root",
                level=0,
                parent_section_id=None,
                section_type=CanonicalSection.UNKNOWN,
            ),
            PaperSection(
                section_id=1,
                header="Paper Title",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.UNKNOWN,
            ),
            PaperSection(
                section_id=2,
                header="Methods",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.METHODS,
            ),
        ]
        # Only one page-1 sentence in the unknown/title section — front-matter < 2
        sentences = [
            PaperSentence(
                text_id=1,
                text="Only abstract sentence.",
                section_id=1,
                paragraph_id=1,
                page_number=1,
            ),
            PaperSentence(
                text_id=2, text="Methods text.", section_id=2, paragraph_id=2, page_number=2
            ),
        ]
        contents = _make_contents(sections, sentences, detected_title="Paper Title")

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm", new_callable=AsyncMock
        ) as mock_detect:
            asyncio.run(detect_implicit_sections(contents))

        # LLM must not be called since front-matter is too small
        mock_detect.assert_not_called()

        # Positional fallback should have created an Abstract section
        section_types = {s.section_type for s in contents.sections}
        assert CanonicalSection.ABSTRACT in section_types
        abs_sec = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        assert abs_sec.classification_source == "positional"

    def test_uses_llm_result(self):
        """LLM result is applied: both Abstract and Introduction sections are created."""
        contents = self._make_standard_contents()

        llm_result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=3, section_type="intro"),
            ]
        )

        mock_client = MagicMock()
        mock_client.close = AsyncMock()

        with patch("bibr.clients.llm.LLMClient", return_value=mock_client):
            with patch(
                "bibr.structure.implicit_sections._detect_via_llm",
                new_callable=AsyncMock,
                return_value=llm_result,
            ) as mock_detect:
                asyncio.run(detect_implicit_sections(contents))

        # LLM was called once
        mock_detect.assert_called_once()

        # Both implicit sections must have been created
        section_types = {s.section_type for s in contents.sections}
        assert CanonicalSection.ABSTRACT in section_types
        assert CanonicalSection.INTRODUCTION in section_types

        # Sentences 1 and 2 → Abstract; sentences 3 and 4 → Introduction
        abs_sec = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        intro_sec = next(
            s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION
        )

        sent_by_id = {s.text_id: s for s in contents.sentences}
        assert sent_by_id[1].section_id == abs_sec.section_id
        assert sent_by_id[2].section_id == abs_sec.section_id
        assert sent_by_id[3].section_id == intro_sec.section_id
        assert sent_by_id[4].section_id == intro_sec.section_id
        # Methods sentence unaffected
        assert sent_by_id[5].section_id == 2

    def test_falls_back_on_llm_failure(self):
        """When _detect_via_llm returns None (LLM failure), the positional abstract fallback runs.

        The real _detect_via_llm catches all exceptions internally and returns None on
        failure, so we mock it to return None to simulate that failure path.
        """
        contents = self._make_standard_contents()

        mock_client = MagicMock()
        mock_client.close = AsyncMock()

        with patch("bibr.clients.llm.LLMClient", return_value=mock_client):
            with patch(
                "bibr.structure.implicit_sections._detect_via_llm",
                new_callable=AsyncMock,
                return_value=None,
            ):
                asyncio.run(detect_implicit_sections(contents))

        # Positional fallback should have created an Abstract section
        section_types = {s.section_type for s in contents.sections}
        assert CanonicalSection.ABSTRACT in section_types

    def test_adjacent_existing_abstract_cannot_suppress_selected_unknown_rows(self):
        from types import SimpleNamespace

        sections = [
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "Selected Paper", 1, 0, CanonicalSection.UNKNOWN),
            PaperSection(2, "Adjacent Abstract", 1, 0, CanonicalSection.ABSTRACT),
            PaperSection(3, "Introduction", 1, 0, CanonicalSection.INTRODUCTION),
        ]
        sentences = [
            PaperSentence(1, "Selected abstract one.", 1, 1, page_number=1),
            PaperSentence(2, "Selected abstract two.", 1, 2, page_number=1),
            PaperSentence(9, "Adjacent abstract.", 2, 9, page_number=1),
            PaperSentence(10, "Selected body anchor.", 3, 10, page_number=2),
        ]
        contents = _make_contents(sections, sentences, detected_title="Selected Paper")
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1, 2}),
            allowed_section_ids=frozenset({1}),
        )
        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=1, section_type="abstract")]
        )
        client = MagicMock()

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new_callable=AsyncMock,
            return_value=result,
        ) as detect:
            asyncio.run(detect_implicit_sections(contents, llm_client=client))

        detect.assert_awaited_once()
        selected_abstract = next(
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.ABSTRACT and section.section_id != 2
        )
        assert sentences[0].section_id == selected_abstract.section_id
        assert sentences[1].section_id == selected_abstract.section_id
        assert sentences[2].section_id == 2

    def test_unselected_evidence_never_reaches_implicit_llm(self):
        from types import SimpleNamespace

        sections = [
            PaperSection(1, "Selected Paper", 1, 0, CanonicalSection.UNKNOWN),
            PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS),
        ]
        sentences = [
            PaperSentence(1, "Selected front matter one.", 1, 1, page_number=1),
            PaperSentence(2, "Selected front matter two.", 1, 2, page_number=1),
            PaperSentence(3, "Adjacent record evidence.", 1, 3, page_number=1),
            PaperSentence(10, "Selected body anchor.", 2, 10, page_number=2),
        ]
        contents = _make_contents(sections, sentences, detected_title="Selected Paper")
        contents.front_matter_resolution = SimpleNamespace(
            selected_block_id="selected",
            allowed_text_ids=frozenset({1, 2}),
            allowed_section_ids=frozenset({1}),
        )
        client = MagicMock()

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new_callable=AsyncMock,
            return_value=FrontMatterResult(segments=[]),
        ) as detect:
            asyncio.run(detect_implicit_sections(contents, llm_client=client))

        llm_front_matter = detect.await_args.args[1]
        assert {sentence.text_id for sentence in llm_front_matter} == {1, 2}

    def test_preserves_owned_abstract_before_explicit_introduction(self):
        sections = [
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "The Llama 3 Herd of Models", 1, 0, CanonicalSection.UNKNOWN),
            PaperSection(
                2,
                "Abstract",
                1,
                0,
                CanonicalSection.ABSTRACT,
                classification_source="exact_alias",
            ),
            PaperSection(
                3,
                "1 Introduction",
                1,
                0,
                CanonicalSection.INTRODUCTION,
                classification_source="exact_alias",
            ),
        ]
        sentences = [
            PaperSentence(1, "The Llama 3 Herd of Models", 1, 1, page_number=1),
            PaperSentence(3, "Modern artificial intelligence systems are rapidly", 2, 3, 1),
            PaperSentence(4, "becoming a part of everyday life.", 2, 3, 1),
            PaperSentence(5, "Date: April 18, 2024", 2, 4, page_number=1),
            PaperSentence(6, "Website: https://llama.meta.com", 2, 5, page_number=1),
            PaperSentence(10, "In recent years, large language models have", 3, 6, 1),
        ]
        contents = _make_contents(
            sections,
            sentences,
            detected_title="The Llama 3 Herd of Models",
        )
        abstract = self._candidate(
            "abstract",
            1,
            2,
            (3, 4),
            f"{sentences[1].text} {sentences[2].text}",
            roles={"abstract"},
            region_label="abstract",
        )
        date = self._candidate(
            "date",
            2,
            2,
            (5,),
            sentences[3].text,
            roles={"metadata"},
        )
        website = self._candidate(
            "website",
            3,
            2,
            (6,),
            sentences[4].text,
            roles={"metadata"},
        )
        contents.front_matter_resolution = self._selected_resolution(abstract, date, website)
        client = MagicMock()

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new_callable=AsyncMock,
        ) as detect:
            asyncio.run(detect_implicit_sections(contents, llm_client=client))

        detect.assert_not_awaited()
        assert sentences[1].section_id == 2
        assert sentences[2].section_id == 2
        assert not any(
            section.section_type == CanonicalSection.INTRODUCTION
            and section.classification_source == "implicit"
            for section in contents.sections
        )

    def test_owned_abstract_does_not_hide_unlabelled_introduction(self):
        sections = [
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(
                1,
                "Abstract",
                1,
                0,
                CanonicalSection.ABSTRACT,
                classification_source="exact_alias",
            ),
            PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS),
        ]
        sentences = [
            PaperSentence(1, "This paper presents a new model.", 1, 1, page_number=1),
            PaperSentence(2, "It improves several benchmarks.", 1, 1, page_number=1),
            PaperSentence(3, "Published: July 2026", 1, 2, page_number=1),
            PaperSentence(4, "Language models are widely used.", 1, 3, page_number=1),
            PaperSentence(5, "Prior work established this setting.", 1, 4, page_number=1),
            PaperSentence(10, "We trained the model for ten epochs.", 2, 5, page_number=2),
        ]
        contents = _make_contents(sections, sentences)
        abstract = self._candidate(
            "abstract",
            1,
            1,
            (1, 2),
            f"{sentences[0].text} {sentences[1].text}",
            roles={"abstract"},
            region_label="abstract",
        )
        metadata = self._candidate(
            "metadata",
            2,
            1,
            (3,),
            sentences[2].text,
            roles={"metadata"},
        )
        intro_one = self._candidate("intro-1", 3, 1, (4,), sentences[3].text)
        intro_two = self._candidate("intro-2", 4, 1, (5,), sentences[4].text)
        contents.front_matter_resolution = self._selected_resolution(
            abstract,
            metadata,
            intro_one,
            intro_two,
        )
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=3, section_type="metadata"),
                FrontMatterSegment(first_text_id=4, section_type="intro"),
            ]
        )
        client = MagicMock()

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new_callable=AsyncMock,
            return_value=result,
        ) as detect:
            asyncio.run(detect_implicit_sections(contents, llm_client=client))

        llm_front_matter = detect.await_args.args[1]
        assert [sentence.text_id for sentence in llm_front_matter] == [3, 4, 5]
        assert sentences[0].section_id == 1
        assert sentences[1].section_id == 1
        intro_section = next(
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.INTRODUCTION
        )
        assert sentences[3].section_id == intro_section.section_id
        assert sentences[4].section_id == intro_section.section_id

    def test_shared_abstract_section_does_not_create_selected_existing_type(self):
        from bibr.extract.front_matter import (
            FrontMatterBlock,
            FrontMatterCandidate,
            FrontMatterResolution,
        )

        sections = [
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "Shared Abstract", 1, 0, CanonicalSection.ABSTRACT),
            PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS),
        ]
        sentences = [
            PaperSentence(1, "Selected Paper", 1, 1, page_number=1),
            PaperSentence(2, "Selected abstract prose.", 1, 2, page_number=1),
            PaperSentence(9, "Adjacent record abstract.", 1, 9, page_number=1),
            PaperSentence(10, "Selected body anchor.", 2, 10, page_number=2),
        ]
        contents = _make_contents(sections, sentences, detected_title="Selected Paper")

        def candidate(candidate_id, order, text_id, text, roles, region_label):
            return FrontMatterCandidate(
                candidate_id=candidate_id,
                source_kind="paragraph",
                reading_order=order,
                page=1,
                bbox=None,
                region_label=region_label,
                font_size=None,
                font_bold=None,
                section_id=1,
                text_ids=(text_id,),
                paragraph_id=order,
                raw_text=text,
                normalized_text=text.casefold(),
                roles=frozenset(roles),
            )

        title_candidate = candidate("title", 1, 1, "Selected Paper", {"title"}, "doc_title")
        selected_prose = candidate("selected-prose", 2, 2, sentences[1].text, set(), "text")
        adjacent_abstract = candidate(
            "adjacent-abstract", 3, 9, sentences[2].text, {"abstract"}, "abstract"
        )
        resolution = FrontMatterResolution(
            candidates=(title_candidate, selected_prose, adjacent_abstract),
            blocks=(
                FrontMatterBlock(
                    block_id="selected",
                    candidate_ids=(title_candidate.candidate_id, selected_prose.candidate_id),
                    title_candidate_ids=(title_candidate.candidate_id,),
                ),
            ),
            selected_block_id="selected",
            selection_method="test",
            reason_flags=(),
            allowed_text_ids=frozenset({1, 2}),
            allowed_section_ids=frozenset({1}),
        )
        contents.front_matter_resolution = resolution
        result = FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=2, section_type="abstract")]
        )
        client = MagicMock()

        assert CanonicalSection.ABSTRACT not in _owned_section_types(contents, resolution)
        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new_callable=AsyncMock,
            return_value=result,
        ) as detect:
            asyncio.run(detect_implicit_sections(contents, llm_client=client))

        detect.assert_awaited_once()
        selected_abstract = next(
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.ABSTRACT and section.section_id != 1
        )
        assert sentences[1].section_id == selected_abstract.section_id
        assert sentences[2].section_id == 1
        from bibr.structure.implicit_sections import select_abstract_span

        assert select_abstract_span(contents, resolution).text_ids == (2,)


class TestBoundedPositionalAbstract:
    @pytest.mark.parametrize(
        "terminal_type", [CanonicalSection.REFERENCES, CanonicalSection.ENDNOTE]
    )
    def test_back_matter_alone_does_not_authorize_positional_fallback(self, terminal_type):
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        terminal = PaperSection(2, "Back matter", 1, 0, terminal_type)
        sentences = [
            PaperSentence(1, "Opening prose.", 1, 1, page_number=1),
            PaperSentence(20, "Back matter record.", 2, 2, page_number=5),
        ]
        contents = _make_contents([title, terminal], sentences)

        _apply_positional_abstract_fallback(contents)

        assert all(s.section_type != CanonicalSection.ABSTRACT for s in contents.sections)
        assert sentences[0].section_id == title.section_id

    @pytest.mark.parametrize(
        "body_type",
        [
            CanonicalSection.INTRODUCTION,
            CanonicalSection.METHODS,
            CanonicalSection.RESULTS,
            CanonicalSection.DISCUSSION,
        ],
    )
    def test_level_zero_imrad_does_not_authorize_positional_fallback(self, body_type):
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        container = PaperSection(2, "Container", 0, 0, body_type)
        sentences = [
            PaperSentence(1, "Opening prose.", 1, 1, page_number=1),
            PaperSentence(20, "Container prose.", 2, 2, page_number=2),
        ]
        contents = _make_contents([title, container], sentences)

        _apply_positional_abstract_fallback(contents)

        assert all(
            section.section_type != CanonicalSection.ABSTRACT for section in contents.sections
        )
        assert sentences[0].section_id == title.section_id

    def test_positional_body_anchor_and_mutation_are_selected_id_scoped(self):
        from bibr.extract.front_matter import (
            FrontMatterBlock,
            FrontMatterCandidate,
            FrontMatterResolution,
        )
        from bibr.structure.implicit_sections import select_abstract_span

        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(3, "Adjacent body anchor.", 2, 1, page_number=1),
            PaperSentence(5, "Selected abstract prose.", 1, 2, page_number=1),
            PaperSentence(6, "Adjacent title-section prose.", 1, 3, page_number=1),
            PaperSentence(10, "Selected body anchor.", 2, 4, page_number=2),
        ]
        contents = _make_contents([title, methods], sentences)
        candidate = FrontMatterCandidate(
            candidate_id="selected-prose",
            source_kind="paragraph",
            reading_order=1,
            page=1,
            bbox=None,
            region_label="text",
            font_size=None,
            font_bold=None,
            section_id=1,
            text_ids=(5,),
            paragraph_id=2,
            raw_text=sentences[1].text,
            normalized_text=sentences[1].text.casefold(),
            roles=frozenset(),
        )
        resolution = FrontMatterResolution(
            candidates=(candidate,),
            blocks=(
                FrontMatterBlock(
                    block_id="selected",
                    candidate_ids=(candidate.candidate_id,),
                    title_candidate_ids=(),
                ),
            ),
            selected_block_id="selected",
            selection_method="test",
            reason_flags=(),
            allowed_text_ids=frozenset({5}),
            allowed_section_ids=frozenset({1}),
        )
        contents.front_matter_resolution = resolution

        _apply_positional_abstract_fallback(contents)

        abstract = next(
            section
            for section in contents.sections
            if section.section_type == CanonicalSection.ABSTRACT
        )
        assert sentences[1].section_id == abstract.section_id
        assert sentences[2].section_id == title.section_id
        assert select_abstract_span(contents, resolution).text_ids == (5,)

    def test_straddled_selected_block_stops_before_first_body_across_all_consumers(self):
        from bibr.extract.front_matter import (
            FrontMatterBlock,
            FrontMatterCandidate,
            FrontMatterResolution,
        )
        from bibr.models import PaperMetadata
        from bibr.pipeline.stages.post_parse import _finalize_abstract_and_keywords
        from bibr.structure.implicit_sections import select_abstract_span

        def make_case():
            title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
            methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
            sentences = [
                PaperSentence(1, "Selected abstract prose.", 1, 1, page_number=1),
                PaperSentence(3, "First real body row.", 2, 2, page_number=1),
                PaperSentence(4, "Selected title-section spill after body.", 1, 3, page_number=1),
                PaperSentence(10, "Later body row.", 2, 4, page_number=2),
            ]
            contents = _make_contents([title, methods], sentences)

            def candidate(candidate_id, reading_order, text_id, *, roles=frozenset()):
                sentence = next(row for row in sentences if row.text_id == text_id)
                return FrontMatterCandidate(
                    candidate_id=candidate_id,
                    source_kind="paragraph",
                    reading_order=reading_order,
                    page=sentence.page_number,
                    bbox=None,
                    region_label="text",
                    font_size=None,
                    font_bold=None,
                    section_id=sentence.section_id,
                    text_ids=(text_id,),
                    paragraph_id=sentence.paragraph_id,
                    raw_text=sentence.text,
                    normalized_text=sentence.text.casefold(),
                    roles=frozenset(roles),
                )

            first = candidate("selected-first", 1, 1)
            spill = candidate("selected-spill", 2, 4, roles={"abstract"})
            resolution = FrontMatterResolution(
                candidates=(first, spill),
                blocks=(
                    FrontMatterBlock(
                        block_id="selected",
                        candidate_ids=(first.candidate_id, spill.candidate_id),
                        title_candidate_ids=(),
                    ),
                ),
                selected_block_id="selected",
                selection_method="test",
                reason_flags=(),
                allowed_text_ids=frozenset({1, 4}),
                allowed_section_ids=frozenset({1}),
            )
            contents.front_matter_resolution = resolution
            return contents, sentences, title, resolution

        llm_contents, llm_sentences, llm_title, llm_resolution = make_case()
        llm_front_matter = _collect_front_matter(llm_contents, llm_resolution.allowed_text_ids)

        assert _first_body_text_id(llm_contents, after_text_id=1) == 3
        assert [sentence.text_id for sentence in llm_front_matter] == [1]
        assert CanonicalSection.ABSTRACT not in _owned_section_types(llm_contents, llm_resolution)
        assert _apply_boundaries(
            llm_contents,
            FrontMatterResult(
                segments=[FrontMatterSegment(first_text_id=1, section_type="abstract")]
            ),
            llm_front_matter,
        )
        assert llm_sentences[0].section_id != llm_title.section_id
        assert llm_sentences[2].section_id == llm_title.section_id
        assert select_abstract_span(llm_contents, llm_resolution).text_ids == (1,)
        llm_metadata = PaperMetadata(doi="10.1/x", title="Paper Title", abstract="")
        _finalize_abstract_and_keywords(llm_contents, llm_metadata, resolution=llm_resolution)
        assert llm_metadata.abstract == "Selected abstract prose."

        positional_contents, positional_sentences, positional_title, positional_resolution = (
            make_case()
        )
        _apply_positional_abstract_fallback(positional_contents)

        assert positional_sentences[0].section_id != positional_title.section_id
        assert positional_sentences[2].section_id == positional_title.section_id
        assert select_abstract_span(positional_contents, positional_resolution).text_ids == (1,)
        positional_metadata = PaperMetadata(doi="10.1/x", title="Paper Title", abstract="")
        _finalize_abstract_and_keywords(
            positional_contents,
            positional_metadata,
            resolution=positional_resolution,
        )
        assert positional_metadata.abstract == "Selected abstract prose."

    def test_first_real_body_sentence_is_hard_upper_bound(self):
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(1, "Bounded abstract prose.", 1, 1, page_number=1),
            PaperSentence(3, "The study sampled 50 people.", 2, 2, page_number=1),
            PaperSentence(4, "Title-section spill after body.", 1, 3, page_number=1),
        ]
        contents = _make_contents([title, methods], sentences)

        _apply_positional_abstract_fallback(contents)

        abstract = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        assert sentences[0].section_id == abstract.section_id
        assert sentences[1].section_id == methods.section_id
        assert sentences[2].section_id == title.section_id

    def test_page_less_native_input_does_not_raise_and_still_selects(self):
        """DOCX/JATS/HTML/ePub parses set page_number=None on every sentence:
        min() over those raised TypeError, and a page equality test would
        exclude every candidate."""
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(1, "Bounded abstract prose.", 1, 1, page_number=None),
            PaperSentence(3, "The study sampled 50 people.", 2, 2, page_number=None),
            PaperSentence(4, "Title-section spill after body.", 1, 3, page_number=None),
        ]
        contents = _make_contents([title, methods], sentences)

        _apply_positional_abstract_fallback(contents)

        abstract = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        assert sentences[0].section_id == abstract.section_id
        assert sentences[2].section_id == title.section_id

    def test_sliced_parse_takes_only_the_first_processed_page(self):
        """Under ``--pages 5-9`` the first page the parse saw is page 5; title
        text on the next page is not abstract."""
        title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN)
        methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS)
        sentences = [
            PaperSentence(1, "Bounded abstract prose.", 1, 1, page_number=5),
            PaperSentence(2, "Running text on the next page.", 1, 2, page_number=6),
            PaperSentence(3, "The study sampled 50 people.", 2, 3, page_number=6),
        ]
        contents = _make_contents([title, methods], sentences)

        _apply_positional_abstract_fallback(contents)

        abstract = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
        assert [s.section_id for s in sentences] == [
            abstract.section_id,
            title.section_id,
            methods.section_id,
        ]

    def test_bloated_abstract_is_retained_and_its_source_noted(self, caplog):
        abstract = PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT)
        intro = PaperSection(2, "Introduction", 1, 0, CanonicalSection.INTRODUCTION)
        sentences = [
            PaperSentence(1, "A" * 1800, 1, 1, page_number=1),
            PaperSentence(2, "B" * 1800, 1, 2, page_number=2),
            PaperSentence(3, "Body.", 2, 3, page_number=2),
        ]
        contents = _make_contents([abstract, intro], sentences, detected_title=None)

        with caplog.at_level("INFO", logger="bibr.structure.implicit_sections"):
            _trim_bloated_abstract(contents)

        assert [sentence.section_id for sentence in sentences[:2]] == [1, 1]
        assert contents.sections_text[1] == f"{'A' * 1800} {'B' * 1800}"
        assert "section_id=1" in caplog.text
        assert "text_ids=(1, 2)" in caplog.text


# ---------------------------------------------------------------------------
# A manuscript prints its title again over the introduction
# ---------------------------------------------------------------------------

_AGAIN = "Reading and Memory in Two Small Towns After the War"
_OLDER = "Books and Memory in Two Small Towns Before the War"
_PROSE = [
    "People in small towns read more than one would think from the size of their libraries.",
    "Two of these towns lent us the lists of their readers for the years after the war.",
    "We ask what these lists say about the memory of the readers and of the towns themselves.",
]


def _manuscript(*sections: tuple[str, CanonicalSection, list[str]]) -> PaperContents:
    rows = [(number, text) for number, section in enumerate(sections, 1) for text in section[2]]
    return _make_contents(
        [
            PaperSection(0, "", 0, None),
            *(
                PaperSection(n, header, 1, 0, kind)
                for n, (header, kind, _) in enumerate(sections, 1)
            ),
        ],
        [PaperSentence(n, text, section, n) for n, (section, text) in enumerate(rows, 1)],
        detected_title=next(name for name, kind, _ in sections if kind == CanonicalSection.TITLE),
    )


_TITLE_PAGE = (_AGAIN, CanonicalSection.TITLE, ["Jane Doe"])
_ABSTRACT = ("Abstract", CanonicalSection.ABSTRACT, _PROSE[:1])
_OVER_TEXT = (_AGAIN, CanonicalSection.UNKNOWN, _PROSE)


@pytest.mark.parametrize(
    "sections",
    [
        [_TITLE_PAGE, _ABSTRACT, _OVER_TEXT],
        [_TITLE_PAGE, _ABSTRACT, (_AGAIN.replace("Two", "the Two"), *_OVER_TEXT[1:])],
        # An abstract without a heading has the title above it, too.
        [_TITLE_PAGE, _OVER_TEXT, _OVER_TEXT],
        # "Methods" or "Limitations" can be a word in a heading above the introduction.
        [("Our Methods", CanonicalSection.METHODS, ["Jane Doe"]), (*_TITLE_PAGE[:2], _PROSE)]
        + [_OVER_TEXT],
        [(*_TITLE_PAGE[:2], _PROSE), ("Limitations", CanonicalSection.DISCUSSION, _PROSE[:1])]
        + [_OVER_TEXT],
        # A part of the introduction can have the name of the paper.
        [_TITLE_PAGE, _ABSTRACT, _OVER_TEXT, ("Two towns", CanonicalSection.UNKNOWN, _PROSE)]
        + [_OVER_TEXT],
        # A line above or below the title was read as a part of it.
        [(f"Submitted for review {_AGAIN}", *_TITLE_PAGE[1:]), _ABSTRACT, _OVER_TEXT],
        [(f"{_AGAIN} This version was not reviewed", *_TITLE_PAGE[1:]), _ABSTRACT, _OVER_TEXT],
        # The last line of the title was not read as one on the first page.
        [_TITLE_PAGE, _ABSTRACT, (f"{_AGAIN} and in the Years Before It", *_OVER_TEXT[1:])],
        [(*_TITLE_PAGE[:2], _PROSE), ("Keywords", CanonicalSection.KEYWORDS, [])]
        + [(f"{_AGAIN} and in the Years Before It", *_OVER_TEXT[1:])],
        # The title page is newer than the text.
        [_TITLE_PAGE, _ABSTRACT, (_OLDER, *_OVER_TEXT[1:])],
        # A quotation can stand over the text, and an address in it.
        [_TITLE_PAGE, _ABSTRACT, (*_OVER_TEXT[:2], ["Books were bread.", "Mary Roe", *_PROSE])],
        [_TITLE_PAGE, _ABSTRACT, (*_OVER_TEXT[:2], [*_PROSE, *_PROSE, "Write to a@example.org."])],
    ],
)
def test_the_text_below_the_title_printed_again_is_the_introduction(sections):
    contents = _manuscript(*sections)
    introduce_below_repeated_title(contents)
    found = [s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION]
    assert [(s.section_id, s.header, s.header_is_synthetic) for s in found] == [
        (3, "Introduction", True)
    ]


@pytest.mark.parametrize(
    "sections",
    [
        [_TITLE_PAGE, _OVER_TEXT],  # this can be the abstract
        [_ABSTRACT, (_AGAIN, CanonicalSection.TITLE, _PROSE)],
        # The authors below the title.
        [_TITLE_PAGE, _ABSTRACT, (_AGAIN, CanonicalSection.UNKNOWN, ["Jane Doe", "Mary Roe"])],
        [_TITLE_PAGE, _ABSTRACT, (*_OVER_TEXT[:2], ["Write to jane@example.org.", *_PROSE])],
        [_TITLE_PAGE, _ABSTRACT, ("Reading in Towns", CanonicalSection.UNKNOWN, _PROSE)],
        [_TITLE_PAGE, _ABSTRACT, ("Reading and Memory", CanonicalSection.UNKNOWN, _PROSE)],
        [("Reading and Memory", *_TITLE_PAGE[1:]), _ABSTRACT, _OVER_TEXT],
        # A heading of the text can have the words of the title, too.
        [_TITLE_PAGE, _ABSTRACT, ("Two towns", CanonicalSection.UNKNOWN, _PROSE)]
        + [(_OLDER, *_OVER_TEXT[1:])],
        [_TITLE_PAGE, _ABSTRACT, ("Reading and Memory of Four Men in Two Towns", *_OVER_TEXT[1:])],
        [("Reading in Two Towns", *_TITLE_PAGE[1:]), _ABSTRACT]
        + [("Reading in Towns", CanonicalSection.UNKNOWN, _PROSE)],
        *(
            [_TITLE_PAGE, _ABSTRACT, ("A part of the study", kind, _PROSE), _OVER_TEXT]
            for kind in (
                CanonicalSection.METHODS,
                CanonicalSection.RESULTS,
                CanonicalSection.REFERENCES,
            )
        ),
        [
            _TITLE_PAGE,
            _ABSTRACT,
            _OVER_TEXT,
            ("1. Introduction", CanonicalSection.INTRODUCTION, _PROSE),
        ],
    ],
)
def test_other_text_is_not_named_the_introduction(sections):
    contents = _manuscript(*sections)
    headers = [section.header for section in contents.sections]
    introduce_below_repeated_title(contents)
    assert [section.header for section in contents.sections] == headers


def test_the_introduction_below_the_title_is_named_before_the_records_are_told_apart():
    """The title printed again began a second record, and the first one's authors were lost."""
    from bibr.pipeline.stages.post_parse import _classify_sections

    # The abstract can have a part on its methods.
    parts = [(name, CanonicalSection.UNKNOWN, _PROSE[:1]) for name in ("Background", "Methods")]
    contents = _manuscript(
        _TITLE_PAGE, _ABSTRACT, *parts, ("Keywords", CanonicalSection.KEYWORDS, []), _OVER_TEXT
    )
    asyncio.run(_classify_sections(contents, None, True, None))
    assert [(section.header, section.section_type) for section in contents.sections[1:]] == [
        (_AGAIN, CanonicalSection.TITLE),
        *((name, CanonicalSection.ABSTRACT) for name in ("Abstract", "Background", "Methods")),
        ("Keywords", CanonicalSection.KEYWORDS),
        ("Introduction", CanonicalSection.INTRODUCTION),
    ]


# ---------------------------------------------------------------------------
# Implicit sections leave the list in document order for the sanity pass
# ---------------------------------------------------------------------------


def _normalize(contents: PaperContents) -> None:
    """Run post-parse normalization: implicit detection, then both enforce_* passes."""
    from bibr.config import GlobalSettings
    from bibr.pipeline.stages.post_parse import _normalize_section_structure

    class _Client:
        def _cap_input(self, text):
            return text

        async def close(self):
            pass

    asyncio.run(
        _normalize_section_structure(
            contents,
            False,
            _Client(),
            "hash",
            settings=GlobalSettings(),
        )
    )


class TestSectionsStayInDocumentOrder:
    def test_implicit_sections_leave_empty_parent_headings_in_place(self):
        """Headings without prose of their own (the root, the emptied title,
        numbered parents) used to sort behind References; the sanity pass then
        saw Methods/Results after References and reset it to UNKNOWN."""
        sections = [
            PaperSection(0, "", 0, None),
            PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
            PaperSection(2, "2 Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
            PaperSection(3, "2.1 Participants", 2, 2, CanonicalSection.METHODS, 1.0, "exact_alias"),
            PaperSection(4, "3 Results", 1, 0, CanonicalSection.RESULTS, 1.0, "exact_alias"),
            PaperSection(5, "3.1 Main effect", 2, 4, CanonicalSection.UNKNOWN),
            PaperSection(6, "4 Discussion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
            PaperSection(7, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
            PaperSection(10, "Appendix", 1, 0, CanonicalSection.APPENDIX, 1.0, "exact_alias"),
        ]
        sentences = [
            PaperSentence(1, "Summary sentence one.", 1, 1, page_number=1),
            PaperSentence(2, "Summary sentence two.", 1, 1, page_number=1),
            PaperSentence(3, "Background prose one.", 1, 2, page_number=1),
            PaperSentence(4, "Background prose two.", 1, 2, page_number=1),
            PaperSentence(5, "We recruited 40 adults.", 3, 3, page_number=2),
            PaperSentence(6, "The effect was large.", 5, 4, page_number=3),
            PaperSentence(7, "We discuss it.", 6, 5, page_number=4),
            PaperSentence(8, "Smith, J. (2020).", 7, 6, page_number=5),
            PaperSentence(9, "Extra tables.", 10, 7, page_number=6),
        ]
        contents = _make_contents(sections, sentences)
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=3, section_type="intro"),
            ]
        )

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new=AsyncMock(return_value=result),
        ):
            _normalize(contents)

        assert [(s.section_id, s.header, s.section_type) for s in contents.sections] == [
            (0, "", CanonicalSection.UNKNOWN),
            (1, "Paper Title", CanonicalSection.TITLE),
            (11, "Abstract", CanonicalSection.ABSTRACT),
            (12, "Introduction", CanonicalSection.INTRODUCTION),
            (2, "2 Method", CanonicalSection.METHODS),
            (3, "2.1 Participants", CanonicalSection.METHODS),
            (4, "3 Results", CanonicalSection.RESULTS),
            (5, "3.1 Main effect", CanonicalSection.UNKNOWN),
            (6, "4 Discussion", CanonicalSection.DISCUSSION),
            (7, "References", CanonicalSection.REFERENCES),
            (10, "Appendix", CanonicalSection.APPENDIX),
        ]
        references = next(s for s in contents.sections if s.section_id == 7)
        assert references.classification_score == 1.0

    def test_synthesized_sections_go_before_an_empty_heading_after_the_title(self):
        """A "Method" heading with no prose of its own and flat subsections
        stays behind the Abstract and Introduction cut from the title's text;
        ahead of them, the sanity pass would read the Abstract as coming after
        the Methods and reset it."""
        sections = [
            PaperSection(0, "", 0, None),
            PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
            PaperSection(2, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
            PaperSection(3, "Participants", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
            PaperSection(4, "Procedure", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
            PaperSection(5, "Results", 1, 0, CanonicalSection.RESULTS, 1.0, "exact_alias"),
            PaperSection(6, "Discussion", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
            PaperSection(7, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
        ]
        sentences = [
            PaperSentence(1, "Summary sentence one.", 1, 1, page_number=1),
            PaperSentence(2, "Summary sentence two.", 1, 1, page_number=1),
            PaperSentence(3, "Background prose one.", 1, 2, page_number=1),
            PaperSentence(4, "Background prose two.", 1, 2, page_number=1),
            PaperSentence(5, "We recruited 40 adults.", 3, 3, page_number=2),
            PaperSentence(6, "They read a vignette.", 4, 4, page_number=2),
            PaperSentence(7, "The effect was null.", 5, 5, page_number=3),
            PaperSentence(8, "We discuss it.", 6, 6, page_number=3),
            PaperSentence(9, "Smith, J. (2020).", 7, 7, page_number=4),
        ]
        contents = _make_contents(sections, sentences)
        result = FrontMatterResult(
            segments=[
                FrontMatterSegment(first_text_id=1, section_type="abstract"),
                FrontMatterSegment(first_text_id=3, section_type="intro"),
            ]
        )

        with patch(
            "bibr.structure.implicit_sections._detect_via_llm",
            new=AsyncMock(return_value=result),
        ):
            _normalize(contents)

        assert [(s.section_id, s.header) for s in contents.sections] == [
            (0, ""),
            (1, "Paper Title"),
            (8, "Abstract"),
            (9, "Introduction"),
            (2, "Method"),
            (3, "Participants"),
            (4, "Procedure"),
            (5, "Results"),
            (6, "Discussion"),
            (7, "References"),
        ]
        abstract = contents.sections[2]
        assert (
            abstract.section_type,
            abstract.classification_source,
            abstract.classification_score > 0,
        ) == (CanonicalSection.ABSTRACT, "implicit", True)
        assert {s.section_id for s in sentences[:2]} == {8}


@pytest.mark.parametrize(
    "heading, section_type, score, keeps_its_rows",
    [
        ("OSSERVAZIONE PERSONALE", CanonicalSection.ABSTRACT, 0.9, True),
        # No alias and no model guess: the heading is printed all the same.
        ("OSSERVAZIONE PERSONALE", CanonicalSection.UNKNOWN, 0.0, True),
        # A masthead label opens no text of its own, nor does the title printed
        # again or a section without a heading.
        ("ARTICLE HISTORY", CanonicalSection.UNKNOWN, 0.0, False),
        ("Paper Title", CanonicalSection.UNKNOWN, 0.0, False),
        ("", CanonicalSection.UNKNOWN, 0.0, False),
    ],
)
def test_implicit_intro_stops_at_a_printed_heading_section(
    heading, section_type, score, keeps_its_rows
):
    """A case report's "OSSERVAZIONE PERSONALE" keeps its rows (#108).

    The selected front-matter record reached up to the first body anchor
    ("DISCUSSIONE E CONCLUSIONI"), so the implicit Introduction took the rows
    of the printed case-presentation section before it and left it empty.
    """
    from types import SimpleNamespace

    title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    case = PaperSection(2, heading, 1, 0, section_type, score, "model" if score else None)
    discussion = PaperSection(
        3, "DISCUSSIONE", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"
    )
    sentences = [
        PaperSentence(1, "Sotto il profilo tassonomico l'accordo e recente.", 1, 1, page_number=2),
        PaperSentence(2, "Si tratta di neoplasia polmonare primitiva.", 1, 2, page_number=2),
        PaperSentence(3, "Paziente di 46 anni, fumatore.", 2, 3, page_number=3),
        PaperSentence(4, "Fu sottoposto a lobectomia.", 2, 4, page_number=4),
        PaperSentence(10, "L'osservazione descritta e tipica.", 3, 5, page_number=5),
    ]
    contents = _make_contents([title, case, discussion], sentences)
    contents.front_matter_resolution = SimpleNamespace(
        selected_block_id="selected", allowed_text_ids=frozenset({1, 2, 3, 4})
    )
    result = FrontMatterResult(segments=[FrontMatterSegment(first_text_id=1, section_type="intro")])

    assert _apply_boundaries(contents, result, sentences[:4])

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    case_id = 2 if keeps_its_rows else intro.section_id
    assert [s.section_id for s in sentences[:4]] == [*[intro.section_id] * 2, *[case_id] * 2]


def test_implicit_abstract_goes_on_under_an_untyped_heading():
    """A structured abstract without an "Abstract" heading: "Setting" is a part of it."""
    sections = [
        PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
        PaperSection(2, "Setting", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "We asked whether home visits lower readmissions.", 1, 1, 1),
        PaperSentence(2, "The study took place in four hospitals.", 2, 2, 1),
        PaperSentence(3, "We used the records of all four.", 3, 3, 1),
    ]
    contents = _make_contents(sections, sentences)
    result = FrontMatterResult(
        segments=[FrontMatterSegment(first_text_id=1, section_type="abstract")]
    )

    assert _apply_boundaries(contents, result, sentences[:2])

    assert [s.section_id for s in sentences] == [4, 4, 3]


@pytest.mark.parametrize(
    "note",
    [
        [
            "Corresponding Author: A. Author, Department of Psychology, Some University",
            "E-mail: a.author@example.org",
        ],
        [
            "Corresponding",
            "Author: A. Author, Department of Psychology, Some University",
            "E-mail: a.author@example.org",
        ],
    ],
    ids=["one_line_label", "label_broken_after_first_word"],
)
def test_author_note_between_the_opening_paragraphs_stays_out_of_the_introduction(note):
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    kw = PaperSection(2, "Keywords", 1, 0, CanonicalSection.KEYWORDS, 1.0, "exact_alias")
    methods = PaperSection(3, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    opening = [_prose(n, "attention") for n in range(1, 4)]
    texts = [
        "attention, memory, open data",
        *opening,
        *note,
        "of the earlier account.",
        _prose(4, "memory"),
    ]
    pages = [1] * (1 + len(opening) + len(note)) + [2, 2]
    sentences = [
        PaperSentence(i + 1, text, 2, i + 1, page_number=page)
        for i, (text, page) in enumerate(zip(texts, pages, strict=True))
    ]
    sentences.append(
        PaperSentence(len(texts) + 1, "Participants were recruited online.", 3, 99, page_number=2)
    )
    contents = _make_contents([kw, methods], sentences)

    _apply_positional_intro_fallback(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    by_text = {s.text: s.section_id for s in sentences}
    assert [by_text[text] for text in note] == [2] * len(note)
    assert [by_text[text] for text in opening] == [intro.section_id] * 3
    # The page turn does not end the introduction: the sentence the note cut goes on.
    assert by_text["of the earlier account."] == intro.section_id
    assert by_text[_prose(4, "memory")] == intro.section_id


def test_a_sentence_about_corresponding_authors_is_not_an_author_note():
    from bibr.structure.implicit_sections import _author_note_rows

    rows = [
        PaperSentence(
            1,
            "Corresponding authors were contacted for the raw data of each study.",
            2,
            1,
            page_number=1,
        ),
        PaperSentence(2, "E-mail reminders were sent after two weeks.", 2, 2, page_number=1),
    ]
    assert _author_note_rows(rows) == set()


def test_positional_intro_fallback_splits_headingless_intro_from_abstract_and_keywords():
    """Standard mode splits headingless Introduction prose appended to ABSTRACT
    (when front_tagger already bounded the abstract) or KEYWORDS."""
    from types import SimpleNamespace

    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    abs_text = (
        "North Africa has a complex demographic history of migrations across the Sahara "
        "and Mediterranean coast. We analyzed 399 autosomal single nucleotide polymorphisms "
        "across 65 populations to characterize genetic diversity in Tunisia."
    )
    title = PaperSection(1, "Genetic Variation in Tunisia", 1, 0, CanonicalSection.TITLE, 1.0, "t")
    abstract = PaperSection(2, "ABSTRACT", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias")
    methods = PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    sentences = [
        PaperSentence(
            1,
            "North Africa has a complex demographic history of migrations across the Sahara and Mediterranean coast.",
            2,
            1,
            page_number=1,
        ),
        PaperSentence(
            2,
            "We analyzed 399 autosomal single nucleotide polymorphisms across 65 populations to characterize genetic diversity in Tunisia.",
            2,
            2,
            page_number=1,
        ),
        PaperSentence(3, "Keywords: Tunisia, genetics, polymorphisms", 2, 3, page_number=1),
        PaperSentence(
            4,
            "Situated at the northern tip of the African continent, Tunisia bridges the Maghreb and the Levant.",
            2,
            4,
            page_number=1,
        ),
        PaperSentence(
            5,
            "Archaeological records demonstrate repeated waves of settlement since the Paleolithic period.",
            2,
            5,
            page_number=1,
        ),
        PaperSentence(
            6,
            "Prior mitochondrial and Y-chromosome studies revealed substantial Berber and Eurasian ancestry.",
            2,
            6,
            page_number=2,
        ),
        PaperSentence(7, "DNA was extracted from blood samples.", 3, 7, page_number=2),
    ]
    contents = _make_contents([title, abstract, methods], sentences)
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(abstract=abs_text)
    )

    _apply_positional_intro_fallback(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences[:3]] == [2, 2, 2]
    assert [s.section_id for s in sentences[3:6]] == [intro.section_id] * 3
    assert sentences[6].section_id == 3

    # Keywords-stuffed headingless intro (e.g. SAGE Psychological Science).
    kw = PaperSection(2, "Keywords", 1, 0, CanonicalSection.KEYWORDS, 1.0, "exact_alias")
    kw_sents = [
        PaperSentence(
            1, "risk perception, individual differences, modeling, 5G", 2, 1, page_number=1
        ),
        PaperSentence(2, "Received 9/30/20; Revision accepted 2/4/21", 2, 2, page_number=1),
        PaperSentence(
            3,
            "In the complex modern world, people are confronted with novel risks at an ever-increasing pace.",
            2,
            3,
            page_number=1,
        ),
        PaperSentence(
            4,
            "Some of these constitute pure downside risks and almost exclusively imply substantial societal losses.",
            2,
            4,
            page_number=1,
        ),
        PaperSentence(
            5,
            "Yet many novel technological risks also reflect opportunities for individuals and society at large.",
            2,
            5,
            page_number=1,
        ),
        PaperSentence(6, "Participants completed a survey.", 3, 6, page_number=2),
    ]
    contents_kw = _make_contents([title, kw, methods], kw_sents)
    _apply_positional_intro_fallback(contents_kw)

    intro_kw = next(
        s for s in contents_kw.sections if s.section_type == CanonicalSection.INTRODUCTION
    )
    assert [s.section_id for s in kw_sents[:2]] == [2, 2]
    assert [s.section_id for s in kw_sents[2:5]] == [intro_kw.section_id] * 3
    assert kw_sents[5].section_id == 3


def _prose(n: int, topic: str) -> str:
    return (
        f"Earlier work on {topic} number {n} left several open questions about the mechanism, "
        "and the present study was designed to address them directly."
    )


def test_abstract_ends_at_its_closing_words_not_at_words_it_shares():
    """A mid-abstract sentence that shares "to", "in" and "its" with the abstract's
    last words does not end the abstract; the introduction after it is split off."""
    from bibr.structure.implicit_sections import _split_abstract_tail_for_intro

    abstract = [
        "Differentiation of skeletal muscle is tied to mitochondrial biogenesis in its early phase.",
        "Copper is delivered to the matrix by a carrier in its phosphate transport role.",
        "We deleted the carrier in myoblasts to test its contribution to differentiation in culture.",
        "Loss of the carrier impaired myotube survival, likely due to its role in providing copper to COX.",
    ]
    intro = [_prose(i, "copper homeostasis") for i in range(4)]
    sentences = [PaperSentence(i + 1, text, 2, i + 1) for i, text in enumerate(abstract + intro)]

    tail = _split_abstract_tail_for_intro(sentences, " ".join(abstract))

    assert [sent.text_id for sent in tail] == [5, 6, 7, 8]


def test_chinese_introduction_without_a_heading_behind_the_keywords():
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    keywords = [
        "幽门螺杆菌；胃癌；危险因素；队列研究",
        "基金项目：国家自然科学基金资助项目（82073643）；北京市自然科学基金资助项目（7212010）。",
        "[作者简介] 李四（1995－），女，江苏苏州人，博士研究生，研究方向为消化系统肿瘤的流行病学。",
    ]
    opening = [
        "胃癌是全球常见的恶性肿瘤之一，我国每年新发病例约占全球的四成以上，疾病负担十分沉重，防治形势严峻。",
        "幽门螺杆菌感染是胃癌最重要的危险因素，多数非贲门部位的胃癌与其感染有关，根除治疗可以降低发病的风险。",
        "然而，部分患者在成功根除幽门螺杆菌之后仍会发生胃癌，其原因尚不清楚，相关的危险因素也很少得到研究。",
        "既往研究多为单中心的回顾性分析，样本量较小，随访时间也较短，因此各项研究之间的结论并不完全一致。",
        "此外，这些研究大多没有考虑萎缩性胃炎和肠上皮化生的程度，而两者都被认为与胃癌的发生有密切的关系。",
        "本研究对根除治疗成功的患者进行长期随访，分析胃癌发生的危险因素，为制订随访和筛查的策略提供依据。",
    ]
    rows = [*keywords, *opening, "选取某院收治的患者为研究对象。"]
    contents = _make_contents(
        [
            PaperSection(1, "根除后胃癌的危险因素", 1, 0, CanonicalSection.TITLE, 1.0, "t"),
            PaperSection(2, "关键词", 1, 0, CanonicalSection.KEYWORDS, 1.0, "exact_alias"),
            PaperSection(3, "1 资料与方法", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
        ],
        [
            PaperSentence(i, text, 3 if i == len(rows) else 2, i, page_number=1)
            for i, text in enumerate(rows, start=1)
        ],
    )

    _apply_positional_intro_fallback(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.text for s in contents.sentences if s.section_id == intro.section_id] == opening


def test_positional_intro_fallback_reads_every_abstract_section():
    """An "In Brief" blurb typed as abstract does not hide the Abstract that carries
    the unheaded introduction."""
    from types import SimpleNamespace

    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    abstract = [
        "Quantitative proteomics of tissue needs a reference that spans the proteome of every sample.",
        "We built a labelled standard from five cell lines and measured tumours against the mixture.",
        "The standard quantified most proteins in cells and tissues under physiological conditions.",
    ]
    brief = PaperSection(2, "In Brief", 1, 0, CanonicalSection.ABSTRACT, 0.8, "model")
    main = PaperSection(3, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias")
    methods = PaperSection(4, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    sentences = [
        PaperSentence(1, "A labelled standard lets tumours be compared across batches.", 2, 1),
        *(PaperSentence(i + 2, text, 3, i + 2) for i, text in enumerate(abstract)),
        *(PaperSentence(i + 5, _prose(i, "isotope labelling"), 3, i + 5) for i in range(3)),
        PaperSentence(8, "Cells were grown in labelled medium.", 4, 8),
    ]
    contents = _make_contents([brief, main, methods], sentences)
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(abstract=" ".join(abstract))
    )

    _apply_positional_intro_fallback(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences] == [2, 3, 3, 3, *[intro.section_id] * 3, 4]


def _topical_intro_contents(heading: str, source: str):
    from types import SimpleNamespace

    abstract = [
        "Social media use has been linked to anxiety in adolescents across several national surveys.",
        "We surveyed two thousand students and modelled family environment as a mediating factor.",
        "Family environment mediated the association and suggests a target for school programmes.",
    ]
    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, heading, 1, 0, CanonicalSection.INTRODUCTION, 0.9, source),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        *(PaperSentence(i + 1, text, 1, i + 1) for i, text in enumerate(abstract)),
        *(PaperSentence(i + 4, _prose(i, "adolescent anxiety"), 1, i + 4) for i in range(3)),
        PaperSentence(7, "Three hypotheses follow from the dualistic account of use.", 2, 7),
        PaperSentence(8, "Students completed the survey in class.", 3, 8),
    ]
    contents = _make_contents(sections, sentences)
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(abstract=" ".join(abstract))
    )
    return contents, sentences


@pytest.mark.parametrize("source_type", [CanonicalSection.ABSTRACT, CanonicalSection.KEYWORDS])
def test_intro_tail_keeps_rows_outside_the_selected_record(source_type):
    from bibr.extract.front_matter import FrontMatterResolution
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    contents, sentences = _topical_intro_contents("Literature review", "model")
    if source_type == CanonicalSection.KEYWORDS:
        contents.sections[0].section_type = source_type
        contents.sections[0].header = "Keywords"
        for sent in sentences[:3]:
            sent.text = "adolescents, anxiety"
    # An adjacent record shares the same section as the selected opening.
    other = PaperSentence(7, _prose(4, "another topic"), 1, 7)
    for sent in sentences[6:]:
        sent.text_id += 1
    sentences.insert(6, other)
    contents.front_matter_resolution = FrontMatterResolution(
        candidates=(),
        blocks=(),
        selected_block_id="selected",
        selection_method="test",
        reason_flags=(),
        allowed_text_ids=frozenset(range(1, 7)),
        allowed_section_ids=frozenset({1}),
    )

    _apply_positional_intro_fallback(contents)

    intro = next(s for s in contents.sections if s.header_is_synthetic)
    assert [s.section_id for s in sentences[3:6]] == [intro.section_id] * 3
    assert other.section_id == 1


@pytest.mark.parametrize(
    "heading, source",
    [
        ("Literature review and hypotheses", "model"),
        ("Theoretical background", "alias_prior"),
        ("The dualistic model of passion", "llm"),
    ],
)
def test_unheaded_opening_is_split_before_a_topical_intro_heading(heading, source):
    """A topical heading the model typed as introductory follows the opening
    paragraphs; they are still split off the Abstract, also through detection's
    early exit for papers that have both section types."""
    contents, sentences = _topical_intro_contents(heading, source)

    _normalize(contents)

    intros = [s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION]
    synthetic = next(s for s in intros if s.header_is_synthetic)
    assert [s.section_id for s in sentences[:3]] == [1, 1, 1]
    assert [s.section_id for s in sentences[3:6]] == [synthetic.section_id] * 3
    assert sentences[6].section_id == 2
    assert [s.section_id for s in contents.sections].index(synthetic.section_id) == 1


@pytest.mark.parametrize(
    "heading, source",
    [
        ("Introduction", "exact_alias"),
        ("1 | Background", "substring_alias"),
        ("Background and aims", "model"),
        ("2. Introduction to the study", "llm"),
        ("Introduction", "positional"),
        ("Opening", None),
    ],
)
def test_prose_under_the_abstract_stays_when_an_introduction_is_printed(heading, source):
    """With a printed Introduction the text after the abstract is an author
    summary or a significance statement, not the introduction."""
    contents, sentences = _topical_intro_contents(heading, source)

    _normalize(contents)

    assert [s.section_id for s in sentences] == [1, 1, 1, 1, 1, 1, 2, 3]


def test_child_of_a_printed_introduction_counts_as_printed():
    from bibr.structure.implicit_sections import _has_opening_introduction

    printed = PaperSection(
        2, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"
    )
    child = PaperSection(
        3, "Earlier studies", 2, 2, CanonicalSection.INTRODUCTION, 0.9, "parent_context"
    )
    topical = PaperSection(
        4, "Related work", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"
    )
    orphan = PaperSection(
        5, "Earlier studies", 2, 4, CanonicalSection.INTRODUCTION, 0.9, "parent_context"
    )

    def has(sections, row_section):
        return _has_opening_introduction(
            _make_contents(
                sections, [PaperSentence(1, "Some text of the section.", row_section, 1)]
            )
        )

    assert has([printed, child], 3)
    assert not has([topical, orphan], 4)
    assert not has([topical, orphan], 5)
    assert not has([printed, child], 9)  # neither holds text


def test_an_introduction_of_a_later_study_is_not_the_articles_opening():
    """Experiment 2's "Introduction" comes after Method text; the opening under
    the Keywords is still split off. An "Overview" part-heading before the
    Method does not stand for the opening either."""
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    sections = [
        PaperSection(1, "Keywords", 1, 0, CanonicalSection.KEYWORDS, 1.0, "exact_alias"),
        PaperSection(2, "Overview", 2, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
        PaperSection(3, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
        PaperSection(4, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "moral choice, harm aversion, trade-offs", 1, 1),
        *(PaperSentence(i + 2, _prose(i, "harm aversion"), 1, 2) for i in range(3)),
        PaperSentence(5, "Four studies test the account.", 2, 3),
        PaperSentence(6, "Participants read one dilemma.", 3, 4),
        PaperSentence(7, "The second experiment varies the stakes.", 4, 5),
    ]
    contents = _make_contents(sections, sentences)

    _apply_positional_intro_fallback(contents)

    synthetic = next(s for s in contents.sections if s.header_is_synthetic)
    assert synthetic.section_type == CanonicalSection.INTRODUCTION
    assert [s.section_id for s in sentences] == [1, *[synthetic.section_id] * 3, 2, 3, 4]


def _author_note_contents(*, tail_page=2, before_type=CanonicalSection.KEYWORDS):
    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Keywords", 1, 0, before_type, 1.0, "exact_alias"),
        PaperSection(
            3, "Corresponding Author:", 1, 0, CanonicalSection.FOOTNOTE, 1.0, "exact_alias"
        ),
        PaperSection(4, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]

    def row(text_id, text, section_id, paragraph_id, page):
        return PaperSentence(text_id, text, section_id, paragraph_id, page_number=page)

    sentences = [
        row(1, "People forget most of what they read within a week.", 1, 1, 1),
        row(2, "memory, forgetting, reconsolidation", 2, 2, 1),
        row(3, "Received 9/8/14; Revision accepted 3/27/15", 2, 2, 1),
        *(row(i + 4, _prose(i, "memory reconsolidation"), 2, 3, 1) for i in range(3)),
        row(
            7,
            "Emily A. Holmes, Cognition and Brain Sciences Unit, 15 Chaucer Rd., Cambridge",
            3,
            4,
            1,
        ),
        row(8, "E-mail: emily.holmes@example.org", 3, 4, 1),
        # The sentence the note cut ends in the note's own block, on the next
        # page. Its cited year must not read as a telephone number.
        row(9, "around the world (World Health Organization, 2013).", 3, 4, tail_page),
        *(row(i + 10, _prose(i, "intrusive memories"), 3, 5, tail_page) for i in range(3)),
        row(13, "Participants were recruited from the community.", 4, 6, 3),
    ]
    return _make_contents(sections, sentences), sentences


def test_text_after_a_page_foot_author_note_returns_to_the_section_it_cut():
    """The introduction that continues on page 2 leaves the "Corresponding Author"
    note and, with the opening paragraphs, becomes the implicit Introduction."""
    contents, sentences = _author_note_contents()

    _normalize(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences[:3]] == [1, 2, 2]
    assert [s.section_id for s in sentences[3:6]] == [intro.section_id] * 3
    assert [s.section_id for s in sentences[6:8]] == [3, 3]
    assert [s.section_id for s in sentences[8:12]] == [intro.section_id] * 4
    assert sentences[12].section_id == 4
    assert "emily.holmes" in contents.sections_text[3]
    assert "intrusive memories" not in contents.sections_text[3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tail_page": 1},  # same page: still the note's own block
        {"before_type": CanonicalSection.REFERENCES},  # an end-matter note interrupts nothing
    ],
)
def test_author_note_keeps_text_that_is_not_a_resumed_body(kwargs):
    from bibr.structure.implicit_sections import resume_body_after_floats

    contents, sentences = _author_note_contents(**kwargs)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences[6:12]] == [3] * 6


def test_author_note_keeps_contact_lines_that_run_onto_the_next_page():
    from bibr.structure.implicit_sections import resume_body_after_floats

    contents, sentences = _author_note_contents()
    for sent, text in zip(
        sentences[8:12],
        [
            "Department of Psychology, University of Somewhere, 12 Long Road, 1012 AB Amsterdam, The Netherlands.",
            "Telephone +31 20 555 0100; e-mail s.author@example.org for requests about the materials.",
            "The second author can be reached at the Institute of Cognition, 4 Short Street, Leiden.",
            "Requests for the stimuli should be addressed to the first author at the address above.",
        ],
        strict=True,
    ):
        sent.text = text

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences[6:12]] == [3] * 6


def _summary_box_contents(
    *, cut="In all of the earlier studies, the participants", opening=3, opening_page=2
):
    """Page 2 of an article that opens without a heading: the left column ends
    mid-sentence, a summary box heads the right column, the text goes on under it."""
    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Keywords", 1, 0, CanonicalSection.KEYWORDS, 1.0, "exact_alias"),
        PaperSection(
            3, "Statement of Relevance", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"
        ),
        PaperSection(4, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]

    def row(text_id, text, section_id, paragraph_id, page):
        return PaperSentence(text_id, text, section_id, paragraph_id, page_number=page)

    sentences = [
        row(1, "People want to know what might have been, even when it hurts.", 1, 1, 1),
        row(2, "information seeking, regret, decision making", 2, 2, 1),
        *(
            row(i + 3, _prose(i, "counterfactual curiosity"), 2, 3, opening_page)
            for i in range(opening)
        ),
        row(6, cut, 2, 3, opening_page),
        # The box: one paragraph, complete in itself.
        row(7, "Why is it that people want to know what might have been?", 3, 4, 2),
        row(8, "This research shows that the wish is strong enough to cost them money.", 3, 4, 2),
        # Under the box the column picks the sentence up again.
        row(9, "were able to choose whether to see the forgone option.", 3, 5, 2),
        *(row(i + 10, _prose(i, "forgone outcomes"), 3, 6, 2) for i in range(3)),
        row(13, "Participants were recruited from the community.", 4, 7, 3),
    ]
    return _make_contents(sections, sentences), sentences


@pytest.mark.parametrize("opening_page", [2, 1])  # the box may head the next page
def test_text_under_a_summary_box_returns_to_the_sentence_the_box_cut(opening_page):
    contents, sentences = _summary_box_contents(opening_page=opening_page)

    _normalize(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences[:2]] == [1, 2]
    assert [s.section_id for s in sentences[2:6]] == [intro.section_id] * 4
    assert [s.section_id for s in sentences[6:8]] == [3, 3]
    assert [s.section_id for s in sentences[8:12]] == [intro.section_id] * 4
    assert "forgone" not in contents.sections_text[3]


@pytest.mark.parametrize(
    "kwargs",
    [
        # The column ended on a full sentence: nothing says where the box ends.
        {"cut": "In all of the earlier studies, the participants saw the forgone option."},
        # Only the keywords come before the box: its second paragraph is its own.
        {"opening": 0, "cut": "curiosity, counterfactual thinking and information avoidance"},
    ],
)
def test_summary_box_keeps_its_paragraphs_without_a_cut_sentence(kwargs):
    from bibr.structure.implicit_sections import resume_body_after_floats

    contents, sentences = _summary_box_contents(**kwargs)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences if s.text_id in range(7, 13)] == [3] * 6


def test_the_abstract_printed_under_an_in_brief_box_is_not_a_summary_box():
    """A page that sets "In Brief" and "Highlights" above the abstract: the
    section that prints the abstract is the abstract, and the opening paragraphs
    that follow it become the Introduction."""
    from types import SimpleNamespace

    abstract = [
        "The gut microbiota produces metabolites that change how histone proteins are marked.",
        "We built an internal standard that makes rare marks measurable in small tissue samples.",
        "The method now allows these marks to be compared across healthy and diseased tissue.",
    ]
    sections = [
        PaperSection(1, "In Brief", 1, 0, CanonicalSection.ABSTRACT, 0.8, "model"),
        PaperSection(2, "Highlights", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(3, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(4, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]

    def row(text_id, text, section_id, paragraph_id, page):
        return PaperSentence(text_id, text, section_id, paragraph_id, page_number=page)

    sentences = [
        row(1, "A new standard makes rare histone marks measurable.", 1, 1, 1),
        *(row(i + 2, _prose(i, "histone marks"), 2, 2 + i, 1) for i in range(3)),
        row(5, "Microbiota depletion shifts the marks toward acetylation", 2, 5, 1),
        *(row(i + 6, text, 3, 6, 2) for i, text in enumerate(abstract)),
        *(row(i + 9, _prose(i, "chromatin"), 3, 7 + i, 2) for i in range(4)),
        row(13, "Mice were housed under standard conditions.", 4, 11, 3),
    ]
    contents = _make_contents(sections, sentences)
    contents.front_tagger_result = SimpleNamespace(
        title_keywords=SimpleNamespace(abstract=" ".join(abstract))
    )

    _normalize(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences[5:8]] == [3, 3, 3]
    assert [s.section_id for s in sentences[8:12]] == [intro.section_id] * 4
    assert "chromatin" not in contents.sections_text[2]


def test_structured_abstract_parts_are_not_summary_boxes():
    from bibr.structure.implicit_sections import resume_body_after_floats

    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Methods", 2, 1, CanonicalSection.ABSTRACT, 0.9, "parent_context"),
        PaperSection(3, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "Background: little is known about the long-term course of", 1, 1, 1),
        PaperSentence(
            2, "We followed 200 adults for ten years after their first episode.", 2, 2, 1
        ),
        *(PaperSentence(i + 3, _prose(i, "relapse"), 2, 3, 1) for i in range(4)),
        PaperSentence(7, "Depression is common and often returns.", 3, 4, 1),
    ]
    contents = _make_contents(sections, sentences)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 2, 2, 2, 3]


def test_a_section_that_does_not_print_the_abstract_has_no_abstract_tail():
    """A summary box shares the abstract's words, not its sentences: there is no
    end of the abstract to find in it."""
    from bibr.structure.implicit_sections import _split_abstract_tail_for_intro

    abstract = (
        "People seek information about forgone outcomes even when it brings regret. "
        "In six experiments, participants paid to learn what they would have won. "
        "Curiosity about counterfactual outcomes outweighed the regret it produced."
    )
    box = [
        "Participants in six experiments paid to learn about forgone outcomes.",
        "Curiosity about counterfactual information outweighed regret, even when it brings regret.",
        "People seek what they would have won, and the regret it produced, in counterfactual outcomes.",
    ]
    rows = [PaperSentence(i + 1, text, 1, 1) for i, text in enumerate(box)]
    rows += [PaperSentence(i + 4, _prose(i, "decision making"), 1, 2) for i in range(4)]

    assert _split_abstract_tail_for_intro(rows, abstract) == []
    printed = [PaperSentence(i + 1, text, 1, 1) for i, text in enumerate(abstract.split(". "))]
    printed += [PaperSentence(i + 4, _prose(i, "decision making"), 1, 2) for i in range(4)]
    assert [s.text_id for s in _split_abstract_tail_for_intro(printed, abstract)] == [4, 5, 6, 7]


def test_positional_abstract_inserts_before_methods_skips_byline_and_promotes_page2_intro():
    from bibr.paper import enforce_section_sanity
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    sentences = [
        PaperSentence(1, "Alice Smith1,2, Bob Jones3", 1, 1, page_number=1),
        PaperSentence(
            2,
            "Background summary of the clinical trial conducted across multiple clinics in Europe.",
            1,
            2,
            page_number=1,
        ),
        PaperSentence(
            3,
            "We evaluated response rates across 200 adults receiving treatment over 12 weeks.",
            1,
            2,
            page_number=1,
        ),
        PaperSentence(4, "*email: alice@example.org", 1, 3, page_number=1),
        *(
            PaperSentence(5 + i, _prose(i, "clinical follow-up"), 1, 4 + i, page_number=2)
            for i in range(4)
        ),
        PaperSentence(9, "Participants completed questionnaires.", 2, 10, page_number=2),
    ]
    contents = _make_contents([title, methods], sentences)

    _apply_positional_abstract_fallback(contents)
    _apply_positional_intro_fallback(contents)
    enforce_section_sanity(contents.sections)

    types_in_order = [(s.section_type, s.header) for s in contents.sections if s.level > 0]
    assert types_in_order[0][0] == CanonicalSection.TITLE
    assert CanonicalSection.ABSTRACT in [t for t, _ in types_in_order]
    assert CanonicalSection.INTRODUCTION in [t for t, _ in types_in_order]
    assert types_in_order.index((CanonicalSection.ABSTRACT, "Abstract")) < types_in_order.index(
        (CanonicalSection.METHODS, "Methods")
    )
    assert sentences[0].section_id == title.section_id
    assert sentences[3].section_id == title.section_id
    abs_sec = next(s for s in contents.sections if s.section_type == CanonicalSection.ABSTRACT)
    intro_sec = next(
        s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION
    )
    assert [sentences[1].section_id, sentences[2].section_id] == [abs_sec.section_id] * 2
    assert all(s.section_id == intro_sec.section_id for s in sentences[4:8])


def test_commentary_without_methods_abstains_positional_abstract_and_demotes_synthetic_abstract():
    from bibr.pipeline.stages.post_parse import _gate_non_imrad_section_types
    from bibr.structure.implicit_sections import (
        _apply_positional_intro_fallback,
        _demote_synthetic_non_imrad_abstract,
    )

    title = PaperSection(1, "Commentary Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    syn_abs = PaperSection(
        2,
        "Abstract",
        1,
        0,
        CanonicalSection.ABSTRACT,
        0.9,
        "exact_alias",
        header_is_synthetic=True,
    )
    later = PaperSection(3, "System positioning", 1, 0, CanonicalSection.INTRODUCTION, 0.7, "model")
    refs = PaperSection(4, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias")
    sentences = [
        PaperSentence(
            1,
            "Access to primary care remains uneven across regions affecting 690 million people1.",
            2,
            1,
            page_number=1,
        ),
        PaperSentence(
            2,
            "Recent reforms aimed to strengthen clinics in rural districts2,3.",
            2,
            1,
            page_number=1,
        ),
        PaperSentence(
            3,
            "Further policy coordination is still required across municipal authorities4.",
            2,
            1,
            page_number=1,
        ),
        PaperSentence(4, "Local clinics coordinate patient referrals.", 3, 2, page_number=2),
        PaperSentence(5, "1. World Health Organization. Report 2022.", 4, 3, page_number=3),
    ]
    contents = _make_contents([title, syn_abs, later, refs], sentences)

    assert _demote_synthetic_non_imrad_abstract(contents) is True
    assert syn_abs.section_type == CanonicalSection.INTRODUCTION
    _gate_non_imrad_section_types(contents.sections, "commentary", review_body=True)
    assert later.section_type == CanonicalSection.DISCUSSION

    # Positional abstract fallback also abstains when no Methods/Results & inline citations exist.
    title2 = PaperSection(1, "Commentary Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    disc2 = PaperSection(2, "Policy implications", 1, 0, CanonicalSection.DISCUSSION, 0.8, "model")
    sents2 = [
        PaperSentence(i + 1, _prose(i, "care outcomes")[:-1] + "1.", 1, 1 + i, page_number=1)
        for i in range(4)
    ] + [PaperSentence(5, "Policy reform remains urgent.", 2, 10, page_number=2)]
    contents2 = _make_contents([title2, disc2], sents2)
    _apply_positional_abstract_fallback(contents2)
    assert all(s.section_type != CanonicalSection.ABSTRACT for s in contents2.sections)
    _apply_positional_intro_fallback(contents2)
    assert any(s.section_type == CanonicalSection.INTRODUCTION for s in contents2.sections)


def test_resume_body_recovers_disjoint_abstract_run_and_early_limitations_box():
    from bibr.structure.implicit_sections import resume_body_after_floats

    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "1. Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
        PaperSection(
            3,
            "Strengths and limitations of this study",
            1,
            0,
            CanonicalSection.DISCUSSION,
            1.0,
            "exact_alias",
        ),
        PaperSection(4, "2. Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "Brief abstract sentence one.", 1, 1, page_number=1),
        PaperSentence(2, "This study examines how preventive programs reduce", 2, 2, page_number=1),
        PaperSentence(
            3, "► First key bullet limitation from a large national survey.", 3, 3, page_number=1
        ),
        PaperSentence(
            4, "► Second bullet noting residual confounding in claims.", 3, 4, page_number=1
        ),
        PaperSentence(
            5,
            "cardiovascular disease across high-risk primary care populations.",
            3,
            5,
            page_number=2,
        ),
        PaperSentence(6, _prose(0, "preventive care"), 3, 5, page_number=2),
        PaperSentence(7, _prose(1, "preventive care"), 3, 6, page_number=2),
        # Disjoint repeat run misassigned back to Abstract section 1 before Methods
        PaperSentence(8, _prose(2, "secondary prevention"), 1, 7, page_number=2),
        PaperSentence(9, _prose(3, "secondary prevention"), 1, 7, page_number=2),
        PaperSentence(10, _prose(4, "secondary prevention"), 1, 8, page_number=3),
        PaperSentence(11, "Participants were enrolled between 2020 and 2022.", 4, 9, page_number=3),
    ]
    contents = _make_contents(sections, sentences)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 3, 3, 2, 2, 2, 2, 2, 2, 4]


def test_positional_intro_fallback_populates_empty_intro_and_unheaded_root_before_refs():
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    # Case B2: Spanish intro after Keywords/copyright inside second Abstract before empty Introducción
    sections1 = [
        PaperSection(1, "Resumen", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(3, "Introducción", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
        PaperSection(4, "Desarrollo", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"),
    ]
    sents1 = [
        PaperSentence(1, "Resumen del trabajo en español.", 1, 1, page_number=1),
        PaperSentence(2, "English summary of the study findings.", 2, 2, page_number=1),
        PaperSentence(3, "Keywords: law, constitution, rights.", 2, 3, page_number=1),
        PaperSentence(4, "© 2021 Universidad.", 2, 4, page_number=1),
        *(
            PaperSentence(5 + i, _prose(i, "derecho constitucional"), 2, 5 + i, page_number=2)
            for i in range(4)
        ),
        PaperSentence(9, "Análisis jurídico posterior.", 4, 10, page_number=3),
    ]
    c1 = _make_contents(sections1, sents1)
    _apply_positional_intro_fallback(c1)
    assert [s.section_id for s in sents1[4:8]] == [3, 3, 3, 3]

    # Case C: Unheaded body prose in Root/Title before References (with or without late Abstract)
    sections2 = [
        PaperSection(0, "", 0, None, CanonicalSection.UNKNOWN),
        PaperSection(2, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(3, "References", 1, 0, CanonicalSection.REFERENCES, 1.0, "exact_alias"),
    ]
    sents2 = [
        PaperSentence(1, "UDC 811.161.2", 0, 1, page_number=1),
        PaperSentence(2, "Author Name", 0, 2, page_number=1),
        *(
            PaperSentence(3 + i, _prose(i, "linguistic pragmatics"), 0, 3 + i, page_number=1)
            for i in range(4)
        ),
        PaperSentence(10, "Summary printed at the back of the journal.", 2, 10, page_number=5),
        PaperSentence(11, "1. Reference entry.", 3, 11, page_number=6),
    ]
    c2 = _make_contents(sections2, sents2)
    _apply_positional_intro_fallback(c2)
    intro2 = next(s for s in c2.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sents2[:2]] == [0, 0]
    assert [s.section_id for s in sents2[2:6]] == [intro2.section_id] * 4
    assert sents2[6].section_id == 2


def _pages_after_a_citation_box(box, next_heading, box_page=1):
    """An opening without a heading that runs on under the label of a citation box."""
    sections = [
        PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
        PaperSection(2, "ABSTRACT", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(3, box, 1, 0),
        PaperSection(4, next_heading, 1, 0, CanonicalSection.INTRODUCTION, 0.8, "model"),
        PaperSection(5, "METHOD", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    citation = "Perea, M., & Labusch, M. (2023). Paper Title. Journal of Cognition, 6(1), 53."
    sentences = [
        PaperSentence(1, "Readers tolerate small distortions of letters.", 2, 1, page_number=1),
        PaperSentence(2, citation, 3, 2, page_number=box_page),
        *(
            PaperSentence(3 + i, _prose(i, "letter detectors"), 3, 3 + i, page_number=2)
            for i in range(4)
        ),
        PaperSentence(7, "Eighty readers took part in the experiment.", 5, 7, page_number=3),
    ]
    return _make_contents(sections, sentences)


@pytest.mark.parametrize(
    "next_heading", ["Experiment 1", "INTRODUCTION TO THE MODELS", "Related work"]
)
def test_introduction_after_a_box_label_on_the_front_page_gets_its_own_section(next_heading):
    """The citation box in the margin is read last on page 1, so an introduction
    without a heading runs on under its label from page 2 on."""
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    contents = _pages_after_a_citation_box("TO CITE THIS ARTICLE:", next_heading)

    _apply_positional_intro_fallback(contents)

    assert [s.header for s in contents.sections] == [
        "Paper Title",
        "ABSTRACT",
        "TO CITE THIS ARTICLE:",
        "Introduction",
        next_heading,
        "METHOD",
    ]
    assert contents.sections[3].header_is_synthetic
    intro = contents.sections[3].section_id
    assert [s.section_id for s in contents.sentences] == [2, 3, intro, intro, intro, intro, 5]


@pytest.mark.parametrize("heading", ["1. Introduction", "Introduction and aims", "Введение"])
def test_introduction_without_text_gets_the_opening_printed_before_it(heading):
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    contents = _pages_after_a_citation_box("TO CITE THIS ARTICLE:", heading)

    _apply_positional_intro_fallback(contents)

    assert len(contents.sections) == 5
    assert [s.section_id for s in contents.sentences] == [2, 3, 4, 4, 4, 4, 5]


def test_text_of_a_box_on_a_later_page_is_not_an_introduction():
    """ "Open Access" at the end of a commentary heads the licence."""
    from bibr.structure.implicit_sections import _apply_positional_intro_fallback

    contents = _pages_after_a_citation_box("Open Access", "Experiment 1", box_page=2)

    _apply_positional_intro_fallback(contents)

    assert [s.section_id for s in contents.sentences] == [2, 3, 3, 3, 3, 3, 5]


def test_long_multi_author_byline_check_is_linear_time():
    import time

    from bibr.structure.implicit_sections import _is_front_matter_metadata

    authors = ", ".join(f"Alice Smith {i}, {i + 1}" for i in range(1, 60))
    failing = authors + ", and narrative tail."
    started = time.perf_counter()
    assert _is_front_matter_metadata(failing) is False
    assert time.perf_counter() - started < 0.05


def test_lowercase_biomedical_tokens_do_not_trigger_commentary_abstract_demotion_and_abstention_respected():
    from bibr.extract.front_matter import FrontMatterResolution
    from bibr.structure.implicit_sections import (
        _demote_synthetic_non_imrad_abstract,
        _has_inline_citation_markers,
    )

    non_cite_rows = [
        PaperSentence(1, "The brca1 variant and stat3 pathway were measured at week4.", 2, 1),
        PaperSentence(2, "Cohort covid19 cases entered phase2 screening across sites.", 2, 1),
        PaperSentence(3, "Outcomes were recorded over 12 weeks in outpatient clinics.", 2, 1),
    ]
    assert _has_inline_citation_markers(non_cite_rows) is False

    # Abstention (selected_block_id is None) prevents demotion even with real citations.
    title = PaperSection(1, "Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    syn_abs = PaperSection(
        2, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 0.9, "exact_alias", header_is_synthetic=True
    )
    disc = PaperSection(3, "Policy", 1, 0, CanonicalSection.DISCUSSION, 0.8, "model")
    sents = [
        PaperSentence(1, "Primary care remains uneven affecting people1.", 2, 1),
        PaperSentence(2, "Clinics expanded across rural districts2,3.", 2, 1),
        PaperSentence(3, "Policy reform remains necessary4.", 2, 1),
        PaperSentence(4, "Follow-up coordination is essential.", 3, 2),
    ]
    c = _make_contents([title, syn_abs, disc], sents)
    c.front_matter_resolution = FrontMatterResolution(
        candidates=(),
        blocks=(),
        selected_block_id=None,
        selection_method="abstain",
        reason_flags=(),
        allowed_text_ids=frozenset(),
        allowed_section_ids=frozenset(),
    )
    assert _demote_synthetic_non_imrad_abstract(c) is False
    assert syn_abs.section_type == CanonicalSection.ABSTRACT


def test_case_c_and_meta_split_preserve_printed_unknown_headings_and_online_abstract_prose():
    from bibr.structure.implicit_sections import (
        _apply_positional_intro_fallback,
        _split_abstract_metadata_tail_for_intro,
    )

    # Ordinary sentences opening with "Online" or "Published" must not split an Abstract.
    abs_prose = [
        PaperSentence(1, "We studied remote instruction during pandemic disruptions.", 1, 1),
        PaperSentence(
            2,
            "Online learning has become essential for university continuity across rural campuses.",
            1,
            1,
        ),
        PaperSentence(3, _prose(0, "online courses"), 1, 2),
        PaperSentence(4, _prose(1, "published studies"), 1, 2),
        PaperSentence(5, _prose(2, "remote learning"), 1, 3),
    ]
    assert _split_abstract_metadata_tail_for_intro(abs_prose) == []

    # A section with a printed non-title UNKNOWN heading ("Observations in the field") is untouched by Case C.
    sections = [
        PaperSection(1, "Observations in the field", 1, 0, CanonicalSection.UNKNOWN, 0.4, "model"),
        PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sents = [
        *(
            PaperSentence(i + 1, _prose(i, "field ecology"), 1, i + 1, page_number=1)
            for i in range(4)
        ),
        PaperSentence(10, "Samples were collected weekly.", 2, 10, page_number=2),
    ]
    contents = _make_contents(sections, sents)
    _apply_positional_intro_fallback(contents)
    assert all(s.section_type != CanonicalSection.INTRODUCTION for s in contents.sections)
    assert all(s.section_id == 1 for s in sents[:4])


def test_case_c_protects_abstract_span_and_demote_sees_later_body_outside_front_matter():
    from bibr.extract.front_matter import (
        FrontMatterBlock,
        FrontMatterCandidate,
        FrontMatterResolution,
    )
    from bibr.structure.implicit_sections import (
        _apply_positional_intro_fallback,
        _demote_synthetic_non_imrad_abstract,
        select_abstract_span,
    )

    # 1. Case C excludes protected_abstract_ids in a title section so select_abstract_span stays intact.
    title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    abs_sents = [
        PaperSentence(
            i + 1,
            _prose(i, "protected summary"),
            1,
            i + 1,
            page_number=1,
        )
        for i in range(3)
    ]
    method_sent = PaperSentence(10, "Patients were enrolled in clinics.", 2, 10, page_number=2)
    c1 = _make_contents([title, methods], abs_sents + [method_sent])
    cand = FrontMatterCandidate(
        candidate_id="abs-cand",
        source_kind="paragraph",
        reading_order=1,
        page=1,
        bbox=None,
        region_label="abstract",
        font_size=None,
        font_bold=None,
        section_id=1,
        text_ids=(1, 2, 3),
        paragraph_id=1,
        raw_text=" ".join(s.text for s in abs_sents),
        normalized_text=" ".join(s.text.casefold() for s in abs_sents),
        roles=frozenset({"abstract"}),
    )
    res1 = FrontMatterResolution(
        candidates=(cand,),
        blocks=(
            FrontMatterBlock(block_id="b1", candidate_ids=("abs-cand",), title_candidate_ids=()),
        ),
        selected_block_id="b1",
        selection_method="test",
        reason_flags=(),
        allowed_text_ids=frozenset({1, 2, 3}),
        allowed_section_ids=frozenset({1}),
    )
    c1.front_matter_resolution = res1
    _apply_positional_intro_fallback(c1)
    assert all(s.section_id == 1 for s in abs_sents)
    assert select_abstract_span(c1, res1).text_ids == (1, 2, 3)

    # 2. _demote_synthetic_non_imrad_abstract finds later body sections outside allowed_section_ids.
    c_title = PaperSection(1, "Commentary Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    syn_abs = PaperSection(
        2,
        "Abstract",
        1,
        0,
        CanonicalSection.ABSTRACT,
        0.9,
        "exact_alias",
        header_is_synthetic=True,
    )
    later_disc = PaperSection(3, "Policy outlook", 1, 0, CanonicalSection.DISCUSSION, 0.8, "model")
    c2_sents = [
        PaperSentence(1, "Primary care gaps affect millions of people1.", 2, 1, page_number=1),
        PaperSentence(2, "District clinics scaled up screening programs2,3.", 2, 1, page_number=1),
        PaperSentence(3, "Sustained funding remains critical for equity4.", 2, 1, page_number=1),
        PaperSentence(4, "Long-term investment supports rural teams.", 3, 2, page_number=2),
    ]
    c2 = _make_contents([c_title, syn_abs, later_disc], c2_sents)
    cand2 = FrontMatterCandidate(
        candidate_id="fm-abs",
        source_kind="paragraph",
        reading_order=1,
        page=1,
        bbox=None,
        region_label="text",
        font_size=None,
        font_bold=None,
        section_id=2,
        text_ids=(1, 2, 3),
        paragraph_id=1,
        raw_text=" ".join(s.text for s in c2_sents[:3]),
        normalized_text=" ".join(s.text.casefold() for s in c2_sents[:3]),
        roles=frozenset(),
    )
    c2.front_matter_resolution = FrontMatterResolution(
        candidates=(cand2,),
        blocks=(
            FrontMatterBlock(block_id="b1", candidate_ids=("fm-abs",), title_candidate_ids=()),
        ),
        selected_block_id="b1",
        selection_method="test",
        reason_flags=(),
        allowed_text_ids=frozenset({1, 2, 3}),
        allowed_section_ids=frozenset({1, 2}),  # body section 3 intentionally excluded
    )
    assert _demote_synthetic_non_imrad_abstract(c2) is True
    assert syn_abs.section_type == CanonicalSection.INTRODUCTION

    # 3. _demote_synthetic_non_imrad_abstract stops at the next competing record on the same page
    # so an unselected second article's TITLE + UNKNOWN section does not demote the selected abstract.
    c3_title = PaperSection(1, "Selected Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    c3_abs = PaperSection(
        2,
        "Abstract",
        1,
        0,
        CanonicalSection.ABSTRACT,
        0.9,
        "exact_alias",
        header_is_synthetic=True,
    )
    other_title = PaperSection(
        3, "Adjacent Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"
    )
    other_body = PaperSection(4, "Notes", 1, 0, CanonicalSection.UNKNOWN, 0.4, "model")
    c3_sents = [
        PaperSentence(1, "Primary care gaps affect millions of people1.", 2, 1, page_number=1),
        PaperSentence(2, "District clinics scaled up screening programs2,3.", 2, 1, page_number=1),
        PaperSentence(3, "Sustained funding remains critical for equity4.", 2, 1, page_number=1),
        PaperSentence(4, "Unrelated second article body note.", 4, 2, page_number=1),
    ]
    c3 = _make_contents([c3_title, c3_abs, other_title, other_body], c3_sents)
    sel_cand = FrontMatterCandidate(
        candidate_id="sel-abs",
        source_kind="paragraph",
        reading_order=1,
        page=1,
        bbox=None,
        region_label="text",
        font_size=None,
        font_bold=None,
        section_id=2,
        text_ids=(1, 2, 3),
        paragraph_id=1,
        raw_text=" ".join(s.text for s in c3_sents[:3]),
        normalized_text=" ".join(s.text.casefold() for s in c3_sents[:3]),
        roles=frozenset(),
    )
    comp_cand = FrontMatterCandidate(
        candidate_id="other-body",
        source_kind="paragraph",
        reading_order=2,
        page=1,
        bbox=None,
        region_label="text",
        font_size=None,
        font_bold=None,
        section_id=4,
        text_ids=(4,),
        paragraph_id=2,
        raw_text=c3_sents[3].text,
        normalized_text=c3_sents[3].text.casefold(),
        roles=frozenset(),
    )
    c3.front_matter_resolution = FrontMatterResolution(
        candidates=(sel_cand, comp_cand),
        blocks=(
            FrontMatterBlock(block_id="b1", candidate_ids=("sel-abs",), title_candidate_ids=()),
            FrontMatterBlock(block_id="b2", candidate_ids=("other-body",), title_candidate_ids=()),
        ),
        selected_block_id="b1",
        selection_method="test",
        reason_flags=(),
        allowed_text_ids=frozenset({1, 2, 3}),
        allowed_section_ids=frozenset({1, 2}),
    )
    assert _demote_synthetic_non_imrad_abstract(c3) is False
    assert c3_abs.section_type == CanonicalSection.ABSTRACT


def test_text_after_research_in_context_panel_returns_to_interrupted_introduction():
    """A Lancet 'Research in context' panel interrupts the Introduction; prose
    resuming below the panel belongs to Introduction, not the last panel section."""
    from bibr.structure.implicit_sections import resume_body_after_floats

    sections = [
        PaperSection(1, "Summary", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
        PaperSection(3, "Research in context", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(4, "Evidence before this study", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(5, "Added value of this study", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(
            6,
            "Implications of all the available evidence",
            1,
            0,
            CanonicalSection.UNKNOWN,
            0.0,
            None,
        ),
        PaperSection(7, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "Background: systematic screening may lower stroke risk.", 1, 1, 1),
        PaperSentence(
            2,
            "Atrial fibrillation often remains undiagnosed until a major stroke occurs in primary care.",
            2,
            2,
            1,
        ),
        PaperSentence(
            3,
            "Although wearable monitors detect silent episodes reliably, it remains unclear whether systematic screening",
            2,
            3,
            1,
        ),
        PaperSentence(
            4,
            "We searched PubMed and Embase up to June 2026 for randomised trials of arrhythmia screening.",
            4,
            4,
            2,
        ),
        PaperSentence(
            5,
            "This multicentre trial provides five-year clinical stroke outcomes across twelve centres.",
            5,
            5,
            2,
        ),
        PaperSentence(
            6,
            "Targeted screening programmes should be considered for adults aged seventy years and older.",
            6,
            6,
            2,
        ),
        PaperSentence(
            7,
            "reduces ischaemic stroke without causing excess major bleeding from anticoagulation.",
            6,
            7,
            2,
        ),
        PaperSentence(8, _prose(0, "arrhythmia screening"), 6, 8, 2),
        PaperSentence(9, _prose(1, "arrhythmia screening"), 6, 8, 2),
        PaperSentence(10, _prose(2, "arrhythmia screening"), 6, 9, 2),
        PaperSentence(
            11,
            "We conducted a randomised controlled trial across twelve hospital centres.",
            7,
            10,
            2,
        ),
    ]
    contents = _make_contents(sections, sentences)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 4, 5, 6, 2, 2, 2, 2, 7]
    assert "arrhythmia screening" not in contents.sections_text[6]


def _region_row(text_id, text, section_id, paragraph_id, page, width, left=80.0):
    return PaperSentence(
        text_id,
        text,
        section_id,
        paragraph_id,
        page_number=page,
        provenance=[Provenance(page_no=page, bbox=(left, 0.0, left + width, 50.0))],
    )


def _aside_contents(
    heading, section_type, rows, *, later_body=True, opening=_prose(7, "sensory phenotypes")
):
    """An Introduction, a figure, two labels of the margin without text, one heading
    with ``rows`` (text, paragraph, page, region width, left edge) and, with
    ``later_body``, the Methods."""
    sections = [
        PaperSection(1, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0, "exact_alias"),
        PaperSection(4, "Figure 1", 1, 0, CanonicalSection.FIGURE, synthetic_kind="figure"),
        PaperSection(5, "ORCID iDs", 1, 0, CanonicalSection.FOOTNOTE, 1.0, "exact_alias"),
        PaperSection(6, "ARTICLE HISTORY", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(2, heading, 1, 0, section_type, 1.0, "exact_alias"),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        _region_row(1, opening, 1, 1, 1, 640),
        *(
            _region_row(i + 2, text, 2, paragraph, page, *edges)
            for i, (text, paragraph, page, *edges) in enumerate(rows)
        ),
    ]
    if later_body:
        sentences.append(_region_row(len(sentences) + 1, "Forty adults took part.", 3, 99, 3, 640))
    return _make_contents(sections, sentences), sentences


_RESUMED = [_prose(i, "pain perception") for i in range(3)]


@pytest.mark.parametrize(
    "heading, section_type, box, resumed",
    [
        # Keywords in the margin of page 1: page 2 opens with the body.
        (
            "Keywords",
            CanonicalSection.KEYWORDS,
            [("pain; phenotyping; quantitative sensory testing", 2, 1, 160, 20)],
            [(text, 3, 2, 640) for text in _RESUMED],
        ),
        # Statements in a margin column beside the body of the same page.
        (
            "Author Contributions",
            CanonicalSection.AUTHOR_CONTRIBUTIONS,
            [("Writing: Sohn E.", 2, 1, 160, 20), ("Analysis: Kim S.", 2, 1, 160, 20)],
            [(text, 3, 1, 640) for text in _RESUMED],
        ),
        # A framed box between two whole paragraphs: its text is set narrower.
        (
            "∙ What is the main finding and its importance?",
            CanonicalSection.UNKNOWN,
            [("Differences were small.", 2, 1, 200, 95), (_prose(9, "a"), 3, 1, 580, 95)],
            # The first paragraph after it is short, but starts at the column's edge.
            [
                (text, 4 + i, 1, width)
                for i, (text, width) in enumerate(zip(_RESUMED, (520, 636, 640), strict=True))
            ],
        ),
    ],
)
def test_introduction_goes_on_after_what_is_set_beside_it(heading, section_type, box, resumed):
    from bibr.structure.implicit_sections import resume_body_after_floats

    contents, sentences = _aside_contents(heading, section_type, [*box, *resumed])

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, *[2] * len(box), 1, 1, 1, 3]
    assert "pain perception" not in contents.sections_text[2]


@pytest.mark.parametrize(
    "box, resumed",
    [
        # After a list the text may go on with a capital letter.
        (["• Rates are high.", "• Care is far away."], "NWT, compared to other regions of Canada,"),
        # Each paragraph of the box ends its own sentence ...
        (["Rates are high.", "Care is far away."], "compared to other regions of Canada,"),
        # ... but its text can be read in two pieces.
        (["Rates are high and", "care is far away."], "compared to other regions of Canada,"),
    ],
)
def test_the_sentence_a_box_cuts_is_finished_after_it(box, resumed):
    from bibr.structure.implicit_sections import resume_body_after_floats

    texts = [*box, resumed + " and this gap has grown over the last ten years.", *_RESUMED]
    rows = [(text, 2 + i, 1, 640) for i, text in enumerate(texts)]
    opening = (
        "Injury rates of young people are far higher in the north of the country than elsewhere, at"
    )
    contents, sentences = _aside_contents(
        "Article highlights", CanonicalSection.UNKNOWN, rows, opening=opening
    )

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 1, 1, 1, 1, 3]


@pytest.mark.parametrize(
    "text, closed",
    [
        ("Rumination mediates the effect on symptoms.26–28", True),
        ("The questionnaire is validated (PD-Q).8,9", True),
        ("Across all groups the change was .05", False),
        ("The mean fell from 2.4 to 1.7", False),
        ("Across all groups the change", False),
    ],
)
def test_a_citation_number_behind_the_full_stop_closes_the_sentence(text, closed):
    from bibr.structure.implicit_sections import _closes_its_sentence

    assert _closes_its_sentence(text) is closed


@pytest.mark.parametrize(
    "box",
    [
        # Same page, no cut sentence, and no paragraph set differently from the
        # first but a short one, or one in the next column.
        [(_prose(i, "pain"), 2 + i, 1, 580) for i in range(4)],
        [(_prose(i, "pain"), 2 + i, 1, 640 if i else 300) for i in range(4)],
        [(_prose(i, "pain"), 2 + i, 1, 640, 720 if i else 80) for i in range(4)],
        # The Introduction is not cut: a small letter opens a line of the box.
        [("eczema: " + _prose(i, "pain"), 2 + i, 1, 580) for i in range(4)],
        # A paragraph of the box runs on to the next page.
        [(_prose(i, "pain"), 2, 2 if i else 1, 580) for i in range(4)],
        # The next page opens with more short lines.
        [("Pain was rare.", 2 + i, 2 if i else 1, 580) for i in range(4)],
    ],
)
def test_text_under_a_box_heading_stays_without_a_sign_of_its_end(box):
    from bibr.structure.implicit_sections import resume_body_after_floats

    contents, sentences = _aside_contents("Key points", CanonicalSection.UNKNOWN, box)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 2, 2, 3]


@pytest.mark.parametrize(
    "heading, section_type, first_region",
    [
        ("Informed consent", CanonicalSection.ETHICS, (640, 80)),
        ("Open Access", CanonicalSection.UNKNOWN, (640, 80)),
        # One short line in the column, and an indented paragraph.
        ("Informed consent", CanonicalSection.ETHICS, (200, 80)),
        ("Informed consent", CanonicalSection.ETHICS, (580, 140)),
    ],
)
def test_a_part_named_like_a_statement_or_a_label_keeps_its_text(
    heading, section_type, first_region
):
    """In an essay on consent or on open access these are parts of the text."""
    from bibr.structure.implicit_sections import resume_body_after_floats

    rows = [
        ("Courts asked early how much a doctor has to tell.", 2, 1, *first_region),
        *((text, 3, 2, 640) for text in _RESUMED),
    ]
    contents, sentences = _aside_contents(heading, section_type, rows)

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 2, 2, 3]


def test_a_box_under_a_methods_heading_without_text_does_not_go_on_with_the_introduction():
    from bibr.structure.implicit_sections import resume_body_after_floats

    rows = [
        ("Differences were small.", 2, 1, 580, 95),
        *((text, 3, 2, 640) for text in _RESUMED),
    ]
    contents, sentences = _aside_contents("Key points", CanonicalSection.UNKNOWN, rows)
    contents.sections.insert(
        1, PaperSection(5, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    )

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 2, 2, 3]


def test_statements_at_the_end_of_a_letter_do_not_return_to_its_introduction():
    from bibr.structure.implicit_sections import resume_body_after_floats

    rows = [
        ("The authors thank the ward staff.", 2, 1, 160, 20),
        *((text, 3, 2, 640) for text in _RESUMED),
    ]
    contents, sentences = _aside_contents(
        "Acknowledgments", CanonicalSection.ACKNOWLEDGMENT, rows, later_body=False
    )

    resume_body_after_floats(contents)

    assert [s.section_id for s in sentences] == [1, 2, 2, 2, 2]


@pytest.mark.parametrize(
    "heading, section_type, record_ends_before_the_box",
    [
        ("Key Messages:", CanonicalSection.UNKNOWN, False),
        # The model reads this box as an introduction.
        ("HIGHLIGHTS", CanonicalSection.INTRODUCTION, True),
    ],
)
def test_headingless_introduction_after_a_box_is_split_off(
    heading, section_type, record_ends_before_the_box
):
    """The box ends with page 1; the article opens on page 2 without a heading."""
    from bibr.extract.front_matter import FrontMatterResolution

    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, heading, 1, 0, section_type, 0.6, "model"),
        PaperSection(3, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    sentences = [
        PaperSentence(1, "Stimulation improved memory in this trial.", 1, 1, 1),
        PaperSentence(2, "- Question: Does stimulation improve cognition?", 2, 2, 1),
        PaperSentence(3, "- Meaning: Larger studies are warranted.", 2, 3, 1),
        # The end of the abstract in a second language, then the opening.
        PaperSentence(4, "Conclusiones: Se necesitan estudios más amplios.", 2, 4, 2),
        *(PaperSentence(i + 5, text, 2, 5, 2) for i, text in enumerate(_RESUMED)),
        PaperSentence(8, "Forty adults took part.", 3, 6, 3),
    ]
    contents = _make_contents(sections, sentences)
    if record_ends_before_the_box:
        # A second title, in the second language, started a record of its own.
        contents.front_matter_resolution = FrontMatterResolution(
            candidates=(),
            blocks=(),
            selected_block_id="b1",
            selection_method="tagger_record",
            reason_flags=(),
            allowed_text_ids=frozenset({1}),
            allowed_section_ids=frozenset({1}),
        )

    _normalize(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert intro.header_is_synthetic
    assert [s.section_id for s in sentences] == [1, 2, 2, 2, *[intro.section_id] * 3, 3]
    assert [s.header for s in contents.sections[1:3]] == [heading, "Introduction"]
    assert contents.sections[1].section_type == CanonicalSection.UNKNOWN


@pytest.mark.parametrize(
    ("opening_box", "abstract_goes_on", "is_split"),
    [
        ([90, 245, 490, 700], True, True),
        # Set like the abstract, it can be the rest of the abstract.
        ([115, 245, 720, 700], True, False),
        # The article can have begun before this page.
        ([90, 245, 490, 700], False, False),
    ],
)
def test_headingless_introduction_under_the_end_of_a_second_abstract_is_split_off(
    opening_box, abstract_goes_on, is_split
):
    """Page 2 opens with the end of the abstract in a second language. The layout model
    labels it abstract, so the text under it was filed under the abstract as well."""
    from types import SimpleNamespace

    from bibr.extract.front_matter import FrontMatterResolution

    def row(text_id, text, section_id, page, box):
        provenance = [Provenance(page_no=page, bbox=tuple(box))]
        return PaperSentence(text_id, text, section_id, text_id, page, provenance=provenance)

    sections = [
        PaperSection(1, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
        PaperSection(2, "Resumen", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(3, "HIGHLIGHTS", 1, 0, CanonicalSection.UNKNOWN, 0.0, None),
        PaperSection(4, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"),
    ]
    end = [row(4, "El efecto se mantuvo durante todo un año.", 1, 2, [113, 65, 722, 213])]
    sentences = [
        row(1, "Stimulation improved memory in this trial.", 1, 1, [115, 257, 721, 306]),
        row(2, "La estimulación mejoró la memoria en este ensayo.", 2, 1, [114, 629, 721, 689]),
        row(3, "- Larger studies are warranted.", 3, 1, [744, 460, 901, 545]),
        *(end if abstract_goes_on else []),
        *(row(i + 5, text, 1, 2, opening_box) for i, text in enumerate(_RESUMED)),
        row(9, "Forty adults took part.", 4, 3, [90, 80, 490, 300]),
    ]
    contents = _make_contents(sections, sentences)
    # The second title ended the selected record: every later paragraph is one of its own.
    contents.front_matter_resolution = FrontMatterResolution(
        candidates=tuple(SimpleNamespace(candidate_id=s, text_ids=(s,)) for s in range(1, 10)),
        blocks=(),
        selected_block_id="b1",
        selection_method="record_agreement",
        reason_flags=(),
        allowed_text_ids=frozenset({1}),
        allowed_section_ids=frozenset({1}),
    )

    _normalize(contents)

    opening = {s.section_id for s in sentences if s.text in _RESUMED}
    if is_split:
        intro = next(
            s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION
        )
        assert opening == {intro.section_id}
        assert [s.header for s in contents.sections[2:4]] == ["HIGHLIGHTS", "Introduction"]
        assert end[0].section_id == 1
    else:
        assert opening == {1}


def _boxed_opening(*before_the_box, box_type=CanonicalSection.UNKNOWN, opening_page=2):
    """An article without an "Introduction" heading: the abstract, ``before_the_box``
    (heading or None for the title, number of sentences), a box that also holds the
    three sentences printed after it, and the Method."""
    sections = [
        PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
        PaperSection(5, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 1.0, "exact_alias"),
    ]
    sentences = [PaperSentence(1, "Rumination predicted poor sleep in a diary study.", 5, 1, 1)]

    def add(text, section_id, page):
        n = len(sentences) + 1
        sentences.append(PaperSentence(n, text, section_id, n, page))

    for heading, n_sentences in before_the_box:
        if heading is not None:
            sections.append(PaperSection(2, heading, 1, 0, CanonicalSection.UNKNOWN, 0.0, None))
        for i in range(n_sentences):
            add(_prose(i, heading or "the opening"), 1 if heading is None else 2, 1)
    sections.append(PaperSection(3, "Highlights", 1, 0, box_type, 0.6, "model"))
    sections.append(PaperSection(4, "Method", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias"))
    add("• Rumination comes before poor sleep.", 3, 1)
    for text in _RESUMED:
        add(text, 3, opening_page)
    add("Forty adults took part.", 4, 3)
    return _make_contents(sections, sentences), sentences


@pytest.mark.parametrize("with_llm", [False, True])
def test_an_opening_without_a_heading_goes_on_after_a_box(with_llm):
    contents, sentences = _boxed_opening((None, 3))
    answer = FrontMatterResult(segments=[FrontMatterSegment(first_text_id=2, section_type="intro")])

    with patch(
        "bibr.structure.implicit_sections._detect_via_llm",
        new=AsyncMock(return_value=answer if with_llm else None),
    ):
        _normalize(contents)

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences] == [
        5,
        *[intro.section_id] * 3,
        3,
        *[intro.section_id] * 3,
        4,
    ]


@pytest.mark.parametrize("opening", [[], [(None, 3)]])
def test_text_after_a_box_late_in_the_article_is_not_its_introduction(opening):
    """The opening is under the title, or the article starts with a heading of its own."""
    contents, sentences = _boxed_opening(*opening, ("Why screening fails", 2))

    _normalize(contents)

    intros = [s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION]
    in_intro = [s.text_id for s in sentences if s.section_id in {i.section_id for i in intros}]
    assert in_intro == ([2, 3, 4] if opening else [])
    assert [s.section_id for s in sentences[-7:]] == [2, 2, 3, 3, 3, 3, 4]


@pytest.mark.parametrize("opening_page", [1, 2])
def test_a_box_typed_introduction_keeps_the_type_only_while_it_holds_the_opening(opening_page):
    """On the page of the box nothing shows where the opening starts."""
    contents, _ = _boxed_opening(box_type=CanonicalSection.INTRODUCTION, opening_page=opening_page)

    _normalize(contents)

    assert [
        (s.header, s.classification_source, s.classification_score)
        for s in contents.sections
        if s.section_type == CanonicalSection.INTRODUCTION
    ] == [
        ("Highlights", "model", 0.6) if opening_page == 1 else ("Introduction", "positional", 0.9)
    ]


@pytest.mark.parametrize("why", ["short lines", "another record", "abstract"])
def test_what_follows_a_box_is_not_always_an_introduction(why):
    from types import SimpleNamespace

    from bibr.structure.implicit_sections import AbstractSelection, _apply_positional_intro_fallback

    contents, sentences = _boxed_opening()
    after_the_box = (3, 4, 5)
    if why == "short lines":
        for sent in sentences[2:5]:
            sent.text = "Sleep was poor."
    contents.front_matter_resolution = SimpleNamespace(
        selected_block_id="b1",
        blocks=(),
        candidates=(SimpleNamespace(candidate_id="c9", text_ids=after_the_box),)
        if why == "another record"
        else (),
        allowed_text_ids=frozenset(range(1, 6)),
    )
    abstract = AbstractSelection(text_ids=after_the_box if why == "abstract" else ())

    with patch("bibr.structure.implicit_sections.select_abstract_span", return_value=abstract):
        _apply_positional_intro_fallback(contents)

    assert [s.section_id for s in sentences] == [5, 3, 3, 3, 3, 4]


def test_implicit_intro_stops_at_untyped_printed_heading_section():
    """No list of headings has "OSSERVAZIONE PERSONALE", and no model gave it a type."""
    from bibr.extract.front_matter import (
        FrontMatterBlock,
        FrontMatterCandidate,
        FrontMatterResolution,
    )

    title = PaperSection(
        1,
        "Causa rara di noduli polmonari: l'iperplasia bronchiale focale",
        1,
        0,
        CanonicalSection.TITLE,
        1.0,
        "title",
    )
    case = PaperSection(2, "OSSERVAZIONE PERSONALE", 1, 0, CanonicalSection.UNKNOWN, 0.0, None)
    discussion = PaperSection(
        3, "DISCUSSIONE E CONCLUSIONI", 1, 0, CanonicalSection.DISCUSSION, 1.0, "exact_alias"
    )
    sentences = [
        PaperSentence(
            1,
            "Sotto il profilo clinico la diagnosi preoperatoria resta complessa.",
            1,
            1,
            page_number=2,
        ),
        PaperSentence(
            2,
            "La forma focale si presenta spesso come nodulo solitario asintomatico.",
            1,
            2,
            page_number=2,
        ),
        PaperSentence(
            3,
            "Paziente di anni 52, ricoverato per riscontro radiologico toracico.",
            2,
            3,
            page_number=3,
        ),
        PaperSentence(
            4,
            "Fu sottoposto a resezione segmentaria con decorso postoperatorio regolare.",
            2,
            4,
            page_number=4,
        ),
        PaperSentence(
            10,
            "Il caso descritto conferma i dati riportati dalla letteratura.",
            3,
            5,
            page_number=5,
        ),
    ]
    contents = _make_contents([title, case, discussion], sentences, detected_title=title.header)
    candidates = tuple(
        FrontMatterCandidate(
            candidate_id=f"c{sent.text_id}",
            source_kind="paragraph",
            reading_order=idx,
            page=sent.page_number,
            bbox=None,
            region_label="text",
            font_size=None,
            font_bold=None,
            section_id=sent.section_id,
            text_ids=(sent.text_id,),
            paragraph_id=sent.paragraph_id,
            raw_text=sent.text,
            normalized_text=sent.text.casefold(),
            roles=frozenset(),
        )
        for idx, sent in enumerate(sentences[:4], start=1)
    )
    contents.front_matter_resolution = FrontMatterResolution(
        candidates=candidates,
        blocks=(
            FrontMatterBlock(
                block_id="selected",
                candidate_ids=tuple(c.candidate_id for c in candidates),
                title_candidate_ids=(),
            ),
        ),
        selected_block_id="selected",
        selection_method="test",
        reason_flags=(),
        allowed_text_ids=frozenset({1, 2, 3, 4}),
        allowed_section_ids=frozenset({1, 2}),
    )

    llm_client = MagicMock()
    llm_client._cap_input.side_effect = lambda text: text
    llm_client.invoke_structured = AsyncMock(
        return_value=FrontMatterResult(
            segments=[FrontMatterSegment(first_text_id=1, section_type="intro")]
        )
    )

    asyncio.run(detect_implicit_sections(contents, file_hash="case-report", llm_client=llm_client))

    intro = next(s for s in contents.sections if s.section_type == CanonicalSection.INTRODUCTION)
    assert [s.section_id for s in sentences[:4]] == [intro.section_id, intro.section_id, 2, 2]
    assert "Paziente di anni 52" in contents.sections_text.get(2, "")


# ---------------------------------------------------------------------------
# A letter whose opening the layout calls an abstract
# ---------------------------------------------------------------------------

LETTER = [_prose(n, "the reeds") for n in range(4)]


def _letter(
    *,
    printed: str | None = None,
    above: str | None = None,
    page: int = 1,
    reader_found_none: bool = True,
    record: set[int] | None = None,
) -> PaperContents:
    """A letter under the layout's "Abstract", with ``printed`` as a heading of its own.

    ``above``: an empty printed heading right above it. ``page``: where the letter starts.
    ``record``: the sections of the paper on a page that also prints another one.
    """
    sections = [
        PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title"),
        PaperSection(2, "Abstract", 1, 0, CanonicalSection.ABSTRACT, 0.9, "exact_alias"),
        PaperSection(3, "Funding", 1, 0, CanonicalSection.FUNDING, 1.0, "exact_alias"),
    ]
    sections[1].header_is_synthetic = printed != "Abstract"
    rows = [PaperSentence(n + 1, text, 2, n + 1, page_number=page) for n, text in enumerate(LETTER)]
    if above:
        sections.insert(1, PaperSection(5, above, 1, 0))
    if page > 1:
        rows.insert(0, PaperSentence(9, "Cover sheet of the River Trust.", 1, 9, page_number=1))
    if printed == "Introduction":
        intro = CanonicalSection.INTRODUCTION
        sections.insert(2, PaperSection(4, printed, 1, 0, intro, 1.0, "exact_alias"))
        rows.append(PaperSentence(5, "Reeds grow along the rivers.", 4, 5, page_number=2))
    rows.append(PaperSentence(6, "The author has nothing to report.", 3, 6, page_number=2))
    contents = _make_contents(sections, rows)
    contents.front_tagger_result = TaggedFrontMatter(
        None, None, prints_no_abstract=reader_found_none
    )
    if record is not None:
        from bibr.extract.front_matter import FrontMatterResolution

        contents.front_matter_resolution = FrontMatterResolution(
            candidates=(),
            blocks=(),
            selected_block_id="paper",
            selection_method="byline",
            reason_flags=(),
            allowed_text_ids=frozenset(row.text_id for row in rows if row.section_id in record),
            allowed_section_ids=frozenset(record),
        )
    return contents


@pytest.mark.parametrize(
    ("case", "kept"),
    [
        ({}, False),
        ({"record": {1, 2}}, False),
        ({"reader_found_none": False}, True),
        # The paper prints the heading, or an introduction after the text.
        ({"printed": "Abstract"}, True),
        ({"printed": "Introduction"}, True),
        # The abstract of the other paper on the page, or the text of this one's introduction.
        ({"record": {1, 3}}, True),
        ({"record": {1, 3}, "above": "1 Introduction"}, False),
        # The heading of an abstract the reader missed, or a page it does not read.
        ({"above": "Sammendrag"}, True),
        ({"above": "To the Editor"}, False),
        ({"page": 5}, True),
        ({"page": 4}, False),
    ],
)
def test_the_layouts_abstract_over_a_letter_is_its_introduction(case, kept):
    contents = _letter(**case)
    with patch(
        "bibr.structure.implicit_sections._detect_via_llm", new_callable=AsyncMock
    ) as mock_detect:
        asyncio.run(detect_implicit_sections(contents))
    mock_detect.assert_not_called()
    section = next(section for section in contents.sections if section.section_id == 2)
    want = CanonicalSection.ABSTRACT if kept else CanonicalSection.INTRODUCTION
    assert (section.section_type, section.header) == (
        want,
        want.value.capitalize() if kept else "Introduction",
    )
    assert [sent.section_id for sent in contents.sentences].count(2) == 4


@pytest.mark.parametrize(
    ("heading", "record", "kept"),
    [
        ("To the Editor:", None, False),
        ("To the Editor:", {1, 2, 5}, False),
        ("To the Editor:", {1, 2}, True),
        ("English Summary", None, True),
    ],
)
def test_only_a_printed_heading_makes_another_section_of_a_letter_its_abstract(
    heading, record, kept
):
    contents = _letter(above=heading, record=record)
    other = next(section for section in contents.sections if section.section_id == 5)
    summary = contents.sections[-1]
    summary.header = "Kurzfassung"
    other.section_type = summary.section_type = CanonicalSection.ABSTRACT
    asyncio.run(detect_implicit_sections(contents))
    assert (other.section_type == CanonicalSection.ABSTRACT) is kept
    assert contents.sections[2].section_type == CanonicalSection.INTRODUCTION
    assert summary.section_type == CanonicalSection.ABSTRACT


def test_no_abstract_is_made_of_a_letter():
    title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    rows = [PaperSentence(n + 1, text, 1, n + 1, page_number=1) for n, text in enumerate(LETTER)]
    rows.append(PaperSentence(5, "We counted the reeds.", 2, 5, page_number=2))
    for found_none in (False, True):
        contents = _make_contents([replace(title), replace(methods)], [replace(r) for r in rows])
        contents.front_tagger_result = TaggedFrontMatter(None, None, prints_no_abstract=found_none)
        _apply_positional_abstract_fallback(contents)
        types = {section.section_type for section in contents.sections}
        assert (CanonicalSection.ABSTRACT in types) is not found_none


@pytest.mark.parametrize(
    ("read", "made"),
    [
        (None, True),
        (" ".join(LETTER), True),
        # A cover prints the title in two languages, and the page after it the abstract.
        (
            "The herons of the plain nest where the reeds are tallest and leave when the water "
            "rises in spring, so their number tells how the reeds have fared.",
            False,
        ),
    ],
)
def test_no_abstract_is_made_of_a_cover_when_it_was_read_on_another_page(read, made):
    title = PaperSection(1, "Paper Title", 1, 0, CanonicalSection.TITLE, 1.0, "title")
    methods = PaperSection(2, "Methods", 1, 0, CanonicalSection.METHODS, 1.0, "exact_alias")
    rows = [PaperSentence(n + 1, text, 1, n + 1, page_number=1) for n, text in enumerate(LETTER)]
    rows.append(PaperSentence(5, "We counted the reeds.", 2, 5, page_number=2))
    contents = _make_contents([title, methods], rows)
    contents.front_tagger_result = TaggedFrontMatter(TitleKeywordsLLM(abstract=read), None)
    _apply_positional_abstract_fallback(contents)
    types = {section.section_type for section in contents.sections}
    assert (CanonicalSection.ABSTRACT in types) is made

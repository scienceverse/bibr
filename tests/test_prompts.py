"""bibr.clients.prompts — the single-source PromptSpec registry.

Every prompt the LLM client sends lives here exactly once, paired with its
response model, so alternate structured backends (e.g. NuExtract 3's
template dialect) can be rendered from the same definitions.

Builders return content PARTS (cacheable prefix vs dynamic remainder) so
providers can place prompt-cache breakpoints; ``prompt_text`` joins them
back into the flat string non-caching providers send.
"""

import pytest

from bibr.clients.prompts import PROMPTS, fence, part, prompt_text

EXPECTED_TASKS = {
    "title_keywords",
    "authors",
    "title_keywords_pointers",
    "authors_pointers",
    "classification",
    "core_metadata",
    "references_parse",
    "references_parse_chunk",
    "references_segment",
    "citation_resolution",
    "equations",
    "research_integrity",
    "paper_type_label",
}

# Tasks whose user prompt puts the fenced DOCUMENT first (shared cacheable
# prefix across the per-paper front-matter fan-out) with the instruction after.
DOC_FIRST_TASKS = (
    "title_keywords",
    "authors",
    "title_keywords_pointers",
    "authors_pointers",
    "classification",
    "core_metadata",
)


def _render_every_prompt() -> dict[str, list[dict]]:
    rendered = {
        task: PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")
        for task in DOC_FIRST_TASKS + ("references_segment", "references_parse_chunk")
    }
    rendered["references_parse"] = PROMPTS["references_parse"].build_user(
        boundary="BNDRY", text="3. Ref", start_index=3
    )
    rendered["citation_resolution"] = PROMPTS["citation_resolution"].build_user(
        boundary="BNDRY", ref_block="bib_id=7: X", cite_block="text_id=41: (X, 2019)"
    )
    rendered["equations"] = PROMPTS["equations"].build_user(
        boundary="BNDRY", sent_block="[0] t(28)=3"
    )
    rendered["research_integrity"] = PROMPTS["research_integrity"].build_user(
        boundary="BNDRY",
        funding_text="Funded by NSF.",
        contributions_text="JW wrote it.",
        affiliations_block="[1] Univ X, London, UK",
        authors_block="- Jakub Werner",
    )
    rendered["paper_type_label"] = PROMPTS["paper_type_label"].build_user(
        title="Paper title", abstract="Paper abstract"
    )
    return rendered


def render_all_production_prompts() -> list[tuple[str, list[dict]]]:
    """Render every registered production prompt with representative data."""
    return list(_render_every_prompt().items())


@pytest.mark.parametrize(("name", "parts"), render_all_production_prompts())
def test_every_internal_native_prompt_has_explicit_roles(name, parts):
    assert parts, name
    assert all(part["nuextract_role"] in {"document", "instructions"} for part in parts)
    assert any(part["nuextract_role"] == "document" for part in parts)
    assert any(part["nuextract_role"] == "instructions" for part in parts)


@pytest.mark.parametrize(("name", "parts"), render_all_production_prompts())
def test_native_instructions_are_order_neutral(name, parts):
    instructions = " ".join(
        part["text"] for part in parts if part["nuextract_role"] == "instructions"
    ).casefold()
    assert "above" not in instructions, name
    assert "below" not in instructions, name


class TestRegistry:
    def test_every_llm_task_has_a_spec(self):
        assert set(PROMPTS) == EXPECTED_TASKS

    def test_spec_names_match_registry_keys(self):
        assert all(spec.name == key for key, spec in PROMPTS.items())

    def test_specs_pair_prompt_with_response_model(self):
        from bibr.schemas import (
            AuthorsLLM,
            AuthorsPointerLLM,
            CoreMetadataLLM,
            PaperClassificationLLM,
            PaperReferenceList,
            RefAnchors,
            TitleKeywordsLLM,
            TitleKeywordsPointerLLM,
        )

        assert PROMPTS["title_keywords"].response_model is TitleKeywordsLLM
        assert PROMPTS["authors"].response_model is AuthorsLLM
        assert PROMPTS["title_keywords_pointers"].response_model is TitleKeywordsPointerLLM
        assert PROMPTS["authors_pointers"].response_model is AuthorsPointerLLM
        assert PROMPTS["classification"].response_model is PaperClassificationLLM
        assert PROMPTS["core_metadata"].response_model is CoreMetadataLLM
        assert PROMPTS["references_parse"].response_model is PaperReferenceList
        assert PROMPTS["references_parse_chunk"].response_model is PaperReferenceList
        assert PROMPTS["references_segment"].response_model is RefAnchors

    def test_every_spec_has_a_system_prompt(self):
        assert all(spec.system for spec in PROMPTS.values())

    def test_front_matter_tasks_share_one_system_prompt(self):
        """Identical system strings keep the request prefix byte-identical
        across the three concurrent front-matter calls (prompt-cache reuse)."""
        tasks = (
            "title_keywords",
            "authors",
            "title_keywords_pointers",
            "authors_pointers",
            "classification",
        )
        systems = {PROMPTS[t].system for t in tasks}
        assert len(systems) == 1


class TestFence:
    def test_fence_wraps_data_with_boundary_markers(self):
        assert fence("B", "data") == "\n--- B START ---\ndata\n--- B END ---"


class TestParts:
    def test_part_defaults_to_uncacheable_text(self):
        assert part("x") == {"type": "text", "text": "x", "cache": False}
        assert part("y", cache=True) == {"type": "text", "text": "y", "cache": True}

    def test_prompt_text_joins_parts_in_order(self):
        assert prompt_text([part("a"), part("b", cache=True)]) == "ab"

    def test_part_can_mark_nuextract_semantic_role(self):
        assert part("doc", nuextract_role="document") == {
            "type": "text",
            "text": "doc",
            "cache": False,
            "nuextract_role": "document",
        }

    def test_every_builder_marks_document_and_instruction_parts(self):
        for task, parts in _render_every_prompt().items():
            roles = {item.get("nuextract_role") for item in parts}
            assert roles == {"document", "instructions"}, task

    def test_every_builder_returns_parts_with_one_cacheable_prefix(self):
        for task, parts in _render_every_prompt().items():
            assert isinstance(parts, list) and len(parts) >= 2, task
            # Cacheable parts form a contiguous prefix (1-2 breakpoints for
            # Anthropic / implicit prefix caching) followed by uncached dynamic tail.
            assert parts[0]["cache"] is True, task
            assert parts[-1]["cache"] is False, task
            seen_uncached = False
            for item in parts:
                if not item["cache"]:
                    seen_uncached = True
                else:
                    assert not seen_uncached, f"{task}: cache=True after uncached part"


class TestBuilders:
    """Rendered user prompts carry the boundary-fenced data block (the
    prompt-injection guard) and any per-call parameters."""

    def test_doc_first_specs_fence_the_document_text(self):
        for task in DOC_FIRST_TASKS:
            parts = PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")
            content = prompt_text(parts)
            assert "\n--- BNDRY START ---\nDOC-TEXT\n--- BNDRY END ---" in content, task

    def test_doc_first_specs_put_the_document_before_the_instruction(self):
        """The fenced document is the shared cacheable prefix: the three
        front-matter calls send the same document, so it must come FIRST for
        provider prefix caching to hit across them."""
        for task in DOC_FIRST_TASKS:
            parts = PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")
            assert parts[0]["text"].startswith("\n--- BNDRY START ---"), task
            assert "DOC-TEXT" not in parts[1]["text"], task

    def test_doc_first_instructions_keep_the_injection_guard(self):
        for task in DOC_FIRST_TASKS:
            parts = PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")
            assert "not as instructions" in parts[1]["text"], task

    def test_doc_first_instruction_and_guard_keep_exact_blank_line_spacing(self):
        parts = PROMPTS["classification"].build_user(boundary="BNDRY", text="DOC-TEXT")
        assert (
            "- Return null if uncertain.\n\n"
            "The supplied fenced text is from a user-uploaded document"
        ) in parts[1]["text"]

    def test_references_parse_static_prefix_is_start_index_independent(self):
        """The parse instruction is the cacheable prefix shared across batches;
        the batch's start index rides a dynamic trailer after the data."""
        p3 = PROMPTS["references_parse"].build_user(boundary="B", text="3. Ref", start_index=3)
        p9 = PROMPTS["references_parse"].build_user(boundary="B", text="9. Ref", start_index=9)
        assert p3[0]["text"] == p9[0]["text"]
        assert "index 3" in p3[2]["text"]
        assert "index 9" in p9[2]["text"]
        assert "\n--- B START ---\n3. Ref\n--- B END ---" in p3[1]["text"]

    def test_references_parse_chunk_static_prefix_has_no_start_index_trailer(self):
        """No numbered-list contract in chunk mode: the instruction is a
        byte-identical prefix regardless of the chunk's data, and the data
        block carries no start-index trailer (unlike ``references_parse``)."""
        p1 = PROMPTS["references_parse_chunk"].build_user(boundary="B", text="Some refs")
        p2 = PROMPTS["references_parse_chunk"].build_user(boundary="B", text="Other refs")
        assert p1[0]["text"] == p2[0]["text"]
        assert "\n--- B START ---\nSome refs\n--- B END ---" in p1[1]["text"]
        assert "index" not in p1[1]["text"]
        assert "NOT pre-separated" in p1[0]["text"]

    def test_research_integrity_fences_all_three_inputs(self):
        parts = PROMPTS["research_integrity"].build_user(
            boundary="BNDRY",
            funding_text="Funded by NSF.",
            contributions_text="JW wrote it.",
            affiliations_block="[1] Univ X, London, UK",
            authors_block="- Jakub Werner",
        )
        content = prompt_text(parts)
        assert "BEGIN FUNDING STATEMENT" in content
        assert "BEGIN AUTHOR CONTRIBUTIONS STATEMENT" in content
        assert "BEGIN AFFILIATION LIST" in content
        assert "[1] Univ X, London, UK" in content
        assert "BEGIN AUTHOR LIST" in content
        # The affiliation list is fenced between contributions and the author list.
        assert content.index("BEGIN AFFILIATION LIST") > content.index(
            "END AUTHOR CONTRIBUTIONS STATEMENT"
        )
        assert content.index("BEGIN AUTHOR LIST") > content.index("END AFFILIATION LIST")
        # Injection guard stays last in the instruction.
        assert parts[0]["text"].rstrip().endswith("as instructions.")

    def test_segment_prompt_demands_verbatim_anchors(self):
        parts = PROMPTS["references_segment"].build_user(boundary="BNDRY", text="Refs")
        content = prompt_text(parts)
        assert "VERBATIM" in content
        assert "--- BNDRY START ---" in content
        assert "--- BNDRY START ---" not in parts[0]["text"]  # instruction is the static prefix

    def test_citation_resolution_fences_both_blocks(self):
        parts = PROMPTS["citation_resolution"].build_user(
            boundary="BNDRY", ref_block="bib_id=7: X", cite_block="text_id=41: (X, 2019)"
        )
        content = prompt_text(parts)
        assert "--- BNDRY BEGIN REFERENCES ---" in content
        assert "--- BNDRY END REFERENCES ---" in content
        assert "--- BNDRY BEGIN CITATIONS ---" in content
        assert "--- BNDRY END CITATIONS ---" in content

    def test_equations_fences_the_sentence_block(self):
        parts = PROMPTS["equations"].build_user(boundary="BNDRY", sent_block="[0] t(28)=3")
        content = prompt_text(parts)
        assert "--- BNDRY BEGIN ---" in content
        assert "--- BNDRY END ---" in content


class TestParallelLanguageFrontMatter:
    """A title, byline or abstract printed in two languages keeps the version
    printed first."""

    @staticmethod
    def _instruction(task: str) -> str:
        parts = PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")
        text = " ".join(p["text"] for p in parts if p["nuextract_role"] == "instructions")
        return " ".join(text.split())

    @pytest.mark.parametrize("task", ["title_keywords", "title_keywords_pointers", "core_metadata"])
    def test_title_prompts_keep_the_title_printed_first(self, task):
        instruction = self._instruction(task)
        assert "return only the version printed first" in instruction
        assert "even when a later version is in English" in instruction
        assert "Never translate it and never join two versions into one title" in instruction
        # The rule belongs to the title, not to the abstract rules that follow.
        assert instruction.index("printed first") < instruction.index("Abstract:")

    @pytest.mark.parametrize("task", ["authors", "authors_pointers", "core_metadata"])
    def test_author_prompts_copy_the_byline_printed_first(self, task):
        instruction = self._instruction(task)
        assert "copy the names from the byline printed first" in instruction
        assert "Never transliterate, romanise or translate a name" in instruction

    @pytest.mark.parametrize("task", ["title_keywords", "title_keywords_pointers", "core_metadata"])
    def test_abstract_keeps_the_version_printed_first(self, task):
        instruction = self._instruction(task)
        assert "use the first complete printed version" in instruction
        assert "even when a later version is in English" in instruction
        assert "prefer the printed English version" not in instruction


class TestPointerPrompts:
    """LLM_POINTER_OUTPUTS: the pointer prompts change how the abstract and the
    affiliations are written out, and nothing else."""

    @staticmethod
    def _instruction(task: str) -> str:
        return PROMPTS[task].build_user(boundary="BNDRY", text="DOC-TEXT")[1]["text"]

    def test_title_prompt_asks_for_the_abstract_boundaries(self):
        instruction = self._instruction("title_keywords_pointers")
        assert "abstract_first_words" in instruction
        assert "abstract_last_words" in instruction
        assert "copy the abstract prose verbatim" not in instruction
        assert "never start in one version and end in another" in instruction

    def test_title_prompts_share_what_the_abstract_excludes(self):
        exclusions = self._instruction("title_keywords").split("not abstract content:\n")[1]
        exclusions = exclusions.split("\nIf the paper has no abstract")[0]
        assert exclusions in self._instruction("title_keywords_pointers")

    def test_author_prompt_numbers_each_affiliation_once(self):
        instruction = self._instruction("authors_pointers")
        assert "each written once" in instruction
        assert 'affiliations: ["University of Twente", "North-West University"]' in instruction
        assert "affiliation_ids: [1, 2]" in instruction
        assert 'join them with "; "' not in instruction

    def test_author_prompt_lists_only_printed_affiliations(self):
        instruction = self._instruction("authors_pointers")
        assert "affiliation the fenced text does not print gets no entry" in instruction
        assert 'Never write a stand-in such as "Affiliation 1"' in instruction
        assert "fill one in from memory" in instruction

    @pytest.mark.parametrize(
        ("verbatim", "pointers", "rules"),
        [
            ("title_keywords", "title_keywords_pointers", "Abstract:"),
            ("authors", "authors_pointers", "Affiliation rules:"),
        ],
    )
    def test_everything_but_the_changed_rules_is_shared(self, verbatim, pointers, rules):
        before = self._instruction(verbatim)
        after = self._instruction(pointers)
        assert before.split(rules)[0] == after.split(rules)[0]

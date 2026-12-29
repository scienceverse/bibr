"""Regression tests for Phase 2.1: section_classifier v7 raw headings, model-owned
heading_form, all 3 deduplication paths, is_top_level preservation, confident-unknown
handling, ML_RUNTIME=torch ONNX-only cache safety, and STUDY_MARKER_RE fullmatch.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bibr.config import GlobalSettings
from bibr.exceptions import ConfigurationError
from bibr.paper_contents import CanonicalSection, PaperSection
from bibr.structure import section_classifier as sc
from bibr.structure import section_classifier_common as common


def _make_v7_settings(
    *,
    escalation: bool = True,
    min_confidence: float | None = None,
) -> GlobalSettings:
    settings = GlobalSettings()
    settings.ml.section_classifier_model_id = "scienceverse/bibr-section-classifier-v7-mmbert-small"
    settings.ml.section_classifier_revision = "2be80ea3cef22e8d8c01421235b4906e20ac0920"
    settings.ml.section_classifier_llm_escalation = escalation
    settings.ml.section_classifier_min_confidence = min_confidence
    return settings


def _make_v6_settings(*, escalation: bool = True) -> GlobalSettings:
    settings = GlobalSettings()
    settings.ml.section_classifier_model_id = "scienceverse/bibr-section-classifier-v6-mmbert-base"
    settings.ml.section_classifier_revision = "d6db9e633be995d15de75aad72d35c078ee8fd6a"
    settings.ml.section_classifier_llm_escalation = escalation
    return settings


class _FakeModel:
    def __init__(
        self,
        heading_form: str | None = None,
        manifest: dict | None = None,
        *,
        runtime: str | None = "onnx",
    ) -> None:
        if runtime is not None:
            self.runtime = runtime
        if heading_form is not None:
            self.heading_form = heading_form
        if manifest is not None:
            self.manifest = manifest


# ---------------------------------------------------------------------------
# 1. Three distinct heading representations & clean_raw_heading
# ---------------------------------------------------------------------------


class TestCleanRawHeadingAndThreeRepresentations:
    def test_clean_raw_heading_preserves_case_digits_periods_and_collapses_tracked_letters(self):
        assert common.clean_raw_heading("  2.1\tStudy   Area\x00  ") == "2.1 Study Area"
        assert common.clean_raw_heading("A B S T R A C T") == "ABSTRACT"
        assert common.clean_raw_heading("\x07S T I M U L I\x00") == "STIMULI"
        assert common.clean_raw_heading("1 2 3") == "1 2 3"
        assert common.clean_raw_heading("2 | Study Area") == "2 | Study Area"
        assert common.clean_raw_heading("   \x00\x07  ") == ""

    async def test_astra_deterministic_fixtures_bypass_model_and_llm(self, monkeypatch):
        """Exact whole headings, furniture versions, and spaced-out ABSTRACT
        stay deterministic via the original and normalized representations."""

        async def fail_trained(_items, **_kwargs):
            raise AssertionError("deterministic headings must not reach the trained model")

        async def fail_llm(_texts, **_kwargs):
            raise AssertionError("deterministic headings must not reach the LLM")

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fail_trained)
        monkeypatch.setattr(sc, "_classify_llm_batch", fail_llm)

        headers = [
            "2 | Study Area",
            "Reviewed preprint v2",
            "Transparency and openness",
            "A B S T R A C T",
        ]
        results = await sc.classify_headers_batch_async(headers, settings=_make_v7_settings())
        assert [(r[0], r[3]) for r in results] == [
            (CanonicalSection.METHODS, "exact_alias"),
            (CanonicalSection.UNKNOWN, None),
            (CanonicalSection.OPEN_DATA, "exact_alias"),
            (CanonicalSection.ABSTRACT, "exact_alias"),
        ]

    def test_case_report_above_title_vs_below_introduction(self):
        """'CASE REPORT' above the article title is an article kicker (not
        METHODS); 'Case report' below Introduction is typed METHODS."""
        sections = [
            PaperSection(section_id=1, header="CASE REPORT", level=1, parent_section_id=0),
            PaperSection(
                section_id=2,
                header="A Rare Neurological Presentation",
                level=1,
                parent_section_id=0,
                section_type=CanonicalSection.TITLE,
            ),
            PaperSection(
                section_id=3,
                header="Introduction",
                level=2,
                parent_section_id=2,
                section_type=CanonicalSection.INTRODUCTION,
            ),
            PaperSection(section_id=4, header="Case report", level=2, parent_section_id=2),
        ]
        sc.type_case_reports(sections)

        assert sections[0].section_type == CanonicalSection.UNKNOWN
        assert sections[3].section_type == CanonicalSection.METHODS
        assert sections[3].classification_source == "exact_alias"

    async def test_v7_sends_raw_heading_while_alias_priors_still_fires_on_clean_text(
        self, monkeypatch
    ):
        """When heading_form=='raw', ONNX HeaderContext receives whitespace-cleaned
        raw text (preserving case/digits/periods and tracked-letter collapse),
        while alias_priors still matches via clean_text."""
        captured: list[common.HeaderContext] = []

        async def fake_trained(items, **_kwargs):
            captured.extend(items)
            # Low-confidence collapse so untrusted alias_prior must rescue item 0.
            return [(CanonicalSection.UNKNOWN, 0.25, None) for _ in items]

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)

        headers = [
            "4.2 Limitations of Existing Theories",
            "  S T I M U L I\x00 ",
        ]
        results = await sc.classify_headers_batch_async(
            headers,
            body_snippets=["First body.", "Second body."],
            settings=_make_v7_settings(escalation=False),
        )

        assert [item.heading for item in captured] == [
            "4.2 Limitations of Existing Theories",
            "STIMULI",
        ]
        assert captured[0].next_heading == "STIMULI"
        assert captured[1].prev_heading == "4.2 Limitations of Existing Theories"
        # "limitations" inside "limitations of existing theories" is an untrusted
        # substring alias -> rescued via clean_text alias_prior!
        assert results[0] == (CanonicalSection.DISCUSSION, 0.6, None, "alias_prior")
        assert results[1] == (CanonicalSection.UNKNOWN, 0.25, None, None)


# ---------------------------------------------------------------------------
# 2. Model-owned heading_form & ML_RUNTIME=torch ONNX-only Hub cache safety
# ---------------------------------------------------------------------------


class TestModelOwnedHeadingFormAndTorchCacheSafety:
    def test_resolve_heading_form_metadata_and_version_overrides(self, tmp_path: Path):
        # Default for v5/v6 and unknown bundles is "normalized".
        assert (
            common.resolve_heading_form(
                model_id="scienceverse/bibr-section-classifier-v6-mmbert-base",
                revision="d6db9e633be995d15de75aad72d35c078ee8fd6a",
            )
            == "normalized"
        )
        assert common.resolve_heading_form(model_id="scienceverse/bibr-section-classifier-v5") == (
            "normalized"
        )
        assert common.resolve_heading_form(model_id=None) == "normalized"

        # v7 overrides to "raw" by model_id, pinned revision, or mmBERT-small encoder.
        assert (
            common.resolve_heading_form(
                model_id="scienceverse/bibr-section-classifier-v7-mmbert-small",
                revision="2be80ea3cef22e8d8c01421235b4906e20ac0920",
            )
            == "raw"
        )
        assert (
            common.resolve_heading_form(
                manifest={"model": "section_classifier", "encoder": "jhu-clsp/mmBERT-small"}
            )
            == "raw"
        )
        assert (
            common.resolve_heading_form(
                manifest={"model": "section_classifier", "encoder": "jhu-clsp/mmBERT-base"}
            )
            == "normalized"
        )

        # Explicit heading_form in bibr_onnx.json always wins (even overriding v7/v6).
        bundle = tmp_path / "custom_bundle" / "onnx"
        bundle.mkdir(parents=True)
        (bundle / "bibr_onnx.json").write_text(
            json.dumps({"schema_version": 1, "heading_form": "raw"}), encoding="utf-8"
        )
        assert common.resolve_heading_form(model_dir=bundle) == "raw"
        assert common.resolve_heading_form(model_id=str(tmp_path / "custom_bundle")) == "raw"

        # Explicit "normalized" overrides a v7 model_id.
        assert (
            common.resolve_heading_form(
                manifest={"heading_form": "normalized"},
                model_id="scienceverse/bibr-section-classifier-v7-mmbert-small",
            )
            == "normalized"
        )

        # Invalid value fails loudly with ConfigurationError.
        with pytest.raises(ConfigurationError, match="heading_form"):
            common.resolve_heading_form(manifest={"heading_form": "stemmed"})

    async def test_v6_model_keeps_normalized_heading_while_v7_receives_raw(self, monkeypatch):
        seen_v6: list[str] = []
        seen_v7: list[str] = []

        async def capture_v6(items, **_kwargs):
            seen_v6.extend(item.heading for item in items)
            return [(CanonicalSection.METHODS, 0.95, True) for _ in items]

        async def capture_v7(items, **_kwargs):
            seen_v7.extend(item.heading for item in items)
            return [(CanonicalSection.METHODS, 0.95, True) for _ in items]

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel())
        )

        monkeypatch.setattr(sc, "_classify_trained_batch", capture_v6)
        await sc.classify_headers_batch_async(
            ["2.3 Behavioral Protocol"], settings=_make_v6_settings()
        )

        monkeypatch.setattr(sc, "_classify_trained_batch", capture_v7)
        await sc.classify_headers_batch_async(
            ["2.3 Behavioral Protocol"], settings=_make_v7_settings()
        )

        assert seen_v6 == ["behavioral protocol"]
        assert seen_v7 == ["2.3 Behavioral Protocol"]

    async def test_plain_test_double_without_runtime_metadata_defaults_to_normalized(
        self, monkeypatch
    ):
        """A custom non-runtime test double lacking heading_form/manifest/runtime
        defaults to 'normalized' even when settings name v7."""
        seen: list[str] = []

        async def capture(items, **_kwargs):
            seen.extend(item.heading for item in items)
            return [(CanonicalSection.METHODS, 0.95, True) for _ in items]

        monkeypatch.setattr(
            sc,
            "_get_trained_model_async",
            lambda *_a, **_k: _async_val(_FakeModel(runtime=None)),
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", capture)
        await sc.classify_headers_batch_async(
            ["2.3 Behavioral Protocol"], settings=_make_v7_settings()
        )
        assert seen == ["behavioral protocol"]

    async def test_classifier_resources_exposes_model_heading_form(self, monkeypatch):
        captured: list[str] = []

        class _FakeResources:
            def __init__(self) -> None:
                self._section = SimpleNamespace(
                    model=_FakeModel("raw"),
                    model_id="custom/local",
                    revision="main",
                )

            async def classify_sections(self, items):
                captured.extend(item.heading for item in items)
                return [
                    common.SectionPrediction(CanonicalSection.METHODS, True, 0.95) for _ in items
                ]

        settings = GlobalSettings()
        settings.ml.section_classifier_model_id = "custom/local"
        await sc.classify_headers_batch_async(
            ["3.1 MRI Acquisition"],
            classifier_resources=_FakeResources(),  # type: ignore[arg-type]
            settings=settings,
        )
        assert captured == ["3.1 MRI Acquisition"]

    def test_ml_runtime_torch_on_onnx_only_partial_hub_cache_raises_configuration_error(
        self, tmp_path: Path, monkeypatch
    ):
        """An ONNX-only partial Hub cache (no label_classes.json/model.safetensors)
        must raise an actionable ConfigurationError under ML_RUNTIME=torch instead
        of crashing with FileNotFoundError."""
        snapshot = tmp_path / "snapshots" / "2be80ea3"
        onnx_dir = snapshot / "onnx"
        onnx_dir.mkdir(parents=True)
        (onnx_dir / "model.onnx").write_bytes(b"\x08\x07")
        (onnx_dir / "bibr_onnx.json").write_text(
            json.dumps({"schema_version": 1, "model": "section_classifier"}),
            encoding="utf-8",
        )

        # Direct call to load_bundle_labels raises ConfigurationError (not FileNotFoundError).
        with pytest.raises(ConfigurationError, match="ONNX-only|ONNX bundle") as exc_info:
            common.load_bundle_labels(snapshot)
        assert "ML_RUNTIME=auto" in str(exc_info.value)

        # Full load_section_classifier with ML_RUNTIME=torch also raises ConfigurationError.
        monkeypatch.setattr("bibr.utils.ml_runtime.torch_available", lambda: True)
        monkeypatch.setattr(common, "_download_snapshot", lambda _repo, _rev: snapshot)
        settings = _make_v7_settings()
        settings.ml.runtime = "torch"

        with pytest.raises(ConfigurationError, match="ML_RUNTIME=torch") as load_exc:
            common.load_section_classifier(
                "scienceverse/bibr-section-classifier-v7-mmbert-small",
                revision="2be80ea3cef22e8d8c01421235b4906e20ac0920",
                device="cpu",
                settings=settings,
            )
        assert "ML_RUNTIME=auto" in str(load_exc.value)
        assert "label_classes.json" in str(load_exc.value)


# ---------------------------------------------------------------------------
# 3. All 3 deduplication paths preserve distinct body snippets & contexts
# ---------------------------------------------------------------------------


class TestAllThreeDeduplicationPaths:
    async def test_trained_model_dedup_includes_1500_char_body_snippet(self, monkeypatch):
        """Two identically worded headings with identical neighbors/position bucket
        but different body snippets (within 1,500 chars) must NOT collapse."""
        captured: list[common.HeaderContext] = []

        async def fake_trained(items, **_kwargs):
            captured.extend(items)
            out = []
            for item in items:
                if "recruited 120 adults" in item.body:
                    out.append((CanonicalSection.METHODS, 0.96, False))
                else:
                    out.append((CanonicalSection.RESULTS, 0.96, False))
            return out

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)

        # Force identical neighbors and identical "middle" position bucket for slots 2 and 4.
        headers = [
            "Introduction",
            "Study 1",
            "Participants in Experiment",
            "Study 2",
            "Participants in Experiment",
            "Discussion",
            "References",
        ]
        # Make neighbors identical around indices 1 and 3 using a symmetric pattern:
        headers = [
            "Background",
            "Study Block",
            "Participants in Cohort",
            "Study Block",
            "Participants in Cohort",
            "Study Block",
            "References",
        ]
        # Positions: idx 2 -> 2/6=0.333 ("early"), idx 4 -> 4/6=0.667 ("late").
        # Add padding so both fall in the exact same "middle" bucket (0.35 <= rp < 0.65).
        headers = [
            "Background",
            "Introduction",
            "Overview",
            "Study Block",
            "Participants in Cohort",  # idx 4 / 10 = 0.40 ("middle"), prev=Study Block, next=Study Block
            "Study Block",
            "Participants in Cohort",  # idx 6 / 10 = 0.60 ("middle"), prev=Study Block, next=Study Block
            "Study Block",
            "Discussion",
            "Limitations",
            "References",
        ]
        bodies = [""] * len(headers)
        bodies[4] = "We recruited 120 adults from the university pool."
        bodies[6] = "Across all 120 adults, mean accuracy reached 88% (p < .001)."

        results = await sc.classify_headers_batch_async(
            headers,
            body_snippets=bodies,
            settings=_make_v7_settings(escalation=False),
        )

        participant_items = [item for item in captured if item.heading == "Participants in Cohort"]
        assert len(participant_items) == 2
        assert results[4][0] == CanonicalSection.METHODS
        assert results[6][0] == CanonicalSection.RESULTS

    async def test_trained_model_dedup_collapses_when_first_1500_body_chars_match(
        self, monkeypatch
    ):
        """Differences strictly past the 1,500-char model truncation boundary
        produce identical model inputs and still dedup cleanly."""
        captured: list[common.HeaderContext] = []

        async def fake_trained(items, **_kwargs):
            captured.extend(items)
            return [(CanonicalSection.METHODS, 0.95, False) for _ in items]

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)

        headers = [
            "Background",
            "Introduction",
            "Overview",
            "Study Block",
            "Participants in Cohort",
            "Study Block",
            "Participants in Cohort",
            "Study Block",
            "Discussion",
            "Limitations",
            "References",
        ]
        shared_prefix = "A" * 1500
        bodies = [""] * len(headers)
        bodies[4] = shared_prefix + " tail one"
        bodies[6] = shared_prefix + " tail two"

        await sc.classify_headers_batch_async(
            headers,
            body_snippets=bodies,
            settings=_make_v7_settings(escalation=False),
        )

        participant_items = [item for item in captured if item.heading == "Participants in Cohort"]
        assert len(participant_items) == 1

    async def test_llm_escalation_dedup_keeps_distinct_participants_bodies_apart(self, monkeypatch):
        """Two 'Participants' headings with different body snippets escalating to
        the LLM must NOT collapse onto the first heading's snippet/result."""
        # Bypass exact alias for literal "Participants" so we exercise the exact
        # Astra fixture name through both model and LLM escalation.
        monkeypatch.setattr(
            sc, "_classify_lookup_full", lambda _h: (CanonicalSection.UNKNOWN, 0.0, False)
        )
        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )

        async def collapse_all(items, **_kwargs):
            return [(CanonicalSection.UNKNOWN, 0.4, None) for _ in items]

        llm_seen: list[tuple[list[str], list[str] | None]] = []

        async def fake_llm(texts, body_snippets=None, **_kwargs):
            llm_seen.append((list(texts), list(body_snippets) if body_snippets else None))
            return [
                (CanonicalSection.METHODS, 0.85)
                if body_snippets and "recruited" in body_snippets[i]
                else (CanonicalSection.RESULTS, 0.85)
                for i in range(len(texts))
            ]

        monkeypatch.setattr(sc, "_classify_trained_batch", collapse_all)
        monkeypatch.setattr(sc, "_classify_llm_batch", fake_llm)

        results = await sc.classify_headers_batch_async(
            ["Participants", "Participants"],
            body_snippets=[
                "We recruited 80 volunteers aged 18-30.",
                "Participants completed 94% of trials with mean RT 412 ms.",
            ],
            settings=_make_v7_settings(escalation=True),
        )

        assert len(llm_seen) == 1
        assert llm_seen[0][0] == ["Participants", "Participants"]
        assert results[0] == (CanonicalSection.METHODS, 0.85, None, "llm")
        assert results[1] == (CanonicalSection.RESULTS, 0.85, None, "llm")

    async def test_model_unavailable_llm_path_preserves_distinct_body_and_scope(self, monkeypatch):
        """Without a trained model, two identically worded headings with different
        body snippets or study scopes must NOT collapse onto the first occurrence."""
        monkeypatch.setattr(
            sc, "_classify_lookup_full", lambda _h: (CanonicalSection.UNKNOWN, 0.0, False)
        )
        monkeypatch.setattr(sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(None))

        llm_calls: list[tuple[list[str], list[str] | None, list[str | None] | None]] = []

        async def fake_llm(texts, body_snippets=None, scope_context=None, **_kwargs):
            llm_calls.append(
                (
                    list(texts),
                    list(body_snippets) if body_snippets else None,
                    list(scope_context) if scope_context else None,
                )
            )
            return [
                (CanonicalSection.METHODS, 0.85)
                if body_snippets and "recruited" in body_snippets[i]
                else (CanonicalSection.RESULTS, 0.85)
                for i in range(len(texts))
            ]

        monkeypatch.setattr(sc, "_classify_llm_batch", fake_llm)

        settings = GlobalSettings()
        settings.ml.section_classifier_model_id = None

        results = await sc.classify_headers_batch_async(
            ["Participants", "Participants", "Participants"],
            body_snippets=[
                "We recruited 60 students.",
                "Attrition was 5% and mean score was 7.2.",
                "We recruited 60 students.",
            ],
            scope_context=["Study 1", "Study 1", "Study 2"],
            settings=settings,
        )

        # All 3 have distinct (heading, body_snippet, scope) tuples!
        assert len(llm_calls) == 1
        assert llm_calls[0][0] == ["Participants", "Participants", "Participants"]
        assert llm_calls[0][2] == ["Study 1", "Study 1", "Study 2"]
        assert results[0][0] == CanonicalSection.METHODS
        assert results[1][0] == CanonicalSection.RESULTS
        assert results[2][0] == CanonicalSection.METHODS


# ---------------------------------------------------------------------------
# 4. Preserve is_top_level & stop blind confident-unknown escalation/overwrite
# ---------------------------------------------------------------------------


class TestIsTopLevelPreservationAndConfidentUnknown:
    async def test_high_confidence_unknown_neither_escalates_nor_overwrites_with_alias_prior(
        self, monkeypatch
    ):
        """A confident model 'unknown' (score >= 0.9, real is_top_level bool)
        must NOT escalate to the LLM and must NOT be overwritten by untrusted
        alias_prior (0.6)."""

        async def fake_trained(items, **_kwargs):
            return [(CanonicalSection.UNKNOWN, 0.95, False) for _ in items]

        async def fail_llm(*_args, **_kwargs):
            raise AssertionError("high-confidence unknown must not escalate to LLM")

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)
        monkeypatch.setattr(sc, "_classify_llm_batch", fail_llm)

        # Contains untrusted substring alias "limitations" -> populates alias_priors,
        # but high-confidence model UNKNOWN must stand untouched.
        results = await sc.classify_headers_batch_async(
            ["Limitations of Existing Theories"],
            settings=_make_v7_settings(escalation=True),
        )
        assert results == [(CanonicalSection.UNKNOWN, 0.95, False, None)]

    async def test_llm_fallback_preserves_explicit_is_top_level_false(self, monkeypatch):
        """When an LLM fallback replaces only the type on a non-confident model
        UNKNOWN carrying is_top_level=False, False must be preserved."""

        async def fake_trained(items, **_kwargs):
            return [(CanonicalSection.UNKNOWN, 0.65, False) for _ in items]

        async def fake_llm(texts, **_kwargs):
            return [(CanonicalSection.METHODS, 0.85) for _ in texts]

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)
        monkeypatch.setattr(sc, "_classify_llm_batch", fake_llm)

        results = await sc.classify_headers_batch_async(
            ["Stimuli"],
            settings=_make_v7_settings(escalation=True, min_confidence=0.5),
        )
        assert results == [(CanonicalSection.METHODS, 0.85, False, "llm")]

    async def test_alias_prior_fallback_preserves_explicit_is_top_level_false(self, monkeypatch):
        """When an untrusted alias_prior rescues a non-confident model UNKNOWN
        carrying is_top_level=False, False must be preserved."""

        async def fake_trained(items, **_kwargs):
            return [(CanonicalSection.UNKNOWN, 0.55, False) for _ in items]

        monkeypatch.setattr(
            sc, "_get_trained_model_async", lambda *_a, **_k: _async_val(_FakeModel("raw"))
        )
        monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)

        results = await sc.classify_headers_batch_async(
            ["Limitations of Existing Theories"],
            settings=_make_v7_settings(escalation=False, min_confidence=0.5),
        )
        assert results == [(CanonicalSection.DISCUSSION, 0.6, False, "alias_prior")]


# ---------------------------------------------------------------------------
# 5. STUDY_MARKER_RE.fullmatch exemption in parse_headings.py
# ---------------------------------------------------------------------------


class TestStudyMarkerFullmatchExemption:
    @staticmethod
    def _headers_for(candidate: str) -> list[str]:
        from bibr.structure.pdf_parser import PDFParser

        pages = [
            [
                {
                    "index": 0,
                    "label": "doc_title",
                    "content": "Paper Title",
                    "bbox_2d": [0, 0, 100, 20],
                },
                {
                    "index": 1,
                    "label": "text",
                    "content": "Opening sentence.",
                    "bbox_2d": [0, 25, 100, 40],
                },
                {
                    "index": 2,
                    "label": "paragraph_title",
                    "content": candidate,
                    "bbox_2d": [0, 45, 100, 60],
                },
                {
                    "index": 3,
                    "label": "text",
                    "content": "Body sentence.",
                    "bbox_2d": [0, 65, 100, 80],
                },
            ]
        ]
        parser = PDFParser(pages)
        contents = parser.parse()
        return [s.header for s in contents.sections]

    @pytest.mark.parametrize(
        "candidate",
        ["Study 1.", "Experiment 2.", "Exp. 3.", "Study 1a.", "Study II."],
    )
    def test_standalone_study_markers_with_period_are_kept(self, candidate: str):
        assert candidate in self._headers_for(candidate)

    @pytest.mark.parametrize(
        "candidate",
        ["Study 2 replicated.", "Best case.", "Data access.", "Study 1.."],
    )
    def test_non_standalone_period_fragments_are_still_rejected(self, candidate: str):
        assert candidate not in self._headers_for(candidate)


async def _async_val(val):
    return val

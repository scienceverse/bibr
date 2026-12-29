"""Standard mode makes no LLM call: one test per guard, under a tripwire.

Every site that would call a model in an XL run is handed the stand-in client
(or tested for it) and must take its no-LLM path without reaching a model. A
site that catches the stand-in's refusal would hide a missed guard behind a
``*_FAILED`` warning, so the ``tripwire`` fixture records every way a model
could be reached and fails the test that reached one.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from bibr.clients import ref_llm, skipped
from bibr.clients.llm import LLMClient
from bibr.clients.skipped import SkippedLlmClient
from bibr.config import GlobalSettings, MlOptions
from bibr.models import PaperAuthor, PaperMetadata, PaperReference
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    RegionSummary,
)
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.state import FileState
from bibr.processing_warnings import WarningCode
from bibr.schemas import CoreMetadataLLM


@pytest.fixture(autouse=True)
def tripwire(monkeypatch):
    """Every way a standard run could reach a model; the test ends on an empty list."""
    reached: list[str] = []

    def construct(self, *args, **kwargs):
        reached.append("LLMClient()")
        raise AssertionError("standard mode built an LLMClient")

    async def invoke(self, *args, **kwargs):
        reached.append("LLMClient._invoke_structured()")
        raise AssertionError("standard mode reached the model")

    async def parse_batch(*args, **kwargs):
        reached.append("ref_llm.parse_batch()")
        raise AssertionError("standard mode reached the reference parser server")

    refused = skipped._refused

    def refuse(name):
        reached.append(f"SkippedLlmClient.{name}()")
        return refused(name)

    monkeypatch.setattr(LLMClient, "__init__", construct)
    monkeypatch.setattr(LLMClient, "_invoke_structured", invoke)
    monkeypatch.setattr(ref_llm, "parse_batch", parse_batch)
    monkeypatch.setattr(skipped, "_refused", refuse)
    yield reached
    assert reached == []


def _codes(warnings) -> list[str]:
    return [w.code for w in warnings]


# ---------------------------------------------------------------------------
# Rows 5-7: core metadata. The tagger's answer stands in for the core call.
# ---------------------------------------------------------------------------


def _core_extractor(llm_client, llm_metadata: CoreMetadataLLM | None = None):
    from bibr.extract.extractor import MetadataExtractor

    contents = mock.Mock(spec=PaperContents)
    contents.sentences_df = pd.DataFrame(
        {
            "section_name": ["Title", "Abstract", "1. Introduction"],
            "text": ["A Normal Research Title", "Some abstract text.", "Some intro text."],
            "page_number": [1, 1, 1],
        }
    )
    contents.detected_headers = []
    contents.detected_footers = []
    contents.layout_hints = []
    contents.sections = [
        PaperSection(0, "Title", 1, None, CanonicalSection.TITLE, 1.0),
        PaperSection(1, "Abstract", 2, None, CanonicalSection.ABSTRACT, 1.0),
        PaperSection(2, "1. Introduction", 2, None, CanonicalSection.INTRODUCTION, 1.0),
    ]
    contents.sentences = []
    contents.processing_warnings = []
    ext = MetadataExtractor(contents, llm_client=llm_client)
    answer = llm_metadata or CoreMetadataLLM(
        title="A Normal Research Title", abstract="Some abstract text.", authors=[]
    )
    ext.core._call_core_llm = AsyncMock(return_value=answer)
    return ext


def test_the_extractors_keep_a_falsy_client_without_building_a_real_one():
    from bibr.extract.extractor import MetadataExtractor
    from bibr.extract.ref_extractor import ReferenceExtractor

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    client = SkippedLlmClient()

    assert ReferenceExtractor(contents, llm_client=client).llm_client is client
    assert MetadataExtractor(contents, llm_client=client).llm_client is client


async def test_empty_authors_skip_the_recovery_and_leave_no_trace():
    ext = _core_extractor(SkippedLlmClient())
    ext.core._recover_empty_authors = AsyncMock()

    await ext.extract_core_metadata()

    ext.core._recover_empty_authors.assert_not_awaited()
    assert ext.metadata.authors == []
    assert "VAL_AUTHOR_RECOVERY_DEGRADED" not in {i.code for i in ext.core.validation_issues}
    codes = _codes(ext.contents.processing_warnings)
    assert WarningCode.AUTHORS_EMPTY in codes
    assert WarningCode.AUTHORS_LLM_FAILED not in codes


def _tagger_alone_extractor(tagged, *, paged: bool = True):
    """A real extractor under standard settings: the tagger's answer, no client to ask."""
    from bibr.extract.extractor import MetadataExtractor
    from bibr.run_mode import standard_settings

    ext = _core_extractor(SkippedLlmClient())
    ext.contents.front_tagger_result = tagged
    ext.contents.region_summaries = (
        [RegionSummary(page=1, index=0, label="text", bbox=None)] if paged else []
    )
    settings = standard_settings(GlobalSettings())
    ext = MetadataExtractor(ext.contents, llm_client=SkippedLlmClient(), settings=settings)
    return ext


def _tagged(*, conf: float = 0.99, problems=(), title="A Tagged Title"):
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.schemas import AuthorLLM, AuthorsLLM, TitleKeywordsLLM

    return TaggedFrontMatter(
        title_keywords=TitleKeywordsLLM(
            title=title,
            abstract="The tagger read this abstract.",
            keywords=["memory"],
            journal="Journal of Memory",
            volume="12",
            issue="3",
            publisher="Example Press",
            published="2021-05-04",
        ),
        byline=AuthorsLLM(authors=[AuthorLLM(given="Ana", family="Ruiz")]),
        confidence={"title": conf, "authors": conf, "abstract": conf},
        problems=list(problems),
    )


async def test_standard_settings_take_the_core_metadata_from_the_tagger_alone():
    ext = _tagger_alone_extractor(_tagged())

    await ext.extract_core_metadata()

    assert ext.metadata.title == "A Tagged Title"
    assert ext.metadata.abstract == "The tagger read this abstract."
    assert ext.metadata.keywords == ["memory"]
    assert [(a.given, a.family) for a in ext.metadata.authors] == [("Ana", "Ruiz")]
    assert ext.metadata._field_decisions.sources()["author"] == "front_tagger"
    assert _codes(ext.contents.processing_warnings) == []


async def test_a_standard_run_withholds_the_tagged_issue_and_publisher():
    tagged = _tagged()
    ext = _tagger_alone_extractor(tagged)

    await ext.extract_core_metadata()

    assert ext.metadata.issue is None
    assert ext.metadata.publisher is None
    # The fields that pass the same check stay, an exact date among them.
    assert ext.metadata.journal == "Journal of Memory"
    assert ext.metadata.volume == "12"
    assert ext.metadata.published == "2021-05-04"
    # The tagger's own answer is not changed: the title decision still reads it.
    assert tagged.title_keywords.publisher == "Example Press"


async def test_a_flagged_answer_is_kept_and_reported_not_sent_to_a_model():
    ext = _tagger_alone_extractor(_tagged(conf=0.3, problems=["affiliations_unlinked"]))

    await ext.extract_core_metadata()

    assert ext.metadata.title == "A Tagged Title"
    assert [a.family for a in ext.metadata.authors] == ["Ruiz"]
    warnings = {w.code: w.message for w in ext.contents.processing_warnings}
    assert "affiliations_unlinked" in warnings[WarningCode.FRONT_TAGGER_FLAGGED]
    assert "low_confidence_title" in warnings[WarningCode.FRONT_TAGGER_FLAGGED]


async def test_no_tagger_answer_on_a_paged_input_leaves_the_front_matter_empty():
    ext = _tagger_alone_extractor(None, paged=True)

    await ext.extract_core_metadata()

    codes = _codes(ext.contents.processing_warnings)
    assert WarningCode.FRONT_TAGGER_UNAVAILABLE in codes
    assert WarningCode.FRONT_MATTER_NOT_READ not in codes
    assert ext.metadata.authors == []
    assert not ext.metadata.abstract


async def test_the_xl_run_settings_still_ask_the_client_for_the_core_call():
    from bibr.extract.extractor import MetadataExtractor
    from bibr.schemas import AuthorLLM

    ext = _core_extractor(SkippedLlmClient())
    answering = MagicMock(
        extract_core_metadata=AsyncMock(
            return_value=CoreMetadataLLM(
                title="From The Model", authors=[AuthorLLM(given="Bo", family="Lee")]
            )
        )
    )
    ext = MetadataExtractor(ext.contents, llm_client=answering, settings=GlobalSettings())

    await ext.extract_core_metadata()

    answering.extract_core_metadata.assert_awaited_once()
    assert ext.metadata.title == "From The Model"
    assert WarningCode.FRONT_TAGGER_FLAGGED not in _codes(ext.contents.processing_warnings)


async def test_the_credit_statement_still_recovers_authors_in_standard_mode():
    ext = _core_extractor(SkippedLlmClient())

    with mock.patch(
        "bibr.extract.core_metadata.credit_statement_authors", return_value=[("Ada", "Lovelace")]
    ):
        await ext.extract_core_metadata()

    assert [(a.given, a.family) for a in ext.metadata.authors] == [("Ada", "Lovelace")]
    assert "VAL_AUTHOR_CREDIT_RECOVERED" in {i.code for i in ext.core.validation_issues}


# The shipped classifiers: a model set away from its default is an override, whose
# errors also carry MODEL_OVERRIDE_INFERENCE_FAILED (bibr.utils.model_overrides).
_SHIPPED_PAPER = MlOptions.model_fields["paper_classifier_model_id"].default
_SHIPPED_SECTION = MlOptions.model_fields["section_classifier_model_id"].default


def _classifier_extractor(model_id=_SHIPPED_PAPER):
    ext = _core_extractor(SkippedLlmClient())
    ext.core._settings = GlobalSettings(ml={"paper_classifier_model_id": model_id})
    ext.core._explicit_classifier_runtime = False
    return ext


@pytest.mark.parametrize(
    ("outage", "reason"),
    [
        (AsyncMock(return_value=None), "trained classifier unavailable"),
        (AsyncMock(side_effect=RuntimeError("gone")), "trained classifier raised RuntimeError"),
    ],
)
async def test_an_unavailable_paper_classifier_leaves_the_class_empty_and_the_export_not_final(
    monkeypatch, outage, reason
):
    from bibr.processing_warnings import NOT_FINAL_CODES
    from bibr.structure import paper_classifier

    ext = _classifier_extractor()
    monkeypatch.setattr(paper_classifier, "classify_paper_async", outage)

    await ext.extract_core_metadata()

    warnings = {w.code: w.message for w in ext.contents.processing_warnings}
    assert warnings[WarningCode.PAPER_CLASSIFIER_DEGRADED] == (
        f"{reason}; standard mode has no LLM fallback"
    )
    # With no LLM to cover the gap, an outage is a failure, not a final answer.
    assert warnings[WarningCode.PAPER_CLASSIFICATION_FAILED] == (
        "the trained classifier did not answer and standard mode has no LLM fallback"
    )
    assert warnings.keys() & NOT_FINAL_CODES == {WarningCode.PAPER_CLASSIFICATION_FAILED}
    assert not ext.metadata.paper_type


async def test_a_paper_with_nothing_to_classify_is_not_a_classifier_outage(monkeypatch):
    from bibr.structure import paper_classifier

    ext = _classifier_extractor()
    classify = AsyncMock(return_value=None)
    monkeypatch.setattr(paper_classifier, "classify_paper_async", classify)

    result = await ext.core._classify_paper("", "", CoreMetadataLLM(authors=[]), "text")

    classify.assert_not_awaited()
    assert result[0] == ""
    assert ext.contents.processing_warnings == []


async def test_a_paper_classifier_set_to_none_leaves_the_class_empty_and_final(monkeypatch):
    """Turning the classifier off is a setting: the same input gives the same export."""
    ext = _classifier_extractor(model_id=None)

    result = await ext.core._classify_paper(
        "A Title", "An abstract.", CoreMetadataLLM(authors=[]), "text"
    )

    assert result == ("", "", "", None, None)
    assert ext.contents.processing_warnings == []


async def test_a_low_confidence_paper_type_is_not_escalated(monkeypatch):
    from bibr.structure import paper_classifier

    settings = GlobalSettings(
        ml={
            "paper_classifier_model_id": "some/model",
            "paper_classifier_llm_escalation": True,
            "paper_classifier_min_confidence": 0.9,
        }
    )
    monkeypatch.setattr(
        paper_classifier,
        "classify_paper_async",
        AsyncMock(return_value=("", 0.0, "", 0.0, "empirical", 0.2)),
    )

    async def classify(client):
        ext = _core_extractor(client)
        ext.core._settings = settings
        ext.core._explicit_classifier_runtime = False
        return ext, await ext.core._classify_paper("T", "A", CoreMetadataLLM(authors=[]), "text")

    ext, (paper_type, *_rest) = await classify(SkippedLlmClient())
    assert paper_type == "empirical"
    assert ext.core._paper_type_source == "classifier"

    # The same paper with a client that answers is escalated: the guard, not the
    # settings, is what stops the call.
    answering = MagicMock(
        label_paper_type=AsyncMock(
            return_value=SimpleNamespace(paper_type="theoretical", confidence=0.8)
        )
    )
    ext, (paper_type, *_rest) = await classify(answering)
    assert paper_type == "theoretical"
    answering.label_paper_type.assert_awaited_once()


# ---------------------------------------------------------------------------
# Rows 8a and 8b: section classification
# ---------------------------------------------------------------------------


async def _trained_model_gives_unknown(monkeypatch, *, model_available: bool):
    import bibr.structure.section_classifier as sc

    calls = {"llm": 0}

    async def fake_trained(pairs):
        return [(CanonicalSection.UNKNOWN, 0.3, None) for _ in pairs]

    async def fake_llm(texts, **kwargs):
        calls["llm"] += 1
        return [(CanonicalSection.ETHICS, 0.85) for _ in texts]

    async def fake_get_model(*args):
        return object() if model_available else None

    monkeypatch.setattr(sc, "_classify_trained_batch", fake_trained)
    monkeypatch.setattr(sc, "_classify_llm_batch", fake_llm)
    monkeypatch.setattr(sc, "_get_trained_model_async", fake_get_model)
    return sc, calls


async def test_section_escalation_is_not_sent_to_the_llm(monkeypatch):
    from bibr.config import Settings

    monkeypatch.setattr(Settings.ml, "section_classifier_llm_escalation", True)
    sc, calls = await _trained_model_gives_unknown(monkeypatch, model_available=True)
    header = "limitations of existing theories"

    fast = await sc.classify_headers_batch_async([header], llm_client=SkippedLlmClient())
    assert calls["llm"] == 0
    assert fast == [(CanonicalSection.DISCUSSION, 0.6, None, "alias_prior")]

    # With a client that answers, the same header is escalated.
    answered = await sc.classify_headers_batch_async(
        ["patient consent and irb"], llm_client=object()
    )
    assert calls["llm"] == 1
    assert answered == [(CanonicalSection.ETHICS, 0.85, None, "llm")]


_HEADERS = ["limitations of existing theories", "wholly unfamiliar heading"]


@pytest.mark.parametrize(
    ("model_id", "warning", "final"),
    [
        # A setting, not an outage: the alias table is the classifier, and the answer is final.
        (None, "SECTION_CLASSIFIER_DEGRADED_STANDARD_WARNING", True),
        # A classifier that is set up and did not load, with no LLM tier to take over.
        ("some/model", "SECTION_CLASSIFIER_FAILED_WARNING", False),
    ],
)
async def test_headers_with_no_trained_model_keep_their_alias_prior(
    monkeypatch, model_id, warning, final
):
    from bibr.config import Settings
    from bibr.processing_warnings import NOT_FINAL_CODES
    from bibr.structure import section_classifier

    monkeypatch.setattr(Settings.ml, "section_classifier_model_id", model_id)
    sc, calls = await _trained_model_gives_unknown(monkeypatch, model_available=False)
    warnings: list = []

    results = await sc.classify_headers_batch_async(
        _HEADERS, llm_client=SkippedLlmClient(), degradation_warnings=warnings
    )

    assert calls["llm"] == 0
    assert results == [
        (CanonicalSection.DISCUSSION, 0.6, None, "alias_prior"),
        (CanonicalSection.UNKNOWN, 0.0, None, None),
    ]
    # One warning, however many places noticed the missing tier.
    assert warnings == [getattr(section_classifier, warning)]
    assert (warnings[0].code in NOT_FINAL_CODES) is not final


async def _classify_with_the_model_set_up(sc, *, classifier_resources=None):
    from bibr.run_mode import standard_settings

    settings = standard_settings(
        GlobalSettings(ml={"section_classifier_model_id": _SHIPPED_SECTION})
    )
    warnings: list = []
    results = await sc.classify_headers_batch_async(
        _HEADERS,
        llm_client=SkippedLlmClient(),
        classifier_resources=classifier_resources,
        settings=settings,
        degradation_warnings=warnings,
    )
    return results, warnings


async def test_a_trained_classifier_that_fails_to_classify_is_a_failure_in_standard(monkeypatch):
    from bibr.structure.section_classifier import SECTION_CLASSIFIER_FAILED_WARNING

    sc, calls = await _trained_model_gives_unknown(monkeypatch, model_available=True)

    async def exploding(items, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sc, "_classify_trained_batch", exploding)

    results, warnings = await _classify_with_the_model_set_up(sc)

    assert calls["llm"] == 0
    assert results[0] == (CanonicalSection.DISCUSSION, 0.6, None, "alias_prior")
    assert warnings == [SECTION_CLASSIFIER_FAILED_WARNING]


async def test_a_degraded_serve_classifier_resource_is_a_failure_in_standard():
    from bibr.structure import section_classifier as sc

    class Degraded:
        async def classify_sections(self, items):
            return None

    results, warnings = await _classify_with_the_model_set_up(sc, classifier_resources=Degraded())

    assert results[0] == (CanonicalSection.DISCUSSION, 0.6, None, "alias_prior")
    assert warnings == [sc.SECTION_CLASSIFIER_FAILED_WARNING]


# ---------------------------------------------------------------------------
# Row 9: implicit sections
# ---------------------------------------------------------------------------


def _front_matter_contents() -> PaperContents:
    sections = [
        PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
        PaperSection(1, "Paper Title", 1, 0, CanonicalSection.UNKNOWN),
        PaperSection(2, "Method", 1, 0, CanonicalSection.METHODS),
    ]
    sentences = [
        PaperSentence(1, "Abstract text.", 1, 1, page_number=1),
        PaperSentence(2, "More abstract.", 1, 2, page_number=1),
        PaperSentence(3, "Intro here.", 1, 3, page_number=1),
        PaperSentence(4, "More intro.", 1, 4, page_number=2),
        PaperSentence(5, "Method.", 2, 5, page_number=2),
    ]
    return PaperContents(
        sentences=sentences,
        sections=sections,
        tables=[],
        links=[],
        sections_text={1: "Abstract text. More abstract. Intro here. More intro.", 2: "Method."},
        detected_title="Paper Title",
    )


def _sections_of(contents: PaperContents):
    return [(s.header, s.section_type) for s in contents.sections]


async def test_implicit_sections_take_the_positional_fallback_without_a_failure():
    from bibr.structure.implicit_sections import detect_implicit_sections

    # The failure path: the detector answered nothing, so the positional fallback decides.
    failed = _front_matter_contents()
    with mock.patch(
        "bibr.structure.implicit_sections._detect_via_llm",
        new_callable=AsyncMock,
        return_value=None,
    ):
        await detect_implicit_sections(failed, llm_client=MagicMock(close=AsyncMock()))

    fast = _front_matter_contents()
    with mock.patch(
        "bibr.structure.implicit_sections._detect_via_llm",
        new_callable=AsyncMock,
        side_effect=AssertionError("standard mode must not detect with the LLM"),
    ) as detect:
        await detect_implicit_sections(fast, llm_client=SkippedLlmClient())

    detect.assert_not_awaited()
    assert CanonicalSection.ABSTRACT in {s.section_type for s in fast.sections}
    assert _sections_of(fast) == _sections_of(failed)
    assert fast.processing_warnings == []


# ---------------------------------------------------------------------------
# Rows 10 to 12: references
# ---------------------------------------------------------------------------

_REF1 = "Smith, J., & Jones, K. (2020). Attention and memory. Psych Review, 12(3), 45-67."
_REF2 = "Doe, A. (2019). Seeing things clearly. Journal of Vision, 2, 11-20."
_REF3 = "Nguyen, T. H. (2021). Replication in the wild. Meta Science, 4(1), 1-19."
_REF4 = "World Health Organization. (2018). Global report on falls. WHO Press."


def _ref_contents(region_summaries=()) -> mock.Mock:
    contents = mock.Mock(spec=PaperContents)
    contents.native_ref_strings = None
    contents.ref_line_geometry = None
    contents.region_summaries = list(region_summaries)
    contents.processing_warnings = []
    contents.reference_yield_receipt = None
    contents.sections = []
    contents.sentences = []
    return contents


def _reference_extractor(contents, **settings):
    from bibr.extract.ref_extractor import ReferenceExtractor

    return ReferenceExtractor(
        contents, settings=GlobalSettings(**settings), llm_client=SkippedLlmClient()
    )


def _crf_segments(monkeypatch, segments):
    segmenter = mock.Mock()
    segmenter.segment = mock.Mock(return_value=segments)
    monkeypatch.setattr("bibr.extract.ref_extractor._get_ner_segmenter", lambda *_a: segmenter)


def _attempts(extractor):
    return [(a.strategy, a.reason_flags) for a in extractor._segmentation_attempts]


async def test_reference_segmentation_has_no_llm_tier_in_its_fallback_chain(monkeypatch):
    extractor = _reference_extractor(
        _ref_contents(), REF_SEG_LLM_FALLBACK=True, REF_SEG_REGION_ANCHORS=False
    )
    _crf_segments(monkeypatch, ["Smith J. (2020). Reference. Journal 1:1-5."])

    segments = await extractor._segment_fallback_chain("source reference text")

    assert segments == ["Smith J. (2020). Reference. Journal 1:1-5."]
    assert _attempts(extractor) == [
        ("region", ("tier_disabled",)),
        ("llm_anchor", ("tier_disabled",)),
        ("crf", ()),
    ]
    [warning] = extractor.contents.processing_warnings
    assert warning.code == WarningCode.REF_SEG_CRF_FALLBACK
    assert warning.message == "standard mode has no LLM tier"


async def test_an_explicit_llm_segmentation_strategy_falls_through_to_the_crf(monkeypatch):
    extractor = _reference_extractor(_ref_contents())
    _crf_segments(monkeypatch, ["crf segment"])

    segments = await extractor._segment_llm_then_crf("some ref text", try_region=False)

    assert segments == ["crf segment"]
    assert _attempts(extractor) == [("llm_anchor", ("tier_disabled",)), ("crf", ())]
    assert [w.message for w in extractor.contents.processing_warnings] == [
        "standard mode has no LLM tier"
    ]


async def test_an_explicit_llm_segmentation_strategy_still_tries_the_region_anchors(monkeypatch):
    summaries = [
        RegionSummary(page=9, index=i, label="reference_content", bbox=None, content=ref)
        for i, ref in enumerate((_REF1, _REF2, _REF3, _REF4))
    ]
    extractor = _reference_extractor(_ref_contents(summaries))
    crf = mock.Mock()
    monkeypatch.setattr("bibr.extract.ref_extractor._get_ner_segmenter", crf)

    segments = await extractor._segment_llm_then_crf(
        "\n".join([_REF1, _REF2, _REF3, _REF4]), try_region=True
    )

    assert len(segments) == 4
    assert segments[0].startswith("Smith, J.")
    crf.assert_not_called()


@pytest.mark.parametrize("asked", ["llm", "llm-chunked", "ref-llm", "LLM"])
def test_an_llm_parse_strategy_is_coerced_to_the_local_parser(asked):
    from bibr.extract.ref_extractor import _resolve_ref_strategies

    settings = GlobalSettings()
    assert _resolve_ref_strategies("geom", asked, settings=settings, llm_skipped=True) == (
        "geom",
        "ner",
    )
    # Not in standard mode: the strategy is what was asked.
    assert _resolve_ref_strategies("geom", asked, settings=settings)[1] == asked.lower()


@pytest.mark.parametrize("asked", ["ner", "off"])
def test_the_local_parse_strategies_are_kept_in_standard_mode(asked):
    from bibr.extract.ref_extractor import _resolve_ref_strategies

    assert _resolve_ref_strategies(None, asked, settings=GlobalSettings(), llm_skipped=True)[1] == (
        asked
    )


async def test_extract_parses_with_the_local_parser_whatever_the_setting_says(monkeypatch):
    refs = [_REF1, _REF2, _REF3]
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = _reference_extractor(
        contents,
        REF_SEG_STRATEGY="llm",
        REF_PARSE_STRATEGY="llm",
        REF_NER_LLM_FALLBACK=True,
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
    )
    _crf_segments(monkeypatch, refs)
    parsed = [
        PaperReference(
            bib_id=index,
            title=f"Reference {index}",
            authors="Smith J",
            year=2020,
            container="Journal",
            volume=None,
            first_page=None,
        )
        for index, _ in enumerate(refs, start=1)
    ]
    ner = mock.Mock(return_value=parsed)
    monkeypatch.setattr(extractor, "_parse_references_ner", ner)
    ref_df = pd.DataFrame({"text": refs, "page_number": [9, 9, 9]})

    result = await extractor.extract(ref_df)

    ner.assert_called_once()
    assert [ref.title for ref in result] == [ref.title for ref in parsed]
    assert contents.reference_review_receipt is None


async def test_the_ner_review_is_skipped_for_a_configured_server(monkeypatch):
    from bibr.extract.ref_extractor import _parse_refs_via_ner

    extractor = _reference_extractor(
        _ref_contents(),
        REF_NER_LLM_FALLBACK=True,
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
    )
    review = AsyncMock()
    monkeypatch.setattr(extractor, "_parse_references_ner_review_aligned", review)
    monkeypatch.setattr(extractor, "_parse_references_ner", mock.Mock(return_value=["parsed"]))

    assert await _parse_refs_via_ner(extractor, "text", ["r1"]) == ["parsed"]
    review.assert_not_awaited()


async def test_the_aligned_ner_review_returns_the_ner_parse_untouched(monkeypatch):
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = _reference_extractor(
        contents,
        REF_NER_LLM_FALLBACK=True,
        REF_LLM_BASE_URL="http://reference.test/v1",
        REF_LLM_MODEL="trained-ref",
    )
    original = [None, mock.sentinel.second]
    monkeypatch.setattr(
        extractor, "_parse_references_ner_aligned", mock.Mock(return_value=original)
    )

    result = await extractor._parse_references_ner_review_aligned(["Work 2020", "Work 2021"])

    assert result is original
    assert contents.reference_review_receipt is None


# ---------------------------------------------------------------------------
# Row 13: Tier 3 citations
# ---------------------------------------------------------------------------


def _citation_inputs():
    """Two author-year citations: Jones is in the reference list, Smith is not."""
    sentences = [
        PaperSentence(
            text_id=1,
            text="This was shown by Smith (2018) in detail.",
            section_id=1,
            paragraph_id=1,
            page_number=1,
        ),
        PaperSentence(
            text_id=2,
            text="As Jones (2019) reported.",
            section_id=1,
            paragraph_id=2,
            page_number=1,
        ),
    ]
    sections = [PaperSection(section_id=1, header="Intro", level=1, parent_section_id=0)]
    references = [
        PaperReference(
            bib_id=1,
            title="Another study",
            first_page=None,
            volume=None,
            authors="Jones",
            year=2019,
            container=None,
        )
    ]
    return sentences, sections, references


async def test_tier_three_is_skipped_and_tiers_one_and_two_still_run():
    from bibr.structure.citation_linker import detect_bib_xrefs_with_receipt

    sentences, sections, references = _citation_inputs()

    xrefs, receipt = await detect_bib_xrefs_with_receipt(
        sentences, sections, references, llm_client=SkippedLlmClient()
    )

    # The citation the reference list settles is linked on the deterministic tiers.
    assert [(x.text_id, x.xref_id, x.tier) for x in xrefs] == [(2, 1, "author-year")]
    # The other stays unlinked, and no Tier 3 candidate or failed call is recorded for it.
    [unlinked] = [c for c in receipt.candidates if not c.accepted]
    assert (unlinked.text_id, unlinked.style) == (1, "author-year")
    assert unlinked.rejection_reasons == ("no_reference_match",)


async def test_the_unlinked_citations_are_counted_on_the_paper():
    from bibr.pipeline.stages.post_parse import _link_citations

    sentences, sections, references = _citation_inputs()
    contents = PaperContents(
        sentences=sentences, sections=sections, tables=[], links=[], sections_text={}
    )
    metadata = PaperMetadata(doi="", title="T", references=references)

    await _link_citations(contents, metadata, "h", SkippedLlmClient())

    assert contents.llm_skipped == {"citations": 1}
    assert WarningCode.CITATION_LLM_FAILED not in _codes(contents.processing_warnings)


# ---------------------------------------------------------------------------
# Row 14: equations
# ---------------------------------------------------------------------------


def _equation_inputs():
    sections = [
        PaperSection(
            section_id=1,
            header="Results",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.RESULTS,
        )
    ]
    sentences = [
        PaperSentence(text_id=1, text="t(28) = 3.42, p < .001", section_id=1, paragraph_id=1),
        PaperSentence(text_id=2, text="Ambiguous (data 123) result.", section_id=1, paragraph_id=2),
    ]
    return sentences, sections


async def test_equations_keep_the_regex_rows_and_count_the_candidates_unread():
    from bibr.extract.equation_extractor import EquationExtractor

    sentences, sections = _equation_inputs()
    regex_only = await EquationExtractor().extract_with_llm_fallback(
        sentences, sections, llm_client=None
    )
    extractor = EquationExtractor()

    equations = await extractor.extract_with_llm_fallback(
        sentences, sections, llm_client=SkippedLlmClient()
    )

    assert regex_only
    assert equations == regex_only
    assert extractor.llm_skipped_candidates == 1
    assert extractor.llm_batch_failures == []


async def test_the_unread_equation_candidates_are_counted_on_the_paper():
    from bibr.pipeline.stages.post_parse import _extract_metadata_and_equations

    sentences, sections = _equation_inputs()
    contents = SimpleNamespace(
        sentences=sentences,
        sections=sections,
        preparsed_metadata=None,
        processing_warnings=[],
        equations=None,
        llm_skipped={},
    )
    metadata = PaperMetadata(doi="", title="T")
    extractor = SimpleNamespace(
        extract_all_metadata=AsyncMock(return_value=metadata), validation_issues=[]
    )

    with mock.patch("bibr.extract.extractor.MetadataExtractor", return_value=extractor):
        result = await _extract_metadata_and_equations(contents, "h", False, SkippedLlmClient())

    assert result is metadata
    assert contents.equations
    assert contents.llm_skipped == {"equations": 1}
    assert contents.processing_warnings == []


# ---------------------------------------------------------------------------
# Row 15: research integrity
# ---------------------------------------------------------------------------


async def test_research_integrity_keeps_the_statements_unparsed():
    from bibr.extract.field_decisions import field_decisions_of
    from bibr.extract.research_integrity import extract_structured_integrity

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[PaperAuthor(author_id=1, given="A", family="B", affiliation="Uni X")],
    )

    await extract_structured_integrity(contents, metadata, SkippedLlmClient(), "h")

    assert metadata.funding == []
    assert contents.llm_skipped == {"integrity": 1}
    assert contents.processing_warnings == []
    assert field_decisions_of(metadata).rules()["funding"] == "skipped_standard_mode"


async def test_the_funding_rules_read_the_funders_and_leave_the_rest_unparsed():
    from bibr.extract.field_decisions import field_decisions_of
    from bibr.extract.research_integrity import extract_structured_integrity
    from bibr.paper_contents import CanonicalSection, PaperSection, PaperSentence

    statement = (
        "This work was supported by the National Science Foundation (grant no. BCS-1734304)."
    )
    contents = PaperContents(
        sentences=[PaperSentence(text_id=1, text=statement, section_id=1, paragraph_id=1)],
        sections=[
            PaperSection(
                section_id=1,
                header="Funding",
                level=1,
                parent_section_id=None,
                section_type=CanonicalSection.FUNDING,
            )
        ],
        tables=[],
        links=[],
        sections_text={},
    )
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[PaperAuthor(author_id=1, given="A", family="B", affiliation="Uni X")],
    )

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", funding_rules=True
    )

    assert [(f.funder, f.award_ids) for f in metadata.funding] == [
        ("National Science Foundation", ["BCS-1734304"])
    ]
    ledger = field_decisions_of(metadata)
    assert ledger.sources()["funding"] == "rules"
    assert ledger.superseded == []  # decided once, by the rules
    assert ledger.rules()["affiliations"] == "skipped_standard_mode"
    assert metadata.affiliations == []
    assert contents.llm_skipped == {"integrity_parts": 1, "integrity_affiliations": 1}
    assert contents.processing_warnings == []


async def test_the_funding_rules_keep_the_funders_an_input_declares():
    from bibr.extract.research_integrity import extract_structured_integrity
    from bibr.models import FundingEntry

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    declared = [FundingEntry(funder="Example Council", award_ids=["EC-1"])]
    metadata = PaperMetadata(
        doi="",
        title="T",
        funding_statement="Funded by the Example Council (EC-1) and the Other Foundation.",
        funding=declared,
    )
    contents.preparsed_metadata = metadata

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", funding_rules=True
    )

    assert metadata.funding == declared
    assert contents.llm_skipped == {"integrity": 1}


async def test_declared_funders_are_not_reported_as_not_produced():
    from bibr.extract.research_integrity import extract_structured_integrity
    from bibr.models import FundingEntry

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    declared = [FundingEntry(funder="Example Council", award_ids=["EC-1"])]
    metadata = PaperMetadata(
        doi="",
        title="T",
        funding_statement="Funded by the Example Council (EC-1).",
        funding=declared,
        authors=[
            PaperAuthor(
                author_id=1,
                given="A",
                family="B",
                affiliation="Example University, Utrecht, The Netherlands",
            )
        ],
    )
    contents.preparsed_metadata = metadata

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", funding_rules=True, affiliation_rules=True
    )

    assert metadata.funding == declared
    assert contents.llm_skipped == {"integrity_parts": 1}


async def test_the_affiliation_rules_read_the_parts_of_each_row():
    from bibr.extract.field_decisions import field_decisions_of
    from bibr.extract.research_integrity import extract_structured_integrity
    from bibr.models import Affiliation

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[
            PaperAuthor(
                author_id=1,
                given="A",
                family="B",
                affiliation="Department of Psychology, Example University, Utrecht, The Netherlands",
            ),
            PaperAuthor(author_id=2, given="C", family="D", affiliation="Example University"),
        ],
        # A row the tagger printed that no author carries.
        affiliations=[Affiliation(text="Example Agency, London UK")],
    )

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", affiliation_rules=True
    )

    rows = [
        (a.text, a.institution, a.department, a.city, a.country, a.author_ids)
        for a in metadata.affiliations
    ]
    assert rows == [
        (
            "Department of Psychology, Example University, Utrecht, The Netherlands",
            "Example University",
            "Department of Psychology",
            "Utrecht",
            "The Netherlands",
            [1],
        ),
        ("Example University", "Example University", None, None, None, [2]),
        ("Example Agency, London UK", "Example Agency", None, "London", "UK", []),
    ]
    assert field_decisions_of(metadata).sources()["affiliations"] == "rules"
    assert field_decisions_of(metadata).superseded == []
    assert contents.llm_skipped == {"integrity_parts": 1}
    assert contents.processing_warnings == []


async def test_the_affiliation_rules_keep_a_parse_already_made():
    from bibr.extract.research_integrity import extract_structured_integrity
    from bibr.models import Affiliation

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    text = "Univ A, Paris, France"
    declared = [Affiliation(text=text, institution="Univ A", country="France", author_ids=[1])]
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[PaperAuthor(author_id=1, given="A", family="B", affiliation=text)],
        affiliations=declared,
    )

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", affiliation_rules=True
    )

    assert metadata.affiliations == declared
    assert contents.llm_skipped == {"integrity": 1}


async def test_the_funding_rules_need_a_statement():
    from bibr.extract.research_integrity import extract_structured_integrity

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    metadata = PaperMetadata(
        doi="",
        title="T",
        authors=[PaperAuthor(author_id=1, given="A", family="B", affiliation="Uni X")],
    )

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", funding_rules=True
    )

    assert metadata.funding == []
    assert contents.llm_skipped == {"integrity": 1}


def _paper_with(*parts):
    """A paper with two authors, from (section type, header, sentences)."""
    from bibr.paper_contents import PaperSection, PaperSentence

    sentences, sections = [], []
    for number, (section_type, header, texts) in enumerate(parts, 1):
        sections.append(
            PaperSection(
                section_id=number,
                header=header,
                level=1,
                parent_section_id=None,
                section_type=section_type,
            )
        )
        for text in texts:
            row = len(sentences) + 1
            sentences.append(
                PaperSentence(text_id=row, text=text, section_id=number, paragraph_id=row)
            )
    contents = PaperContents(
        sentences=sentences, sections=sections, tables=[], links=[], sections_text={}
    )
    authors = [
        PaperAuthor(author_id=1, given="Ana", family="Silva", affiliation=""),
        PaperAuthor(author_id=2, given="Omar", family="Morn", affiliation=""),
    ]
    return contents, PaperMetadata(doi="", title="T", authors=authors)


async def _read_roles(contents, metadata, **rules):
    from bibr.extract.research_integrity import extract_structured_integrity

    await extract_structured_integrity(
        contents, metadata, SkippedLlmClient(), "h", **(rules or {"contribution_rules": True})
    )
    return [author.role for author in metadata.authors]


async def test_the_contribution_rules_give_each_author_their_roles():
    from bibr.extract.field_decisions import FieldCandidate, apply_decision, decide_authors
    from bibr.paper_contents import CanonicalSection

    statement = ["AS: Conceptualization, Software.", "OM: Supervision."]
    contents, metadata = _paper_with(
        (CanonicalSection.AUTHOR_CONTRIBUTIONS, "Author contributions", statement)
    )
    authors = metadata.authors
    apply_decision(metadata, decide_authors([FieldCandidate("author", "front_tagger", authors)]))

    assert await _read_roles(contents, metadata) == [
        ["Conceptualization", "Software"],
        ["Supervision"],
    ]

    # In place, on the decided authors, and noted on their receipt.
    receipt = metadata._field_decisions.get("author")
    assert receipt.value is authors
    assert receipt.selected.transforms == ("contribution_roles",)
    assert metadata._field_decisions.superseded == []
    assert contents.llm_skipped == {"integrity_parts": 1}
    assert contents.processing_warnings == []


async def test_the_contribution_rules_find_a_statement_inside_another_section():
    from bibr.paper_contents import CanonicalSection

    contents, metadata = _paper_with(
        (
            CanonicalSection.ACKNOWLEDGMENT,
            "Acknowledgments",
            [
                "We thank the participants.",
                "Author contributions: A.S. and O.M. designed the study.",
                "Competing interests: O.M. has designed a commercial test.",
            ],
        )
    )

    assert await _read_roles(contents, metadata) == [["designed the study"], ["designed the study"]]


async def test_the_contribution_rules_leave_declared_roles_and_groups_alone():
    from bibr.models import ORGANIZATION_ROLE
    from bibr.paper_contents import CanonicalSection

    statement = ["All authors: Validation.", "AS: Software."]
    contents, metadata = _paper_with(
        (CanonicalSection.AUTHOR_CONTRIBUTIONS, "Author contributions", statement)
    )
    # A consortium in the byline: its mark stays the only entry.
    metadata.authors[1].role = [ORGANIZATION_ROLE]
    assert await _read_roles(contents, metadata) == [
        ["Validation", "Software"],
        [ORGANIZATION_ROLE],
    ]

    # An input that declares the roles (JATS) keeps them.
    contents, metadata = _paper_with(
        (CanonicalSection.AUTHOR_CONTRIBUTIONS, "Author contributions", statement)
    )
    metadata.authors[0].role = ["Methodology"]
    assert await _read_roles(contents, metadata) == [["Methodology"], []]


async def test_the_roles_stay_empty_without_the_contribution_rules():
    from bibr.paper_contents import CanonicalSection

    contents, metadata = _paper_with(
        (CanonicalSection.AUTHOR_CONTRIBUTIONS, "Author contributions", ["AS: Software."]),
        (CanonicalSection.FUNDING, "Funding", ["Funded by the Example Foundation."]),
    )

    assert await _read_roles(contents, metadata, funding_rules=True) == [[], []]
    assert contents.llm_skipped == {"integrity_parts": 1, "integrity_roles": 1}


async def test_nothing_to_parse_is_not_counted_as_skipped():
    from bibr.extract.research_integrity import extract_structured_integrity

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    metadata = PaperMetadata(doi="", title="T")

    await extract_structured_integrity(contents, metadata, SkippedLlmClient(), "h")

    assert contents.llm_skipped == {}


# ---------------------------------------------------------------------------
# The stages around the guards
# ---------------------------------------------------------------------------


async def test_post_parse_runs_end_to_end_on_the_stand_in_client():
    from bibr.extract import ref_extractor
    from bibr.pipeline.stages.post_parse import post_parse
    from bibr.structure.section_classifier import SECTION_CLASSIFIER_DEGRADED_STANDARD_WARNING

    contents = PaperContents(
        sentences=[],
        sections=[
            PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
            PaperSection(section_id=1, header="Introduction", level=1, parent_section_id=0),
            PaperSection(section_id=2, header="References", level=1, parent_section_id=0),
            PaperSection(section_id=3, header="Flurbulations", level=1, parent_section_id=0),
        ],
        tables=[],
        links=[],
        sections_text={0: "", 1: "intro body", 2: "ref 1; ref 2", 3: "something unfamiliar"},
        detected_title="My Paper",
    )
    extractor = MagicMock()
    extractor.extract_all_metadata = AsyncMock(return_value=PaperMetadata(doi="", title="T"))
    resolved: list[tuple[str, str]] = []
    real_resolve = ref_extractor._resolve_ref_strategies

    def resolve(*args, **kwargs):
        resolved.append(real_resolve(*args, **kwargs))
        return resolved[-1]

    with (
        mock.patch("bibr.extract.extractor.MetadataExtractor", return_value=extractor),
        mock.patch("bibr.extract.ref_extractor._resolve_ref_strategies", resolve),
    ):
        paper = await post_parse(
            contents=contents,
            file_name="x.pdf",
            file_hash="deadbeef",
            llm_client=SkippedLlmClient(),
            ref_parse_strategy="llm",
        )

    # The strategy the run resolves is the local parser, not the one asked for.
    assert [parse for _seg, parse in resolved] == ["ner"]
    flurbulations = next(s for s in paper.contents.sections if s.header == "Flurbulations")
    assert flurbulations.section_type == CanonicalSection.UNKNOWN
    assert SECTION_CLASSIFIER_DEGRADED_STANDARD_WARNING in paper.contents.processing_warnings
    assert paper.contents.llm_skipped == {}


def _standard_settings() -> GlobalSettings:
    from bibr.run_mode import standard_settings

    return standard_settings(GlobalSettings())


def _segmented(parser) -> PaperContents:
    contents = parser.parse()
    texts = [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation]
    parser.apply_segmentation(contents, texts)
    parser.create_content_sections(contents)
    return contents


def _docx_contents(build) -> PaperContents:
    import io

    docx = pytest.importorskip("docx")
    from bibr.input.docx_native import DocxParser

    doc = docx.Document()
    build(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return _segmented(DocxParser(buf.getvalue()))


def _titled_docx(doc) -> None:
    doc.add_heading("Memory and Attention in Toddlers", level=0)  # the Title style
    doc.add_paragraph("Ana Ruiz and Ben Okafor")
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph("We studied memory in 400 toddlers. Attention predicted recall.")
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("Memory matters. It is studied widely.")


def _headingless_docx(doc) -> None:
    doc.add_paragraph("We studied memory in 400 toddlers. Attention predicted recall.")
    doc.add_paragraph("Memory matters. It is studied widely.")


def _epub_bytes() -> bytes:
    import io
    import zipfile

    container = b"""<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""
    package = b"""<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/"
         version="3.0">
  <metadata>
    <dc:title>Memory and Attention in Toddlers</dc:title>
    <dc:creator>Ana Ruiz</dc:creator>
  </metadata>
  <manifest><item id="c1" href="chapter1.xhtml" media-type="application/xhtml+xml"/></manifest>
  <spine><itemref idref="c1"/></spine>
</package>"""
    chapter = b"""<html xmlns="http://www.w3.org/1999/xhtml"><body><section>
  <h1>Introduction</h1><p>Memory matters. It is studied widely.</p>
</section></body></html>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", package)
        zf.writestr("OEBPS/chapter1.xhtml", chapter)
    return buf.getvalue()


async def _standard_post_parse(contents, name, **kwargs):
    from bibr.pipeline.stages.post_parse import post_parse

    return await post_parse(
        contents,
        name,
        "deadbeef",
        llm_client=SkippedLlmClient(),
        settings=_standard_settings(),
        **kwargs,
    )


async def test_an_input_the_tagger_had_no_page_of_says_so():
    # As a Word file's contents are when the parse stage did not ask the tagger.
    contents = _docx_contents(_titled_docx)
    assert contents.region_summaries == [] and contents.front_tagger_result is None
    assert not contents.front_tagger_asked

    paper = await _standard_post_parse(contents, "x.docx")

    codes = _codes(paper.contents.processing_warnings)
    assert WarningCode.FRONT_MATTER_NOT_READ in codes
    assert WarningCode.FRONT_TAGGER_UNAVAILABLE not in codes
    # What the document's own headings and sections say is kept; the byline is not read.
    assert paper.metadata.title == "Memory and Attention in Toddlers"
    assert paper.metadata.abstract.startswith("We studied memory in 400 toddlers")
    assert paper.metadata.authors == []


async def test_doc_info_fills_what_an_input_the_tagger_had_no_page_of_leaves_empty():
    doc_info = {"title": "Properties Title", "keywords": ["memory"]}

    paper = await _standard_post_parse(
        _docx_contents(_headingless_docx), "x.docx", ocr_metadata=doc_info
    )

    assert WarningCode.FRONT_MATTER_NOT_READ in _codes(paper.contents.processing_warnings)
    assert paper.metadata.title == "Properties Title"
    assert paper.metadata.keywords == ["memory"]
    assert paper.metadata._field_decisions.sources()["title"] == "doc_info"


@pytest.mark.parametrize("name", ["x.pdf", "x.docx"])
async def test_a_paged_input_the_tagger_missed_keeps_the_front_matter_record_in_charge(name):
    # The same text with page regions, or from a Word file the tagger was asked
    # about: the tagger's model failing to load is not "no layout", so the
    # front-matter record still owns the fields and the doc-info may not fill them.
    contents = _docx_contents(_headingless_docx)
    if name == "x.pdf":
        contents.region_summaries.append(RegionSummary(page=1, index=0, label="text", bbox=None))
    else:
        contents.front_tagger_asked = True

    paper = await _standard_post_parse(
        contents, name, ocr_metadata={"title": "Properties Title", "keywords": ["memory"]}
    )

    codes = _codes(paper.contents.processing_warnings)
    assert WarningCode.FRONT_TAGGER_UNAVAILABLE in codes
    assert WarningCode.FRONT_MATTER_NOT_READ not in codes
    assert not paper.metadata.title
    assert not paper.metadata.keywords


async def test_an_epub_takes_its_metadata_from_the_package_and_never_asks_the_tagger():
    from bibr.input.epub_native import EpubParser

    contents = _segmented(EpubParser(_epub_bytes()))
    assert contents.preparsed_metadata is not None

    paper = await _standard_post_parse(contents, "x.epub")

    codes = _codes(paper.contents.processing_warnings)
    assert paper.metadata.title == "Memory and Attention in Toddlers"
    assert [a.family for a in paper.metadata.authors] == ["Ruiz"]
    assert WarningCode.FRONT_MATTER_NOT_READ not in codes
    assert WarningCode.FRONT_TAGGER_UNAVAILABLE not in codes
    assert WarningCode.FRONT_TAGGER_FLAGGED not in codes


def _ctx(resources, config, *papers):
    return PipelineContext(
        file_states=[FileState(path=Path(p)) for p in papers or ("x.pdf",)],
        progress=NullProgress(),
        resources=resources,
        config=config,
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (RunConfig(mode="standard"), "skipped"),
        (RunConfig(mode="standard", no_llm=True), None),
        (RunConfig(mode="xl", no_llm=True), None),
        (RunConfig(mode="xl"), "resources"),
    ],
)
async def test_post_parse_is_given_the_client_the_mode_calls_for(config, expected):
    from bibr.pipeline.stages.post_parse import PostParseStage

    resources = MagicMock()
    ctx = _ctx(resources, config)
    ctx.file_states[0].contents = MagicMock(layout_hints=None)
    ctx.file_states[0].file_hash = "abc"

    with mock.patch(
        "bibr.pipeline.stages.post_parse.post_parse", AsyncMock(return_value=MagicMock())
    ) as post_parse:
        await PostParseStage().run(ctx)

    client = post_parse.await_args.kwargs["llm_client"]
    if expected == "skipped":
        assert isinstance(client, SkippedLlmClient)
    elif expected == "resources":
        assert client is resources.llm_client
    else:
        assert client is None


async def test_a_standard_run_never_asks_the_resources_for_a_client():
    from bibr.pipeline.stages.post_parse import PostParseStage

    resources = MagicMock()
    type(resources).llm_client = mock.PropertyMock(side_effect=AssertionError("built a client"))
    ctx = _ctx(resources, RunConfig(mode="standard"))
    ctx.file_states[0].contents = MagicMock(layout_hints=None)

    with mock.patch(
        "bibr.pipeline.stages.post_parse.post_parse", AsyncMock(return_value=MagicMock())
    ):
        await PostParseStage().run(ctx)

    assert ctx.file_states[0].error is None


def test_a_standard_run_reports_no_usage_and_builds_no_client():
    from bibr.local.pipeline import LocalPipeline

    pipeline = object.__new__(LocalPipeline)
    pipeline._config = RunConfig(mode="standard")
    pipeline._resources = MagicMock()
    type(pipeline._resources).llm_client = mock.PropertyMock(
        side_effect=AssertionError("built a client")
    )

    assert pipeline.llm_usage_snapshot() == {}


# ---------------------------------------------------------------------------
# A whole standard run: the pipeline's stages from a PDF to the export
# ---------------------------------------------------------------------------

_TITLE = "Cues and Recall in Toddlers"
_ABSTRACT = (
    "We studied recall in 40 toddlers aged two to three years across two sessions. Half of the "
    "children heard a spoken cue before each recall test and half did not. Cued children "
    "recalled more items, and the benefit held a week later. Attention at encoding predicted "
    "recall in both groups. We discuss what the results mean for early memory."
)
_REFERENCES = (
    "Smith, J. (2018). Attention in toddlers. Journal of Tests, 5, 1-10.",
    "Jones, K. (2019). Memory span. Testing Review, 7(2), 11-20.",
)
# (layout label, font size, text) from the top of the page down. Smith and Jones
# are in the reference list, Lee is not; the second sentence of the results holds
# a statistic the regex pass does not read, which a full run sends to the LLM.
_PAGE = (
    ("doc_title", 18, _TITLE),
    ("text", 12, "Ana Ruiz"),
    ("paragraph_title", 14, "Abstract"),
    ("text", 10, _ABSTRACT),
    ("paragraph_title", 14, "Introduction"),
    (
        "text",
        10,
        "Smith (2018) showed that attention matters. Lee (2020) disagreed. "
        "Jones (2019) studied span.",
    ),
    ("paragraph_title", 14, "Results"),
    (
        "text",
        10,
        "Recall was higher with cues, t(28) = 3.42, p < .001. Fewer errors followed (n 12 vs 9).",
    ),
    ("paragraph_title", 14, "Funding"),
    ("text", 10, "This work was supported by the Example Foundation (grant 123)."),
    ("paragraph_title", 14, "Data availability"),
    ("text", 10, "The data are available on request from the authors."),
    ("paragraph_title", 14, "References"),
    ("reference", 10, _REFERENCES[0]),
    ("reference", 10, _REFERENCES[1]),
)


def _page_pdf_and_regions(page=_PAGE) -> tuple[bytes, list[dict]]:
    import textwrap

    from tests import test_pipeline_smoke as smoke

    lines, regions = [], []
    baseline = 750.0
    for index, (label, size, text) in enumerate(page):
        wrapped = textwrap.wrap(text, 85)
        lines += [(72, baseline - 12 * n, size, row) for n, row in enumerate(wrapped)]
        last = baseline - 12 * (len(wrapped) - 1)
        box = smoke._norm_bbox(60, baseline + size, 552, last - 6)
        regions.append(smoke._layout_region(index, label, box))
        baseline = last - 30
    return smoke._build_pdf(lines), regions


def _page_docx(page=_PAGE, *, title_page_in_table=False) -> bytes:
    """The page above as a Word file: the same rows, their styles left at Normal
    (a "heading" has a heading's). With *title_page_in_table* the rows down to
    the abstract are a table's."""
    import io

    docx = pytest.importorskip("docx")
    from docx.shared import Pt

    doc = docx.Document()
    # Whoever set the file up: printed nowhere, so never the paper's author or title.
    doc.core_properties.author = "Office Person"
    doc.core_properties.title = "Office Template"
    part = doc.add_table(rows=1, cols=1).cell(0, 0) if title_page_in_table else doc
    for label, size, text in page:
        style = "Heading 1" if label == "heading" else "Normal"
        run = part.add_paragraph(style=style).add_run(text)
        run.font.size = Pt(size)
        run.bold = label in {"doc_title", "paragraph_title"}
        if text == _ABSTRACT:
            part = doc
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class _PageLayout:
    loaded = True

    def __init__(self, regions):
        self._regions = regions

    async def detect_batch(self, images_list):
        import copy

        return [copy.deepcopy(self._regions) for _ in images_list]


class _SentenceSegmenter:
    loaded = True

    async def segment_batch(self, texts):
        import re

        return [re.split(r"(?<=[.!?])\s+", text.strip()) for text in texts]


class PageTagger:
    """Tags the title, the byline, the *institution* and the abstract the page prints."""

    def __init__(self, institution=None):
        self._spans = [("TITLE", _TITLE), ("GIVEN", "Ana"), ("FAMILY", "Ruiz")]
        self._spans += [("AFFILIATION", institution)] if institution else []
        self._spans += [("ABSTRACT", _ABSTRACT)]

    def tag(self, inp):
        from tests.front_tagger.helpers import label

        tags = label(inp, *(span for span in self._spans if span[1] in inp.text))
        return tags, [1.0] * len(tags)


class _ReferenceSegmenter:
    def segment(self, text):
        return list(_REFERENCES)


class _ReferenceParser:
    def parse_batch(self, segments):
        return [
            {"authors": "Smith, J.", "year": "2018", "title": "Attention in toddlers"},
            {"authors": "Jones, K.", "year": "2019", "title": "Memory span"},
        ][: len(segments)]


async def standard_page_run(
    tmp_path,
    monkeypatch,
    *,
    tagger=None,
    page=_PAGE,
    word=False,
    configure=None,
    classifier_loaders=None,
    tagger_loads=None,
    config=None,
):
    """The pipeline's stages over a one-page PDF in standard mode, with the models faked.
    With *word* the page is a Word file's; "table" sets its title page in a table.

    The layout detector, the sentence splitter, the reference segmenter and parser
    and the front-matter tagger's session (*tagger*; ``None`` is a bundle that
    would not load) are stand-ins; nothing else is, and the LLM is not wired. The
    tagger is found and loaded the way a run does it, from the run's settings and
    device; each load appends ``(model_id, revision, device)`` to *tagger_loads*.
    No trained classifier is configured (the suite's default), so the paper type
    stays empty. A test that wants them sets their ids on the pipeline's settings
    with *configure* and gives *classifier_loaders*, the ``(paper, section)``
    loaders of the managed classifiers. *config* changes the run's ``RunConfig``
    (``{"mode": "xl", "no_llm": True}`` is a structure-only run of the same page).
    """
    import dataclasses

    from bibr.config import Settings
    from bibr.extract import ref_extractor
    from bibr.front_tagger import runtime as tagger_runtime
    from bibr.local.pipeline import LocalPipeline
    from bibr.pipeline.resources import ResourceManager
    from bibr.utils import ml_runtime
    from tests import test_pipeline_smoke as smoke

    monkeypatch.setattr(Settings.ocr, "native_text_min_chars", 4)
    monkeypatch.setattr(ref_extractor, "_get_geom_segmenter", lambda *_a: None)
    monkeypatch.setattr(ref_extractor, "_get_ner_segmenter", lambda *_a: _ReferenceSegmenter())
    monkeypatch.setattr(ref_extractor, "_get_ner_parser", lambda *_a, **_k: _ReferenceParser())

    pdf, regions = _page_pdf_and_regions(page)
    path = tmp_path / ("page.docx" if word else "page.pdf")
    path.write_bytes(_page_docx(page, title_page_in_table=word == "table") if word else pdf)
    pipeline = LocalPipeline(crossref=False)
    classifiers = None
    if configure is not None:
        configure(pipeline.settings)
    if classifier_loaders is not None:
        from bibr.pipeline.classifier_resources import ClassifierResources

        paper_loader, section_loader = classifier_loaders
        classifiers = ClassifierResources(
            pipeline.settings,
            memory_mode=pipeline.memory_mode,
            managed_vllm_fraction=0.0,
            cuda_available=False,
            paper_loader=paper_loader,
            section_loader=section_loader,
        )
    rm = ResourceManager(
        memory_mode=pipeline.memory_mode,
        ocr_backend=pipeline.ocr_backend,
        ocr_url=pipeline.ocr_url,
        ocr_model=pipeline.ocr_model,
        device=pipeline.device,
        settings=pipeline.settings,
        layout=_PageLayout(regions),
        segmenter=_SentenceSegmenter(),
        classifier_resources=classifiers,
    )
    rm._ocr = smoke.FakeOcr()

    loads = tagger_loads if tagger_loads is not None else []
    found = {}

    def find_bundle(model_id, revision=None, **_kw):
        found["id"], found["revision"] = model_id, revision
        return tmp_path if tagger is not None else None

    def open_session(_bundle, device=None):
        loads.append((found["id"], found["revision"], device))
        return tagger

    monkeypatch.setattr(ml_runtime, "find_onnx_bundle", find_bundle)
    monkeypatch.setattr(tagger_runtime, "OnnxFrontTagger", open_session)
    tagger_runtime.reset_front_tagger_cache()
    pipeline._resources = rm
    try:
        return await pipeline.process_file(
            path,
            config=dataclasses.replace(pipeline._config, **{"mode": "standard", **(config or {})}),
        )
    finally:
        tagger_runtime.reset_front_tagger_cache()
        await pipeline.aclose()


def _count_llm_reaches(monkeypatch) -> list[str]:
    """Record every way a standard run could reach a model: a call the stand-in refuses, or a
    real client built. The list stays empty when no stage went near an LLM."""
    reached: list[str] = []
    refuse = skipped._refused

    def counting_refuse(name):
        reached.append(name)
        return refuse(name)

    def building(self, *args, **kwargs):
        reached.append("LLMClient()")
        raise AssertionError("a standard run built an LLM client")

    monkeypatch.setattr(skipped, "_refused", counting_refuse)
    monkeypatch.setattr(LLMClient, "__init__", building)
    return reached


def _export_codes(result) -> list[str]:
    extraction = result["extraction"]
    return [w["code"] for w in extraction["warnings"]] + [
        i["code"] for i in extraction["validation"]["issues"]
    ]


async def test_a_standard_run_end_to_end(tmp_path, monkeypatch):
    from bibr.export import PaperExport
    from bibr.export.json_export import validate_export
    from bibr.serve.final_results import is_final_result as _is_final_result

    reached = _count_llm_reaches(monkeypatch)
    result = await standard_page_run(tmp_path, monkeypatch, tagger=PageTagger())

    # Not one call reached the stand-in, and no client was built; the export says so too.
    assert reached == []
    assert validate_export(result) == []
    PaperExport.model_validate(result)
    assert result["extraction"]["llm"] is None
    assert result["extraction"]["settings"]["mode"] == "standard"
    assert "usage" not in result["extraction"]

    codes = _export_codes(result)
    assert not [c for c in codes if c.endswith("_LLM_FAILED") or c.endswith("_DEGRADED")]
    # Standard mode runs cleanly without emitting LLM_SKIPPED warnings.
    assert "LLM_SKIPPED" not in codes
    assert "FRONT_TAGGER_UNAVAILABLE" not in codes
    # Serve may cache it: a standard run's outcome is final.
    assert _is_final_result(result)

    # What the run did produce.
    assert result["metadata"]["title"] == _TITLE
    assert [(a["given"], a["family"]) for a in result["author"]] == [("Ana", "Ruiz")]
    assert result["metadata"]["abstract"] == _ABSTRACT
    assert [b["title"] for b in result["bib"]] == ["Attention in toddlers", "Memory span"]
    types = {s["section_type"] for s in result["section"]}
    assert {"abstract", "intro", "results", "funding", "references"} <= types
    assert result["metadata"]["funding_statement"].startswith("This work was supported by")
    assert result["metadata"]["data_availability"].startswith("The data are available")
    assert [e["verbatim"] for e in result["stat"]] == ["t(28) = 3.42", "p < .001"]
    # The citation the reference list settles is linked; the other is the one left over.
    assert [(x["xref_type"], x["target_id"]) for x in result["xref"]] == [("bib", 1), ("bib", 2)]

    # The funding rules read the funder and its grant from the statement.
    assert [(f["funder"], f["award_ids"]) for f in result["funding"]] == [
        ("Example Foundation", ["123"])
    ]

    fields = result["extraction"]["fields"]
    assert fields["title"]["source"] == "front_tagger"
    assert fields["funding"] == {
        "state": "extracted",
        "source": "rules",
        "issues": [],
        "rule": "extracted",
    }


async def test_a_standard_run_reads_the_front_matter_of_a_word_file(tmp_path, monkeypatch):
    reached = _count_llm_reaches(monkeypatch)
    result = await standard_page_run(tmp_path, monkeypatch, tagger=PageTagger(), word=True)

    assert reached == []
    codes = _export_codes(result)
    assert not {"FRONT_MATTER_NOT_READ", "FRONT_TAGGER_UNAVAILABLE", "AUTHORS_EMPTY"} & set(codes)
    # The same fields from the same source as a PDF of the page gives.
    assert result["metadata"]["title"] == _TITLE
    assert result["metadata"]["abstract"] == _ABSTRACT
    assert [(a["given"], a["family"]) for a in result["author"]] == [("Ana", "Ruiz")]
    fields = result["extraction"]["fields"]
    assert {fields[name]["source"] for name in ("title", "author", "abstract")} == {"front_tagger"}
    # The rest is read from the document's own text, as before.
    types = {s["section_type"] for s in result["section"]}
    assert {"abstract", "intro", "results", "funding", "references"} <= types
    assert [b["title"] for b in result["bib"]] == ["Attention in toddlers", "Memory span"]


_INSTITUTION = "Department of Invented Studies, Example University"


@pytest.mark.parametrize(
    "body",
    [
        # No row of the text reads as front matter, so there is no record to pick.
        (("paragraph_title", 14, "Introduction"), ("text", 10, "Smith (2018) showed it.")),
        # The first rows do, and the title page is not among them.
        (("paragraph_title", 14, "What We Know of Recall in Toddlers"), *_PAGE[5:]),
    ],
)
async def test_a_standard_run_reads_a_word_files_title_page_in_a_table(tmp_path, monkeypatch, body):
    page = (*_PAGE[:2], ("text", 10, _INSTITUTION), *_PAGE[2:4], *body)
    result = await standard_page_run(
        tmp_path, monkeypatch, tagger=PageTagger(institution=_INSTITUTION), page=page, word="table"
    )

    assert result["metadata"]["title"] == _TITLE
    assert result["metadata"]["abstract"] == _ABSTRACT
    assert [(a["given"], a["family"]) for a in result["author"]] == [("Ana", "Ruiz")]
    assert [a["text"] for a in result["affiliation"]] == [_INSTITUTION]


async def test_a_list_of_contents_below_a_word_files_title_page_hides_nothing(
    tmp_path, monkeypatch
):
    # A supplement: "Contents" and the first heading below it read as a journal
    # issue's, and that heading is the title as far as the file's styles say.
    page = (
        ("text", 18, _TITLE),
        ("text", 12, "Ana Ruiz"),
        ("text", 10, _INSTITUTION),
        ("text", 12, "Contents"),
        ("text", 10, "1 Cue words 2"),
        ("text", 10, "2 Rating scales 3"),
        ("heading", 14, "Cue words"),
        ("text", 10, "The spoken cues were recorded in a quiet room by one speaker."),
    )
    result = await standard_page_run(
        tmp_path, monkeypatch, tagger=PageTagger(institution=_INSTITUTION), page=page, word=True
    )

    assert result["metadata"]["title"] == _TITLE
    assert [(a["given"], a["family"]) for a in result["author"]] == [("Ana", "Ruiz")]
    assert [a["text"] for a in result["affiliation"]] == [_INSTITUTION]


@pytest.mark.parametrize(
    ("change", "stands"),
    [
        ({}, True),
        ({"abstract": None}, True),
        ({"institution": None}, True),
        ({"records": 1}, True),
        # A journal's list of contents: titles and names alone.
        ({"abstract": None, "institution": None}, False),
        ({"title": None}, False),
        # Two papers in one file: which one is the paper is not known.
        ({"records": 2}, False),
        ({"records": 1, "selected": "front-matter-block-1"}, False),
        # A PDF: its title page is in its rows, or was not read.
        ({"opening_text": ""}, False),
    ],
)
def test_what_the_tagger_read_in_a_word_file_stands_where_no_record_competes(change, stands):
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.pipeline.stages.post_parse import _tagged_title_page_stands
    from bibr.schemas import AuthorLLM, AuthorsLLM, TitleKeywordsLLM

    case = {
        "title": _TITLE,
        "abstract": _ABSTRACT,
        "institution": _INSTITUTION,
        "records": 0,
        "selected": None,
        "opening_text": _TITLE,
    } | change
    contents = SimpleNamespace(
        front_tagger_result=TaggedFrontMatter(
            TitleKeywordsLLM(title=case["title"], abstract=case["abstract"]),
            AuthorsLLM(
                authors=[AuthorLLM(given="Ana", family="Ruiz", affiliation=case["institution"])]
            ),
            opening_text=case["opening_text"],
        ),
        front_matter_resolution=SimpleNamespace(
            selected_block_id=case["selected"], blocks=(None,) * case["records"]
        ),
    )
    assert _tagged_title_page_stands(contents) is stands


async def test_a_standard_run_names_no_author_a_blinded_word_file_does_not_print(
    tmp_path, monkeypatch
):
    page = tuple(row for row in _PAGE if row[2] != "Ana Ruiz")
    result = await standard_page_run(
        tmp_path, monkeypatch, tagger=PageTagger(), page=page, word=True
    )

    assert result["metadata"]["title"] == _TITLE
    assert result["author"] == []
    assert "AUTHORS_EMPTY" in _export_codes(result)


_LETTER_TEXT = (
    "Dear Editor, we read the study of toddlers with interest. Its authors asked how long a "
    "child looks at a picture and what the child remembers of it later. We repeated the task in "
    "a second nursery with other pictures and with fewer children. The children looked longer at "
    "pictures of animals than at pictures of tools, as the study had found. They remembered "
    "fewer of them, which the study had not found. A longer pause before the test may explain "
    "this. We would welcome a study that varies the pause and that tests the same children twice."
)
_LETTER = (
    ("doc_title", 18, _TITLE),
    ("text", 10, _LETTER_TEXT),
    # The names stand in no part of the paper that bibr takes for its title page.
    ("paragraph_title", 14, "Funding"),
    ("text", 10, "This work was supported by the Example Foundation (grant 123)."),
    ("text", 10, "Ana Ruiz, Zoe Lin"),
    ("text", 10, _INSTITUTION),
    ("text", 10, "E-mail address: ruiz@example.org (A. Ruiz)."),
    ("paragraph_title", 14, "References"),
    ("reference", 10, _REFERENCES[0]),
    ("reference", 10, _REFERENCES[1]),
)


class _LetterTagger:
    """Marks the names and the address only where the letter's text is not in front of them."""

    def tag(self, inp):
        from tests.front_tagger.helpers import label

        spans = [("TITLE", _TITLE)] if _TITLE in inp.text else []
        if "Dear Editor" not in inp.text and "Ana Ruiz" in inp.text:
            spans += [("GIVEN", "Ana"), ("FAMILY", "Ruiz"), ("GIVEN", "Zoe"), ("FAMILY", "Lin")]
            spans += [("AFFILIATION", _INSTITUTION)]
        tags = label(inp, *spans)
        return tags, [1.0] * len(tags)


async def test_a_standard_run_reads_the_authors_a_letter_prints_behind_its_text(
    tmp_path, monkeypatch
):
    result = await standard_page_run(tmp_path, monkeypatch, tagger=_LetterTagger(), page=_LETTER)

    assert result["metadata"]["title"] == _TITLE
    assert [(a["given"], a["family"]) for a in result["author"]] == [
        ("Ana", "Ruiz"),
        ("Zoe", "Lin"),
    ]
    assert [a["text"] for a in result["affiliation"]] == [_INSTITUTION]
    codes = _export_codes(result)
    assert "AUTHORS_FABRICATED" not in codes
    assert "AUTHORS_EMPTY" not in codes


async def test_a_standard_run_whose_tagger_failed_on_a_word_file_says_so(tmp_path, monkeypatch):
    from bibr.serve.final_results import is_final_result as _is_final_result

    result = await standard_page_run(tmp_path, monkeypatch, tagger=_BrokenTagger(), word=True)

    codes = _export_codes(result)
    assert codes.count("FRONT_TAGGER_UNAVAILABLE") == 1
    assert "FRONT_MATTER_NOT_READ" not in codes
    assert result["author"] == []
    assert not _is_final_result(result)


async def test_a_standard_run_loads_the_tagger_from_its_own_settings_and_device(
    tmp_path, monkeypatch
):
    from bibr.config import GlobalSettings
    from bibr.local.pipeline import LocalPipeline

    loads: list[tuple] = []
    result = await standard_page_run(tmp_path, monkeypatch, tagger=PageTagger(), tagger_loads=loads)

    # The pipeline's settings leave the mode open; the standard overlay turned the tagger on, with the
    # configured model, and the session opened on the device the run uses (on macOS the
    # tagger always runs on the CPU).
    import sys

    device = "cpu" if sys.platform == "darwin" else LocalPipeline(crossref=False).device
    assert GlobalSettings().ml.front_tagger_mode == "auto"
    assert loads == [
        (
            GlobalSettings().ml.front_tagger_model_id,
            GlobalSettings().ml.front_tagger_revision,
            device,
        )
    ]
    assert result["metadata"]["title"] == _TITLE


class _BrokenTagger:
    def tag(self, inp):
        raise RuntimeError("CUDA out of memory")


async def test_a_standard_run_whose_tagger_failed_on_the_paper_says_it_did_not_answer(
    tmp_path, monkeypatch
):
    from bibr.serve.final_results import is_final_result as _is_final_result

    result = await standard_page_run(tmp_path, monkeypatch, tagger=_BrokenTagger())

    [unavailable] = [
        w for w in result["extraction"]["warnings"] if w["code"] == "FRONT_TAGGER_UNAVAILABLE"
    ]
    # The model loaded and then failed on the paper: the message does not blame the load.
    assert unavailable["message"].startswith("the front-matter tagger did not answer")
    assert result["author"] == []
    assert not _is_final_result(result)


async def test_a_standard_run_whose_tagger_did_not_load_says_so(tmp_path, monkeypatch):
    from bibr.export.json_export import validate_export
    from bibr.serve.final_results import is_final_result as _is_final_result

    reached = _count_llm_reaches(monkeypatch)
    result = await standard_page_run(tmp_path, monkeypatch, tagger=None)

    assert reached == []
    assert validate_export(result) == []
    codes = _export_codes(result)
    assert codes.count("FRONT_TAGGER_UNAVAILABLE") == 1
    assert "LLM_SKIPPED" not in codes
    assert not [c for c in codes if c.endswith("_LLM_FAILED") or c.endswith("_DEGRADED")]
    # A retry (the model downloaded, say) may read the front matter, so serve does not cache it.
    assert not _is_final_result(result)
    # No byline was read, and the field says the step that reads it did not run.
    assert result["author"] == []
    fields = result["extraction"]["fields"]
    assert fields["author"]["state"] == "failed"
    assert "FRONT_TAGGER_UNAVAILABLE" in fields["author"]["issues"]
    # The rest of the paper does not depend on the tagger.
    assert [b["title"] for b in result["bib"]] == ["Attention in toddlers", "Memory span"]
    assert result["metadata"]["funding_statement"].startswith("This work was supported by")
    assert [e["verbatim"] for e in result["stat"]] == ["t(28) = 3.42", "p < .001"]


# Two subsections of the results the alias table does not know, so the trained section
# classifier decides them. They are set smaller than the names of the parts.
_ODD = (
    ("paragraph_title", 12, "Wholly unfamiliar heading"),
    ("text", 10, "Participants gave written consent before the first session."),
    ("paragraph_title", 12, "Another odd heading"),
    ("text", 10, "Nothing else was recorded in the study."),
)
_PAGE_WITH_ODD_HEADINGS = _PAGE[:8] + _ODD + _PAGE[8:]


def _both_classifiers_set_up(settings):
    # The shipped models (the suite runs with them unset); an override never degrades.
    from bibr.config import MlOptions

    for name in ("paper_classifier_model_id", "section_classifier_model_id"):
        setattr(settings.ml, name, MlOptions.model_fields[name].default)


class _SectionModel:
    """A trained section classifier that is sure of one odd heading and not of the other."""

    def classify_batch(self, items):
        scores = {"wholly unfamiliar heading": 0.6, "another odd heading": 0.4}
        return [
            SimpleNamespace(
                score=scores.get(item.heading, 0.0),
                canonical_type=CanonicalSection.ETHICS,
                is_top_level=True,
            )
            for item in items
        ]


class _PaperModel:
    def classify_batch(self, items):
        return [
            SimpleNamespace(
                oecd_l1="Social Sciences",
                oecd_l1_score=0.8,
                oecd_l2="Psychology",
                oecd_l2_score=0.7,
                paper_type="empirical",
                paper_type_score=0.95,
            )
            for _item in items
        ]


def _loader(model):
    """A managed classifier's loader: the model, or an error when it is an exception."""

    def load(_model_id, _revision, _device):
        if isinstance(model, Exception):
            raise model
        return model

    return load


def _section_types(result) -> dict[str, str]:
    return {s["header"]: s["section_type"] for s in result["section"]}


async def test_standard_run_with_trained_classifiers_keeps_their_answers_at_the_standard_threshold(
    tmp_path, monkeypatch
):
    from bibr.export.json_export import validate_export
    from bibr.serve.final_results import is_final_result as _is_final_result

    reached = _count_llm_reaches(monkeypatch)

    result = await standard_page_run(
        tmp_path,
        monkeypatch,
        tagger=PageTagger(),
        page=_PAGE_WITH_ODD_HEADINGS,
        configure=_both_classifiers_set_up,
        classifier_loaders=(_loader(_PaperModel()), _loader(_SectionModel())),
    )

    assert reached == []
    assert validate_export(result) == []
    # 0.6 is under the 0.9 a run with an LLM to escalate to asks for, and over standard mode's 0.5.
    types = _section_types(result)
    assert types["Wholly unfamiliar heading"] == "ethics"
    # 0.4 is under it too: the heading takes the type of the section it is in.
    assert types["Another odd heading"] == "results"
    assert result["metadata"]["paper_type"] == "empirical"
    codes = _export_codes(result)
    assert not [c for c in codes if c.endswith("_FAILED") and c != "REF_SEG_FAILED"]
    assert not [c for c in codes if c.endswith("_DEGRADED")]
    assert _is_final_result(result)


async def test_standard_run_whose_trained_classifiers_did_not_load_is_not_final(
    tmp_path, monkeypatch
):
    from bibr.export.json_export import validate_export
    from bibr.serve.final_results import is_final_result as _is_final_result

    reached = _count_llm_reaches(monkeypatch)
    outage = RuntimeError("the bundle is not there")

    result = await standard_page_run(
        tmp_path,
        monkeypatch,
        tagger=PageTagger(),
        page=_PAGE_WITH_ODD_HEADINGS,
        configure=_both_classifiers_set_up,
        classifier_loaders=(_loader(outage), _loader(outage)),
    )

    assert reached == []
    assert validate_export(result) == []
    codes = _export_codes(result)
    assert codes.count("SECTION_CLASSIFIER_FAILED") == 1
    assert codes.count("PAPER_CLASSIFICATION_FAILED") == 1
    assert "FRONT_TAGGER_UNAVAILABLE" not in codes
    # Nothing took the classifiers' place, so a retry may do better: serve must not cache it.
    assert not _is_final_result(result)
    assert not result["metadata"].get("paper_type")
    assert result["extraction"]["fields"]["paper_type"]["state"] == "failed"
    # The heading keeps no model label; it folds into the Results section it sits under.
    assert _section_types(result)["Wholly unfamiliar heading"] == "results"

"""JATS post-parse seam + native reference-segmentation branch."""

from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from bibr.models import PaperMetadata, PaperReference
from bibr.paper_contents import PaperContents


def _contents(**kw) -> PaperContents:
    return PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
        **kw,
    )


def _ref(bib_id: int) -> PaperReference:
    return PaperReference(
        bib_id=bib_id,
        title=f"Ref {bib_id}",
        first_page=None,
        volume=None,
        authors=None,
        year=2000,
        container=None,
    )


# ---------------------------------------------------------------------------
# post_parse: preparsed metadata bypasses core LLM extraction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preparsed_native_refs_bypass_metadata_extractor(monkeypatch):
    from bibr.config import snapshot_settings
    from bibr.pipeline.stages import post_parse

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    meta = PaperMetadata(doi="10.1/x", title="Preparsed Title")
    refs = [_ref(1), _ref(2)]
    contents = _contents(preparsed_metadata=meta, native_references=refs)

    with patch("bibr.extract.extractor.MetadataExtractor") as ME:
        result = await post_parse._extract_metadata_and_equations(
            contents,
            file_hash="h",
            no_llm=False,
            llm_client=MagicMock(),
            settings=settings,
        )

    ME.assert_not_called()  # core LLM extraction skipped
    assert result is meta
    assert result.references == refs
    assert contents.equations == []


@pytest.mark.asyncio
async def test_preparsed_survives_no_llm():
    from bibr.pipeline.stages import post_parse

    meta = PaperMetadata(doi="10.1/x", title="Preparsed Title")
    refs = [_ref(1)]
    contents = _contents(preparsed_metadata=meta, native_references=refs)

    with patch("bibr.extract.extractor.MetadataExtractor") as ME:
        result = await post_parse._extract_metadata_and_equations(
            contents, file_hash="h", no_llm=True, llm_client=None
        )

    ME.assert_not_called()
    assert result is meta
    assert result.references == refs  # LLM-free structured refs still applied
    assert contents.equations == []


@pytest.mark.asyncio
async def test_no_preparsed_no_llm_returns_empty():
    from bibr.pipeline.stages import post_parse

    contents = _contents()
    result = await post_parse._extract_metadata_and_equations(
        contents, file_hash="h", no_llm=True, llm_client=None
    )
    assert result.doi == "" and result.title == ""
    assert contents.equations == []


@pytest.mark.asyncio
async def test_preparsed_ref_strings_run_extractor(monkeypatch):
    from bibr.config import snapshot_settings
    from bibr.pipeline.stages import post_parse

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    meta = PaperMetadata(doi="10.1/x", title="T")
    contents = _contents(
        preparsed_metadata=meta,
        native_ref_strings=["Alpha (2000). One.", "Beta (2001). Two."],
    )
    parsed = [_ref(1), _ref(2)]

    extractor = MagicMock()
    extractor._collect_reference_rows.return_value = pd.DataFrame({"text": ["a", "b"]})
    extractor._extract_references = AsyncMock(return_value=parsed)

    with patch("bibr.extract.extractor.MetadataExtractor", return_value=extractor):
        result = await post_parse._extract_metadata_and_equations(
            contents,
            file_hash="h",
            no_llm=False,
            llm_client=MagicMock(),
            settings=settings,
        )

    assert result is meta
    assert result.references == parsed
    extractor._extract_references.assert_awaited_once()


# ---------------------------------------------------------------------------
# ref_extractor: native segmentation branch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_native_seg_branch_returns_strings_verbatim():
    from bibr.extract.ref_extractor import ReferenceExtractor

    strings = ["First ref (2000).", "Second ref (2001)."]
    contents = _contents(native_ref_strings=strings)
    ext = ReferenceExtractor(contents, llm_client=MagicMock())

    # Even with a configured strategy, the native strings win and no cascade runs.
    result = await ext._segment_references("ignored ref text", "geom")
    assert result == strings


@pytest.mark.asyncio
async def test_refs_off_skips_native_references(monkeypatch):
    """--refs off means no refs in the output even when JATS pre-parsed them."""
    from bibr.config import snapshot_settings
    from bibr.pipeline.stages import post_parse

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    meta = PaperMetadata(doi="10.1/x", title="Preparsed Title")
    contents = _contents(preparsed_metadata=meta, native_references=[_ref(1)])

    result = await post_parse._extract_metadata_and_equations(
        contents,
        file_hash="h",
        no_llm=False,
        llm_client=MagicMock(),
        ref_parse_strategy="off",
        settings=settings,
    )
    assert result is meta
    assert result.references == []


@pytest.mark.asyncio
async def test_refs_off_skips_native_references_under_no_llm():
    from bibr.pipeline.stages import post_parse

    meta = PaperMetadata(doi="10.1/x", title="Preparsed Title")
    contents = _contents(preparsed_metadata=meta, native_references=[_ref(1)])

    result = await post_parse._extract_metadata_and_equations(
        contents,
        file_hash="h",
        no_llm=True,
        llm_client=None,
        ref_parse_strategy="off",
    )
    assert result is meta
    assert result.references == []


# ---------------------------------------------------------------------------
# post_parse: trained paper classifier runs on native-metadata inputs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preparsed_metadata_runs_trained_paper_classifier_without_llm():
    from bibr.config import snapshot_settings
    from bibr.extract.field_decisions import field_decisions_of
    from bibr.pipeline.stages import post_parse

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    settings.ml.paper_classifier_model_id = "scienceverse/bibr-paper-classifier"
    meta = PaperMetadata(
        doi="10.1/x",
        title="Working Memory Capacity Across Childhood",
        abstract="We tested 120 children on span tasks.",
        journal="Child Development",
        keywords=["memory", "cognition"],
        article_type="research-article",
    )
    contents = _contents(preparsed_metadata=meta, native_references=[_ref(1)])
    captured: dict[str, object] = {}

    async def fake_classify(title, abstract, *, paper_input=None, **_kw):
        captured["title"] = title
        captured["abstract"] = abstract
        captured["paper_input"] = paper_input
        return (
            "Social Sciences",
            0.94,
            "Psychology and Cognitive Sciences",
            0.88,
            "empirical",
            0.96,
        )

    llm = MagicMock()
    with (
        patch("bibr.extract.extractor.MetadataExtractor") as ME,
        patch("bibr.structure.paper_classifier.classify_paper_async", side_effect=fake_classify),
    ):
        result = await post_parse._extract_metadata_and_equations(
            contents,
            file_hash="h",
            no_llm=False,
            llm_client=llm,
            settings=settings,
        )

    ME.assert_not_called()
    llm.extract_paper_classification.assert_not_called()
    llm.label_paper_type.assert_not_called()
    assert result is meta
    assert result.paper_type == "empirical"
    assert result.paper_type_confidence == pytest.approx(0.96)
    assert result.oecd_l1 == "Social Sciences"
    assert result.oecd_l2 == "Psychology and Cognitive Sciences"
    assert result.oecd_confidence == pytest.approx(0.94)
    assert captured["paper_input"].banner == "research article"
    assert captured["paper_input"].journal == "Child Development"
    ledger = field_decisions_of(result)
    assert ledger is not None
    decision = ledger.get("paper_type")
    assert decision is not None
    assert decision.source == "classifier"
    assert decision.rule == "classifier"


@pytest.mark.asyncio
async def test_preparsed_paper_classifier_survives_full_post_parse_and_export():
    from bibr.config import snapshot_settings
    from bibr.export.json_export import export_paper_to_json
    from bibr.input.jats_native import JatsParser
    from bibr.pipeline.stages.post_parse import post_parse
    from tests.test_jats_native import FULL_JATS

    parser = JatsParser(
        FULL_JATS.replace(b"<article ", b'<article article-type="review-article" ', 1)
    )
    contents = parser.parse()
    segs = [[e.text] for e in parser.assembler.entries if e.needs_segmentation]
    parser.apply_segmentation(contents, segs)
    parser.create_content_sections(contents)

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    settings.ml.paper_classifier_model_id = "scienceverse/bibr-paper-classifier"
    settings.ml.paper_classifier_l2_min_confidence = 0.7

    async def fake_classify(title, abstract, *, paper_input=None, **_kw):
        assert paper_input is not None
        assert paper_input.banner == "review article"
        return (
            "Natural Sciences",
            0.91,
            "Biological Sciences",
            0.60,  # below 0.7 L2 gate -> abstains on L2, keeps L1
            "review",
            0.93,
        )

    with patch("bibr.structure.paper_classifier.classify_paper_async", side_effect=fake_classify):
        paper = await post_parse(
            contents,
            "sample.xml",
            "hash-jats",
            no_llm=False,
            llm_client=MagicMock(),
            settings=settings,
        )

    payload = export_paper_to_json(paper)
    assert payload["metadata"]["paper_type"] == "review"
    assert payload["metadata"]["article_type"] == "review-article"
    assert payload["metadata"]["oecd_l1"] == "Natural Sciences"
    assert payload["metadata"]["oecd_l2"] is None
    assert payload["extraction"]["fields"]["paper_type"]["state"] == "extracted"
    assert payload["extraction"]["fields"]["paper_type"]["source"] == "classifier"
    assert payload["extraction"]["fields"]["paper_type"]["rule"] == "classifier"
    assert payload["extraction"]["diagnostics"]["paper_classification"][
        "paper_type_confidence"
    ] == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_preparsed_paper_classifier_failure_degrades_cleanly_without_llm():
    from bibr.config import snapshot_settings
    from bibr.pipeline.stages import post_parse
    from bibr.processing_warnings import WarningCode

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    settings.ml.paper_classifier_model_id = "scienceverse/bibr-paper-classifier"
    meta = PaperMetadata(doi="10.1/x", title="A Paper Title", abstract="An abstract.")
    contents = _contents(preparsed_metadata=meta, native_references=[_ref(1)])

    with patch(
        "bibr.structure.paper_classifier.classify_paper_async",
        side_effect=RuntimeError("onnx boom"),
    ):
        result = await post_parse._extract_metadata_and_equations(
            contents,
            file_hash="h",
            no_llm=False,
            llm_client=MagicMock(),
            settings=settings,
        )

    assert result.paper_type == ""
    assert result.oecd_l1 == ""
    codes = {w.code for w in contents.processing_warnings}
    assert WarningCode.PAPER_CLASSIFIER_DEGRADED in codes
    assert WarningCode.PAPER_CLASSIFICATION_FAILED in codes


@pytest.mark.asyncio
async def test_preparsed_paper_classifier_notice_guard_preserves_native_metadata():
    from bibr.config import snapshot_settings
    from bibr.models import PaperAuthor
    from bibr.pipeline.stages import post_parse

    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    settings.ml.paper_classifier_model_id = "scienceverse/bibr-paper-classifier"
    meta = PaperMetadata(
        doi="10.1/x",
        title="Retraction: A Study of Things",
        abstract="This article has been retracted.",
        authors=[PaperAuthor(author_id=1, given="Jane", family="Smith", affiliation="")],
    )
    contents = _contents(preparsed_metadata=meta, native_references=[])

    async def fake_classify(*_a, **_kw):
        return ("Social Sciences", 0.9, "Psychology and Cognitive Sciences", 0.85, "empirical", 0.8)

    with patch("bibr.structure.paper_classifier.classify_paper_async", side_effect=fake_classify):
        result = await post_parse._extract_metadata_and_equations(
            contents,
            file_hash="h",
            no_llm=False,
            llm_client=MagicMock(),
            settings=settings,
        )

    assert result.paper_type == "retraction"
    assert result.oecd_l1 == ""
    assert result.oecd_l2 == ""
    # Native authors and abstract are NOT wiped on JATS notices.
    assert [a.family for a in result.authors] == ["Smith"]
    assert result.abstract == "This article has been retracted."

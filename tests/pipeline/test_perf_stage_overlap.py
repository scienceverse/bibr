"""Regression tests for Fix 1E pipeline stage concurrency and overlap."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.config import GlobalSettings
from bibr.ocr.registry import TEXT_LAYER_BACKEND
from bibr.paper_contents import PaperContents
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.enrich import EnrichmentStage
from bibr.pipeline.stages.parse_segment import ParseSegmentStage
from bibr.pipeline.stages.post_parse import _extract_metadata_and_equations
from bibr.pipeline.stages.render_ocr import StreamingRenderOcrStage
from bibr.pipeline.state import FileState
from bibr.processing_warnings import ProcessingWarning, WarningCode


@pytest.mark.asyncio
async def test_parse_segment_overlaps_parse_roles_and_tagger_and_preserves_warning_order() -> None:
    fs = FileState(path=Path("paper.pdf"))
    fs.ocr_regions = [[{"label": "text", "content": "Hello", "bbox_2d": [0, 0, 100, 100]}]]
    rm = MagicMock()
    rm.ensure_segmenter = MagicMock()
    rm.segmenter = MagicMock()
    rm.segmenter.segment_batch = AsyncMock(return_value=[])
    ctx = PipelineContext(
        file_states=[fs], progress=NullProgress(), resources=rm, config=RunConfig()
    )

    parse_entered = threading.Event()
    roles_entered = asyncio.Event()
    tagger_entered = asyncio.Event()

    def fake_parse(*_a, **_kw):
        parse_entered.set()
        p = MagicMock()
        p.assembler = []
        p.create_content_sections = MagicMock()
        c = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text="")
        return p, c

    async def fake_roles(*_a, warnings=None, **_kw):
        roles_entered.set()
        await asyncio.wait_for(tagger_entered.wait(), timeout=5)
        if warnings is not None:
            warnings.append(ProcessingWarning(WarningCode.OCR_REGION_FAILED, "role-warn"))
        return None

    async def fake_tagger(*_a, warnings=None, **_kw):
        tagger_entered.set()
        await asyncio.wait_for(roles_entered.wait(), timeout=5)
        if warnings is not None:
            warnings.append(ProcessingWarning(WarningCode.OCR_REGION_FAILED, "tagger-warn"))
        return None

    with (
        patch("bibr.pipeline.stages.parse_segment._parse_pdf", side_effect=fake_parse),
        patch("bibr.pipeline.stages.parse_segment._predict_front_roles", side_effect=fake_roles),
        patch("bibr.pipeline.stages.parse_segment._tag_front_matter", side_effect=fake_tagger),
    ):
        await ParseSegmentStage().run(ctx)

    assert fs.error is None
    assert parse_entered.is_set()
    assert [w.message for w in fs.warnings] == ["role-warn", "tagger-warn"]


@pytest.mark.asyncio
async def test_extract_metadata_overlaps_regex_equations_and_keeps_them_on_llm_timeout() -> None:
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text="")
    settings = GlobalSettings()
    settings.EQUATION_EXTRACTION_TIMEOUT_SECONDS = 0.05

    eq_started = threading.Event()
    meta_saw_eq_running = False

    def fake_regex(*_a, **_kw):
        eq_started.set()
        time.sleep(0.03)
        return ["eq1"]

    async def fake_meta(*_a, **_kw):
        nonlocal meta_saw_eq_running
        # Poll briefly to verify regex thread ran concurrently with meta_coro.
        for _ in range(20):
            if eq_started.is_set():
                meta_saw_eq_running = True
                break
            await asyncio.sleep(0.005)
        return MagicMock()

    async def slow_llm_fb(*_a, **_kw):
        await asyncio.sleep(1.0)
        return []

    fake_ext = MagicMock()
    fake_ext.extract_all_metadata = fake_meta
    fake_ext.validation_issues = []

    with (
        patch("bibr.extract.extractor.MetadataExtractor", return_value=fake_ext),
        patch(
            "bibr.extract.equation_extractor.EquationExtractor.extract_from_sentences",
            side_effect=fake_regex,
        ),
        patch(
            "bibr.extract.equation_extractor.EquationExtractor.extract_with_llm_fallback",
            side_effect=slow_llm_fb,
        ),
    ):
        await _extract_metadata_and_equations(
            contents, "h", False, MagicMock(), extract_equations=True, settings=settings
        )

    assert meta_saw_eq_running is True
    assert contents.equations == ["eq1"]
    assert any(
        w.code == WarningCode.EQUATION_LLM_FALLBACK_TIMEOUT for w in contents.processing_warnings
    )


@pytest.mark.asyncio
async def test_enrichment_stage_runs_enrichers_concurrently_with_deterministic_warnings() -> None:
    first_in = asyncio.Event()
    second_in = asyncio.Event()

    class _BarrierEnricher:
        def __init__(self, name: str, mine: asyncio.Event, other: asyncio.Event):
            self.name = name
            self._mine = mine
            self._other = other

        async def enrich(self, _fs):
            self._mine.set()
            await asyncio.wait_for(self._other.wait(), timeout=5)
            raise RuntimeError(f"{self.name}-err")

    fs = FileState(path=Path("p.pdf"))
    fs.paper = MagicMock()
    ctx = PipelineContext(
        file_states=[fs],
        progress=NullProgress(),
        resources=MagicMock(),
        config=RunConfig(crossref=True),
    )
    e1 = _BarrierEnricher("first", first_in, second_in)
    e2 = _BarrierEnricher("second", second_in, first_in)
    await EnrichmentStage([e1, e2]).run(ctx)

    # Both ran concurrently (barrier did not deadlock) and warnings folded in enricher order.
    assert [w.message for w in fs.warnings] == [
        "_BarrierEnricher failed: RuntimeError: first-err",
        "_BarrierEnricher failed: RuntimeError: second-err",
    ]


@pytest.mark.asyncio
async def test_streaming_text_layer_scales_backhalf_to_max_concurrent_post_parse() -> None:
    in_flight = 0
    peak = 0
    all_four = asyncio.Event()

    class _Noop:
        name = "noop"

        async def run(self, ctx):
            for fs in ctx.alive():
                if fs.ocr_regions is None:
                    fs.ocr_regions = []

    class _BarrierPost:
        name = "post_parse"

        async def run(self, _ctx):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            if in_flight >= 4:
                all_four.set()
            await asyncio.wait_for(all_four.wait(), timeout=5)
            in_flight -= 1

    class _DoneExport:
        name = "export"

        async def run(self, ctx):
            for fs in ctx.alive():
                fs.result_json = {"ok": True}

    files = [FileState(path=Path(f"f{i}.pdf")) for i in range(4)]
    for fs in files:
        fs.pdf_bytes = b"%PDF"

    stage = StreamingRenderOcrStage(
        layout=_Noop(),
        native_text=_Noop(),
        ocr=_Noop(),
        parse=_Noop(),
        post_parse=_BarrierPost(),
        enrich=_Noop(),
        export=_DoneExport(),
    )
    rm = MagicMock()
    rm.shutdown_ocr = AsyncMock(return_value=None)
    ctx = PipelineContext(
        file_states=files,
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(
            ocr_backend=TEXT_LAYER_BACKEND, llm_backend="cloud", memory_mode="balanced"
        ),
    )
    await stage.run(ctx)
    assert peak == 4


@pytest.mark.asyncio
async def test_post_parse_overlaps_stmt_tagger_citations_and_printed_cite_with_core() -> None:
    """Statement tagger starts right after RefLocator; citation linking and
    printed-citation reading start right after ref_task — all overlapping core
    metadata extraction."""
    import pandas as pd

    from bibr.models import PaperMetadata
    from bibr.paper import PaperReference
    from bibr.paper_contents import CanonicalSection, PaperSection, PaperSentence
    from bibr.pipeline.stages import post_parse as pp

    settings = GlobalSettings()
    settings.ml.statement_tagger_model_id = "fake/tagger"
    settings.SELF_CITATION_METADATA = True
    settings.EQUATION_EXTRACTION = False

    contents = PaperContents(
        sentences=[
            PaperSentence(1, "Intro sentence.", 1, 1, page_number=1),
            PaperSentence(2, "Smith (2020). Ref.", 2, 2, page_number=2),
        ],
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "Introduction", 1, 0, CanonicalSection.INTRODUCTION, 1.0),
            PaperSection(2, "References", 1, 0, CanonicalSection.REFERENCES, 1.0),
        ],
        tables=[],
        links=[],
        sections_text={1: "Intro sentence.", 2: "Smith (2020). Ref."},
    )
    contents._sentences_df = pd.DataFrame(
        {
            "section_name": ["Introduction", "References"],
            "text": ["Intro sentence.", "Smith (2020). Ref."],
        }
    )

    stmt_entered = threading.Event()
    cite_entered = asyncio.Event()
    printed_entered = asyncio.Event()
    events: list[str] = []
    parsed_refs = [
        PaperReference(
            bib_id=1,
            title="Ref Title",
            first_page=None,
            volume=None,
            authors="Smith",
            year=2020,
            container=None,
        )
    ]

    def fake_predict(_contents, _settings):
        stmt_entered.set()
        events.append("stmt_entered")
        return None

    async def fake_link(_contents, _meta, _fh, _llm, *, warning_sink=None, **_kw):
        assert _meta.references == parsed_refs
        cite_entered.set()
        events.append("cite_entered")
        if warning_sink is not None:
            warning_sink.append(ProcessingWarning(WarningCode.CITATION_LLM_FAILED, "cite-warn"))

    async def fake_printed(*_a, **_kw):
        printed_entered.set()
        events.append("printed_entered")

    async def core_waits_for_early_tasks(self):
        # All three downstream tasks must enter BEFORE core metadata finishes.
        for _ in range(100):
            if stmt_entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert stmt_entered.is_set(), "stmt_task did not overlap core_task"
        await asyncio.wait_for(cite_entered.wait(), timeout=5)
        await asyncio.wait_for(printed_entered.wait(), timeout=5)
        events.append("core_done")
        self.metadata = PaperMetadata(doi="", title="My Title", authors=[], keywords=[])

    async def fast_refs(self, _ref_df):
        await asyncio.sleep(0)
        events.append("refs_done")
        return parsed_refs

    with (
        patch.object(pp, "_classify_sections", AsyncMock(return_value=None)),
        patch.object(pp, "_normalize_section_structure", AsyncMock(return_value=None)),
        patch.object(pp, "_link_citations", side_effect=fake_link),
        patch.object(pp, "_read_printed_citation", side_effect=fake_printed),
        patch("bibr.statement_tagger.pipeline.predict_statement_tags", side_effect=fake_predict),
        patch(
            "bibr.extract.research_integrity.extract_structured_integrity",
            AsyncMock(return_value=None),
        ),
        patch(
            "bibr.extract.extractor.MetadataExtractor.extract_core_metadata",
            core_waits_for_early_tasks,
        ),
        patch("bibr.extract.extractor.MetadataExtractor._extract_references", fast_refs),
    ):
        paper = await pp.post_parse(
            contents=contents,
            file_name="paper.pdf",
            file_hash="abc123",
            llm_client=MagicMock(),
            ref_parse_strategy="ner",
            settings=settings,
        )

    assert "core_done" in events
    assert events.index("stmt_entered") < events.index("core_done")
    assert events.index("cite_entered") < events.index("core_done")
    assert events.index("printed_entered") < events.index("core_done")
    assert any(w.message == "cite-warn" for w in paper.processing_warnings)


@pytest.mark.asyncio
async def test_post_parse_preparsed_overlaps_classification_with_ref_extraction() -> None:
    """Native-metadata paper classification overlaps reference extraction."""
    from bibr.models import PaperMetadata
    from bibr.pipeline.stages import post_parse as pp

    contents = PaperContents(
        sentences=[],
        sections=[],
        tables=[],
        links=[],
        sections_text={},
    )
    contents.preparsed_metadata = PaperMetadata(doi="", title="Native Title")
    contents.native_references = None

    classify_in = asyncio.Event()
    refs_in = asyncio.Event()

    async def barrier_classify(*_a, **_kw):
        classify_in.set()
        await asyncio.wait_for(refs_in.wait(), timeout=5)

    async def barrier_refs(_self, _ref_df):
        refs_in.set()
        await asyncio.wait_for(classify_in.wait(), timeout=5)
        return []

    import pandas as pd

    with (
        patch.object(pp, "_classify_preparsed_metadata", side_effect=barrier_classify),
        patch(
            "bibr.extract.extractor.MetadataExtractor._collect_reference_rows",
            return_value=pd.DataFrame({"text": ["Smith 2020"]}),
        ),
        patch("bibr.extract.extractor.MetadataExtractor._extract_references", barrier_refs),
    ):
        meta = await _extract_metadata_and_equations(
            contents,
            "h",
            False,
            MagicMock(),
            extract_equations=False,
            settings=GlobalSettings(),
        )

    assert meta.title == "Native Title"
    assert classify_in.is_set() and refs_in.is_set()


@pytest.mark.asyncio
async def test_post_parse_failure_cancels_early_background_tasks() -> None:
    """If extraction fails after early stmt/cite/printed tasks started, all
    three are cancelled and settled with zero pending tasks left behind."""
    from bibr.exceptions import ProcessingError
    from bibr.pipeline.stages import post_parse as pp

    settings = GlobalSettings()
    settings.ml.statement_tagger_model_id = "fake/tagger"
    settings.EQUATION_EXTRACTION = False

    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    cite_started = asyncio.Event()
    printed_started = asyncio.Event()

    async def hang_cite(*_a, **_kw):
        cite_started.set()
        await asyncio.sleep(10)

    async def hang_printed(*_a, **_kw):
        printed_started.set()
        await asyncio.sleep(10)

    async def failing_extract(*_a, on_sections_ready=None, on_references_parsed=None, **_kw):
        if on_sections_ready is not None:
            on_sections_ready()
        if on_references_parsed is not None:
            on_references_parsed([MagicMock()])
        await asyncio.wait_for(cite_started.wait(), timeout=5)
        await asyncio.wait_for(printed_started.wait(), timeout=5)
        raise ProcessingError("boom", error_code="extraction_failed")

    with (
        patch.object(pp, "_classify_sections", AsyncMock(return_value=None)),
        patch.object(pp, "_normalize_section_structure", AsyncMock(return_value=None)),
        patch.object(pp, "_extract_metadata_and_equations", side_effect=failing_extract),
        patch.object(pp, "_link_citations", side_effect=hang_cite),
        patch.object(pp, "_read_printed_citation", side_effect=hang_printed),
        patch("bibr.statement_tagger.pipeline.predict_statement_tags", return_value=None),
    ):
        with pytest.raises(ProcessingError, match="boom"):
            await pp.post_parse(
                contents=contents,
                file_name="paper.pdf",
                file_hash="abc",
                llm_client=MagicMock(),
                settings=settings,
            )

    current = asyncio.current_task()
    pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
    assert pending == []

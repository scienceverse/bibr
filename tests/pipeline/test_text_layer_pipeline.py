"""The text-layer OCR backend through the real pipeline stages.

Layout and sentence segmentation are the smoke-test fakes and the run has no
LLM, so nothing loads a model; the OCR registry must never be asked for a
backend that would run one.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.config import Settings
from bibr.exceptions import ProcessingError
from bibr.ocr import registry
from tests import test_pipeline_smoke as smoke

SCANNED = Path(__file__).resolve().parents[1] / "fixtures" / "scanned_sample.pdf"


@pytest.fixture
def created_backends(monkeypatch):
    """Every backend the OCR registry is asked to create (none should run OCR)."""
    created: list[str] = []
    real_create = registry.create

    def create(name, **kwargs):
        created.append(name)
        if name != registry.TEXT_LAYER_BACKEND:
            raise AssertionError(f"OCR backend {name!r} must not be created")
        return real_create(name, **kwargs)

    monkeypatch.setattr(registry, "create", create)
    return created


@pytest.fixture
def no_ocr_runtime(monkeypatch):
    """A machine where the automatic chain is llama.cpp alone and it is missing."""
    real = registry.resolve_backend_candidates
    llama = (registry.OcrBackendCandidate("glm-llama", "glm-ocr", "glm"),)
    monkeypatch.setattr(
        registry,
        "resolve_backend_candidates",
        lambda backend, settings, **kw: (
            llama if backend == "paddle" else real(backend, settings, **kw)
        ),
    )
    monkeypatch.setattr("bibr.local.llama_cpp.find_llama_server", lambda: None)
    monkeypatch.setattr(
        "bibr.local.llama_cpp.missing_binary_message", lambda **kwargs: "llama.cpp not installed"
    )


def _pipeline(monkeypatch, layout=None, **kwargs):
    from bibr.local.pipeline import LocalPipeline
    from bibr.pipeline.resources import ResourceManager

    monkeypatch.setattr(Settings.ml, "section_classifier_model_id", None)
    pipeline = LocalPipeline(crossref=False, no_llm=True, **kwargs)
    rm = ResourceManager(
        memory_mode=pipeline.memory_mode,
        ocr_backend=pipeline.ocr_backend,
        ocr_url=pipeline.ocr_url,
        ocr_model=pipeline.ocr_model,
        device=pipeline.device,
        settings=pipeline.settings,
        layout=layout or smoke.FakeLayout(),
        segmenter=smoke.FakeSegmenter(),
    )
    pipeline._resources = rm
    return pipeline, rm


async def _run(pipeline, path: Path):
    try:
        return await pipeline.process_file(path)
    finally:
        await pipeline.aclose()


def _codes(result) -> list[str]:
    return [warning["code"] for warning in result["extraction"]["warnings"]]


async def test_text_layer_run_reads_every_region_without_ocr(
    tmp_path, monkeypatch, created_backends
):
    from bibr.export.json_export import validate_export
    from bibr.ocr import text_layer

    reads = []
    real_apply = text_layer.apply_text_layer_read

    def apply_text_layer_read(fs, read):
        reads.append(read)
        real_apply(fs, read)

    monkeypatch.setattr(text_layer, "apply_text_layer_read", apply_text_layer_read)
    pdf = tmp_path / "smoke.pdf"
    pdf.write_bytes(smoke._build_pdf(smoke._LINES))
    pipeline, rm = _pipeline(monkeypatch, ocr_backend="text-layer")
    rm.start_ocr_preload = MagicMock(side_effect=AssertionError("no OCR preload"))

    result = await _run(pipeline, pdf)

    ocr = result["extraction"]["ocr"]
    assert (ocr["backend"], ocr["model"], ocr["profile"]) == ("text-layer", "pdf-text-layer", None)
    # The short regions the native pass leaves to OCR (the author line, the
    # headings) were read from the text layer.
    [read] = reads
    assert read.pages[0].ok
    assert sum(read.filled.values()) == len(smoke._REGIONS)
    assert result["metadata"]["title"] == smoke._TITLE
    headings = [section["header"] for section in result["section"]]
    assert "Introduction" in headings
    assert validate_export(result) == []
    assert not [code for code in _codes(result) if code.startswith("TEXT_LAYER_")]
    rm.start_ocr_preload.assert_not_called()
    assert set(created_backends) <= {registry.TEXT_LAYER_BACKEND}


# The smoke paper with a numbered display formula and a three-column table
# between the introduction and the references.
_FORMULA_LINES = [
    *smoke._LINES[:8],
    (200, 540, 10, "y = a + b x"),
    (480, 540, 10, "(1)"),
    (100, 500, 10, "Name"),
    (250, 500, 10, "Age"),
    (400, 500, 10, "Score"),
    (100, 486, 10, "Ann"),
    (250, 486, 10, "34"),
    (400, 486, 10, "12.5"),
    (100, 472, 10, "Bob"),
    (250, 472, 10, "41"),
    (400, 472, 10, "9.0"),
    (72, 420, 14, "References"),
    *[
        (72, y, 10, text)
        for y, (_, _, _, text) in zip((400, 386, 366), smoke._LINES[9:], strict=True)
    ],
]


def _region(index: int, label: str, task: str, box: tuple[float, float, float, float]) -> dict:
    region = smoke._layout_region(index, label, smoke._norm_bbox(*box))
    region["task_type"] = task
    return region


_FORMULA_REGIONS = [
    *smoke._REGIONS[:6],
    _region(6, "display_formula", "formula", (190, 552, 300, 534)),
    _region(7, "formula_number", "text", (470, 552, 500, 534)),
    _region(8, "table", "table", (90, 512, 450, 466)),
    _region(9, "paragraph_title", "text", (60, 438, 300, 412)),
    _region(10, "reference", "text", (60, 412, 552, 356)),
]


class _FormulaLayout:
    loaded = True

    async def detect_batch(self, images_list):
        return [copy.deepcopy(_FORMULA_REGIONS) for _ in images_list]


async def test_a_numbered_formula_and_a_table_are_read_as_printed(
    tmp_path, monkeypatch, created_backends
):
    monkeypatch.setattr(Settings.ocr, "formula_specialist", "off")
    monkeypatch.setattr(Settings.ocr, "table_specialist", "off")
    pdf = tmp_path / "formula.pdf"
    pdf.write_bytes(smoke._build_pdf(_FORMULA_LINES))
    pipeline, _ = _pipeline(monkeypatch, layout=_FormulaLayout(), ocr_backend="text-layer")

    result = await _run(pipeline, pdf)

    # Plain text with its number, not LaTeX ("y = a + b x \\tag{1}"), in equation[] (no "[equation]" sentinel in text[]).
    assert not any(entry["text"] == "[equation]" for entry in result["text"])
    [equation] = result["equation"]
    assert equation["latex"] == "y = a + b x (1)"
    assert equation["label"] == "1"
    [table] = result["table"]
    assert table["contents"] == [
        ["Name", "Age", "Score"],
        ["Ann", "34", "12.5"],
        ["Bob", "41", "9.0"],
    ]
    codes = _codes(result)
    assert "TEXT_LAYER_FORMULA_TEXT" in codes and "TEXT_LAYER_TABLE_REBUILT" in codes


async def test_formula_specialist_upgrades_numbered_display_formula_to_latex(
    tmp_path, monkeypatch, created_backends
):
    from types import SimpleNamespace

    from bibr.export.json_export import validate_export
    from bibr.ocr.formula_mfr import MfrPrediction

    monkeypatch.setattr(Settings.ocr, "formula_specialist", "auto")
    monkeypatch.setattr(Settings.ocr, "table_specialist", "off")
    pdf = tmp_path / "formula_mfr.pdf"
    pdf.write_bytes(smoke._build_pdf(_FORMULA_LINES))
    pipeline, rm = _pipeline(
        monkeypatch, layout=_FormulaLayout(), ocr_backend="text-layer", include_regions=True
    )
    rm._formula_mfr = SimpleNamespace(
        loaded=True,
        recognize=lambda crop: MfrPrediction(
            r"y = a + b x", r"y = a + b x", n_tokens=6, hit_eos=True
        ),
        unload=lambda: None,
    )

    result = await _run(pipeline, pdf)

    assert validate_export(result) == []
    assert not any(entry["text"] == "[equation]" for entry in result["text"])
    [equation] = result["equation"]
    assert equation["latex"] == r"y = a + b x \tag{1}"
    assert equation["label"] == "1"
    codes = _codes(result)
    assert "TEXT_LAYER_FORMULA_TEXT" not in codes
    assert "TEXT_LAYER_TABLE_REBUILT" in codes
    formula_regions = [
        r
        for r in result["extraction"]["regions"]
        if r.get("label") in {"display_formula", "formula"}
    ]
    assert formula_regions and formula_regions[0]["read_as"] == "formula_latex"


async def test_table_specialist_upgrades_table_with_tatr_structure(
    tmp_path, monkeypatch, created_backends
):
    from types import SimpleNamespace

    from bibr.export.json_export import validate_export
    from bibr.ocr.table_tsr import TatrPrediction
    from bibr.ocr.text_layer_tables import RebuiltTable

    monkeypatch.setattr(Settings.ocr, "formula_specialist", "off")
    monkeypatch.setattr(Settings.ocr, "table_specialist", "auto")
    pdf = tmp_path / "table_tsr.pdf"
    pdf.write_bytes(smoke._build_pdf(_FORMULA_LINES))
    pipeline, rm = _pipeline(
        monkeypatch, layout=_FormulaLayout(), ocr_backend="text-layer", include_regions=True
    )
    tsr_rebuilt = RebuiltTable(
        "<table><thead><tr><th>Name</th><th>Age</th><th>Score</th></tr></thead>"
        "<tbody><tr><td>Ann</td><td>34</td><td>12.5</td></tr>"
        "<tr><td>Bob</td><td>41</td><td>9.0</td></tr></tbody></table>",
        [["Name", "Age", "Score"], ["Ann", "34", "12.5"], ["Bob", "41", "9.0"]],
        1,
    )
    rm._table_tsr = SimpleNamespace(
        loaded=True,
        recognize=lambda crop, words: TatrPrediction(
            tsr_rebuilt,
            n_rows=3,
            n_cols=3,
            header_rows=1,
            has_spans=False,
            n_raw_preds=7,
            char_coverage=1.0,
        ),
        unload=lambda: None,
    )

    result = await _run(pipeline, pdf)

    assert validate_export(result) == []
    [table] = result["table"]
    assert table["header_rows"] == 1
    assert table["contents"] == [
        ["Name", "Age", "Score"],
        ["Ann", "34", "12.5"],
        ["Bob", "41", "9.0"],
    ]
    codes = _codes(result)
    assert "TEXT_LAYER_TABLE_REBUILT" not in codes
    assert "TEXT_LAYER_FORMULA_TEXT" in codes
    table_regions = [r for r in result["extraction"]["regions"] if r.get("label") == "table"]
    assert table_regions and table_regions[0]["read_as"] == "table_tsr"


async def test_scanned_pdf_fails_as_needing_ocr(tmp_path, monkeypatch, created_backends):
    pipeline, _ = _pipeline(monkeypatch, ocr_backend="text-layer")

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, SCANNED)

    assert raised.value.error_code == "scan_needs_ocr"
    message = str(raised.value)
    # The page verdicts and the routes that read a scan; llama.cpp is not one of them.
    assert "1 of 1 pages: no text layer (a scanned page)" in message
    assert "--ocr anthropic" in message
    assert "--ocr paddle" in message and "--ocr-url" in message
    assert "https://bibr.org/guides/configuration/#ocr-backends" in message
    assert "llama.cpp" not in message
    # The same text layer gives the same empty regions: a resumed batch does not retry.
    assert raised.value.outage is False
    assert set(created_backends) <= {registry.TEXT_LAYER_BACKEND}


async def test_automatic_backend_falls_back_when_no_runtime_can_start(
    tmp_path, monkeypatch, created_backends, no_ocr_runtime
):
    from bibr.pipeline.resources import ResourceManager

    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "auto")
    start = AsyncMock(side_effect=AssertionError("no engine start is attempted"))
    monkeypatch.setattr(ResourceManager, "await_ocr", start)
    pdf = tmp_path / "smoke.pdf"
    pdf.write_bytes(smoke._build_pdf(smoke._LINES))
    pipeline, rm = _pipeline(monkeypatch)

    result = await _run(pipeline, pdf)

    start.assert_not_awaited()
    assert result["extraction"]["ocr"]["backend"] == "text-layer"
    [warning] = [
        w for w in result["extraction"]["warnings"] if w["code"] == "OCR_BACKEND_UNAVAILABLE"
    ]
    assert "glm-llama: llama.cpp not installed" in warning["message"]
    assert rm.ocr_text_layer_fallback == "glm-llama: llama.cpp not installed"
    assert result["metadata"]["title"] == smoke._TITLE


async def test_a_runtime_that_fails_to_start_is_not_a_reason_to_fall_back(
    tmp_path, monkeypatch, created_backends
):
    """A machine that can run OCR fails the file, as without the setting.

    A startup failure there (a busy GPU, a server that died) is transient:
    the export must not silently become a text-layer read, and the run must
    not stay on the text layer for every later file.
    """
    from bibr.pipeline.resources import ResourceManager

    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "auto")
    monkeypatch.setattr(registry, "automatic_chain_blockers", lambda settings, **_: [])
    monkeypatch.setattr(
        ResourceManager, "await_ocr", AsyncMock(side_effect=RuntimeError("CUDA out of memory"))
    )
    pdf = tmp_path / "smoke.pdf"
    pdf.write_bytes(smoke._build_pdf(smoke._LINES))
    pipeline, rm = _pipeline(monkeypatch)

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, pdf)

    assert raised.value.error_code == "ocr_failed"
    assert rm.ocr_text_layer_fallback is None


async def test_a_scanned_pdf_under_the_fallback_is_not_retried_either(
    monkeypatch, created_backends, no_ocr_runtime
):
    """The fallback reads the same empty regions on every run, so it is no outage."""
    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "auto")
    pipeline, _ = _pipeline(monkeypatch)

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, SCANNED)

    assert raised.value.error_code == "scan_needs_ocr"
    assert raised.value.outage is False
    assert "--ocr anthropic" in str(raised.value)


async def test_a_cached_text_layer_read_under_the_fallback_says_why(
    tmp_path, monkeypatch, created_backends, no_ocr_runtime
):
    """A cache entry from an explicit text-layer run carries no fallback warning."""
    monkeypatch.setattr(Settings.cache, "ocr", True)
    monkeypatch.setattr(Settings.cache, "ocr_dir", str(tmp_path / "cache"))
    pdf = tmp_path / "smoke.pdf"
    pdf.write_bytes(smoke._build_pdf(smoke._LINES))
    explicit, _ = _pipeline(monkeypatch, ocr_backend="text-layer")
    first = await _run(explicit, pdf)
    assert "OCR_BACKEND_UNAVAILABLE" not in _codes(first)
    assert list((tmp_path / "cache").rglob("*.json")), "the explicit run stores its read"

    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "auto")
    automatic, rm = _pipeline(monkeypatch)
    read = MagicMock(side_effect=AssertionError("served from the cache"))
    monkeypatch.setattr("bibr.ocr.text_layer.read_text_layer", read)

    second = await _run(automatic, pdf)

    assert rm.ocr_text_layer_fallback is not None
    assert second["extraction"]["ocr"]["backend"] == "text-layer"
    assert _codes(second).count("OCR_BACKEND_UNAVAILABLE") == 1


def test_the_fallback_check_needs_auto_the_automatic_backend_and_no_url(monkeypatch):
    from bibr.pipeline.resources import ResourceManager

    blocked = MagicMock(return_value=["glm-llama: llama.cpp not installed"])
    monkeypatch.setattr(registry, "automatic_chain_blockers", blocked)

    def check(fallback: str, **kwargs) -> str | None:
        monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", fallback)
        rm = ResourceManager(memory_mode="balanced", settings=Settings, **kwargs)
        return rm.check_text_layer_fallback()

    assert check("off", ocr_backend="paddle") is None
    assert check("auto", ocr_backend="glm-llama") is None
    assert check("auto", ocr_backend="paddle", ocr_url="http://ocr.invalid:8080") is None
    blocked.assert_not_called()
    assert check("auto", ocr_backend="paddle") == "glm-llama: llama.cpp not installed"


def test_the_fallback_check_runs_once(monkeypatch):
    from bibr.pipeline.resources import ResourceManager

    blocked = MagicMock(return_value=[])
    monkeypatch.setattr(registry, "automatic_chain_blockers", blocked)
    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "auto")
    rm = ResourceManager(memory_mode="balanced", ocr_backend="paddle", settings=Settings)

    assert rm.check_text_layer_fallback() is None
    assert rm.check_text_layer_fallback() is None
    blocked.assert_called_once()


def test_automatic_chain_blockers_names_every_candidate_or_none(monkeypatch):
    candidates = (
        registry.OcrBackendCandidate("paddle-vllm", "paddle-ocr", "paddle"),
        registry.OcrBackendCandidate("glm-llama", "glm-ocr", "glm"),
    )
    monkeypatch.setattr(registry, "resolve_backend_candidates", lambda backend, s, **_: candidates)
    reasons = {"paddle-vllm": "no NVIDIA GPU", "glm-llama": "llama.cpp not installed"}
    monkeypatch.setattr(registry, "local_runtime_unavailable_reason", reasons.get)

    assert registry.automatic_chain_blockers(Settings) == [
        "paddle-vllm: no NVIDIA GPU",
        "glm-llama: llama.cpp not installed",
    ]
    reasons["glm-llama"] = None
    assert registry.automatic_chain_blockers(Settings) == []


async def test_automatic_backend_without_fallback_fails_the_file(
    tmp_path, monkeypatch, created_backends
):
    from bibr.pipeline.resources import ResourceManager

    monkeypatch.setattr(Settings.ocr, "fallback_to_text_layer", "off")
    monkeypatch.setattr(
        ResourceManager, "await_ocr", AsyncMock(side_effect=RuntimeError("no OCR runtime"))
    )
    pdf = tmp_path / "smoke.pdf"
    pdf.write_bytes(smoke._build_pdf(smoke._LINES))
    pipeline, rm = _pipeline(monkeypatch)

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, pdf)

    assert raised.value.error_code == "ocr_failed"
    assert rm.ocr_text_layer_fallback is None


async def test_fallback_is_kept_for_later_chunks():
    from bibr.ocr.profiles import text_layer_identity
    from bibr.pipeline.context import PipelineContext, RunConfig
    from bibr.pipeline.progress import NullProgress
    from bibr.pipeline.stages.ocr import resolve_ocr_identity

    rm = MagicMock()
    rm.ocr_text_layer_fallback = "glm-llama: llama.cpp not installed"
    rm.await_ocr = AsyncMock(side_effect=AssertionError("must not retry the engine"))
    ctx = PipelineContext(file_states=[], progress=NullProgress(), resources=rm, config=RunConfig())

    resolution = await resolve_ocr_identity(ctx, needs_backend=True, fail_targets=[])

    assert resolution.identity == text_layer_identity()
    assert ctx.scratch["ocr_runtime_identity"] == text_layer_identity()


async def test_layout_stage_does_not_preload_ocr_in_text_layer_mode():
    from bibr.pipeline.context import PipelineContext, RunConfig
    from bibr.pipeline.progress import NullProgress
    from bibr.pipeline.stages.layout import LayoutStage
    from bibr.pipeline.state import FileState

    fs = FileState(path=Path("x.pdf"))
    fs.pdf_bytes = b"%PDF"
    rm = MagicMock()
    rm.layout = MagicMock(detect_batch=AsyncMock(return_value=[[]]))
    rm.ocr = None
    rm.ocr_text_layer_fallback = None
    ctx = PipelineContext(
        file_states=[fs],
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(memory_mode="balanced", ocr_backend="text-layer"),
    )
    with patch(
        "bibr.pipeline.stages.layout._iter_pdf_pages",
        return_value=iter([(0, MagicMock(width=800, height=1000))]),
    ):
        await LayoutStage().run(ctx)

    rm.start_ocr_preload.assert_not_called()
    assert ctx.signals.preloading_ocr is False


def test_text_layer_identity_has_its_own_cache_key(tmp_path):
    from bibr.ocr.profiles import OcrRuntimeIdentity, text_layer_identity
    from bibr.pipeline import ocr_cache
    from bibr.pipeline.context import RunConfig

    identity = text_layer_identity()
    assert (identity.backend, identity.model, identity.profile) == (
        "text-layer",
        "pdf-text-layer",
        None,
    )
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 text layer")
    from bibr.pipeline.state import FileState

    fs = FileState(path=pdf, pdf_bytes=pdf.read_bytes())
    config = RunConfig(ocr_backend="text-layer")
    settings = Settings
    glm = OcrRuntimeIdentity(
        backend="glm-llama",
        model="glm-ocr",
        profile="glm",
        normalizer_version=identity.normalizer_version,
    )
    assert ocr_cache._key(fs, config, identity, settings) != ocr_cache._key(
        fs, config, glm, settings
    )


def test_the_fallback_warning_is_recorded_once_and_only_for_the_fallback():
    from bibr.ocr.text_layer import note_text_layer_fallback
    from bibr.pipeline.state import FileState
    from bibr.processing_warnings import WarningCode

    fs = FileState(path=Path("x.pdf"))
    note_text_layer_fallback(fs, None)  # an explicit --ocr text-layer run
    assert fs.warnings == []

    note_text_layer_fallback(fs, "glm-llama: llama.cpp not installed")
    note_text_layer_fallback(fs, "glm-llama: llama.cpp not installed")

    [warning] = fs.warnings
    assert warning.code == WarningCode.OCR_BACKEND_UNAVAILABLE
    assert "glm-llama: llama.cpp not installed" in warning.message


# --- A scan's embedded OCR layer (OCR_TEXT_LAYER_READ_OCR_LAYER) -------------------

_OCR_LAYER_LINES = [
    "We measured the reading speed of the participants in the two groups and",
    "found that the effect of the training was larger than in the earlier work.",
    "The results show that the method is robust to the choice of the stimuli,",
    "and that it can be used with the samples that are common in the field.",
    "This is in line with the theory of the authors, but it is not a proof of",
    "the model, which was tested on a larger set of data from the same lab.",
]


def _scan_with_ocr_layer(tmp_path) -> Path:
    from tests.document._pdfs import PAGE_H, PAGE_W, PageSpec, build_pdf, image, text

    layer = b"".join(
        text(line, 72.0, 700.0 - 14.0 * k, mode=3) for k, line in enumerate(_OCR_LAYER_LINES)
    )
    pdf = tmp_path / "scan-with-ocr-layer.pdf"
    pdf.write_bytes(build_pdf([PageSpec(image(PAGE_W, PAGE_H) + layer)]))
    return pdf


class _ParagraphLayout:
    loaded = True

    async def detect_batch(self, images_list):
        from tests.document._pdfs import PAGE_H, PAGE_W

        box = [60 / PAGE_W * 1000, (PAGE_H - 714) / PAGE_H * 1000, 560 / PAGE_W * 1000, 0.0]
        box[3] = (PAGE_H - (700 - 14 * 5 - 6)) / PAGE_H * 1000
        return [[smoke._layout_region(0, "text", box)] for _ in images_list]


async def test_a_scan_with_an_ocr_layer_is_read_from_it_rather_than_refused(
    tmp_path, monkeypatch, created_backends
):
    # The option is off: the file would be refused as a scan, so its own OCR
    # layer is read instead, and the export says where the text came from.
    pipeline, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")

    result = await _run(pipeline, _scan_with_ocr_layer(tmp_path))

    body = " ".join(entry["text"] for entry in result["text"])
    assert "reading speed of the participants" in body
    [warning] = [
        w for w in result["extraction"]["warnings"] if w["code"] == "TEXT_LAYER_OCR_LAYER_READ"
    ]
    assert "because the file would otherwise be refused as a scan" in warning["message"]
    # The first read's verdict on the page is not reported beside it.
    assert "TEXT_LAYER_PAGE_UNUSABLE" not in _codes(result)


# Invented words of common letters between real function words: the page gates
# read it as prose, but most of its words are no words of any language.
_NONSENSE_LAYER_LINES = [
    "the sontraine of eotrasin and the nirostae in the tesorian onstrel of the",
    "ranitose and of senoitra in the rostaine teonarsi and the oristane netar",
] * 3


async def test_an_ocr_layer_that_does_not_read_as_words_is_still_refused(
    tmp_path, monkeypatch, created_backends
):
    from tests.document._pdfs import PAGE_H, PAGE_W, PageSpec, build_pdf, image, text

    layer = b"".join(
        text(line, 72.0, 700.0 - 14.0 * k, mode=3) for k, line in enumerate(_NONSENSE_LAYER_LINES)
    )
    pdf = tmp_path / "scan-with-a-poor-ocr-layer.pdf"
    pdf.write_bytes(build_pdf([PageSpec(image(PAGE_W, PAGE_H) + layer)]))
    pipeline, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, pdf)

    assert raised.value.error_code == "scan_needs_ocr"
    message = str(raised.value)
    assert "the text layer is invisible (an OCR layer over a scanned image)" in message
    assert "own OCR text layer was tried in its place and does not read as words" in message
    # The setting that reads the layer without that check is still named.
    assert "OCR_TEXT_LAYER_READ_OCR_LAYER=true reads" in message


async def test_an_ocr_layer_read_in_place_of_a_refusal_keeps_its_warning_from_the_cache(
    tmp_path, monkeypatch, created_backends
):
    monkeypatch.setattr(Settings.cache, "ocr", True)
    monkeypatch.setattr(Settings.cache, "ocr_dir", str(tmp_path / "cache"))
    pdf = _scan_with_ocr_layer(tmp_path)
    first, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")
    assert "TEXT_LAYER_OCR_LAYER_READ" in _codes(await _run(first, pdf))
    assert list((tmp_path / "cache").rglob("*.json")), "the layer read is stored"

    second, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")
    read = MagicMock(side_effect=AssertionError("served from the cache"))
    monkeypatch.setattr("bibr.ocr.text_layer.read_text_layer", read)

    result = await _run(second, pdf)

    assert _codes(result).count("TEXT_LAYER_OCR_LAYER_READ") == 1
    assert "reading speed of the participants" in " ".join(e["text"] for e in result["text"])


async def test_an_explicit_false_refuses_a_scan_with_an_ocr_layer(
    tmp_path, monkeypatch, created_backends
):
    # Off is not the default: the layer is not read even in place of a refusal.
    monkeypatch.setattr(Settings.ocr, "text_layer_read_ocr_layer", False)
    pipeline, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, _scan_with_ocr_layer(tmp_path))

    assert raised.value.error_code == "scan_needs_ocr"
    message = str(raised.value)
    assert "was tried in its place" not in message
    assert "OCR_TEXT_LAYER_READ_OCR_LAYER=true reads" in message


async def test_an_explicit_false_is_not_served_the_layer_read_from_the_cache(
    tmp_path, monkeypatch, created_backends
):
    monkeypatch.setattr(Settings.cache, "ocr", True)
    monkeypatch.setattr(Settings.cache, "ocr_dir", str(tmp_path / "cache"))
    pdf = _scan_with_ocr_layer(tmp_path)
    first, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")
    assert "TEXT_LAYER_OCR_LAYER_READ" in _codes(await _run(first, pdf))

    monkeypatch.setattr(Settings.ocr, "text_layer_read_ocr_layer", False)
    second, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")

    with pytest.raises(ProcessingError) as raised:
        await _run(second, pdf)

    assert raised.value.error_code == "scan_needs_ocr"


async def test_a_scan_without_an_ocr_layer_gets_no_pointer(tmp_path, monkeypatch, created_backends):
    pipeline, _ = _pipeline(monkeypatch, ocr_backend="text-layer")

    with pytest.raises(ProcessingError) as raised:
        await _run(pipeline, SCANNED)

    assert "OCR_TEXT_LAYER_READ_OCR_LAYER" not in str(raised.value)


async def test_a_scan_is_read_from_its_ocr_layer_when_the_option_is_on(
    tmp_path, monkeypatch, created_backends
):
    monkeypatch.setattr(Settings.ocr, "text_layer_read_ocr_layer", True)
    pipeline, _ = _pipeline(monkeypatch, layout=_ParagraphLayout(), ocr_backend="text-layer")

    result = await _run(pipeline, _scan_with_ocr_layer(tmp_path))

    body = " ".join(entry["text"] for entry in result["text"])
    assert "reading speed of the participants" in body
    assert "TEXT_LAYER_OCR_LAYER_READ" in _codes(result)
    assert set(created_backends) <= {registry.TEXT_LAYER_BACKEND}

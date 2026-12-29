"""Tests for ``bibr demo`` public-hosting and Hugging Face Space hardening."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from html import unescape
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")  # demo is gated behind gradio
if not hasattr(gr, "Blocks"):
    pytest.skip("gradio not fully installed", allow_module_level=True)

import bibr.config
import bibr.demo.local_app as local_app
import bibr.demo.server as server
from bibr.exceptions import ProcessingError

FIXTURE = Path(__file__).parent / "fixtures" / "inspect_full_export.json"


@pytest.fixture(autouse=True)
def _clean_demo_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    for var in (
        "DEMO_CACHE_TTL_SECONDS",
        "DEMO_MAX_FILE_SIZE_MB",
        "DEMO_MAX_PAGES",
        "DEMO_QUEUE_MAX_SIZE",
        "DEMO_PUBLIC_NOTICE",
        "DEMO_WARMUP",
        "DEMO_ZEROGPU",
        "DEMO_ZEROGPU_DURATION",
        "SPACES_ZERO_GPU",
        "GRADIO_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)
    section = bibr.config.Settings.cache
    original = section.ocr
    was_explicit = "ocr" in section.model_fields_set
    yield
    section.ocr = original
    if not was_explicit:
        section.model_fields_set.discard("ocr")


def _demo_with(monkeypatch, process_file, *, mode: str = "standard"):
    class _Pipeline:
        def __init__(self, **_kwargs):
            self.ocr_backend = "text-layer"
            self.mode = mode
            self.llm_backend = None

        async def process_file(self, path, progress=None, **kwargs):
            return await process_file(path, progress, **kwargs)

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode=mode)
    handler = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_process_file"
    )
    return demo, handler


def _card(updates: dict) -> str:
    card = next(c for c in updates if "bibr-result" in (c.elem_classes or []))
    return unescape(updates[card])


def _no_progress(*_args, **_kwargs):
    return None


@pytest.mark.parametrize("value", ["-1", "abc", "1.5", ""])
def test_invalid_max_pages_fails_before_building_pipeline(monkeypatch, value):
    built: list = []
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **kw: built.append(kw))
    monkeypatch.setenv("DEMO_MAX_PAGES", value)

    with pytest.raises(ValueError, match="DEMO_MAX_PAGES must be a whole number"):
        local_app.create_local_demo(mode="standard")

    assert built == []


@pytest.mark.parametrize("value", ["-1", "abc", "1.5", ""])
def test_invalid_max_pages_exits_from_cli(monkeypatch, capsys, value):
    monkeypatch.setenv("DEMO_MAX_PAGES", value)
    monkeypatch.setattr(sys, "argv", ["bibr demo"])

    with pytest.raises(SystemExit) as exc:
        server.main()

    assert exc.value.code == 1
    assert "DEMO_MAX_PAGES must be a whole number" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["-1", "ten", "2.5", ""])
def test_invalid_queue_max_size_fails_fast(monkeypatch, capsys, value):
    built: list = []
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **kw: built.append(kw))
    monkeypatch.setenv("DEMO_QUEUE_MAX_SIZE", value)

    with pytest.raises(ValueError, match="DEMO_QUEUE_MAX_SIZE must be a whole number"):
        local_app.create_local_demo(mode="standard")
    assert built == []

    monkeypatch.setattr(sys, "argv", ["bibr demo"])
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 1
    assert "DEMO_QUEUE_MAX_SIZE must be a whole number" in capsys.readouterr().err


async def test_page_limit_rejects_oversized_pdf_before_pipeline(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MAX_PAGES", "40")
    monkeypatch.setattr("bibr.ocr.utils.get_pdf_page_count", lambda _data: 75)
    called: list[str] = []

    async def process_file(path, _progress):
        called.append(path)
        return json.loads(FIXTURE.read_text(encoding="utf-8"))

    demo, handler = _demo_with(monkeypatch, process_file)
    file_input = next(b for b in demo.blocks.values() if isinstance(b, gr.File))
    assert "PDFs up to 40 pages" in (file_input.label or "")

    pdf = tmp_path / "thesis.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    updates = await handler(str(pdf), progress=_no_progress)
    card = _card(updates)

    assert called == []
    assert "too many pages" in card
    assert "75 pages" in card
    assert "up to 40 pages" in card


async def test_page_limit_allows_pdf_within_limit_and_non_pdfs(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MAX_PAGES", "10")
    counts_checked: list[int] = []

    def fake_count(_data: bytes) -> int:
        counts_checked.append(1)
        return 10

    monkeypatch.setattr("bibr.ocr.utils.get_pdf_page_count", fake_count)
    export = json.loads(FIXTURE.read_text(encoding="utf-8"))
    called: list[str] = []

    async def process_file(path, _progress):
        called.append(Path(path).name)
        return export

    _demo, handler = _demo_with(monkeypatch, process_file)

    pdf = tmp_path / "ok.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    await handler(str(pdf), progress=_no_progress)

    docx = tmp_path / "paper.docx"
    docx.write_bytes(b"PK\x03\x04 stand-in")
    await handler(str(docx), progress=_no_progress)

    assert called == ["ok.pdf", "paper.docx"]
    assert len(counts_checked) == 1  # only PDF checked


async def test_page_limit_lets_corrupted_pdf_fall_through_to_explainer(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MAX_PAGES", "10")

    def boom(_data: bytes) -> int:
        raise RuntimeError("corrupt pdf")

    monkeypatch.setattr("bibr.ocr.utils.get_pdf_page_count", boom)

    async def process_file(_path, _progress):
        raise ProcessingError("bad pdf", error_code="corrupted_file", failed_stage="validate")

    _demo, handler = _demo_with(monkeypatch, process_file)
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"not a pdf")
    updates = await handler(str(pdf), progress=_no_progress)
    card = _card(updates)

    assert "couldn't open this file" in card


def test_queue_max_size_configures_gradio_queue(monkeypatch):
    monkeypatch.setenv("DEMO_QUEUE_MAX_SIZE", "16")
    recorded: list[dict] = []
    original_queue = gr.Blocks.queue

    def spy_queue(self, *args, **kwargs):
        recorded.append(kwargs)
        return original_queue(self, *args, **kwargs)

    monkeypatch.setattr(gr.Blocks, "queue", spy_queue)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    assert recorded[-1] == {"default_concurrency_limit": 1, "max_size": 16}
    assert demo._queue.max_size == 16
    assert demo._queue.default_concurrency_limit == 1


@pytest.mark.parametrize("raw", ["", "0", "false", "False", "no", "off"])
def test_public_notice_disabled_for_falsey_values(monkeypatch, raw):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", raw)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    assert demo.public_notice is None
    notices = [
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Markdown) and "bibr-public-notice" in (b.elem_classes or [])
    ]
    assert notices == []


@pytest.mark.parametrize("raw", ["true", "1", "yes", "default", "TRUE"])
def test_public_notice_renders_default_warning_banner(monkeypatch, raw):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", raw)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    assert demo.public_notice is not None
    assert "do not upload confidential" in demo.public_notice.lower()
    assert "public server" in demo.public_notice.lower()
    notice = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Markdown) and "bibr-public-notice" in (b.elem_classes or [])
    )
    assert notice.value == demo.public_notice


def test_public_demo_prioritizes_sample_and_keeps_notice_near_upload(monkeypatch):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")
    blocks = list(demo.blocks.values())
    sample = next(b for b in blocks if isinstance(b, gr.Button) and b.value == "Try a sample paper")
    upload = next(b for b in blocks if isinstance(b, gr.File))
    notice = next(b for b in blocks if "bibr-public-notice" in (b.elem_classes or []))
    settings = next(
        b for b in blocks if isinstance(b, gr.Accordion) and b.label == "Settings in use"
    )
    links = next(b.value for b in blocks if "bibr-links" in (b.elem_classes or []))

    assert (
        blocks.index(sample) < blocks.index(notice) < blocks.index(upload) < blocks.index(settings)
    )
    assert notice.parent is upload.parent
    assert "https://colab.research.google.com" in links
    assert "https://bibr.org/guides/demo/#scanned-pdfs" in links
    assert "https://bibr.org/getting-started/install/" in links


def test_public_notice_supports_custom_markdown(monkeypatch):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "Custom warning: public papers only.")
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    assert demo.public_notice == "Custom warning: public papers only."


async def test_public_notice_redacts_filenames_in_server_logs(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")

    async def fail(path, _progress, *, content):
        logging.getLogger("bibr.pipeline.stages.ocr").warning("%s: scan", path)
        raise RuntimeError("unexpected failure")

    _demo, handler = _demo_with(monkeypatch, fail)
    secret = tmp_path / "Confidential_Review_2026.pdf"
    secret.write_bytes(b"%PDF-1.4 stand-in")

    with caplog.at_level(logging.INFO, logger="bibr.demo.local_app"):
        updates = await handler(str(secret), progress=_no_progress)

    assert "Confidential_Review_2026.pdf" not in caplog.text
    assert "upload.pdf: scan" in caplog.text
    assert "uploaded .pdf file" in caplog.text
    # The user's own browser card still identifies the file they uploaded.
    assert "Confidential_Review_2026.pdf" in _card(updates)

    secret.unlink()
    updates = await handler(str(secret), progress=_no_progress)
    assert "Cannot read the upload" in _card(updates)
    assert "Confidential_Review_2026.pdf" not in caplog.text


async def test_public_demo_restores_upload_identity_only_for_downloads(tmp_path):
    class Pipeline:
        async def process_file(self, path, *, content, progress):
            assert path == "upload.docx"
            assert content == b"test document"
            return {"paper_id": "upload", "source": {"file_name": path, "input_format": "docx"}}

    path = tmp_path / "Confidential.Revision.DOCX"
    path.write_bytes(b"test document")
    result = await local_app._process_upload(Pipeline(), str(path), redact=True)
    assert result["source"] == {"file_name": path.name, "input_format": "docx"}
    assert result["paper_id"] == path.stem


def test_no_browser_flag_and_non_loopback_disable_inbrowser(monkeypatch):
    launched: dict = {}

    class _Demo:
        def launch(self, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(local_app, "create_local_demo", lambda **_: _Demo())

    monkeypatch.setattr(sys, "argv", ["bibr demo", "--port", "7999"])
    server.main()
    assert launched["inbrowser"] is True

    launched.clear()
    monkeypatch.setattr(sys, "argv", ["bibr demo", "--port", "7999", "--no-browser"])
    server.main()
    assert launched["inbrowser"] is False

    launched.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        ["bibr demo", "--host", "0.0.0.0", "--port", "7999", "--allow-unauthenticated"],  # noqa: S104
    )
    server.main()
    assert launched["inbrowser"] is False


@pytest.mark.parametrize("value", ["maybe", "2", "gpu"])
def test_invalid_zerogpu_flag_fails_fast(monkeypatch, capsys, value):
    monkeypatch.setenv("DEMO_ZEROGPU", value)
    with pytest.raises(ValueError, match="DEMO_ZEROGPU must be a boolean"):
        local_app.create_local_demo(mode="standard")

    monkeypatch.setattr(sys, "argv", ["bibr demo"])
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 1
    assert "DEMO_ZEROGPU must be a boolean" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-10", "abc", ""])
def test_invalid_zerogpu_duration_fails_fast(monkeypatch, capsys, value):
    monkeypatch.setenv("DEMO_ZEROGPU_DURATION", value)
    with pytest.raises(ValueError, match="DEMO_ZEROGPU_DURATION must be a positive whole number"):
        local_app.create_local_demo(mode="standard")

    monkeypatch.setattr(sys, "argv", ["bibr demo"])
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 1
    assert "DEMO_ZEROGPU_DURATION must be a positive whole number" in capsys.readouterr().err


def test_zerogpu_missing_spaces_package_degrades_gracefully(monkeypatch, caplog):
    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    monkeypatch.setitem(sys.modules, "spaces", None)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    with caplog.at_level(logging.WARNING, logger="bibr.demo.local_app"):
        demo = local_app.create_local_demo(mode="standard")

    assert demo.zerogpu_enabled is False
    assert "not installed" in caplog.text


@pytest.mark.parametrize(
    ("payload", "heading"),
    [
        ({"is_processing": True, "outage": True}, "A service the demo needs"),
        ({"is_validation": True, "outage": True}, "A service the demo needs"),
        ({"is_validation": True, "error_code": "encrypted_file"}, "password-protected"),
        ({"error_code": "corrupted_file"}, "couldn't open this file"),
        ({"outage": True}, "A service the demo needs"),
    ],
)
def test_zerogpu_errors_keep_the_worker_explanation(payload, heading):
    error = local_app._reconstruct_zerogpu_error(payload)
    shown = local_app._explain_failure(error, file_name="test.pdf", text_layer_only=False)
    assert heading in shown.heading


def test_zerogpu_worker_function_is_module_level_and_returns_json_safe_payloads(
    monkeypatch, tmp_path
):
    # ZeroGPU requires the decorated callable to live at module scope (no closures)
    # and exchange only plain serializable values across the worker process boundary.
    fn = local_app._extract_paper_for_zerogpu
    assert "<locals>" not in fn.__qualname__
    assert getattr(local_app, fn.__qualname__) is fn
    assert fn(None, {}) == {"status": "empty"}

    export = json.loads(FIXTURE.read_text(encoding="utf-8"))
    closed: list[bool] = []

    class _Pipeline:
        def __init__(self, **_kwargs):
            pass

        async def process_file(self, path, progress=None):
            if Path(path).name == "scan.pdf":
                raise ProcessingError("no text", error_code="scan_needs_ocr", failed_stage="ocr")
            return export

        async def aclose(self):
            closed.append(True)

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)

    ok_pdf = tmp_path / "ok.pdf"
    ok_pdf.write_bytes(b"%PDF-1.4 stand-in")
    ok_payload = fn(str(ok_pdf), {"mode": "standard"})
    assert json.loads(json.dumps(ok_payload)) == ok_payload
    assert ok_payload["status"] == "ok"
    assert ok_payload["paper_json"]["metadata"]["title"] == export["metadata"]["title"]

    scan_pdf = tmp_path / "scan.pdf"
    scan_pdf.write_bytes(b"%PDF-1.4 stand-in")
    err_payload = fn(str(scan_pdf), {"mode": "standard"})
    assert json.loads(json.dumps(err_payload)) == err_payload
    assert err_payload["status"] == "error"
    assert err_payload["error_code"] == "scan_needs_ocr"
    rebuilt = local_app._reconstruct_zerogpu_error(err_payload)
    explained = local_app._explain_failure(rebuilt, file_name="scan.pdf", text_layer_only=True)
    assert "This PDF is a scan" in explained.heading
    assert closed == [True, True]


def _fake_spaces(monkeypatch) -> list[tuple[int, object]]:
    """Install a stand-in ``spaces`` module; the list records what ``spaces.GPU`` wrapped."""
    import types

    decorated: list[tuple[int, object]] = []

    def fake_gpu(*, duration: int = 60):
        def _wrap(fn):
            decorated.append((duration, fn))
            return fn

        return _wrap

    fake_spaces = types.ModuleType("spaces")
    fake_spaces.GPU = fake_gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spaces", fake_spaces)
    return decorated


@pytest.mark.parametrize("zerogpu", [False, True])
def test_demo_keeps_all_handlers_private_including_chained_events(monkeypatch, zerogpu):
    if zerogpu:
        monkeypatch.setenv("DEMO_ZEROGPU", "true")
        _fake_spaces(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())
    monkeypatch.setattr("bibr.presets.PresetManager.list_presets", lambda self: ["test"])
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)
    demo = local_app.create_local_demo(mode="standard", presets_enabled=True)

    assert demo.zerogpu_enabled is zerogpu
    assert demo.fns
    assert all(fn.api_visibility == "private" for fn in demo.fns.values())
    api = demo.get_api_info(all_endpoints=True)
    assert not api["named_endpoints"] and not api["unnamed_endpoints"]


def test_zerogpu_never_renders_the_previous_upload_after_a_worker_failure(monkeypatch):
    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    _fake_spaces(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())
    demo = local_app.create_local_demo(mode="standard")
    handlers = demo.fns.values()
    workers = [f for f in handlers if f.fn is local_app._extract_paper_for_zerogpu]
    renderers = [f for f in handlers if getattr(f.fn, "__name__", "") == "_render_zerogpu_result"]
    assert len(workers) == len(renderers) == 2  # Extract and Try a sample paper
    assert {f.trigger_after for f in renderers} == {f._id for f in workers}
    assert all(f.trigger_only_on_success for f in renderers)

    state = workers[0].outputs[0]
    picker = next(b for b in demo.blocks.values() if isinstance(b, gr.File))
    for event in ("upload", "clear"):
        handler = next(f for f in handlers if (picker._id, event) in f.targets)
        assert state in handler.outputs and handler.fn()[state] is None
    sample = next(f for f in handlers if getattr(f.fn, "__name__", "") == "_select_sample")
    assert state in sample.outputs and sample.fn()[state] is None


def test_zerogpu_hardware_alone_keeps_the_warm_cpu_pipeline(monkeypatch):
    # ZeroGPU reloads every model in a new worker per request, so the hardware
    # alone must not switch the demo off its loaded pipeline.
    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    decorated = _fake_spaces(monkeypatch)

    async def _unused(_path, _progress):
        raise AssertionError("no paper is read while the page is built")

    demo, handler = _demo_with(monkeypatch, _unused)

    assert demo.zerogpu_enabled is False
    assert decorated == []
    assert handler.__name__ == "_process_file"


@pytest.mark.parametrize("value", ["maybe", "2", "warm"])
def test_invalid_warmup_flag_fails_fast(monkeypatch, capsys, value):
    monkeypatch.setenv("DEMO_WARMUP", value)
    with pytest.raises(ValueError, match="DEMO_WARMUP must be a boolean"):
        local_app.create_local_demo(mode="standard")

    monkeypatch.setattr(sys, "argv", ["bibr demo"])
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 1
    assert "DEMO_WARMUP must be a boolean" in capsys.readouterr().err


def _recording_pipeline(monkeypatch, *, fail: bool = False) -> list[tuple]:
    """Stand in for LocalPipeline; the list records each construction, run and close."""
    events: list[tuple] = []

    class _Pipeline:
        def __init__(self, **kwargs):
            events.append(("init", kwargs))
            self.ocr_backend = kwargs.get("ocr_backend") or "text-layer"
            self.mode = "standard"
            self.llm_backend = None

        async def process_file(self, path, progress=None):
            events.append(("run", Path(path).name, Path(path).read_bytes()[:5]))
            if fail:
                raise RuntimeError("no model for you")
            return {}

        async def aclose(self):
            events.append(("close",))

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    return events


async def test_warmup_warms_the_demo_pipeline_directly(monkeypatch):
    # Called from a running event loop, as a test or a notebook does: sync warm-up
    # warms the demo's own pipeline in place without creating or closing a throwaway one.
    monkeypatch.setenv("DEMO_WARMUP", "true")
    monkeypatch.setenv("OCR_BACKEND", "anthropic")
    events = _recording_pipeline(monkeypatch)

    demo = local_app.create_local_demo(mode="standard", memory_mode="balanced")

    inits = [kwargs for kind, kwargs in (e for e in events if e[0] == "init")]
    assert len(inits) == 1  # only the demo's own pipeline (no throwaway clone)
    assert [e for e in events if e[0] != "init"] == [
        ("run", "sample_paper.pdf", b"%PDF-"),
    ]
    assert demo.warm_up_seconds is not None and demo.warm_up_seconds >= 0
    assert demo.warmup_done.is_set()
    # Nothing is left to load, so the page shows no first-run notice.
    assert demo.first_run_notice == ""


@pytest.mark.parametrize("refs", ["ner", "off"])
async def test_warmup_direct_resource_manager_loads_models_in_place(monkeypatch, refs):
    """Real pipelines (with _resources) warm every Standard model directly without unloading."""
    from bibr.pipeline.context import RunConfig

    monkeypatch.setenv("DEMO_WARMUP", "true")
    called: list[str] = []

    class _RM:
        def ensure_layout(self):
            called.append("layout")

        def ensure_segmenter(self):
            called.append("segmenter")

        def ensure_front_role(self):
            called.append("front_role")

        async def start_classifiers(self):
            called.append("classifiers")

        def preload_standard_models(self, *, config, text_layer_route: bool = False):
            called.append(f"preload:{config.mode}:{config.ref_parse_strategy}:{text_layer_route}")

    class _Pipeline:
        def __init__(self, **kwargs):
            self.ocr_backend = "text-layer"
            self.mode = "standard"
            self.llm_backend = None
            self.settings = bibr.config.GlobalSettings()
            self._config = RunConfig(
                mode=self.mode, ref_parse_strategy=kwargs["ref_parse_strategy"]
            )
            self._resources = _RM()

        async def aclose(self):
            called.append("close")

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    monkeypatch.setattr(
        "bibr.extract.ref_extractor._get_geom_segmenter", lambda _s: called.append("geom")
    )
    monkeypatch.setattr("bibr.extract.ref_extractor._get_geom_tagger", lambda _s: None)
    monkeypatch.setattr("bibr.extract.ref_extractor._get_text_segmenter", lambda _s: None)

    demo = local_app.create_local_demo(mode="standard", memory_mode="balanced", refs=refs)

    assert demo.warm_up_seconds is not None and demo.warm_up_seconds >= 0
    assert set(called) == {
        "layout",
        "segmenter",
        "front_role",
        "classifiers",
        f"preload:standard:{refs}:True",
    } | ({"geom"} if refs == "ner" else set())
    assert "close" not in called


async def test_background_warmup_returns_immediately_and_blocks_first_request_until_ready(
    monkeypatch, tmp_path
):
    import threading

    monkeypatch.setenv("DEMO_WARMUP", "background")
    gate = threading.Event()
    order: list[str] = []
    export = json.loads(FIXTURE.read_text(encoding="utf-8"))

    class _Pipeline:
        def __init__(self, **_kwargs):
            self.ocr_backend = "text-layer"
            self.mode = "standard"
            self.llm_backend = None

        async def process_file(self, path, progress=None):
            if Path(path).name == "sample_paper.pdf":
                order.append("warmup_start")
                gate.wait(timeout=5.0)
                order.append("warmup_done")
                return {}
            order.append("request")
            return export

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard", memory_mode="balanced")

    assert demo.first_run_notice == ""
    assert not demo.warmup_done.is_set()

    handler = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_process_file"
    )
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    seen_progress: list[str] = []

    def _progress(_frac, desc=""):
        seen_progress.append(desc)

    req_task = asyncio.create_task(handler(str(pdf), progress=_progress))
    await asyncio.sleep(0.05)
    gate.set()
    await req_task

    assert order == ["warmup_start", "warmup_done", "request"]
    assert any("Warming up models" in msg for msg in seen_progress)
    assert demo.warmup_done.is_set()
    assert demo.warm_up_seconds is not None


def test_warmup_failure_leaves_the_demo_to_load_on_the_first_paper(monkeypatch, caplog):
    monkeypatch.setenv("DEMO_WARMUP", "true")
    _recording_pipeline(monkeypatch, fail=True)

    with caplog.at_level(logging.WARNING, logger="bibr.demo.local_app"):
        demo = local_app.create_local_demo(mode="standard")

    assert demo.warm_up_seconds is None
    assert "could not load its models ahead of time" in caplog.text
    assert "no model for you" in caplog.text


def test_public_locked_standard_hides_disabled_mode_toggle_and_cli_hint(monkeypatch):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    radios = [b for b in demo.blocks.values() if isinstance(b, gr.Radio)]
    assert len(radios) == 1
    assert radios[0].visible is False
    markdowns = [str(b.value or "") for b in demo.blocks.values() if isinstance(b, gr.Markdown)]
    assert not any("bibr demo --help" in text for text in markdowns)


def test_gradio_progress_reports_layout_pages_and_deduplicates_text_layer_ocr():
    events: list[tuple[float, str]] = []

    def _progress(frac, desc=""):
        events.append((frac, desc))

    tracker = local_app._GradioProgress(_progress, text_layer_only=True, first_run=False)
    tracker.stage_start("layout")
    tracker.layout_progress(3, 10)
    tracker.layout_progress(10, 10)
    tracker.stage_start("native_text")
    tracker.stage_start("ocr")

    assert events[1][1] == "Finding the page layout… (page 3 of 10)"
    assert 0.15 < events[1][0] < events[2][0] <= 0.40
    assert events[3][1] == "Reading the PDF text…"
    assert events[4][1] == "Reading tables and formulas…"


async def test_gradio_progress_propagates_contextvar_from_worker_thread():
    import contextvars

    var: contextvars.ContextVar[str | None] = contextvars.ContextVar("req_id", default=None)
    token = var.set("evt-42")
    seen: list[tuple[str | None, str]] = []

    def _progress(_frac, desc=""):
        seen.append((var.get(), desc))

    try:
        tracker = local_app._GradioProgress(_progress, text_layer_only=True, first_run=False)
    finally:
        var.reset(token)

    # Simulate LayoutDetector invoking layout_progress from a worker thread without contextvars.
    await asyncio.to_thread(tracker.layout_progress, 2, 10)
    await asyncio.sleep(0.01)

    assert seen == [("evt-42", "Finding the page layout… (page 2 of 10)")]


async def test_deferred_background_warmup_waits_until_explicit_start(monkeypatch):
    monkeypatch.setenv("DEMO_WARMUP", "background")
    events = _recording_pipeline(monkeypatch)

    demo = local_app.create_local_demo(mode="standard", memory_mode="balanced", defer_warmup=True)
    await asyncio.sleep(0.02)
    assert [e for e in events if e[0] != "init"] == []
    assert not demo.warmup_done.is_set()

    assert demo.start_background_warmup() is True
    assert demo.start_background_warmup() is False  # idempotent
    await asyncio.to_thread(demo.warmup_done.wait, 5.0)
    assert demo.warmup_done.is_set()
    assert ("run", "sample_paper.pdf", b"%PDF-") in events


def test_warmup_is_off_by_default_and_skipped_with_zerogpu(monkeypatch):
    events = _recording_pipeline(monkeypatch)
    demo = local_app.create_local_demo(mode="standard")
    assert demo.warm_up_seconds is None
    assert [e[0] for e in events] == ["init"]

    # ZeroGPU's serving process must stay model-free for the fork.
    events.clear()
    monkeypatch.setenv("DEMO_WARMUP", "true")
    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    _fake_spaces(monkeypatch)
    demo = local_app.create_local_demo(mode="standard")
    assert demo.zerogpu_enabled is True
    assert demo.warm_up_seconds is None
    assert [e[0] for e in events] == ["init"]


async def test_each_paper_logs_how_long_it_took_without_its_name(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")
    export = json.loads(FIXTURE.read_text(encoding="utf-8"))

    async def _ok(_path, _progress, *, content):
        return export

    _demo, handler = _demo_with(monkeypatch, _ok)
    secret = tmp_path / "Private_Draft.pdf"
    secret.write_bytes(b"%PDF-1.4 stand-in")

    with caplog.at_level(logging.INFO, logger="bibr.demo.local_app"):
        await handler(str(secret), progress=_no_progress)

    assert "uploaded .pdf file: extracted in " in caplog.text
    assert "Private_Draft" not in caplog.text


async def test_zerogpu_opt_in_wires_the_gradio_handler(monkeypatch, tmp_path, caplog):
    import types

    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    monkeypatch.setenv("DEMO_ZEROGPU_DURATION", "90")
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")

    decorated: list[tuple[int, object]] = []

    def fake_gpu(*, duration: int = 60):
        def _wrap(fn):
            decorated.append((duration, fn))

            def _decorated(*args, **kwargs):
                return fn(*args, **kwargs)

            _decorated.__wrapped__ = fn
            _decorated._is_fake_zerogpu = True
            return _decorated

        return _wrap

    fake_spaces = types.ModuleType("spaces")
    fake_spaces.GPU = fake_gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spaces", fake_spaces)

    init_kwargs: list[dict] = []

    class _Pipeline:
        def __init__(self, **kwargs):
            init_kwargs.append(kwargs)
            self.ocr_backend = "text-layer"
            self.mode = "standard"
            self.llm_backend = None

        async def process_file(self, path, progress=None, *, content):
            raise RuntimeError(f"boom on {path}")

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard")

    assert demo.zerogpu_enabled is True
    assert init_kwargs[0]["memory_mode"] == "balanced"
    assert decorated == [(90, local_app._extract_paper_for_zerogpu)]
    gpu_fns = [f.fn for f in demo.fns.values() if getattr(f.fn, "_is_fake_zerogpu", False)]
    assert len(gpu_fns) == 2  # run_btn.click and sample_loaded.success

    render_fn = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_render_zerogpu_result"
    )
    secret = tmp_path / "Private_Draft.pdf"
    secret.write_bytes(b"%PDF-1.4 stand-in")
    # Gradio runs sync handlers in a worker thread (and ZeroGPU in a child process).
    payload = await asyncio.to_thread(
        gpu_fns[0], str(secret), {"mode": "standard", "memory_mode": "balanced", "redact": True}
    )

    with caplog.at_level(logging.ERROR, logger="bibr.demo.local_app"):
        updates = await render_fn(str(secret), payload)

    assert "Private_Draft.pdf" not in caplog.text
    assert "uploaded .pdf file" in caplog.text
    assert "boom on upload.pdf" in caplog.text
    assert "Private_Draft.pdf" in _card(updates)


async def test_zerogpu_does_not_show_a_paper_that_is_no_longer_chosen(monkeypatch, tmp_path):
    """A GPU worker runs to its end, so its result has to be checked against the page."""
    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    _fake_spaces(monkeypatch)

    class _Pipeline:
        ocr_backend = "text-layer"
        mode = "standard"
        llm_backend = None

        def __init__(self, **_kwargs):
            pass

        async def process_file(self, path, progress=None):
            raise ProcessingError("no text", error_code="scan_needs_ocr", failed_stage="ocr")

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard")
    render = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_render_zerogpu_result"
    )
    first, second = tmp_path / "first.pdf", tmp_path / "second.pdf"
    for paper in (first, second):
        paper.write_bytes(b"%PDF-1.4 stand-in")
    payload = await asyncio.to_thread(local_app._extract_paper_for_zerogpu, str(first), {})

    assert "This PDF is a scan" in _card(await render(str(first), payload))
    assert await render(str(second), payload) == gr.skip()
    assert await render(None, payload) == gr.skip()


async def test_zerogpu_does_not_offer_a_mode_switch_that_its_worker_ignores(monkeypatch):
    """The GPU worker runs in the mode of the start: a page switched to Standard would
    still send papers to the LLM."""
    from bibr.config import GlobalSettings

    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    _fake_spaces(monkeypatch)
    settings = GlobalSettings()
    settings.GOOGLE_API_KEY = "test-key"
    monkeypatch.setattr("bibr.config.Settings", settings)

    class _Pipeline:
        ocr_backend = "text-layer"
        llm_backend = "cloud"

        def __init__(self, *, mode=None, **_kwargs):
            self.mode = mode or "standard"

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="xl")
    radio = next(b for b in demo.blocks.values() if isinstance(b, gr.Radio))
    config = next(
        b.value for b in demo.blocks.values() if isinstance(b, gr.State) and b.value is not None
    )
    assert config["mode"] == "xl"
    assert radio.value == "xl"
    assert radio.interactive is False
    assert "GPU" in radio.info
    for load in [f for f in demo.fns.values() if (demo._id, "load") in f.targets]:
        assert (await load.fn())[radio].interactive is False


async def test_zerogpu_disables_preset_dropdown(monkeypatch, tmp_path):
    """The GPU worker uses its startup config, so preset switching must be disabled on ZeroGPU."""
    from bibr.config import GlobalSettings
    from bibr.presets import PresetManager

    monkeypatch.setenv("DEMO_ZEROGPU", "true")
    _fake_spaces(monkeypatch)
    settings = GlobalSettings()
    settings.GOOGLE_API_KEY = "test-key"
    original_provider = settings.llm.provider
    monkeypatch.setattr("bibr.config.Settings", settings)

    manager = PresetManager(tmp_path / "presets")
    manager.save("groq", {"LLM_BACKEND": "cloud", "LLM_PROVIDER": "groq"})
    monkeypatch.setenv("BIBR_PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)

    class _Pipeline:
        ocr_backend = "text-layer"
        llm_backend = "cloud"

        def __init__(self, *, mode=None, **_kwargs):
            self.mode = mode or "standard"

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard", presets_enabled=True)
    dropdown = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown))
    assert dropdown.interactive is False
    assert "ZeroGPU" in (dropdown.info or "")
    for load in [f for f in demo.fns.values() if (demo._id, "load") in f.targets]:
        assert (await load.fn())[dropdown]["interactive"] is False

    # Even a direct handler call must not mutate Settings or swap the pipeline under ZeroGPU.
    switch = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_switch_preset"
    )
    await switch("groq")
    assert settings.llm.provider == original_provider

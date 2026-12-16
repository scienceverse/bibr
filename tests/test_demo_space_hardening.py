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

        async def process_file(self, path, progress=None):
            return await process_file(path, progress)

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
    assert "try.bibr.org" in demo.public_notice
    notice = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Markdown) and "bibr-public-notice" in (b.elem_classes or [])
    )
    assert notice.value == demo.public_notice


def test_public_notice_supports_custom_markdown(monkeypatch):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "Custom warning: public papers only.")
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", lambda **_: object())

    demo = local_app.create_local_demo(mode="standard")

    assert demo.public_notice == "Custom warning: public papers only."


async def test_public_notice_redacts_filenames_in_server_logs(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("DEMO_PUBLIC_NOTICE", "true")

    async def fail(_path, _progress):
        raise RuntimeError("unexpected failure")

    _demo, handler = _demo_with(monkeypatch, fail)
    secret = tmp_path / "Confidential_Review_2026.pdf"
    secret.write_bytes(b"%PDF-1.4 stand-in")

    with caplog.at_level(logging.INFO, logger="bibr.demo.local_app"):
        updates = await handler(str(secret), progress=_no_progress)

    assert "Confidential_Review_2026.pdf" not in caplog.text
    assert "uploaded .pdf file" in caplog.text
    # The user's own browser card still identifies the file they uploaded.
    assert "Confidential_Review_2026.pdf" in _card(updates)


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


async def test_warmup_reads_the_sample_before_the_page_is_served(monkeypatch):
    # Called from a running event loop, as a test or a notebook does: the warm-up
    # runs on a loop of its own, on a pipeline of its own.
    monkeypatch.setenv("DEMO_WARMUP", "true")
    monkeypatch.setenv("OCR_BACKEND", "anthropic")
    events = _recording_pipeline(monkeypatch)

    demo = local_app.create_local_demo(mode="standard", memory_mode="balanced")

    inits = [kwargs for kind, kwargs in (e for e in events if e[0] == "init")]
    assert len(inits) == 2  # the demo's pipeline, then the warm-up's own
    # The warm-up never calls an OCR service, whatever the demo is set to use.
    assert inits[1]["ocr_backend"] == "text-layer"
    assert inits[1]["mode"] == "standard"
    assert inits[1]["memory_mode"] == "balanced"
    assert [e for e in events if e[0] != "init"] == [
        ("run", "sample_paper.pdf", b"%PDF-"),
        ("close",),
    ]
    assert demo.warm_up_seconds is not None and demo.warm_up_seconds >= 0
    # Nothing is left to load, so the page shows no first-run notice.
    assert demo.first_run_notice == ""


def test_warmup_failure_leaves_the_demo_to_load_on_the_first_paper(monkeypatch, caplog):
    monkeypatch.setenv("DEMO_WARMUP", "true")
    events = _recording_pipeline(monkeypatch, fail=True)

    with caplog.at_level(logging.WARNING, logger="bibr.demo.local_app"):
        demo = local_app.create_local_demo(mode="standard")

    assert demo.warm_up_seconds is None
    assert ("close",) in events
    assert "could not load its models ahead of time" in caplog.text
    assert "no model for you" in caplog.text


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

    async def _ok(_path, _progress):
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

        async def process_file(self, _path, progress=None):
            raise RuntimeError("boom")

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard")

    assert demo.zerogpu_enabled is True
    assert init_kwargs[0]["memory_mode"] == "balanced"
    assert decorated == [(90, local_app._extract_paper_for_zerogpu)]
    gpu_fns = [f.fn for f in demo.fns.values() if getattr(f.fn, "_is_fake_zerogpu", False)]
    assert len(gpu_fns) == 2  # run_btn.click and sample_btn.click.then

    render_fn = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_render_zerogpu_result"
    )
    secret = tmp_path / "Private_Draft.pdf"
    secret.write_bytes(b"%PDF-1.4 stand-in")
    # Gradio runs sync handlers in a worker thread (and ZeroGPU in a child process).
    payload = await asyncio.to_thread(
        gpu_fns[0], str(secret), {"mode": "standard", "memory_mode": "balanced"}
    )

    with caplog.at_level(logging.ERROR, logger="bibr.demo.local_app"):
        updates = await render_fn(str(secret), payload)

    assert "Private_Draft.pdf" not in caplog.text
    assert "uploaded .pdf file" in caplog.text
    assert "boom" in caplog.text
    assert "Private_Draft.pdf" in _card(updates)

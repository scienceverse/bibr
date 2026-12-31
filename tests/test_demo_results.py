"""What the web demo shows for a finished run, and for every kind of failure.

The click handler is driven directly with a stand-in pipeline, so no model
loads: a run that raises must end in an explanation on the page (not only a
toast, not a traceback), and a run that succeeds must fill the paper card,
the notes and the downloads.
"""

import asyncio
import json
import threading
import zipfile
from html import unescape
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")  # demo is gated behind gradio
if not hasattr(gr, "Blocks"):
    pytest.skip("gradio not fully installed", allow_module_level=True)

import bibr.config
import bibr.demo.local_app as local_app
from bibr.exceptions import ProcessingError, UpstreamServiceError

FIXTURE = Path(__file__).parent / "fixtures" / "inspect_full_export.json"


@pytest.fixture
def export() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def _demo_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    # Gradio would otherwise report each new Blocks to its maintainers.
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.delenv("DEMO_CACHE_TTL_SECONDS", raising=False)
    monkeypatch.delenv("DEMO_MAX_FILE_SIZE_MB", raising=False)
    section = bibr.config.Settings.cache
    original = section.ocr
    was_explicit = "ocr" in section.model_fields_set
    yield
    section.ocr = original
    if not was_explicit:
        section.model_fields_set.discard("ocr")


def _demo_with(monkeypatch, process_file, *, ocr_backend="text-layer", on_close=None):
    """A demo whose pipeline runs *process_file*; returns (demo, click handler)."""

    class _Pipeline:
        def __init__(self, **_kwargs):
            self.ocr_backend = ocr_backend
            self.mode = "standard"
            self.llm_backend = None

        async def process_file(self, path, progress=None):
            return await process_file(path, progress)

        async def aclose(self):
            if on_close is not None:
                on_close()

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard")
    handler = next(
        f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_process_file"
    )
    return demo, handler


def _by_label(demo, updates: dict) -> dict:
    """The handler's updates keyed by component type and label, for readable asserts."""
    keyed = {}
    for component, value in updates.items():
        label = getattr(component, "label", None) or getattr(component, "value", None)
        keyed[(type(component).__name__, str(label)[:40])] = value
    return keyed


def _card(demo, updates: dict) -> str:
    """The result card's HTML, with entities decoded so asserts read as the page does."""
    card = next(c for c in updates if "bibr-result" in (c.elem_classes or []))
    return unescape(updates[card])


def _paper(tmp_path, name="paper.pdf") -> str:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4 stand-in")
    return str(path)


def _no_progress(*_args, **_kwargs):
    return None


async def _run(handler, path):
    return await handler(path, progress=_no_progress)


async def test_a_scanned_pdf_is_explained_on_the_page(monkeypatch, tmp_path, _demo_env):
    async def scanned(_path, _progress):
        raise ProcessingError(
            "no usable text layer ... needs an OCR route: --ocr anthropic ...",
            error_code="scan_needs_ocr",
            failed_stage="ocr",
        )

    demo, handler = _demo_with(monkeypatch, scanned)
    updates = await _run(handler, _paper(tmp_path, "scan.pdf"))
    card = _card(demo, updates)

    assert 'class="bibr-error"' in card
    assert "This PDF is a scan" in card
    assert "scan.pdf" in card
    # The restart option names the flag; bibr's own message (with its flags) does not show.
    assert "bibr demo --ocr anthropic" in card
    assert "--ocr paddle" not in card
    assert "https://bibr.org/guides/demo/#scanned-pdfs" in card
    assert "https://colab.research.google.com" in card
    tabs = next(c for c in updates if isinstance(c, gr.Tabs))
    assert updates[tabs].visible is False  # no stale results beside the error


async def test_a_corrupt_file_is_explained_on_the_page(monkeypatch, tmp_path, _demo_env):
    async def corrupt(_path, _progress):
        raise ProcessingError(
            "File appears to be corrupted or unreadable",
            error_code="corrupted_file",
            failed_stage="validate",
        )

    demo, handler = _demo_with(monkeypatch, corrupt)
    card = _card(demo, await _run(handler, _paper(tmp_path, "notes.pdf")))

    assert "couldn't open this file" in card
    assert "renamed to .pdf" in card


async def test_an_unexpected_error_is_explained_and_logged(
    monkeypatch, tmp_path, _demo_env, caplog
):
    async def boom(_path, _progress):
        raise RuntimeError("internal detail /home/someone/models")

    demo, handler = _demo_with(monkeypatch, boom)
    card = _card(demo, await _run(handler, _paper(tmp_path)))

    assert "Something went wrong" in card
    assert "/home/someone" not in card  # the detail stays in the log
    assert any("internal detail" in (r.exc_text or "") for r in caplog.records)


async def test_an_outage_is_not_blamed_on_the_paper(monkeypatch, tmp_path, _demo_env):
    async def down(_path, _progress):
        raise UpstreamServiceError("OCR", "connection refused")

    demo, handler = _demo_with(monkeypatch, down)
    card = _card(demo, await _run(handler, _paper(tmp_path)))

    assert "didn't respond" in card
    assert "not a problem with your paper" in card


async def test_no_file_asks_for_one(monkeypatch, _demo_env):
    async def never(_path, _progress):
        raise AssertionError("must not run")

    demo, handler = _demo_with(monkeypatch, never)
    card = _card(demo, await _run(handler, None))

    assert "Choose a paper first" in card
    assert "Try a sample paper" in card


async def test_a_file_over_the_limit_is_explained(monkeypatch, tmp_path, _demo_env):
    monkeypatch.setenv("DEMO_MAX_FILE_SIZE_MB", "1")

    async def never(_path, _progress):
        raise AssertionError("must not run")

    demo, handler = _demo_with(monkeypatch, never)
    big = tmp_path / "big.pdf"
    big.write_bytes(b"0" * (1024 * 1024 + 1))
    card = _card(demo, await _run(handler, str(big)))

    assert "too large" in card
    assert "up to 1 MB" in card


async def test_a_finished_run_fills_the_card_notes_and_downloads(
    monkeypatch, tmp_path, _demo_env, export
):
    export["table"][0]["contents"] = [["Group", "β"], ["A", "-0.12*"]]

    async def done(_path, _progress):
        return export

    demo, handler = _demo_with(monkeypatch, done)
    updates = await _run(handler, _paper(tmp_path))
    card = _card(demo, updates)

    assert "Deep Learning for Something Great" in card
    assert 'href="https://doi.org/10.1234/example.5678"' in card
    assert "2 references" in card
    assert "2 in-text citations" in card  # the third xref is a table mention

    buttons = {b.label: updates[b] for b in updates if isinstance(b, gr.DownloadButton)}
    shown = {
        label: Path(u.value["path"] if isinstance(u.value, dict) else u.value)
        for label, u in buttons.items()
        if u.visible
    }
    assert set(shown) >= {
        "Download JSON",
        "BibTeX",
        "RIS",
        "Parquet (.zip)",
        "Download these tables as CSV (.zip)",
        "Download these statistics as CSV",
    }
    for path in shown.values():
        assert path.is_relative_to(tmp_path / "gradio")  # served in place, deleted by Gradio
    assert json.loads(shown["Download JSON"].read_text(encoding="utf-8")) == export
    assert shown["BibTeX"].read_text(encoding="utf-8").count("@") == 2
    assert shown["RIS"].read_text(encoding="utf-8").count("TY  - ") == 2
    with zipfile.ZipFile(shown["Parquet (.zip)"]) as zf:
        assert "bib.parquet" in zf.namelist()
    with zipfile.ZipFile(shown["Download these tables as CSV (.zip)"]) as zf:
        assert zf.namelist() == ["table_1.csv"]
        # With the mark that makes Excel read it as UTF-8.
        assert zf.read("table_1.csv").decode() == "\ufeffGroup,β\r\nA,-0.12*\r\n"
    statistics = shown["Download these statistics as CSV"].read_bytes().decode("utf-8-sig")
    assert statistics.splitlines()[1].endswith("t,28,=,2.3,t(28) = 2.3,This is sentence four.")

    tabs = next(c for c in updates if isinstance(c, gr.Tabs))
    assert updates[tabs].visible is True


async def test_a_paper_without_statistics_has_no_statistics_to_download(
    monkeypatch, tmp_path, _demo_env, export
):
    export["stat"] = []

    async def done(_path, _progress):
        return export

    demo, handler = _demo_with(monkeypatch, done)
    updates = await _run(handler, _paper(tmp_path))
    button = next(
        b
        for b in updates
        if isinstance(b, gr.DownloadButton) and b.label == "Download these statistics as CSV"
    )
    assert updates[button].visible is False


async def test_a_new_upload_clears_the_last_results(monkeypatch, _demo_env):
    async def never(_path, _progress):
        raise AssertionError("must not run")

    demo, _handler = _demo_with(monkeypatch, never)
    file_input = next(b for b in demo.blocks.values() if isinstance(b, gr.File))
    run = next(b for b in demo.blocks.values() if isinstance(b, gr.Button) and b.value == "Extract")
    assert run.interactive is False
    upload = next(f.fn for f in demo.fns.values() if (file_input._id, "upload") in f.targets)
    clear = next(f.fn for f in demo.fns.values() if (file_input._id, "clear") in f.targets)
    updates = upload()

    assert updates[run].interactive is True
    assert clear()[run].interactive is False
    assert "Ready" in _card(demo, updates)
    tabs = next(c for c in updates if isinstance(c, gr.Tabs))
    assert updates[tabs].visible is False
    assert all(updates[b].visible is False for b in updates if isinstance(b, gr.DownloadButton))


def test_the_sample_paper_is_copied_where_gradio_serves_it(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))

    path = Path(local_app._copy_sample_paper())

    assert path.name == "sample_paper.pdf"
    assert path.is_relative_to(tmp_path / "gradio")
    assert path.read_bytes().startswith(b"%PDF")


def test_progress_says_the_text_layer_is_read_and_models_load_on_the_first_run():
    seen = []

    def progress(frac, desc=""):
        seen.append(desc)

    first = local_app._GradioProgress(progress, text_layer_only=True, first_run=True)
    first.stage_start("ocr")
    first.stage_start("core_checkpoint")  # an internal step keeps the last label
    later = local_app._GradioProgress(progress, text_layer_only=False)
    later.stage_start("ocr")

    assert seen[0].startswith("Reading the PDF text")
    assert "first paper: loading models" in seen[0]
    assert len(seen) == 2
    assert seen[1] == "Reading the text with OCR…"


def test_notes_put_warnings_in_plain_words(export):
    export["extraction"]["warnings"] = [
        {
            "code": "LLM_SKIPPED",
            "message": "Lite mode made no LLM calls. Not produced: author roles; "
            "statistics in 4 sentences left to the regex pass.",
        },
        {"code": "TEXT_LAYER_TABLE_REBUILT", "message": "2 table(s) were rebuilt"},
        {"code": "FRONT_TAGGER_FLAGGED", "message": "low_confidence_authors"},
        {"code": "REF_SEG_MERGE_SPLIT", "message": "split merged reference strings"},
        {"code": "REF_SEG_REGION_RECOVERY", "message": "recovered 3 segment(s)"},
    ]
    export["extraction"]["validation"] = {
        "issues": [
            {"code": "VAL_ABSTRACT_SUSPECT", "severity": "warning", "message": "x"},
            {
                "code": "VAL_TABLE_SUSPECT",
                "severity": "warning",
                "message": "check Table 2 (page 5) against the PDF: some values may be misplaced",
            },
        ]
    }

    notes = local_app._build_notes_md(export)

    assert "standard mode" in notes
    assert "author roles" in notes
    assert "regex" not in notes
    assert "merged or multi-line cells" in notes
    assert "the authors, the affiliations and the abstract" in notes
    assert "- Check Table 2 (page 5) against the PDF: some values may be misplaced." in notes
    assert "2 more technical notes" in notes
    assert "REF_SEG" not in notes


@pytest.mark.parametrize(
    ("reasons", "fields"),
    [
        ("low_confidence_title", "the title"),
        ("affiliations_unlinked", "the affiliations"),
        ("untagged_byline_word", "the authors and the affiliations"),
        (
            "short_abstract, low_confidence_authors",
            "the authors, the affiliations and the abstract",
        ),
    ],
)
def test_a_flagged_title_page_names_the_fields_in_doubt(export, reasons, fields):
    message = f"the front-matter tagger's answer was taken despite: {reasons}"
    export["extraction"]["warnings"] = [{"code": "FRONT_TAGGER_FLAGGED", "message": message}]
    export["extraction"]["validation"] = {"issues": []}

    notes = local_app._build_notes_md(export)

    assert notes == f"- bibr is less sure of {fields}; check them against the paper."


def test_status_summary_is_plain_words():
    standard = local_app._build_status_summary("text-layer", "standard", None)
    assert "Standard mode" in standard
    assert "selectable text" in standard
    cloud_ocr = local_app._build_status_summary("anthropic", "standard", None)
    assert "Page images are sent to" in cloud_ocr
    assert "anthropic" in cloud_ocr
    for backend in ("paddle-http", "glm-http", "serve-http"):
        server_ocr = local_app._build_status_summary(backend, "standard", None)
        assert "Page images are sent to the configured OCR server" in server_ocr
    xl = local_app._build_status_summary("glm-mlx", "xl", "cloud")
    assert "XL mode" in xl
    assert "sent to it" in xl
    assert "Scanned pages are read with OCR" in xl
    assert "this machine" in local_app._build_status_summary("glm-mlx", "xl", "llama-cpp")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"doi": "10.1/x"}, "10.1_x"),
        (
            {"title": "Quality of relationship-building in low-threshold addiction and mental"},
            "Quality_of_relationship-building_in_low-threshold_addiction",
        ),
        ({}, "bibr"),
    ],
)
def test_download_names_cut_at_a_word(raw, expected):
    assert local_app._slug({"metadata": raw}) == expected


def test_the_pipeline_closes_on_the_loop_its_runs_used(monkeypatch, tmp_path, _demo_env, export):
    """Its batchers belong to that loop; closing on a new one ended Ctrl-C in a traceback."""
    closed_on = []

    async def done(_path, _progress):
        return export

    demo, handler = _demo_with(
        monkeypatch, done, on_close=lambda: closed_on.append(asyncio.get_running_loop())
    )
    # Gradio runs the handlers on its server's loop, in another thread.
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        asyncio.run_coroutine_threadsafe(_run(handler, _paper(tmp_path)), loop).result(30)
        demo.close_pipeline(timeout=10)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()

    assert closed_on == [loop]


def test_before_any_run_the_pipeline_closes_on_a_new_loop(monkeypatch, _demo_env):
    closed = []

    async def never(_path, _progress):
        raise AssertionError("must not run")

    demo, _handler = _demo_with(monkeypatch, never, on_close=lambda: closed.append(True))
    demo.close_pipeline()

    assert closed == [True]


def test_presets_with_none_saved_say_how_to_save_one(monkeypatch, _demo_env):
    """``--presets`` with nothing saved used to show nothing at all."""
    monkeypatch.setattr("bibr.presets.PresetManager.list_presets", lambda self: [])

    class _Pipeline:
        def __init__(self, **_kwargs):
            self.ocr_backend = "text-layer"

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    demo = local_app.create_local_demo(mode="standard", presets_enabled=True)

    texts = [b.value or "" for b in demo.blocks.values() if isinstance(b, gr.Markdown)]
    assert any("bibr preset save NAME" in t for t in texts)
    assert not any(isinstance(b, gr.Dropdown) for b in demo.blocks.values())


def test_first_run_notice_mentions_downloads_when_models_are_uncached(monkeypatch):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: False)
    pending = [
        ("layout", "scienceverse/bibr-layout-onnx", "will download (~0.13 GB)"),
        ("sentence", "segment-any-text/sat-6l-sm", "will download (~0.45 GB)"),
    ]
    cold = local_app._build_first_run_notice(pending, warm=False)
    assert "First paper takes longer" in cold
    assert "2 models" in cold
    assert "580 MB" in cold

    cached = local_app._build_first_run_notice([], warm=False)
    assert "First paper takes longer" in cached
    assert "models load into memory" in cached

    assert local_app._build_first_run_notice(pending, warm=True) == ""

    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)
    offline = local_app._build_first_run_notice(pending, warm=False)
    assert "HF_HUB_OFFLINE" in offline
    assert "bibr models download" in offline


def test_progress_says_downloading_and_loading_on_cold_first_run():
    seen = []

    def progress(_frac, desc=""):
        seen.append(desc)

    cold = local_app._GradioProgress(
        progress, text_layer_only=True, first_run=True, downloading=True
    )
    cold.stage_start("ocr")
    assert "downloading and loading models" in seen[0]


async def test_first_run_notice_hides_after_first_successful_paper(
    monkeypatch, tmp_path, _demo_env, export
):
    monkeypatch.setattr(
        local_app,
        "_pending_demo_downloads",
        lambda *_a, **_k: [("layout", "scienceverse/bibr-layout-onnx", "will download (~0.13 GB)")],
    )

    async def done(_path, _progress):
        return export

    demo, handler = _demo_with(monkeypatch, done)
    notice = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Markdown) and "bibr-notice" in (b.elem_classes or [])
    )
    assert notice.visible is True
    assert "downloads 1 model" in (notice.value or "")

    updates = await _run(handler, _paper(tmp_path))
    assert updates[notice].visible is False
    assert updates[notice].value == ""


def test_demo_renders_inline_formatting_and_escapes_disallowed_html(export):
    export["metadata"]["title"] = "Effect of H2O on p < 0.05"
    export["metadata"]["title_formatted"] = (
        "Effect of H<sub>2</sub>O on <i>p</i> &lt; 0.05<script>alert(1)</script>"
    )
    export["metadata"]["abstract"] = "We tested E. coli at 10^-3 M."
    export["metadata"]["abstract_formatted"] = (
        "We tested <i>E. coli</i> at 10<sup>-3</sup> M. <img src=x onerror=alert(1)>"
    )
    export["text"][0]["text"] = "Bold italic x^2."
    export["text"][0]["formatted"] = "<b><i>Bold italic</i></b> x<sup>2</sup>."

    parsed = local_app._parse_json_response(export)
    card_html = local_app._build_paper_card_html(parsed)
    text_html = local_app._build_text_html(parsed)

    assert "Effect of H<sub>2</sub>O on <i>p</i> &lt; 0.05" in card_html
    assert "<script>" not in card_html
    assert "&lt;script&gt;" in card_html
    assert "<i>E. coli</i> at 10<sup>-3</sup> M." in card_html
    assert "<img " not in card_html
    assert "<b><i>Bold italic</i></b> x<sup>2</sup>." in text_html


# --- the settings on the page and the settings in use ------------------------------


@pytest.fixture
def _switchable_demo(monkeypatch, _demo_env):
    """Makes a demo with an LLM configured, so its page can switch modes; and its runs."""
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.GOOGLE_API_KEY = "test-key"
    settings.pipeline.mode = "standard"
    monkeypatch.setattr("bibr.config.Settings", settings)
    runs: list[tuple[str, str]] = []

    class _Pipeline:
        def __init__(self, *, mode=None, llm_backend=None, **_kwargs):
            self.mode = mode or settings.pipeline.mode
            self.ocr_backend = "text-layer"
            self.llm_backend = llm_backend or settings.llm.backend

        async def process_file(self, path, progress=None):
            runs.append((Path(path).name, self.mode))
            raise ProcessingError("no text", error_code="scan_needs_ocr", failed_stage="ocr")

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    return local_app.create_local_demo, runs


def _handlers(demo, name: str) -> list:
    return [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name]


def _mode_radio(demo):
    return next(b for b in demo.blocks.values() if isinstance(b, gr.Radio))


def _status_line(demo):
    return next(
        b for b in demo.blocks.values() if "bibr-status" in (getattr(b, "elem_classes", None) or [])
    )


def _settings_panel(demo):
    return next(
        b for b in demo.blocks.values() if str(getattr(b, "value", "")).startswith("- **Mode")
    )


def _version_state(demo):
    return next(
        b for b in demo.blocks.values() if isinstance(b, gr.State) and isinstance(b.value, int)
    )


async def _reload(demo) -> dict:
    """What a page gets when it is opened again."""
    loads = [f for f in demo.fns.values() if (demo._id, "load") in f.targets]
    assert loads, "a reloaded page keeps what it was built with"
    shown = {}
    for load in loads:
        shown.update(await load.fn())
        assert set(shown) <= set(load.outputs)
        # It must not take a place in a queue that DEMO_QUEUE_MAX_SIZE keeps short.
        assert load.queue is False
    return shown


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("https://user:pass-word@host.example/v1?key=abc", "https://host.example/v1"),
        ("user:pass-word@host.example:8000/v1", "host.example:8000/v1"),
        ("http://user:pa#ss?word@host.example/v1", "http://host.example/v1"),
        ("http://localhost:80x/v1", "http://localhost:80x/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
        ("  ", None),
        (None, None),
    ],
)
def test_the_settings_show_an_address_without_its_password(address, shown):
    assert local_app._display_url(address) == shown


async def test_a_reloaded_page_shows_the_mode_in_use(_switchable_demo):
    """The page is built once with the mode of the start, and every reload gets that copy."""
    demo = _switchable_demo[0]()
    await _handlers(demo, "_on_mode_change")[0].fn("xl")

    shown = await _reload(demo)
    assert shown[_mode_radio(demo)].value == "xl"
    assert shown[_status_line(demo)] == local_app._build_status_summary("text-layer", "xl", "cloud")
    assert "**Mode:** xl" in shown[_settings_panel(demo)]
    assert shown[_version_state(demo)] == 1
    assert any("bibr-notice" in (c.elem_classes or []) for c in shown)


async def test_a_run_is_refused_while_the_page_shows_another_mode(_switchable_demo, tmp_path):
    """Another visitor switched to XL: a page that says "no LLM" must not send a paper to one."""
    create_demo, runs = _switchable_demo
    demo = create_demo()
    radio, panel, ver = _mode_radio(demo), _settings_panel(demo), _version_state(demo)
    extracts = _handlers(demo, "_process_file")
    assert all(f.inputs[1:] == [radio, panel, ver] for f in extracts)
    await _handlers(demo, "_on_mode_change")[0].fn("xl")

    run = extracts[0].fn
    updates = await run(_paper(tmp_path), "standard", panel.value, ver.value, progress=_no_progress)
    assert runs == []
    assert set(updates) <= set(extracts[0].outputs)
    card = _card(demo, updates)
    assert "not read" in card
    assert "Extract" in card
    # The page now shows the mode in use, so the next click is an informed one.
    assert updates[radio].value == "xl"
    assert "**Mode:** xl" in updates[panel]
    assert updates[ver] == 1
    assert updates[_status_line(demo)] == local_app._build_status_summary(
        "text-layer", "xl", "cloud"
    )

    # Standard was chosen, but the paper came first: the switch has yet to happen.
    await run(_paper(tmp_path), "standard", updates[panel], updates[ver], progress=_no_progress)
    assert runs == []

    await run(_paper(tmp_path), "xl", updates[panel], updates[ver], progress=_no_progress)
    assert runs == [("paper.pdf", "xl")]


async def test_a_run_is_refused_after_another_visitor_chose_a_preset(
    monkeypatch, _switchable_demo, tmp_path
):
    """A preset can keep the mode and still send the paper somewhere else."""
    from bibr.presets import PresetManager

    manager = PresetManager(tmp_path / "presets")
    manager.save("google", {"LLM_BACKEND": "cloud", "LLM_PROVIDER": "google"})
    manager.save("groq", {"LLM_BACKEND": "cloud", "LLM_PROVIDER": "groq"})
    monkeypatch.setenv("BIBR_PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)
    bibr.config.Settings.llm.backend = "vllm"
    create_demo, runs = _switchable_demo
    demo = create_demo(mode="xl", llm_backend=None, presets_enabled=True)
    status, panel, ver = _status_line(demo), _settings_panel(demo), _version_state(demo)
    presets = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown))
    assert "running on this machine" in status.value
    extract = _handlers(demo, "_process_file")[0]
    choose = _handlers(demo, "_switch_preset")[0].fn

    shown = panel.value
    shown_ver = ver.value
    for preset in ("google", "groq"):
        await choose(preset)
        updates = await extract.fn(_paper(tmp_path), "xl", shown, shown_ver, progress=_no_progress)
        assert runs == []
        assert "not read" in _card(demo, updates)
        assert "cloud language model" in updates[status]
        assert updates[presets]["value"] == preset
        shown = updates[panel]
        shown_ver = updates[ver]
        assert f"{preset}/" in shown
    await extract.fn(_paper(tmp_path), "xl", shown, shown_ver, progress=_no_progress)
    assert runs == [("paper.pdf", "xl")]

    # A reload sets the list too. That must not count as a choice, which would drop
    # the loaded models.
    assert (await _reload(demo))[presets]["value"] == "groq"
    monkeypatch.setattr("bibr.demo.local_app._swap_demo_pipeline", None)
    assert await choose("groq") == shown


async def test_a_run_is_refused_after_endpoint_switch_with_identical_provider_and_model(
    monkeypatch, _demo_env, tmp_path
):
    """Switching LLM_BASE_URL, OCR_BASE_URL, or CROSSREF_ENRICH with identical provider/model
    must refuse a stale browser tab."""
    from bibr.config import GlobalSettings
    from bibr.presets import PresetManager

    settings = GlobalSettings()
    settings.llm.api_key = "test-key"
    settings.llm.backend = "cloud"
    settings.llm.provider = "openai"
    settings.llm.model = "gpt-4o-mini"
    settings.llm.base_url = "http://127.0.0.1:8080/v1"
    settings.ocr.backend = "paddle-http"
    settings.OCR_BASE_URL = "http://127.0.0.1:8774"
    settings.crossref.enrich = False
    monkeypatch.setattr("bibr.config.Settings", settings)

    runs: list[tuple[str, str | None, str, bool]] = []

    class _Pipeline:
        def __init__(self, *, mode=None, ocr_backend=None, llm_backend=None, **_kwargs):
            self.mode = mode or "xl"
            self.ocr_backend = ocr_backend or settings.ocr.backend
            self.llm_backend = llm_backend or settings.llm.backend

        async def process_file(self, path, progress=None):
            runs.append(
                (
                    Path(path).name,
                    settings.llm.base_url,
                    settings.OCR_BASE_URL,
                    settings.crossref.enrich,
                )
            )
            raise ProcessingError("no text", error_code="scan_needs_ocr", failed_stage="ocr")

        async def aclose(self):
            return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)

    manager = PresetManager(tmp_path / "presets")
    manager.save(
        "local_ep",
        {
            "LLM_BACKEND": "cloud",
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_BASE_URL": "http://127.0.0.1:8080/v1",
            "OCR_BACKEND": "paddle-http",
            "OCR_BASE_URL": "http://127.0.0.1:8774",
            "CROSSREF_ENRICH": "false",
        },
    )
    manager.save(
        "cloud_ep",
        {
            "LLM_BACKEND": "cloud",
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_BASE_URL": "https://api.external.example/v1",
            "OCR_BACKEND": "paddle-http",
            "OCR_BASE_URL": "http://127.0.0.1:8774",
            "CROSSREF_ENRICH": "false",
        },
    )
    manager.save(
        "remote_ocr",
        {
            "LLM_BACKEND": "cloud",
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_BASE_URL": "https://api.external.example/v1",
            "OCR_BACKEND": "paddle-http",
            "OCR_BASE_URL": "https://ocr.external.example",
            "CROSSREF_ENRICH": "false",
        },
    )
    manager.save(
        "with_crossref",
        {
            "LLM_BACKEND": "cloud",
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_BASE_URL": "https://api.external.example/v1",
            "OCR_BACKEND": "paddle-http",
            "OCR_BASE_URL": "https://ocr.external.example",
            "CROSSREF_ENRICH": "true",
        },
    )
    monkeypatch.setenv("BIBR_PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)

    demo = local_app.create_local_demo(mode="xl", presets_enabled=True)
    panel, ver = _settings_panel(demo), _version_state(demo)
    extract = _handlers(demo, "_process_file")[0].fn
    choose = _handlers(demo, "_switch_preset")[0].fn

    # Tab A starts on local_ep.
    await choose("local_ep")
    tab_a = await _reload(demo)
    stale_panel, stale_ver = tab_a[panel], tab_a[ver]
    assert "http://127.0.0.1:8080/v1" in stale_panel
    assert "http://127.0.0.1:8774" in stale_panel
    assert "**Crossref enrichment:** off" in stale_panel

    # Tab B switches to cloud_ep (identical provider/model, different LLM_BASE_URL).
    await choose("cloud_ep")
    # Refused both with stale version AND even if version were omitted (details check).
    updates = await extract(_paper(tmp_path), "xl", stale_panel, stale_ver, progress=_no_progress)
    assert runs == []
    assert "not read" in _card(demo, updates)
    assert "https://api.external.example/v1" in updates[panel]
    assert updates[ver] > stale_ver
    updates_no_ver = await extract(_paper(tmp_path), "xl", stale_panel, progress=_no_progress)
    assert runs == []
    assert "not read" in _card(demo, updates_no_ver)

    # Even if details somehow matched, a stale version still refuses.
    updates_ver_only = await extract(
        _paper(tmp_path), "xl", updates[panel], stale_ver, progress=_no_progress
    )
    assert runs == []
    assert "not read" in _card(demo, updates_ver_only)

    # Switch OCR_BASE_URL -> refused on previous snapshot.
    prev_panel, prev_ver = updates[panel], updates[ver]
    await choose("remote_ocr")
    updates = await extract(_paper(tmp_path), "xl", prev_panel, prev_ver, progress=_no_progress)
    assert runs == []
    assert "https://ocr.external.example" in updates[panel]

    # Toggle CROSSREF_ENRICH -> refused on previous snapshot.
    prev_panel, prev_ver = updates[panel], updates[ver]
    await choose("with_crossref")
    updates = await extract(_paper(tmp_path), "xl", prev_panel, prev_ver, progress=_no_progress)
    assert runs == []
    assert "**Crossref enrichment:** on" in updates[panel]

    # Clicking Extract again with the refreshed state runs the paper.
    await extract(_paper(tmp_path), "xl", updates[panel], updates[ver], progress=_no_progress)
    assert runs == [
        ("paper.pdf", "https://api.external.example/v1", "https://ocr.external.example", True)
    ]


async def test_preset_then_mode_then_same_preset_does_not_get_stuck(
    monkeypatch, _switchable_demo, tmp_path
):
    """Switching mode after choosing a preset must reset preset_shown so re-selecting the
    same preset works, and empty/None dropdown values normalize to '(current .env)'."""
    from bibr.presets import PresetManager

    manager = PresetManager(tmp_path / "presets")
    manager.save(
        "cloud_xl",
        {
            "PIPELINE_MODE": "xl",
            "LLM_BACKEND": "cloud",
            "LLM_PROVIDER": "google",
        },
    )
    monkeypatch.setenv("BIBR_PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)

    create_demo, _runs = _switchable_demo
    demo = create_demo(presets_enabled=True)
    presets = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown))
    radio = _mode_radio(demo)
    choose = _handlers(demo, "_switch_preset")[0].fn
    switch_mode = _handlers(demo, "_on_mode_change")[0].fn

    # Empty string and None normalize to "(current .env)" without breaking state.
    assert "**Mode:** standard" in await choose("")
    assert "**Mode:** standard" in await choose(None)
    assert (await _reload(demo))[presets]["value"] == "(current .env)"

    # 1. Select preset "cloud_xl" -> demo switches into XL mode.
    status_xl = await choose("cloud_xl")
    assert "**Mode:** xl" in status_xl
    assert (await _reload(demo))[presets]["value"] == "cloud_xl"

    # 2. Switch mode manually to "standard" -> resets preset_shown to None.
    mode_updates = await switch_mode("standard")
    assert mode_updates[radio].value == "standard"
    assert mode_updates[presets]["value"] is None
    assert (await _reload(demo))[presets]["value"] is None

    # 3. Re-select the SAME preset "cloud_xl" -> must re-apply instead of getting stuck!
    status_again = await choose("cloud_xl")
    assert "**Mode:** xl" in status_again
    assert (await _reload(demo))[presets]["value"] == "cloud_xl"
    assert (await _reload(demo))[radio].value == "xl"

    # 4. Clearing the dropdown ("" or None) restores "(current .env)".
    status_restored = await choose("")
    assert "**Mode:** standard" in status_restored
    assert (await _reload(demo))[presets]["value"] == "(current .env)"


async def test_concurrent_preset_changes_serialize_preset_shown(monkeypatch, _demo_env, tmp_path):
    """Concurrent preset switches must not clobber preset_shown out of lock order."""
    import asyncio

    from bibr.config import GlobalSettings
    from bibr.presets import PresetManager

    settings = GlobalSettings()
    settings.GOOGLE_API_KEY = "test-key"
    settings.pipeline.mode = "standard"
    monkeypatch.setattr("bibr.config.Settings", settings)

    entered_first_aclose = asyncio.Event()
    release_first_aclose = asyncio.Event()
    aclose_count = 0

    class _Pipeline:
        def __init__(self, *, mode=None, llm_backend=None, **_kwargs):
            self.mode = mode or "xl"
            self.ocr_backend = "text-layer"
            self.llm_backend = llm_backend or settings.llm.backend
            self.provider = settings.llm.provider

        async def aclose(self):
            nonlocal aclose_count
            aclose_count += 1
            if aclose_count == 1:
                entered_first_aclose.set()
                await release_first_aclose.wait()

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Pipeline)
    manager = PresetManager(tmp_path / "presets")
    manager.save("google", {"LLM_BACKEND": "cloud", "LLM_PROVIDER": "google"})
    manager.save("groq", {"LLM_BACKEND": "cloud", "LLM_PROVIDER": "groq"})
    monkeypatch.setenv("BIBR_PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr("bibr.presets.effective_env_file", lambda: None)

    demo = local_app.create_local_demo(mode="xl", presets_enabled=True)
    presets = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown))
    choose = _handlers(demo, "_switch_preset")[0].fn

    t1 = asyncio.create_task(choose("google"))
    await entered_first_aclose.wait()
    t2 = asyncio.create_task(choose("groq"))
    await asyncio.sleep(0)  # let t2 block on pipeline_lock
    release_first_aclose.set()
    await asyncio.gather(t1, t2)

    assert settings.llm.provider == "groq"
    assert (await _reload(demo))[presets]["value"] == "groq"


# --- another file while a paper is read --------------------------------------------


def _cancelled_by(demo, component, event: str) -> set:
    return {
        cancelled
        for f in demo.fns.values()
        if (component._id, event) in f.targets
        for cancelled in f.cancels or ()
    }


def test_choosing_another_file_stops_the_run_in_work(monkeypatch, _demo_env):
    """The first paper's result came up under the name of the second."""

    async def never(_path, _progress):
        raise AssertionError("must not run")

    demo, _ = _demo_with(monkeypatch, never)
    picker = next(b for b in demo.blocks.values() if isinstance(b, gr.File))
    runs = {f._id: f for f in _handlers(demo, "_process_file")}
    assert len(runs) == 2  # Extract and Try a sample paper
    for event in ("upload", "clear"):
        assert _cancelled_by(demo, picker, event) == set(runs)

    # The sample replaces the file too. It must not stop the run it starts itself.
    sample = _handlers(demo, "_select_sample")[0]
    button = next(b for b in demo.blocks.values() if (b._id, "click") in sample.targets)
    chained = {i for i, f in runs.items() if f.trigger_after == sample._id}
    assert len(chained) == 1
    assert _cancelled_by(demo, button, "click") == set(runs) - chained

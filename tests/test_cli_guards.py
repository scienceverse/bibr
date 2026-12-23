"""Regression tests for three CLI guards against silent data loss in ``bibr chew``.

1. Single-file ``-o deep/new/dir/out.json`` must create the parent directory
   instead of crashing with ``FileNotFoundError`` at write time.
2. Batch input whose files collide on ``.stem`` (e.g. ``a/x.pdf`` + ``b/x.pdf``)
   would silently overwrite one ``<stem>.json`` with the other — this must
   now be a hard error (exit 2) listing every collision group, raised before
   the pipeline is constructed.
3. ``--paper-id`` is only meaningful for single-file input; passing it with
   batch input (directory or multi-file glob) must now be a hard error
   (exit 2) instead of being silently discarded, also raised before the
   pipeline is constructed.

The stem-collision and --paper-id guards fire before ``LocalPipeline`` is
ever constructed, so those tests deliberately do NOT mock the pipeline layer
— if the guard didn't fire first, the test would blow up trying to build a
real pipeline (OCR/LLM/layout models), proving the ordering.
"""

from __future__ import annotations

import json

import pytest


class _FakePipeline:
    """Stand-in for ``LocalPipeline`` — construction is a no-op, and
    ``process_chunk`` marks every file as succeeded."""

    def __init__(self, **_kwargs):
        pass

    async def process_chunk(self, file_states, progress=None):  # noqa: ARG002
        for fs in file_states:
            fs.result_json = {"info": {"title": fs.path.name}}

    async def aclose(self):
        pass

    def llm_usage_snapshot(self):
        return {}


def _disable_ocr_runtime_preflight(monkeypatch):
    monkeypatch.setattr("bibr.local.cli._opencv_unavailable_reason", lambda: None)
    # The OCR runtime preflight fails where no automatic runtime can start
    # (Windows CI: llama.cpp only, no llama-server); the pipeline is a fake.
    monkeypatch.setattr("bibr.local.cli.process._preflight_ocr_runtime", lambda config: None)


# --- Guard 1: parent dirs for single-file -o ---------------------------------


async def test_single_file_output_creates_parent_dirs(tmp_path, monkeypatch):
    """`-o deep/new/dir/out.json` must create the missing directories, not
    crash with FileNotFoundError at write time."""
    from bibr.local.cli import _build_parser, _run_process

    _disable_ocr_runtime_preflight(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _FakePipeline)

    good_file = tmp_path / "paper.pdf"
    good_file.write_bytes(b"%PDF-1.4\n")
    out_file = tmp_path / "deep" / "new" / "dir" / "out.json"
    assert not out_file.parent.exists()

    args = _build_parser().parse_args(["chew", str(good_file), "-o", str(out_file), "--no-llm"])
    await _run_process(args)

    assert out_file.exists()


async def test_explicit_sink_honors_compact_and_pretty_json_formatting(tmp_path, monkeypatch):
    from bibr.local.cli import _build_parser, _run_process

    class _DurableFakePipeline(_FakePipeline):
        async def process_chunk(self, file_states, progress=None):  # noqa: ARG002
            from bibr.pipeline.artifacts import RunState

            for fs in file_states:
                payload = {"info": {"title": fs.path.name}}
                fs.result_json = payload
                fs.core_sha256 = fs.artifact_sink.write_core(fs, payload)
                fs.artifact_sink.materialize(fs, payload)
                fs.artifact_sink.record(
                    fs,
                    RunState.CORE_WRITTEN,
                    detail="enrichment_not_requested",
                )

    _disable_ocr_runtime_preflight(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _DurableFakePipeline)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    pretty = tmp_path / "pretty.json"
    compact = tmp_path / "compact.json"

    await _run_process(
        _build_parser().parse_args(["chew", str(source), "-o", str(pretty), "--no-llm"])
    )
    await _run_process(
        _build_parser().parse_args(
            ["chew", str(source), "-o", str(compact), "--no-llm", "--compact"]
        )
    )

    pretty_text = pretty.read_text()
    compact_text = compact.read_text()
    assert json.loads(pretty_text) == json.loads(compact_text)
    assert '\n  "info": {' in pretty_text
    assert compact_text == '{"info":{"title":"paper.pdf"}}'


# --- Guard 2: batch stem collisions ------------------------------------------


async def test_batch_stem_collision_exits_2_and_lists_paths(tmp_path, monkeypatch, capsys):
    """Two files from different directories sharing a stem must fail loudly
    instead of silently overwriting one <stem>.json with the other."""
    from bibr.local.cli import _build_parser, _run_process

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "x.pdf"
    file_b = dir_b / "x.pdf"
    file_a.write_bytes(b"%PDF-1.4\n")
    file_b.write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(tmp_path / "out"), "--no-llm"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert str(file_a) in err
    assert str(file_b) in err


async def test_batch_stem_collision_via_glob_exits_2(tmp_path, monkeypatch, capsys):
    """The collision guard must also fire when the collision comes from a
    glob expansion collecting files from sibling directories."""
    from bibr.local.cli import _build_parser, _run_process

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "x.pdf").write_bytes(b"%PDF-1.4\n")
    (dir_b / "x.pdf").write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(
        ["chew", str(tmp_path / "*" / "x.pdf"), "-o", str(tmp_path / "out"), "--no-llm"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2


async def test_batch_stem_collision_across_extensions_exits_2(tmp_path, monkeypatch, capsys):
    """x.pdf + x.docx both write x.json — same overwrite, different extension."""
    from bibr.local.cli import _build_parser, _run_process

    file_a = tmp_path / "x.pdf"
    file_b = tmp_path / "x.docx"
    file_a.write_bytes(b"%PDF-1.4\n")
    file_b.write_bytes(b"PK\x03\x04")

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(tmp_path / "out"), "--no-llm"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert str(file_a) in err
    assert str(file_b) in err


async def test_batch_stem_collision_case_insensitive_exits_2(tmp_path, monkeypatch, capsys):
    """a/x.pdf + b/X.PDF collide on the default macOS/Windows filesystems,
    where x.json and X.json are the same directory entry."""
    from bibr.local.cli import _build_parser, _run_process

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "x.pdf"
    file_b = dir_b / "X.PDF"
    file_a.write_bytes(b"%PDF-1.4\n")
    file_b.write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(tmp_path / "out"), "--no-llm"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert str(file_a) in err
    assert str(file_b) in err


async def test_batch_no_stem_collision_still_works(tmp_path, monkeypatch):
    """Sanity check: distinct stems in batch mode must not trip the guard."""
    from bibr.local.cli import _build_parser, _run_process

    _disable_ocr_runtime_preflight(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _FakePipeline)

    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.pdf"
    file_a.write_bytes(b"%PDF-1.4\n")
    file_b.write_bytes(b"%PDF-1.4\n")
    out_dir = tmp_path / "out"

    args = _build_parser().parse_args(
        ["chew", str(file_a), str(file_b), "-o", str(out_dir), "--no-llm"]
    )
    await _run_process(args)

    assert (out_dir / "a.json").exists()
    assert (out_dir / "b.json").exists()


# --- Guard 3: --paper-id rejected for batch input ----------------------------


async def test_paper_id_with_directory_input_exits_2(tmp_path, monkeypatch, capsys):
    """--paper-id with a directory of 2+ files must hard-error instead of
    being silently discarded."""
    from bibr.local.cli import _build_parser, _run_process

    (tmp_path / "one.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "two.pdf").write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(["chew", str(tmp_path), "--paper-id", "my-id", "--no-llm"])

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert "--paper-id" in err
    assert "single-file" in err


async def test_paper_id_with_multi_file_glob_exits_2(tmp_path, monkeypatch):
    """--paper-id with a multi-file glob must also hard-error (not just
    directory input)."""
    from bibr.local.cli import _build_parser, _run_process

    (tmp_path / "one.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "two.pdf").write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(
        ["chew", str(tmp_path / "*.pdf"), "--paper-id", "my-id", "--no-llm"]
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2


async def test_paper_id_with_single_file_still_works(tmp_path, monkeypatch):
    """--paper-id with a genuine single-file input must be unaffected."""
    from bibr.local.cli import _build_parser, _run_process

    _disable_ocr_runtime_preflight(monkeypatch)
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _FakePipeline)

    good_file = tmp_path / "paper.pdf"
    good_file.write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(["chew", str(good_file), "--paper-id", "my-id", "--no-llm"])
    await _run_process(args)


async def test_paper_id_with_single_file_directory_exits_2(tmp_path, monkeypatch):
    """A directory is batch input however many files it holds (it writes
    ``<dir>/<stem>.json`` with one paper as with two), so --paper-id is
    rejected for a directory that collects to exactly ONE file too."""
    from bibr.local.cli import _build_parser, _run_process

    (tmp_path / "only.pdf").write_bytes(b"%PDF-1.4\n")

    args = _build_parser().parse_args(["chew", str(tmp_path), "--paper-id", "my-id", "--no-llm"])
    with pytest.raises(SystemExit) as exc_info:
        await _run_process(args)
    assert exc_info.value.code == 2


# --- Guard 4: the first-run walls (no key, no OCR runtime, no vLLM) -----------------

_KEY_VARS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "LANGEXTRACT_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BACKEND",
    "PIPELINE_MODE",
    "OCR_BACKEND",
)


class _RecordingPipeline(_FakePipeline):
    """A fake pipeline that keeps the kwargs ``bibr chew`` built it with."""

    built: list[dict] = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        _RecordingPipeline.built.append(kwargs)


@pytest.fixture
def first_run(monkeypatch):
    """A machine with no LLM configured, a fake pipeline and a credential check that fails.

    Returns the list of credential-check calls: a run that must not ask for a key leaves it empty.
    """
    from bibr.config import GlobalSettings

    for var in _KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())
    _disable_ocr_runtime_preflight(monkeypatch)
    # What the real download announcement would say depends on this machine's cache.
    monkeypatch.setattr("bibr.local.cli.process.announce_downloads", lambda *a, **k: None)
    _RecordingPipeline.built = []
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _RecordingPipeline)

    asked: list[str] = []

    def no_key(settings=None):  # noqa: ARG001
        asked.append("asked")
        raise ValueError("Google API key required: set GOOGLE_API_KEY")

    monkeypatch.setattr("bibr.clients.llm.preflight_credentials", no_key)
    return asked


def _pdf(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    return pdf


async def test_a_run_with_no_key_and_no_flag_runs_standard_without_asking_for_one(
    tmp_path, first_run, capsys
):
    """The credential check was the first wall of a fresh install; with nothing to call it is moot."""
    from bibr.local.cli import _build_parser, _run_process

    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path))]))

    assert first_run == []
    (kwargs,) = _RecordingPipeline.built
    assert kwargs["mode"] == "standard"
    assert kwargs["llm_backend"] == "cloud"
    assert kwargs["no_llm"] is False
    assert kwargs["ocr_requested"] is False
    err = capsys.readouterr().err
    assert "mode standard" in err
    assert "local models" in err


async def test_standard_flag_runs_standard_even_with_a_key(tmp_path, first_run, monkeypatch):
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--standard"]))

    assert first_run == []
    assert _RecordingPipeline.built[0]["mode"] == "standard"


async def test_xl_flag_with_no_key_stops_at_the_credential_check_and_suggests_standard(
    tmp_path, first_run, capsys
):
    from bibr.local.cli import _build_parser, _run_process

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--xl"]))

    assert exc_info.value.code == 1
    assert first_run == ["asked"]
    assert _RecordingPipeline.built == []
    err = capsys.readouterr().err
    assert "Google API key required" in err
    assert "--standard" in err
    assert "--no-llm" in err


async def test_a_configured_llm_with_no_flag_stays_standard_unless_auto_or_xl(
    tmp_path, first_run, monkeypatch
):
    """Default PIPELINE_MODE is standard: a stray LLM_PROVIDER does not trigger XL unless
    PIPELINE_MODE=auto or --xl is set."""
    from bibr.config import GlobalSettings
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())

    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path))]))
    assert first_run == []
    assert _RecordingPipeline.built[0]["mode"] == "standard"

    monkeypatch.setenv("PIPELINE_MODE", "auto")
    monkeypatch.setattr("bibr.config.Settings", GlobalSettings())
    with pytest.raises(SystemExit) as exc_info:
        await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path))]))

    assert exc_info.value.code == 1
    assert first_run == ["asked"]


async def test_no_llm_does_not_ask_for_a_key_and_stays_structure_only(tmp_path, first_run):
    from bibr.local.cli import _build_parser, _run_process

    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--no-llm"]))

    assert first_run == []
    (kwargs,) = _RecordingPipeline.built
    assert kwargs["no_llm"] is True
    assert kwargs["mode"] == "xl"


async def test_an_xl_run_missing_both_reports_the_credential_first_then_the_ocr_runtime(
    tmp_path, first_run, monkeypatch, capsys
):
    """An XL run with no LLM credential and no OCR runtime hears about both,
    the LLM first: the OCR runtime is a problem this user may never have."""
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(
        "bibr.local.cli.process._preflight_ocr_runtime",
        lambda config: "No local OCR runtime can start on this machine for PDF input",
    )

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--xl"]))

    assert exc_info.value.code == 1
    assert first_run == ["asked"]
    assert _RecordingPipeline.built == []
    err = capsys.readouterr().err
    assert "Google API key required" in err
    assert "--standard" in err
    assert "No local OCR runtime" in err
    assert err.index("API key") < err.index("No local OCR runtime")


async def test_standard_refuses_an_llm_only_option_before_doing_anything(
    tmp_path, first_run, capsys
):
    from bibr.local.cli import _build_parser, _run_process

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(
            _build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--standard", "--refs", "llm"])
        )

    assert exc_info.value.code == 2
    assert "calls an LLM" in capsys.readouterr().err
    assert _RecordingPipeline.built == []
    assert first_run == []


async def test_a_standard_run_announces_the_downloads_before_the_pipeline_is_built(
    tmp_path, first_run, monkeypatch
):
    from bibr.local.cli import _build_parser, _run_process

    order: list[str] = []
    monkeypatch.setattr(
        "bibr.local.cli.process.announce_downloads", lambda *a, **k: order.append("announce")
    )

    class _Ordered(_RecordingPipeline):
        def __init__(self, **kwargs):
            order.append("pipeline")
            super().__init__(**kwargs)

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _Ordered)
    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path))]))

    assert order == ["announce", "pipeline"]


# --- a standard run reads the text layer unless the user chose an OCR route ---------------


@pytest.fixture
def gpu_without_vllm(monkeypatch):
    """A Linux x86 box with a roomy GPU, where vLLM is not installed."""
    from bibr.ocr import registry

    monkeypatch.setattr(registry.sys, "platform", "linux")
    monkeypatch.setattr(registry.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(registry, "_cuda_vram_gb", lambda: 24.0)
    monkeypatch.setattr(registry, "paddle_vllm_unavailable_reason", lambda: None)
    monkeypatch.setattr(registry, "vllm_compute_capability_blocker", lambda: None)


async def test_a_standard_run_with_no_chosen_ocr_route_reads_the_text_layer_on_a_gpu_box(
    tmp_path, first_run, gpu_without_vllm, capsys
):
    from bibr.local.cli import _build_parser, _run_process

    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path))]))

    err = capsys.readouterr().err
    assert "mode standard" in err and "OCR text-layer" in err
    # The text-layer route has no OCR model, so the preamble has no second "OCR model" line.
    assert not any(line.strip().startswith("OCR model") for line in err.splitlines())
    assert "profile" not in err
    assert "paddle-vllm" not in err
    built = _RecordingPipeline.built[0]
    assert built["ocr_backend"] == "text-layer"
    assert built["ocr_requested"] is False


async def test_a_standard_run_that_chose_paddle_ocr_keeps_the_gpu_route(
    tmp_path, first_run, gpu_without_vllm, capsys
):
    from bibr.local.cli import _build_parser, _run_process

    await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--ocr", "paddle"]))

    err = capsys.readouterr().err
    assert "text-layer" not in err
    assert "paddle-vllm (automatic)" in err
    built = _RecordingPipeline.built[0]
    assert built["ocr_backend"] == "paddle"
    assert built["ocr_requested"] is True


# --- Standard mode needs the front-matter tagger ----------------------------------


@pytest.mark.parametrize("name", ["paper.pdf", "paper.docx"])
async def test_standard_refuses_to_start_when_the_tagger_bundle_is_missing(
    tmp_path, first_run, monkeypatch, capsys, name
):
    """Without the bundle every paper would come out with no title, authors or abstract."""
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(
        "bibr.local.cli.run_config._front_tagger_bundle", lambda model_id, revision: None
    )
    paper = _pdf(tmp_path).rename(tmp_path / name)

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(_build_parser().parse_args(["chew", str(paper), "--standard"]))

    assert exc_info.value.code == 1
    assert _RecordingPipeline.built == []
    err = " ".join(capsys.readouterr().err.split())
    assert "front-matter tagger" in err
    assert "scienceverse/bibr-front-tagger" in err
    assert "was not found" in err
    assert "ML_FRONT_TAGGER_MODEL_ID" in err


@pytest.mark.parametrize(
    ("name", "refused"), [("paper.docx", True), ("paper.html", False), ("paper.xml", False)]
)
def test_a_standard_batch_checks_the_tagger_for_the_inputs_it_reads(
    tmp_path, first_run, monkeypatch, name, refused
):
    from rich.console import Console

    from bibr.local.cli import _build_parser
    from bibr.local.cli.batch import _local_options

    monkeypatch.setattr(
        "bibr.local.cli.run_config._front_tagger_bundle", lambda model_id, revision: None
    )
    monkeypatch.setattr("bibr.local.cli.dry_run.announce_downloads", lambda *a, **k: None)
    args = _build_parser().parse_args(["batch", str(tmp_path), "--out", "out", "--standard"])

    problem = _local_options(args, Console(stderr=True)).preflight([tmp_path / name])

    assert (problem is not None and "front-matter tagger" in problem) is refused


async def test_standard_reports_a_network_failure_as_one(tmp_path, first_run, monkeypatch, capsys):
    from bibr.local.cli import _build_parser, _run_process

    def unreachable(model_id, revision):
        raise ConnectionError("Hub unreachable")

    monkeypatch.setattr("bibr.local.cli.run_config._front_tagger_bundle", unreachable)

    with pytest.raises(SystemExit) as exc_info:
        await _run_process(_build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--standard"]))

    assert exc_info.value.code == 1
    err = " ".join(capsys.readouterr().err.split())
    assert "could not be downloaded (Hub unreachable)" in err
    assert "network connection" in err


def test_the_tagger_check_names_the_pinned_revision(monkeypatch):
    from types import SimpleNamespace

    from bibr.config import GlobalSettings
    from bibr.local.cli.run_config import _preflight_front_tagger

    settings = GlobalSettings()
    settings.ml.front_tagger_revision = "abc123"
    monkeypatch.setattr("bibr.config.Settings", settings)
    asked = []

    def missing(model_id, revision):
        asked.append((model_id, revision))
        return None

    monkeypatch.setattr("bibr.local.cli.run_config._front_tagger_bundle", missing)

    problem = _preflight_front_tagger(SimpleNamespace(mode="standard", no_llm=False))

    assert asked == [("scienceverse/bibr-front-tagger", "abc123")]
    assert "scienceverse/bibr-front-tagger@abc123" in problem


@pytest.mark.parametrize(
    ("mode", "no_llm", "model_id"),
    [
        ("xl", False, "scienceverse/bibr-front-tagger"),  # an LLM reads the front matter
        ("standard", True, "scienceverse/bibr-front-tagger"),  # --no-llm never loads the tagger
        ("standard", False, None),  # a null id is a choice to run without it
    ],
)
def test_the_tagger_check_is_skipped_when_the_run_does_not_load_it(
    monkeypatch, mode, no_llm, model_id
):
    from types import SimpleNamespace

    from bibr.config import GlobalSettings
    from bibr.local.cli.run_config import _preflight_front_tagger

    settings = GlobalSettings()
    settings.ml.front_tagger_model_id = model_id
    monkeypatch.setattr("bibr.config.Settings", settings)

    def never(model_id, revision):
        raise AssertionError("the bundle must not be looked up")

    monkeypatch.setattr("bibr.local.cli.run_config._front_tagger_bundle", never)

    assert _preflight_front_tagger(SimpleNamespace(mode=mode, no_llm=no_llm)) is None


# --- A model setting changed from its default ---------------------------------


async def test_chew_refuses_a_model_override_that_does_not_exist(
    tmp_path, first_run, monkeypatch, capsys
):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(Settings, "REF_GEOM_TAGGER_MODEL_ID", str(tmp_path / "no-tagger"))
    with pytest.raises(SystemExit) as exc_info:
        await _run_process(
            _build_parser().parse_args(
                ["chew", str(_pdf(tmp_path)), "--standard", "--ref-seg", "geom"]
            )
        )
    assert exc_info.value.code == 1
    assert _RecordingPipeline.built == []
    err = " ".join(capsys.readouterr().err.split())
    assert "Model override problem: REF_GEOM_TAGGER_MODEL_ID=" in err
    assert "no such file or directory" in err


async def test_chew_ignores_a_stale_setting_the_run_does_not_use(
    tmp_path, first_run, monkeypatch, capsys
):
    from bibr.config import Settings
    from bibr.local.cli import _build_parser, _run_process

    monkeypatch.setattr(Settings, "REF_GEOM_TAGGER_MODEL_ID", str(tmp_path / "no-tagger"))
    # --ref-seg crf never asks the geometry tier, so the tagger is not loaded.
    await _run_process(
        _build_parser().parse_args(["chew", str(_pdf(tmp_path)), "--standard", "--ref-seg", "crf"])
    )
    assert len(_RecordingPipeline.built) == 1
    assert "Model override problem" not in capsys.readouterr().err

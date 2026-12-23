"""The public options must survive preflight, batch and pipeline construction."""

import pytest

import bibr
from bibr.config import GlobalSettings
from bibr.local.cli.batch import chew_options_from_config
from bibr.local.cli.dry_run import _dry_run_mode_label
from bibr.local.cli.parser import _build_parser
from bibr.local.cli.process import _format_mode_line
from bibr.local.cli.run_config import apply_text_layer_fallback, resolve_run_config
from bibr.local.pipeline import LocalPipeline


@pytest.fixture
def settings(monkeypatch):
    for name in ("PIPELINE_MODE", "OCR_BACKEND", "OCR_MODEL", "OCR_PROFILE", "LLM_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    settings = GlobalSettings()
    monkeypatch.setattr("bibr.config.Settings", settings)
    return settings


def _resolve(*args):
    return resolve_run_config(_build_parser().parse_args(["chew", "paper.pdf", *args]))


@pytest.mark.parametrize("command", ["chew", "batch"])
@pytest.mark.parametrize(("flag", "backend"), [("--ocr", "paddle"), ("--llm", "local")])
@pytest.mark.parametrize("input_name", ["paper.pdf", "dir with spaces", "-", "./local"])
def test_optional_backend_before_or_after_input(command, flag, backend, input_name):
    parser = _build_parser()
    for argv, value in [
        ([flag, input_name], True),
        ([flag, backend, input_name], backend),
        ([f"{flag}={backend}", input_name], backend),
        ([input_name, flag], True),
        ([input_name, flag, backend], backend),
    ]:
        parsed = parser.parse_args([command, *argv])
        assert getattr(parsed, flag[2:]) == value
        assert (parsed.input if command == "chew" else parsed.inputs) == [input_name]


def test_inputs_are_preserved_after_both_flags_and_option_terminator():
    parser = _build_parser()
    args = parser.parse_args(["chew", "--ocr", "--llm", "a.pdf", "b.pdf"])
    assert args.ocr is args.llm is True
    assert args.input == ["a.pdf", "b.pdf"]
    args = parser.parse_args(["chew", "--llm", "--", "local", "--ocr"])
    assert args.llm is True and args.ocr is None and args.input == ["local", "--ocr"]
    assert parser.parse_args(["chew", "--llm=cloud", "a.pdf"]).llm == "cloud"
    assert parser.parse_args(["chew", "--ocr=anthropic", "a.pdf"]).ocr == "anthropic"
    assert parser.parse_args(["chew", "a.pdf", "--ocr", "auto"]).ocr is True
    assert parser.parse_args(["chew", "a.pdf", "--ocr", "auto"]).input == ["a.pdf"]
    assert parser.parse_args(["chew", "--llm", "auto", "a.pdf"]).llm is True
    assert parser.parse_args(["chew", "--llm", "auto", "a.pdf"]).input == ["a.pdf"]
    for flag in ("--llm", "--ocr"):
        with pytest.raises(SystemExit):
            parser.parse_args(["chew", f"{flag}=wrong", "a.pdf"])
    with pytest.raises(SystemExit):
        parser.parse_args(["chew", "--no-ocr", "--ocr", "a.pdf"])


def test_mcp_parser_supports_bare_ocr_llm_and_no_ocr():
    parser = _build_parser()
    assert parser.parse_args(["mcp", "--ocr"]).ocr is True
    assert parser.parse_args(["mcp", "--llm"]).llm is True
    assert parser.parse_args(["mcp", "--no-ocr"]).ocr == "text-layer"
    assert parser.parse_args(["mcp", "--ocr", "paddle", "--llm", "local"]).ocr == "paddle"
    assert parser.parse_args(["mcp", "--ocr", "paddle", "--llm", "local"]).llm == "local"
    assert parser.parse_args(["mcp", "--ocr=anthropic", "--llm=cloud"]).ocr == "anthropic"
    with pytest.raises(SystemExit):
        parser.parse_args(["mcp", "--no-ocr", "--ocr"])


@pytest.mark.parametrize(
    ("flags", "backend", "uses_llm", "label"),
    [
        ([], "text-layer", False, "standard"),
        (["--ocr"], "paddle", False, "standard + OCR"),
        (["--llm"], "text-layer", True, "standard + LLM"),
        (["--llm", "local"], "text-layer", True, "standard + LLM"),
        (["--refs", "llm"], "text-layer", True, "standard + LLM"),
        (["--ref-seg", "llm"], "text-layer", True, "standard + LLM"),
        (["--llm", "--ocr"], "paddle", True, "bibr XL (OCR + LLM)"),
        (["--xl"], "paddle", True, "bibr XL (OCR + LLM)"),
        (["--full", "--ocr", "anthropic"], "anthropic", True, "bibr XL (OCR + LLM)"),
        (["--xl", "--no-ocr"], "text-layer", True, "standard + LLM"),
        (["--xl", "--ocr", "text-layer"], "text-layer", True, "standard + LLM"),
        (["--no-llm"], "paddle", False, "structure only (--no-llm)"),
        (["--no-llm", "--no-ocr"], "text-layer", False, "structure only (--no-llm)"),
    ],
)
def test_cli_status_and_batch_match_the_pipeline(
    settings, monkeypatch, flags, backend, uses_llm, label
):
    monkeypatch.setattr("bibr.local.cli.run_config._preflight_local_backend", lambda name: None)
    config = _resolve(*flags)
    assert (config.ocr_backend, config.uses_llm) == (backend, uses_llm)
    assert _dry_run_mode_label(config).startswith(label)
    assert label in _format_mode_line(config)
    with bibr.Chewer(settings=settings, **chew_options_from_config(config)) as chewer:
        pipeline = chewer._ensure_pipeline()
        assert pipeline._config.skips_llm is not uses_llm
        assert pipeline.ocr_backend == pipeline._resources.ocr_backend == backend
        assert pipeline.mode == config.mode
        assert pipeline.no_llm == ("--no-llm" in flags)


@pytest.mark.parametrize("preset", ["standard", "auto"])
def test_llm_only_does_not_opt_into_ocr_even_with_a_saved_preset(settings, preset):
    settings.pipeline.mode = preset
    settings.llm.backend = "vllm"
    config = _resolve("--llm")
    assert config.uses_llm and config.llm_backend == "vllm"
    assert config.ocr_backend == "text-layer"
    assert LocalPipeline(llm=True, settings=settings).ocr_backend == "text-layer"
    settings.ocr.backend = "glm-llama"
    assert _resolve("--llm").ocr_backend == "glm-llama"
    assert _resolve("--llm", "--no-ocr").ocr_backend == "text-layer"


def test_ocr_selection_never_redirects_a_named_server_to_configured_cloud(settings):
    settings.ocr.backend = "anthropic"
    assert _resolve("--ocr").ocr_backend == "anthropic"
    assert _resolve("--ocr=paddle").ocr_backend == "paddle"
    url = "http://localhost:8118"
    assert _resolve("--ocr", "--ocr-url", url).ocr_backend == "paddle-http"
    assert LocalPipeline(ocr=True, ocr_url=url, settings=settings).ocr_backend == "paddle-http"
    settings.ocr.backend = "text-layer"
    assert _resolve("--llm").ocr_backend == "text-layer"
    for flag in ("--ocr", "--xl", "--full"):
        assert _resolve(flag).ocr_backend == "paddle"


@pytest.mark.parametrize("flag", ["--standard", "--fast", "--lite"])
def test_standard_overrides_both_saved_routes(settings, flag):
    settings.pipeline.mode = "xl"
    settings.llm.backend = "vllm"
    settings.ocr.backend = "anthropic"
    settings.ocr.profile = "paddle"
    config = _resolve(flag)
    assert config.ocr_backend == "text-layer" and not config.uses_llm
    assert config.ocr_profile is None
    assert chew_options_from_config(config)["ocr_backend"] == "text-layer"
    assert settings.ocr.backend == "anthropic"
    with pytest.raises(ValueError, match="standard mode"):
        _resolve(flag, "--llm")


def test_standard_preserves_explicit_ocr_flags(settings):
    settings.pipeline.mode = "xl"
    settings.ocr.backend = "anthropic"
    cfg_paddle = _resolve("--standard", "--ocr", "paddle")
    assert cfg_paddle.mode == "standard" and not cfg_paddle.uses_llm
    assert cfg_paddle.ocr_backend == "paddle" and cfg_paddle.ocr_requested
    cfg_bare = _resolve("--standard", "--ocr")
    assert cfg_bare.mode == "standard" and cfg_bare.ocr_backend == "anthropic"
    cfg_url = _resolve("--standard", "--ocr-url", "http://localhost:8118")
    assert cfg_url.mode == "standard" and cfg_url.ocr_backend == "paddle-http"


def test_text_layer_override_drops_server_and_model_from_plan(settings):
    config = _resolve("--no-ocr", "--ocr-url", "http://localhost:8118", "--ocr-model", "custom")
    assert config.ocr_backend == "text-layer"
    assert config.ocr_url is config.ocr_model is config.ocr_profile is None
    assert config.ocr_summary_model == "pdf-text-layer"


def test_unavailable_automatic_ocr_retains_fallback_provenance(settings):
    settings.ocr.fallback_to_text_layer = "auto"
    config, warning = apply_text_layer_fallback(_resolve("--xl"), lambda _: "missing runtime")
    assert warning and config.mode_label == "standard + LLM"
    with bibr.Chewer(settings=settings, **chew_options_from_config(config)) as chewer:
        assert chewer._ensure_pipeline().ocr_backend == "paddle"


@pytest.mark.parametrize(
    ("options", "backend", "uses_llm"),
    [
        ({"ocr": True}, "paddle", False),
        ({"llm": True}, "text-layer", True),
        ({"llm": "local"}, "text-layer", True),
        ({"llm_backend": "local"}, "text-layer", True),
        ({"ocr": True, "llm": True}, "paddle", True),
        ({"ocr": "paddle", "llm": False}, "paddle", False),
        ({"ocr": False, "mode": "xl"}, "text-layer", True),
        ({"llm": False, "mode": "xl"}, "paddle", False),
        ({"ocr": False, "llm": False, "mode": "xl"}, "text-layer", False),
    ],
)
def test_warm_and_direct_pipelines_agree(settings, monkeypatch, options, backend, uses_llm):
    monkeypatch.setattr("bibr.local.cli.run_config._preflight_local_backend", lambda name: None)
    with bibr.Chewer(settings=settings, **options) as chewer:
        for pipe in (LocalPipeline(settings=settings, **options), chewer._ensure_pipeline()):
            assert pipe._config.skips_llm is not uses_llm
            assert pipe.ocr_backend == backend
            assert not pipe.no_llm
            assert pipe._config.equations
            assert pipe.mode == ("xl" if uses_llm else "standard")


def test_llm_false_skips_credentials_and_preserves_local_metadata(settings):
    settings.GOOGLE_API_KEY = None
    settings.pipeline.mode = "xl"
    with bibr.Chewer(settings=settings, ocr=False, llm=False) as chewer:
        pipe = chewer._ensure_pipeline()
        assert pipe._settings_for(pipe._config).ml.front_tagger_mode == "only"
        assert not pipe.no_llm
    with pytest.raises(ValueError, match="llm=False"):
        bibr.Chewer(llm=False, refs="llm", settings=settings)
    with pytest.raises(ValueError, match="API key"):
        bibr.Chewer(llm=True, settings=settings)
    with pytest.raises(TypeError, match="not both"):
        bibr.Chewer(ocr=True, ocr_backend="anthropic", settings=settings)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    path = tmp_path / "input.pdf"
    path.touch()
    seen = []

    class Fake:
        def __init__(self, **kwargs):
            seen.append(kwargs)

        async def aclose(self):
            pass

    async def done(*args, **kwargs):
        return None

    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", Fake)
    monkeypatch.setattr("bibr.api._chew_on", done)
    return path, seen


def test_chew_keeps_llm_only_choice(settings, calls):
    path, seen = calls
    bibr.chew(path, settings=settings, llm=True)
    assert seen[0]["mode"] == "xl" and seen[0]["ocr_backend"] == "text-layer"


async def test_achew_keeps_ocr_only_choice(settings, calls):
    path, seen = calls
    await bibr.achew(path, settings=settings, ocr=True, llm=False)
    assert seen[0]["mode"] == "standard" and seen[0]["ocr_backend"] == "paddle"

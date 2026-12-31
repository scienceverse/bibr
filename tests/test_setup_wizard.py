import os
import sys
from unittest.mock import MagicMock, patch

import pytest

import bibr.setup_wizard as _setup_wizard_module
from bibr.clients.sdk_extras import module_installed
from bibr.setup_wizard import (
    LLM_DEFAULTS,
    STANDARD_MODE_PROMPT,
    RecommendedSetup,
    SetupWizard,
    _available_extras,
    _build_recommended_setup,
    _fetch_models,
    _merge_env,
    _ml_extra_available,
    _recommends_gpu_extra,
    _select_model,
    _write_env_fresh,
)

# The real blocker check, before the autouse fixture below pins it.
_REAL_PLAN_BLOCKER = _setup_wizard_module._plan_blocker


@pytest.fixture(autouse=True)
def _machine_probes_pinned(monkeypatch):
    """Pin the probes that read this machine, so a plan is the same in every venv.

    The local plan's blocker check reads PATH and the installed runtimes, the
    gpu extra's driver check loads libcuda, and the OCR server check opens a
    socket. Tests of those paths pin them again.
    """
    monkeypatch.setattr("bibr.setup_wizard._plan_blocker", lambda env: None)
    monkeypatch.setattr("bibr.setup_wizard._driver_cuda_version", lambda: (12, 4))
    monkeypatch.setattr("bibr.setup_wizard._ocr_server_answers", lambda url: True)
    # pytest's stdin is not a terminal; the test of that refusal pins it again.
    monkeypatch.setattr("bibr.setup_wizard._stdin_is_a_terminal", lambda: True)
    # Clear conftest's PIPELINE_MODE=auto pin so wizard tests see a clean shell;
    # tests of an exported PIPELINE_MODE set it explicitly.
    monkeypatch.delenv("PIPELINE_MODE", raising=False)


@pytest.fixture(autouse=True)
def _ml_extra_installed(monkeypatch):
    """Pin the ml-extra probe so wizard tests take the same path in every venv.

    ``_step_external_services`` installs the ml extra for real whenever torch
    is not importable, so unpinned, the first test to reach that step in a
    core-only venv ran ``uv sync --inexact --extra=ml`` and installed torch
    mid-suite. Tests of that auto-install path pin False and stub the install.
    """
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: True)


def _no_to_standard(confirm):
    """A ``Confirm.ask`` stub that answers the standard-mode offer no and everything else with *confirm*.

    The first question of the easy flow is the standard-mode offer; a test of one of the
    XL tiers has to get past it.
    """

    def ask(prompt, *args, **kwargs):
        if prompt == STANDARD_MODE_PROMPT:
            return False
        return confirm(prompt, *args, **kwargs)

    return ask


@pytest.mark.parametrize("missing", [None, "torch", "cv2"])
def test_ml_extra_available_requires_every_heavy_module(monkeypatch, missing):
    """The real probe, which the fixture above pins for every other test."""
    monkeypatch.setattr(
        "bibr.setup_wizard.importlib.util.find_spec",
        lambda name: None if name == missing else object(),
    )

    assert _ml_extra_available() is (missing is None)


def test_google_recommended_model_is_gemini_helium():
    assert LLM_DEFAULTS["google"]["model"] == "gemini-helium"


def test_write_env_fresh(tmp_path):
    env_path = tmp_path / ".env"
    env_vars = {
        "LLM_PROVIDER": "google",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "GOOGLE_API_KEY": "test-key-123",
        "CROSSREF_API_EMAIL": "user@example.com",
    }

    _write_env_fresh(env_path, env_vars)

    content = env_path.read_text()
    assert "LLM_PROVIDER=google" in content
    assert "LLM_MODEL=gemini-3.5-flash-lite" in content
    assert "GOOGLE_API_KEY=test-key-123" in content
    assert "CROSSREF_API_EMAIL=user@example.com" in content
    assert "# bibr" in content


def test_merge_env_preserves_existing(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# existing comment\nEXISTING_KEY=old_value\nLLM_MODEL=old-model\n",
        encoding="utf-8",
    )

    new_vars = {"LLM_MODEL": "new-model", "NEW_KEY": "new_value"}
    _merge_env(env_path, new_vars)

    content = env_path.read_text()
    # Existing key preserved
    assert "EXISTING_KEY=old_value" in content
    # Overwritten key updated
    assert "LLM_MODEL=new-model" in content
    assert "LLM_MODEL=old-model" not in content
    # New key added
    assert "NEW_KEY=new_value" in content
    # Comment preserved
    assert "# existing comment" in content


def test_fetch_models_openai():
    """_fetch_models for openai returns sorted model IDs, filtering non-chat models."""
    mock_models = [
        MagicMock(id="gpt-4o"),
        MagicMock(id="gpt-4o-mini"),
        MagicMock(id="text-embedding-3-small"),
        MagicMock(id="dall-e-3"),
        MagicMock(id="tts-1"),
        MagicMock(id="whisper-1"),
        MagicMock(id="gpt-5-nano"),
    ]
    mock_client = MagicMock()
    mock_client.models.list.return_value = mock_models

    with patch("openai.OpenAI", return_value=mock_client):
        result = _fetch_models("openai", "sk-test")

    assert result == ["gpt-4o", "gpt-4o-mini", "gpt-5-nano"]


def test_fetch_models_openai_custom_base_url_no_filter():
    """_fetch_models with custom base_url skips filtering (user-controlled server)."""
    mock_models = [
        MagicMock(id="gemma-3-27b"),
        MagicMock(id="my-embedding-model"),
    ]
    mock_client = MagicMock()
    mock_client.models.list.return_value = mock_models

    with patch("openai.OpenAI", return_value=mock_client):
        result = _fetch_models("openai", "sk-test", base_url="http://gpu-server:8080/v1")

    assert result == ["gemma-3-27b", "my-embedding-model"]


@pytest.mark.parametrize(
    ("provider", "module"), [("anthropic", "anthropic"), ("google", "google.genai")]
)
def test_model_list_falls_back_to_manual_entry_without_optional_sdk(monkeypatch, provider, module):
    monkeypatch.setitem(sys.modules, module, None)
    assert _fetch_models(provider, "test-key") == []


def test_fetch_models_anthropic():
    """_fetch_models for anthropic returns all models sorted."""
    import sys

    mock_model_1 = MagicMock()
    mock_model_1.id = "claude-sonnet-4-5-20250929"
    mock_model_2 = MagicMock()
    mock_model_2.id = "claude-haiku-4-5-20251001"

    mock_client = MagicMock()
    mock_client.models.list.return_value = MagicMock(data=[mock_model_1, mock_model_2])

    mock_anthropic_module = MagicMock()
    mock_anthropic_module.Anthropic.return_value = mock_client

    with patch.dict(sys.modules, {"anthropic": mock_anthropic_module}):
        result = _fetch_models("anthropic", "sk-ant-test")

    mock_anthropic_module.Anthropic.assert_called_once_with(api_key="sk-ant-test", timeout=10.0)
    assert result == ["claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929"]


@pytest.mark.skipif(
    not module_installed("google.genai"), reason="needs the google extra (google-genai)"
)
def test_fetch_models_google():
    """_fetch_models for google returns models that support generateContent."""
    mock_model_ok = MagicMock()
    mock_model_ok.name = "models/gemini-2.0-flash"
    mock_model_ok.supported_actions = ["generateContent", "countTokens"]
    mock_model_bad = MagicMock()
    mock_model_bad.name = "models/text-embedding-004"
    mock_model_bad.supported_actions = ["embedContent"]

    mock_client = MagicMock()
    mock_client.models.list.return_value = [mock_model_ok, mock_model_bad]

    with patch("google.genai.Client", return_value=mock_client):
        result = _fetch_models("google", "test-key")

    assert result == ["gemini-2.0-flash"]


def test_fetch_models_groq():
    """_fetch_models for groq uses openai SDK with groq base URL."""
    mock_models = [
        MagicMock(id="llama-3.3-70b-versatile"),
        MagicMock(id="whisper-large-v3-turbo"),
    ]
    mock_client = MagicMock()
    mock_client.models.list.return_value = mock_models

    with patch("openai.OpenAI", return_value=mock_client) as mock_cls:
        result = _fetch_models("groq", "gsk-test")

    mock_cls.assert_called_once_with(
        api_key="gsk-test",
        base_url="https://api.groq.com/openai/v1",
        timeout=10.0,
    )
    assert result == ["llama-3.3-70b-versatile"]


def test_fetch_models_ollama():
    """_fetch_models for ollama uses openai SDK with ollama base URL."""
    mock_models = [MagicMock(id="llama3:latest"), MagicMock(id="qwen2:7b")]
    mock_client = MagicMock()
    mock_client.models.list.return_value = mock_models

    with patch("openai.OpenAI", return_value=mock_client) as mock_cls:
        result = _fetch_models("ollama", "", base_url="http://localhost:11434")

    mock_cls.assert_called_once_with(
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        timeout=10.0,
    )
    assert result == ["llama3:latest", "qwen2:7b"]


def test_fetch_models_ollama_does_not_double_v1():
    """A base URL typed with /v1 must not list models from /v1/v1."""
    mock_client = MagicMock()
    mock_client.models.list.return_value = [MagicMock(id="llama3:latest")]

    with patch("openai.OpenAI", return_value=mock_client) as mock_cls:
        result = _fetch_models("ollama", "", base_url="http://localhost:11434/v1")

    mock_cls.assert_called_once_with(
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        timeout=10.0,
    )
    assert result == ["llama3:latest"]


# --- LLM connection test: the adapter extraction uses ----------------------


class _Completion:
    """The fake client's answer; awaitable, like the async Instructor client's."""

    reply = "OK"

    def __await__(self):
        async def _result():
            return self

        return _result().__await__()


class _FakeInstructor:
    """Stands in for ``instructor.from_provider``; each create() fails or answers in turn."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.clients: list[tuple[str, dict]] = []
        self.requests: list[dict] = []

    def __call__(self, model, **kwargs):
        self.clients.append((model, kwargs))
        return self

    def create(self, **kwargs):
        self.requests.append(
            {
                k: v
                for k, v in kwargs.items()
                if k not in {"response_model", "messages", "max_retries"}
            }
        )
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome
        return _Completion()


def test_connection_test_sends_ollama_requests_to_the_v1_api(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "ollama",
        "LLM_MODEL": "gpt-oss:20b",
        "LLM_OLLAMA_BASE_URL": "http://gpu-box:11434",
    }
    fake = _FakeInstructor()
    monkeypatch.setattr("instructor.from_provider", fake)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)

    wizard._offer_llm_connection_test()

    assert fake.clients == [
        ("ollama/gpt-oss:20b", {"async_client": True, "base_url": "http://gpu-box:11434/v1"})
    ]
    assert "Connected — LLM responded: OK" in wizard.console.export_text()


def test_connection_test_retry_for_ollama_asks_for_the_url_not_a_key(monkeypatch):
    """Ollama has no key: a retry must not write '=<answer>' into .env."""
    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "ollama",
        "LLM_MODEL": "gpt-oss:20b",
        "LLM_OLLAMA_BASE_URL": "http://localhost:11434",
    }
    fake = _FakeInstructor(ConnectionError("connection refused"))
    confirms = []
    prompts = []
    monkeypatch.setattr("instructor.from_provider", fake)
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask", lambda text, **k: confirms.append(text) or True
    )
    monkeypatch.setattr(
        "bibr.setup_wizard.Prompt.ask",
        lambda text, **k: prompts.append(text) or "http://gpu-box:11434",
    )

    wizard._offer_llm_connection_test()

    assert confirms == ["Test the LLM connection now?", "Retry with a different Ollama base URL?"]
    assert prompts == ["Ollama base URL"]
    assert wizard.env_vars == {
        "LLM_PROVIDER": "ollama",
        "LLM_MODEL": "gpt-oss:20b",
        "LLM_OLLAMA_BASE_URL": "http://gpu-box:11434",
    }
    # The retry tests the URL just typed, not the first one again.
    assert [kw["base_url"] for _model, kw in fake.clients] == [
        "http://localhost:11434/v1",
        "http://gpu-box:11434/v1",
    ]
    assert len(fake.requests) == 2


def test_connection_test_sends_the_google_adapter_request(monkeypatch):
    """The recommended cloud setup tests gemini-3.5-flash-lite, which cannot turn
    thinking off: the test must send the adapter's thinking budget, as chew does.

    It must also test the key just typed. The current settings hold another
    GOOGLE_API_KEY and an LLM_API_KEY, which the Google adapter would send in
    its place; the wizard writes LLM_API_KEY blank, so chew will not send it.
    """
    import bibr.config

    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "google",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "GOOGLE_API_KEY": "AIza-typed-key-1234567890",
    }
    monkeypatch.setattr(bibr.config.Settings, "GOOGLE_API_KEY", "AIza-older-key-placeholder")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", "sk-older-openai-key-1234")
    fake = _FakeInstructor()
    monkeypatch.setattr("instructor.from_provider", fake)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)

    wizard._offer_llm_connection_test()

    assert fake.clients == [
        (
            "google/gemini-3.5-flash-lite",
            {
                "async_client": True,
                "api_key": "AIza-typed-key-1234567890",
                # Twice LLM_TIMEOUT_SECONDS, in milliseconds.
                "http_options": {"timeout": 60000},
            },
        )
    ]
    assert fake.requests == [
        {
            "generation_config": {"temperature": 0.0, "max_tokens": 4096},
            "thinking_config": {"thinking_budget": 1},
        }
    ]


@pytest.mark.parametrize(
    ("typed_url", "expected_url"),
    [("http://gpu-box:8000/v1", "http://gpu-box:8000/v1"), ("", None)],
)
def test_connection_test_uses_the_typed_openai_key_and_server(monkeypatch, typed_url, expected_url):
    """An older LLM_API_KEY or LLM_BASE_URL must not replace what was typed.

    A blank custom URL means OpenAI itself: the older server is not tested,
    and the wizard writes LLM_BASE_URL blank so chew does not use it either.
    """
    import bibr.config

    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "gpt-5-nano",
        "LLM_API_KEY": "sk-typed-key-1234567890",
    }
    if typed_url:
        wizard.env_vars["LLM_BASE_URL"] = typed_url
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", "sk-older-key-placeholder")
    monkeypatch.setattr(bibr.config.Settings.llm, "base_url", "http://older-server:8000/v1")
    fake = _FakeInstructor()
    monkeypatch.setattr("instructor.from_provider", fake)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)

    wizard._offer_llm_connection_test()

    [(model, kwargs)] = fake.clients
    assert model == "openai/gpt-5-nano"
    assert kwargs["api_key"] == "sk-typed-key-1234567890"
    assert kwargs.get("base_url") == expected_url


def test_connection_test_stops_on_an_invalid_saved_value(monkeypatch):
    """A bad value in the existing config is not a connection problem: no key retry."""
    from bibr.exceptions import ConfigurationError

    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "google",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "GOOGLE_API_KEY": "AIza-typed-key-1234567890",
    }

    def invalid(*a, **k):
        raise ConfigurationError("LLM_MAX_TOKENS=abc is invalid: expected an integer")

    confirms = []
    fake = _FakeInstructor()
    monkeypatch.setattr("bibr.config.snapshot_settings", invalid)
    monkeypatch.setattr("instructor.from_provider", fake)
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask", lambda text, **k: confirms.append(text) or True
    )

    wizard._offer_llm_connection_test()

    text = wizard.console.export_text()
    assert "Can't test the connection: LLM_MAX_TOKENS=abc is invalid" in text
    assert "`bibr chew` stops on it too" in text
    assert confirms == ["Test the LLM connection now?"]
    assert fake.clients == []


def _settings_from(env_file, monkeypatch):
    """The settings ``bibr chew`` would load from ``env_file`` alone."""
    from bibr.config import GlobalSettings

    for name in ("LLM_PROVIDER", "LLM_BACKEND", "LLM_API_KEY", "LLM_BASE_URL", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BIBR_ENV_FILE", str(env_file))
    return GlobalSettings()


def test_merge_leaves_no_older_llm_key_server_or_backend_in_effect(tmp_path, monkeypatch):
    """Switching to Google must not keep sending an older LLM_API_KEY, or running vLLM.

    The Google adapter prefers LLM_API_KEY to GOOGLE_API_KEY, and a merge keeps
    every key the wizard does not write.
    """
    env_path = tmp_path / ".env"
    env_path.write_text(
        "LLM_PROVIDER=openai\nLLM_API_KEY=sk-older-openai-key\n"
        "LLM_BASE_URL=http://older-server/v1\nLLM_BACKEND=vllm\nLLM_RATE_LIMIT_RPM=7\n",
        encoding="utf-8",
    )
    wizard = _recording_wizard()
    wizard.env_path = env_path
    wizard.env_vars = {
        "LLM_PROVIDER": "google",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "GOOGLE_API_KEY": "AIza-typed-key-1234567890",
    }
    answers = iter(["merge"])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(answers))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)

    wizard._step_write_env()

    settings = _settings_from(env_path, monkeypatch)
    assert settings.llm.backend == "cloud"
    assert settings.llm.provider == "google"
    assert (settings.llm.api_key or settings.GOOGLE_API_KEY) == "AIza-typed-key-1234567890"
    assert settings.llm.rate_limit_rpm == 7  # other hand-set values survive the merge
    # The answers themselves (and so a saved preset) are unchanged.
    assert "LLM_API_KEY" not in wizard.env_vars


@pytest.mark.parametrize(
    ("answers", "written"),
    [
        (
            {"LLM_PROVIDER": "google", "GOOGLE_API_KEY": "AIza-typed"},
            {"LLM_BACKEND": "cloud", "LLM_API_KEY": ""},
        ),
        (
            {"LLM_PROVIDER": "openai", "LLM_API_KEY": "sk-typed"},
            {"LLM_BACKEND": "cloud", "LLM_API_KEY": "sk-typed", "LLM_BASE_URL": ""},
        ),
        (
            {"LLM_PROVIDER": "ollama", "LLM_OLLAMA_BASE_URL": "http://localhost:11434"},
            {"LLM_BACKEND": "cloud"},
        ),
        ({"LLM_BACKEND": "vllm", "LLM_LOCAL_MODEL": "org/model"}, {"LLM_BACKEND": "vllm"}),
    ],
)
def test_fresh_env_pins_the_llm_routing_settings(tmp_path, answers, written):
    """A fresh ./.env overrides ~/.bibr/.env, so it must name the key and server too."""
    from bibr.env_utils import parse_env

    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_vars = dict(answers)

    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_write_env()

    env = parse_env(wizard.env_path)
    routing = {"LLM_BACKEND", "LLM_API_KEY", "LLM_BASE_URL"}
    assert {k: v for k, v in env.items() if k in routing} == written


def test_fetch_models_returns_empty_on_error():
    """_fetch_models returns empty list when API call fails."""
    with patch("openai.OpenAI", side_effect=Exception("connection refused")):
        result = _fetch_models("openai", "sk-test")

    assert result == []


def test_select_model_single_model():
    """Single model in list should auto-select without prompting."""
    result = _select_model(["gpt-4o"], default="gpt-4o", console=MagicMock())
    assert result == "gpt-4o"


def test_select_model_empty_list():
    """Empty list returns None (caller handles fallback)."""
    result = _select_model([], default="gpt-4o", console=MagicMock())
    assert result is None


def test_select_model_questionary_select():
    """Multiple models should use questionary.select."""
    models = ["claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929"]

    with patch("questionary.select") as mock_select:
        mock_select.return_value.ask.return_value = "claude-sonnet-4-5-20250929"
        result = _select_model(models, default="claude-haiku-4-5-20251001", console=MagicMock())

    assert result == "claude-sonnet-4-5-20250929"
    mock_select.assert_called_once()
    call_kwargs = mock_select.call_args
    choices = call_kwargs.kwargs.get("choices") or call_kwargs[1].get("choices")
    assert choices[-1] == "Enter model name manually..."
    default_val = call_kwargs.kwargs.get("default") or call_kwargs[1].get("default")
    assert default_val == "claude-haiku-4-5-20251001"


def test_select_model_manual_entry():
    """Choosing 'Enter model name manually...' returns None (caller handles)."""
    models = ["gpt-4o", "gpt-4o-mini"]

    with patch("questionary.select") as mock_select:
        mock_select.return_value.ask.return_value = "Enter model name manually..."
        result = _select_model(models, default="gpt-4o", console=MagicMock())

    assert result is None


def test_select_model_ctrl_c_returns_none():
    """Ctrl+C during questionary returns None."""
    models = ["gpt-4o", "gpt-4o-mini"]

    with patch("questionary.select") as mock_select:
        mock_select.return_value.ask.return_value = None
        result = _select_model(models, default="gpt-4o", console=MagicMock())

    assert result is None


def test_available_extras_windows_steers_to_ml_not_local_cuda(monkeypatch):
    """Native Windows should guide users to ml + glm-llama."""
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "win32")

    extras = _available_extras()

    assert "ml" in extras
    assert "local" not in extras
    assert "local-cuda" not in extras
    assert "glm-llama" in extras["ml"]


def test_step_extras_failed_uv_sync_stops_setup(monkeypatch):
    """A failed dependency install must stop before later smoke tests."""
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "win32")
    monkeypatch.setattr("bibr.setup_wizard.shutil.which", lambda name: "uv")
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask",
        lambda prompt, **kwargs: "ml" in prompt,
    )
    result = MagicMock(returncode=1, stderr="No solution found")
    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", MagicMock(return_value=result))

    with pytest.raises(SystemExit):
        wizard._step_extras()

    text = wizard.console.export_text()
    assert "uv sync failed" in text
    assert "No solution found" in text


def _gpu_build_run(
    *, reinstall_returncode=0, reinstall_stderr="", probe_stdout="True\n", probe_stderr=""
):
    """A subprocess.run stub for the gpu step: the install, the reinstall, then the probe."""

    def run(cmd, **kwargs):
        if cmd[:3] == [sys.executable, "-P", "-c"]:
            return MagicMock(returncode=0, stdout=probe_stdout, stderr=probe_stderr)
        if "--reinstall-package" in cmd or "--force-reinstall" in cmd:
            return MagicMock(returncode=reinstall_returncode, stdout="", stderr=reinstall_stderr)
        return MagicMock(returncode=0, stdout="", stderr="")

    return MagicMock(side_effect=run)


def test_gpu_extra_reinstalls_the_synced_onnxruntime_gpu_last(monkeypatch, tmp_path):
    """The sync writes onnxruntime and onnxruntime-gpu at once, so either can win;
    the wizard reinstalls the version the sync chose and checks the GPU build loads."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "bibr"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bibr.setup_wizard.shutil.which", lambda name: "/bin/uv")
    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", lambda name: "1.26.0")
    run = _gpu_build_run()
    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", run)
    wizard = _recording_wizard()
    wizard.selected_extras = {"gpu"}

    wizard._install_selected_extras()

    commands = [call.args[0] for call in run.call_args_list]
    assert commands[0] == ["/bin/uv", "sync", "--inexact", "--extra=gpu"]
    assert commands[1] == [
        "/bin/uv",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--reinstall-package",
        "onnxruntime-gpu",
        "onnxruntime-gpu[cuda,cudnn]==1.26.0",
    ]
    # -P: the probe must import the installed onnxruntime, not one in the folder.
    assert commands[2][:3] == [sys.executable, "-P", "-c"]
    assert "CUDAExecutionProvider" in commands[2][3]
    assert "onnxruntime-gpu 1.26.0 is the onnxruntime build that loads" in (
        wizard.console.export_text()
    )


def test_gpu_build_reinstall_uses_pip_without_uv(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", lambda name: "1.30.0")
    run = _gpu_build_run()
    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", run)
    wizard = _recording_wizard()

    wizard._reinstall_onnxruntime_gpu(None)

    assert run.call_args_list[0].args[0] == [
        sys.executable,
        "-P",  # no pip.py from the working directory
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-deps",
        "onnxruntime-gpu==1.30.0",
    ]


def test_gpu_build_reinstall_reports_a_cpu_build_that_still_loads(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", lambda name: "1.26.0")
    monkeypatch.setattr(
        "bibr.setup_wizard.subprocess.run",
        _gpu_build_run(probe_stdout="False\n"),
    )
    wizard = _recording_wizard()

    wizard._reinstall_onnxruntime_gpu("/bin/uv")

    text = wizard.console.export_text()
    assert "onnxruntime-gpu 1.26.0 is not the onnxruntime build that loads" in text
    assert "The CPU build still loads." in text
    assert "--reinstall-package onnxruntime-gpu 'onnxruntime-gpu[cuda,cudnn]==1.26.0'" in text


def test_gpu_build_reinstall_reports_an_import_failure(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", lambda name: "1.26.0")
    monkeypatch.setattr(
        "bibr.setup_wizard.subprocess.run",
        _gpu_build_run(
            probe_stdout="",
            probe_stderr="Traceback (most recent call last):\n"
            "ImportError: libcudart.so.13: cannot open shared object file",
        ),
    )
    wizard = _recording_wizard()

    wizard._reinstall_onnxruntime_gpu("/bin/uv")

    text = wizard.console.export_text()
    assert "ImportError: libcudart.so.13" in text
    assert "Traceback" not in text


def test_gpu_build_reinstall_failure_skips_the_probe(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", lambda name: "1.26.0")
    run = _gpu_build_run(reinstall_returncode=2, reinstall_stderr="error: Failed to download")
    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", run)
    wizard = _recording_wizard()

    wizard._reinstall_onnxruntime_gpu("/bin/uv")

    assert run.call_count == 1
    text = wizard.console.export_text()
    assert "error: Failed to download" in text
    assert "Run: /bin/uv pip install" in text


def test_gpu_build_reinstall_without_onnxruntime_gpu_installed(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def not_installed(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("bibr.setup_wizard.importlib.metadata.version", not_installed)
    run = MagicMock()
    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", run)
    wizard = _recording_wizard()

    wizard._reinstall_onnxruntime_gpu("/bin/uv")

    run.assert_not_called()
    assert "onnxruntime-gpu is not installed" in wizard.console.export_text()


def _install_command_for_extras_for_test(extras, *, cwd, uv_bin):
    from bibr.setup_wizard import _install_command_for_extras

    return _install_command_for_extras(extras, cwd=cwd, uv_bin=uv_bin)


def test_install_command_source_checkout_uses_uv_sync(tmp_path):
    """Inside bibr's own source tree, extras are project extras selected by uv sync."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "bibr"\n', encoding="utf-8")

    command, label = _install_command_for_extras_for_test(
        {"ml", "local"}, cwd=tmp_path, uv_bin="/bin/uv"
    )

    # --inexact keeps packages installed outside these extras (e.g. --extra all).
    assert command == ["/bin/uv", "sync", "--inexact", "--extra=local", "--extra=ml"]
    assert "source checkout" in label


def test_install_command_consumer_uv_project_uses_uv_add(tmp_path, monkeypatch):
    """After `uv add bibr`, setup adds extras to the consuming project — but
    only when bibr runs from that project's environment. Anywhere else, the
    same directory must fall back to `uv pip install --python` so a stranger's
    project is never edited."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "paper-lab"\n', encoding="utf-8")
    venv = tmp_path / ".venv"
    venv.mkdir()
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)

    monkeypatch.setattr(sys, "prefix", str(venv))
    command, label = _install_command_for_extras_for_test(
        {"ml", "local"}, cwd=tmp_path, uv_bin="/bin/uv"
    )

    assert command == ["/bin/uv", "add", "bibr[local,ml]"]
    assert "project dependency" in label

    monkeypatch.setattr(sys, "prefix", "/elsewhere")
    command, _label = _install_command_for_extras_for_test(
        {"ml", "local"}, cwd=tmp_path, uv_bin="/bin/uv"
    )

    assert command[:4] == ["/bin/uv", "pip", "install", "--python"]
    assert command[4] == sys.executable


def test_install_command_without_uv_uses_current_python_pip(tmp_path):
    """Plain pip installs should not be forced through uv."""
    command, label = _install_command_for_extras_for_test({"ml"}, cwd=tmp_path, uv_bin=None)

    assert command[:3] == [sys.executable, "-m", "pip"]
    assert command[-1] == "bibr[ml]"
    assert "current Python" in label


def test_install_command_uv_tool_merges_existing_extras(tmp_path, monkeypatch):
    """Inside a PyPI `uv tool` install, setup updates the tool receipt and keeps prior extras."""
    tool_prefix = tmp_path / "tool-env"
    tool_prefix.mkdir()
    (tool_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "bibr", extras = ["demo"], specifier = "==0.9.2" }]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "prefix", str(tool_prefix))

    command, label = _install_command_for_extras_for_test(
        {"anthropic"}, cwd=tmp_path, uv_bin="/bin/uv"
    )

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert command == [
        "/bin/uv",
        "tool",
        "install",
        "--python",
        py_ver,
        "bibr[anthropic,demo]==0.9.2",
    ]
    assert "tool" in label


def test_install_command_uv_tool_local_or_with_falls_back_to_uv_pip(tmp_path, monkeypatch):
    """Local-path or `--with` uv tool receipts fall back to `uv pip install --python`."""
    tool_prefix = tmp_path / "tool-env"
    tool_prefix.mkdir()
    monkeypatch.setattr(sys, "prefix", str(tool_prefix))

    (tool_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "bibr", directory = "/src/bibr" }]\n',
        encoding="utf-8",
    )
    cmd_local, _ = _install_command_for_extras_for_test({"demo"}, cwd=tmp_path, uv_bin="/bin/uv")
    assert cmd_local[:4] == ["/bin/uv", "pip", "install", "--python"]

    (tool_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "bibr" }, { name = "extra-pkg" }]\n',
        encoding="utf-8",
    )
    cmd_with, _ = _install_command_for_extras_for_test({"demo"}, cwd=tmp_path, uv_bin="/bin/uv")
    assert cmd_with[:4] == ["/bin/uv", "pip", "install", "--python"]


def test_print_done_path_hint_when_bibr_not_on_path(tmp_path, monkeypatch):
    """_print_done shows a concise PATH hint only when `bibr` is not on PATH."""
    monkeypatch.setattr("bibr.setup_wizard.importlib.util.find_spec", lambda _name: None)
    monkeypatch.chdir(tmp_path)

    # Case 1: uv tool env without bibr on PATH -> suggest `uv tool update-shell`.
    tool_prefix = tmp_path / "tool-env"
    tool_prefix.mkdir()
    (tool_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "bibr" }]\n', encoding="utf-8"
    )
    monkeypatch.setattr(sys, "prefix", str(tool_prefix))
    monkeypatch.setattr(
        "bibr.setup_wizard.shutil.which",
        lambda name: "/bin/uv" if name == "uv" else None,
    )
    tool_wiz = _recording_wizard()
    tool_wiz._print_done()
    tool_text = " ".join(tool_wiz.console.export_text().split())
    assert "uv tool update-shell" in tool_text

    # Case 2: project env without bibr on PATH -> suggest `uv run` or `uv tool install`.
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "proj-env"))
    proj_wiz = _recording_wizard()
    proj_wiz._print_done()
    proj_text = " ".join(proj_wiz.console.export_text().split())
    assert "uv tool install --python 3.13 bibr" in proj_text
    assert "uv run" in proj_text

    # Case 3: bibr already on PATH -> no PATH tip.
    monkeypatch.setattr("bibr.setup_wizard.shutil.which", lambda name: f"/bin/{name}")
    on_path_wiz = _recording_wizard()
    on_path_wiz._print_done()
    on_path_text = " ".join(on_path_wiz.console.export_text().split())
    assert "not on PATH" not in on_path_text


def test_step_llm_provider_fetches_models_after_credentials():
    """Step 2 should collect credentials first, then fetch and select model."""
    wizard = SetupWizard()

    def mock_prompt_ask(prompt_text, **kwargs):
        if "Provider" in prompt_text:
            return "openai"
        if "API key" in prompt_text:
            return "sk-test"
        if "base URL" in prompt_text:
            return ""
        if "Model name" in prompt_text:
            return "gpt-4o"
        return kwargs.get("default", "")

    with (
        patch("bibr.setup_wizard.Prompt.ask", side_effect=mock_prompt_ask),
        patch(
            "bibr.setup_wizard._fetch_models",
            return_value=["gpt-4o", "gpt-4o-mini", "gpt-5-nano"],
        ) as mock_fetch,
        patch(
            "bibr.setup_wizard._select_model",
            return_value="gpt-4o",
        ) as mock_select,
    ):
        wizard._step_llm_provider()

    assert wizard.env_vars["LLM_PROVIDER"] == "openai"
    assert wizard.env_vars["LLM_MODEL"] == "gpt-4o"
    assert wizard.env_vars["LLM_API_KEY"] == "sk-test"
    mock_fetch.assert_called_once_with("openai", "sk-test", "", allow_insecure_http=False)
    mock_select.assert_called_once()


def test_step_llm_provider_fallback_on_fetch_failure():
    """When model fetch returns empty, fall back to manual Prompt.ask."""
    wizard = SetupWizard()

    def mock_prompt_ask(prompt_text, **kwargs):
        if "Provider" in prompt_text:
            return "openai"
        if "API key" in prompt_text:
            return "sk-test"
        if "base URL" in prompt_text:
            return ""
        if "Model name" in prompt_text:
            return "gpt-5-nano"
        return kwargs.get("default", "")

    with (
        patch("bibr.setup_wizard.Prompt.ask", side_effect=mock_prompt_ask),
        patch("bibr.setup_wizard._fetch_models", return_value=[]),
        patch("bibr.setup_wizard._select_model") as mock_select,
    ):
        wizard._step_llm_provider()

    mock_select.assert_not_called()
    assert wizard.env_vars["LLM_MODEL"] == "gpt-5-nano"


def test_step_llm_provider_ollama_flow():
    """Ollama flow: collect base URL, fetch models, set rate limit."""
    wizard = SetupWizard()

    def mock_prompt_ask(prompt_text, **kwargs):
        if "Provider" in prompt_text:
            return "ollama"
        if "Ollama base URL" in prompt_text:
            return "http://localhost:11434"
        if "Model name" in prompt_text:
            return "llama3:latest"
        return kwargs.get("default", "")

    with (
        patch("bibr.setup_wizard.Prompt.ask", side_effect=mock_prompt_ask),
        patch(
            "bibr.setup_wizard._fetch_models",
            return_value=["llama3:latest", "qwen2:7b"],
        ),
        patch("bibr.setup_wizard._select_model", return_value="llama3:latest"),
    ):
        wizard._step_llm_provider()

    assert wizard.env_vars["LLM_PROVIDER"] == "ollama"
    assert wizard.env_vars["LLM_MODEL"] == "llama3:latest"
    assert wizard.env_vars["LLM_OLLAMA_BASE_URL"] == "http://localhost:11434"
    assert wizard.env_vars["LLM_RATE_LIMIT_RPM"] == "10"


def test_step_write_env_offers_preset_save(tmp_path):
    """After writing .env, wizard offers to save as a preset."""
    wizard = SetupWizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_vars = {"LLM_PROVIDER": "google", "LLM_MODEL": "gemini"}

    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.setup_wizard.Prompt.ask", return_value="my-config"),
        patch("bibr.setup_wizard.PresetManager") as MockManager,
    ):
        mock_mgr = MockManager.return_value
        wizard._step_write_env()

    mock_mgr.save.assert_called_once_with("my-config", wizard.env_vars)


def test_easy_setup_accepts_recommendation_writes_env_and_preset(tmp_path, monkeypatch):
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    setup = RecommendedSetup(
        tier="fully_local",
        env={
            "OCR_BACKEND": "glm-llama",
            "LLM_BACKEND": "vllm",
            "LLM_LOCAL_MODEL": "numind/NuExtract3",
            "WTPSPLIT_MODEL": "sat-6l-sm",
            "REF_SEG_STRATEGY": "geom",
            "REF_PARSE_STRATEGY": "ner",
            "PIPELINE_MEMORY_MODE": "balanced",
            "CROSSREF_CONSOLIDATE": "off",
        },
        extras={"ml"},
        preset_name="recommended-local",
        privacy_summary="document contents stay on this machine",
        download_summary="downloads several GB",
        runtime_summary="can be slow",
        required_prompts=("install_extras", "smoke_test"),
    )
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 64.0)
    monkeypatch.setattr("bibr.setup_wizard._build_recommended_setup", lambda **k: setup)
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: True)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", _no_to_standard(lambda *a, **k: True))
    monkeypatch.setattr(wizard, "_install_selected_extras", lambda *a, **k: None)
    monkeypatch.setattr(wizard, "_test_local_server", lambda: None)
    monkeypatch.setattr(wizard, "_step_smoke_test", lambda *a, **k: None)

    with patch("bibr.setup_wizard.PresetManager") as MockManager:
        wizard.run()

    content = wizard.env_path.read_text()
    assert "OCR_BACKEND=glm-llama" in content
    assert "LLM_BACKEND=vllm" in content
    MockManager.return_value.save.assert_called_once()
    assert MockManager.return_value.save.call_args.args[0] == "recommended-local"
    assert "experimental" in wizard.console.export_text().lower()


def test_easy_setup_decline_then_decline_advanced_exits_clean(monkeypatch):
    """Declining the plan, then declining the --advanced handoff, exits cleanly."""
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("mlx", 32.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)
    monkeypatch.setattr(
        "bibr.setup_wizard._build_recommended_setup",
        lambda **k: RecommendedSetup(
            tier="fully_local",
            env={"OCR_BACKEND": "glm-llama"},
            extras=set(),
            preset_name="recommended-local",
            privacy_summary="document contents stay on this machine",
            download_summary="downloads several GB",
            runtime_summary="can be slow",
            required_prompts=(),
        ),
    )
    # Decline "Use this configuration?" and then "Switch to the advanced wizard?".
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)

    wizard.run()  # must not raise SystemExit

    assert wizard.env_vars == {}
    assert "bibr setup --advanced" in " ".join(wizard.console.export_text().split())


def test_easy_private_server_prompts_for_urls(tmp_path, monkeypatch):
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    setup = RecommendedSetup(
        tier="private_server",
        env={
            "OCR_BACKEND": "glm-http",
            "WTPSPLIT_MODEL": "sat-6l-sm",
            "REF_SEG_STRATEGY": "geom",
            "REF_PARSE_STRATEGY": "ner",
            "PIPELINE_MEMORY_MODE": "aggressive",
            "CROSSREF_CONSOLIDATE": "off",
        },
        extras=set(),
        preset_name="private-server",
        privacy_summary="document contents stay private",
        download_summary="downloads local models",
        runtime_summary="uses your server",
        required_prompts=("private_server_url",),
    )
    prompts = iter(
        ["https://ocr.internal:8080", "https://llm.internal/v1", "local-key", "nuextract"]
    )
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 8.0)
    monkeypatch.setattr("bibr.setup_wizard._build_recommended_setup", lambda **k: setup)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", _no_to_standard(lambda *a, **k: True))
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    # The private-server tier now gets the LLM connection test too.
    monkeypatch.setattr("bibr.clients.llm.ping_llm", lambda settings: "OK")

    wizard.run()

    content = wizard.env_path.read_text()
    assert "OCR_BASE_URL=https://ocr.internal:8080" in content
    assert "LLM_BASE_URL=https://llm.internal/v1" in content
    assert "LLM_API_KEY=local-key" in content
    assert "LLM_MODEL=nuextract" in content
    assert "Connected" in wizard.console.export_text()


def test_easy_private_server_default_llm_url_stays_private(monkeypatch):
    wizard = _recording_wizard()
    setup = RecommendedSetup(
        tier="private_server",
        env={"OCR_BACKEND": "glm-http"},
        extras=set(),
        preset_name="private-server",
        privacy_summary="document contents stay private",
        download_summary="downloads local models",
        runtime_summary="uses your server",
        required_prompts=("private_server_url",),
    )

    def prompt_default(*args, **kwargs):
        return kwargs.get("default", "")

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", prompt_default)

    wizard._collect_required_prompts(setup)

    assert wizard.env_vars["LLM_PROVIDER"] == "openai"
    assert wizard.env_vars["LLM_BASE_URL"] == "http://localhost:8000/v1"


def test_step_external_services_llm_choice():
    """Choosing the full-precision LLM parser writes REF_PARSE_STRATEGY."""
    wizard = SetupWizard()
    # Prompt order: crossref email, wtpsplit model, OCR backend, ref parsing
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "glm-rapid-mlx", "llm"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        wizard._step_external_services()
    assert wizard.env_vars.get("REF_PARSE_STRATEGY") == "llm"


def test_step_external_services_anthropic_ocr_writes_a_claude_vision_model():
    """Without OCR_VISION_MODEL the anthropic backend would call the Gemini default."""
    wizard = SetupWizard()
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "anthropic", "ner"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=False),
    ):
        wizard._step_external_services()
    assert wizard.env_vars["OCR_BACKEND"] == "anthropic"
    assert wizard.env_vars["OCR_VISION_MODEL"] == "claude-haiku-5-5"


def test_step_external_services_default_refs_writes_nothing():
    """The default ner strategy must not clutter .env."""
    wizard = SetupWizard()
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "glm-rapid-mlx", "ner"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        wizard._step_external_services()
    assert "REF_PARSE_STRATEGY" not in wizard.env_vars


def test_step_external_services_accepts_automatic_paddle_and_explicit_glm():
    wizard = SetupWizard()
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "paddle", "ner"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        wizard._step_external_services()
    assert wizard.env_vars["OCR_BACKEND"] == "paddle"

    explicit_glm = SetupWizard()
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "glm-http", "http://localhost:8080", "ner"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        explicit_glm._step_external_services()
    assert explicit_glm.env_vars["OCR_BACKEND"] == "glm-http"


def test_external_services_auto_installs_ml_for_layout_and_ner(monkeypatch):
    """PDF layout and NER references both explain the required ml extra."""
    wizard = _recording_wizard()
    prompts = iter(["", "sat-6l-sm", "glm-llama", "ner"])
    calls = []
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: False)
    monkeypatch.setattr(wizard, "_install_selected_extras", lambda reason="": calls.append(reason))

    wizard._step_external_services()

    assert "ml" in wizard.selected_extras
    assert calls == ["PDF layout detection and NER reference parsing run fastest with the ml extra"]


@pytest.mark.parametrize(
    "ocr_backend",
    [
        "paddle",
        "paddle-vllm",
        "paddle-rapid-mlx",
        "paddle-mlx-vlm",
        "paddle-http",
        "glm-llama",
        "glm-rapid-mlx",
        "glm-http",
        "gemini",
        "openai",
        "anthropic",
    ],
)
def test_external_services_auto_installs_ml_for_layout_with_llm_references(
    monkeypatch, ocr_backend
):
    """Every advanced PDF/OCR backend installs layout ML even when references use an LLM."""
    wizard = _recording_wizard()
    # An OCR server of your own is asked for its URL.
    url = ["http://localhost:8080"] if ocr_backend.endswith("-http") else []
    answers = ["", "sat-6l-sm", ocr_backend, *url, "llm"]
    prompts = iter(answers)
    calls = []
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: False)
    monkeypatch.setattr(wizard, "_install_selected_extras", lambda reason="": calls.append(reason))

    wizard._step_external_services()

    assert "ml" in wizard.selected_extras
    assert calls == ["PDF layout detection runs fastest with the ml extra"]


def test_step_external_services_no_longer_offers_glm_mlx(monkeypatch):
    """The disabled vllm-mlx backend must not be a pickable choice (nor ask its
    quantization question): every run following that choice failed at startup."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("bibr.setup_wizard.platform_lib.machine", lambda: "arm64")
    wizard = SetupWizard()
    seen: dict[str, list[str]] = {}

    def fake_ask(prompt, *args, **kwargs):
        if prompt == "OCR route":
            seen["choices"] = list(kwargs.get("choices") or [])
            return "glm-rapid-mlx"
        if prompt == "OCR quantization":
            raise AssertionError("the glm-mlx quantization prompt must be gone")
        if prompt == "Reference parsing":
            return "ner"
        return kwargs.get("default", "")

    with (
        patch("bibr.setup_wizard.Prompt.ask", side_effect=fake_ask),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        wizard._step_external_services()

    assert "glm-mlx" not in seen["choices"]
    assert "glm-rapid-mlx" in seen["choices"]
    assert wizard.env_vars["OCR_BACKEND"] == "glm-rapid-mlx"
    assert "OCR_VLLM_MLX_MODEL" not in wizard.env_vars


def test_step_external_services_ocr_quant_default_writes_nothing():
    """The default 8-bit quant must not clutter .env, and non-mlx backends skip it."""
    wizard = SetupWizard()
    # glm-http has no quant prompt: email, wtpsplit, OCR backend, its URL, ref parsing
    with (
        patch(
            "bibr.setup_wizard.Prompt.ask",
            side_effect=["", "sat-6l-sm", "glm-http", "http://localhost:8080", "ner"],
        ),
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
    ):
        wizard._step_external_services()
    assert "OCR_VLLM_MLX_MODEL" not in wizard.env_vars


def _quiet_wizard():
    from rich.console import Console

    wizard = SetupWizard()
    wizard.console = Console(quiet=True)
    wizard.selected_extras = set()
    return wizard


def test_external_services_writes_enrich_consolidate_and_llm(monkeypatch):
    wizard = _quiet_wizard()
    # Prompt order: crossref email, wtpsplit model, ocr backend, its URL, ref parsing
    prompts = iter(["user@example.com", "sat-6l-sm", "glm-http", "http://localhost:8080", "llm"])
    # Confirm order: enrichment, consolidate, layout detection
    confirms = iter([True, True, True])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: next(confirms))

    wizard._step_external_services()

    assert wizard.env_vars["CROSSREF_ENRICH"] == "true"
    assert wizard.env_vars["CROSSREF_CONSOLIDATE"] == "fill"
    assert wizard.env_vars["REF_PARSE_STRATEGY"] == "llm"


def test_external_services_enrich_declined_skips_consolidate_question(monkeypatch):
    """Enrichment is opt-in; declining it leaves CROSSREF_ENRICH unset (off) and
    never asks about consolidation, which would have nothing to merge."""
    wizard = _quiet_wizard()
    prompts = iter(["", "sat-6l-sm", "glm-http", "http://localhost:8080", "ner"])
    questions: list[str] = []

    def confirm(question, *a, **k):
        questions.append(question)
        # enrichment: no; layout detection: yes
        return "enrichment" not in question

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)

    wizard._step_external_services()

    assert "CROSSREF_ENRICH" not in wizard.env_vars
    assert "CROSSREF_CONSOLIDATE" not in wizard.env_vars
    assert not any("consolidation" in q for q in questions)
    assert "REF_PARSE_STRATEGY" not in wizard.env_vars


def test_external_services_consolidate_declined(monkeypatch):
    wizard = _quiet_wizard()
    prompts = iter(["", "sat-6l-sm", "glm-http", "http://localhost:8080", "ner"])
    # Confirm order: enrichment (yes), consolidate (no), layout detection
    confirms = iter([True, False, True])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: next(confirms))

    wizard._step_external_services()

    assert wizard.env_vars["CROSSREF_ENRICH"] == "true"
    assert "CROSSREF_CONSOLIDATE" not in wizard.env_vars
    assert "REF_PARSE_STRATEGY" not in wizard.env_vars


def test_write_env_fresh_includes_consolidate(tmp_path):
    env_path = tmp_path / ".env"
    _write_env_fresh(env_path, {"CROSSREF_CONSOLIDATE": "fill"})
    assert "CROSSREF_CONSOLIDATE=fill" in env_path.read_text()


# ---------------------------------------------------------------------------
# Local LLM path
# ---------------------------------------------------------------------------


def test_recommended_setup_cuda_uses_fully_local_defaults():
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=24.0,
        system_memory_gb=64.0,
        sys_platform="linux",
        machine="x86_64",
    )

    assert setup.tier == "fully_local"
    assert setup.preset_name == "recommended-local"
    assert setup.env["PIPELINE_MODE"] == "xl"
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert setup.env["OCR_BACKEND"] == "paddle"
    assert setup.env["REF_PARSE_STRATEGY"] == "ner"
    assert setup.env["REF_SEG_STRATEGY"] == "geom"
    # Written down, this version's sentence model would outlive the next update.
    assert "WTPSPLIT_MODEL" not in setup.env
    assert "OCR_ENABLE_LAYOUT" not in setup.env
    assert setup.memory_mode == "balanced"
    assert setup.env["CROSSREF_CONSOLIDATE"] == "off"
    # Linux/CUDA needs the vllm extra (paddle-vllm OCR + the managed local LLM);
    # ``local`` resolves to nothing on Linux and used to leave the first chew
    # to bootstrap vLLM through ``uv tool run``.
    assert "vllm" in setup.extras
    assert "local" not in setup.extras
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    # No torch: the default ONNX models run without the ml extra.
    assert "ml" not in setup.extras
    # onnxruntime-gpu, or layout, SaT and the NER parser run on the CPU.
    assert "gpu" in setup.extras
    assert setup.required_prompts == ("install_extras", "smoke_test")


def test_recommended_setup_low_vram_cuda_keeps_paddle_automatic_ocr():
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=6.0,
        system_memory_gb=16.0,
        sys_platform="linux",
        machine="x86_64",
    )

    assert setup.tier == "fully_local"
    assert setup.env["OCR_BACKEND"] == "paddle"
    assert setup.env["LLM_BACKEND"] == "llama-cpp"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q4_K_M"
    assert setup.env["LLM_CHAT_TEMPLATE_KWARGS"] == '{"enable_thinking": false}'
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    assert "ml" not in setup.extras
    # At 6 GB the automatic chain runs OCR and the LLM through llama.cpp, so the
    # vLLM runtime is not installed and the plan says what to install instead.
    assert "vllm" not in setup.extras
    assert "local" not in setup.extras
    assert "local-cuda" not in setup.extras
    assert "llama.cpp" in setup.runtime_summary
    # Layout and the sentence segmenter still run on the GPU, as in the 6 and
    # 8 GB runs.
    assert "gpu" in setup.extras


def test_recommended_setup_mid_vram_cuda_runs_the_4b_w4a16_build_on_vllm():
    """10-19 GB: paddle-vllm OCR (8 GB gate) and the 4B student's W4A16 vLLM build
    (10 GB tier) both run on vLLM, so no llama.cpp split is needed. Under
    NuExtract 3 (11 GB) these cards had to run the LLM through llama.cpp, and
    until the W4A16 build was listed they got the 2B student."""
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=10.0,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
    )
    assert setup.env["OCR_BACKEND"] == "paddle"
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-W4A16"
    assert "vllm" in setup.extras
    assert "llama-server" not in setup.runtime_summary


@pytest.mark.parametrize(
    ("vram_gb", "expected"),
    [
        (10.0, "scienceverse/bibr-extract-qwen35-4b-W4A16"),
        (11.0, "scienceverse/bibr-extract-qwen35-4b-W4A16"),
        (12.0, "scienceverse/bibr-extract-qwen35-4b-W4A16"),
        (16.0, "scienceverse/bibr-extract-qwen35-4b-W4A16"),
        (20.0, "scienceverse/bibr-extract-qwen35-4b"),
        (24.0, "scienceverse/bibr-extract-qwen35-4b"),
    ],
)
def test_recommended_setup_cuda_picks_the_student_that_fits(vram_gb, expected):
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=vram_gb,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
    )
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert setup.env["LLM_LOCAL_MODEL"] == expected
    assert "llama-server" not in setup.runtime_summary


@pytest.mark.parametrize(
    ("vram_gb", "ocr_backend"),
    [
        # An RTX 3070 (8,192 MiB) could run PaddleOCR-VL on vLLM, but bibr does
        # not hand GPU memory between it and a llama.cpp LLM: GLM-OCR instead.
        (8.0, "glm-llama"),
        (9.5, "glm-llama"),
        # An RTX 4060 (8,188 MiB): the automatic chain is GLM-OCR alone.
        (8188 / 1024, "paddle"),
    ],
)
def test_recommended_setup_8_gb_cuda_runs_both_halves_on_llama_cpp(vram_gb, ocr_backend):
    """Every managed vLLM start was refused on an emulated 8 GB card with a
    desktop; the GGUF 4B and GLM-OCR on llama.cpp finished the batch."""
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=vram_gb,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
    )
    assert setup.env["LLM_BACKEND"] == "llama-cpp"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0"
    assert setup.env["OCR_BACKEND"] == ocr_backend
    assert setup.memory_mode == "aggressive"
    assert "vllm" not in setup.extras
    assert "llama-server" in setup.runtime_summary


@pytest.mark.parametrize(
    ("vram_gb", "mode"),
    [(10.0, "aggressive"), (11.0, "aggressive"), (12227 / 1024, "balanced"), (12.0, "balanced")],
)
def test_recommended_setup_runs_cards_below_12_gb_aggressive(vram_gb, mode):
    """The W4A16 build's starts need 8 GiB free; below 12 GB only aggressive
    mode, which unloads bibr's GPU sessions before each start, was measured."""
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=vram_gb,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
    )
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-W4A16"
    assert setup.env["OCR_BACKEND"] == "paddle"
    assert setup.memory_mode == mode


def test_recommended_setup_windows_uses_the_4b_gguf():
    """Windows runs llama.cpp, so it gets the 4B student's GGUF build."""
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=24.0,
        system_memory_gb=32.0,
        sys_platform="win32",
        machine="AMD64",
    )
    assert setup.env["LLM_BACKEND"] == "llama-cpp"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0"
    # bibr cannot install llama.cpp itself, so the plan says so (and the blocker
    # check, when it is missing, how to get it).
    assert "bibr does not install" in setup.runtime_summary
    assert "llama-server" in setup.runtime_summary
    # No run with onnxruntime-gpu has been measured on Windows: left as it was.
    assert "gpu" not in setup.extras


@pytest.mark.parametrize(
    ("machine", "capability", "installs_gpu"),
    [
        ("x86_64", None, True),  # nvidia-smi cannot tell: as in routing
        ("x86_64", 12.0, True),  # RTX 5090
        ("x86_64", 8.6, True),  # RTX 3090, the card cut to each tier's memory
        ("x86_64", 8.0, True),
        ("x86_64", 7.5, False),  # Turing: never measured with it
        ("x86_64", 6.1, False),  # Pascal
        ("aarch64", None, False),  # never measured; the locked build has no Arm wheel
    ],
)
def test_recommended_setup_installs_the_gpu_extra_where_it_was_measured(
    monkeypatch, machine, capability, installs_gpu
):
    from bibr.ocr import registry

    monkeypatch.setattr(registry, "_nvidia_compute_capability", lambda: capability)
    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=24.0,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine=machine,
    )
    assert setup.tier == "fully_local"
    assert ("gpu" in setup.extras) is installs_gpu


def test_recommended_setup_apple_silicon_warns_about_runtime():
    with patch(
        "bibr.local.rapid_mlx.rapid_mlx_unavailable_reason",
        return_value="'rapid-mlx' was not found or is not executable",
    ):
        setup = _build_recommended_setup(
            platform_key="mlx",
            accelerator_memory_gb=16.0,
            system_memory_gb=16.0,
            sys_platform="darwin",
            machine="arm64",
        )

    assert setup.tier == "fully_local"
    assert setup.env["LLM_BACKEND"] == "vllm-mlx"
    assert setup.env["OCR_BACKEND"] == "paddle"
    # A 16 GB Mac resolves to balanced (OCR/LLM never coexist; models are small)
    # per the current _auto_memory_mode rule.
    assert setup.memory_mode == "balanced"
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    assert "Apple Silicon" in setup.runtime_summary
    assert "slow" in setup.runtime_summary
    assert "gpu" not in setup.extras
    # Honest about the real cost: a full extraction is tens of minutes.
    assert "15-30" in setup.runtime_summary


def test_recommended_setup_apple_silicon_prefers_rapid_mlx_when_installed():
    """Benched 2026-07-09 on M4/16GB: rapid-mlx decodes ~3-6x faster than vllm-mlx."""
    with patch("bibr.local.rapid_mlx.rapid_mlx_unavailable_reason", return_value=None):
        setup = _build_recommended_setup(
            platform_key="mlx",
            accelerator_memory_gb=16.0,
            system_memory_gb=16.0,
            sys_platform="darwin",
            machine="arm64",
        )

    assert setup.tier == "fully_local"
    assert setup.env["LLM_BACKEND"] == "rapid-mlx"
    assert setup.env["OCR_BACKEND"] == "paddle"
    # The 15-30+ minute warning is vllm-mlx's; rapid-mlx gets its own honest estimate.
    assert "rapid-mlx" in setup.runtime_summary
    assert "15-30" not in setup.runtime_summary


def test_run_validation_offers_local_server_test_for_rapid_mlx(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars["LLM_BACKEND"] = "rapid-mlx"
    calls = []
    monkeypatch.setattr(wizard, "_offer_local_server_test", lambda: calls.append("local"))
    monkeypatch.setattr(wizard, "_offer_llm_connection_test", lambda: calls.append("cloud"))

    setup = _build_recommended_setup(
        platform_key="mlx",
        accelerator_memory_gb=16.0,
        system_memory_gb=16.0,
        sys_platform="darwin",
        machine="arm64",
    )
    wizard._run_validation(setup)
    assert calls == ["local"]


def test_recommended_setup_weak_machine_stays_private_without_cloud_consent():
    setup = _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=8.0,
        sys_platform="linux",
        machine="x86_64",
    )

    assert setup.tier == "private_server"
    assert setup.env["OCR_BACKEND"] == "glm-http"
    assert "LLM_PROVIDER" not in setup.env
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    assert "cloud" not in setup.privacy_summary.lower()
    assert "private_server_url" in setup.required_prompts


def test_recommended_setup_cloud_requires_explicit_consent():
    setup = _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=8.0,
        sys_platform="linux",
        machine="x86_64",
        allow_cloud=True,
    )

    assert setup.tier == "cloud_fallback"
    assert setup.env["LLM_PROVIDER"] == "anthropic"
    assert setup.env["LLM_MODEL"] == "claude-haiku-5-5"
    assert setup.env["OCR_BACKEND"] == "anthropic"
    assert setup.env["OCR_VISION_MODEL"] == "claude-haiku-5-5"
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    assert "cloud_api_key" in setup.required_prompts


def _feed_prompts(monkeypatch, prompts):
    """Stub sequential ``Prompt.ask`` returns; ``Confirm.ask`` -> False."""
    it = iter(prompts)
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(it))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)


def _recording_wizard():
    from rich.console import Console

    wizard = SetupWizard()
    wizard.console = Console(record=True, width=100)
    wizard.selected_extras = set()
    return wizard


def test_print_done_points_to_demo_chew_and_help():
    wizard = _recording_wizard()

    wizard._print_done()

    text = wizard.console.export_text()
    assert "Setup complete." in text
    assert "bibr demo" in text
    # Commands with output a user can open, not JSON on the terminal.
    assert "bibr chew paper.pdf -o result.json" in text
    assert "bibr chew --sample -o sample.json" in text
    assert "bibr doctor" in text


def test_print_done_demo_hint_when_install_declined(monkeypatch):
    """Selecting the demo extra but declining the install must not suggest `bibr demo`."""
    monkeypatch.setattr("bibr.setup_wizard.importlib.util.find_spec", lambda _name: None)

    monkeypatch.setattr(
        "bibr.setup_wizard._install_command_for_extras",
        lambda extras, **k: (["uv", "add", f"bibr[{','.join(sorted(extras))}]"], "label"),
    )
    declined = _recording_wizard()
    declined.selected_extras = {"demo", "ml"}
    declined._print_done()
    declined_text = " ".join(declined.console.export_text().split())
    assert "needs the demo extra" in declined_text
    # The command for this install, not a hard-coded `uv tool install`.
    assert "uv add 'bibr[demo]'" in declined_text

    installed = _recording_wizard()
    installed.selected_extras = {"demo", "ml"}
    installed._extras_installed = True
    installed._print_done()
    assert "needs the demo extra" not in installed.console.export_text()


def test_local_provider_writes_registry_selection(monkeypatch):
    """Picking local + the recommended model writes backend, model id, quirk env."""
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "1"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "vllm"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b"
    assert wizard.env_vars["LLM_CHAT_TEMPLATE_KWARGS"] == '{"enable_thinking": false}'
    assert "LLM_PROVIDER" not in wizard.env_vars


def test_local_provider_cuda_can_select_the_students_llama_variant(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "3"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "llama-cpp"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0"


def test_local_provider_cuda_can_select_the_4b_w4a16_build(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "2"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "vllm"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-W4A16"


def test_local_provider_custom_hf_id(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    _feed_prompts(monkeypatch, ["local", "custom", "my-org/my-model"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "vllm"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "my-org/my-model"
    assert "LLM_PROVIDER" not in wizard.env_vars


def test_local_provider_writes_quirk_env(monkeypatch):
    """gemma-4-e4b carries LLM_INSTRUCTOR_MODE=json into the written env."""
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    _feed_prompts(monkeypatch, ["local", "gemma-4-e4b", "1"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "vllm"
    assert wizard.env_vars["LLM_INSTRUCTOR_MODE"] == "json"


def test_local_provider_mac_uses_vllm_mlx_and_warns_experimental(monkeypatch):
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("mlx", 32.0))
    monkeypatch.setattr(
        "bibr.local.rapid_mlx.rapid_mlx_unavailable_reason",
        lambda executable=None: "'rapid-mlx' was not found or is not executable",
    )
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "1"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "vllm-mlx"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-mlx-8bit"
    text = wizard.console.export_text().lower()
    assert "experimental" in text
    assert "hosted model" in text
    assert "cloud api" in text


def test_local_provider_no_hardware_shows_all_variants(monkeypatch):
    monkeypatch.setattr("bibr.setup_wizard.sys.platform", "linux")
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "1"])
    wizard._step_llm_provider()
    # Unknown hardware: default to the cuda variant list, unfiltered.
    assert wizard.env_vars["LLM_BACKEND"] == "vllm"


def test_local_provider_small_vram_selects_gguf_quant(monkeypatch):
    """A 6 GB CUDA card picks the llama.cpp backend + the fitting 4B GGUF quant."""
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 6.0))
    _feed_prompts(monkeypatch, ["local", "bibr-extract-4b", "1"])
    wizard._step_llm_provider()
    assert wizard.env_vars["LLM_BACKEND"] == "llama-cpp"
    assert wizard.env_vars["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q4_K_M"
    text = wizard.console.export_text().lower()
    # The 5 GB GGUF quant fits a 6 GB card cleanly — no "doesn't fit" warning.
    assert "no variant fits" not in text


def test_test_connection_local_skips_by_default(monkeypatch):
    """Local backend: opt-in launch test defaults to skip (no server started)."""
    wizard = _recording_wizard()
    wizard.env_vars = {"LLM_BACKEND": "vllm", "LLM_LOCAL_MODEL": "numind/NuExtract3"}
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    called = []
    monkeypatch.setattr(wizard, "_test_local_server", lambda: called.append(True))
    wizard._step_test_connection()
    assert called == []


def test_test_connection_local_runs_when_confirmed(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {"LLM_BACKEND": "vllm-mlx", "LLM_LOCAL_MODEL": "numind/NuExtract3-mlx-nvfp4"}
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)
    called = []
    monkeypatch.setattr(wizard, "_test_local_server", lambda: called.append(True))
    wizard._step_test_connection()
    assert called == [True]


# ---------------------------------------------------------------------------
# Smoke-test step (6/6)
# ---------------------------------------------------------------------------


def test_smoke_test_declines_by_default():
    wizard = _quiet_wizard()
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=False),
        patch("bibr.api.chew_file") as mock_chew,
    ):
        wizard._step_smoke_test()
    mock_chew.assert_not_called()


def _smoke_export(*, n_authors: int, n_refs: int) -> dict:
    return {
        "paper_id": "sample",
        "schema_version": "13.0",
        "source": {
            "file_name": "sample_paper.pdf",
            "sha256": "5a" * 32,
            "input_format": "pdf",
        },
        "metadata": {
            "title": "The Coefficient of Rodential Efficiency: A Synthetic Benchmark",
            "keywords": [],
            "doi": None,
        },
        "author": [
            {
                "author_id": index + 1,
                "given": f"Author{index + 1}",
                "family": "Example",
                "corresponding": False,
            }
            for index in range(n_authors)
        ],
        "affiliation": [],
        "funding": [],
        "section": [],
        "text": [],
        "bib": [{"bib_id": index + 1} for index in range(n_refs)],
        "bib_author": [],
        "xref": [],
        "url": [],
        "figure": [],
        "table": [],
        "footnote": [],
        "equation": [],
        "stat": [],
        "supplement": [],
        "subject": [],
        "contributor": [],
        "review": [],
        "review_text": [],
        "metadata_match": [],
        "affiliation_match": [],
        "funding_match": [],
        "bib_match": [],
        "extraction": {
            "producer": {"name": "bibr", "version": "0.0.0-test"},
            "completed_at": "2026-09-22T10:00:00Z",
        },
    }


def test_smoke_test_success_prints_title_authors_refs():
    from bibr.api import Result

    fake_data = _smoke_export(n_authors=2, n_refs=10)
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}  # the standard test reads the references
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", return_value=Result(fake_data)) as mock_chew,
    ):
        wizard._step_smoke_test()
    assert mock_chew.called
    text = wizard.console.export_text()
    assert "Rodential Efficiency" in text
    assert "Authors: 2" in text
    assert "References: 10" in text
    assert "succeeded" in text.lower()
    assert not wizard.failed_checks


def test_a_structure_only_test_extraction_prints_no_reference_count():
    """The LLM tiers' test skips the references: "References: 0" would read as a failure."""
    from bibr.api import Result

    wizard = _recording_wizard()
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", return_value=Result(_smoke_export(n_authors=2, n_refs=0))),
    ):
        wizard._step_smoke_test()

    assert "References" not in wizard.console.export_text()


def test_smoke_test_uses_quick_no_llm_pipeline_options():
    from bibr.api import Result

    fake_data = _smoke_export(n_authors=0, n_refs=0)
    wizard = _recording_wizard()
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", return_value=Result(fake_data)) as mock_chew,
    ):
        wizard._step_smoke_test()

    assert mock_chew.call_count == 1
    _, kwargs = mock_chew.call_args
    assert kwargs == {"pages": "1", "no_llm": True, "refs": "off"}


def test_smoke_test_missing_extra_hint():
    """ImportError (missing extra) surfaces the exact `uv sync --extra` line."""
    wizard = _recording_wizard()
    err = ImportError(
        "Layout detection (LayoutDetector) requires the 'ml' extra: "
        "pip install 'bibr[ml]' (or uv sync --extra ml)"
    )
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=err),
    ):
        wizard._step_smoke_test()  # must not raise
    text = wizard.console.export_text()
    assert "uv sync --extra ml" in text
    assert "bibr doctor" in text


def test_smoke_test_ocr_unreachable_hint():
    """UpstreamServiceError('ocr', ...) surfaces the backend's launch command."""
    from bibr.exceptions import UpstreamServiceError

    wizard = _recording_wizard()
    wizard.env_vars = {"OCR_BACKEND": "glm-http"}
    err = UpstreamServiceError(
        "ocr",
        "GLM-OCR server at http://localhost:8080 is unreachable (ConnectError). "
        "Check the URL and that the server is running.",
    )
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=err),
    ):
        wizard._step_smoke_test()
    text = wizard.console.export_text()
    assert "sglang.launch_server" in text or "vllm serve" in text
    assert "OCR_BASE_URL" in text
    assert "bibr doctor" in text


def test_smoke_test_auth_error_hint_names_key_env():
    """UpstreamServiceError('LLM', ...) wrapping an auth failure names the env var."""
    from bibr.exceptions import UpstreamServiceError

    wizard = _recording_wizard()
    wizard.env_vars = {"LLM_PROVIDER": "google"}
    err = UpstreamServiceError(
        "LLM",
        "Failed to extract title/keywords",
        Exception("Error code: 401 - {'error': 'invalid API key'}"),
    )
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=err),
    ):
        wizard._step_smoke_test()
    text = wizard.console.export_text()
    assert "GOOGLE_API_KEY" in text
    assert "bibr doctor" in text


def test_smoke_test_generic_exception_does_not_crash_wizard():
    """An unmapped exception still exits the step cleanly (config already saved)."""
    wizard = _recording_wizard()
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=RuntimeError("boom")),
    ):
        wizard._step_smoke_test()  # must not raise
    text = wizard.console.export_text()
    assert "already saved" in text.lower()
    assert "bibr doctor" in text


def test_smoke_test_generic_exception_redacts_api_key():
    """A raw exception message that echoes the configured API key must never be
    printed verbatim — SDK errors sometimes echo the request URL/auth header
    back (e.g. Google's ``?key=AIza...``)."""
    wizard = _recording_wizard()
    fake_key = "AIzaFAKEFAKEFAKEFAKEFAKE1234"
    wizard.env_vars = {"LLM_PROVIDER": "google", "GOOGLE_API_KEY": fake_key}
    err = RuntimeError(
        f"POST https://generativelanguage.googleapis.com/v1/models?key={fake_key} failed"
    )
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=err),
    ):
        wizard._step_smoke_test()  # must not raise
    text = wizard.console.export_text()
    assert fake_key not in text
    assert "***" in text


def test_reload_settings_in_place_updates_future_runtime_snapshots(monkeypatch):
    """Reloading process settings affects new runtimes without installing a
    mutable singleton reference inside runtime client modules."""
    import bibr.clients.llm as llm_mod
    import bibr.config as config_mod
    from bibr.setup_wizard import _reload_settings_in_place

    assert not hasattr(llm_mod, "Settings")

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    try:
        _reload_settings_in_place()

        assert config_mod.Settings.llm.provider == "anthropic"
        client = llm_mod.LLMClient()
        assert client._settings.llm.provider == "anthropic"
        assert client._settings is not config_mod.Settings
    finally:
        # Undo the env var now (inside the test, not at fixture teardown) and
        # reload again so the process-global singleton doesn't leak "anthropic"
        # into later tests in this session.
        monkeypatch.undo()
        _reload_settings_in_place()


def test_main_advanced_runs_advanced_wizard(monkeypatch, tmp_path):
    calls = []
    # The suite disables .env loading, and setup refuses to run then.
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr", "--advanced"])
    monkeypatch.setattr(
        "bibr.setup_wizard.SetupWizard.run_advanced",
        lambda self: calls.append("advanced"),
        raising=False,
    )
    monkeypatch.setattr("bibr.setup_wizard.SetupWizard.run", lambda self: calls.append("easy"))

    from bibr.setup_wizard import main

    main()

    assert calls == ["advanced"]


@pytest.mark.slow
@pytest.mark.network  # real chew: downloads the GLM-OCR GGUF weights by design; opts out of the socket guard.
def test_smoke_test_real_extraction_no_llm():
    """Real end-to-end chew() over the packaged sample PDF — no API keys needed.

    Uses ``ocr="glm-llama"`` (llama.cpp backend) and ``no_llm=True`` so the run
    needs no cloud credentials; the llama.cpp GGUF weights are the smallest
    GLM-OCR variant bibr ships a backend for.
    """
    import importlib.resources as resources

    from bibr.api import chew

    resource = resources.files("bibr.data").joinpath("sample_paper.pdf")
    with resources.as_file(resource) as sample_path:
        result = chew(sample_path, ocr="glm-llama", no_llm=True)

    assert result.ok
    assert isinstance(result.data, dict)
    assert result.data.get("metadata") is not None


@pytest.mark.parametrize(
    ("hardware", "ram", "expected"),
    [
        (("cuda", 6.0), 32.0, "aggressive"),  # 6 GB A1000
        (("cuda", 24.0), 64.0, "balanced"),  # 3090/4090
        (("mlx", 16.0), 16.0, "balanced"),  # 16 GB Apple Silicon (OCR/LLM don't coexist)
        (("mlx", 64.0), 64.0, "balanced"),  # Mac Studio
        ((None, None), 4.0, "aggressive"),  # no accelerator, low RAM
    ],
)
def test_step_memory_mode_shows_the_resolved_mode_and_writes_nothing(
    monkeypatch, hardware, ram, expected
):
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: hardware)
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: ram)
    monkeypatch.setattr("bibr.local.pipeline._cuda_card_stays_empty", lambda *_: False)

    wizard = SetupWizard()
    with wizard.console.capture() as shown:
        wizard._step_memory_mode()

    assert f"Memory mode: {expected}" in shown.get()
    assert "PIPELINE_MEMORY_MODE" not in wizard.env_vars


@pytest.mark.parametrize(
    ("llm_backend", "expected"),
    [
        ("cloud", "balanced"),
        (None, "balanced"),
        ("local", "aggressive"),
        ("vllm", "aggressive"),
        ("llama-cpp", "aggressive"),
    ],
)
def test_step_memory_mode_follows_the_llm_step(monkeypatch, llm_backend, expected):
    """A 10 GB card runs aggressive only when bibr's own LLM server shares it;
    a cloud LLM with local OCR keeps balanced (batches of 8)."""
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 10.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)

    monkeypatch.setattr("bibr.local.pipeline._cuda_card_stays_empty", lambda *_: False)

    wizard = SetupWizard()
    if llm_backend is not None:
        wizard.env_vars["LLM_BACKEND"] = llm_backend
    with wizard.console.capture() as shown:
        wizard._step_memory_mode()

    assert f"Memory mode: {expected}" in shown.get()
    assert "PIPELINE_MEMORY_MODE" not in wizard.env_vars


# ---------------------------------------------------------------------------
# New simple-flow behaviour: weak-hardware fork, plan preview, ordering
# ---------------------------------------------------------------------------


def test_weak_hardware_private_server_path_writes_urls(tmp_path, monkeypatch):
    """Weak machine + 'I have a private server' → URL prompts; env gets OCR_BASE_URL."""
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 8.0)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())

    prompts = iter(["https://ocr.box:8080", "https://llm.box/v1", "local", "nuextract"])

    def confirm(prompt, **k):
        # Accept only "do you have a private server?"; decline install + smoke.
        return "private OCR/LLM server" in prompt

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)

    wizard.run()

    content = wizard.env_path.read_text()
    assert "OCR_BACKEND=glm-http" in content
    assert "OCR_BASE_URL=https://ocr.box:8080" in content
    assert "LLM_BASE_URL=https://llm.box/v1" in content
    assert "LLM_PROVIDER=openai" in content
    # Cloud never entered the picture.
    assert "GOOGLE_API_KEY" not in content


def test_weak_hardware_cloud_consent_writes_claude_for_ocr_and_extraction(tmp_path, monkeypatch):
    """Weak machine + no private server + cloud consent → cloud_fallback env."""
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 8.0)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())

    def confirm(prompt, **k):
        # Consent only to the cloud (Anthropic) prompt; decline the private
        # server, install, connection test, and smoke test.
        return "Anthropic" in prompt

    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: "sk-ant")

    wizard.run()

    content = wizard.env_path.read_text()
    assert "OCR_BACKEND=anthropic" in content
    assert "OCR_VISION_MODEL=claude-haiku-5-5" in content
    assert "LLM_PROVIDER=anthropic" in content
    assert "LLM_MODEL=claude-haiku-5-5" in content
    assert "ANTHROPIC_API_KEY=sk-ant" in content
    assert "GOOGLE_API_KEY" not in content


def test_cloud_consent_defaults_to_no(monkeypatch):
    """Pressing Enter at the cloud consent question must not send content to Anthropic."""
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 8.0)
    monkeypatch.setattr(wizard, "run_advanced", lambda: None)
    defaults = {}

    def confirm(prompt, **k):
        defaults[prompt] = k.get("default")
        return False

    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)

    wizard.run()

    assert defaults["Send document-derived content to Anthropic Claude?"] is False
    assert wizard.env_vars == {}


def test_cloud_consent_declined_offers_advanced_handoff(monkeypatch):
    """Declining cloud consent must offer --advanced, not SystemExit; yes → run_advanced."""
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 8.0)
    called = []
    monkeypatch.setattr(wizard, "run_advanced", lambda **k: called.append(True))

    def confirm(prompt, **k):
        # Decline the private-server and cloud prompts; accept only the
        # --advanced handoff so run_advanced() is invoked.
        return "advanced wizard" in prompt

    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)

    wizard.run()  # must not raise SystemExit

    assert called == [True]
    assert wizard.env_vars == {}


def test_install_failure_after_env_written_keeps_config(tmp_path, monkeypatch):
    """A failed extras install after .env is written must say config is already saved."""
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    setup = RecommendedSetup(
        tier="fully_local",
        env={
            "OCR_BACKEND": "glm-llama",
            "LLM_BACKEND": "vllm",
            "LLM_LOCAL_MODEL": "numind/NuExtract3",
            "PIPELINE_MEMORY_MODE": "balanced",
        },
        extras={"ml"},
        preset_name="recommended-local",
        privacy_summary="stays local",
        download_summary="downloads GB",
        runtime_summary="slow",
        required_prompts=("install_extras", "smoke_test"),
    )
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 24.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 64.0)
    monkeypatch.setattr("bibr.setup_wizard._build_recommended_setup", lambda **k: setup)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())
    monkeypatch.setattr("bibr.setup_wizard.shutil.which", lambda name: "/bin/uv")
    monkeypatch.setattr(
        "bibr.setup_wizard.subprocess.run",
        MagicMock(return_value=MagicMock(returncode=1, stderr="No solution found", stdout="")),
    )
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", _no_to_standard(lambda *a, **k: True))

    with pytest.raises(SystemExit):
        wizard.run()

    assert wizard.env_path.exists()  # .env survives the failed install
    text = wizard.console.export_text().lower()
    assert "already saved" in text


def test_smoke_test_confirm_default_simple_vs_advanced(monkeypatch):
    """Simple flow defaults the smoke-test prompt to yes; advanced keeps no."""
    wizard = _quiet_wizard()
    defaults = []

    def rec_confirm(prompt, **k):
        defaults.append(k.get("default"))
        return False  # decline so chew() never runs

    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", rec_confirm)

    wizard._step_smoke_test(header="Test extraction", confirm_default=True)
    assert defaults[-1] is True

    wizard._step_smoke_test()  # advanced defaults
    assert defaults[-1] is False


def test_write_env_fresh_section_placement(tmp_path):
    """REF_SEG_STRATEGY, PIPELINE_MEMORY_MODE, OCR_BASE_URL live under Models."""
    env_path = tmp_path / ".env"
    _write_env_fresh(
        env_path,
        {
            "REF_SEG_STRATEGY": "geom",
            "PIPELINE_MEMORY_MODE": "aggressive",
            "OCR_BASE_URL": "http://localhost:8080",
            "OCR_BACKEND": "glm-http",
        },
    )
    content = env_path.read_text()

    def section_of(key):
        section = None
        for line in content.splitlines():
            if line.startswith("# --- ") and line.endswith(" ---"):
                section = line[len("# --- ") : -len(" ---")]
            elif line.startswith(f"{key}="):
                return section
        return None

    assert section_of("REF_SEG_STRATEGY") == "Models"
    assert section_of("PIPELINE_MEMORY_MODE") == "Models"
    assert section_of("OCR_BASE_URL") == "Models"


def test_write_env_fresh_puts_the_run_mode_first(tmp_path):
    env_path = tmp_path / ".env"
    _write_env_fresh(env_path, {"LLM_PROVIDER": "anthropic", "PIPELINE_MODE": "xl"})

    lines = env_path.read_text().splitlines()

    assert lines.index("# --- Run mode ---") < lines.index("# --- LLM Provider ---")
    assert lines[lines.index("# --- Run mode ---") + 1] == "PIPELINE_MODE=xl"


def test_help_text_describes_new_flow():
    """Help text must drop the false 'reads existing .env' claim and describe the flow."""
    from bibr.setup_wizard import _HELP_TEXT

    text = " ".join(_HELP_TEXT.split())
    assert "offers them as defaults" not in text
    # What setup is for, and that bibr works without it.
    assert "bibr works without any setup" in text and "standard mode" in text
    # Where the answers go and when they apply.
    assert "saved to ./.env, which applies when you run bibr from this folder" in text
    assert "--global saves them to ~/.bibr/.env" in text
    assert 'Nothing is written before the "Save configuration" step' in text
    assert "merge (the default), overwrite (the old file is kept as .env.bak) or skip" in text
    # Options and the next commands, no implementation detail.
    for option in ("--advanced", "--global", "-h, --help"):
        assert option in text
    assert "bibr chew paper.pdf -o result.json" in text
    assert "LLM_BACKEND=cloud" not in text
    assert len(_HELP_TEXT.splitlines()) < 30


def test_plan_preview_shows_paddle_default_and_model(monkeypatch):
    """The plan preview describes Paddle-first OCR and the registry LLM model."""
    wizard = _recording_wizard()
    # Pin the backend: without this the resolved backend depends on whether the
    # host running the tests has rapid-mlx installed.
    with patch(
        "bibr.local.rapid_mlx.rapid_mlx_unavailable_reason",
        return_value="'rapid-mlx' was not found or is not executable",
    ):
        setup = _build_recommended_setup(
            platform_key="mlx",
            accelerator_memory_gb=32.0,
            system_memory_gb=32.0,
            sys_platform="darwin",
            machine="arm64",
        )
    # The OCR row names the route the automatic chain starts on the machine.
    from types import SimpleNamespace

    chain = [SimpleNamespace(backend="paddle-mlx-vlm"), SimpleNamespace(backend="glm-rapid-mlx")]
    monkeypatch.setattr("bibr.ocr.registry.resolve_backend_candidates", lambda *a, **k: chain)
    wizard._print_recommendation(setup)
    text = " ".join(wizard.console.export_text().split())

    assert "fully local" in text  # lowercase tier name, not "Fully Local"
    assert "PaddleOCR-VL on MLX-VLM, local; falls back to GLM-OCR on Rapid-MLX" in text
    assert "bibr extract 4B" in text
    assert "vllm-mlx" in text


@pytest.mark.parametrize("plat", ["linux", "win32", "darwin"])
def test_available_extras_all_exist_in_pyproject(monkeypatch, plat):
    """Offering an extra pyproject does not define makes ``uv sync`` fail and the
    advanced wizard exit before ``.env`` is written (the ``local-cuda`` regression)."""
    import tomllib
    from pathlib import Path

    monkeypatch.setattr("bibr.setup_wizard.sys.platform", plat)
    monkeypatch.setattr("platform.machine", lambda: "arm64" if plat == "darwin" else "x86_64")
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    defined = set(pyproject["project"]["optional-dependencies"])

    offered = set(_available_extras())

    assert offered <= defined, offered - defined
    assert "local-cuda" not in offered


def test_linux_local_plan_selects_the_vllm_extra():
    from bibr.setup_wizard import _platform_local_extra

    assert _platform_local_extra("linux", "x86_64", ocr_backend="paddle") == {"vllm"}
    assert _platform_local_extra("linux", "x86_64", ocr_backend="glm-llama") == set()
    assert _platform_local_extra("darwin", "arm64", ocr_backend="paddle") == {"local"}
    assert _platform_local_extra("win32", "AMD64", ocr_backend="paddle") == set()


# --- audit S8: setup-wizard findings ----------------------------------------


def _cloud_setup():
    return _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=1.0,
        allow_cloud=True,
    )


def _drive_cloud_setup(monkeypatch, tmp_path, wizard, *, first_key, retry_key):
    """Drive the recommended cloud flow through a mistyped-key retry."""
    wizard.env_path = tmp_path / ".env"
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())

    def fake_prompt(prompt, *args, **kwargs):
        if prompt == "Anthropic API key":
            return first_key
        if prompt == "API key":
            return retry_key
        return kwargs.get("default", "")

    def fake_confirm(prompt, *args, **kwargs):
        if "recommended extras" in prompt:
            return False
        if "LLM connection" in prompt:
            return True
        if "different API key" in prompt:
            return True
        if "test extraction" in prompt:
            return False
        return kwargs.get("default", True)

    calls = {"n": 0}

    def fake_ping(settings):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("401 Unauthorized: invalid API key")
        return "OK"

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", fake_prompt)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", fake_confirm)
    monkeypatch.setattr("bibr.clients.llm.ping_llm", fake_ping)
    wizard._finish_recommended_setup(_cloud_setup())


def test_recommended_cloud_retry_persists_the_corrected_key(tmp_path, monkeypatch):
    """A key fixed in the connection-test retry must reach .env, not just memory."""
    wizard = _recording_wizard()
    _drive_cloud_setup(
        monkeypatch,
        tmp_path,
        wizard,
        first_key="sk-ant-TYPO",
        retry_key="sk-ant-CORRECT",
    )

    assert wizard.env_vars["ANTHROPIC_API_KEY"] == "sk-ant-CORRECT"
    lines = [
        line
        for line in wizard.env_path.read_text().splitlines()
        if line.startswith("ANTHROPIC_API_KEY")
    ]
    assert lines == ["ANTHROPIC_API_KEY=sk-ant-CORRECT"]


def test_cloud_retry_skipped_write_leaves_env_alone(tmp_path, monkeypatch):
    """Choosing 'skip' at the save step still means no .env write on retry."""
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_path.write_text("ANTHROPIC_API_KEY=sk-old-key-placeholder\n", encoding="utf-8")
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())

    prompts = {"Anthropic API key": "sk-ant-TYPO", "API key": "sk-ant-CORRECT"}

    def fake_prompt(prompt, *args, **kwargs):
        if prompt.startswith(str(wizard.env_path)):
            return "skip"
        return prompts.get(prompt, kwargs.get("default", ""))

    def fake_confirm(prompt, *args, **kwargs):
        if "recommended extras" in prompt:
            return False
        if "LLM connection" in prompt:
            return True
        if "different API key" in prompt:
            return True
        if "test extraction" in prompt:
            return False
        return kwargs.get("default", True)

    calls = {"n": 0}

    def fake_ping(settings):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("401 Unauthorized: invalid API key")
        return "OK"

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", fake_prompt)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", fake_confirm)
    monkeypatch.setattr("bibr.clients.llm.ping_llm", fake_ping)
    wizard._finish_recommended_setup(_cloud_setup())

    assert wizard.env_vars["ANTHROPIC_API_KEY"] == "sk-ant-CORRECT"
    assert wizard.env_path.read_text() == "ANTHROPIC_API_KEY=sk-old-key-placeholder\n"


def test_install_command_pins_the_running_interpreter(tmp_path):
    """Outside a project env, uv must install into sys.executable, not cwd's venv."""
    from bibr.setup_wizard import _install_command_for_extras

    unrelated = tmp_path / "other-project"
    unrelated.mkdir()
    (unrelated / ".venv").mkdir()  # a stranger's venv must not catch the install

    cmd, _label = _install_command_for_extras({"ml"}, cwd=tmp_path, uv_bin="/usr/bin/uv")

    assert cmd[:4] == ["/usr/bin/uv", "pip", "install", "--python"]
    assert cmd[4] == sys.executable


def test_advanced_step4_honours_the_step1_ml_decline(monkeypatch):
    """Declining ml in step 1 gives a hint in step 4 — no install, no re-ask, no exit."""
    wizard = _recording_wizard()
    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_extras()
    assert "ml" not in wizard.selected_extras

    prompts = iter(["", "sat-6l-sm", "paddle", "ner"])
    installs: list[str] = []
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: False)
    monkeypatch.setattr(
        wizard, "_install_selected_extras", lambda reason="": installs.append(reason)
    )
    monkeypatch.setattr(
        "bibr.setup_wizard._install_command_for_extras",
        lambda extras, **_k: (["uv", "pip", "install", f"bibr[{','.join(sorted(extras))}]"], ""),
    )

    wizard._step_external_services()

    assert "ml" not in wizard.selected_extras
    assert installs == []
    text = wizard.console.export_text()
    assert "declined in step 3" in text
    # The hint names the command that adds the extra later.
    assert "Add it later with: uv pip install 'bibr[ml]'" in text


def test_advanced_step4_skips_install_when_step1_ml_is_present(monkeypatch):
    """Accepting ml in step 1 must not reinstall it in step 4 once importable."""
    wizard = _recording_wizard()
    wizard.selected_extras = {"ml"}
    prompts = iter(["", "sat-6l-sm", "paddle", "ner"])
    installs: list[str] = []
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(prompts))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    monkeypatch.setattr("bibr.setup_wizard._ml_extra_available", lambda: True)
    monkeypatch.setattr(
        wizard, "_install_selected_extras", lambda reason="": installs.append(reason)
    )

    wizard._step_external_services()

    assert installs == []
    assert "declined in step 1" not in wizard.console.export_text()


def test_smoke_hint_keeps_bracketed_extra_names(monkeypatch):
    """Install hints like 'bibr[torch]' must survive Rich markup, printed once."""
    from bibr.exceptions import ConfigurationError, ProcessingError

    wizard = _recording_wizard()
    wizard.env_vars = {"OCR_BACKEND": "paddle"}
    message = (
        "ML_RUNTIME=torch but torch is not installed. Install it with pip install 'bibr[torch]'"
    )
    # chew() reports a bad setting wrapped: the pipeline raises
    # ProcessingError('Layout initialization failed: ...') from the
    # ConfigurationError (see bibr/pipeline/pipeline.py).
    chained = ProcessingError(
        f"Layout initialization failed: {message}",
        error_code="layout_failed",
        failed_stage="layout",
    )
    chained.__cause__ = ConfigurationError(message)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)
    with patch("bibr.api.chew_file", side_effect=chained):
        wizard._step_smoke_test()

    text = wizard.console.export_text()
    assert "pip install 'bibr[torch]'" in text
    assert "\\[torch]" not in text
    assert text.count("ML_RUNTIME=torch") == 1
    assert "Unexpected error" not in text


def test_caused_by_configuration_error_walks_the_chain():
    """Bare, chained (cause/context) and unrelated failures classify correctly."""
    from bibr.exceptions import ConfigurationError, ProcessingError
    from bibr.setup_wizard import _caused_by_configuration_error

    assert _caused_by_configuration_error(ConfigurationError("bad value"))
    chained = ProcessingError("Layout initialization failed: bad value")
    chained.__cause__ = ConfigurationError("bad value")
    assert _caused_by_configuration_error(chained)
    outer = ProcessingError("outer")
    outer.__context__ = ConfigurationError("implicit context")
    assert _caused_by_configuration_error(outer)
    assert not _caused_by_configuration_error(RuntimeError("boom"))


def test_install_failure_detail_keeps_bracketed_extra_names(monkeypatch, tmp_path):
    """uv stderr naming 'bibr[vllm]' must print in full, not eaten as Rich markup."""
    import subprocess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bibr.setup_wizard.shutil.which", lambda name: "/bin/uv")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Because bibr[vllm] depends on vllm>=0.24"
        )

    monkeypatch.setattr("bibr.setup_wizard.subprocess.run", fake_run)
    wizard = _recording_wizard()
    wizard.selected_extras = {"vllm"}

    with pytest.raises(SystemExit):
        wizard._install_selected_extras()

    text = wizard.console.export_text()
    # The detail line, not the (always escaped) command line above it: without
    # escape() Rich eats '[vllm]' as a style tag and prints 'Because bibr depends'.
    assert "Because bibr[vllm] depends" in text
    assert "vllm>=0.24" in text


def test_smoke_import_error_hint_keeps_brackets(monkeypatch):
    """An ImportError carrying the torch hint must print 'bibr[torch]' literally."""
    from bibr.utils.ml_extra import torch_extra_hint

    wizard = _recording_wizard()
    err = ImportError(
        f"Layout detection (LayoutDetector) requires the 'ml' extra: {torch_extra_hint()}"
    )
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)
    with patch("bibr.api.chew_file", side_effect=err):
        wizard._step_smoke_test()

    text = wizard.console.export_text()
    # The message prints once, on the (escaped) 'Test extraction failed' line;
    # unescaped it would render as "pip install 'bibr'".
    assert text.count("bibr[torch]") == 1
    assert "uv sync --extra torch" in text


def test_connection_error_keeps_brackets(monkeypatch):
    """A connect failure mentioning '[...]' must print it, not eat it as markup."""
    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "google",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "GOOGLE_API_KEY": "AIza-test-key-placeholder",
    }
    answers = iter([True, False])
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: next(answers))

    def fake_ping(_settings):
        raise ConnectionError("model [llama3] not found on the server")

    monkeypatch.setattr("bibr.clients.llm.ping_llm", fake_ping)

    wizard._offer_llm_connection_test()

    text = wizard.console.export_text()
    assert "Couldn't connect" in text
    # Without escape() Rich eats '[llama3]' as a style tag ('model  not found').
    assert "model [llama3] not found" in text


def test_run_validation_tests_the_private_server_llm(monkeypatch):
    """The private-server tier collects URL/key/model, so it gets the connection test."""
    wizard = _recording_wizard()
    calls = []
    monkeypatch.setattr(wizard, "_offer_llm_connection_test", lambda: calls.append("llm"))
    monkeypatch.setattr(wizard, "_offer_local_server_test", lambda: calls.append("local"))

    setup = _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=1.0,
        allow_cloud=False,
    )
    assert setup.tier == "private_server"
    wizard._run_validation(setup)

    assert calls == ["llm"]


# --- the 10–11 GB llama.cpp pair -------------------------------------------

_LLAMA_SERVER = "/opt/llama.cpp/llama-server"


def _pair_setup(**server):
    from bibr.setup_wizard import SetupLlamaServer

    return _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=10.0,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
        llama_server=SetupLlamaServer(**server),
    )


def test_recommended_setup_10_gb_runs_the_pair_on_a_qualifying_llama_server():
    """An RTX 3080 10 GB with a CUDA llama-server of build 11282 or newer gets
    the 4B GGUF Q8_0 and GLM-OCR on it: 148 against 85 papers an hour on the
    same 48 papers, passing 40 against W4A16's 39."""
    setup = _pair_setup(command=(_LLAMA_SERVER,), build=11282)
    assert setup.env["LLM_BACKEND"] == "llama-cpp"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0"
    assert setup.env["OCR_BACKEND"] == "glm-llama"
    assert setup.memory_mode == "aggressive"
    assert "vllm" not in setup.extras
    summary = setup.runtime_summary
    assert f"{_LLAMA_SERVER} (build 11282)" in summary
    assert "GLM-OCR both run on the CUDA llama.cpp server" in summary
    assert "148 papers an hour against 85" in summary
    assert "40 and 39 of 48" in summary
    assert "150" in summary and "141" in summary
    assert "`bibr setup --advanced` sets up the W4A16 build on vLLM" in summary
    # --llm local resolves vLLM on this card, which cannot serve the GGUF build.
    assert "Run plain `bibr chew`: `--llm local` picks vLLM on this card" in summary
    assert "--advanced" in setup.fallback_hint and "W4A16" in setup.fallback_hint
    assert setup.note == ""


def test_recommended_setup_10_gb_keeps_w4a16_beside_a_rejected_llama_server():
    setup = _pair_setup(command=(_LLAMA_SERVER,), rejected="build 11000 below 11282")
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert setup.env["LLM_LOCAL_MODEL"] == "scienceverse/bibr-extract-qwen35-4b-W4A16"
    assert "vllm" in setup.extras
    assert setup.note == (
        f"Found llama.cpp at {_LLAMA_SERVER} but not using it: build 11000 below 11282. "
        "The 4B W4A16 build runs on vLLM instead."
    )
    assert setup.fallback_hint == ""


def test_recommended_setup_10_gb_without_a_llama_server_is_unchanged():
    setup = _pair_setup()
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert setup.note == "" and setup.fallback_hint == ""


@pytest.mark.parametrize("vram_gb", [12.0, 16.0, 24.0])
def test_a_qualifying_llama_server_changes_nothing_from_12_gb(vram_gb):
    from bibr.setup_wizard import SetupLlamaServer

    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=vram_gb,
        system_memory_gb=32.0,
        sys_platform="linux",
        machine="x86_64",
        llama_server=SetupLlamaServer(command=(_LLAMA_SERVER,), build=11282),
    )
    assert setup.env["LLM_BACKEND"] == "vllm"
    assert "vllm" in setup.extras
    assert _LLAMA_SERVER not in setup.runtime_summary


def _run_easy_setup(monkeypatch, probe, *, build=11282, wizard=None):
    """Run the easy wizard on an RTX 3080 10 GB up to the plan, then decline."""
    wizard = wizard or _recording_wizard()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("bibr.setup_wizard.platform_lib.machine", lambda: "x86_64")
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 10.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)
    monkeypatch.setattr("bibr.setup_wizard._probe_llama_server", probe)
    monkeypatch.setattr("bibr.local.llama_cpp.probe_build_number", lambda prefix: build)
    monkeypatch.setattr("bibr.local.llama_cpp.find_llama_server", lambda: [_LLAMA_SERVER])
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    wizard.run()
    return wizard.console.export_text()


def test_easy_setup_prints_the_llama_server_it_runs_the_pair_on(monkeypatch):
    text = " ".join(_run_easy_setup(monkeypatch, lambda: ([_LLAMA_SERVER], None)).split())
    assert "bibr-extract-qwen35-4b-GGUF:Q8_0 via llama-cpp" in text
    assert "glm-llama" in text
    assert f"{_LLAMA_SERVER} (build 11282)" in text
    assert "bibr setup --advanced" in text
    assert "vllm" not in text.split("Extras", 1)[1].split("Memory", 1)[0]


def test_easy_setup_prints_one_line_for_a_rejected_llama_server(monkeypatch):
    reason = "CUDA could not start in this build (driver older than the build's CUDA?)"
    text = " ".join(_run_easy_setup(monkeypatch, lambda: (None, reason)).split())
    assert "bibr-extract-qwen35-4b-W4A16 via vllm" in text
    assert f"Found llama.cpp at {_LLAMA_SERVER} but not using it: {reason}." in text


def _record_statuses(monkeypatch, wizard, events):
    """Record the wizard's status lines, and what ran while each was up."""
    import contextlib

    @contextlib.contextmanager
    def status(message, *args, **kwargs):
        events.append(("status", message))
        yield
        events.append(("done", message))

    monkeypatch.setattr(wizard.console, "status", status)


def test_easy_setup_shows_a_status_line_while_it_probes_the_llama_server(monkeypatch):
    events = []
    wizard = _recording_wizard()
    _record_statuses(monkeypatch, wizard, events)
    _run_easy_setup(
        monkeypatch,
        lambda: events.append(("probe",)) or ([_LLAMA_SERVER], None),
        wizard=wizard,
    )
    message = "Checking the llama.cpp server on PATH …"
    assert events == [("status", message), ("probe",), ("done", message)]


def test_easy_setup_on_a_12_gb_card_never_looks_for_a_llama_server(monkeypatch):
    probed = []
    events = []
    wizard = _recording_wizard()
    _record_statuses(monkeypatch, wizard, events)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: ("cuda", 12.0))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)
    monkeypatch.setattr(
        "bibr.setup_wizard._probe_llama_server", lambda: probed.append(1) or ([_LLAMA_SERVER], None)
    )
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)
    wizard.run()
    assert probed == []
    assert events == []


def test_smoke_test_failure_after_the_pair_names_the_w4a16_alternative(monkeypatch):
    wizard = _recording_wizard()
    setup = _pair_setup(command=(_LLAMA_SERVER,), build=11282)
    monkeypatch.setattr(wizard, "_collect_required_prompts", lambda s: None)
    monkeypatch.setattr(wizard, "_step_write_env", lambda **k: None)
    monkeypatch.setattr(wizard, "_offer_extras_install", lambda: None)
    monkeypatch.setattr(wizard, "_run_validation", lambda s: None)
    monkeypatch.setattr(wizard, "_print_done", lambda: None)
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=RuntimeError("GLM-OCR server failed to start")),
    ):
        wizard._finish_recommended_setup(setup)
    text = " ".join(wizard.console.export_text().split())
    assert "Test extraction failed" in text
    assert "`bibr setup --advanced` sets up the 4B W4A16 build on vLLM instead" in text


def test_smoke_test_failure_without_the_pair_names_no_alternative(monkeypatch):
    wizard = _recording_wizard()
    with (
        patch("bibr.setup_wizard.Confirm.ask", return_value=True),
        patch("bibr.api.chew_file", side_effect=RuntimeError("boom")),
    ):
        wizard._step_smoke_test()
    assert "--advanced" not in wizard.console.export_text()


@pytest.mark.parametrize(
    ("backend", "runtime"),
    [
        ("vllm-mlx", "bibr.local.ocr.VllmMlxServer"),
        ("rapid-mlx", "bibr.local.rapid_mlx.RapidMlxServer"),
    ],
)
def test_mlx_server_check_reports_url_and_stops_server(monkeypatch, backend, runtime):
    """Use the real LLM wrappers with only their managed process replaced."""
    from bibr.config import Settings

    wizard = _recording_wizard()
    wizard.env_vars = {"LLM_BACKEND": backend, "LLM_LOCAL_MODEL": "test-model"}
    monkeypatch.setenv("LLM_LOCAL_MODEL", "unset")
    monkeypatch.setattr(Settings.llm, "local_model", "unset")

    with patch(runtime) as start:
        server = start.return_value
        server.base_url = "http://127.0.0.1:8123"
        wizard._test_local_server()

    assert "Server healthy at http://127.0.0.1:8123" in wizard.console.export_text()
    server.shutdown.assert_called_once_with()


def test_server_check_stops_server_even_if_status_fails(monkeypatch):
    from bibr.config import Settings

    wizard = _recording_wizard()
    wizard.env_vars = {"LLM_BACKEND": "vllm", "LLM_LOCAL_MODEL": "test-model"}
    monkeypatch.setenv("LLM_LOCAL_MODEL", "unset")
    monkeypatch.setattr(Settings.llm, "local_model", "unset")
    with (
        patch("bibr.local.vllm_llm.VllmLlmServer") as start,
        patch("bibr.setup_wizard.ui.ok", side_effect=RuntimeError("status failed")),
    ):
        wizard._test_local_server()

    start.return_value.shutdown.assert_called_once_with()
    assert "status failed" in wizard.console.export_text()


def test_local_server_test_failure_after_the_pair_names_the_w4a16_alternative(monkeypatch):
    wizard = _recording_wizard()
    wizard._fallback_hint = _pair_setup(command=(_LLAMA_SERVER,), build=11282).fallback_hint
    wizard.env_vars = {
        "LLM_BACKEND": "llama-cpp",
        "LLM_LOCAL_MODEL": "scienceverse/bibr-extract-qwen35-4b-GGUF:Q8_0",
    }

    class _Failing:
        def __init__(self):
            raise RuntimeError("unknown model architecture: 'qwen35'")

    monkeypatch.setattr("bibr.local.llama_cpp.LlamaCppLlmServer", _Failing)
    # The test sets LLM_LOCAL_MODEL itself; setenv makes monkeypatch restore it.
    monkeypatch.setenv("LLM_LOCAL_MODEL", "unset")
    wizard._test_local_server()
    text = " ".join(wizard.console.export_text().split())
    assert "Local server test failed" in text
    assert "retry with `bibr chew`." in text
    assert "`bibr setup --advanced` sets up the 4B W4A16 build on vLLM instead" in text


def test_windows_keeps_its_own_llama_cpp_plan_beside_a_qualifying_server():
    """Windows runs llama.cpp at every size already; the pair's summary, which
    compares it with vLLM, is for Linux."""
    from bibr.setup_wizard import SetupLlamaServer

    setup = _build_recommended_setup(
        platform_key="cuda",
        accelerator_memory_gb=10.0,
        system_memory_gb=32.0,
        sys_platform="win32",
        machine="AMD64",
        llama_server=SetupLlamaServer(command=(_LLAMA_SERVER,), build=11282),
    )
    assert setup.env["LLM_BACKEND"] == "llama-cpp"
    assert "llama-server" in setup.runtime_summary
    assert "--advanced" not in setup.runtime_summary
    assert setup.fallback_hint == ""


@pytest.mark.parametrize(
    ("vram_gb", "pair"),
    [(9.74, False), (9.75, True), (10.0, True), (11.0, True), (11.74, True), (11.75, False)],
)
def test_the_pair_band_is_the_aggressive_vllm_band(vram_gb, pair):
    from bibr.setup_wizard import _llama_pair_card

    assert _llama_pair_card("cuda", vram_gb, "linux") is pair


def test_the_pair_band_keeps_its_own_floor_if_vllm_reaches_smaller_cards(monkeypatch):
    """The band starts at VLLM_LLM_MIN_CARD_GB, not wherever the registry's
    smallest vLLM build happens to fit."""
    from bibr.setup_wizard import _llama_pair_card

    monkeypatch.setattr("bibr.setup_wizard.cuda_llm_backend_for", lambda memory_gb: "vllm")
    assert _llama_pair_card("cuda", 9.5, "linux") is False
    assert _llama_pair_card("cuda", 10.0, "linux") is True


# ---------------------------------------------------------------------------
# Standard mode first: the easy flow offers it, writes PIPELINE_MODE, and never a wrong .env
# ---------------------------------------------------------------------------

# What a machine with nothing configured holds: none of these in the shell.
_MODE_ENV_VARS = (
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
)

_PRIVATE_SERVER_PROMPT = "Do you have a private OCR/LLM server bibr can use?"
_CLOUD_PROMPT = "Send document-derived content to Anthropic Claude?"
_ADVANCED_PROMPT = "Switch to the advanced wizard for exact control now?"
_STANDARD_INSTEAD_PROMPT = "Set up standard mode instead?"

# (platform_key, accelerator GB, sys.platform, machine) of machines the plan is built for.
_MACHINES = {
    "linux cpu": (None, None, "linux", "x86_64"),
    "windows cpu": (None, None, "win32", "AMD64"),
    "apple silicon": ("mlx", 16.0, "darwin", "arm64"),
    "cuda 3 GB": ("cuda", 3.0, "linux", "x86_64"),
    "cuda 8 GB": ("cuda", 8.0, "linux", "x86_64"),
    "cuda 24 GB": ("cuda", 24.0, "linux", "x86_64"),
    "windows cuda 12 GB": ("cuda", 12.0, "win32", "AMD64"),
}


def _standard_setup(machine: str, monkeypatch=None, **kwargs) -> RecommendedSetup:
    platform_key, accel_gb, sys_platform, arch = _MACHINES[machine]
    if monkeypatch is not None:
        # The GPU-build rule asks nvidia-smi otherwise.
        monkeypatch.setattr("bibr.ocr.registry._nvidia_compute_capability", lambda: 8.6)
    return _build_recommended_setup(
        platform_key=platform_key,
        accelerator_memory_gb=accel_gb,
        system_memory_gb=16.0,
        sys_platform=sys_platform,
        machine=arch,
        standard=True,
        **kwargs,
    )


@pytest.mark.parametrize("machine", list(_MACHINES))
def test_standard_setup_is_the_same_plan_on_every_machine(machine, monkeypatch):
    """Standard mode needs no card, key, server or runtime, so no machine gets less than it."""
    setup = _standard_setup(machine, monkeypatch)

    assert setup.tier == "standard"
    assert setup.preset_name == "recommended-standard"
    assert setup.env["PIPELINE_MODE"] == "standard"
    assert setup.env["REF_PARSE_STRATEGY"] == "ner"
    assert setup.env["REF_SEG_STRATEGY"] == "geom"
    # Nothing to configure: no provider, key, endpoint or OCR route; the OCR route
    # stays automatic (a configured server or the machine's default).
    assert not {k for k in setup.env if k.startswith(("LLM_", "OCR_")) or k.endswith("_API_KEY")}
    # Nothing to install beyond the demo (and the GPU build of ONNX Runtime).
    assert not setup.extras & {"ml", "vllm", "local", "local-mlx"}
    assert "demo" not in setup.extras  # the web demo is not needed to extract
    assert setup.required_prompts == ("install_extras", "smoke_test")
    assert "private" not in setup.privacy_summary and "Anthropic" not in setup.privacy_summary


@pytest.mark.parametrize(
    ("machine", "capability", "installs_gpu"),
    [
        ("cuda 24 GB", None, True),  # nvidia-smi cannot tell: as in routing
        ("cuda 24 GB", 8.6, True),
        ("cuda 8 GB", 8.0, True),
        ("cuda 8 GB", 7.5, False),  # Turing: never measured with it
        ("windows cuda 12 GB", 8.6, False),  # none measured on Windows
        ("linux cpu", 8.6, False),
        ("apple silicon", 8.6, False),
    ],
)
def test_standard_setup_installs_the_gpu_extra_only_where_it_was_measured(
    monkeypatch, machine, capability, installs_gpu
):
    from bibr.ocr import registry

    monkeypatch.setattr(registry, "_nvidia_compute_capability", lambda: capability)
    assert ("gpu" in _standard_setup(machine).extras) is installs_gpu


@pytest.mark.parametrize(
    ("machine", "offers_local"),
    [
        ("cuda 24 GB", True),
        ("cuda 8 GB", True),
        ("apple silicon", True),
        ("cuda 3 GB", False),  # below the 5 GB floor of a local LLM and OCR
        ("linux cpu", False),
    ],
)
def test_viable_local_gates_only_the_optional_xl_upgrade(machine, offers_local, monkeypatch):
    """The hardware floor decides what the note offers beyond standard mode, not standard mode itself."""
    setup = _standard_setup(machine, monkeypatch)

    assert setup.tier == "standard"
    assert ("a local model" in setup.note) is offers_local
    assert "a private server or Claude in the cloud" in setup.note
    # `--xl` with nothing configured only reaches blockers: setup is the way to an LLM.
    assert "--xl" not in setup.note
    assert "`bibr setup`" in setup.note


@pytest.mark.parametrize(
    ("machine", "allow_cloud", "tier"),
    [
        ("cuda 24 GB", False, "fully_local"),
        ("linux cpu", False, "private_server"),
        ("linux cpu", True, "cloud_fallback"),
    ],
)
def test_the_xl_tiers_write_xl_mode_and_recommend_no_torch(machine, allow_cloud, tier):
    platform_key, accel_gb, sys_platform, arch = _MACHINES[machine]
    setup = _build_recommended_setup(
        platform_key=platform_key,
        accelerator_memory_gb=accel_gb,
        system_memory_gb=32.0,
        sys_platform=sys_platform,
        machine=arch,
        allow_cloud=allow_cloud,
    )

    assert setup.tier == tier
    assert setup.env["PIPELINE_MODE"] == "xl"
    assert "ml" not in setup.extras
    assert "demo" not in setup.extras  # the web demo is not needed to extract


def test_the_ml_extra_is_no_longer_called_recommended():
    from bibr.setup_wizard import EXTRAS

    assert "recommended" not in EXTRAS["ml"]
    assert "recommended" not in _available_extras()["ml"]


# --- the easy flow -----------------------------------------------------------


def _drive_easy_setup(
    monkeypatch,
    tmp_path,
    *,
    hardware=(None, None),
    answers=None,
    typed=None,
    existing=None,
    log=None,
    blocker=None,
):
    """Run ``SetupWizard.run`` on a described Linux machine and return the wizard.

    ``answers`` maps a confirmation's text to the answer; every other question gets
    its default, as pressing Enter would. ``typed`` does the same for prompts. The
    extras install and the smoke test are stubbed (the install would run uv, the
    test a real extraction); ``wizard.installed`` holds the extras the install was
    asked for. ``log`` collects every confirmation asked, with its default.
    ``blocker`` is what the local plan's blocker check finds (none by default).
    """
    answers = answers or {}
    typed = typed or {}
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    if existing is not None:
        wizard.env_path.write_text(existing, encoding="utf-8")
    wizard.installed = []

    def confirm(prompt, *args, **kwargs):
        if log is not None:
            log.append((prompt, kwargs.get("default")))
        return answers.get(prompt, kwargs.get("default", False))

    def prompt(question, *args, **kwargs):
        for text, value in typed.items():
            if question.startswith(text):
                return value
        return kwargs.get("default", "")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("bibr.setup_wizard.platform_lib.machine", lambda: "x86_64")
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: hardware)
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 32.0)
    monkeypatch.setattr("bibr.setup_wizard._probe_llama_server", lambda: (None, None))
    monkeypatch.setattr("bibr.ocr.registry._nvidia_compute_capability", lambda: 8.6)
    monkeypatch.setattr("bibr.setup_wizard._driver_cuda_version", lambda: (12, 4))
    monkeypatch.setattr("bibr.setup_wizard._plan_blocker", lambda env: blocker)
    monkeypatch.setattr("bibr.setup_wizard._ocr_server_answers", lambda url: True)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", confirm)
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", prompt)
    monkeypatch.setattr("bibr.clients.llm.ping_llm", lambda settings: "OK")
    monkeypatch.setattr(
        wizard,
        "_install_selected_extras",
        lambda *a, **k: wizard.installed.append(set(wizard.selected_extras)),
    )
    monkeypatch.setattr(wizard, "_step_smoke_test", lambda *a, **k: None)
    wizard.run()
    return wizard


def _written_keys(path) -> set[str]:
    return {line.partition("=")[0] for line in path.read_text().splitlines() if "=" in line.strip()}


def _read_back(monkeypatch, env_file):
    """What bibr reads from *env_file*: settings loaded from it, with nothing in the shell."""
    from bibr.config import GlobalSettings

    for var in _MODE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BIBR_ENV_FILE", str(env_file))
    return GlobalSettings()


def test_easy_setup_offers_standard_mode_first_with_yes_as_the_default(monkeypatch, tmp_path):
    log: list = []
    _drive_easy_setup(monkeypatch, tmp_path, log=log)

    assert log[0] == (STANDARD_MODE_PROMPT, True)
    # The questions of the old dead end are never asked of someone who takes standard mode.
    assert not [p for p, _d in log if "private" in p or "Anthropic" in p or "advanced" in p]


@pytest.mark.parametrize(
    "hardware",
    [(None, None), ("cuda", 3.0), ("cuda", 8.0), ("cuda", 24.0)],
    ids=["cpu", "cuda 3 GB", "cuda 8 GB", "cuda 24 GB"],
)
def test_pressing_enter_everywhere_finishes_setup_in_standard_mode(monkeypatch, tmp_path, hardware):
    """A user with no key and no GPU, or any other machine, ends with standard mode working."""
    wizard = _drive_easy_setup(monkeypatch, tmp_path, hardware=hardware)

    assert wizard.env_path.exists()
    assert _written_keys(wizard.env_path) == {
        "PIPELINE_MODE",
        "REF_SEG_STRATEGY",
        "REF_PARSE_STRATEGY",
        "CROSSREF_CONSOLIDATE",
    }
    settings = _read_back(monkeypatch, wizard.env_path)
    from bibr.run_mode import llm_configured, resolve_mode

    assert settings.pipeline.mode == "standard"
    assert resolve_mode(settings) == "standard"
    assert not llm_configured(settings)
    # The GPU build is offered on a card where bibr recommends it (not macOS or
    # Windows), never the demo or torch; Enter installs nothing, as it is large.
    import platform

    gpu = hardware[0] == "cuda" and _recommends_gpu_extra(sys.platform, platform.machine())
    assert wizard.installed == []
    text = " ".join(wizard.console.export_text().split())
    assert ("Recommended extras: gpu" in text) is gpu
    assert "Setup complete" in text
    assert not wizard.failed_checks


@pytest.mark.parametrize(
    ("hardware", "answers", "typed", "keys"),
    [
        pytest.param(
            ("cuda", 24.0),
            {STANDARD_MODE_PROMPT: False},
            {},
            {"LLM_BACKEND", "LLM_LOCAL_MODEL", "OCR_BACKEND"},
            id="local",
        ),
        pytest.param(
            (None, None),
            {STANDARD_MODE_PROMPT: False, _PRIVATE_SERVER_PROMPT: True},
            {"Private LLM API key": "private-key-000000"},
            {"LLM_PROVIDER", "LLM_BASE_URL", "OCR_BASE_URL"},
            id="private server",
        ),
        pytest.param(
            (None, None),
            {STANDARD_MODE_PROMPT: False, _CLOUD_PROMPT: True},
            {"Anthropic API key": "sk-ant-typed-000000"},
            {"LLM_PROVIDER", "ANTHROPIC_API_KEY", "OCR_BACKEND"},
            id="cloud",
        ),
    ],
)
def test_no_to_standard_enters_the_xl_tiers_and_writes_xl(
    monkeypatch, tmp_path, hardware, answers, typed, keys
):
    wizard = _drive_easy_setup(
        monkeypatch, tmp_path, hardware=hardware, answers=answers, typed=typed
    )

    assert keys <= _written_keys(wizard.env_path)
    settings = _read_back(monkeypatch, wizard.env_path)
    from bibr.run_mode import llm_configured, resolve_mode

    assert settings.pipeline.mode == "xl"
    assert resolve_mode(settings) == "xl"
    assert llm_configured(settings)
    # None of these tiers installs torch for the user.
    assert all("ml" not in extras for extras in wizard.installed)


def test_declining_every_xl_route_ends_in_standard_mode_not_an_empty_setup(monkeypatch, tmp_path):
    """The dead end: no private server, no cloud, no advanced wizard, and nothing saved."""
    log: list = []
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        answers={
            STANDARD_MODE_PROMPT: False,
            _PRIVATE_SERVER_PROMPT: False,
            _CLOUD_PROMPT: False,
            _ADVANCED_PROMPT: False,
        },
        log=log,
    )

    assert (_STANDARD_INSTEAD_PROMPT, True) in log
    assert "PIPELINE_MODE=standard" in wizard.env_path.read_text()
    assert "No XL route chosen" in wizard.console.export_text()


def test_declining_the_local_plan_also_ends_in_standard_mode(monkeypatch, tmp_path):
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 24.0),
        answers={
            STANDARD_MODE_PROMPT: False,
            "Use this configuration?": False,
            _ADVANCED_PROMPT: False,
        },
    )

    assert "PIPELINE_MODE=standard" in wizard.env_path.read_text()
    assert "LLM_BACKEND" not in wizard.env_path.read_text()


def test_a_user_who_declines_every_offer_saves_nothing(monkeypatch, tmp_path):
    """Only an explicit no to standard mode, every XL route and the handoff leaves .env alone."""
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        answers={
            STANDARD_MODE_PROMPT: False,
            _PRIVATE_SERVER_PROMPT: False,
            _CLOUD_PROMPT: False,
            _ADVANCED_PROMPT: False,
            _STANDARD_INSTEAD_PROMPT: False,
        },
    )

    assert not wizard.env_path.exists()
    assert wizard.env_vars == {}
    assert "Nothing was saved" in wizard.console.export_text()


def test_the_handoff_from_the_decline_path_still_reaches_the_advanced_wizard(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(
        "bibr.setup_wizard.SetupWizard.run_advanced", lambda self, **k: called.append(True)
    )
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        answers={
            STANDARD_MODE_PROMPT: False,
            _PRIVATE_SERVER_PROMPT: False,
            _CLOUD_PROMPT: False,
        },
    )

    assert called == [True]
    assert not wizard.env_path.exists()


def test_the_standard_plan_shows_what_it_runs_and_what_it_leaves_for_later(monkeypatch, tmp_path):
    wizard = _drive_easy_setup(monkeypatch, tmp_path, answers={STANDARD_MODE_PROMPT: False})
    text = " ".join(wizard.console.export_text().split())

    assert "Recommended for this machine: standard mode" in text
    assert "none (standard mode makes no LLM call)" in text
    assert "no LLM and no key" in text
    assert "Answer no to set up bibr XL instead" in text


# --- advanced: the none provider ---------------------------------------------


def test_advanced_provider_none_writes_standard_and_asks_for_no_key():
    wizard = _recording_wizard()
    asked: list = []

    def prompt(question, *args, **kwargs):
        asked.append((question, kwargs.get("default")))
        return "none"

    with (
        patch("bibr.setup_wizard.Prompt.ask", prompt),
        patch("bibr.setup_wizard._fetch_models") as fetch,
    ):
        wizard._step_llm_provider()

    assert wizard.env_vars == {"PIPELINE_MODE": "standard"}
    assert asked == [("Provider", "none")]
    fetch.assert_not_called()


def test_advanced_provider_defaults_to_none():
    wizard = _recording_wizard()
    seen: dict = {}

    def prompt(question, *args, **kwargs):
        seen.update(kwargs)
        return kwargs["default"]

    with patch("bibr.setup_wizard.Prompt.ask", prompt):
        wizard._step_llm_provider()

    assert seen["default"] == "none"
    assert seen["choices"][0] == "none"
    assert wizard.env_vars == {"PIPELINE_MODE": "standard"}


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic", "groq", "ollama"])
def test_advanced_hosted_providers_write_xl(monkeypatch, provider):
    wizard = _recording_wizard()
    answers = iter([provider, "a-key", "", "a-model"])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(answers))
    monkeypatch.setattr("bibr.setup_wizard._fetch_models", lambda *a, **k: [])

    wizard._step_llm_provider()

    assert wizard.env_vars["PIPELINE_MODE"] == "xl"
    assert wizard.env_vars["LLM_PROVIDER"] == provider


def test_advanced_local_provider_writes_xl(monkeypatch):
    wizard = _recording_wizard()
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: "local")
    monkeypatch.setattr(wizard, "_step_llm_local", lambda: None)

    wizard._step_llm_provider()

    assert wizard.env_vars == {"PIPELINE_MODE": "xl"}


def test_advanced_standard_mode_has_no_connection_to_test(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask", lambda *a, **k: pytest.fail("asked a question")
    )
    monkeypatch.setattr("bibr.clients.llm.ping_llm", lambda s: pytest.fail("pinged an LLM"))

    wizard._step_test_connection()

    assert "nothing to test" in wizard.console.export_text()


def test_advanced_standard_mode_does_not_offer_the_llm_reference_parser(monkeypatch):
    """The llm parser calls an LLM, which standard mode never does; a written ``llm`` would be a lie."""
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}
    asked: list[str] = []

    def prompt(question, *args, **kwargs):
        asked.append(question)
        return kwargs.get("default", "")

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", prompt)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)

    wizard._step_external_services()

    assert "Reference parsing" not in asked
    assert "REF_PARSE_STRATEGY" not in wizard.env_vars
    assert "ner parser" in wizard.console.export_text()


def test_advanced_with_provider_none_writes_a_standard_env(monkeypatch, tmp_path):
    """The whole advanced wizard, Enter at every question: a standard .env and no LLM settings."""
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    monkeypatch.setattr("bibr.setup_wizard.detect_hardware", lambda: (None, None))
    monkeypatch.setattr("bibr.local.pipeline._get_system_memory_gb", lambda: 16.0)
    monkeypatch.setattr("bibr.setup_wizard.PresetManager", MagicMock())
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: k.get("default", ""))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: False)

    wizard.run_advanced()

    keys = _written_keys(wizard.env_path)
    assert "PIPELINE_MODE" in keys
    assert not {k for k in keys if k.startswith("LLM_") or k.endswith("_API_KEY")}
    settings = _read_back(monkeypatch, wizard.env_path)
    from bibr.run_mode import llm_configured, resolve_mode

    assert resolve_mode(settings) == "standard"
    assert not llm_configured(settings)


# --- the smoke test ------------------------------------------------------------


class _SmokePipeline:
    """Stands in for ``LocalPipeline`` under the real ``bibr.chew``; records how it was built."""

    built: list = []
    memory_mode = "balanced"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _SmokePipeline.built.append(kwargs)

    async def process_file(self, path, paper_id=None, progress=None):
        return _smoke_export(n_authors=2, n_refs=0)

    async def aclose(self):
        pass


def test_smoke_test_runs_the_real_standard_pipeline_with_no_key(monkeypatch):
    """``chew(mode="standard")`` checks no credential: the old ``no_llm=True`` never reached this path."""
    from bibr.clients import llm as llm_client

    def no_key(settings=None):
        raise ValueError("GOOGLE_API_KEY is not set")

    _SmokePipeline.built = []
    monkeypatch.setattr("bibr.local.pipeline.LocalPipeline", _SmokePipeline)
    monkeypatch.setattr(llm_client, "preflight_credentials", no_key)
    for var in _MODE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    with patch("bibr.setup_wizard.Confirm.ask", return_value=True):
        wizard._step_smoke_test()

    [kwargs] = _SmokePipeline.built
    assert kwargs["mode"] == "standard"
    # The real path: references stay on, and nothing is switched to structure only.
    assert not kwargs.get("no_llm")
    assert "ref_parse_strategy" not in kwargs
    text = wizard.console.export_text()
    assert "Test extraction succeeded" in text
    assert "standard mode" in text


def test_smoke_test_options_follow_the_mode_setup_chose():
    wizard = _recording_wizard()

    # The whole sample: page 1 alone has no reference section.
    wizard.env_vars = {"PIPELINE_MODE": "standard"}
    assert wizard._smoke_test_options() == {"mode": "standard"}

    # The XL tiers keep the structure-only check: an XL run starts the LLM server,
    # which has its own test.
    wizard.env_vars = {"PIPELINE_MODE": "xl"}
    assert wizard._smoke_test_options() == {"pages": "1", "no_llm": True, "refs": "off"}


def test_standard_smoke_test_note_names_the_downloads_and_not_an_ocr_server(monkeypatch):
    monkeypatch.setattr(
        "bibr.setup_wizard._standard_mode_download_summary",
        lambda: "downloads 9 models (about 1.5 GB) on first use, once",
    )
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    note = " ".join(wizard._smoke_test_note().split())

    assert "standard mode" in note
    assert "downloads 9 models (about 1.5 GB) on first use, once" in note
    assert "skips" not in note  # the structure-only note says it skips LLM/reference extraction


def test_the_standard_download_size_is_the_one_the_dry_run_counts(monkeypatch, tmp_path):
    """On an empty cache the plan's figure is the dry run's: same models, same sizes."""
    from pathlib import Path

    from bibr.local.cli.dry_run import download_total, pending_downloads
    from bibr.local.cli.run_config import ResolvedRunConfig
    from bibr.setup_wizard import _standard_mode_download_summary

    empty_hub = str(tmp_path / "empty-hub")
    monkeypatch.setenv("HF_HUB_CACHE", empty_hub)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", empty_hub)
    monkeypatch.setattr("huggingface_hub.utils._cache_manager.HF_HUB_CACHE", empty_hub)
    config = ResolvedRunConfig(
        ocr_backend="text-layer",
        memory_mode="balanced",
        llm_backend="cloud",
        mode="standard",
        ocr_requested=False,
    )
    pending = pending_downloads(config, [Path("paper.pdf")])
    assert pending, "an empty cache downloads every model"

    summary = _standard_mode_download_summary()

    assert summary == f"downloads {download_total([s for *_, s in pending])} on first use, once"


# --- never a wrong .env ----------------------------------------------------------

_OLD_XL_ENV = (
    "# my settings\n"
    "export PIPELINE_MODE=xl\n"
    "LLM_PROVIDER=anthropic\n"
    "ANTHROPIC_API_KEY=sk-ant-old-key-000000\n"
    "REF_PARSE_STRATEGY=llm\n"
    "PIPELINE_MODE=xl\n"
    "MY_OWN_SETTING=keep-me\n"
)
_OLD_STANDARD_ENV = "PIPELINE_MODE=standard\nMY_OWN_SETTING=keep-me\n"
# An .env with PIPELINE_MODE=auto and an LLM configured: resolves to xl until switched.
_OLD_AUTO_ENV_WITH_LLM = (
    "PIPELINE_MODE=auto\nLLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=sk-ant-old-key-000000\n"
)
# An .env from before the mode existed: no PIPELINE_MODE, an LLM configured.
_OLD_ENV_WITH_LLM = "LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=sk-ant-old-key-000000\n"
_OLD_ENV_WITHOUT_LLM = "WTPSPLIT_MODEL=sat-6l-sm\nREF_PARSE_STRATEGY=ner\n"


def _mode_lines(path) -> list[str]:
    return [line for line in path.read_text().splitlines() if "PIPELINE_MODE" in line]


def _settings_as_of(monkeypatch, env_file):
    """Make the settings the wizard consults for what bibr runs today those in *env_file*."""
    monkeypatch.setattr(
        "bibr.config.snapshot_settings", lambda *a, **k: _read_back(monkeypatch, env_file)
    )


def test_standard_over_an_existing_xl_env_leaves_one_standard_entry(monkeypatch, tmp_path):
    from bibr.run_mode import resolve_mode

    env = tmp_path / ".env"
    env.write_text(_OLD_XL_ENV, encoding="utf-8")
    before = _read_back(monkeypatch, env)
    assert resolve_mode(_read_back(monkeypatch, env)) == "xl"
    assert before.pipeline.mode == "xl"
    _settings_as_of(monkeypatch, env)

    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=_OLD_XL_ENV)

    text = env.read_text()
    assert _mode_lines(env) == ["PIPELINE_MODE=standard"]  # both old entries, one new one
    assert "MY_OWN_SETTING=keep-me" in text and "# my settings" in text
    assert "ANTHROPIC_API_KEY=sk-ant-old-key-000000" in text  # the user's key is not deleted
    assert "REF_PARSE_STRATEGY=ner" in text  # an LLM parser would only be coerced at run time
    assert "REF_PARSE_STRATEGY=llm" not in text
    assert resolve_mode(_read_back(monkeypatch, env)) == "standard"
    assert "runs in xl mode; saving this switches it to standard" in " ".join(
        wizard.console.export_text().split()
    )


def test_standard_over_an_auto_env_with_an_llm_switches_to_standard(monkeypatch, tmp_path):
    """Enter at every question on an auto+LLM setup: saved as standard, and said to switch."""
    from bibr.run_mode import resolve_mode

    env = tmp_path / ".env"
    env.write_text(_OLD_AUTO_ENV_WITH_LLM, encoding="utf-8")
    assert _read_back(monkeypatch, env).pipeline.mode == "auto"
    assert resolve_mode(_read_back(monkeypatch, env)) == "xl"
    _settings_as_of(monkeypatch, env)

    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=_OLD_AUTO_ENV_WITH_LLM)

    assert _mode_lines(env) == ["PIPELINE_MODE=standard"]
    assert "LLM_PROVIDER=anthropic" in env.read_text()
    assert resolve_mode(_read_back(monkeypatch, env)) == "standard"
    assert "switches it to standard" in " ".join(wizard.console.export_text().split())


_OLD_CLOUD_ENV = (
    "# bibr environment configuration\n"
    "# Generated by bibr setup\n"
    "PIPELINE_MODE=xl\n"
    "LLM_PROVIDER=anthropic\n"
    "ANTHROPIC_API_KEY=sk-ant-old-key-000000\n"
    "OCR_BACKEND=anthropic\n"
    "OCR_VISION_MODEL=claude-haiku-5-5\n"
    "MY_OWN_SETTING=keep-me\n"
)


def test_standard_over_an_earlier_cloud_ocr_route_turns_the_route_off(monkeypatch, tmp_path):
    """Standard setup says contents stay local: an earlier OCR_BACKEND must not still apply."""
    from bibr.ocr.registry import ocr_route_chosen

    env = tmp_path / ".env"
    env.write_text(_OLD_CLOUD_ENV, encoding="utf-8")
    assert ocr_route_chosen(_read_back(monkeypatch, env))
    _settings_as_of(monkeypatch, env)

    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=_OLD_CLOUD_ENV)

    lines = env.read_text().splitlines()
    assert "# OCR_BACKEND=anthropic" in lines
    assert "OCR_BACKEND=anthropic" not in lines
    assert "MY_OWN_SETTING=keep-me" in lines
    assert not ocr_route_chosen(_read_back(monkeypatch, env))
    assert "Commented out OCR_BACKEND" in " ".join(wizard.console.export_text().split())


_SETUP_HEAD = "# bibr environment configuration\n# Generated by bibr setup\n"


@pytest.mark.parametrize("model", ["sat-6l-sm", "scienceverse/bibr-sat-6l-sm-v31"])
def test_a_merge_turns_off_the_sentence_model_an_earlier_setup_wrote(monkeypatch, tmp_path, model):
    """Setup wrote its version's sentence model down, and every later version kept using it."""
    from bibr.config import GlobalSettings

    old = f"{_SETUP_HEAD}PIPELINE_MODE=standard\nWTPSPLIT_MODEL={model}\n"

    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=old)

    env = tmp_path / ".env"
    assert f"# WTPSPLIT_MODEL={model}" in env.read_text().splitlines()
    own = GlobalSettings.model_fields["WTPSPLIT_MODEL"].default
    assert own == _read_back(monkeypatch, env).WTPSPLIT_MODEL
    text = " ".join(wizard.console.export_text().split())
    assert "Commented out WTPSPLIT_MODEL, written by an earlier setup" in text


@pytest.mark.parametrize(
    "old",
    [f"{_SETUP_HEAD}WTPSPLIT_MODEL=sat-12l-sm\n", "WTPSPLIT_MODEL=sat-6l-sm\n"],
    ids=["another model, chosen in setup", "a hand-written file"],
)
def test_a_merge_keeps_the_sentence_model_a_user_chose(monkeypatch, tmp_path, old):
    _drive_easy_setup(monkeypatch, tmp_path, existing=old)

    assert old.splitlines()[-1] in (tmp_path / ".env").read_text().splitlines()


def test_merge_env_comments_out_only_keys_it_does_not_set(tmp_path):
    from bibr.env_utils import merge_env

    env = tmp_path / ".env"
    env.write_text("OCR_BACKEND=anthropic\nexport OCR_MODEL=x\nOCR_PROFILE=glm\nA=1\n")

    commented = merge_env(
        env, {"OCR_PROFILE": "paddle"}, comment_out=("OCR_BACKEND", "OCR_MODEL", "OCR_PROFILE")
    )

    assert commented == ["OCR_BACKEND", "OCR_MODEL"]
    assert env.read_text().splitlines() == [
        "# OCR_BACKEND=anthropic",
        "# export OCR_MODEL=x",
        "OCR_PROFILE=paddle",
        "A=1",
    ]


def test_standard_over_an_existing_env_when_overwriting_writes_only_the_new_settings(
    monkeypatch, tmp_path
):
    env = tmp_path / ".env"
    env.write_text(_OLD_XL_ENV, encoding="utf-8")

    _drive_easy_setup(
        monkeypatch,
        tmp_path,
        existing=_OLD_XL_ENV,
        typed={f"{env} already exists": "overwrite"},
    )

    assert _mode_lines(env) == ["PIPELINE_MODE=standard"]
    assert _written_keys(env) == {
        "PIPELINE_MODE",
        "REF_SEG_STRATEGY",
        "REF_PARSE_STRATEGY",
        "CROSSREF_CONSOLIDATE",
    }
    assert "sk-ant-old-key" not in env.read_text()


def test_skipping_the_save_leaves_the_file_and_says_the_mode_was_not_saved(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(_OLD_XL_ENV, encoding="utf-8")

    wizard = _drive_easy_setup(
        monkeypatch, tmp_path, existing=_OLD_XL_ENV, typed={f"{env} already exists": "skip"}
    )

    assert env.read_text() == _OLD_XL_ENV
    text = " ".join(wizard.console.export_text().split())
    assert "PIPELINE_MODE=standard was not saved" in text
    assert "`bibr chew --standard`" in text


def test_an_xl_answer_over_an_existing_standard_env_writes_xl(monkeypatch, tmp_path):
    from bibr.run_mode import llm_configured, resolve_mode

    env = tmp_path / ".env"
    env.write_text(_OLD_STANDARD_ENV, encoding="utf-8")
    _settings_as_of(monkeypatch, env)

    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        existing=_OLD_STANDARD_ENV,
        answers={STANDARD_MODE_PROMPT: False, _CLOUD_PROMPT: True},
        typed={"Anthropic API key": "sk-ant-typed-000000"},
    )

    assert _mode_lines(env) == ["PIPELINE_MODE=xl"]
    assert "MY_OWN_SETTING=keep-me" in env.read_text()
    settings = _read_back(monkeypatch, env)
    assert resolve_mode(settings) == "xl" and llm_configured(settings)
    assert "runs in standard mode; saving this switches it to xl" in " ".join(
        wizard.console.export_text().split()
    )


def test_the_local_plan_over_an_existing_standard_env_writes_xl(monkeypatch, tmp_path):
    from bibr.run_mode import resolve_mode

    env = tmp_path / ".env"
    env.write_text(_OLD_STANDARD_ENV, encoding="utf-8")

    _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 24.0),
        existing=_OLD_STANDARD_ENV,
        answers={STANDARD_MODE_PROMPT: False},
    )

    assert _mode_lines(env) == ["PIPELINE_MODE=xl"]
    assert "LLM_BACKEND=vllm" in env.read_text()
    assert resolve_mode(_read_back(monkeypatch, env)) == "xl"


@pytest.mark.parametrize(
    ("old", "expected_setting", "runs_as"),
    [
        (_OLD_ENV_WITH_LLM, "standard", "standard"),
        (_OLD_ENV_WITHOUT_LLM, "standard", "standard"),
        (_OLD_AUTO_ENV_WITH_LLM, "auto", "xl"),
    ],
    ids=["llm configured without mode", "no llm", "auto with llm"],
)
def test_an_old_env_is_unchanged_when_save_is_skipped(
    monkeypatch, tmp_path, old, expected_setting, runs_as
):
    """Setup does not migrate a file it does not write: no entry defaults to standard."""
    from bibr.run_mode import resolve_mode

    env = tmp_path / ".env"

    _drive_easy_setup(monkeypatch, tmp_path, existing=old, typed={f"{env} already exists": "skip"})

    assert env.read_text() == old
    settings = _read_back(monkeypatch, env)
    assert settings.pipeline.mode == expected_setting
    assert resolve_mode(settings) == runs_as


def test_no_mode_change_is_announced_when_the_mode_stays_the_same(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(_OLD_ENV_WITHOUT_LLM, encoding="utf-8")
    _settings_as_of(monkeypatch, env)

    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=_OLD_ENV_WITHOUT_LLM)

    assert "switches it to" not in " ".join(wizard.console.export_text().split())


def test_a_mode_exported_in_the_shell_is_named_because_it_beats_the_file(monkeypatch, tmp_path):
    """``PIPELINE_MODE=xl`` in the shell overrides a ``standard`` .env; setup says so, once,
    and counts it as a failed check: what it saved does not apply."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setenv("PIPELINE_MODE", "xl")
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_write_env()

    assert "PIPELINE_MODE=standard" in wizard.env_path.read_text()
    text = " ".join(wizard.console.export_text().split())
    assert "Your shell exports PIPELINE_MODE=xl, which overrides .env" in text
    # Not also the contradicting "saving this switches it to standard", nor a second warning.
    assert "switches it to" not in text
    assert "with a different value" not in text
    assert [what for what, _fix in wizard.failed_checks] == [
        "Your shell exports PIPELINE_MODE=xl, so the standard mode saved here does not apply"
    ]
    from bibr.config import GlobalSettings

    # The reason it matters: what bibr reads is the exported value.
    assert GlobalSettings().pipeline.mode == "xl"


@pytest.mark.parametrize(
    ("hardware", "answers", "typed", "mode"),
    [
        pytest.param((None, None), {}, {}, "standard", id="standard"),
        pytest.param(("cuda", 24.0), {STANDARD_MODE_PROMPT: False}, {}, "xl", id="local"),
        pytest.param(
            (None, None),
            {STANDARD_MODE_PROMPT: False, _PRIVATE_SERVER_PROMPT: True},
            {},
            "xl",
            id="private server",
        ),
        pytest.param(
            (None, None),
            {STANDARD_MODE_PROMPT: False, _CLOUD_PROMPT: True},
            {"Anthropic API key": "sk-ant-typed-000000"},
            "xl",
            id="cloud",
        ),
        pytest.param(
            (None, None),
            {
                STANDARD_MODE_PROMPT: False,
                _PRIVATE_SERVER_PROMPT: False,
                _CLOUD_PROMPT: False,
                _ADVANCED_PROMPT: False,
            },
            {},
            "standard",
            id="every XL route declined",
        ),
    ],
)
@pytest.mark.parametrize(
    "existing", [None, _OLD_XL_ENV, _OLD_STANDARD_ENV, _OLD_ENV_WITH_LLM, _OLD_ENV_WITHOUT_LLM]
)
def test_an_answer_written_over_any_earlier_file_carries_its_own_mode(
    monkeypatch, tmp_path, hardware, answers, typed, mode, existing
):
    """Every answer, over a fresh file and each kind of earlier one: one entry, the right one.

    The file is read back through the settings bibr loads: the mode it resolves to is the
    mode answered, and an xl answer resolves with an LLM configured.
    """
    from bibr.run_mode import llm_configured, resolve_mode

    wizard = _drive_easy_setup(
        monkeypatch, tmp_path, hardware=hardware, answers=answers, typed=typed, existing=existing
    )

    assert _mode_lines(wizard.env_path) == [f"PIPELINE_MODE={mode}"]
    settings = _read_back(monkeypatch, wizard.env_path)
    assert settings.pipeline.mode == mode
    assert resolve_mode(settings) == mode
    if mode == "xl":
        assert llm_configured(settings)
    # A standard answer written over a file with no earlier LLM settings configures none.
    if mode == "standard" and existing in (None, _OLD_STANDARD_ENV, _OLD_ENV_WITHOUT_LLM):
        assert not llm_configured(settings)


def test_commands_on_this_interpreter_run_without_working_directory_imports():
    """A pip.py or onnxruntime.py in the folder setup runs from is not imported."""
    from bibr.setup_wizard import _without_cwd_imports

    pip = [sys.executable, "-m", "pip", "install", "bibr[ml]"]
    assert _without_cwd_imports(pip) == [sys.executable, "-P", *pip[1:]]
    uv = ["/bin/uv", "pip", "install", "--python", sys.executable, "bibr[ml]"]
    assert _without_cwd_imports(uv) == uv


# --- the UX pass: honest plans, honest endings ----------------------------------


def test_a_failed_check_makes_the_closing_screen_say_so(tmp_path):
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_vars = {"PIPELINE_MODE": "xl"}
    wizard._env_written = True
    wizard._record_failure("LLM connection test", "Check that the server at http://x is running")

    wizard._print_done()

    text = " ".join(wizard.console.export_text().split())
    flat = "".join(text.split())  # a long path wraps at the console width
    assert "Setup saved, but 1 check failed." in text
    assert "".join(f"Saved to {tmp_path / '.env'} (xl mode).".split()) in flat
    assert "LLM connection test" in text and "Check that the server at http://x is running" in text
    assert "Setup complete" not in text
    # Where it applies, and what to run next.
    assert "".join(f"It applies when you run bibr from {tmp_path}".split()) in flat
    assert "bibr doctor — check what failed above" in text


def test_a_clean_run_ends_with_one_success_line_naming_the_file_and_mode(tmp_path):
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_vars = {"PIPELINE_MODE": "standard"}
    wizard._env_written = True

    wizard._print_done()

    text = " ".join(wizard.console.export_text().split())
    flat = "".join(text.split())  # a long path wraps at the console width
    assert "".join(f"Setup complete. Saved to {tmp_path / '.env'} (standard mode).".split()) in flat
    assert "failed" not in text
    assert "bibr setup --global saves to ~/.bibr/.env for every folder instead" in text


@pytest.mark.parametrize("failed", [False, True])
def test_main_exits_non_zero_only_when_a_check_failed(monkeypatch, tmp_path, failed):
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr"])

    def run(self):
        if failed:
            self._record_failure("Test extraction failed", "Run bibr doctor")

    monkeypatch.setattr("bibr.setup_wizard.SetupWizard.run", run)
    from bibr.setup_wizard import main

    if failed:
        with pytest.raises(SystemExit) as exited:
            main()
        assert exited.value.code == 1
    else:
        main()


def test_setup_without_a_terminal_says_how_to_configure_and_exits_2(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr"])
    monkeypatch.setattr("bibr.setup_wizard._stdin_is_a_terminal", lambda: False)
    ran = []
    monkeypatch.setattr("bibr.setup_wizard.SetupWizard.run", lambda self: ran.append(self))
    from bibr.setup_wizard import main

    with pytest.raises(SystemExit) as exited:
        main()

    assert exited.value.code == 2
    assert ran == []  # no plan, no question
    captured = capsys.readouterr()
    lines = captured.err.strip().splitlines()
    assert 2 <= len(lines) <= 3
    assert "needs a terminal" in lines[0]
    assert "standard mode" in captured.err
    assert "bibr config set KEY VALUE" in captured.err
    assert "bibr config example > .env" in captured.err
    assert captured.out == ""


def test_an_unknown_option_points_to_the_help(monkeypatch, capsys):
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr", "--bogus"])
    from bibr.setup_wizard import main

    with pytest.raises(SystemExit) as exited:
        main()

    assert exited.value.code == 2
    out = " ".join(capsys.readouterr().out.split())
    assert "Unknown option: --bogus" in out and "bibr setup --help" in out


def test_ctrl_c_after_the_save_says_the_settings_are_saved(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr"])

    def run(self):
        self._env_written = True
        raise KeyboardInterrupt

    monkeypatch.setattr("bibr.setup_wizard.SetupWizard.run", run)
    from bibr.setup_wizard import main

    with pytest.raises(SystemExit):
        main()

    # Without whitespace: a long path wraps at the terminal width.
    out = "".join(capsys.readouterr().out.split())
    assert "".join(f"Aborted — settings already saved to {tmp_path / '.env'}.".split()) in out


def test_declining_the_local_plan_still_offers_the_server_and_the_cloud(monkeypatch, tmp_path):
    log: list = []
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 24.0),
        answers={
            STANDARD_MODE_PROMPT: False,
            "Use this configuration?": False,
            _ADVANCED_PROMPT: False,
        },
        log=log,
    )

    asked = [prompt for prompt, _default in log]
    assert asked[:4] == [
        STANDARD_MODE_PROMPT,
        "Use this configuration?",
        _PRIVATE_SERVER_PROMPT,
        _CLOUD_PROMPT,
    ]
    # Then the old ending: advanced, else standard mode (the default).
    assert asked[4:6] == [_ADVANCED_PROMPT, _STANDARD_INSTEAD_PROMPT]
    assert _mode_lines(wizard.env_path) == ["PIPELINE_MODE=standard"]


def test_a_private_server_after_the_local_plan_is_the_server_plan(monkeypatch, tmp_path):
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 24.0),
        answers={
            STANDARD_MODE_PROMPT: False,
            "Use this configuration?": False,
            _PRIVATE_SERVER_PROMPT: True,
        },
    )

    text = wizard.env_path.read_text()
    assert "OCR_BACKEND=glm-http" in text and "LLM_BASE_URL=" in text
    assert "LLM_BACKEND=vllm" not in text


def test_a_blocked_local_plan_says_why_and_defaults_to_no(monkeypatch, tmp_path):
    log: list = []
    blocker = ("llama.cpp (llama-server) is not installed", "Install it from https://x.")
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 6.0),
        answers={STANDARD_MODE_PROMPT: False, _ADVANCED_PROMPT: False},
        log=log,
        blocker=blocker,
    )

    question = "Use this configuration anyway (it cannot run until that is fixed)?"
    assert (question, False) in log
    text = " ".join(wizard.console.export_text().split())
    assert "Status blocked — llama.cpp (llama-server) is not installed" in text
    assert "Install it from https://x." in text
    # Enter declines it, so the user goes on to the other routes and ends in standard mode.
    assert _PRIVATE_SERVER_PROMPT in [p for p, _d in log]
    assert _mode_lines(wizard.env_path) == ["PIPELINE_MODE=standard"]
    assert not wizard.failed_checks


def test_a_blocked_plan_taken_anyway_is_a_failed_check(monkeypatch, tmp_path):
    blocker = ("llama.cpp (llama-server) is not installed", "Install it from https://x.")
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        hardware=("cuda", 6.0),
        answers={
            STANDARD_MODE_PROMPT: False,
            "Use this configuration anyway (it cannot run until that is fixed)?": True,
        },
        blocker=blocker,
    )

    assert "LLM_BACKEND=llama-cpp" in wizard.env_path.read_text()
    assert wizard.failed_checks == [
        ("This plan cannot start here: llama.cpp (llama-server) is not installed", blocker[1])
    ]
    assert "Setup saved, but 1 check failed." in " ".join(wizard.console.export_text().split())


def test_the_plan_blocker_names_a_missing_llama_cpp_once_with_its_install_hint(monkeypatch):
    from bibr.local import llama_cpp

    monkeypatch.setattr(sys, "platform", "linux")  # the install hint is per platform
    monkeypatch.setattr(llama_cpp, "find_llama_server", lambda: None)
    monkeypatch.setattr(llama_cpp, "_which_llama_command", lambda name: None)
    monkeypatch.setattr(
        "bibr.ocr.registry.paddle_vllm_unavailable_reason", lambda **k: "needs 8 GB of VRAM"
    )

    blocked = _REAL_PLAN_BLOCKER({"LLM_BACKEND": "llama-cpp", "OCR_BACKEND": "paddle"})

    assert blocked is not None
    why, unblock = blocked
    assert why == "llama.cpp (llama-server) is not installed, and bibr does not install it"
    assert "https://llama.app/install.sh" in unblock
    assert _REAL_PLAN_BLOCKER({"LLM_BACKEND": "cloud", "OCR_BACKEND": "anthropic"}) is None


def test_the_standard_plan_says_it_reads_the_text_layer_and_offers_no_demo(monkeypatch, tmp_path):
    wizard = _drive_easy_setup(monkeypatch, tmp_path, hardware=("cuda", 24.0))
    text = " ".join(wizard.console.export_text().split())

    assert "OCR none — reads the PDF's text layer; scanned PDFs need an OCR route" in text
    assert "demo" not in text.split("Next:")[0]
    assert "automatic (bibr picks" not in text
    # A proposed extra is not installed yet, and the Memory row does not count it.
    assert "gpu: offered after saving (a large download), not installed yet" in text


def test_a_large_extra_shows_its_command_and_defaults_to_no(monkeypatch):
    wizard = _recording_wizard()
    wizard.selected_extras = {"gpu"}
    asked = []
    monkeypatch.setattr(
        "bibr.setup_wizard._install_command_for_extras",
        lambda extras, **k: (["uv", "add", "bibr[gpu]"], "label"),
    )
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask",
        lambda prompt, **k: asked.append((prompt, k.get("default"))) or k.get("default"),
    )
    monkeypatch.setattr(
        wizard, "_install_selected_extras", lambda *a, **k: pytest.fail("installed")
    )

    wizard._offer_extras_install()

    assert asked == [("Install the recommended extras (gpu) now?", False)]
    text = " ".join(wizard.console.export_text().split())
    assert "Installs with: uv add 'bibr[gpu]'" in text
    assert "A large download (NVIDIA CUDA and cuDNN libraries)." in text
    assert "Skipped. Install them later with: uv add 'bibr[gpu]'" in text


@pytest.mark.parametrize(("driver", "offered"), [((12, 4), True), ((11, 8), False), (None, True)])
def test_the_gpu_extra_needs_a_driver_for_the_wheels_cuda(monkeypatch, driver, offered):
    monkeypatch.setattr("bibr.ocr.registry._nvidia_compute_capability", lambda: 8.6)
    monkeypatch.setattr("bibr.setup_wizard._driver_cuda_version", lambda: driver)

    assert _recommends_gpu_extra("linux", "x86_64") is offered


def test_an_empty_api_key_is_refused_with_where_to_get_one(monkeypatch):
    wizard = _recording_wizard()
    answers = iter(["", "  ", "sk-ant-typed-000000"])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: next(answers))
    setup = _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=16.0,
        sys_platform="linux",
        machine="x86_64",
        allow_cloud=True,
    )

    wizard._collect_required_prompts(setup)

    assert wizard.env_vars["ANTHROPIC_API_KEY"] == "sk-ant-typed-000000"
    text = " ".join(wizard.console.export_text().split())
    assert text.count("This route needs an API key") == 2
    assert "https://platform.claude.com/settings/keys" in text


def test_the_cloud_plan_shows_the_documented_cost():
    setup = _build_recommended_setup(
        platform_key=None,
        accelerator_memory_gb=None,
        system_memory_gb=16.0,
        sys_platform="linux",
        machine="x86_64",
        allow_cloud=True,
    )
    wizard = _recording_wizard()
    wizard._print_recommendation(setup)

    text = " ".join(wizard.console.export_text().split())
    assert "Cost about $0.004 a paper for the Claude Haiku 5.5 extraction" in text


def test_a_private_server_that_does_not_answer_asks_for_the_url_not_a_key(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "openai",
        "LLM_BASE_URL": "http://localhost:8000/v1",
        "LLM_API_KEY": "local",
        "LLM_MODEL": "m",
    }
    calls = iter([ConnectionError("Connection error."), "OK"])

    def ping(settings):
        outcome = next(calls)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    confirms = []
    monkeypatch.setattr("bibr.clients.llm.ping_llm", ping)
    monkeypatch.setattr(
        "bibr.setup_wizard.Confirm.ask", lambda text, **k: confirms.append(text) or True
    )
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: "http://gpu-box:8000/v1")

    wizard._offer_llm_connection_test()

    assert confirms == ["Test the LLM connection now?", "Retry with a different LLM server URL?"]
    assert wizard.env_vars["LLM_BASE_URL"] == "http://gpu-box:8000/v1"
    text = " ".join(wizard.console.export_text().split())
    # bibr doctor's hint for this endpoint.
    assert "Check that the server at http://localhost:8000/v1 is running and serves m" in text
    assert not wizard.failed_checks


def test_a_connection_test_given_up_is_a_failed_check(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "sk-ant-x",
        "LLM_MODEL": "m",
    }

    def ping(settings):
        raise ConnectionError("Connection error.")

    answers = iter([True, False])
    monkeypatch.setattr("bibr.clients.llm.ping_llm", ping)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: next(answers))

    wizard._offer_llm_connection_test()

    assert [what for what, _fix in wizard.failed_checks] == ["LLM connection test"]


def test_the_private_server_plan_checks_the_ocr_server_too(monkeypatch):
    wizard = _recording_wizard()
    wizard.env_vars = {"OCR_BACKEND": "glm-http", "OCR_BASE_URL": "http://localhost:8080"}
    monkeypatch.setattr("bibr.setup_wizard._ocr_server_answers", lambda url: False)

    wizard._check_ocr_server()

    text = " ".join(wizard.console.export_text().split())
    assert "No OCR server answers at http://localhost:8080" in text
    assert "sglang.launch_server --model-path zai-org/GLM-OCR" in text
    assert wizard.failed_checks[0][0] == "No OCR server answers at http://localhost:8080"


def test_the_test_extraction_keeps_logs_and_warnings_off_the_screen(monkeypatch, capsys):
    import logging
    import warnings

    from bibr.api import Result

    def chew(*a, **k):
        logging.getLogger("bibr.pipeline").error("OCR backend init failed")
        logging.getLogger("instructor").error("API call failed on attempt 1")
        warnings.warn("CUDA initialization: driver too old", UserWarning, stacklevel=1)
        return Result(_smoke_export(n_authors=2, n_refs=3))

    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "standard"}
    monkeypatch.setattr("bibr.api.chew_file", chew)
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        wizard._step_smoke_test()

    captured = capsys.readouterr()
    assert "OCR backend init failed" not in captured.out + captured.err
    assert "API call failed" not in captured.out + captured.err
    assert not seen
    assert logging.root.manager.disable == logging.NOTSET  # logging is back on afterwards


def test_a_failed_test_extraction_is_one_line_and_a_failed_check(monkeypatch):
    from bibr.exceptions import UpstreamServiceError

    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "xl", "OCR_BACKEND": "glm-llama"}
    err = UpstreamServiceError(
        "llama.cpp is not installed. Install it from https://x.", "local inference"
    )
    monkeypatch.setattr("bibr.api.chew_file", lambda *a, **k: (_ for _ in ()).throw(err))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *a, **k: True)

    wizard._step_smoke_test()

    text = wizard.console.export_text()
    assert text.count("llama.cpp is not installed") == 1
    assert wizard.failed_checks == [("Test extraction failed", "Run bibr doctor")]


def test_a_merge_does_not_blame_setup_for_hand_written_values(monkeypatch, tmp_path):
    """A hand-written OCR route is the user's: asked about (Enter keeps it), never "an earlier setup"."""
    existing = (
        "# my notes\nOCR_BACKEND=gemini\nGOOGLE_API_KEY=FAKE-google\n"
        "PIPELINE_MEMORY_MODE=aggressive\n"
    )
    log: list = []
    wizard = _drive_easy_setup(monkeypatch, tmp_path, existing=existing, log=log)

    lines = wizard.env_path.read_text().splitlines()
    assert "OCR_BACKEND=gemini" in lines
    assert "PIPELINE_MEMORY_MODE=aggressive" in lines
    assert ("Comment it out so standard mode reads the text layer?", False) in log
    text = " ".join(wizard.console.export_text().split())
    assert "earlier setup" not in text
    assert (
        "Your .env sets OCR_BACKEND=gemini (a cloud route: page images leave this machine)" in text
    )
    assert "Kept PIPELINE_MEMORY_MODE=aggressive from your .env" in text


def test_a_merge_comments_out_a_hand_written_route_when_asked(monkeypatch, tmp_path):
    existing = "OCR_BACKEND=gemini\nMY_OWN_SETTING=keep-me\n"
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        existing=existing,
        answers={"Comment it out so standard mode reads the text layer?": True},
    )

    lines = wizard.env_path.read_text().splitlines()
    assert "# OCR_BACKEND=gemini" in lines and "MY_OWN_SETTING=keep-me" in lines
    assert "Commented out OCR_BACKEND, your OCR route" in " ".join(
        wizard.console.export_text().split()
    )


def test_overwrite_keeps_a_backup_and_names_the_dropped_settings(monkeypatch, tmp_path):
    import stat

    env = tmp_path / ".env"
    wizard = _drive_easy_setup(
        monkeypatch,
        tmp_path,
        existing=_OLD_XL_ENV,
        typed={f"{env} already exists": "overwrite"},
    )

    backup = tmp_path / ".env.bak"
    assert backup.read_text() == _OLD_XL_ENV
    if os.name != "nt":  # sys.platform is faked as linux above
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    text = " ".join(wizard.console.export_text().split())
    assert "Overwriting drops ANTHROPIC_API_KEY" in text and "(still in .env.bak)" in text
    # The choices are explained before the question.
    assert "merge update the settings this setup chose" in text


def test_an_exported_cloud_ocr_route_in_standard_mode_is_named_and_fails_a_check(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setenv("OCR_BACKEND", "anthropic")
    wizard = _recording_wizard()
    wizard.env_path = tmp_path / ".env"
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_write_env()

    text = " ".join(wizard.console.export_text().split())
    assert "Your shell exports OCR_BACKEND=anthropic, so standard runs use that OCR route" in text
    assert "page images go to the cloud" in text
    assert wizard.failed_checks == [
        (
            "Your shell exports OCR_BACKEND=anthropic: standard runs send page images to the cloud",
            "Run: unset OCR_BACKEND",
        )
    ]


@pytest.mark.parametrize(
    ("mode", "paddle_blocked", "default"),
    [("standard", False, "text-layer"), ("xl", True, "text-layer"), ("xl", False, "paddle")],
)
def test_the_advanced_ocr_default_can_start_here(monkeypatch, mode, paddle_blocked, default):
    monkeypatch.setattr(sys, "platform", "linux")
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": mode}
    monkeypatch.setattr(
        wizard,
        "_ocr_route_blocker",
        lambda backend: "no runtime" if paddle_blocked and backend == "paddle" else None,
    )
    seen = {}

    def ask(prompt, **kwargs):
        seen["choices"] = kwargs["choices"]
        seen["default"] = kwargs["default"]
        return kwargs["default"]

    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", ask)

    wizard._step_ocr_route()

    assert seen["default"] == default
    assert "text-layer" in seen["choices"]
    # Apple-only backends are not offered on Linux.
    assert not {"paddle-rapid-mlx", "glm-rapid-mlx", "paddle-mlx-vlm"} & set(seen["choices"])
    # The standard text layer writes no route, as the easy flow; an XL run names it.
    assert wizard.env_vars.get("OCR_BACKEND") == (None if mode == "standard" else default)
    assert not wizard.failed_checks
    assert "requires OCR smoke" not in wizard.console.export_text()


def test_picking_an_ocr_route_that_cannot_start_is_a_failed_check(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    wizard = _recording_wizard()
    wizard.env_vars = {"PIPELINE_MODE": "xl"}
    monkeypatch.setattr(
        wizard,
        "_ocr_route_blocker",
        lambda b: "glm-llama: no llama-server" if b == "glm-llama" else None,
    )
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *a, **k: "glm-llama")

    wizard._step_ocr_route()

    assert wizard.failed_checks == [
        ("OCR route glm-llama cannot start here", "glm-llama: no llama-server")
    ]


def test_global_writes_the_user_wide_file(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.delenv("BIBR_ENV_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    wizard = SetupWizard(global_env=True)
    wizard.console = _recording_wizard().console
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_write_env()
    wizard._print_done()

    written = home / ".bibr" / ".env"
    assert wizard.env_path == written
    assert "PIPELINE_MODE=standard" in written.read_text()
    assert not (tmp_path / ".env").exists()
    text = " ".join(wizard.console.export_text().split())
    assert "bibr reads it wherever you run it" in text


def test_global_names_a_folder_env_that_overrides_it(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.delenv("BIBR_ENV_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PIPELINE_MODE=xl\n")
    wizard = SetupWizard(global_env=True)
    wizard.console = _recording_wizard().console
    wizard.env_vars = {"PIPELINE_MODE": "standard"}

    with patch("bibr.setup_wizard.Confirm.ask", return_value=False):
        wizard._step_write_env()
    wizard._print_done()

    assert [what for what, _fix in wizard.failed_checks] == [
        f"{tmp_path / '.env'} sets PIPELINE_MODE differently, and it wins when bibr runs "
        "from this folder"
    ]


def test_global_is_refused_while_bibr_env_file_replaces_the_chain(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BIBR_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setattr("bibr.setup_wizard.sys.argv", ["bibr", "--global"])
    from bibr.setup_wizard import main

    with pytest.raises(SystemExit) as exited:
        main()

    assert exited.value.code == 2
    assert "--global saves to ~/.bibr/.env, which bibr does not read" in " ".join(
        capsys.readouterr().out.split()
    )

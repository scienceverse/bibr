"""LLM API keys are not sent over plain HTTP to public hosts (x-security-9)."""

from __future__ import annotations

import asyncio

import pytest

from bibr.config import snapshot_settings

_REFUSAL = "Refusing to send the LLM API key over plain HTTP to the public host 'llm.example.org'"
_OPT_OUT = (
    "Use an https:// URL, or set LLM_ALLOW_INSECURE_HTTP=true if the network path is trusted."
)


def _settings(base_url: str | None, *, api_key: str | None = "llm-key-placeholder", allow=False):
    settings = snapshot_settings()
    settings.llm.provider = "openai"
    settings.llm.model = "some-model"
    settings.llm.base_url = base_url
    settings.llm.api_key = api_key
    settings.llm.allow_insecure_http = allow
    return settings


def test_openai_provider_refuses_a_public_http_base_url():
    from bibr.clients.providers.openai import OpenAIProvider

    with pytest.raises(ValueError) as exc:
        OpenAIProvider(_settings("http://llm.example.org/v1")).build_client()
    assert str(exc.value).startswith(_REFUSAL)


@pytest.mark.parametrize(
    ("base_url", "api_key", "allow"),
    [
        ("http://127.0.0.1:8001/v1", "llm-key-placeholder", False),  # local vLLM
        ("http://100.113.200.117:30000/v1", "llm-key-placeholder", False),  # tailnet fleet
        ("http://gpu.tail1234.ts.net:30000/v1", "llm-key-placeholder", False),  # MagicDNS
        ("https://llm.example.org/v1", "llm-key-placeholder", False),
        ("http://llm.example.org/v1", None, False),  # no key, nothing to leak
        ("http://llm.example.org/v1", "llm-key-placeholder", True),  # explicit opt-out
    ],
)
def test_openai_provider_keeps_working_where_no_key_crosses_the_internet(base_url, api_key, allow):
    from bibr.clients.providers.openai import OpenAIProvider

    assert OpenAIProvider(_settings(base_url, api_key=api_key, allow=allow)).build_client()


def test_nuextract_backend_refuses_a_public_http_base_url():
    from bibr.clients.nuextract import NuExtractNativeBackend

    backend = NuExtractNativeBackend(_settings("http://llm.example.org/v1"))
    with pytest.raises(ValueError) as exc:
        backend._get_client()
    assert str(exc.value).startswith(_REFUSAL)
    assert NuExtractNativeBackend(_settings("http://10.0.0.7:8000/v1"))._get_client()


def _vision_client(settings, provider="openai"):
    from bibr.local.ocr_cloud import CloudOcrClient

    c = CloudOcrClient.__new__(CloudOcrClient)
    c._client = None
    c._provider = provider
    c._loaded = True
    c._init_lock = asyncio.Lock()
    c._settings = settings
    return c


def test_vision_ocr_refuses_a_public_http_base_url(monkeypatch):
    pytest.importorskip("instructor")

    built = []
    monkeypatch.setattr(
        "instructor.from_provider", lambda *a, **kw: built.append(kw) or object(), raising=False
    )
    # The LLM and vision calls share one OpenAI-compatible endpoint, so the
    # vision client forwards the LLM key to it.
    settings = _settings("http://vision.example.org/v1")
    settings.ocr_vision.base_url = "http://vision.example.org/v1"

    # OCR_ALLOW_INSECURE_HTTP (on by default in docker-compose) is the OCR
    # server's opt-out: the vision endpoint gets the LLM key, so it stays refused.
    settings.ocr.allow_insecure_http = True
    with pytest.raises(ValueError, match="LLM API key over plain HTTP"):
        asyncio.run(_vision_client(settings)._aget_client())
    assert built == []

    settings.llm.allow_insecure_http = True
    asyncio.run(_vision_client(settings)._aget_client())
    assert built[0]["base_url"] == "http://vision.example.org/v1"
    assert built[0]["api_key"] == "llm-key-placeholder"


def test_vision_ocr_refuses_the_sdk_environment_key_over_plain_http(monkeypatch):
    pytest.importorskip("instructor")

    built = []
    monkeypatch.setattr(
        "instructor.from_provider", lambda *a, **kw: built.append(kw) or object(), raising=False
    )
    # The LLM key belongs to another endpoint, so the vision client passes no
    # key and the OpenAI SDK would send OPENAI_API_KEY from the environment.
    settings = _settings("https://llm.example.org/v1")
    settings.ocr_vision.base_url = "http://vision.example.org/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-placeholder")
    with pytest.raises(ValueError, match="LLM API key over plain HTTP"):
        asyncio.run(_vision_client(settings)._aget_client())
    assert built == []

    # No key anywhere: nothing crosses the network, so the client is built.
    monkeypatch.delenv("OPENAI_API_KEY")
    asyncio.run(_vision_client(settings)._aget_client())
    assert "api_key" not in built[0]


# --- bibr setup and bibr doctor send the key too --------------------------------


def test_setup_wizard_asks_again_for_a_public_http_base_url(monkeypatch):
    from bibr.setup_wizard import SetupWizard

    monkeypatch.delenv("LLM_ALLOW_INSECURE_HTTP", raising=False)
    answers = iter(["http://llm.example.org/v1", "https://llm.example.org/v1"])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *_a, **_k: next(answers))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *_a, **_k: False)
    wizard = SetupWizard()

    assert wizard._ask_llm_base_url("llm-key-placeholder") == "https://llm.example.org/v1"
    assert "LLM_ALLOW_INSECURE_HTTP" not in wizard.env_vars


def test_setup_wizard_records_an_explicit_plain_http_opt_in(monkeypatch):
    from bibr.setup_wizard import SetupWizard

    monkeypatch.delenv("LLM_ALLOW_INSECURE_HTTP", raising=False)
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *_a, **_k: "http://llm.example.org")
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *_a, **_k: True)
    wizard = SetupWizard()

    assert wizard._ask_llm_base_url("llm-key-placeholder") == "http://llm.example.org"
    assert wizard.env_vars["LLM_ALLOW_INSECURE_HTTP"] == "true"
    assert wizard._allows_insecure_llm_http()


def test_setup_wizard_model_listing_never_sends_the_key_to_a_public_http_host(monkeypatch):
    from bibr import setup_wizard

    sent = []
    monkeypatch.setattr(
        setup_wizard, "_fetch_openai_compat_models", lambda *a, **kw: sent.append(kw) or ["m"]
    )
    url = "http://llm.example.org/v1"
    assert setup_wizard._fetch_models("openai", "llm-key-placeholder", url) == []
    assert sent == []
    assert setup_wizard._fetch_models(
        "openai", "llm-key-placeholder", url, allow_insecure_http=True
    ) == ["m"]


def test_setup_wizard_connection_test_refuses_a_public_http_base_url(monkeypatch):
    pytest.importorskip("instructor")
    from bibr.clients.llm import ping_llm
    from bibr.setup_wizard import _connection_test_settings

    built = []
    monkeypatch.setattr("instructor.from_provider", lambda *a, **kw: built.append(kw))
    answers = {
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "m",
        "LLM_API_KEY": "llm-key-placeholder",
        "LLM_BASE_URL": "http://llm.example.org/v1",
    }
    with pytest.raises(ValueError, match=_REFUSAL):
        ping_llm(_connection_test_settings(answers))
    assert built == []
    # The opt-in the wizard saves reaches the connection test too.
    opted_in = _connection_test_settings({**answers, "LLM_ALLOW_INSECURE_HTTP": "true"})
    assert opted_in.llm.allow_insecure_http is True


def test_doctor_fails_the_connection_check_without_sending_the_key(monkeypatch):
    pytest.importorskip("instructor")
    import io

    from rich.console import Console

    from bibr.config import snapshot_settings
    from bibr.local.cli.doctor import _check_llm_connection

    built = []
    monkeypatch.setattr("instructor.from_provider", lambda *a, **kw: built.append(kw))
    settings = snapshot_settings()
    settings.llm.provider = "openai"
    settings.llm.model = "m"
    settings.llm.api_key = "llm-key-placeholder"
    settings.llm.base_url = "http://llm.example.org/v1"
    settings.llm.allow_insecure_http = False
    failures = []
    _check_llm_connection(
        settings,
        Console(file=io.StringIO()),
        lambda *_a: None,
        lambda msg, **_k: failures.append(msg),
    )
    assert built == []
    assert failures == [f"LLM connection failed: {_REFUSAL}. " + _OPT_OUT]


# --- an address the provider's library reads from the environment ----------------

_PUBLIC = "http://llm.example.org/v1"
_SDK_ADDRESSES = [
    ("openai", "OPENAI_BASE_URL"),
    ("anthropic", "ANTHROPIC_BASE_URL"),
    ("google", "GOOGLE_GEMINI_BASE_URL"),
    ("groq", "GROQ_BASE_URL"),
]


def _cloud_settings(provider: str, *, allow=False):
    settings = _settings(None, allow=allow)
    settings.llm.provider = provider
    return settings


@pytest.fixture
def built(monkeypatch) -> list:
    """What Instructor is asked to build, with the libraries of the extras taken as installed."""
    pytest.importorskip("instructor")
    calls: list = []
    monkeypatch.setattr("instructor.from_provider", lambda *a, **kw: calls.append(kw) or object())
    for name in ("anthropic", "google"):
        monkeypatch.setattr(f"bibr.clients.providers.{name}.missing_llm_sdk", lambda _: None)
    return calls


@pytest.mark.parametrize(("provider", "variable"), _SDK_ADDRESSES)
def test_a_provider_refuses_a_public_http_address_in_the_environment(
    monkeypatch, built, provider, variable
):
    from bibr.clients.llm import preflight_credentials

    monkeypatch.setenv(variable, _PUBLIC)
    with pytest.raises(ValueError) as exc:
        preflight_credentials(_cloud_settings(provider))
    assert str(exc.value) == f"{_REFUSAL} (from {variable}). {_OPT_OUT}"
    assert built == []

    for url, allow in (
        ("https://llm.example.org/v1", False),
        ("http://127.0.0.1:8001/v1", False),
        (_PUBLIC, True),
    ):
        monkeypatch.setenv(variable, url)
        preflight_credentials(_cloud_settings(provider, allow=allow))
    assert len(built) == 3


def test_only_the_address_in_use_counts(monkeypatch, built):
    from bibr.clients.llm import preflight_credentials

    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC)
    preflight_credentials(_settings("https://llm.example.org/v1"))  # LLM_BASE_URL goes first
    preflight_credentials(_cloud_settings("anthropic"))
    assert len(built) == 2


@pytest.mark.parametrize(("provider", "variable"), _SDK_ADDRESSES)
def test_the_libraries_read_the_variables_that_are_checked(monkeypatch, provider, variable):
    """A library that renames its variable would send the key past the check."""
    from bibr.clients import providers

    pytest.importorskip({"google": "google.genai"}.get(provider, provider))
    monkeypatch.setenv(variable, _PUBLIC)
    adapter = providers.get(provider, settings=_cloud_settings(provider, allow=True))
    client = adapter.build_client().client
    address = client._api_client._http_options.base_url if provider == "google" else client.base_url
    assert str(address).rstrip("/") == _PUBLIC


def test_nuextract_backend_refuses_a_public_http_address_in_the_environment(monkeypatch):
    from bibr.clients.nuextract import NuExtractNativeBackend

    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC)
    with pytest.raises(ValueError, match="from OPENAI_BASE_URL"):
        NuExtractNativeBackend(_settings(None))._get_client()


def test_message_batches_refuse_a_public_http_address_in_the_environment(monkeypatch):
    pytest.importorskip("anthropic")
    from bibr.clients.batch import AnthropicBatchAdapter

    monkeypatch.setenv("ANTHROPIC_BASE_URL", _PUBLIC)
    with pytest.raises(ValueError, match="from ANTHROPIC_BASE_URL"):
        _ = AnthropicBatchAdapter(settings=_cloud_settings("anthropic")).client


@pytest.mark.parametrize(
    ("backend", "variable", "llm_provider", "own_key"),
    [
        ("anthropic", "ANTHROPIC_BASE_URL", "anthropic", None),  # shares the LLM's key
        ("openai", "OPENAI_BASE_URL", "anthropic", "OPENAI_API_KEY"),  # the library finds its own
        ("gemini", "GOOGLE_GEMINI_BASE_URL", "anthropic", "GEMINI_API_KEY"),
    ],
)
def test_vision_ocr_refuses_a_public_http_address_in_the_environment(
    monkeypatch, built, backend, variable, llm_provider, own_key
):
    settings = _cloud_settings(llm_provider)
    settings.GOOGLE_API_KEY = None
    settings.ocr_vision.base_url = None
    monkeypatch.setenv(variable, _PUBLIC)
    if own_key:
        monkeypatch.setenv(own_key, "sdk-key-placeholder")
    with pytest.raises(ValueError, match=f"from {variable}"):
        asyncio.run(_vision_client(settings, backend)._aget_client())
    assert built == []

    if own_key:  # no key anywhere: nothing to leak
        monkeypatch.delenv(own_key)
        asyncio.run(_vision_client(settings, backend)._aget_client())
        assert len(built) == 1


@pytest.mark.parametrize(("provider", "variable"), _SDK_ADDRESSES)
def test_dry_run_names_a_public_http_address_in_the_environment(monkeypatch, provider, variable):
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _dry_run_cloud_credential_blocker

    monkeypatch.setattr(Settings.llm, "provider", provider)
    monkeypatch.setattr(Settings.llm, "base_url", None)
    monkeypatch.setattr(Settings.llm, "api_key", "llm-key-placeholder")
    monkeypatch.setattr(Settings.llm, "allow_insecure_http", False)
    monkeypatch.setenv(variable, _PUBLIC)

    assert _dry_run_cloud_credential_blocker() == f"{_REFUSAL} (from {variable}). {_OPT_OUT}"


@pytest.mark.parametrize(("provider", "variable"), _SDK_ADDRESSES[:3])
def test_setup_wizard_lists_no_models_from_a_public_http_address(monkeypatch, provider, variable):
    from bibr import setup_wizard

    sent = []
    for name in ("openai_compat", "anthropic", "google"):
        monkeypatch.setattr(
            setup_wizard, f"_fetch_{name}_models", lambda *a, **kw: sent.append(a) or ["m"]
        )
    monkeypatch.setenv(variable, _PUBLIC)
    assert setup_wizard._fetch_models(provider, "llm-key-placeholder") == []
    assert sent == []
    monkeypatch.setenv(variable, "https://llm.example.org/v1")
    assert setup_wizard._fetch_models(provider, "llm-key-placeholder") == ["m"]


def test_setup_wizard_asks_again_when_a_blank_answer_means_a_public_http_address(monkeypatch):
    from bibr.setup_wizard import SetupWizard

    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC)
    monkeypatch.delenv("LLM_ALLOW_INSECURE_HTTP", raising=False)
    answers = iter(["", "https://api.openai.com/v1"])
    monkeypatch.setattr("bibr.setup_wizard.Prompt.ask", lambda *_a, **_k: next(answers))
    monkeypatch.setattr("bibr.setup_wizard.Confirm.ask", lambda *_a, **_k: False)

    assert SetupWizard()._ask_llm_base_url("llm-key-placeholder") == "https://api.openai.com/v1"


# --- the dedicated reference parser has a key of its own ------------------------

_REF_REFUSAL = (
    "Refusing to send the reference parser's API key over plain HTTP to the public host "
    "'ref.example.org'"
)


def _ref_settings(base_url: str, *, api_key: str | None = "ref-key-placeholder", allow=False):
    settings = snapshot_settings()
    settings.REF_LLM_BASE_URL = base_url
    settings.REF_LLM_MODEL = "trained-ref"
    settings.REF_LLM_API_KEY = api_key
    settings.llm.allow_insecure_http = allow
    return settings


def _reference_server(monkeypatch) -> list:
    """Answer the reference client's requests; return the list they are recorded in."""
    import httpx

    from bibr.clients import ref_llm

    requests = []
    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(500))
    monkeypatch.setattr(
        ref_llm.httpx, "AsyncClient", lambda **kw: factory(transport=transport, **kw)
    )
    return requests


def test_reference_parser_refuses_a_public_http_base_url(monkeypatch):
    from bibr.clients.ref_llm import parse_batch

    requests = _reference_server(monkeypatch)
    with pytest.raises(ValueError) as exc:
        asyncio.run(parse_batch(["Work"], _ref_settings("http://ref.example.org/v1")))
    assert str(exc.value) == f"{_REF_REFUSAL}. " + _OPT_OUT
    assert requests == []


@pytest.mark.parametrize(
    ("base_url", "api_key", "allow"),
    [
        ("http://127.0.0.1:30210/v1", "ref-key-placeholder", False),
        ("http://gpu-box:30210/v1", "ref-key-placeholder", False),
        ("https://ref.example.org/v1", "ref-key-placeholder", False),
        ("http://ref.example.org/v1", None, False),
        ("http://ref.example.org/v1", "ref-key-placeholder", True),
    ],
)
def test_reference_parser_keeps_working_where_no_key_crosses_the_internet(
    monkeypatch, base_url, api_key, allow
):
    from bibr.clients.ref_llm import parse_batch

    requests = _reference_server(monkeypatch)
    asyncio.run(parse_batch(["Work"], _ref_settings(base_url, api_key=api_key, allow=allow)))
    assert len(requests) == 1


def test_a_refused_reference_review_keeps_the_local_parse(monkeypatch):
    from unittest.mock import Mock

    from bibr.extract.ref_extractor import ReferenceExtractor
    from bibr.models import PaperReference
    from bibr.paper_contents import PaperContents

    requests = _reference_server(monkeypatch)
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ReferenceExtractor(
        contents, settings=_ref_settings("http://ref.example.org/v1"), llm_client=Mock()
    )
    local = PaperReference(
        bib_id=1,
        title="Work",
        authors=None,
        year=None,
        container=None,
        first_page=None,
        volume=None,
    )
    monkeypatch.setattr(extractor, "_parse_references_ner_aligned", Mock(return_value=[local]))

    assert asyncio.run(extractor._parse_references_ner_review_aligned(["Work 2020"])) == [local]
    assert contents.reference_review_receipt["failed"] == 1
    assert requests == []


def test_dry_run_names_the_refusal_the_real_run_stops_on(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli.dry_run import _dry_run_cloud_credential_blocker

    monkeypatch.setattr(Settings.llm, "provider", "openai")
    monkeypatch.setattr(Settings.llm, "base_url", "http://llm.example.org/v1")
    monkeypatch.setattr(Settings.llm, "api_key", "llm-key-placeholder")
    monkeypatch.setattr(Settings.llm, "allow_insecure_http", False)

    assert _dry_run_cloud_credential_blocker() == f"{_REFUSAL}. " + _OPT_OUT


@pytest.mark.parametrize(("refs", "setting"), [("ref-llm", None), (None, "ref-llm")])
def test_a_ref_llm_run_with_a_refused_key_stops_before_the_first_paper(monkeypatch, refs, setting):
    """The run, its dry run and the library say so; each paper would end without references."""
    from types import SimpleNamespace

    import bibr.config
    from bibr.api import _preflight_llm
    from bibr.local.cli.dry_run import _dry_run_blockers
    from bibr.local.cli.process import _llm_credential_problem

    settings = _ref_settings("http://ref.example.org/v1")
    settings.REF_PARSE_STRATEGY = setting
    settings.llm.provider, settings.llm.api_key = "openai", "llm-key-placeholder"
    settings.llm.base_url = "http://127.0.0.1:9/v1"
    monkeypatch.setattr(bibr.config, "Settings", settings)
    config = SimpleNamespace(uses_llm=True, llm_backend="cloud", refs=refs)
    refusal = f"{_REF_REFUSAL}. " + _OPT_OUT

    assert _llm_credential_problem(config) == refusal
    assert refusal in _dry_run_blockers(config, [], 0)
    with pytest.raises(ValueError, match="Refusing to send the reference parser's API key"):
        _preflight_llm(settings, {"mode": "xl", "ref_parse_strategy": refs})


def test_a_run_that_only_reviews_references_goes_on_without_the_refused_server(monkeypatch):
    from bibr.api import _preflight_llm

    settings = _ref_settings("http://ref.example.org/v1")
    settings.llm.provider, settings.llm.api_key = "openai", "llm-key-placeholder"
    settings.llm.base_url = "http://127.0.0.1:9/v1"

    assert _preflight_llm(settings, {"mode": "xl"}) == "xl"

"""Run mode: which mode a run takes, and what the standard-mode overlay switches off."""

import logging

import pytest
from pydantic import ValidationError

from bibr.clients.llm import preflight_credentials
from bibr.config import GlobalSettings, compute_behavior_fingerprint
from bibr.exceptions import InputValidationError
from bibr.pipeline.context import RunConfig
from bibr.presets import InvalidPresetError, PresetManager
from bibr.run_mode import (
    STANDARD_SKIPS,
    _log_local_strategy,
    describe_ref_strategies,
    llm_configured,
    normalize_mode,
    resolve_mode,
    resolve_run_mode,
    standard_settings,
)
from bibr.structure.section_classifier import _min_confidence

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
    "PIPELINE_MODE",
)


def _settings(
    monkeypatch,
    *,
    provider=None,
    model=None,
    llm_key=None,
    base_url=None,
    google=None,
    anthropic=None,
    groq=None,
    backend="cloud",
    mode=None,
) -> GlobalSettings:
    """Settings with exactly the credentials and choices named, whatever the test environment holds.

    ``provider``, ``model`` and ``base_url`` are assigned only when given, as a user's
    ``LLM_PROVIDER``, ``LLM_MODEL`` and ``LLM_BASE_URL`` would set them. ``mode`` is
    likewise assigned only when given so ``model_fields_set`` reflects whether
    ``PIPELINE_MODE`` was set explicitly.
    """
    for var in _KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    s = GlobalSettings()
    for name, value in (("provider", provider), ("model", model), ("base_url", base_url)):
        if value is not None:
            setattr(s.llm, name, value)
    s.llm.api_key = llm_key
    s.llm.backend = backend
    s.GOOGLE_API_KEY = google
    s.ANTHROPIC_API_KEY = anthropic
    s.GROQ_API_KEY = groq
    if mode is not None:
        s.pipeline.mode = mode
    return s


# what the settings name and hold, whether an LLM is configured
CONFIGURED = [
    ({}, False),  # a fresh install
    ({"llm_key": "k"}, True),
    ({"google": "k"}, True),
    ({"anthropic": "k", "groq": "k"}, False),  # another provider's key, and Google is the default
    # Naming a provider, a model or an endpoint is choosing an LLM, key or no key.
    ({"provider": "openai"}, True),
    ({"provider": "anthropic"}, True),
    ({"provider": "groq"}, True),
    ({"provider": "ollama"}, True),  # no key to look for
    ({"provider": "acme"}, True),  # an adapter registered by another package
    ({"provider": "openai", "base_url": "http://localhost:8000/v1"}, True),  # a keyless server
    ({"provider": "anthropic", "model": "claude-haiku-5-5"}, True),
    ({"model": "gemini-2.5-flash"}, True),
    ({"base_url": "http://localhost:8000/v1", "model": "m"}, True),
    ({"provider": "openai", "google": "k"}, True),  # a key for a provider that was not chosen
]


@pytest.mark.parametrize(("choices", "expected"), CONFIGURED)
def test_llm_configured_follows_what_the_settings_name_and_hold(monkeypatch, choices, expected):
    assert llm_configured(_settings(monkeypatch, **choices)) is expected


def test_the_default_provider_is_the_one_whose_key_a_fresh_install_lacks():
    assert GlobalSettings().llm.provider == "google"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"LLM_PROVIDER": "anthropic"}, True),
        ({"LLM_MODEL": "claude-haiku-5-5"}, True),
        ({"LLM_BASE_URL": "http://localhost:8000/v1"}, True),
        ({"LLM_PROVIDER": "groq", "LLM_MODEL": "m"}, True),
        # Nothing here names an LLM or holds the default provider's key.
        ({"OPENAI_API_KEY": "sk-x", "ANTHROPIC_API_KEY": "k"}, False),
    ],
)
def test_a_provider_model_or_endpoint_in_the_environment_is_a_configured_llm(
    monkeypatch, env, expected
):
    """Under PIPELINE_MODE=auto, an LLM setting resolves to xl; default stays standard."""
    for var in _KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    s = GlobalSettings()
    assert llm_configured(s) is expected
    assert resolve_mode(s) == "standard"
    assert resolve_mode(s, "auto") == ("xl" if expected else "standard")


def test_default_mode_is_standard_even_with_stray_api_keys(monkeypatch):
    """A stray GOOGLE_API_KEY or LLM_* in the shell does not hijack a default run."""
    assert resolve_mode(_settings(monkeypatch, google="k")) == "standard"
    assert resolve_mode(_settings(monkeypatch, provider="anthropic", anthropic="k")) == "standard"
    assert resolve_run_mode(_settings(monkeypatch, google="k")) == "standard"


def test_a_setting_filled_in_on_its_own_does_not_count_as_a_choice(monkeypatch):
    """``rate_limit_rpm`` and the like are set for the user; only the three choices count."""
    s = _settings(monkeypatch)
    s.llm.rate_limit_rpm = 10
    s.llm.reasoning_effort = "low"
    assert {"rate_limit_rpm", "reasoning_effort"} <= s.llm.model_fields_set
    assert llm_configured(s) is False


# The configurations that are a hard credential error on an auto/xl run. A user who set
# them up under auto meant to call an LLM, so they must run xl and reach that error.
BROKEN = [
    ({"provider": "anthropic", "model": "claude-haiku-5-5"}, "Anthropic API key required"),
    ({"provider": "groq"}, "Groq API key required"),
    ({"provider": "openai"}, "OpenAI API key required"),
    ({"base_url": "http://localhost:8000/v1", "model": "m"}, "Google API key required"),
]


@pytest.mark.parametrize(("choices", "message"), BROKEN)
def test_a_broken_llm_configuration_under_auto_runs_xl_and_reaches_the_credential_error(
    monkeypatch, choices, message
):
    s = _settings(monkeypatch, mode="auto", **choices)
    assert resolve_mode(s) == "xl"
    with pytest.raises(ValueError, match=message):
        preflight_credentials(s)


def test_a_key_in_a_variable_the_adapter_does_not_read_is_still_a_broken_configuration(
    monkeypatch,
):
    """The openai adapter reads ``LLM_API_KEY`` only, so OPENAI_API_KEY alone leaves it keyless."""
    s = _settings(monkeypatch, provider="openai", mode="auto")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert resolve_mode(s) == "xl"
    with pytest.raises(ValueError, match="OpenAI API key required"):
        preflight_credentials(s)


@pytest.mark.parametrize(
    "backend", ["local", "vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster"]
)
def test_a_managed_local_backend_is_an_llm_without_any_key(monkeypatch, backend):
    assert llm_configured(_settings(monkeypatch, backend=backend)) is True


def test_the_run_backend_overrides_the_setting(monkeypatch):
    s = _settings(monkeypatch, backend="vllm")
    assert llm_configured(s, backend="cloud") is False
    s = _settings(monkeypatch, backend="cloud")
    assert llm_configured(s, backend="local") is True


@pytest.mark.parametrize(("choices", "expected"), CONFIGURED)
def test_auto_is_standard_without_an_llm_and_xl_with_one(monkeypatch, choices, expected):
    assert resolve_mode(_settings(monkeypatch, mode="auto", **choices)) == (
        "xl" if expected else "standard"
    )


def test_auto_with_a_local_backend_is_xl(monkeypatch):
    assert resolve_mode(_settings(monkeypatch, mode="auto"), backend="local") == "xl"
    assert resolve_mode(_settings(monkeypatch, backend="vllm", mode="auto")) == "xl"


@pytest.mark.parametrize("key", [None, "k"])
@pytest.mark.parametrize("setting", ["standard", "xl", "auto"])
@pytest.mark.parametrize("explicit", [None, "standard", "xl", "auto"])
def test_explicit_flag_then_setting_then_default(monkeypatch, explicit, setting, key):
    s = _settings(monkeypatch, google=key, mode=setting)
    chosen = setting if explicit is None else explicit
    expected = ("xl" if key else "standard") if chosen == "auto" else chosen
    assert resolve_mode(s, explicit) == expected


def test_explicit_xl_without_an_llm_is_left_for_the_credential_check(monkeypatch):
    s = _settings(monkeypatch)
    assert resolve_mode(s, "xl") == "xl"
    with pytest.raises(ValueError, match="Google API key required"):
        preflight_credentials(s)


def test_an_unknown_mode_is_an_input_error(monkeypatch):
    s = _settings(monkeypatch)
    with pytest.raises(InputValidationError, match="Valid values: standard, xl, auto"):
        resolve_mode(s, "turbo")
    s.pipeline.mode = "turbo"  # assigned past the validator
    with pytest.raises(InputValidationError, match="'turbo'"):
        resolve_mode(s)


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("lite", "standard"),
        (" LITE ", "standard"),
        ("fast", "standard"),
        (" FAST ", "standard"),
        ("full", "xl"),
        (" FULL ", "xl"),
        ("standard", "standard"),
        ("xl", "xl"),
        ("auto", "auto"),
    ],
)
def test_legacy_mode_aliases_normalize(monkeypatch, raw, canonical):
    assert normalize_mode(raw) == canonical
    assert normalize_mode(None) is None
    monkeypatch.setenv("PIPELINE_MODE", raw)
    s = GlobalSettings()
    assert s.pipeline.mode == canonical
    if canonical in ("standard", "xl"):
        assert resolve_mode(s) == canonical
        assert resolve_mode(_settings(monkeypatch, google="k", mode="xl"), raw) == canonical
        assert (
            resolve_run_mode(_settings(monkeypatch, google="k", mode="xl"), explicit=raw)
            == canonical
        )


PLAINTEXT = {
    "provider": "openai",
    "llm_key": "sk-test-key",
    "base_url": "http://llm.example.org/v1",
}


def test_a_refused_plaintext_key_stays_an_xl_run_under_auto_that_the_preflight_stops(monkeypatch):
    """The refusal is a ValueError the credential check raises. Reading it as "no LLM" would
    turn a broken configuration under auto into a standard run that quietly sends nothing."""
    s = _settings(monkeypatch, mode="auto", **PLAINTEXT)
    with pytest.raises(ValueError, match="LLM API key over plain HTTP"):
        preflight_credentials(s)
    assert llm_configured(s) is True
    assert resolve_mode(s) == "xl"


def test_only_a_missing_default_key_is_a_credential_error_that_means_standard(monkeypatch):
    """A fresh install has chosen nothing, so its missing Google key is the absence of an LLM."""
    s = _settings(monkeypatch, mode="auto")
    with pytest.raises(ValueError, match="Google API key required"):
        preflight_credentials(s)
    assert resolve_mode(s) == "standard"


@pytest.mark.parametrize(("choices", "expected"), [*CONFIGURED, (PLAINTEXT, True)])
def test_resolving_a_mode_builds_no_client(monkeypatch, choices, expected):
    """Nothing in the mode decision reaches a provider, so no credential error is read as standard."""

    def refuse(*args, **kwargs):
        raise AssertionError("the mode decision built an LLM client")

    monkeypatch.setattr("bibr.clients.llm._create_client", refuse)
    monkeypatch.setattr("bibr.clients.providers.get", refuse)
    s = _settings(monkeypatch, mode="auto", **choices)
    assert llm_configured(s) is expected
    assert resolve_mode(s) == ("xl" if expected else "standard")


# ---------------------------------------------------------------------------
# The overlay
# ---------------------------------------------------------------------------


def _llm_on(monkeypatch) -> GlobalSettings:
    """Settings with every LLM path the overlay turns off set the other way."""
    s = _settings(monkeypatch, google="k")
    s.ml.front_tagger_mode = "primary"
    s.ml.section_classifier_llm_escalation = True
    s.ml.paper_classifier_llm_escalation = True
    s.IMPLICIT_SECTION_DETECTION = True
    s.REF_SEG_LLM_FALLBACK = True
    s.REF_NER_LLM_FALLBACK = True
    s.llm.merged_core_metadata = True
    return s


def test_the_overlay_turns_every_llm_path_off(monkeypatch):
    standard = standard_settings(_llm_on(monkeypatch))
    assert standard.ml.front_tagger_mode == "only"
    assert standard.ml.section_classifier_llm_escalation is False
    assert standard.ml.paper_classifier_llm_escalation is False
    assert standard.IMPLICIT_SECTION_DETECTION is False
    assert standard.REF_SEG_LLM_FALLBACK is False
    assert standard.REF_NER_LLM_FALLBACK is False
    assert standard.llm.merged_core_metadata is False


def test_the_overlay_is_a_snapshot_and_leaves_the_source_alone(monkeypatch):
    source = _llm_on(monkeypatch)
    before = source.model_dump(mode="json")
    standard = standard_settings(source)
    assert standard is not source
    assert standard.ml is not source.ml
    assert standard.llm is not source.llm
    assert source.model_dump(mode="json") == before
    assert source.ml.front_tagger_mode == "primary"
    assert source.IMPLICIT_SECTION_DETECTION is True
    # Credentials ride along: crossref, OCR and the cache still read their own settings.
    assert standard.GOOGLE_API_KEY == "k"


def test_the_overlay_is_idempotent(monkeypatch):
    once = standard_settings(_llm_on(monkeypatch))
    assert standard_settings(once).model_dump(mode="json") == once.model_dump(mode="json")


@pytest.mark.parametrize(
    ("seg", "parse", "expected_seg", "expected_parse"),
    [
        ("llm", "llm", "geom", "ner"),
        ("llm", "llm-chunked", "geom", "ner"),
        ("geom", "ref-llm", "geom", "ner"),
        ("crf", "ner", "crf", "ner"),
        ("region", "off", "region", "off"),
        (None, None, None, None),
    ],
)
def test_a_setting_that_names_the_llm_for_references_becomes_the_local_strategy(
    monkeypatch, seg, parse, expected_seg, expected_parse
):
    source = _llm_on(monkeypatch)
    source.REF_SEG_STRATEGY = seg
    source.REF_PARSE_STRATEGY = parse
    standard = standard_settings(source)
    assert (expected_seg, expected_parse) == (
        standard.REF_SEG_STRATEGY,
        standard.REF_PARSE_STRATEGY,
    )
    assert (seg, parse) == (source.REF_SEG_STRATEGY, source.REF_PARSE_STRATEGY)


def test_the_strategy_swap_is_logged_once_per_value(monkeypatch, caplog):
    _log_local_strategy.cache_clear()
    source = _llm_on(monkeypatch)
    source.REF_SEG_STRATEGY = "llm"
    source.REF_PARSE_STRATEGY = "llm"
    with caplog.at_level(logging.INFO, logger="bibr.run_mode"):
        for _ in range(3):
            standard_settings(source)
    lines = [r.getMessage() for r in caplog.records if r.name == "bibr.run_mode"]
    assert lines == [
        "Standard mode makes no LLM call, so REF_SEG_STRATEGY=llm is run as geom",
        "Standard mode makes no LLM call, so REF_PARSE_STRATEGY=llm is run as ner",
    ]


def test_section_threshold_is_half_in_standard_and_an_explicit_one_still_wins(monkeypatch):
    source = _llm_on(monkeypatch)
    assert _min_confidence(source) == 0.9
    assert _min_confidence(standard_settings(source)) == 0.5

    source.ml.section_classifier_min_confidence = 0.7
    assert _min_confidence(standard_settings(source)) == 0.7
    source.ml.section_classifier_min_confidence = 0.0
    assert _min_confidence(standard_settings(source)) == 0.0


# ---------------------------------------------------------------------------
# The settings themselves
# ---------------------------------------------------------------------------


def test_mode_defaults_to_standard_and_is_case_insensitive(monkeypatch):
    monkeypatch.delenv("PIPELINE_MODE", raising=False)
    assert GlobalSettings().pipeline.mode == "standard"
    monkeypatch.setenv("PIPELINE_MODE", " STANDARD ")
    assert GlobalSettings().pipeline.mode == "standard"
    monkeypatch.setenv("PIPELINE_MODE", " XL ")
    assert GlobalSettings().pipeline.mode == "xl"
    monkeypatch.setenv("PIPELINE_MODE", " LITE ")  # legacy alias
    assert GlobalSettings().pipeline.mode == "standard"
    monkeypatch.setenv("PIPELINE_MODE", " FAST ")  # legacy alias
    assert GlobalSettings().pipeline.mode == "standard"
    monkeypatch.setenv("PIPELINE_MODE", " FULL ")  # legacy alias
    assert GlobalSettings().pipeline.mode == "xl"
    monkeypatch.setenv("PIPELINE_MODE", "")  # a blank means the default
    assert GlobalSettings().pipeline.mode == "standard"


def test_mode_rejects_other_values(monkeypatch):
    monkeypatch.setenv("PIPELINE_MODE", "quick")
    with pytest.raises(ValidationError):
        GlobalSettings()


def test_front_tagger_mode_takes_only(monkeypatch):
    monkeypatch.delenv("ML_FRONT_TAGGER_MODE", raising=False)
    assert GlobalSettings().ml.front_tagger_mode == "auto"
    for value in ("auto", "off", "first", "primary", "only"):
        monkeypatch.setenv("ML_FRONT_TAGGER_MODE", value)
        assert GlobalSettings().ml.front_tagger_mode == value
    monkeypatch.setenv("ML_FRONT_TAGGER_MODE", "always")
    with pytest.raises(ValidationError):
        GlobalSettings()


@pytest.mark.parametrize(
    ("setting", "backend", "model", "no_llm", "expected"),
    [
        # One of bibr's own models, which a managed server loads when no other is named.
        ("auto", "vllm", None, False, "first"),
        ("auto", "llama-cpp", None, False, "first"),
        ("auto", "vllm", "scienceverse/bibr-extract-qwen35-2b", False, "first"),
        ("auto", "llama-cpp", "/models/Bibr-Extract-Qwen35-4b-Q8_0.gguf", False, "first"),
        ("auto", "rapid-mlx", "scienceverse/bibr-extract-qwen35-4b-mlx", False, "first"),
        ("auto", "cloud", "scienceverse/bibr-extract-qwen35-4b", False, "first"),
        # Another model, or a structure-only run, which reads no front matter.
        ("auto", "vllm", "Qwen/Qwen3.8-27B", False, "off"),
        ("auto", "rapid-mlx", None, False, "off"),
        ("auto", "llmster", None, False, "off"),
        ("auto", "cloud", None, False, "off"),
        ("auto", "cloud", "claude-haiku-5-5", False, "off"),
        ("auto", "vllm", None, True, "off"),
        # What the user chose stands.
        ("off", "vllm", None, False, "off"),
        ("first", "cloud", None, False, "first"),
        ("primary", "cloud", None, False, "primary"),
        ("only", "cloud", None, False, "only"),
    ],
)
def test_a_run_with_bibrs_own_llm_asks_the_front_tagger_first(
    setting, backend, model, no_llm, expected
):
    settings = GlobalSettings()
    settings.ml.front_tagger_mode = setting
    if model:
        setattr(settings.llm, "model" if backend == "cloud" else "local_model", model)
    run = RunConfig(mode="xl", llm_backend=backend, no_llm=no_llm).effective_settings(settings)
    assert run.ml.front_tagger_mode == expected
    assert run.FRONT_TAGGER_RULES is (expected != "off")  # the rules go with the tagger
    assert settings.ml.front_tagger_mode == setting and settings.FRONT_TAGGER_RULES is False


def test_a_run_knows_the_model_that_its_llm_server_enters_later():
    settings = GlobalSettings()
    run = RunConfig(mode="xl", llm_backend="vllm").effective_settings(settings)
    assert run is not settings
    # What bibr.local.vllm_llm writes when the server is up, after the run has its settings.
    settings.llm.provider = "openai"
    settings.llm.model = "scienceverse/bibr-extract-qwen35-4b"
    settings.pipeline.max_concurrent_post_parse = 9
    assert (run.llm.provider, run.llm.model) == ("openai", settings.llm.model)
    assert run.pipeline.max_concurrent_post_parse == 9
    assert (run.ml.front_tagger_mode, settings.ml.front_tagger_mode) == ("first", "auto")


def test_a_run_with_nothing_left_to_decide_keeps_its_settings():
    settings = GlobalSettings()
    settings.ml.front_tagger_mode = "off"
    assert RunConfig(mode="xl").effective_settings(settings) is settings


def test_the_mode_is_part_of_the_cache_fingerprint(monkeypatch):
    """A served result differs between standard, xl and auto, so they must not share a namespace."""
    auto = _settings(monkeypatch, mode="auto")
    standard = _settings(monkeypatch, mode="standard")
    xl = _settings(monkeypatch, mode="xl")
    prints = {compute_behavior_fingerprint(s) for s in (auto, standard, xl)}
    assert len(prints) == 3


def test_preset_round_trip(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPELINE_MODE", raising=False)
    manager = PresetManager(presets_dir=tmp_path / "presets")
    env = tmp_path / ".env"
    env.write_text("PIPELINE_MODE=standard\nLLM_PROVIDER=google\n", encoding="utf-8")

    manager.save("quick", manager.snapshot_from_env(env))
    assert manager.load("quick")["PIPELINE_MODE"] == "standard"

    other = tmp_path / "other.env"
    other.write_text("PIPELINE_MODE=xl\n", encoding="utf-8")
    manager.apply("quick", other)
    assert "PIPELINE_MODE=standard" in other.read_text()
    assert "PIPELINE_MODE=xl" not in other.read_text()

    settings = _settings(monkeypatch, mode="xl")
    assert manager.apply_to_settings("quick", settings) == []
    assert settings.pipeline.mode == "standard"


def test_a_preset_with_a_bad_mode_is_refused(tmp_path):
    manager = PresetManager(presets_dir=tmp_path / "presets")
    manager.save("bad", {"PIPELINE_MODE": "turbo"})
    with pytest.raises(InvalidPresetError, match="PIPELINE_MODE"):
        manager.apply("bad", tmp_path / ".env")


# --- resolve_run_mode: what the entry points (bibr chew, bibr batch, bibr.chew) take ----------


@pytest.mark.parametrize("key", [None, "k"])
@pytest.mark.parametrize("explicit", [None, "auto", "standard", "xl"])
def test_no_llm_is_structure_only_and_never_standard(monkeypatch, explicit, key):
    """--no-llm stays "xl" so it never takes the standard overlay, whatever else is asked or set."""
    s = _settings(monkeypatch, google=key)
    assert resolve_run_mode(s, explicit=explicit, no_llm=True) == "xl"


def test_no_llm_stays_xl_even_when_the_setting_says_standard(monkeypatch):
    s = _settings(monkeypatch, mode="standard")
    assert resolve_run_mode(s, no_llm=True) == "xl"


def test_a_run_with_no_flag_defaults_to_standard(monkeypatch):
    assert resolve_run_mode(_settings(monkeypatch)) == "standard"
    assert resolve_run_mode(_settings(monkeypatch, google="k")) == "standard"


def test_a_run_with_a_key_and_auto_is_xl(monkeypatch):
    assert resolve_run_mode(_settings(monkeypatch, google="k", mode="auto")) == "xl"
    assert resolve_run_mode(_settings(monkeypatch, google="k"), explicit="auto") == "xl"


def test_the_flag_beats_the_setting_in_both_directions(monkeypatch):
    assert (
        resolve_run_mode(_settings(monkeypatch, google="k", mode="xl"), explicit="standard")
        == "standard"
    )
    assert resolve_run_mode(_settings(monkeypatch, mode="standard"), explicit="xl") == "xl"


def test_an_llm_only_option_when_mode_is_default_or_auto_opts_into_xl(monkeypatch):
    """--refs llm / --llm with default (unset) PIPELINE_MODE or auto opts into XL."""
    s = _settings(monkeypatch)
    assert resolve_run_mode(s, llm_flags=["--refs llm"]) == "xl"
    assert resolve_run_mode(s, llm_backend="local", llm_flags=["--llm local"]) == "xl"
    assert resolve_run_mode(s, explicit="auto", llm_flags=["--llm vllm"]) == "xl"
    s_auto = _settings(monkeypatch, mode="auto")
    assert resolve_run_mode(s_auto, llm_flags=["--refs llm"]) == "xl"


def test_an_llm_only_option_with_an_explicit_standard_is_refused(monkeypatch):
    s = _settings(monkeypatch, google="k")
    with pytest.raises(
        ValueError, match=r"--refs llm calls an LLM, which standard mode \(--standard\)"
    ):
        resolve_run_mode(s, explicit="standard", llm_flags=["--refs llm"])


def test_the_refusal_names_how_standard_was_chosen(monkeypatch):
    s = _settings(monkeypatch, mode="standard")
    with pytest.raises(ValueError, match=r"PIPELINE_MODE=standard"):
        resolve_run_mode(s, llm_flags=["--ref-seg llm"])
    with pytest.raises(ValueError, match=r"mode='standard'"):
        resolve_run_mode(
            s,
            explicit="standard",
            llm_flags=["llm='vllm'"],
            standard_label="mode='standard'",
        )


def test_an_llm_only_option_with_an_explicit_xl_runs_xl(monkeypatch):
    s = _settings(monkeypatch, mode="standard")
    assert resolve_run_mode(s, explicit="xl", llm_flags=["--refs llm"]) == "xl"


def test_standard_skips_names_what_xl_adds():
    assert "LLM" in STANDARD_SKIPS
    assert "sections" in STANDARD_SKIPS


def test_equation_repair_glitches_is_standard_on_and_xl_opt_in(monkeypatch):
    monkeypatch.delenv("EQUATION_REPAIR_GLITCHES", raising=False)
    xl = GlobalSettings()
    assert xl.EQUATION_REPAIR_GLITCHES is False
    assert standard_settings(xl).EQUATION_REPAIR_GLITCHES is True

    monkeypatch.setenv("EQUATION_REPAIR_GLITCHES", "true")
    xl_opt_in = GlobalSettings()
    assert xl_opt_in.EQUATION_REPAIR_GLITCHES is True
    assert standard_settings(xl_opt_in).EQUATION_REPAIR_GLITCHES is True


@pytest.mark.parametrize(
    ("seg", "parse", "words"),
    [
        ("geom", "ner", "bibr's own models (geom, ner)"),
        ("llm", "llm-chunked", "the LLM (llm, llm-chunked)"),
        ("geom", "llm", "split by bibr's own model, read by the LLM (geom, llm)"),
        ("geom", "ref-llm", "split by bibr's own model, read by the reference LLM (geom, ref-llm)"),
        ("llm", "ner", "split by the LLM, read by bibr's own model (llm, ner)"),
        ("geom", "off", "not read (off)"),
    ],
)
def test_what_reads_the_references_is_said_in_words(seg, parse, words):
    """ "seg=geom, parse=ner" told nobody who does not know the settings anything."""
    assert describe_ref_strategies(seg, parse) == words

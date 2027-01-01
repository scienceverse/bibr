"""Tests for the one-call library API (bibr.chew / bibr.achew / Result)."""

import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import bibr
from bibr.api import Records, Result, _pipeline_kwargs


@pytest.fixture(autouse=True)
def _paper_in_cwd(tmp_path, monkeypatch):
    """The PDFs these tests name, in the working directory: chew() refuses a path that does
    not exist before it builds a pipeline, and these tests stub the pipeline.
    Kept in a subdirectory, so a test that chews ``tmp_path`` sees only its files."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    for name in ("paper.pdf", "a.pdf", "b.pdf", "first.pdf", "second.pdf"):
        (cwd / name).write_bytes(b"%PDF-1.4\n%%EOF")
    monkeypatch.chdir(cwd)


def _export_fixture() -> dict:
    return {
        "paper_id": "10.1234/example",
        "schema_version": "13.0",
        "source": {
            "file_name": "paper.pdf",
            "sha256": "ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12",
            "input_format": "pdf",
        },
        "metadata": {
            "title": "A Paper",
            "keywords": [],
            "doi": "10.1234/example",
        },
        "author": [
            {
                "author_id": 1,
                "given": "Jane",
                "family": "Doe",
                "corresponding": False,
            }
        ],
        "affiliation": [],
        "funding": [],
        "section": [
            {
                "section_id": 1,
                "header": "Intro",
                "level": 1,
                "parent_section_id": None,
                "section_type": "intro",
            }
        ],
        "text": [],
        "bib": [
            {"bib_id": 1, "title": "Ref One", "doi": "10.1234/ref1"},
            {"bib_id": 2, "title": "Ref Two", "doi": "10.1234/ref2"},
        ],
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
            "producer": {"name": "bibr", "version": "0.3.0", "build_sha": None},
            "completed_at": "2026-07-24T10:00:00Z",
            "ocr": {"backend": "glm-mlx"},
            "llm": {"provider": "google", "model": "some-model"},
            "settings": {
                "ref_seg": "geom",
                "ref_parse": "ner",
                "crossref_enrich": False,
                "consolidate": "off",
            },
            "usage": {
                "totals": {
                    "calls": 1,
                    "input_tokens": 10,
                    "cached_input_tokens": 0,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
                "breakdown": [
                    {
                        "label": "extract_authors",
                        "provider": "google",
                        "model": "some-model",
                        "calls": 1,
                        "input_tokens": 10,
                        "cached_input_tokens": 0,
                        "output_tokens": 2,
                        "total_tokens": 12,
                    }
                ],
            },
            "warnings": [],
        },
    }


class _StubPipeline:
    """Captures constructor kwargs; fakes process_file/process_chunk."""

    instances: list = []
    memory_mode = "balanced"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.settings = kwargs.get("settings")
        self.closed = False
        self.chunks: list[list] = []
        _StubPipeline.instances.append(self)

    async def process_file(self, path, paper_id=None, progress=None):
        self.path = path
        self.paper_id = paper_id
        self.progress = progress
        return _export_fixture()

    async def process_chunk(self, file_states, progress=None, config=None):
        self.chunks.append([fs.path for fs in file_states])
        for fs in file_states:
            if "bad" in fs.path.name:
                fs.error = "OCR exploded"
                fs.error_code = "ocr_failed"
                fs.failed_stage = "ocr"
            else:
                data = _export_fixture()
                data["paper_id"] = fs.path.stem
                fs.result_json = data

    async def aclose(self):
        self.closed = True


@pytest.fixture
def stub_pipeline():
    _StubPipeline.instances = []
    with patch("bibr.local.pipeline.LocalPipeline", _StubPipeline):
        yield _StubPipeline


# --- LLM preflight ----------------------------------------------------------


def _fail_preflight(monkeypatch):
    from bibr.clients import llm as llm_client_mod

    def boom(settings=None):  # noqa: ARG001
        raise ValueError("GOOGLE_API_KEY is not set")

    monkeypatch.setattr(llm_client_mod, "preflight_credentials", boom)


def test_chew_fails_on_missing_credentials_before_any_model_loads(stub_pipeline, monkeypatch):
    """The CLI checks the key before OCR; the library used to find out after it."""
    import bibr

    _fail_preflight(monkeypatch)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        bibr.chew("paper.pdf")
    assert stub_pipeline.instances == []


def test_chewer_fails_on_missing_credentials_at_construction(stub_pipeline, monkeypatch):
    import bibr

    _fail_preflight(monkeypatch)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        bibr.Chewer()
    assert stub_pipeline.instances == []


def test_chew_skips_the_llm_preflight_with_no_llm(stub_pipeline, monkeypatch):
    import bibr

    _fail_preflight(monkeypatch)
    result = bibr.chew("paper.pdf", no_llm=True)
    assert result.ok
    assert len(stub_pipeline.instances) == 1


_NO_KEY_VARS = (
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


@pytest.fixture
def keyless(monkeypatch):
    """Settings for a machine with no LLM configured: no key, no provider, model or endpoint."""
    from bibr.config import GlobalSettings

    for var in _NO_KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    return GlobalSettings()


def test_chew_with_no_llm_configured_runs_standard_and_asks_for_no_key(
    stub_pipeline, keyless, monkeypatch
):
    import bibr

    _fail_preflight(monkeypatch)
    result = bibr.chew("paper.pdf", settings=keyless)

    assert result.ok
    assert stub_pipeline.instances[0].kwargs["mode"] == "standard"


def test_chew_with_stray_key_and_default_mode_stays_standard(stub_pipeline, keyless, monkeypatch):
    """Default PIPELINE_MODE is standard: a stray GOOGLE_API_KEY never silently triggers XL."""
    import bibr

    _fail_preflight(monkeypatch)
    keyless.GOOGLE_API_KEY = "test-key"
    result = bibr.chew("paper.pdf", settings=keyless)

    assert result.ok
    assert stub_pipeline.instances[0].kwargs["mode"] == "standard"


def test_chew_with_a_configured_llm_and_auto_mode_runs_xl(stub_pipeline, keyless):
    import bibr

    keyless.GOOGLE_API_KEY = "test-key"
    keyless.pipeline.mode = "auto"
    bibr.chew("paper.pdf", settings=keyless)

    assert stub_pipeline.instances[0].kwargs["mode"] == "xl"


def test_chew_mode_standard_skips_the_llm_preflight_even_with_a_key(stub_pipeline, monkeypatch):
    import bibr

    _fail_preflight(monkeypatch)
    result = bibr.chew("paper.pdf", mode="standard")

    assert result.ok
    assert stub_pipeline.instances[0].kwargs["mode"] == "standard"


@pytest.mark.parametrize(("alias", "expected"), [("lite", "standard"), ("fast", "standard")])
def test_chew_mode_legacy_standard_aliases_normalize_to_standard(
    stub_pipeline, monkeypatch, alias, expected
):
    import bibr

    _fail_preflight(monkeypatch)
    result = bibr.chew("paper.pdf", mode=alias)

    assert result.ok
    assert stub_pipeline.instances[0].kwargs["mode"] == expected


def test_chew_mode_legacy_full_alias_normalizes_to_xl(stub_pipeline, keyless):
    import bibr

    keyless.GOOGLE_API_KEY = "test-key"
    result = bibr.chew("paper.pdf", mode="full", settings=keyless)

    assert result.ok
    assert stub_pipeline.instances[0].kwargs["mode"] == "xl"


def test_chew_mode_xl_without_a_key_fails_and_points_at_standard(stub_pipeline, keyless):
    import bibr

    with pytest.raises(ValueError, match="mode='standard'") as exc_info:
        bibr.chew("paper.pdf", mode="xl", settings=keyless)

    assert "Google API key required" in str(exc_info.value)
    assert stub_pipeline.instances == []


def test_chew_mode_standard_is_the_default(stub_pipeline, keyless):
    import bibr

    bibr.chew("paper.pdf", mode="auto", settings=keyless)
    bibr.chew("paper.pdf", settings=keyless)

    assert [p.kwargs["mode"] for p in stub_pipeline.instances] == ["standard", "standard"]


def test_chew_rejects_an_unknown_mode(stub_pipeline):
    import bibr

    with pytest.raises(ValueError, match="mode must be 'standard', 'xl' or 'auto'"):
        bibr.chew("paper.pdf", mode="turbo")
    assert stub_pipeline.instances == []


@pytest.mark.parametrize(
    ("option", "name"),
    [
        ({"llm": "vllm"}, "llm='vllm'"),
        ({"refs": "llm"}, "refs='llm'"),
        ({"ref_seg": "llm"}, "ref_seg='llm'"),
    ],
)
def test_chew_mode_standard_refuses_an_option_that_needs_an_llm(stub_pipeline, option, name):
    import bibr

    with pytest.raises(ValueError, match="standard mode") as exc_info:
        bibr.chew("paper.pdf", mode="standard", **option)

    assert name in str(exc_info.value)
    assert stub_pipeline.instances == []


def test_an_llm_only_option_with_no_mode_asks_for_an_llm(stub_pipeline, keyless, monkeypatch):
    """refs='llm' on a keyless machine with default mode opts into XL and hits the key check."""
    import bibr

    with pytest.raises(ValueError, match="Google API key required"):
        bibr.chew("paper.pdf", refs="llm", settings=keyless)
    assert stub_pipeline.instances == []


def test_an_llm_only_option_is_refused_when_pipeline_mode_is_explicitly_standard(
    stub_pipeline, keyless
):
    import bibr

    keyless.pipeline.mode = "standard"
    with pytest.raises(ValueError, match="standard mode"):
        bibr.chew("paper.pdf", refs="llm", settings=keyless)
    assert stub_pipeline.instances == []


@pytest.mark.parametrize("mode", [None, "standard", "xl", "lite", "full"])
def test_no_llm_is_structure_only_whatever_the_mode_says(stub_pipeline, keyless, mode):
    import bibr

    options = {} if mode is None else {"mode": mode}
    bibr.chew("paper.pdf", no_llm=True, settings=keyless, **options)

    kwargs = stub_pipeline.instances[0].kwargs
    assert kwargs["mode"] == "xl"
    assert kwargs["no_llm"] is True


def test_chewer_resolves_its_mode_at_construction(stub_pipeline, keyless, monkeypatch):
    import bibr

    _fail_preflight(monkeypatch)
    chewer = bibr.Chewer(settings=keyless)
    try:
        assert chewer._kwargs["mode"] == "standard"
    finally:
        chewer.close()


def test_preflight_llm_returns_the_mode(keyless):
    import bibr.api as api_mod

    assert api_mod._preflight_llm(keyless, {}) == "standard"
    assert api_mod._preflight_llm(keyless, {"mode": "standard"}) == "standard"
    assert api_mod._preflight_llm(keyless, {"no_llm": True}) == "xl"
    keyless.GOOGLE_API_KEY = "test-key"
    assert api_mod._preflight_llm(keyless, {}) == "standard"
    assert api_mod._preflight_llm(keyless, {"mode": "xl"}) == "xl"
    keyless.pipeline.mode = "auto"
    assert api_mod._preflight_llm(keyless, {}) == "xl"


def test_chew_documents_the_mode_option():
    import bibr

    assert "mode" in (bibr.chew.__doc__ or "")
    assert "standard" in (bibr.chew.__doc__ or "")
    assert "xl" in (bibr.chew.__doc__ or "")


def test_chew_preflights_a_managed_local_backend(stub_pipeline, monkeypatch):
    import bibr
    from bibr.exceptions import ConfigurationError
    from bibr.local.cli import run_config

    monkeypatch.setattr(
        run_config,
        "_preflight_local_backend",
        lambda backend: f"{backend} backend selected but no server executable was found.",
    )
    with pytest.raises(ConfigurationError, match="llama-cpp backend selected"):
        bibr.chew("paper.pdf", llm="llama-cpp")
    assert stub_pipeline.instances == []


def test_preflight_llm_uses_pipeline_settings_for_backend_resolution(monkeypatch):
    """api._preflight_llm resolves with the caller's settings, not globals (16).

    Dropping ``settings=`` from the ``resolve_llm_backend`` call falls back
    to the process-global executable lookup, so an injected
    ``rapid_mlx.executable`` would preflight a different backend than the
    pipeline later resolves.
    """
    import platform

    import bibr.api as api_mod
    import bibr.local.pipeline as pipeline_mod
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx
    from bibr.local.cli import run_config

    real_resolve = pipeline_mod.resolve_llm_backend
    seen: dict = {}

    def spy(raw, settings=None):
        seen["raw"] = raw
        seen["settings"] = settings
        return real_resolve(raw, settings=settings)

    pipeline_settings = GlobalSettings()
    pipeline_settings.rapid_mlx.executable = "python3"  # resolvable on PATH
    global_settings = GlobalSettings()
    global_settings.rapid_mlx.executable = "definitely-not-on-path-bibr"

    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(rapid_mlx, "snapshot_settings", lambda settings=None: global_settings)
    monkeypatch.setattr(pipeline_mod, "resolve_llm_backend", spy)
    monkeypatch.setattr(run_config, "_preflight_local_backend", lambda backend: None)

    api_mod._preflight_llm(pipeline_settings, {"llm_backend": "local"})

    assert seen["raw"] == "local"
    assert seen["settings"] is pipeline_settings


# --- Records / Result views -------------------------------------------------


def test_records_df():
    records = Records([{"a": 1}, {"a": 2}])
    df = records.df
    assert list(df["a"]) == [1, 2]
    assert len(df) == 2


def test_result_table_keys_and_aliases():
    result = Result(_export_fixture())
    assert isinstance(result.bib, Records)
    assert result.references == result.bib
    assert result.authors == result.author
    assert result.sections == result.section
    assert [r["title"] for r in result.references] == ["Ref One", "Ref Two"]
    assert list(result.references.df["doi"]) == ["10.1234/ref1", "10.1234/ref2"]


def test_result_metadata_source_and_toplevel_passthrough():
    result = Result(_export_fixture())
    assert result.title == "A Paper"
    assert result.doi == "10.1234/example"
    assert result.paper_id == "10.1234/example"
    assert result.extraction["usage"]["totals"]["input_tokens"] == 10
    assert result["metadata"]["title"] == "A Paper"
    assert result.sha256 == "ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12"
    assert result.data is not None


def test_result_exposes_validated_export_model_without_replacing_raw_data():
    from bibr.export import PaperExport

    payload = _export_fixture()
    result = Result(payload)

    assert isinstance(result.model, PaperExport)
    assert result.model.metadata.title == "A Paper"
    assert result.data is payload


def test_result_missing_attribute_raises():
    result = Result(_export_fixture())
    with pytest.raises(AttributeError):
        _ = result.nonexistent_field


def test_result_empty_table_is_empty_records():
    result = Result(_export_fixture())
    assert result.figure == []
    assert isinstance(result.figure, Records)


def test_result_exposes_every_record_table():
    """Every root array of the export is a ``Records`` table, the footnotes and
    the ROR match tables included."""
    result = Result(_export_fixture())
    for name in ("footnote", "footnotes", "affiliation_match", "funding_match"):
        assert isinstance(getattr(result, name), Records), name


def test_result_repr_and_dir():
    result = Result(_export_fixture())
    text = repr(result)
    assert "10.1234/example" in text
    assert "2 refs" in text
    listing = dir(result)
    assert "references" in listing
    assert "title" in listing


def test_result_save(tmp_path):
    result = Result(_export_fixture())
    out = result.save(tmp_path / "out.json")
    assert json.loads(out.read_text())["paper_id"] == "10.1234/example"
    compact = result.save(tmp_path / "compact.json", compact=True)
    assert "\n" not in compact.read_text()


# --- forward compatibility within 13.x -----------------------------------------


def _next_minor_export_fixture() -> dict:
    """A valid export as a later 13.x writer might emit it: the next minor
    ``schema_version`` plus fields this bibr does not know, at several depths."""
    data = _export_fixture()
    data["schema_version"] = "13.1"
    data["future_block"] = {"enabled": True, "items": [1, 2]}
    data["metadata"]["subtitle"] = "A sequel"
    data["section"][0]["numbering"] = "1."
    data["bib"][0]["raw"] = "Doe J. Ref One. 2020."
    data["bib_match"] = [
        {
            "bib_id": 1,
            "service": "crossref",
            "author": [{"family": "Doe", "given": "J.", "particle": "van"}],
        }
    ]
    data["text"] = [
        {
            "text_id": 1,
            "paragraph_id": 1,
            "section_id": 1,
            "page_number": 1,
            "kind": "body",
            "text": "Some sentence.",
            "language": "en",
        }
    ]
    data["table"] = [
        {
            "table_id": 1,
            "contents": [["a", "b"], ["1", "2"]],
            "page_number": 2,
            "cell_count": 4,
        }
    ]
    data["extraction"]["float_parts"] = [
        {
            "object_type": "table",
            "object_id": 1,
            "part_index": 1,
            "page_number": 2,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "rotation": 90,
        }
    ]
    data["extraction"]["settings"]["future_knob"] = "on"
    data["extraction"]["usage"]["totals"]["reasoning_tokens"] = 0
    return data


def test_result_loads_a_newer_minor_export_with_unknown_fields():
    from bibr.export import PaperExport

    result = Result(_next_minor_export_fixture())

    assert result.title == "A Paper"
    assert result.doi == "10.1234/example"
    assert result.sha256 == "ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12"
    assert [r["title"] for r in result.references] == ["Ref One", "Ref Two"]
    assert result.sections[0]["header"] == "Intro"

    model = result.model
    assert isinstance(model, PaperExport)
    assert model.schema_version == "13.1"
    assert model.metadata.title == "A Paper"
    assert model.section[0].section_type == "intro"
    assert model.bib[0].title == "Ref One"
    assert model.bib_match[0].author is not None
    assert model.bib_match[0].author[0].family == "Doe"
    assert model.text[0].text == "Some sentence."
    assert model.table[0].contents == [["a", "b"], ["1", "2"]]
    assert model.extraction is not None
    assert model.extraction.float_parts is not None
    assert model.extraction.float_parts[0].page_number == 2
    assert model.extraction.settings.ref_seg == "geom"
    assert model.extraction.usage is not None
    assert model.extraction.usage.totals.input_tokens == 10


def test_result_keeps_unknown_fields_from_a_newer_minor_export():
    payload = _next_minor_export_fixture()
    result = Result(payload)

    # The raw dict is untouched, and unknown top-level/metadata keys resolve
    # as attributes like known ones.
    assert result.data is payload
    assert result.future_block == {"enabled": True, "items": [1, 2]}
    assert result.subtitle == "A sequel"
    assert result.references[0]["raw"] == "Doe J. Ref One. 2020."

    model = result.model
    assert model.model_extra == {"future_block": {"enabled": True, "items": [1, 2]}}
    assert model.metadata.model_extra == {"subtitle": "A sequel"}
    assert model.section[0].model_extra == {"numbering": "1."}
    assert model.bib[0].model_extra == {"raw": "Doe J. Ref One. 2020."}
    assert model.bib_match[0].author is not None
    assert model.bib_match[0].author[0].model_extra == {"particle": "van"}
    assert model.table[0].model_extra == {"cell_count": 4}
    assert model.extraction is not None
    assert model.extraction.float_parts is not None
    assert model.extraction.float_parts[0].model_extra == {"rotation": 90}
    assert model.extraction.settings.model_extra == {"future_knob": "on"}

    # Re-wrapping the model keeps the unknown fields in the dumped dict.
    rewrapped = Result(model)
    assert rewrapped.future_block == {"enabled": True, "items": [1, 2]}
    assert rewrapped.data["extraction"]["float_parts"][0]["rotation"] == 90


@pytest.mark.parametrize("version", ["14.0", "14.1", "12.0", "13", "13.1.0", "v13.1"])
def test_result_rejects_a_schema_version_outside_13x(version):
    from pydantic import ValidationError

    payload = _next_minor_export_fixture()
    payload["schema_version"] = version
    with pytest.raises(ValidationError, match="schema_version"):
        Result(payload)


def test_result_rejects_an_export_without_schema_version():
    from pydantic import ValidationError

    payload = _next_minor_export_fixture()
    del payload["schema_version"]
    with pytest.raises(ValidationError, match="schema_version"):
        Result(payload)


def test_result_still_rejects_a_known_field_of_the_wrong_type():
    from pydantic import ValidationError

    payload = _next_minor_export_fixture()
    payload["metadata"]["keywords"] = "not a list"
    with pytest.raises(ValidationError, match="keywords"):
        Result(payload)


@pytest.mark.parametrize(
    ("location", "mutate"),
    [
        ("root", lambda d: d.update(future_block={})),
        ("metadata", lambda d: d["metadata"].update(subtitle="A sequel")),
        ("section", lambda d: d["section"][0].update(numbering="1.")),
        ("bib", lambda d: d["bib"][0].update(raw="Doe J.")),
        ("extraction", lambda d: d["extraction"]["settings"].update(future_knob="on")),
        ("schema_version", lambda d: d.update(schema_version="13.1")),
    ],
)
def test_producer_models_still_reject_fields_they_do_not_define(location, mutate):
    """Leniency is for reading only: what bibr writes must match its own schema."""
    from pydantic import ValidationError

    from bibr.export import PaperExport, validate_export

    payload = _export_fixture()
    PaperExport.model_validate(payload)
    mutate(payload)

    with pytest.raises(ValidationError):
        PaperExport.model_validate(payload)
    assert validate_export(payload), location


# --- option mapping ----------------------------------------------------------


def test_pipeline_kwargs_friendly_names():
    kwargs = _pipeline_kwargs({"ocr": "glm-llama", "llm": "cloud", "memory": "aggressive"})
    assert kwargs == {
        "ocr_backend": "glm-llama",
        "llm_backend": "cloud",
        "memory_mode": "aggressive",
    }


def test_chew_ocr_profile_is_forwarded_to_local_pipeline(stub_pipeline, tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4")

    bibr.chew(path, ocr_profile="glm")

    assert stub_pipeline.instances[0].kwargs["ocr_profile"] == "glm"


def test_pipeline_kwargs_crossref_is_tri_state():
    """``crossref`` passes through untouched: True/False force, None defers."""
    assert _pipeline_kwargs({"crossref": True}) == {"crossref": True}
    assert _pipeline_kwargs({"crossref": False}) == {"crossref": False}
    assert _pipeline_kwargs({"crossref": None}) == {"crossref": None}
    assert "crossref" not in _pipeline_kwargs({})


def test_pipeline_kwargs_pages():
    kwargs = _pipeline_kwargs({"pages": "2-5"})
    assert kwargs == {"start_page": 1, "end_page": 4}


def test_pipeline_kwargs_unknown_option_raises():
    with pytest.raises(TypeError, match="unknown chew\\(\\) option 'banana'"):
        _pipeline_kwargs({"banana": True})


# --- chew / achew ------------------------------------------------------------


async def test_achew_returns_result_and_closes(stub_pipeline):
    result = await bibr.achew("paper.pdf", ocr="glm-llama", paper_id="p1")
    assert isinstance(result, Result)
    assert result.title == "A Paper"
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ocr_backend"] == "glm-llama"
    assert pipeline.paper_id == "p1"
    assert pipeline.closed


def test_all_public_processing_boundaries_expose_settings():
    for function in (
        bibr.chew,
        bibr.achew,
        bibr.chew_file,
        bibr.achew_file,
        bibr.chew_many,
        bibr.achew_many,
        bibr.Chewer,
    ):
        assert "settings" in inspect.signature(function).parameters


def test_chew_passes_explicit_settings_to_pipeline(stub_pipeline):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.ocr.model = "public-api-model"

    bibr.chew("paper.pdf", settings=settings)

    (pipeline,) = stub_pipeline.instances
    assert pipeline.settings is settings


async def test_achew_closes_pipeline_on_error(stub_pipeline):
    async def boom(self, path, paper_id=None, progress=None):  # noqa: ARG002
        raise RuntimeError("ocr exploded")

    with patch.object(_StubPipeline, "process_file", boom):
        with pytest.raises(RuntimeError, match="ocr exploded"):
            await bibr.achew("paper.pdf")
    (pipeline,) = stub_pipeline.instances
    assert pipeline.closed


async def test_chew_refuses_running_loop():
    with pytest.raises(RuntimeError, match="achew"):
        bibr.chew("paper.pdf")


def test_chew_sync_end_to_end(stub_pipeline):
    result = bibr.chew("paper.pdf", memory="balanced")
    assert result.references.df.shape[0] == 2
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["memory_mode"] == "balanced"
    assert pipeline.closed


def test_chew_refs_is_per_run_not_global(stub_pipeline, monkeypatch):
    # refs= must ride the pipeline's RunConfig; mutating the process-global
    # Settings races concurrent Chewers and leaks into later calls.
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "llm")
    bibr.chew("paper.pdf", refs="ner")
    assert bibr.config.Settings.REF_PARSE_STRATEGY == "llm"
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_parse_strategy"] == "ner"


@pytest.mark.parametrize("refs_value", ["ner", "llm", "llm-chunked"])
def test_chew_refs_accepts_whitelisted_values(stub_pipeline, refs_value):
    bibr.chew("paper.pdf", refs=refs_value)
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_parse_strategy"] == refs_value


def test_chew_refs_invalid_raises():
    with pytest.raises(
        ValueError, match="refs must be 'ner', 'llm', 'llm-chunked', 'ref-llm', or 'off'"
    ):
        bibr.chew("paper.pdf", refs="bogus")


def test_lazy_exports():
    import importlib

    mod = importlib.import_module("bibr")
    for name in ("chew", "achew", "Result", "Records", "ChewFailure", "Chewer"):
        assert callable(getattr(mod, name)) or isinstance(getattr(mod, name), type)


# --- ChewFailure / Result.ok --------------------------------------------------


def test_result_ok_is_true():
    assert Result(_export_fixture()).ok is True


def test_chew_failure_attributes_and_ok():
    from bibr.api import ChewFailure

    f = ChewFailure(path="bad.pdf", error="OCR failed", error_code="ocr_failed", failed_stage="ocr")
    assert f.ok is False
    assert f.path.name == "bad.pdf"
    assert f.error == "OCR failed"
    assert f.error_code == "ocr_failed"
    assert f.failed_stage == "ocr"
    assert "bad.pdf" in repr(f)
    assert "OCR failed" in repr(f)


# --- batch chew() -------------------------------------------------------------


def _touch_pdfs(tmp_path, *names):
    paths = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b"%PDF-1.4 fake")
        paths.append(p)
    return paths


def test_chew_list_returns_ordered_results(stub_pipeline, tmp_path):
    paths = _touch_pdfs(tmp_path, "b.pdf", "a.pdf")
    results = bibr.chew(paths)
    assert isinstance(results, list)
    assert [r.paper_id for r in results] == ["b", "a"]  # input order, not sorted
    assert len(stub_pipeline.instances) == 1  # models load once
    assert stub_pipeline.instances[0].closed


def _paired_paths(tmp_path, stem="a"):
    pdf, other = _touch_pdfs(tmp_path, f"{stem}.pdf", "bad.pdf")
    xml = pdf.with_suffix(".xml")
    xml.write_bytes(b'<?xml version="1.0"?><article><body/></article>')
    return xml, pdf, other


@pytest.mark.parametrize("pair_pdf", [True, False])
def test_batch_maps_each_input_to_its_outcome(stub_pipeline, tmp_path, pair_pdf):
    xml, pdf, bad = _paired_paths(tmp_path)
    paths = [xml, pdf, bad]
    batch = bibr.chew_many(paths, pair_pdf=pair_pdf, batch_size=1)

    assert isinstance(batch, bibr.BatchResults)
    assert isinstance(batch, list)
    assert [path for path, _ in batch.by_input] == paths
    assert [outcome.ok for _, outcome in batch.by_input] == [True, True, False]
    assert batch.by_input[-1] == (bad, batch[-1])
    assert batch[-1].path == bad
    if pair_pdf:
        assert [outcome.ok for outcome in batch] == [True, False]
        assert batch.by_input[:2] == ((xml, batch[0]), (pdf, batch[0]))
        assert stub_pipeline.instances[0].chunks == [[xml], [bad]]
        assert bibr.write_tables(batch, tmp_path / "tables").papers == 1
    else:
        assert batch.by_input == tuple(zip(paths, batch, strict=True))
        assert stub_pipeline.instances[0].chunks == [[xml], [pdf], [bad]]


def test_paired_batch_keeps_primary_order_and_repeated_inputs(stub_pipeline, tmp_path):
    xml, pdf, bad = _paired_paths(tmp_path)
    paths = (str(pdf), bad, xml, bad)
    batch = bibr.chew(paths)
    first, paired, last = batch
    assert first is not last
    assert [outcome.ok for outcome in batch] == [False, True, False]
    assert batch.by_input == ((pdf, paired), (bad, first), (xml, paired), (bad, last))
    # The mapping records the original run even if a caller reorders the list.
    batch.reverse()
    assert batch.by_input[1] == (bad, first)


async def test_failed_pair_maps_both_inputs_to_the_same_failure(stub_pipeline, tmp_path):
    xml, pdf, _ = _paired_paths(tmp_path, stem="bad-pair")
    batch = await bibr.achew_many([pdf, xml])
    (failure,) = batch
    assert isinstance(failure, bibr.ChewFailure)
    assert failure.path == xml
    assert batch.by_input == ((pdf, failure), (xml, failure))


def test_chewer_directory_and_explicit_inputs_share_pairing_rules(stub_pipeline, tmp_path):
    xml, pdf, bad = _paired_paths(tmp_path)
    (tmp_path / "notes.txt").touch()
    with bibr.Chewer() as session:
        batch = session.chew(tmp_path)
        assert batch.by_input == ((pdf, batch[0]), (xml, batch[0]), (bad, batch[1]))
        separate = session.chew_many([xml, pdf, bad], pair_pdf=False)
        assert separate.by_input == tuple(zip([xml, pdf, bad], separate, strict=True))


async def test_async_chewer_and_directory_keep_input_mapping(stub_pipeline, tmp_path):
    xml, pdf, bad = _paired_paths(tmp_path)
    batch = await bibr.achew(tmp_path)
    assert batch.by_input == ((pdf, batch[0]), (xml, batch[0]), (bad, batch[1]))
    async with bibr.Chewer() as session:
        batch = await session.achew_many([pdf, bad, xml])
        assert batch.by_input == ((pdf, batch[1]), (bad, batch[0]), (xml, batch[1]))
        assert (await session.achew([])).by_input == ()


def test_directory_input_snapshot_precedes_model_startup(stub_pipeline, tmp_path, monkeypatch):
    xml, pdf, bad = _paired_paths(tmp_path)
    original = stub_pipeline.__init__

    def load(pipeline, **kwargs):
        original(pipeline, **kwargs)
        (tmp_path / "late.pdf").touch()

    monkeypatch.setattr(stub_pipeline, "__init__", load)
    batch = bibr.chew(tmp_path)
    assert [path for path, _ in batch.by_input] == [pdf, xml, bad]
    assert stub_pipeline.instances[0].chunks == [[xml, bad]]


def test_chew_directory_sorted_supported_only(stub_pipeline, tmp_path):
    _touch_pdfs(tmp_path, "z.pdf", "a.pdf")
    (tmp_path / "notes.txt").write_text("skip me")
    (tmp_path / "sub").mkdir()
    results = bibr.chew(tmp_path)
    assert [r.paper_id for r in results] == ["a", "z"]  # sorted, .txt and subdir skipped


def test_chew_single_file_still_returns_result(stub_pipeline, tmp_path):
    (p,) = _touch_pdfs(tmp_path, "one.pdf")
    result = bibr.chew(p)
    assert isinstance(result, Result)


def test_chew_file_has_unambiguous_result_type(stub_pipeline, tmp_path):
    (path,) = _touch_pdfs(tmp_path, "one.pdf")

    result = bibr.chew_file(path)

    assert isinstance(result, Result)


def test_chew_file_rejects_directory_before_constructing_pipeline(stub_pipeline, tmp_path):
    with pytest.raises(IsADirectoryError, match="requires a file"):
        bibr.chew_file(tmp_path)
    assert stub_pipeline.instances == []


def test_chew_many_has_unambiguous_batch_type(stub_pipeline, tmp_path):
    paths = _touch_pdfs(tmp_path, "a.pdf", "bad.pdf")

    results = bibr.chew_many(paths, batch_size=1)

    assert [result.ok for result in results] == [True, False]


def test_chew_batch_failure_yields_chewfailure_in_place(stub_pipeline, tmp_path):
    from bibr.api import ChewFailure

    paths = _touch_pdfs(tmp_path, "good.pdf", "bad.pdf", "fine.pdf")
    results = bibr.chew(paths)
    assert [type(r) for r in results] == [Result, ChewFailure, Result]
    assert results[1].error == "OCR exploded"
    assert [r.paper_id for r in results if r.ok] == ["good", "fine"]


def test_chew_batch_respects_batch_size(stub_pipeline, tmp_path):
    paths = _touch_pdfs(tmp_path, "a.pdf", "b.pdf", "c.pdf")
    bibr.chew(paths, batch_size=2)
    assert [len(c) for c in stub_pipeline.instances[0].chunks] == [2, 1]


def test_chew_empty_dir_raises(stub_pipeline, tmp_path):
    with pytest.raises(ValueError, match="no supported files"):
        bibr.chew(tmp_path)


def test_chew_empty_list_returns_empty(stub_pipeline):
    assert bibr.chew([]) == []
    assert bibr.chew_many([]).by_input == ()
    assert stub_pipeline.instances == []  # no pipeline constructed


def test_chew_paper_id_with_batch_raises(stub_pipeline, tmp_path):
    paths = _touch_pdfs(tmp_path, "a.pdf")
    with pytest.raises(TypeError, match="paper_id"):
        bibr.chew(paths, paper_id="x")


def test_chewfailure_importable_from_bibr():
    from bibr import ChewFailure  # noqa: F401


class _ScriptedPipeline:
    """Mirrors the export stage's paper_id (the caller's, else the stem) and
    runs ``script(stems)`` per chunk: it may raise, or fail files itself."""

    memory_mode = "balanced"

    def __init__(self, script=lambda stems, states: None):
        self.script = script
        self.chunks: list[list[str]] = []

    async def process_chunk(self, file_states, progress=None, config=None):
        stems = [fs.path.stem for fs in file_states]
        self.chunks.append(stems)
        self.script(stems, file_states)
        for fs in file_states:
            if fs.error is None:
                data = _export_fixture()
                data["paper_id"] = fs.paper_id or fs.path.stem
                data["source"]["file_name"] = fs.path.name
                fs.result_json = data


@pytest.mark.parametrize(
    "case", ["missing", "directory", "catalog", "truncated", "late_corruption"]
)
async def test_batch_input_mapping_includes_validation_failures(tmp_path, case):
    from unittest.mock import MagicMock

    from bibr.api import _process_batch
    from bibr.pipeline.context import PipelineContext, RunConfig
    from bibr.pipeline.progress import NullProgress
    from bibr.pipeline.stages.validate import ValidateStage

    class ValidatingPipeline(_ScriptedPipeline):
        async def process_chunk(self, file_states, progress=None):
            if case == "late_corruption":
                # The XML became unreadable after the two inputs were paired.
                assert len(file_states) == 1 and file_states[0].companion_pdf_path == pdf
                xml.write_bytes(b"<article><p>" + b"x" * 9000)
            context = PipelineContext(
                file_states=file_states,
                progress=NullProgress(),
                resources=MagicMock(),
                config=RunConfig(),
            )
            await ValidateStage().run(context)
            await super().process_chunk(file_states, progress)

    xml = tmp_path / "paper.xml"
    pdf = tmp_path / "paper.pdf"
    xml.write_bytes(b"<article/>")
    if case == "directory":
        pdf.mkdir()
    elif case in {"catalog", "truncated", "late_corruption"}:
        pdf.write_bytes((Path(__file__).parent / "fixtures/native_text_sample.pdf").read_bytes())
        if case == "catalog":
            xml.write_bytes(b"<?xml version='1.0'?><catalog><article/></catalog>")
        elif case == "truncated":
            # A malformed tail already present at discovery must not hide a
            # readable PDF behind the XML validation failure.
            xml.write_bytes(b"<article><p>" + b"x" * 9000)

    batch = await _process_batch(ValidatingPipeline(), [pdf, xml], batch_size=2)
    if case == "late_corruption":
        (failure,) = batch
        assert failure.error_code == "corrupted_file"
        assert batch.by_input == ((pdf, failure), (xml, failure))
    else:
        pdf_result, xml_result = batch
        assert batch.by_input == ((pdf, pdf_result), (xml, xml_result))
        assert pdf_result.ok is (case in {"catalog", "truncated"})
        assert xml_result.ok is (case not in {"catalog", "truncated"})
        if case == "truncated":
            assert xml_result.error_code == "corrupted_file"


async def test_retry_keeps_mapping_to_the_final_paired_outcome(tmp_path):
    from bibr.api import _process_batch

    xml, pdf, bad = _paired_paths(tmp_path)
    companions = []

    def script(stems, states):
        companions.extend(fs.companion_pdf_path for fs in states if fs.path == xml)
        if "bad" in stems:
            raise RuntimeError("chunk failed")

    batch = await _process_batch(_ScriptedPipeline(script), [pdf, bad, xml], batch_size=2)
    failure, paired = batch
    assert failure.error_code == "chunk_error"
    assert paired.ok
    assert companions == [pdf, pdf]
    assert batch.by_input == ((pdf, paired), (bad, failure), (xml, paired))


def test_batch_stem_collisions_get_ids_the_tables_can_join(tmp_path):
    from bibr.api import _process_batch
    from bibr.batch.manifest import sha256_file

    files = []
    for rel, body in (("a/paper.pdf", b"one"), ("b/paper.pdf", b"two"), ("c/paper.xml", b"<x/>")):
        path = tmp_path / rel
        path.parent.mkdir()
        path.write_bytes(body)
        files.append(path)

    results = asyncio.run(_process_batch(_ScriptedPipeline(), files, batch_size=8))

    assert [r.paper_id for r in results] == [f"paper-{sha256_file(f)[:8]}" for f in files]
    assert bibr.write_tables(results, tmp_path / "tables").papers == 3


def test_a_library_batch_caps_the_malloc_arenas_before_its_first_chunk(tmp_path, monkeypatch):
    """chew() on a list applies PIPELINE_MALLOC_ARENAS itself (bibr batch does it earlier)."""
    from bibr.api import _process_batch
    from bibr.utils import heap

    events: list[str] = []
    monkeypatch.setattr(heap, "limit_arenas_for_batch", lambda settings=None: events.append("cap"))

    class _Recording(_ScriptedPipeline):
        async def process_chunk(self, file_states, progress=None, config=None):
            events.append("chunk")
            await super().process_chunk(file_states, progress=progress, config=config)

    files = _touch_pdfs(tmp_path, "a.pdf", "b.pdf")
    asyncio.run(_process_batch(_Recording(), files, batch_size=1))
    assert events == ["cap", "chunk", "chunk"]


def test_write_tables_names_the_files_behind_a_duplicate_paper_id(tmp_path):
    one, two = _export_fixture(), _export_fixture()
    two["source"] = {**two["source"], "file_name": "paper.xml"}
    with pytest.raises(
        ValueError, match=r"10.1234/example \(paper.pdf\) and 10.1234/example \(paper.xml\)"
    ):
        bibr.write_tables([Result(one), Result(two)], tmp_path / "tables")


def test_a_crashed_chunk_keeps_its_neighbours_results():
    """A crash of one chunk must not discard the batch: its files run again on
    their own, and only the one that crashes by itself fails."""
    from bibr.api import ChewFailure, _process_batch

    def script(stems, states):
        if "p5" in stems:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    pipeline = _ScriptedPipeline(script)
    files = [Path(f"p{i}.pdf") for i in range(8)]

    results = asyncio.run(_process_batch(pipeline, files, batch_size=4))

    assert pipeline.chunks == [
        ["p0", "p1", "p2", "p3"],
        ["p4", "p5", "p6", "p7"],
        ["p4"],
        ["p5"],
        ["p6"],
        ["p7"],
    ]
    assert [r.ok for r in results] == [True] * 5 + [False] + [True] * 2
    failure = results[5]
    assert isinstance(failure, ChewFailure)
    assert failure.error_code == "chunk_error"
    assert failure.error == "RuntimeError: CUDA error: an illegal memory access was encountered"
    assert failure.outage is False


def test_a_crash_on_a_dead_service_is_an_outage_and_settled_files_keep_their_verdict():
    """A chunk that dies on a refused connection is an outage, for the file
    run alone as for a one-file chunk; a file that failed on its own before
    the crash is not run again."""
    import httpx

    from bibr.api import _process_batch

    def script(stems, states):
        if len(stems) > 1:
            states[0].set_error("OCR failed: bad image", code="ocr_failed", stage="ocr")
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if stems in (["doomed"], ["solo"]):
            raise httpx.ConnectError("[Errno 111] Connection refused")

    pipeline = _ScriptedPipeline(script)
    files = [Path(f"{name}.pdf") for name in ("garbled", "doomed", "fine", "solo")]

    results = asyncio.run(_process_batch(pipeline, files, batch_size=3))

    assert pipeline.chunks == [["garbled", "doomed", "fine"], ["doomed"], ["fine"], ["solo"]]
    assert [r.ok for r in results] == [False, False, True, False]
    assert (results[0].error_code, results[0].outage) == ("ocr_failed", False)
    for failure in (results[1], results[3]):
        assert failure.error_code == "chunk_error"
        assert failure.error == "ConnectError: [Errno 111] Connection refused"
        assert failure.outage is True


def test_a_crashed_chunk_releases_its_pages_before_its_files_run_again(monkeypatch):
    """The one-by-one re-runs exist for chunks too big to fit: they must not
    run while the crashed chunk's pages, on its states or in the frames of its
    traceback, are still alive."""
    import gc
    import logging
    import weakref

    from bibr.api import _process_batch

    class Page:
        pass

    # pytest's log capture would keep the logged traceback, and its frames.
    monkeypatch.setattr(logging.getLogger("bibr.api"), "propagate", False)
    pages: list[weakref.ref] = []
    alive: list[int] = []

    def script(stems, states):
        if len(states) > 1:
            held = [Page() for _ in states]  # a stage's locals, as in a real crash
            for fs, page in zip(states, held, strict=True):
                fs.page_images = [page]
            pages.extend(weakref.ref(page) for page in held)
            raise MemoryError("CUDA out of memory")
        gc.collect()
        alive.append(sum(ref() is not None for ref in pages))

    results = asyncio.run(
        _process_batch(_ScriptedPipeline(script), [Path("a.pdf"), Path("b.pdf")], batch_size=2)
    )

    assert [r.ok for r in results] == [True, True]
    assert alive == [0, 0]


def test_a_file_the_pipeline_left_without_a_result_is_a_failure_not_an_exception():
    from bibr.api import _process_batch

    class Forgetful(_ScriptedPipeline):
        async def process_chunk(self, file_states, progress=None, config=None):
            await super().process_chunk(file_states, progress, config)
            file_states[0].result_json = None

    results = asyncio.run(_process_batch(Forgetful(), [Path("a.pdf"), Path("b.pdf")], batch_size=2))

    assert [r.ok for r in results] == [False, True]
    assert results[0].error_code == "chunk_error"
    assert results[0].error == "pipeline completed without an export result"


def test_batch_failures_say_whether_a_service_was_down():
    import httpx

    from bibr.api import _process_batch

    def script(stems, states):
        by_stem = {fs.path.stem: fs for fs in states}
        by_stem["refused"].set_error(
            "OCR failed for all pages: refused",
            code="ocr_failed",
            stage="ocr",
            exc=httpx.ConnectError("[Errno 111] Connection refused"),
        )
        by_stem["init"].set_error(
            "OCR backend init failed: no GPU", code="ocr_failed", stage="ocr", outage=True
        )
        by_stem["garbled"].set_error("OCR failed: bad image", code="ocr_failed", stage="ocr")

    files = [Path(f"{name}.pdf") for name in ("refused", "init", "garbled", "fine")]
    results = asyncio.run(_process_batch(_ScriptedPipeline(script), files, batch_size=4))

    assert [getattr(r, "outage", None) for r in results] == [True, True, False, None]


# --- consolidate --------------------------------------------------------------


def test_chew_consolidate_true_maps_to_fill(stub_pipeline, tmp_path):
    p = tmp_path / "one.pdf"
    p.write_bytes(b"%PDF-1.4")
    bibr.chew(p, consolidate=True)
    assert stub_pipeline.instances[0].kwargs["consolidate"] == "fill"


def test_chew_consolidate_replace_passthrough(stub_pipeline, tmp_path):
    p = tmp_path / "one.pdf"
    p.write_bytes(b"%PDF-1.4")
    bibr.chew(p, consolidate="replace")
    assert stub_pipeline.instances[0].kwargs["consolidate"] == "replace"


def test_chew_consolidate_invalid_raises():
    with pytest.raises(ValueError, match="consolidate"):
        bibr.chew("paper.pdf", consolidate="merge")


def test_result_consolidate_returns_new_result():
    data = _export_fixture()
    data["bib_match"] = [{"bib_id": 1, "service": "crossref", "container": "J. Test"}]
    result = Result(data)
    enriched = result.consolidate()
    assert enriched is not result
    assert enriched.bib[0]["container"] == "J. Test"
    assert enriched.extraction["diagnostics"]["consolidation"] == [
        {"bib_id": 1, "fields": ["container"]}
    ]
    assert "container" not in result.bib[0]  # original untouched
    assert "consolidation" not in (result.extraction.get("diagnostics") or {})


@pytest.mark.parametrize("storage", ["json", "parquet"])
def test_result_consolidation_keeps_doi_provenance_after_reload(storage, tmp_path):
    data = _export_fixture()
    data["bib"][0].update(doi=None, title="The enduring legacy of power posing in marketing")
    data["bib_match"] = [
        {"bib_id": 1, "service": "crossref", "doi": "10.1234/near", "title": "Power posing"}
    ]
    first = Result(data).consolidate("replace")
    if storage == "json":
        saved = first.save(tmp_path / "paper.json")
        restored = Result(json.loads(saved.read_bytes()))
    else:
        bibr.write_tables([first], tmp_path)
        restored = Result.from_tables(tmp_path, first.paper_id)

    second = restored.consolidate("replace")
    assert second.bib[0]["doi"] == "10.1234/near"
    assert second.bib[0]["title"] == data["bib"][0]["title"]
    assert second.extraction["diagnostics"]["consolidation"] == [{"bib_id": 1, "fields": ["doi"]}]
    assert "differs from the Crossref record (title)" in second.to_bibtex()


def test_chew_consolidate_false_forces_off(stub_pipeline, tmp_path):
    p = tmp_path / "one.pdf"
    p.write_bytes(b"%PDF-1.4")
    bibr.chew(p, consolidate=False)
    assert stub_pipeline.instances[0].kwargs["consolidate"] == "off"


def test_chew_consolidate_none_defers_to_settings(stub_pipeline, tmp_path):
    p = tmp_path / "one.pdf"
    p.write_bytes(b"%PDF-1.4")
    bibr.chew(p, consolidate=None)
    assert "consolidate" not in stub_pipeline.instances[0].kwargs


# --- Chewer (warm-pipeline session) --------------------------------------------


def test_chewer_reuses_one_pipeline_across_calls(stub_pipeline, tmp_path):
    a, b = _touch_pdfs(tmp_path, "a.pdf", "b.pdf")
    with bibr.Chewer(ocr="glm-llama") as chewer:
        r1 = chewer.chew(a)
        r2 = chewer.chew(b)
    assert isinstance(r1, Result)
    assert isinstance(r2, Result)
    (pipeline,) = stub_pipeline.instances  # models load once across calls
    assert pipeline.kwargs["ocr_backend"] == "glm-llama"
    assert pipeline.closed


def test_chewer_single_and_batch_semantics_match_chew(stub_pipeline, tmp_path):
    from bibr.api import ChewFailure

    good, bad = _touch_pdfs(tmp_path, "good.pdf", "bad.pdf")
    with bibr.Chewer() as chewer:
        single = chewer.chew(good)
        batch = chewer.chew([good, bad])
    assert isinstance(single, Result)
    assert [type(r) for r in batch] == [Result, ChewFailure]
    assert len(stub_pipeline.instances) == 1


def test_chewer_explicit_single_and_batch_methods(stub_pipeline, tmp_path):
    good, bad = _touch_pdfs(tmp_path, "good.pdf", "bad.pdf")
    with bibr.Chewer() as chewer:
        single = chewer.chew_file(good)
        batch = chewer.chew_many([good, bad])

    assert isinstance(single, Result)
    assert [result.ok for result in batch] == [True, False]


def test_chewer_closed_raises(stub_pipeline, tmp_path):
    (p,) = _touch_pdfs(tmp_path, "one.pdf")
    chewer = bibr.Chewer()
    with chewer:
        chewer.chew(p)
    with pytest.raises(RuntimeError, match="closed"):
        chewer.chew(p)


def test_chewer_close_idempotent_and_lazy(stub_pipeline):
    chewer = bibr.Chewer()
    chewer.close()
    chewer.close()
    assert stub_pipeline.instances == []  # never chewed → no pipeline constructed


def test_chewer_invalid_option_raises_eagerly(stub_pipeline):
    with pytest.raises(TypeError, match="banana"):
        bibr.Chewer(banana=True)
    assert stub_pipeline.instances == []


async def test_chewer_async_context(stub_pipeline, tmp_path):
    a, b = _touch_pdfs(tmp_path, "a.pdf", "b.pdf")
    async with bibr.Chewer() as chewer:
        r1 = await chewer.achew(a)
        r2 = await chewer.achew(b)
    assert r1.ok
    assert r2.ok
    (pipeline,) = stub_pipeline.instances
    assert pipeline.closed


async def test_two_chewers_keep_distinct_settings_snapshots(stub_pipeline, monkeypatch):
    from bibr.config import GlobalSettings, Settings

    first_source = GlobalSettings()
    second_source = GlobalSettings()
    first_source.ocr.model = "first-model"
    first_source.resolver.url = "http://first"
    second_source.ocr.model = "second-model"
    second_source.resolver.url = "http://second"

    first = bibr.Chewer(settings=first_source, refs="off")
    second = bibr.Chewer(settings=second_source, refs="off")

    first_source.ocr.model = "mutated-source"
    second_source.resolver.url = "http://mutated-source"
    monkeypatch.setattr(Settings.ocr, "model", "mutated-global")
    monkeypatch.setattr(Settings.resolver, "url", "http://mutated-global")

    try:
        await asyncio.gather(first.achew("first.pdf"), second.achew("second.pdf"))
        pipelines = {pipeline.settings.ocr.model: pipeline for pipeline in stub_pipeline.instances}
        assert pipelines["first-model"].settings.resolver.url == "http://first"
        assert pipelines["second-model"].settings.resolver.url == "http://second"
        assert pipelines["first-model"].settings is not first_source
        assert pipelines["second-model"].settings is not second_source
    finally:
        await asyncio.gather(first.aclose(), second.aclose())


async def test_chewer_sync_chew_refuses_running_loop(stub_pipeline):
    chewer = bibr.Chewer()
    with pytest.raises(RuntimeError, match="achew"):
        chewer.chew("paper.pdf")
    await chewer.aclose()


def test_chewer_paper_id_with_batch_raises(stub_pipeline, tmp_path):
    paths = _touch_pdfs(tmp_path, "a.pdf")
    with bibr.Chewer() as chewer, pytest.raises(TypeError, match="paper_id"):
        chewer.chew(paths, paper_id="x")


def test_chewer_refs_is_per_run_not_global(stub_pipeline, monkeypatch, tmp_path):
    # Two Chewers with different refs must not clobber each other through
    # process-global Settings; each carries its strategy in pipeline kwargs.
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "llm")
    (p,) = _touch_pdfs(tmp_path, "one.pdf")
    chewer = bibr.Chewer(refs="ner")
    chewer.chew(p)
    chewer.close()
    assert bibr.config.Settings.REF_PARSE_STRATEGY == "llm"
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_parse_strategy"] == "ner"


def test_ctrl_c_cancels_the_chew_before_close_runs(stub_pipeline, tmp_path, monkeypatch):
    """Ctrl-C must not leave the chew pending on the Chewer's loop, where
    close() would resume it alongside the teardown (and let it start an OCR
    server after shutdown_ocr ran)."""
    import _thread
    import os
    import signal
    import sys
    import threading

    events: list[str] = []

    async def slow_file(self, path, paper_id=None, progress=None):
        events.append("chew started")
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            events.append("chew cancelled")
            raise
        events.append("chew resumed")
        return _export_fixture()

    async def aclose(self):
        events.append("aclose")

    monkeypatch.setattr(stub_pipeline, "process_file", slow_file)
    monkeypatch.setattr(stub_pipeline, "aclose", aclose)
    chewer = bibr.Chewer()
    (paper,) = _touch_pdfs(tmp_path, "one.pdf")
    if sys.platform == "win32":
        # os.kill(pid, SIGINT) is TerminateProcess on Windows and would kill
        # the whole pytest process. interrupt_main trips SIGINT the way the
        # console Ctrl-C handler does, and the trip wakes the Proactor loop
        # through its signal wakeup fd.
        timer = threading.Timer(0.3, _thread.interrupt_main, (signal.SIGINT,))
    else:
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            chewer.chew(paper)
    finally:
        timer.cancel()
    chewer.close()

    assert events == ["chew started", "chew cancelled", "aclose"]


def test_chewer_leaves_the_threads_current_event_loop_alone(stub_pipeline, tmp_path, monkeypatch):
    """A caller's current loop (the legacy get_event_loop pattern) must stay
    current through chew() and after close()."""
    (paper,) = _touch_pdfs(tmp_path, "one.pdf")
    seen: list[asyncio.AbstractEventLoop] = []

    async def process_file(self, path, paper_id=None, progress=None):
        seen.append(asyncio.get_running_loop())
        return _export_fixture()

    monkeypatch.setattr(stub_pipeline, "process_file", process_file)
    policy = asyncio.get_event_loop_policy()
    mine = asyncio.new_event_loop()
    asyncio.set_event_loop(mine)
    try:
        chewer = bibr.Chewer()
        chewer.chew(paper)
        assert policy.get_event_loop() is mine
        chewer.close()
        assert policy.get_event_loop() is mine
        assert mine.run_until_complete(asyncio.sleep(0, "still usable")) == "still usable"
    finally:
        asyncio.set_event_loop(None)
        mine.close()
    (private,) = seen
    assert private is not mine
    assert private.is_closed()  # close() closed the Chewer's own loop


async def test_close_inside_a_running_loop_leaves_aclose_to_release_the_pipeline(
    stub_pipeline, tmp_path
):
    """``with bibr.Chewer() as c: await c.achew(p)`` ends in a sync close()
    inside the loop; it must fail without marking the Chewer closed, so the
    documented fallback still releases the pipeline."""
    (paper,) = _touch_pdfs(tmp_path, "one.pdf")
    chewer = bibr.Chewer()
    await chewer.achew(paper)

    with pytest.raises(RuntimeError, match="aclose"):
        chewer.close()
    (pipeline,) = stub_pipeline.instances
    assert not pipeline.closed

    await chewer.aclose()
    assert pipeline.closed


def test_chewer_repr_states(stub_pipeline, tmp_path):
    (p,) = _touch_pdfs(tmp_path, "one.pdf")
    chewer = bibr.Chewer()
    assert "cold" in repr(chewer)
    chewer.chew(p)
    assert "warm" in repr(chewer)
    chewer.close()
    assert "closed" in repr(chewer)


def test_chew_refs_off_rides_run_config(stub_pipeline):
    bibr.chew("paper.pdf", refs="off")
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_parse_strategy"] == "off"


def test_chew_refs_false_means_off(stub_pipeline):
    bibr.chew("paper.pdf", refs=False)
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_parse_strategy"] == "off"


def test_chew_ref_seg_rides_run_config(stub_pipeline, monkeypatch):
    # ref_seg= must ride RunConfig like refs= — never the process-global Settings.
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "geom")
    bibr.chew("paper.pdf", ref_seg="region")
    assert bibr.config.Settings.REF_SEG_STRATEGY == "geom"
    (pipeline,) = stub_pipeline.instances
    assert pipeline.kwargs["ref_seg_strategy"] == "region"


def test_chew_ref_seg_invalid_raises():
    with pytest.raises(ValueError, match="ref_seg must be"):
        bibr.chew("paper.pdf", ref_seg="bogus")


@pytest.fixture
def heap_trims(monkeypatch):
    import bibr.pipeline.pipeline  # noqa: F401 - binds the real trim functions first
    from bibr.utils import heap

    calls: list[int] = []
    pipelines: list = []

    async def trim():
        calls.append(len(pipelines[0].chunks) if pipelines else -1)
        return True

    monkeypatch.setattr(heap, "arelease_free_heap", trim)
    return calls, pipelines


def test_a_batch_hands_freed_heap_back_after_each_chunk(heap_trims):
    from bibr.api import _process_batch

    calls, pipelines = heap_trims
    pipeline = _ScriptedPipeline()
    pipelines.append(pipeline)

    asyncio.run(_process_batch(pipeline, [Path(f"p{i}.pdf") for i in range(10)], batch_size=4))

    assert calls == [1, 2, 3]


def test_a_crashed_chunk_trims_once_after_its_files_ran_again(heap_trims):
    from bibr.api import _process_batch

    def script(stems, states):
        if "p5" in stems:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    calls, pipelines = heap_trims
    pipeline = _ScriptedPipeline(script)
    pipelines.append(pipeline)

    asyncio.run(_process_batch(pipeline, [Path(f"p{i}.pdf") for i in range(8)], batch_size=4))

    # Chunk 1, then chunk 2 crashes and its four files run alone (chunks 3-6).
    assert calls == [1, 6]


def test_heap_trim_off_never_trims(heap_trims):
    from types import SimpleNamespace

    from bibr.api import _process_batch

    calls, pipelines = heap_trims
    pipeline = _ScriptedPipeline()
    pipeline.settings = SimpleNamespace(pipeline=SimpleNamespace(heap_trim="off"))
    pipelines.append(pipeline)

    asyncio.run(_process_batch(pipeline, [Path(f"p{i}.pdf") for i in range(8)], batch_size=4))

    assert calls == []


@pytest.fixture
def heap_calls(monkeypatch):
    """A real ``Pipeline`` that only exports, in place of ``LocalPipeline``; what it does to the heap."""
    from unittest.mock import MagicMock

    from bibr.config import GlobalSettings
    from bibr.pipeline.context import RunConfig
    from bibr.pipeline.pipeline import Pipeline
    from bibr.utils import heap

    class _Export:
        name = "export"

        async def run(self, ctx):
            for fs in ctx.file_states:
                fs.result_json = _export_fixture()

    class _ExportOnly(Pipeline):
        def __init__(self, **_kwargs):
            super().__init__(
                stages=[_Export()],
                resources=MagicMock(),
                config=RunConfig(),
                settings=GlobalSettings(),
            )

    calls: list[str] = []

    def trim(pad):
        calls.append("trim")
        heap._last_trim = float("-inf")  # as if the next one came much later

    monkeypatch.setattr(heap, "_malloc_trim", trim)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    monkeypatch.setattr(heap, "limit_arenas_for_batch", lambda settings=None: calls.append("cap"))
    with patch("bibr.local.pipeline.LocalPipeline", _ExportOnly):
        yield calls


def test_a_one_shot_chew_trims_after_the_paper_and_after_the_close(heap_calls):
    bibr.chew("paper.pdf")

    # No arena cap: it would hold for the caller's whole program.
    assert heap_calls == ["trim", "trim"]


def test_a_warm_chewer_trims_after_each_paper_and_once_for_a_chunk(heap_calls):
    with bibr.Chewer() as chewer:
        chewer.chew("a.pdf")
        chewer.chew("b.pdf")
        assert heap_calls == ["trim", "trim"]

        chewer.chew(["a.pdf", "b.pdf"])
        assert heap_calls[2:] == ["cap", "trim"]

    assert heap_calls[4:] == ["trim"]


def test_a_trim_that_cannot_be_scheduled_keeps_the_batch_results(monkeypatch):
    from bibr.api import _process_batch
    from bibr.utils import heap

    class _NoThread:
        def submit(self, *args, **kwargs):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(heap, "_trim_executor", lambda: _NoThread())
    monkeypatch.setattr(heap, "_malloc_trim", lambda pad: 1)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    results = asyncio.run(
        _process_batch(_ScriptedPipeline(), [Path(f"p{i}.pdf") for i in range(6)], batch_size=4)
    )
    assert len(results) == 6
    assert not any(isinstance(r, bibr.ChewFailure) for r in results)

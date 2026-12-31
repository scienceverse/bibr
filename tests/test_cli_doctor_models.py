"""``bibr doctor`` on the model settings: what an update leaves behind, and what is on the disk."""

from __future__ import annotations

from pathlib import Path

import pytest

from bibr.local.cli import doctor
from bibr.utils import model_overrides

_MODEL_ENV = (
    "WTPSPLIT_MODEL",
    "LAYOUT_ONNX_MODEL_ID",
    "OCR_FORMULA_SPECIALIST_MODEL_ID",
    "OCR_TABLE_SPECIALIST_MODEL_ID",
    *(spec.env for spec in model_overrides.MODEL_SETTINGS),
)


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    """Write a settings file as the only source of model settings; returns the writer."""
    for name in _MODEL_ENV:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "bibr.env"
    monkeypatch.setenv("BIBR_ENV_FILE", str(path))
    path.write_text("", encoding="utf-8")

    def write(text: str) -> Path:
        path.write_text(text, encoding="utf-8")
        return path

    return write


def _said() -> tuple[list[str], list[tuple[str, str]]]:
    """The ``ok`` lines and the ``(warning, hint)`` pairs of the model settings check."""
    fine: list[str] = []
    warned: list[tuple[str, str]] = []
    doctor._check_model_settings(fine.append, lambda msg, hint="": warned.append((msg, hint)))
    return fine, warned


def test_an_old_default_in_the_settings_file_is_a_warning(settings_file):
    """``bibr setup`` wrote the sentence model down, so every update since kept the old one."""
    path = settings_file("WTPSPLIT_MODEL=sat-6l-sm\nREF_PARSE_STRATEGY=ner\n")

    fine, warned = _said()

    ((message, hint),) = warned
    assert message == "WTPSPLIT_MODEL=sat-6l-sm is the model of an earlier bibr"
    assert "scienceverse/bibr-sat-6l-sm-v31" in hint
    assert str(path) in hint
    assert "Remove the line" in hint
    assert fine == []


def test_an_old_default_in_the_environment_says_where_it_is(settings_file, monkeypatch):
    monkeypatch.setenv("NER_PARSER_CKPT", "scienceverse/bibr-parser-v7-mmbert-small")

    _fine, warned = _said()

    ((message, hint),) = warned
    assert message.startswith("NER_PARSER_CKPT=scienceverse/bibr-parser-v7-mmbert-small")
    assert "environment" in hint
    assert ".env" not in hint


def test_a_model_of_the_users_own_is_named_and_is_no_warning(settings_file):
    settings_file("NER_PARSER_CKPT=lab/our-parser\n")

    fine, warned = _said()

    assert warned == []
    assert fine == ["Models: bibr's own, except NER_PARSER_CKPT=lab/our-parser"]


def test_a_model_that_is_switched_off_is_named(settings_file):
    settings_file("ML_FRONT_ROLE_MODEL_ID=\n")

    fine, warned = _said()

    assert warned == []
    assert fine == ["Models: bibr's own, except ML_FRONT_ROLE_MODEL_ID (off)"]


@pytest.mark.parametrize("text", ["", "WTPSPLIT_MODEL=scienceverse/bibr-sat-6l-sm-v31\n"])
def test_bibrs_own_models_are_one_line(settings_file, text):
    settings_file(text)

    assert _said() == (["Models: bibr's own"], [])


def test_no_former_default_is_a_default_today():
    from bibr.config_introspect import iter_setting_docs

    defaults = {doc.env_name: doc.default_repr.strip('"') for doc in iter_setting_docs()}

    for env, names in model_overrides.FORMER_DEFAULTS.items():
        assert names, env
        assert env in defaults
        assert defaults[env] not in names


def test_doctor_counts_the_models_that_are_here(monkeypatch):
    rows = [("a", "org/a", "cached (revision 1234)"), ("b", "org/b", "will download (~90 MB)")]
    monkeypatch.setattr("bibr.local.cli.models.setup_rows", lambda: rows)
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: False)
    fine: list[str] = []
    warned: list[tuple[str, str]] = []

    doctor._check_models_here(fine.append, lambda msg, hint="": warned.append((msg, hint)))

    assert warned == []
    assert fine == [
        "1 of 2 models is not on this computer yet; bibr fetches it when a paper first needs it "
        "(bibr models lists them)"
    ]


def test_doctor_warns_of_missing_models_offline(monkeypatch):
    rows = [("a", "org/a", "will download (~20 MB)"), ("b", "org/b", "will download (~90 MB)")]
    monkeypatch.setattr("bibr.local.cli.models.setup_rows", lambda: rows)
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)
    warned: list[tuple[str, str]] = []

    doctor._check_models_here(lambda msg: None, lambda msg, hint="": warned.append((msg, hint)))

    ((message, hint),) = warned
    assert message == "2 of 2 models are not on this computer, and HF_HUB_OFFLINE is set"
    assert hint == "Turn it off once and run: bibr models download"


def test_a_model_list_that_cannot_be_read_fails_no_check(monkeypatch):
    def broken():
        raise RuntimeError("cache exploded")

    monkeypatch.setattr("bibr.local.cli.models.setup_rows", broken)
    said: list[str] = []

    doctor._check_models_here(said.append, lambda msg, hint="": said.append(msg))

    assert said == []


def _notes_before_a_run(monkeypatch, **changed) -> list[str]:
    """What ``bibr chew`` and ``bibr batch`` say about the model settings before the first paper."""
    from types import SimpleNamespace

    from bibr.config import snapshot_settings
    from bibr.local.cli.run_config import _preflight_model_overrides

    settings = snapshot_settings()
    for name, value in changed.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr("bibr.config.Settings", settings)
    monkeypatch.setattr(model_overrides, "load_model_override", lambda *a, **k: object())
    config = SimpleNamespace(mode="standard", no_llm=False, refs=None, ref_seg=None)
    notes: list[str] = []
    assert _preflight_model_overrides(config, warn=notes.append) is None
    return notes


def test_a_run_says_that_it_uses_a_model_of_an_earlier_bibr(monkeypatch):
    """An update changes nothing for someone whose settings file names the old model."""
    (note,) = _notes_before_a_run(monkeypatch, WTPSPLIT_MODEL="sat-6l-sm")

    assert note == (
        "WTPSPLIT_MODEL=sat-6l-sm is the model of an earlier bibr. "
        "bibr doctor says where it is set."
    )


def test_a_run_with_bibrs_own_models_says_nothing(monkeypatch):
    assert _notes_before_a_run(monkeypatch) == []
    assert _notes_before_a_run(monkeypatch, NER_PARSER_CKPT="lab/our-parser") == []


def test_outdated_models_reads_the_settings_of_every_section():
    from bibr.config import snapshot_settings

    settings = snapshot_settings()
    settings.ocr.table_specialist_model_id = (
        "Xenova/table-transformer-structure-recognition-v1.1-all"
    )
    settings.ml.front_role_model_id = "scienceverse/bibr-front-role-v1"

    assert model_overrides.outdated_models(settings) == [
        (
            "OCR_TABLE_SPECIALIST_MODEL_ID",
            "Xenova/table-transformer-structure-recognition-v1.1-all",
        ),
        ("ML_FRONT_ROLE_MODEL_ID", "scienceverse/bibr-front-role-v1"),
    ]

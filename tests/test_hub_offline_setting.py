"""``HF_HUB_OFFLINE`` works from a settings file, not only from the shell."""

from __future__ import annotations

import argparse
import os

import pytest
from huggingface_hub import constants
from rich.console import Console

from bibr import config_cli
from bibr.config import _SettingsProxy, validate_env_overrides
from bibr.utils.hf_cache import hub_offline


@pytest.fixture()
def online(monkeypatch):
    """A process that started without the variable, put back afterwards."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)


def _settings_file(tmp_path, monkeypatch, text: str):
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    monkeypatch.setenv("BIBR_ENV_FILE", str(env_file))
    return env_file


def test_a_settings_file_turns_offline_mode_on(online, tmp_path, monkeypatch):
    _settings_file(tmp_path, monkeypatch, "HF_HUB_OFFLINE=1\n")

    settings = _SettingsProxy()

    assert settings.HF_HUB_OFFLINE is True
    # The Hub library read the environment when it was imported, before bibr's settings.
    assert hub_offline()
    # The servers that bibr starts inherit the environment.
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_without_the_setting_the_environment_stays_as_it_is(online, tmp_path, monkeypatch):
    _settings_file(tmp_path, monkeypatch, "CROSSREF_ENRICH=false\n")

    settings = _SettingsProxy()

    assert settings.HF_HUB_OFFLINE is False
    assert not hub_offline()
    assert "HF_HUB_OFFLINE" not in os.environ


def test_the_shell_wins_over_the_settings_file(online, tmp_path, monkeypatch):
    _settings_file(tmp_path, monkeypatch, "HF_HUB_OFFLINE=1\n")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    assert _SettingsProxy().HF_HUB_OFFLINE is False
    assert not hub_offline()


def test_checking_a_value_does_not_switch_this_process_offline(online):
    assert validate_env_overrides({"HF_HUB_OFFLINE": "1"}).HF_HUB_OFFLINE is True

    assert not hub_offline()
    assert "HF_HUB_OFFLINE" not in os.environ


def test_config_set_knows_it(online, tmp_path, monkeypatch):
    env_file = _settings_file(tmp_path, monkeypatch, "")

    args = argparse.Namespace(key="HF_HUB_OFFLINE", value="true")

    assert config_cli._cmd_set(args, Console(quiet=True)) == 0
    assert "HF_HUB_OFFLINE" in env_file.read_text(encoding="utf-8")

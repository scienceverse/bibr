"""A model missing from the cache under HF_HUB_OFFLINE is reported as that, not as a download."""

from __future__ import annotations

import logging

import pytest

from bibr.local.cli.dry_run import format_download_notice
from bibr.ocr import formula_mfr, table_tsr
from bibr.utils import ml_runtime

_PENDING = [("paper classifier", "scienceverse/bibr-paper-classifier", "~90 MB")]


def test_the_first_run_notice_does_not_promise_a_download_offline(monkeypatch):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)

    lines = format_download_notice(_PENDING)

    assert "downloading" not in lines[0]
    assert "HF_HUB_OFFLINE" in lines[0]
    assert "scienceverse/bibr-paper-classifier" in lines[1]


def test_the_first_run_notice_online_is_unchanged(monkeypatch):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: False)

    assert "First run: downloading" in format_download_notice(_PENDING)[0]


def _missing(*_args, **_kwargs):
    raise FileNotFoundError("onnx/model.onnx is not in the cache")


def test_a_bundle_missing_from_the_cache_offline_is_a_warning(monkeypatch, caplog):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)
    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", _missing)

    with caplog.at_level(logging.INFO, logger=ml_runtime.__name__):
        found = ml_runtime.find_onnx_bundle("org/model", "abc123", label="paper classifier")

    assert found is None
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "org/model@abc123" in record.getMessage()
    assert "HF_HUB_OFFLINE" in record.getMessage()
    assert record.getMessage().endswith("Turn it off once and run: bibr models download")


def test_a_bundle_that_is_not_published_stays_an_info_line_online(monkeypatch, caplog):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: False)
    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", _missing)

    with caplog.at_level(logging.INFO, logger=ml_runtime.__name__):
        assert ml_runtime.find_onnx_bundle("org/model", "abc123") is None

    (record,) = caplog.records
    assert record.levelno == logging.INFO


_SPECIALISTS = [
    pytest.param(table_tsr.resolve_table_model_file, "OCR_TABLE_SPECIALIST_MODEL_ID", id="table"),
    pytest.param(
        formula_mfr.resolve_mfr_model_files, "OCR_FORMULA_SPECIALIST_MODEL_ID", id="formula"
    ),
]


@pytest.mark.parametrize(("resolve", "setting"), _SPECIALISTS)
def test_a_specialist_that_is_not_bibrs_own_is_reported_with_its_setting(
    monkeypatch, caplog, resolve, setting
):
    """The old table model of 0.9.6 has no such revision; the message named only the model."""
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: False)
    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", _missing)

    assert resolve("lab/another-model", "abc123") is None
    assert resolve() is None

    theirs, own = [record.getMessage() for record in caplog.records]
    assert f"lab/another-model@abc123, set by {setting}" in theirs
    assert setting not in own


@pytest.mark.parametrize(("resolve", "setting"), _SPECIALISTS)
def test_a_specialist_missing_offline_names_the_command(monkeypatch, caplog, resolve, setting):
    monkeypatch.setattr("bibr.utils.hf_cache.hub_offline", lambda: True)
    monkeypatch.setattr("bibr.utils.hf_cache.hf_download_or_cached", _missing)

    assert resolve() is None

    (record,) = caplog.records
    assert "HF_HUB_OFFLINE is set" in record.getMessage()
    assert record.getMessage().endswith("Turn it off once and run: bibr models download")

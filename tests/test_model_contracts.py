"""Unit tests for model contract verification (scripts/check_model_contracts.py)."""

from __future__ import annotations

from pathlib import Path

from bibr.config import GlobalSettings
from bibr.front_tagger.contract import BIO_TAGS, CONTRACT_VERSION, FEATURE_KEYS
from scripts.check_model_contracts import (
    MIN_FRONT_TAGGER_MAX_LENGTH,
    validate_front_tagger_manifest,
    validate_static_pins,
)


def _valid_front_tagger_manifest() -> dict:
    return {
        "schema_version": 1,
        "contract_version": CONTRACT_VERSION,
        "model_version": "bibr-front-tagger-test",
        "license": "mit",
        "max_length": MIN_FRONT_TAGGER_MAX_LENGTH,
        "bio_tags": list(BIO_TAGS),
        "feature_keys": list(FEATURE_KEYS),
    }


def test_static_model_pins_and_docs_pass(monkeypatch):
    for var in (
        "ML_SECTION_CLASSIFIER_MODEL_ID",
        "ML_SECTION_CLASSIFIER_REVISION",
        "ML_PAPER_CLASSIFIER_MODEL_ID",
        "ML_PAPER_CLASSIFIER_REVISION",
        "LAYOUT_MODEL_ID",
        "LAYOUT_MODEL_REVISION",
        "LAYOUT_ONNX_MODEL_ID",
        "LAYOUT_ONNX_REVISION",
        "OCR_PADDLE_REVISION",
        "NER_PARSER_CKPT",
        "NER_PARSER_REVISION",
        "NER_SEG_REVISION",
        "REF_GEOM_SEG_REVISION",
        "REF_GEOM_TAGGER_MODEL_ID",
        "REF_GEOM_TAGGER_REVISION",
        "REF_TEXT_SEG_MODEL_ID",
        "REF_TEXT_SEG_REVISION",
        "ML_FRONT_ROLE_MODEL_ID",
        "ML_FRONT_ROLE_REVISION",
        "ML_FRONT_TAGGER_MODEL_ID",
        "ML_FRONT_TAGGER_REVISION",
        "ML_STATEMENT_TAGGER_MODEL_ID",
        "ML_STATEMENT_TAGGER_REVISION",
        "OCR_FORMULA_SPECIALIST_MODEL_ID",
        "OCR_FORMULA_SPECIALIST_REVISION",
        "OCR_TABLE_SPECIALIST_MODEL_ID",
        "OCR_TABLE_SPECIALIST_REVISION",
    ):
        monkeypatch.delenv(var, raising=False)
    settings = GlobalSettings(_env_file=None)
    assert validate_static_pins(settings, repo_root=Path(".")) == []


def test_valid_front_tagger_manifest_passes():
    assert validate_front_tagger_manifest(_valid_front_tagger_manifest()) == []


def test_front_tagger_manifest_rejects_shrunk_max_length():
    """Guard against re-introducing the #325 max_length=1024 abstract truncation bug."""
    bad = _valid_front_tagger_manifest()
    bad["max_length"] = 1024
    errors = validate_front_tagger_manifest(bad)
    assert any("max_length=1024" in e for e in errors)


def test_front_tagger_manifest_rejects_missing_metadata_and_contract_drift():
    bad = _valid_front_tagger_manifest()
    bad["contract_version"] = CONTRACT_VERSION - 1
    bad["bio_tags"] = bad["bio_tags"][:-1]
    bad["feature_keys"] = bad["feature_keys"][:-1]
    bad.pop("license")
    errors = validate_front_tagger_manifest(bad)
    assert any("contract_version" in e for e in errors)
    assert any("bio_tags" in e for e in errors)
    assert any("feature_keys" in e for e in errors)
    assert any("license" in e for e in errors)

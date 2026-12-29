"""Unit tests for model contract verification (scripts/check_model_contracts.py)."""

from __future__ import annotations

from pathlib import Path

from bibr.config import GlobalSettings
from bibr.extract.front_role_features import PROD_FEATURE_KEYS as FRONT_ROLE_FEATURE_KEYS
from bibr.extract.geom_tagger import FEATURE_KEYS as GEOM_TAGGER_FEATURE_KEYS
from bibr.extract.text_segmenter import TAGS as TEXT_SEG_TAGS
from bibr.front_tagger.contract import BIO_TAGS, CONTRACT_VERSION, FEATURE_KEYS
from bibr.layout_onnx import PP_DOCLAYOUT_V4
from bibr.ner.tags import BIO_TAGS as NER_BIO_TAGS
from bibr.structure.paper_classifier import ALL_OECD_L2_LABELS, OECD_L1_LABELS, PAPER_TYPE_LABELS
from bibr.structure.paper_classifier_common import INPUT_TEMPLATE_V2
from scripts.check_model_contracts import (
    MIN_FRONT_TAGGER_MAX_LENGTH,
    parse_sha256sums,
    shipped_model_specs,
    validate_front_tagger_manifest,
    validate_gbm_manifest,
    validate_geom_tagger_manifest,
    validate_layout_manifest,
    validate_ner_parser_manifest,
    validate_paper_classifier_manifest,
    validate_sat_segmenter_config,
    validate_section_classifier_manifest,
    validate_statement_tagger_manifest,
    validate_static_pins,
    validate_text_segmenter_manifest,
    verify_checksum_map,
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


def test_shipped_model_specs_covers_all_12_onnx_gbm_models_plus_sat():
    settings = GlobalSettings(_env_file=None)
    names = [spec.name for spec in shipped_model_specs(settings)]
    assert set(names) == {
        "layout",
        "section_classifier",
        "paper_classifier",
        "front_role",
        "front_tagger",
        "statement_tagger",
        "ref_geom_seg",
        "ref_geom_tagger",
        "ref_text_seg",
        "ner_parser",
        "formula_specialist",
        "table_specialist",
        "sat_segmenter",
    }
    assert len(names) == 13


def test_layout_section_paper_statement_ner_manifest_validators():
    layout_ok = {
        "schema_version": 1,
        "model": "layout",
        "architecture": PP_DOCLAYOUT_V4,
        "num_labels": 2,
        "id2label": {"0": "text", "1": "doc_title"},
        "num_queries": 300,
        "preprocessing": {"size": {"height": 800, "width": 800}},
        "outputs": [
            {"name": "logits", "shape": ["batch", 300, 2]},
            {"name": "pred_boxes", "shape": ["batch", 300, 10]},
            {"name": "relative_order_logits", "shape": ["batch", 300, 300]},
            {"name": "successor_order_logits", "shape": ["batch", 300, 300]},
        ],
    }
    assert validate_layout_manifest(layout_ok) == []
    assert validate_layout_manifest({**layout_ok, "num_labels": 99})

    sec_ok = {
        "schema_version": 1,
        "model": "section_classifier",
        "max_length": 256,
        "template_version": 3,
        "label_classes": ["intro", "method", "results"],
        "outputs": [{"name": "type_logits", "shape": ["batch", 3]}],
    }
    assert validate_section_classifier_manifest(sec_ok) == []
    assert validate_section_classifier_manifest({**sec_ok, "label_classes": ["not_a_section"]})

    paper_ok = {
        "schema_version": 1,
        "model": "paper_classifier",
        "max_length": 512,
        "input_template": INPUT_TEMPLATE_V2,
        "l1_classes": list(OECD_L1_LABELS),
        "l2_classes": list(ALL_OECD_L2_LABELS),
        "paper_type_classes": list(PAPER_TYPE_LABELS),
        "oecd_l1_temperature": 0.9,
        "oecd_l2_temperature": 1.1,
        "paper_type_temperature": 0.85,
        "outputs": [
            {"name": "l1_logits", "shape": ["batch", len(OECD_L1_LABELS)]},
            {"name": "l2_logits", "shape": ["batch", len(ALL_OECD_L2_LABELS)]},
            {"name": "paper_type_logits", "shape": ["batch", len(PAPER_TYPE_LABELS)]},
        ],
    }
    assert validate_paper_classifier_manifest(paper_ok) == []
    assert validate_paper_classifier_manifest({**paper_ok, "input_template": "unknown_v99"})
    assert validate_paper_classifier_manifest({**paper_ok, "oecd_l1_temperature": 0.0})

    stmt_ok = {
        "schema_version": 1,
        "model": "statement_tagger",
        "labels": ["coi", "funding"],
        "thresholds": {"coi": 0.5, "funding": 0.6},
        "input": {"rule": "pair:previous_block", "max_length": 256},
        "outputs": [{"name": "probs", "shape": ["batch", 2]}],
    }
    assert validate_statement_tagger_manifest(stmt_ok) == []
    assert validate_statement_tagger_manifest(
        {**stmt_ok, "thresholds": {"coi": 1.5, "funding": 0.6}}
    )

    n_ner = len(NER_BIO_TAGS)
    ner_ok = {
        "schema_version": 1,
        "model": "ner_parser",
        "max_length": 256,
        "bio_tags": list(NER_BIO_TAGS),
        "crf": {
            "start_transitions": [0.0] * n_ner,
            "end_transitions": [0.0] * n_ner,
            "transitions": [[0.0] * n_ner for _ in range(n_ner)],
        },
        "outputs": [{"name": "emissions", "shape": ["batch", "sequence", n_ner]}],
    }
    assert validate_ner_parser_manifest(ner_ok) == []
    assert validate_ner_parser_manifest({**ner_ok, "bio_tags": list(NER_BIO_TAGS)[:-1]})


def test_gbm_geom_tagger_text_seg_sat_and_checksum_validators(tmp_path: Path):
    import hashlib

    gbm_ok = {
        "format": "bibr-gbm/1",
        "n_iterations": 100,
        "classes": [0, 1],
        "arrays": {"file": "model.npz", "sha256": "a" * 64},
        "bundle": {"feature_keys": list(FRONT_ROLE_FEATURE_KEYS)},
    }
    assert (
        validate_gbm_manifest(
            gbm_ok, label="front_role", expected_feature_keys=set(FRONT_ROLE_FEATURE_KEYS)
        )
        == []
    )
    assert validate_gbm_manifest(
        {**gbm_ok, "arrays": {"file": "model.npz", "sha256": "short"}},
        label="front_role",
        expected_feature_keys=set(FRONT_ROLE_FEATURE_KEYS),
    )

    tagger_ok = {
        "input": "features",
        "feature_keys": list(GEOM_TAGGER_FEATURE_KEYS),
        "input_shape": ["lines", len(GEOM_TAGGER_FEATURE_KEYS)],
    }
    gate_ok = {"temperature": 1.1, "threshold": 0.5}
    assert validate_geom_tagger_manifest(tagger_ok, gate_ok) == []
    assert validate_geom_tagger_manifest(tagger_ok, {"temperature": -1.0, "threshold": 0.5})

    seg_ok = {"tags": list(TEXT_SEG_TAGS), "window": 1024, "stride": 768}
    model_ok = {"labels": {"tags": list(TEXT_SEG_TAGS)}}
    assert validate_text_segmenter_manifest(seg_ok, model_ok) == []
    assert validate_text_segmenter_manifest({**seg_ok, "stride": 2048}, model_ok)

    sat_ok = {
        "architectures": ["SubwordXLMForTokenClassification"],
        "hidden_size": 768,
        "id2label": {"0": "L0"},
    }
    assert validate_sat_segmenter_config(sat_ok) == []
    assert validate_sat_segmenter_config({"architectures": [], "hidden_size": 0, "id2label": {}})

    # Checksum verification catches corruption and size mismatch.
    sample = tmp_path / "weights.bin"
    payload = b"deterministic-model-bytes"
    sample.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    parsed = parse_sha256sums(f"{digest}  weights.bin\n")
    assert parsed == {"weights.bin": digest}
    assert (
        verify_checksum_map(tmp_path, parsed, label="test", sizes={"weights.bin": len(payload)})
        == []
    )
    tampered = verify_checksum_map(tmp_path, {"weights.bin": "0" * 64}, label="test")
    assert any("sha256 mismatch" in err for err in tampered)
    wrong_size = verify_checksum_map(tmp_path, parsed, label="test", sizes={"weights.bin": 999})
    assert any("size mismatch" in err for err in wrong_size)

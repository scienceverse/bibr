"""Prediction summaries across current and earlier bibr exports."""

import json

from bibr.api import Result
from bibr.export.json_export import export_paper_to_json
from bibr.export.models import PaperExport
from bibr.field_states import FieldScope
from evaluation.evaluate import predictions_tree_sha256, summarize_prediction_provenance
from tests.export.conftest import _demo_paper


def _current_export():
    paper = _demo_paper(with_refs=True)
    paper.extraction["producer"]["build_sha"] = "abc123"
    paper.extraction["settings"]["mode"] = "xl"
    paper.extraction.update(
        ocr={"backend": "text-layer"},
        llm={"provider": "openai", "model": "core-model"},
    )
    paper.field_scope = FieldScope()
    payload = export_paper_to_json(paper)
    PaperExport.model_validate(payload)
    return payload


def test_current_export_counts_each_engine_and_each_field_once_per_scored_file(tmp_path):
    payload = _current_export()
    for stem in ("one", "two", "excluded"):
        Result(payload).save(tmp_path / f"{stem}.json")

    summary = summarize_prediction_provenance(tmp_path, ids={"one", "two"})
    assert summary["papers_inspected"] == 2
    assert summary["producers"] == {"bibr:0.0.0-test:abc123": 2}
    assert summary["modes"] == {"xl": 2}
    assert summary["ocr_backends"] == {"text-layer": 2}
    assert summary["llm_models"] == {"core-model": 2}
    assert summary["field_states"]["title"] == {"extracted": 2}
    assert summary["field_states"] == {
        name: {record["state"]: 2} for name, record in payload["extraction"]["fields"].items()
    }
    assert not summary["mixed_run"]


def test_current_and_legacy_exports_can_share_a_directory(tmp_path):
    Result(_current_export()).save(tmp_path / "current.json")
    legacy = {
        "schema_version": "12.6",
        "extraction": {
            "producer": {"name": "bibr", "version": "0.8", "commit": "old"},
            "settings": {"mode": "standard", "ocr_backend": "paddle", "llm_model": "old-model"},
            "fields": {"title": {"status": "failed"}, "author": "absent"},
        },
    }
    (tmp_path / "legacy.json").write_text(json.dumps(legacy))

    summary = summarize_prediction_provenance(tmp_path)
    assert summary["mixed_run"]
    assert summary["producers"] == {"bibr:0.0.0-test:abc123": 1, "bibr:0.8:old": 1}
    assert summary["modes"] == {"xl": 1, "standard": 1}
    assert summary["ocr_backends"] == {"text-layer": 1, "paddle": 1}
    assert summary["llm_models"] == {"core-model": 1, "old-model": 1}
    assert summary["field_states"]["title"] == {"extracted": 1, "failed": 1}
    assert summary["field_states"]["author"] == {"extracted": 1, "absent": 1}


def test_current_engine_and_field_records_take_priority_over_legacy_settings(tmp_path):
    ext = {
        "producer": {"name": "tool", "version": "1", "build_sha": "current", "commit": "old"},
        "ocr": {"backend": "text-layer"},
        "llm": {"model": "core-model"},
        "settings": {"ocr_backend": "unused", "llm_model": "unused"},
        "fields": {"doi": {"state": "abstained", "status": "absent"}},
    }
    (tmp_path / "both.json").write_text(json.dumps({"extraction": ext}))
    # Native parsing and runs with no LLM can explicitly record null engines.
    ext.update(ocr=None, llm=None, fields=None)
    (tmp_path / "native.json").write_text(json.dumps({"extraction": ext}))

    summary = summarize_prediction_provenance(tmp_path)
    assert summary["producers"] == {"tool:1:current": 2}
    assert summary["ocr_backends"] == {"text-layer": 1}
    assert summary["llm_models"] == {"core-model": 1}
    assert summary["field_states"] == {"doi": {"abstained": 1}}


def test_sparse_or_malformed_optional_blocks_leave_other_evidence_intact(tmp_path):
    records = [
        {"validation": {"issues": [{"message": "an uncoded issue"}]}},
        {"ocr": {"backend": "paddle"}, "warnings": [{"code": "OCR_PAGE_FAILED"}]},
        {"llm": {"model": "core-model"}, "settings": [], "fields": "invalid"},
        {
            "ocr": [],
            "llm": {"model": ["invalid"]},
            "fields": {"title": {"state": "failed"}, "doi": {"status": 1}, "author": " "},
            "settings": {"mode": True},
            "warnings": 1,
            "validation": {"issues": True},
        },
    ]
    for i, record in enumerate(records):
        (tmp_path / f"{i}.json").write_text(json.dumps({"extraction": record}))

    summary = summarize_prediction_provenance(tmp_path)
    assert summary["papers_inspected"] == len(records)
    assert summary["modes"] == {}
    assert summary["ocr_backends"] == {"paddle": 1}
    assert summary["llm_models"] == {"core-model": 1}
    assert summary["field_states"] == {"title": {"failed": 1}}
    assert summary["warnings_by_code"] == {"OCR_PAGE_FAILED": 1}
    assert summary["validation_issues_by_code"] == {}
    assert summary["papers_with_val_warnings"] == 1
    assert summary["val_warning_rate"] == 0.25


def test_chew_sidecars_are_excluded_from_counts_and_prediction_digest(tmp_path):
    result = Result(_current_export())
    result.save(tmp_path / "paper.json")
    # A paper with .core in its name can be a standalone batch prediction.
    result.save(tmp_path / "other.core.json")
    expected = predictions_tree_sha256(tmp_path)
    result.save(tmp_path / "paper.core.json")
    for suffix in ("receipt", "enrichment"):
        (tmp_path / f"paper.json.{suffix}.json").write_text("{}")

    summary = summarize_prediction_provenance(tmp_path)
    assert summary["papers_inspected"] == 2
    assert summary["ocr_backends"] == {"text-layer": 2}
    assert predictions_tree_sha256(tmp_path) == expected

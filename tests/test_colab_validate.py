"""Unit tests for scripts/colab_validate.py orchestration helpers."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from bibr.export.json_export import export_paper_to_json
from tests.export.conftest import _demo_paper

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "colab_validate.py"
_SPEC = importlib.util.spec_from_file_location("colab_validate", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
colab_validate = importlib.util.module_from_spec(_SPEC)
sys.modules["colab_validate"] = colab_validate
_SPEC.loader.exec_module(colab_validate)


def test_parse_gpu_preferences_normalizes_and_rejects_empty():
    assert colab_validate.parse_gpu_preferences("l4, t4 , a100") == ["L4", "T4", "A100"]
    with pytest.raises(ValueError, match="At least one GPU"):
        colab_validate.parse_gpu_preferences(" , ")


def test_shard_items_round_robin_and_caps_at_len():
    items = [f"p{i}" for i in range(5)]
    assert colab_validate.shard_items(items, 2) == [["p0", "p2", "p4"], ["p1", "p3"]]
    assert colab_validate.shard_items(items, 10) == [["p0"], ["p1"], ["p2"], ["p3"], ["p4"]]
    assert colab_validate.shard_items([], 3) == []
    with pytest.raises(ValueError, match="num_shards"):
        colab_validate.shard_items(items, 0)


def test_collect_local_pdfs_deduplicates_and_respects_limit(tmp_path: Path):
    p1 = tmp_path / "a.pdf"
    p2 = tmp_path / "b.pdf"
    p3 = tmp_path / "c.pdf"
    for p in (p1, p2, p3):
        p.write_bytes(b"%PDF-1.4\n")
    manifest = tmp_path / "list.txt"
    manifest.write_text(f"# comment\n{p2}\n{p3}\n", encoding="utf-8")

    found = colab_validate.collect_local_pdfs(pdf_dir=tmp_path, manifest=manifest)
    assert found == [p1.resolve(), p2.resolve(), p3.resolve()]
    assert colab_validate.collect_local_pdfs(pdf_dir=tmp_path, limit=2) == [
        p1.resolve(),
        p2.resolve(),
    ]


def test_parse_url_manifest_supports_tsv_csv_and_plain_urls(tmp_path: Path):
    m = tmp_path / "urls.txt"
    m.write_text(
        "# header comment\n"
        "paper_1\thttps://example.org/a.pdf\n"
        "paper_2,https://example.org/b.pdf\n"
        "https://example.org/c.pdf?download=1\n"
        "not_a_url\n",
        encoding="utf-8",
    )
    entries = colab_validate.parse_url_manifest(m)
    assert entries == [
        ("paper_1", "https://example.org/a.pdf"),
        ("paper_2", "https://example.org/b.pdf"),
        ("c", "https://example.org/c.pdf?download=1"),
    ]


def test_make_tar_chunks_splits_large_inputs(tmp_path: Path):
    files = []
    for i in range(4):
        p = tmp_path / f"f{i}.pdf"
        p.write_bytes(b"%PDF-1.4" + b"x" * 2048)
        files.append(p)
    chunks = colab_validate.make_tar_chunks(files, max_chunk_bytes=5000)
    assert len(chunks) >= 2
    names = []
    for raw in chunks:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tar:
            names.extend(tar.getnames())
    assert sorted(names) == ["f0.pdf", "f1.pdf", "f2.pdf", "f3.pdf"]


def test_build_bootstrap_and_extract_scripts_contain_required_guards():
    boot = colab_validate.build_bootstrap_script(
        repo_url="https://github.com/scienceverse/bibr.git",
        git_ref="main",
        work_dir="/content/bibr-work",
        patch_bundle={"diff_b64": "", "new_files": {}},
    )
    assert "onnxruntime-gpu" in boot
    assert "CUDAExecutionProvider" in boot
    assert "BOOTSTRAP_OK" in boot
    assert "INSTALL_NATIVE = False" in boot
    compile(boot, "<remote bootstrap>", "exec")

    boot_native = colab_validate.build_bootstrap_script(
        repo_url="https://github.com/scienceverse/bibr.git",
        git_ref="main",
        work_dir="/content/bibr-work",
        patch_bundle={"diff_b64": "", "new_files": {}},
        install_native=True,
    )
    assert "INSTALL_NATIVE = True" in boot_native
    assert "build-constraints.txt" in boot_native
    assert "NATIVE_STATUS=" in boot_native
    compile(boot_native, "<remote bootstrap native>", "exec")

    ext = colab_validate.build_remote_extract_script(
        work_dir="/content/bibr-work",
        run_dir="/content/bibr-work/runs/val120",
        mode="pdf",
        workers=2,
        concurrency=6,
        gzip_out=False,
        force_reextract=True,
        extra_env={"ML_FRONT_TAGGER_MODEL_ID": "/content/ft-v3"},
    )
    assert '"CROSSREF_ENRICH": "false"' in ext
    assert '"OCR_MODE"' not in ext
    assert '"EXTRACT_MODE"' not in ext
    assert '"--standard", "--ocr", "text-layer"' in ext
    assert "/papers/extract?" not in ext
    compile(ext, "<remote extract>", "exec")
    assert "/content/bibr-work/runs/val120" in ext
    assert "ML_FRONT_TAGGER_MODEL_ID" in ext
    assert "[EXTRACT_DONE]" in ext


def test_split_bytes_and_helpers():
    parts = colab_validate.split_bytes(b"abcdefghij", max_part_bytes=4)
    assert parts == [b"abcd", b"efgh", b"ij"]
    assert b"".join(parts) == b"abcdefghij"
    assert colab_validate.sanitize_run_name("val120 / track a!") == "val120___track_a"
    assert colab_validate.parse_extra_env(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    with pytest.raises(ValueError, match="KEY=VAL"):
        colab_validate.parse_extra_env(["NO_EQUALS"])


def test_local_evaluation_rescores_only_predictions_from_outside_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = Path("run")
    gold = Path("gold")
    output.mkdir()
    gold.mkdir()
    payload = export_paper_to_json(_demo_paper(with_refs=True))
    for folder in (output, gold):
        (folder / "demo.json").write_text(json.dumps(payload))

    baseline = Path("baseline.json")
    score = output / "scores" / "core_v8.json"
    for previous in (None, baseline):
        assert (
            colab_validate.run_local_evaluation(
                output_dir=output,
                gold_dir=gold,
                baseline_score=previous,
                fail_on_regression=True,
            )
            == 0
        )
        result = json.loads(score.read_text())
        assert result["papers_evaluated"] == 1
        assert result["papers_unmatched"] == 0
        assert result["prediction_provenance"]["papers_inspected"] == 1
        if previous is None:
            baseline.write_bytes(score.read_bytes())
    assert (
        result["predictions_tree_sha256"]
        == json.loads(baseline.read_text())["predictions_tree_sha256"]
    )


def test_local_evaluation_wont_overwrite_baseline(tmp_path):
    baseline = tmp_path / "scores" / "core_v8.json"
    baseline.parent.mkdir()
    baseline.write_text("original")
    with pytest.raises(ValueError, match="overwrite the baseline"):
        colab_validate.run_local_evaluation(
            output_dir=tmp_path, gold_dir=tmp_path, baseline_score=baseline, fail_on_regression=True
        )
    assert baseline.read_text() == "original"


def test_validation_notebook_triage_and_scoring(tmp_path, monkeypatch):
    path = _SCRIPT_PATH.parents[1] / "notebooks" / "colab_large_scale_validation.ipynb"
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(path.read_text())["cells"]}
    (tmp_path / "logs").mkdir()
    output = tmp_path / "run"
    output.mkdir()
    issues = {
        "blocked": [{"code": "VAL_METADATA_MULTI_ITEM", "blocking": True}],
        "warning": [{"code": "VAL_METADATA_MULTI_ITEM", "blocking": False}],
        "other": [{"code": "VAL_OTHER", "blocking": True}],
        "none": [],
    }
    for stem in issues:
        (tmp_path / f"{stem}.pdf").write_bytes(b"synthetic upload")

    def fake_open(request, timeout):
        if isinstance(request, str):
            return MagicMock(**{"__enter__.return_value.status": 200})
        assert request.full_url == "http://127.0.0.1:8200/papers/extract"
        stem = next(name for name in issues if f'"{name}.pdf"'.encode() in request.data)
        extraction = {"validation": {"issues": issues[stem]}} if issues[stem] else {}
        return io.BytesIO(json.dumps({"extraction": extraction}).encode())

    import shutil

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"expected_ids_sha256": "cohort-sha"}), encoding="utf-8")

    def fake_sh(cmd, *, cwd=None):
        if "evaluation.evaluate" in cmd:
            Path(cmd[-1]).write_text(
                json.dumps({"expected_ids_sha256": "cohort-sha"}), encoding="utf-8"
            )

    sh = Mock(side_effect=fake_sh)
    namespace = {
        "Path": Path,
        "os": os,
        "shutil": shutil,
        "subprocess": Mock(),
        "BIBR": "bibr",
        "PY": sys.executable,
        "MODE": "drive_pdfs",
        "LOCAL_WORK": tmp_path,
        "RUN_OUT_DIR": output,
        "PDF_DIR_ON_DRIVE": tmp_path,
        "WORKERS": 1,
        "CONCURRENCY": 1,
        "LIMIT_PAPERS": 0,
        "GZIP_OUTPUT": False,
        "sh": sh,
        "SRC": tmp_path / "src",
        "GOLD_DIR_ON_DRIVE": tmp_path,
        "EXPECTED_IDS_ON_DRIVE": "",
        "SCORE_DIR": tmp_path / "scores",
        "BASELINE_SCORE_JSON": baseline,
    }
    for cell in ("extract-cell", "triage-cell", "evaluate-and-gate-cell"):
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(cells[cell], namespace)  # noqa: S102 - repository notebook with mocked HTTP and processes
    assert len(namespace["ok_rows"]) == len(issues)
    assert namespace["abstained"] == ["blocked"]
    evaluate, compare = sh.call_args_list
    args = evaluate.args[0]
    scored_results = (tmp_path / "scores" / "scored_results").resolve()
    assert args[1:5] == ["-m", "evaluation.evaluate", "--results-dir", str(scored_results)]
    assert compare.args[0][1:] == [
        "-m",
        "evaluation.compare_runs",
        str(baseline),
        args[-1],
        "--fail-on-regression",
    ]
    assert evaluate.kwargs["cwd"] == compare.kwargs["cwd"] == namespace["SRC"]

    namespace["BASELINE_SCORE_JSON"] = args[-1]
    with pytest.raises(ValueError, match="overwrite the baseline"):
        # nosemgrep: python.lang.security.audit.exec-detected.exec-detected
        exec(cells["evaluate-and-gate-cell"], namespace)  # noqa: S102 - mocked commands
    assert sh.call_count == 2

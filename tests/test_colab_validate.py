"""Unit tests for scripts/colab_validate.py orchestration helpers."""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
from pathlib import Path

import pytest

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
    assert '"OCR_MODE": "text-layer"' in ext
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

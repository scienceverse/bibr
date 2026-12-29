"""Tests for `bibr batch` output formats: default streaming Parquet, jsonl-zst, json, and CLI flags."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bibr.export.corpus import iter_jsonl_zst
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import iter_papers_from_tables, read_paper_from_tables
from bibr.local.cli import _build_parser
from bibr.local.cli.batch import _run_batch
from tests.export.conftest import _demo_paper


class _V13Result:
    ok = True

    def __init__(self, data: dict):
        self.data = data


class _V13StubChewMany:
    def __init__(self, *, title_prefix: str = "Run1"):
        self.calls: list[list[str]] = []
        self.title_prefix = title_prefix

    def __call__(self, paths, batch_size):
        self.calls.append([p.stem for p in paths])
        results = []
        for path in paths:
            paper = _demo_paper(with_refs=True)
            paper.metadata.title = f"{self.title_prefix} {path.stem}"
            payload = _export_paper_payload(paper)
            results.append(_V13Result(payload))
        return results

    def close(self):
        pass


@pytest.fixture
def pdf_corpus(tmp_path: Path) -> Path:
    papers = tmp_path / "papers"
    papers.mkdir()
    for name in ("p1", "p2", "p3"):
        (papers / f"{name}.pdf").write_bytes(b"%PDF-1.4\n" + name.encode())
    return papers


@pytest.fixture(autouse=True)
def _stub_batch_env(monkeypatch):
    monkeypatch.setattr("bibr.batch.runner.local_build_sha", lambda: "testsha")
    monkeypatch.setattr("bibr.local.cli.run_config._preflight_ocr_runtime", lambda config: None)


def test_batch_default_format_is_streaming_parquet_with_resume_and_force(
    pdf_corpus: Path, tmp_path: Path, monkeypatch
):
    stub1 = _V13StubChewMany(title_prefix="V1")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub1)
    out = tmp_path / "out"
    parser = _build_parser()

    # Default run (no --format): streams partitioned Parquet shards (shard size 2).
    args = parser.parse_args(
        ["batch", str(pdf_corpus), "--out", str(out), "--no-llm", "--shard-size", "2"]
    )
    assert _run_batch(args) == 0

    # No per-paper JSON files written (only run_info.json + outcomes.jsonl + tables/).
    assert [p.name for p in out.glob("*.json")] == ["run_info.json"]
    parts = sorted(p.name for p in (out / "tables" / "paper").glob("part-*.parquet"))
    assert parts == ["part-00001.parquet", "part-00002.parquet"]
    assert sorted(p["paper_id"] for p in iter_papers_from_tables(out / "tables")) == [
        "p1",
        "p2",
        "p3",
    ]
    assert read_paper_from_tables(out / "tables", "p1")["metadata"]["title"] == "V1 p1"

    # Add a 4th paper and resume -> writes part-00003.parquet, skips p1-p3.
    (pdf_corpus / "p4.pdf").write_bytes(b"%PDF-1.4\np4")
    stub2 = _V13StubChewMany(title_prefix="V2")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub2)
    args2 = parser.parse_args(["batch", str(pdf_corpus), "--out", str(out), "--no-llm"])
    assert _run_batch(args2) == 0
    assert stub2.calls == [["p4"]]
    parts = sorted(p.name for p in (out / "tables" / "paper").glob("part-*.parquet"))
    assert parts == ["part-00001.parquet", "part-00002.parquet", "part-00003.parquet"]
    assert read_paper_from_tables(out / "tables", "p4")["metadata"]["title"] == "V2 p4"

    # --force re-runs and newest shard wins on read.
    stub3 = _V13StubChewMany(title_prefix="V3")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub3)
    args3 = parser.parse_args(
        ["batch", str(pdf_corpus / "p1.pdf"), "--out", str(out), "--no-llm", "--force"]
    )
    assert _run_batch(args3) == 0
    assert read_paper_from_tables(out / "tables", "p1")["metadata"]["title"] == "V3 p1"


def test_shard_size_defaults_to_the_shared_constant(pdf_corpus: Path, tmp_path: Path, monkeypatch):
    sizes = []

    def record(options, *, console):
        sizes.append(options.shard_size)
        return 0

    monkeypatch.setattr("bibr.batch.runner.run_batch", record)
    # Another value than today's, so that a second copy of the default shows.
    monkeypatch.setattr("bibr.batch.DEFAULT_SHARD_SIZE", 123)
    monkeypatch.setattr("bibr.local.cli.parser.DEFAULT_SHARD_SIZE", 123)
    command = ["batch", str(pdf_corpus), "--out", str(tmp_path / "out"), "--no-llm"]
    for extra in ([], ["--shard-size", "0"], ["--shard-size", "7"]):
        assert _run_batch(_build_parser().parse_args([*command, *extra])) == 0
    assert sizes == [123, 123, 7]


def test_batch_jsonl_zst_format_sharding_and_resume(pdf_corpus: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: _V13StubChewMany())
    out = tmp_path / "out"
    parser = _build_parser()

    args = parser.parse_args(
        [
            "batch",
            str(pdf_corpus),
            "--out",
            str(out),
            "--no-llm",
            "--format",
            "jsonl-zst",
            "--shard-size",
            "2",
        ]
    )
    assert _run_batch(args) == 0
    shard_files = sorted(p.name for p in (out / "shards").glob("part-*.jsonl.zst"))
    assert shard_files == ["part-00001.jsonl.zst", "part-00002.jsonl.zst"]
    assert sorted(p["paper_id"] for _, p in iter_jsonl_zst(out / "shards")) == ["p1", "p2", "p3"]
    assert not (out / "tables").exists()

    # Resume with new file appends part-00003.jsonl.zst.
    (pdf_corpus / "p4.pdf").write_bytes(b"%PDF-1.4\np4")
    assert _run_batch(args) == 0
    shard_files = sorted(p.name for p in (out / "shards").glob("part-*.jsonl.zst"))
    assert shard_files == ["part-00001.jsonl.zst", "part-00002.jsonl.zst", "part-00003.jsonl.zst"]
    assert sorted(p["paper_id"] for _, p in iter_jsonl_zst(out / "shards")) == [
        "p1",
        "p2",
        "p3",
        "p4",
    ]


def test_batch_json_format_writes_compact_json_and_contradictory_flags_error(
    pdf_corpus: Path, tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: _V13StubChewMany())
    out = tmp_path / "out"
    parser = _build_parser()

    # --format json writes compact JSON (no pretty indent newlines) + flat Parquet tables.
    args = parser.parse_args(
        ["batch", str(pdf_corpus), "--out", str(out), "--no-llm", "--format", "json"]
    )
    assert _run_batch(args) == 0
    raw = (out / "p1.json").read_text(encoding="utf-8")
    assert "\n" not in raw
    assert json.loads(raw)["paper_id"] == "p1"
    assert pq.read_table(out / "tables" / "paper.parquet").num_rows == 3

    # --format parquet --no-tables is refused as a usage error (exit code 2).
    bad = parser.parse_args(
        [
            "batch",
            str(pdf_corpus),
            "--out",
            str(tmp_path / "bad"),
            "--no-llm",
            "--format",
            "parquet",
            "--no-tables",
        ]
    )
    assert _run_batch(bad) == 2
    assert "--no-tables" in capsys.readouterr().err


def test_batch_diagnostics_flag_forwarded_to_local_and_remote(
    pdf_corpus: Path, tmp_path: Path, capsys
):
    parser = _build_parser()
    args = parser.parse_args(
        [
            "batch",
            str(pdf_corpus),
            "--out",
            str(tmp_path / "remote_out"),
            "--serve-url",
            "http://serve:8000",
            "--diagnostics",
            "--dry-run",
        ]
    )
    assert _run_batch(args) == 0
    assert "include_diagnostics=true" in capsys.readouterr().out


def test_batch_bibr_format_sharding_resume_force_and_export(
    pdf_corpus: Path, tmp_path: Path, monkeypatch, capsys
):
    from bibr.export.archive import inspect_archive, iter_archive, read_archive
    from bibr.local.cli.export_json import run_export_json
    from bibr.local.cli.pack import run_pack

    stub1 = _V13StubChewMany(title_prefix="ArchV1")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub1)
    out = tmp_path / "out_bibr"
    parser = _build_parser()

    args = parser.parse_args(
        [
            "batch",
            str(pdf_corpus),
            "--out",
            str(out),
            "--no-llm",
            "--format",
            "bibr",
            "--shard-size",
            "2",
            "--compression-level",
            "9",
        ]
    )
    assert _run_batch(args) == 0
    shard_files = sorted(p.name for p in (out / "shards").glob("part-*.bibr"))
    assert shard_files == ["part-00001.bibr", "part-00002.bibr"]
    assert not (out / "tables").exists()
    assert sorted(p["paper_id"] for p in iter_archive(out / "shards")) == ["p1", "p2", "p3"]
    assert read_archive(out / "shards", "p1")["metadata"]["title"] == "ArchV1 p1"

    # Resume with a 4th paper appends part-00003.bibr without re-running p1-p3.
    (pdf_corpus / "p4.pdf").write_bytes(b"%PDF-1.4\np4")
    stub2 = _V13StubChewMany(title_prefix="ArchV2")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub2)
    assert _run_batch(args) == 0
    assert stub2.calls == [["p4"]]
    assert sorted(p.name for p in (out / "shards").glob("part-*.bibr")) == [
        "part-00001.bibr",
        "part-00002.bibr",
        "part-00003.bibr",
    ]

    # --force overwrites p2 in part-00004.bibr -> newest shard wins!
    stub3 = _V13StubChewMany(title_prefix="ArchV3")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub3)
    args_force = parser.parse_args(
        [
            "batch",
            str(pdf_corpus / "p2.pdf"),
            "--out",
            str(out),
            "--no-llm",
            "--format",
            "bibr",
            "--force",
        ]
    )
    assert _run_batch(args_force) == 0
    assert read_archive(out / "shards", "p2")["metadata"]["title"] == "ArchV3 p2"

    # `bibr export-json <batch_root> --paper-id p2` resolves the latest committed version.
    capsys.readouterr()
    assert (
        run_export_json(parser.parse_args(["export-json", str(out), "--paper-id", "p2", "-o", "-"]))
        == 0
    )
    assert json.loads(capsys.readouterr().out)["metadata"]["title"] == "ArchV3 p2"

    # `bibr pack <batch_root> -o consolidated.bibr` consolidates latest versions into one archive.
    consolidated = tmp_path / "consolidated.bibr"
    assert (
        run_pack(
            parser.parse_args(["pack", str(out), "-o", str(consolidated), "--profile", "core"])
        )
        == 0
    )
    info = inspect_archive(consolidated)
    assert info.papers == 4
    assert info.profile == "core"
    assert read_archive(consolidated, "p2")["metadata"]["title"] == "ArchV3 p2"

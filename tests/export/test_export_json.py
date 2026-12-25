"""Source selection, overwrite safety and version handling for bibr export-json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bibr.export.corpus import ShardedJsonlZstWriter
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import write_tables
from bibr.local.cli import _build_parser
from bibr.local.cli.export_json import run_export_json


@pytest.fixture
def paper(demo_paper):
    return _export_paper_payload(demo_paper)


def _export(source: Path, *args: str) -> int:
    return run_export_json(_build_parser().parse_args(["export-json", str(source), *args]))


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    root = tmp_path / "batch"
    root.mkdir()
    (root / "outcomes.jsonl").write_text('{"paper_id":"demo","status":"ok"}\n')
    (root / "runs.jsonl").write_text('{"event":"finished"}\n')
    return root


def test_json_only_batch_rejected_even_in_place(batch, paper, tmp_path, capsys):
    original = json.dumps(paper)
    (batch / "demo.json").write_text(original)
    for out in (tmp_path / "new", batch):
        assert _export(batch, "-o", str(out)) != 0
        assert "batch" in capsys.readouterr().err.lower()
    assert not (tmp_path / "new").exists()
    assert (batch / "demo.json").read_text() == original
    assert not (batch / "paper.json").exists()


@pytest.mark.parametrize("extra", ["shards", "tables/paper", "runs.jsonl", "outcomes.jsonl"])
def test_empty_batch_and_explicit_logs_emit_nothing(batch, extra, capsys):
    source = batch / extra
    if not source.is_file():
        source.mkdir(parents=True)
        source = batch
    assert _export(source) != 0
    assert not capsys.readouterr().out


def test_plain_jsonl_and_directory_skip_logs_and_preserve_newer_fields(batch, paper, capsys):
    paper.update(schema_version="13.1", extra={"key": "value"})
    path = batch / "papers.jsonl"
    path.write_text(json.dumps(paper) + "\n")
    for source in (path, batch):
        assert _export(source) == 0
        assert json.loads(capsys.readouterr().out) == paper


@pytest.mark.parametrize(
    "bad_row",
    ['{"paper_id":', '{"paper_id":"second","schema_version":"13.0"}', '{"status":"failed"}'],
)
def test_bad_row_leaves_previous_output_intact(tmp_path, paper, bad_row, capsys):
    path = tmp_path / "papers.jsonl"
    path.write_text(json.dumps(paper) + "\n" + bad_row + "\n")
    existing = tmp_path / "demo.json"
    existing.write_text("original")
    assert _export(path, "-o", str(tmp_path)) != 0
    assert existing.read_text() == "original"
    assert not (tmp_path / "second.json").exists()
    assert _export(path) != 0
    assert not capsys.readouterr().out


@pytest.mark.parametrize("pretty", [[], ["--pretty"]])
def test_invalid_extension_value_never_partially_publishes(tmp_path, paper, pretty, capsys):
    path = tmp_path / "papers.jsonl"
    invalid = {**paper, "paper_id": "second", "extension": float("nan")}
    path.write_text(json.dumps(paper) + "\n" + json.dumps(invalid))
    out = tmp_path / "out"
    assert _export(path, "-o", str(out), *pretty) != 0
    assert not out.exists()
    assert _export(path, *pretty) != 0
    assert not capsys.readouterr().out


def test_selected_order_and_pretty_stdout(tmp_path, paper, capsys):
    path = tmp_path / "papers.jsonl"
    other = {**paper, "paper_id": "other"}
    path.write_text(json.dumps(paper) + "\n" + json.dumps(other))
    assert _export(path, "--pretty", "--paper-id", "demo") == 0
    single = capsys.readouterr().out
    assert "\n  " in single and json.loads(single) == paper
    assert _export(path, "--pretty", "--paper-id", "other", "--paper-id", "demo") == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [other, paper]
    assert _export(path, "--paper-id", "demo", "--paper-id", "missing") != 0
    assert not capsys.readouterr().out


def test_newest_jsonl_shard_wins_with_and_without_selection(batch, paper, tmp_path, capsys):
    shards = batch / "shards"
    latest = {**paper, "metadata": {**paper["metadata"], "title": "Replacement"}}
    with ShardedJsonlZstWriter(shards, shard_size=1) as writer:
        writer.add(paper)
        writer.add(latest)
    # Crossing the five-digit boundary must not make the older version win.
    writer.shards[0].rename(shards / "part-99999.jsonl.zst")
    writer.shards[1].rename(shards / "part-100000.jsonl.zst")
    for args in ([], ["--paper-id", "demo"]):
        assert _export(batch, *args) == 0
        assert json.loads(capsys.readouterr().out) == latest
    out = tmp_path / "one.json"
    assert _export(batch, "-o", str(out)) == 0
    assert json.loads(out.read_text()) == latest


def test_ambiguous_batch_requires_explicit_corpus(batch, paper, capsys):
    write_tables([paper], batch / "tables")
    with ShardedJsonlZstWriter(batch / "shards") as writer:
        writer.add(paper)
    assert _export(batch) != 0
    assert not capsys.readouterr().out
    for name in ("tables", "shards"):
        assert _export(batch / name) == 0
        assert json.loads(capsys.readouterr().out) == paper


@pytest.mark.parametrize("second", ["../elsewhere", "folder/name", "DEMO", "nul.tar", "x" * 251])
def test_preflight_all_directory_filenames(tmp_path, paper, second):
    path = tmp_path / "papers.jsonl"
    path.write_text(json.dumps(paper) + "\n" + json.dumps({**paper, "paper_id": second}))
    out = tmp_path / "out"
    assert _export(path, "-o", str(out)) != 0
    assert not (out / "demo.json").exists()
    assert not (tmp_path / "elsewhere.json").exists()


@pytest.mark.parametrize("paper_id", ["run_info", "RUN_INFO"])
def test_directory_export_protects_batch_metadata(batch, paper, paper_id):
    meta = batch / "run_info.json"
    meta.write_text('{"run": 1}')
    with ShardedJsonlZstWriter(batch / "shards") as writer:
        writer.add({**paper, "paper_id": paper_id})
    assert _export(batch, "-o", str(batch)) != 0
    assert meta.read_text() == '{"run": 1}'


def test_multiple_papers_do_not_create_directory_named_json(tmp_path, paper):
    path = tmp_path / "papers.jsonl"
    path.write_text(json.dumps(paper) + "\n" + json.dumps({**paper, "paper_id": "second"}))
    out = tmp_path / "multiple.json"
    assert _export(path, "-o", str(out)) != 0
    assert not out.exists()

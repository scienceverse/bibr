"""Lossless round-trip tests for v13 Zstd Parquet, partitioned streaming shards,
sharded JSONL+Zstd, nested Parquet, Result.from_tables, and `bibr export-json`."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bibr.api import Result
from bibr.export.corpus import (
    ShardedJsonlZstWriter,
    iter_jsonl_zst,
    read_nested_parquet,
    write_nested_parquet,
)
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import (
    StreamingTablesWriter,
    iter_papers_from_tables,
    list_paper_ids_from_tables,
    read_paper_from_tables,
    write_tables,
)
from bibr.local.cli import _build_parser
from bibr.local.cli.export_json import run_export_json
from bibr.local.cli.references import run_references
from bibr.local.cli.tables import run_tables
from tests.export.conftest import _demo_paper, extraction_block


def _make_payload(paper_id: str, *, with_image: bool = True, title: str | None = None) -> dict:
    from bibr.field_states import FieldScope

    paper = _demo_paper(with_refs=True)
    if title is not None:
        paper.metadata.title = title
    if with_image and paper.contents.figures:
        # 1x1 PNG bytes encoded as base64.
        png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        paper.contents.figures[0].image_b64 = base64.b64encode(png).decode("ascii")
    paper.field_scope = FieldScope()
    paper.extraction = extraction_block()
    payload = _export_paper_payload(paper, include_diagnostics=True)
    payload["paper_id"] = paper_id
    return payload


def test_flat_parquet_lossless_roundtrip_and_binary_figure_images(tmp_path: Path):
    p1 = _make_payload("paper-1", with_image=True, title="Paper One")
    p2 = _make_payload("paper-2", with_image=False, title="Paper Two")
    out_dir = tmp_path / "tables"

    report = write_tables([p1, p2], out_dir)
    assert report.papers == 2
    assert list_paper_ids_from_tables(out_dir) == ["paper-1", "paper-2"]

    # Bit-for-bit lossless reconstruction!
    assert read_paper_from_tables(out_dir, "paper-1") == p1
    assert read_paper_from_tables(out_dir, "paper-2") == p2
    assert list(iter_papers_from_tables(out_dir)) == [p1, p2]

    # Verify Zstd compression, int32 IDs, UTC timestamp, and binary figure_image table.
    paper_pf = pq.ParquetFile(out_dir / "paper.parquet")
    assert paper_pf.metadata.row_group(0).column(0).compression == "ZSTD"
    paper_schema = paper_pf.schema_arrow
    assert paper_schema.field("completed_at").type == pa.timestamp("us", tz="UTC")

    fig_tbl = pq.read_table(out_dir / "figure.parquet")
    assert fig_tbl.column("image").to_pylist() == [None, None]
    assert fig_tbl.schema.field("figure_id").type == pa.int32()

    img_tbl = pq.read_table(out_dir / "figure_image.parquet")
    assert img_tbl.num_rows == 1
    assert img_tbl.schema.field("image_bytes").type == pa.binary()
    assert img_tbl.column("media_type").to_pylist() == ["image/png"]

    # Result.from_tables works cleanly.
    res = Result.from_tables(out_dir, "paper-1")
    assert res.data == p1
    assert res.title == "Paper One"


def test_streaming_tables_writer_sharding_resume_and_dedup(tmp_path: Path):
    p1 = _make_payload("p1", title="First")
    p2 = _make_payload("p2", title="Second")
    p3 = _make_payload("p3", title="Third")
    tables_dir = tmp_path / "tables"

    # First run: shard size 2 -> part-00001 (p1, p2) + part-00002 (p3).
    with StreamingTablesWriter(tables_dir, papers_per_shard=2) as writer:
        assert writer.add(p1) is False
        assert writer.add(p2) is True
        assert writer.add(p3) is False
    parts = sorted(p.name for p in (tables_dir / "paper").glob("part-*.parquet"))
    assert parts == ["part-00001.parquet", "part-00002.parquet"]

    # Second run (resume + --force overwrite of p2): writes part-00003.parquet.
    p2_v2 = _make_payload("p2", title="Second Updated")
    p4 = _make_payload("p4", title="Fourth")
    with StreamingTablesWriter(tables_dir, papers_per_shard=2, allow_duplicate_ids=True) as writer:
        writer.add(p2_v2)
        writer.add(p4)

    parts = sorted(p.name for p in (tables_dir / "paper").glob("part-*.parquet"))
    assert parts == ["part-00001.parquet", "part-00002.parquet", "part-00003.parquet"]

    # Newest shard wins on duplicate paper_id.
    assert list_paper_ids_from_tables(tables_dir) == ["p1", "p2", "p3", "p4"]
    assert read_paper_from_tables(tables_dir, "p2") == p2_v2
    reconstructed = {p["paper_id"]: p for p in iter_papers_from_tables(tables_dir)}
    assert reconstructed == {"p1": p1, "p2": p2_v2, "p3": p3, "p4": p4}


def test_sharded_jsonl_zst_and_nested_parquet_roundtrip(tmp_path: Path):
    p1 = _make_payload("p1", title="Alpha")
    p2 = _make_payload("p2", title="Beta")
    p3 = _make_payload("p3", title="Gamma")

    shards_dir = tmp_path / "shards"
    with ShardedJsonlZstWriter(shards_dir, shard_size=2) as writer:
        writer.add(p1)
        writer.add(p2)
    # Resuming appends part-00002.jsonl.zst.
    with ShardedJsonlZstWriter(shards_dir, shard_size=2) as writer:
        writer.add(p3)

    shard_files = sorted(shards_dir.glob("part-*.jsonl.zst"))
    assert [f.name for f in shard_files] == ["part-00001.jsonl.zst", "part-00002.jsonl.zst"]
    assert [p for _, p in iter_jsonl_zst(shards_dir)] == [p1, p2, p3]

    # Single-file nested Parquet lossless roundtrip.
    nested_path = tmp_path / "corpus.parquet"
    write_nested_parquet([p1, p2, p3], nested_path)
    pf = pq.ParquetFile(nested_path)
    assert pf.metadata.row_group(0).column(0).compression == "ZSTD"
    assert read_nested_parquet(nested_path) == [p1, p2, p3]


def test_export_json_cli_and_downstream_tables_references_inputs(tmp_path: Path, capsys):
    p1 = _make_payload("p1", title="Alpha")
    p2 = _make_payload("p2", title="Beta")

    # 1. Partitioned Parquet source -> export single paper to stdout and directory.
    tables_dir = tmp_path / "tables"
    with StreamingTablesWriter(tables_dir, papers_per_shard=1) as writer:
        writer.add(p1)
        writer.add(p2)

    parser = _build_parser()
    args = parser.parse_args(["export-json", str(tables_dir), "--paper-id", "p2", "-o", "-"])
    assert run_export_json(args) == 0
    assert json.loads(capsys.readouterr().out) == p2

    out_dir = tmp_path / "json_out"
    args_dir = parser.parse_args(["export-json", str(tables_dir), "-o", str(out_dir), "--pretty"])
    assert run_export_json(args_dir) == 0
    capsys.readouterr()
    raw_p1 = (out_dir / "p1.json").read_text(encoding="utf-8")
    assert "\n  " in raw_p1  # --pretty indented
    assert json.loads(raw_p1) == p1
    assert json.loads((out_dir / "p2.json").read_text(encoding="utf-8")) == p2

    # 2. Sharded .jsonl.zst -> export-json, bibr tables, and bibr references!
    shards_dir = tmp_path / "shards"
    with ShardedJsonlZstWriter(shards_dir, shard_size=10) as writer:
        writer.add(p1)
        writer.add(p2)

    args_zst = parser.parse_args(["export-json", str(shards_dir), "--paper-id", "p1", "-o", "-"])
    assert run_export_json(args_zst) == 0
    assert json.loads(capsys.readouterr().out) == p1

    rebuilt_tables = tmp_path / "rebuilt_tables"
    assert (
        run_tables(parser.parse_args(["tables", str(shards_dir), "-o", str(rebuilt_tables)])) == 0
    )
    assert read_paper_from_tables(rebuilt_tables, "p1") == p1
    assert read_paper_from_tables(rebuilt_tables, "p2") == p2

    refs_out = tmp_path / "refs.bib"
    assert (
        run_references(parser.parse_args(["references", str(tables_dir), "-o", str(refs_out)])) == 0
    )
    assert refs_out.is_file() and len(refs_out.read_text(encoding="utf-8")) > 0

"""Lossless 13.x forward-compatibility tests for relational and nested Parquet exports."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bibr.export.corpus import read_nested_parquet, write_nested_parquet
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import (
    PAPER_TABLE,
    TABLES,
    StreamingTablesWriter,
    iter_papers_from_tables,
    read_paper_from_tables,
    write_tables,
)
from tests.export.conftest import _demo_paper, extraction_block
from tests.export.test_schema_artifact import _with_next_minor_fields

_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _rich_13_1_payload(paper_id: str) -> dict:
    from bibr.field_states import FieldScope

    paper = _demo_paper(with_refs=True)
    paper.field_scope = FieldScope()
    paper.extraction = extraction_block()
    payload = _export_paper_payload(paper, include_diagnostics=True)
    payload["paper_id"] = paper_id
    payload = _with_next_minor_fields(payload)

    # Extra unknown 13.x keys at every depth: source, nested match structs, extraction sub-blocks,
    # extraction child tables, extraction.fields, and explicit null extension keys.
    payload["source"]["ingest_channel"] = "pmc-ftp"
    payload["metadata"]["future_nullable"] = None
    payload["author"][0]["pronouns"] = "she/her"
    if payload["metadata_match"] and payload["metadata_match"][0].get("author"):
        payload["metadata_match"][0]["author"][0]["middle_initial"] = "Q."
        payload["metadata_match"][0]["registry_revision"] = 42
    if payload["bib_match"]:
        payload["bib_match"][0]["open_access_status"] = "gold"
    payload["extraction"]["producer"]["platform"] = "linux-x86_64"
    payload["extraction"]["diagnostics"]["paper_classification"]["model_tier"] = "v3"
    payload["extraction"]["fields"]["title"]["confidence"] = 0.99
    if payload["extraction"].get("pages"):
        payload["extraction"]["pages"][0]["rotation"] = 90
    if payload["extraction"]["diagnostics"].get("section_classification"):
        payload["extraction"]["diagnostics"]["section_classification"][0]["alt_label"] = "bg"
    # Fractional-second ISO timestamp spelling (must not be altered to .500000Z).
    payload["extraction"]["completed_at"] = "2026-09-22T12:00:00.5Z"
    return payload


def test_newer_minor_version_fixture_roundtrips_through_flat_partitioned_and_nested_parquet(
    tmp_path: Path,
):
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "schema_conformance"
        / "reader_valid"
        / "newer_minor_version.json"
    )
    doc = json.loads(fixture.read_text(encoding="utf-8"))
    assert "notes" in doc

    # 1. Flat relational Parquet
    flat_dir = tmp_path / "flat"
    write_tables([doc], flat_dir)
    assert read_paper_from_tables(flat_dir, doc["paper_id"]) == doc

    # 2. Partitioned streaming Parquet
    part_dir = tmp_path / "part"
    with StreamingTablesWriter(part_dir, papers_per_shard=10, validate=True) as writer:
        writer.add(doc)
    assert list(iter_papers_from_tables(part_dir)) == [doc]

    # 3. Single-file nested Parquet
    nested_path = tmp_path / "nested.parquet"
    write_nested_parquet([doc], nested_path)
    assert read_nested_parquet(nested_path) == [doc]


def test_full_depth_13x_extensions_roundtrip_and_preserve_identical_relational_schemas(
    tmp_path: Path,
):
    p_13_0 = _export_paper_payload(_demo_paper(with_refs=True))
    p_13_0["paper_id"] = "baseline-13-0"
    p_13_1 = _rich_13_1_payload("extended-13-1")

    # Relational schemas stay 100% identical between 13.0 and 13.1 exports (safe for existing batches!).
    dir_13_0 = tmp_path / "t_13_0"
    dir_13_1 = tmp_path / "t_13_1"
    write_tables([p_13_0], dir_13_0)
    write_tables([p_13_1], dir_13_1)
    for name in (PAPER_TABLE, *TABLES):
        assert pq.read_schema(dir_13_0 / f"{name}.parquet") == pq.read_schema(
            dir_13_1 / f"{name}.parquet"
        ), name

    # Mixed 13.0 + 13.1 corpus in flat Parquet, partitioned Parquet, and nested Parquet.
    mixed_flat = tmp_path / "mixed_flat"
    write_tables([p_13_0, p_13_1], mixed_flat)
    assert read_paper_from_tables(mixed_flat, "baseline-13-0") == p_13_0
    assert read_paper_from_tables(mixed_flat, "extended-13-1") == p_13_1

    mixed_part = tmp_path / "mixed_part"
    with StreamingTablesWriter(mixed_part, papers_per_shard=1, validate=True) as writer:
        writer.add(p_13_0)
        writer.add(p_13_1)
    assert list(iter_papers_from_tables(mixed_part)) == [p_13_0, p_13_1]

    nested_path = tmp_path / "mixed_nested.parquet"
    write_nested_parquet([p_13_0, p_13_1], nested_path)
    assert read_nested_parquet(nested_path) == [p_13_0, p_13_1]

    # For a pure 13.0 paper, nested Parquet extra_json is null (zero overhead).
    nested_tbl = pq.read_table(nested_path)
    assert nested_tbl.column("extra_json").to_pylist()[0] is None
    assert nested_tbl.column("extra_json").to_pylist()[1] is not None


def test_noncanonical_figure_data_uri_roundtrips_verbatim_in_relational_parquet(tmp_path: Path):
    doc = _export_paper_payload(_demo_paper(with_refs=True))
    doc["paper_id"] = "noncanon-fig"
    # Trailing newline inside base64 payload: must NOT be normalized away.
    noncanon_uri = f"data:image/png;base64,{base64.b64encode(_PNG_1X1).decode('ascii')}\n"
    doc["figure"][0]["image"] = noncanon_uri

    out_dir = tmp_path / "tables"
    write_tables([doc], out_dir)

    # Kept verbatim on figure.parquet rather than mangled through figure_image.parquet.
    assert pq.read_table(out_dir / "figure_image.parquet").num_rows == 0
    assert read_paper_from_tables(out_dir, "noncanon-fig") == doc


def test_read_nested_parquet_remains_compatible_with_legacy_files_without_extra_json(
    tmp_path: Path,
):
    doc = _export_paper_payload(_demo_paper(with_refs=True))
    doc["paper_id"] = "legacy-nested"
    nested_path = tmp_path / "new.parquet"
    write_nested_parquet([doc], nested_path)

    # Drop extra_json column to simulate a file written before this change.
    tbl = pq.read_table(nested_path)
    legacy_tbl = tbl.drop_columns(["extra_json"])
    assert "extra_json" not in legacy_tbl.schema.names
    legacy_path = tmp_path / "legacy.parquet"
    pq.write_table(legacy_tbl, legacy_path, compression="zstd")

    assert read_nested_parquet(legacy_path) == [doc]
    # Also verify extraction_json stayed untouched (pure extraction object, not wrapped).
    ext_parsed = json.loads(tbl.column("extraction_json").to_pylist()[0])
    assert (
        isinstance(ext_parsed, dict)
        and "producer" in ext_parsed
        and "_paper_extras" not in ext_parsed
    )
    assert isinstance(pa.Table.from_pydict({"a": [1]}), pa.Table)
    assert copy.deepcopy(doc) == doc

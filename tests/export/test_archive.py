"""Comprehensive tests for the ``.bibr`` archival codec, container, CLI, batch, and API."""

from __future__ import annotations

import base64
import copy
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

import bibr
from bibr.api import Result
from bibr.batch.ledger import Ledger
from bibr.batch.publication import (
    SHARDS_DIRNAME,
    ShardPublisher,
    check_layout,
    reconcile,
)
from bibr.export.archive import (
    ARCHIVE_MIMETYPE,
    ArchiveError,
    ArchiveIntegrityError,
    ArchiveWriter,
    ShardedArchiveWriter,
    inspect_archive,
    is_bibr_archive,
    iter_archive,
    list_paper_ids_from_archive,
    read_archive,
    write_archive,
)
from bibr.export.archive_codec import (
    canonical_json_bytes,
    compute_content_sha256,
    compute_export_sha256,
    decode_paper,
    encode_paper,
    strip_inline_markup,
)
from bibr.export.corpus import ShardedJsonlZstWriter
from bibr.export.json_export import _export_paper_payload
from bibr.export.models import CorePaperExport
from bibr.export.tables import read_paper_from_tables, write_tables
from bibr.local.artifacts import LocalArtifactSink, chew_export_of
from bibr.local.cli import _build_parser
from bibr.local.cli.export_json import run_export_json
from bibr.local.cli.inputs import _output_path_problem, _prepare_output_path
from bibr.local.cli.pack import run_pack
from bibr.local.cli.references import run_references
from bibr.local.cli.tables import export_files, run_tables
from bibr.local.inspect import run_inspect
from tests.export.conftest import _demo_paper, extraction_block

_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)
_PNG_DATA_URI = f"data:image/png;base64,{base64.b64encode(_PNG_1X1).decode('ascii')}"


def _make_payload(paper_id: str, *, with_image: bool = True, title: str | None = None) -> dict:
    from bibr.field_states import FieldScope

    paper = _demo_paper(with_refs=True)
    if title is not None:
        paper.metadata.title = title
    if with_image and paper.contents.figures:
        paper.contents.figures[0].image_b64 = base64.b64encode(_PNG_1X1).decode("ascii")
    paper.field_scope = FieldScope()
    paper.extraction = extraction_block()
    payload = _export_paper_payload(paper, include_diagnostics=True)
    payload["paper_id"] = paper_id
    return payload


# ── 1. Codec invariants & adversarial edge cases ────────────────────────


def test_strip_inline_markup_single_pass_and_four_tags_only():
    assert strip_inline_markup("<i>a</i> <b>b</b> <sub>1</sub><sup>2</sup>") == "a b 12"
    # Single-pass unescape: &amp;lt; MUST decode to &lt;, NEVER to <.
    assert strip_inline_markup("x &amp;lt; y &lt; z &gt; 0 &amp; 1") == "x &lt; y < z > 0 & 1"
    # Unknown tags and HTML entities stay untouched.
    assert strip_inline_markup("<span>hi</span> &quot;q&quot;") == "<span>hi</span> &quot;q&quot;"


def test_all_schema_conformance_and_reader_fixtures_roundtrip(tmp_path: Path):
    fixture_root = Path(__file__).resolve().parents[1] / "fixtures" / "schema_conformance"
    fixtures = sorted(
        list((fixture_root / "valid").glob("*.json"))
        + list((fixture_root / "reader_valid").glob("*.json"))
    )
    assert len(fixtures) >= 8

    for fixture in fixtures:
        doc = json.loads(fixture.read_text(encoding="utf-8"))
        out = tmp_path / f"{fixture.stem}.bibr"
        write_archive([doc], out)
        assert is_bibr_archive(out)
        restored = read_archive(out, verify=True)
        assert canonical_json_bytes(restored) == canonical_json_bytes(doc), fixture.name


def test_forward_compat_13x_extensions_and_heterogeneous_rows_and_types(tmp_path: Path):
    doc = _make_payload("ext-paper")
    # Unknown root, metadata, extraction, and heterogeneous content-row keys.
    doc["future_root_flag"] = True
    doc["future_root_int"] = 1
    doc["future_root_float"] = 1.0
    doc["metadata"]["future_meta_note"] = "preserved"
    doc["extraction"]["future_ext"] = {"nested": [0, False, 0.0, None, ""]}
    # Add heterogeneous optional keys to only some rows in text[] (absent vs null!).
    while len(doc["text"]) < 5:
        next_id = len(doc["text"]) + 1
        doc["text"].append(
            {
                "text_id": next_id,
                "paragraph_id": next_id,
                "section_id": 1,
                "page_number": 1,
                "kind": "body",
                "text": f"Extra sentence {next_id} with &lt; literal and dfmt marker.",
                "formatted": f"Extra <i>sentence</i> {next_id} with &amp;lt; literal and dfmt marker.",
            }
        )
    doc["text"][0]["future_row_key"] = None  # explicit null
    doc["text"][2]["future_row_key"] = 1  # int 1
    doc["text"][3]["future_row_key"] = True  # bool True
    doc["text"][4]["future_row_key"] = 1.0  # float 1.0
    # Row 1 intentionally OMITS "future_row_key" (must remain absent, NOT null!).

    out = tmp_path / "ext.bibr"
    write_archive([doc], out)
    restored = read_archive(out, verify=True)

    assert canonical_json_bytes(restored) == canonical_json_bytes(doc)
    assert "future_row_key" not in restored["text"][1]
    assert restored["text"][0]["future_row_key"] is None
    assert type(restored["text"][2]["future_row_key"]) is int
    assert type(restored["text"][3]["future_row_key"]) is bool
    assert type(restored["text"][4]["future_row_key"]) is float


def test_adversarial_mismatched_derivations_noncanonical_uri_and_reserved_keys():
    doc = _make_payload("adv-paper", with_image=False)
    # 1. Mismatched formatted string (does NOT strip back to text).
    doc["text"].append(
        {
            "text_id": 99,
            "paragraph_id": 99,
            "section_id": 1,
            "page_number": 1,
            "kind": "body",
            "text": "Actual plain text",
            "formatted": "<i>Different</i> text",
        }
    )
    # 2. Duplicate text_id must not mis-derive captions/xrefs.
    doc["text"].append(
        {
            "text_id": 99,
            "paragraph_id": 100,
            "section_id": 1,
            "page_number": 1,
            "kind": "caption",
            "text": "Duplicate ID text",
            "formatted": None,
        }
    )
    # 3. Non-canonical figure data URI (embedded whitespace in base64).
    noncanon_uri = f"data:image/png;base64,{base64.b64encode(_PNG_1X1).decode('ascii')}\n"
    doc["figure"] = [
        {
            "figure_id": 1,
            "label": "1",
            "section_id": 1,
            "text_id": 99,
            "image": noncanon_uri,
            "caption": "Different caption",
            "page_number": 1,
        }
    ]
    # 4. Tables: one canonical HTML, one with colspan/attributes, one empty <table></table>.
    rows = [["A", "B"], ["1", "2"]]
    doc["table"] = [
        {
            "table_id": 1,
            "label": "1",
            "section_id": 1,
            "text_id": None,
            "html": "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
            "contents": rows,
            "caption": "Table 1",
            "page_number": 1,
            "header_rows": 1,
        },
        {
            "table_id": 2,
            "label": "2",
            "section_id": 1,
            "text_id": None,
            "html": '<table class="fancy"><tr><th colspan="2">AB</th></tr></table>',
            "contents": rows,
            "caption": "Table 2",
            "page_number": 1,
            "header_rows": 1,
        },
        {
            "table_id": 3,
            "label": "3",
            "section_id": 1,
            "text_id": None,
            "html": "<table></table>",
            "contents": rows,
            "caption": "Table 3",
            "page_number": 1,
            "header_rows": None,
        },
    ]

    blobs: dict[str, bytes] = {}
    encoded = encode_paper(doc, blobs=blobs, verify_roundtrip=True)
    # Non-canonical URI was NOT moved into blobs; preserved literally!
    assert blobs == {}
    # Canonical table 1 HTML was derived via dhtml while tables 2 & 3 stayed literal.
    assert encoded["p"]["table"]["d"]["html"][0] == "dhtml"
    decoded = decode_paper(encoded, blobs=blobs)
    assert canonical_json_bytes(decoded) == canonical_json_bytes(doc)

    # 5. Reserved wrapper keys inside a synthetic dict trigger clean literal fallback.
    exotic = {**doc, "$v": "custom-field"}
    encoded_exotic = encode_paper(exotic, blobs=blobs, verify_roundtrip=True)
    assert "$raw" in encoded_exotic
    assert canonical_json_bytes(decode_paper(encoded_exotic, blobs=blobs)) == canonical_json_bytes(
        exotic
    )


# ── 2. Profiles, content_sha256 determinism, binary figure dedup ────────


def test_core_profile_and_content_sha256_invariance(tmp_path: Path):
    p1 = _make_payload("id-alpha", with_image=True)
    p2 = copy.deepcopy(p1)
    p2["paper_id"] = "id-beta"
    p2["source"]["file_name"] = "renamed.pdf"
    p2["extraction"]["completed_at"] = "2026-12-31T23:59:59Z"
    p2["extraction"]["timings"] = {"stages": {"ocr": 99.9}, "total_seconds": 123.4}
    p2["bib_match"] = []  # external match differences don't change paper's own content_sha256
    p2["figure"][0]["image"] = None  # image blob presence doesn't alter content_sha256
    p2["metadata"]["future_unused_nullable"] = None  # future null column doesn't churn hash

    # Content hash stays identical across run metadata, enrichment, and unused nulls!
    assert compute_content_sha256(p1) == compute_content_sha256(p2)
    assert compute_export_sha256(p1) != compute_export_sha256(p2)

    # Mutating actual paper text changes content_sha256 immediately.
    p3 = copy.deepcopy(p1)
    p3["text"][0]["text"] += " Modified."
    assert compute_content_sha256(p3) != compute_content_sha256(p1)

    # Core profile strips internal extraction telemetry and validates against CorePaperExport.
    core_path = tmp_path / "core.bibr"
    write_archive([p1], core_path, profile="core")
    info = inspect_archive(core_path)
    assert info.profile == "core"
    assert info.entries[0].content_sha256 == compute_content_sha256(p1)

    restored_core = read_archive(core_path, verify=True)
    CorePaperExport.model_validate(restored_core)
    assert "settings" not in restored_core["extraction"]
    assert "diagnostics" not in restored_core["extraction"]
    assert "producer" in restored_core["extraction"]
    assert restored_core["metadata"] == p1["metadata"]
    assert restored_core["bib_match"] == p1["bib_match"]

    # Explicit lossy drop_table_html records transform in manifest and keeps table.contents.
    nohtml_path = tmp_path / "nohtml.bibr"
    write_archive([p1], nohtml_path, drop_table_html=True)
    info_nohtml = inspect_archive(nohtml_path)
    assert info_nohtml.transforms == ("drop_table_html",)
    restored_nohtml = read_archive(nohtml_path, verify=True)
    for tbl in restored_nohtml["table"]:
        assert tbl["html"] is None


def test_multi_paper_corpus_blocks_figure_dedup_and_random_access(tmp_path: Path):
    # 70 papers (> 64-paper block size -> 2 blocks) sharing identical figure PNG -> 1 deduplicated blob!
    papers = [
        _make_payload(f"paper-{i:03d}", with_image=True, title=f"Study {i}") for i in range(70)
    ]
    corpus_path = tmp_path / "corpus.bibr"

    with ArchiveWriter(corpus_path, block_papers=64, compression_level=19) as writer:
        for p in papers:
            writer.add(p)
        report = writer.close()

    assert report.papers == 70
    assert report.blocks == 2
    assert report.figures == 1  # deduplicated across all 70 papers!
    assert report.compression_ratio > 5.0

    # Verify container layout: mimetype first, ZIP_STORED everywhere, binary figure blob present.
    with zipfile.ZipFile(corpus_path, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert zf.read(infos[0]).decode("ascii") == ARCHIVE_MIMETYPE
        assert all(i.compress_type == zipfile.ZIP_STORED for i in infos)
        fig_members = [i.filename for i in infos if i.filename.startswith("figures/")]
        assert len(fig_members) == 1
        assert zf.read(fig_members[0]) == _PNG_1X1

    # Fast manifest/index inspection.
    info = inspect_archive(corpus_path)
    assert info.papers == 70
    assert info.blocks == 2
    assert info.figures == 1
    assert list_paper_ids_from_archive(corpus_path) == [p["paper_id"] for p in papers]

    # Single-paper read without paper_id on multi-paper archive fails clearly.
    with pytest.raises(ValueError, match="70 papers"):
        read_archive(corpus_path)

    # Random-access read from block 0 and block 1 matches exact canonical JSON (including PNG data URI!).
    p0 = read_archive(corpus_path, paper_id="paper-000", verify=True)
    p69 = read_archive(corpus_path, paper_id="paper-069", verify=True)
    assert canonical_json_bytes(p0) == canonical_json_bytes(papers[0])
    assert canonical_json_bytes(p69) == canonical_json_bytes(papers[69])
    assert p69["figure"][0]["image"] == _PNG_DATA_URI

    # Full streaming iteration preserves order and exact content.
    streamed = list(iter_archive(corpus_path, verify=True))
    assert [d["paper_id"] for d in streamed] == [p["paper_id"] for p in papers]
    assert canonical_json_bytes(streamed[42]) == canonical_json_bytes(papers[42])


# ── 3. Integrity & security verification ────────────────────────────────


def test_archive_detects_tampering_and_rejects_non_stored_zip(tmp_path: Path):
    p1 = _make_payload("tamper-1", with_image=True)
    orig = tmp_path / "orig.bibr"
    write_archive([p1], orig)

    # Tamper with figure blob bytes -> ArchiveIntegrityError!
    tampered_fig = tmp_path / "tampered_fig.bibr"
    with (
        zipfile.ZipFile(orig, "r") as zin,
        zipfile.ZipFile(tampered_fig, "w", zipfile.ZIP_STORED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename.startswith("figures/"):
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            zout.writestr(info.filename, data)
    with pytest.raises(ArchiveIntegrityError, match="SHA-256"):
        read_archive(tampered_fig, verify=True)

    # Tamper with paper block bytes -> ArchiveIntegrityError!
    tampered_blk = tmp_path / "tampered_blk.bibr"
    with (
        zipfile.ZipFile(orig, "r") as zin,
        zipfile.ZipFile(tampered_blk, "w", zipfile.ZIP_STORED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename == "papers/00000.jsonl.zst":
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            zout.writestr(info.filename, data)
    with pytest.raises(ArchiveIntegrityError, match="SHA-256"):
        read_archive(tampered_blk, verify=True)

    # Reject ZIP_DEFLATED member (only ZIP_STORED permitted).
    deflated = tmp_path / "deflated.bibr"
    with (
        zipfile.ZipFile(orig, "r") as zin,
        zipfile.ZipFile(deflated, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info))
    assert not is_bibr_archive(deflated)
    with pytest.raises(ArchiveError, match="unsupported ZIP compression"):
        read_archive(deflated, verify=True)


# ── 4. Sharded archive writer, batch publication & artifact sink ────────


def test_sharded_archive_writer_batch_publisher_and_reconcile(tmp_path: Path):
    out_dir = tmp_path / "batch_out"
    shards_dir = out_dir / SHARDS_DIRNAME
    ledger = Ledger(out_dir / "outcomes.jsonl")

    p1 = _make_payload("p1", title="First")
    p2 = _make_payload("p2", title="Second")
    p2_v2 = _make_payload("p2", title="Second Updated")
    p3 = _make_payload("p3", title="Third")

    verdicts: list[dict] = []
    writer = ShardedArchiveWriter(shards_dir, shard_size=2)
    pub = ShardPublisher(writer, ledger, verdicts.append)

    pub.add(p1, {"paper_id": "p1", "run_id": "r1", "attempt": 1, "status": "ok", "path": "p1.pdf"})
    pub.add(p2, {"paper_id": "p2", "run_id": "r1", "attempt": 1, "status": "ok", "path": "p2.pdf"})
    # Shard 1 committed after 2 papers!
    assert (shards_dir / "part-00001.bibr").is_file()
    assert len(verdicts) == 2
    assert "shard_bytes" in verdicts[0] and "shard_mtime_ns" in verdicts[0]

    pub.add(p3, {"paper_id": "p3", "run_id": "r1", "attempt": 1, "status": "ok", "path": "p3.pdf"})
    report = pub.close()
    assert report is not None and report.papers == 3
    assert (shards_dir / "part-00002.bibr").is_file()

    # Layout guard recognizes "bibr" and refuses conflicting format.
    check_layout(out_dir, "bibr", tables=True)
    with pytest.raises(ValueError, match="bibr"):
        check_layout(out_dir, "parquet", tables=True)

    # Reconcile finds all 3 papers intact.
    recovered, missing = reconcile(ledger, ledger.read(), "bibr")
    assert recovered == []
    assert missing == set()

    # Resume + overwrite p2 in shard 3 -> newest version wins!
    with ShardedArchiveWriter(shards_dir, shard_size=2) as w2:
        w2.add(p2_v2)
    assert (shards_dir / "part-00003.bibr").is_file()
    assert canonical_json_bytes(read_archive(shards_dir, "p2")) == canonical_json_bytes(p2_v2)
    latest = {d["paper_id"]: d for d in iter_archive(shards_dir, latest_only=True)}
    assert set(latest) == {"p1", "p2", "p3"}
    assert latest["p2"]["metadata"]["title"] == "Second Updated"

    # Simulated crash recovery: pending entry for a missing shard 4 gets reconciled as failed/missing.
    pending_log = Ledger(out_dir / ".batch-pending")
    pending_log.append(
        {
            "paper_id": "p4",
            "run_id": "r2",
            "attempt": 1,
            "shard_index": 4,
            "status": "pending",
            "path": "p4.pdf",
        }
    )
    recovered2, missing2 = reconcile(ledger, ledger.read(), "bibr")
    assert missing2 == {"p4"}
    assert len(recovered2) == 1 and recovered2[0]["status"] == "failed"


def test_local_artifact_sink_archive_checkpoint_and_sidecar_recognition(tmp_path: Path):
    from types import SimpleNamespace

    p = _make_payload("sink-1")
    dest = tmp_path / "study.bibr"
    sink = LocalArtifactSink(dest, archive_profile="core", archive_compression_level=9)
    fs = SimpleNamespace(path=tmp_path / "study.pdf", artifact_disposition=None, core_sha256=None)

    core_sha = sink.write_core(fs, p)
    assert core_sha == compute_export_sha256(p)
    assert (tmp_path / "study.core.bibr").is_file()
    # Core checkpoint stays 100% lossless full profile for enrichment replay!
    assert canonical_json_bytes(sink.read_core(fs)) == canonical_json_bytes(p)

    sink.materialize(fs, p)
    assert dest.is_file()
    assert inspect_archive(dest).profile == "core"

    # Sidecar detection recognizes .bibr receipts, enrichment, and .core.bibr!
    receipt = tmp_path / "study.bibr.receipt.json"
    receipt.write_text("{}", encoding="utf-8")
    assert chew_export_of(receipt) == dest
    assert chew_export_of(tmp_path / "study.bibr.enrichment.json") == dest
    assert chew_export_of(tmp_path / "study.core.bibr") == dest


# ── 5. CLI & Python API end-to-end ──────────────────────────────────────


def test_cli_pack_export_json_inspect_tables_references_and_api(tmp_path: Path, capsys):
    p1 = _make_payload("p1", title="Alpha Study")
    p2 = _make_payload("p2", title="Beta Study")
    parser = _build_parser()

    # Write initial JSON directory + Parquet tables + JSONL shards.
    json_dir = tmp_path / "json_in"
    json_dir.mkdir()
    (json_dir / "p1.json").write_text(json.dumps(p1), encoding="utf-8")
    (json_dir / "p2.json").write_text(json.dumps(p2), encoding="utf-8")

    # 1. `bibr pack` from JSON directory -> single multi-paper .bibr archive.
    packed = tmp_path / "corpus.bibr"
    assert run_pack(parser.parse_args(["pack", str(json_dir), "-o", str(packed)])) == 0
    assert packed.is_file()
    capsys.readouterr()

    # 2. `bibr pack` from Parquet tables and from JSONL+Zstd shards.
    tables_in = tmp_path / "tables_in"
    write_tables([p1, p2], tables_in)
    packed_from_pq = tmp_path / "from_pq.bibr"
    assert run_pack(parser.parse_args(["pack", str(tables_in), "-o", str(packed_from_pq)])) == 0
    assert list_paper_ids_from_archive(packed_from_pq) == ["p1", "p2"]

    jsonl_dir = tmp_path / "jsonl_in"
    with ShardedJsonlZstWriter(jsonl_dir, shard_size=10) as jw:
        jw.add(p1)
        jw.add(p2)
    packed_from_jsonl = tmp_path / "from_jsonl.bibr"
    assert (
        run_pack(
            parser.parse_args(
                ["pack", str(jsonl_dir), "-o", str(packed_from_jsonl), "--profile", "core"]
            )
        )
        == 0
    )
    assert inspect_archive(packed_from_jsonl).profile == "core"
    capsys.readouterr()

    # 3. `bibr export-json` from .bibr (single paper to stdout, and full directory).
    assert (
        run_export_json(
            parser.parse_args(["export-json", str(packed), "--paper-id", "p2", "-o", "-"])
        )
        == 0
    )
    assert canonical_json_bytes(json.loads(capsys.readouterr().out)) == canonical_json_bytes(p2)

    unpacked_dir = tmp_path / "unpacked"
    assert (
        run_export_json(parser.parse_args(["export-json", str(packed), "-o", str(unpacked_dir)]))
        == 0
    )
    capsys.readouterr()
    assert canonical_json_bytes(
        json.loads((unpacked_dir / "p1.json").read_text(encoding="utf-8"))
    ) == canonical_json_bytes(p1)

    # 4. `bibr inspect` on multi-paper .bibr (index view), --paper-id view, and single-paper .bibr.
    assert run_inspect(str(packed)) == 0
    out_multi = capsys.readouterr().out
    assert "Papers: 2" in out_multi and "Alpha Study" in out_multi

    assert run_inspect(str(packed), paper_id="p2") == 0
    out_single_id = capsys.readouterr().out
    assert "Title: Beta Study" in out_single_id and "Content SHA-256:" in out_single_id

    single_bibr = tmp_path / "single.bibr"
    Result(p1).save(single_bibr)
    assert run_inspect(str(single_bibr)) == 0
    out_single = capsys.readouterr().out
    assert "Title: Alpha Study" in out_single and "Archive" in out_single

    # 5. `bibr tables` (with --compression-level) and `bibr references` reading .bibr directly!
    rebuilt_tables = tmp_path / "tables_from_bibr"
    assert (
        run_tables(
            parser.parse_args(
                ["tables", str(packed), "-o", str(rebuilt_tables), "--compression-level", "9"]
            )
        )
        == 0
    )
    assert read_paper_from_tables(rebuilt_tables, "p1") == p1
    assert read_paper_from_tables(rebuilt_tables, "p2") == p2
    pf = pq.ParquetFile(rebuilt_tables / "paper.parquet")
    assert pf.metadata.row_group(0).column(0).compression == "ZSTD"

    refs_bib = tmp_path / "refs.bib"
    assert run_references(parser.parse_args(["references", str(packed), "-o", str(refs_bib)])) == 0
    assert refs_bib.is_file() and len(refs_bib.read_text(encoding="utf-8")) > 0

    # 6. Python API: Result.save / Result.load + top-level bibr.* helpers.
    loaded_single = Result.load(single_bibr)
    assert canonical_json_bytes(loaded_single.data) == canonical_json_bytes(p1)
    loaded_multi = Result.load(packed, paper_id="p2")
    assert canonical_json_bytes(loaded_multi.data) == canonical_json_bytes(p2)
    assert canonical_json_bytes(bibr.read_archive(packed, "p1")) == canonical_json_bytes(p1)
    assert len(list(bibr.iter_archive(packed))) == 2

    # 7. Batch chew -o corpus.bibr path helpers treat .bibr as a single file, not a directory!
    bundle_target = tmp_path / "nested" / "bundle.bibr"
    assert _output_path_problem(str(bundle_target), is_batch=True) is None
    prepared = _prepare_output_path(str(bundle_target), is_batch=True)
    assert prepared == bundle_target
    assert bundle_target.parent.is_dir() and not bundle_target.is_dir()

    # 8. `_write_chunk_results` streams 2+ papers directly into one ArchiveWriter bundle.
    from types import SimpleNamespace

    from rich.console import Console

    from bibr.local.cli.process import _write_chunk_results

    bundle_out = tmp_path / "chew_bundle.bibr"
    states = [
        SimpleNamespace(
            path=tmp_path / "p1.pdf",
            error=None,
            artifact_sink=None,
            core_sha256=None,
            manifest_output_path=None,
            result_json=p1,
        ),
        SimpleNamespace(
            path=tmp_path / "p2.pdf",
            error=None,
            artifact_sink=None,
            core_sha256=None,
            manifest_output_path=None,
            result_json=p2,
        ),
    ]
    with ArchiveWriter(bundle_out) as aw:
        proc, errs = _write_chunk_results(
            states,
            output_path=bundle_out,
            json_kwargs={},
            console=Console(quiet=True),
            is_batch=True,
            total_files=2,
            total_t0=0.0,
            archive_writer=aw,
        )
    assert (proc, errs) == (2, 0)
    assert canonical_json_bytes(read_archive(bundle_out, "p1")) == canonical_json_bytes(p1)
    assert canonical_json_bytes(read_archive(bundle_out, "p2")) == canonical_json_bytes(p2)


def test_hostile_columnar_bounds_indices_duplicate_zip_and_missing_hashes(tmp_path: Path):
    # 1. Columnar bomb (huge n) rejected before allocation.
    bomb = {
        "$v": 1,
        "$t": ["text"],
        "p": {"text": {"$c": 1, "n": 20_000_000, "k": ["a"], "d": {"a": ["c", 1]}}},
    }
    with pytest.raises(ValueError, match="row count|cell"):
        decode_paper(bomb)

    # 2. Negative, duplicate, bool, and out-of-bounds indices rejected.
    for bad_idx in ([-1], [1, 1], [True], [4]):
        bad_sp = {
            "$v": 1,
            "$t": ["text"],
            "p": {
                "text": {
                    "$c": 1,
                    "n": 4,
                    "k": ["a"],
                    "d": {"a": ["sp", 0, bad_idx, [1] * len(bad_idx)]},
                }
            },
        }
        with pytest.raises(ValueError):
            decode_paper(bad_sp)

    # 3. Negative/duplicate $b figure row_idx rejected.
    bad_fig = {
        "$v": 1,
        "$b": [[-1, "figures/a.png", "image/png"]],
        "p": {"figure": [{"image": None}]},
    }
    with pytest.raises(ValueError, match="figure row index"):
        decode_paper(bad_fig, blobs={"figures/a.png": b"x"})

    # 4. Out-of-bounds dslice rejected.
    bad_slice = {
        "$v": 1,
        "$t": ["xref"],
        "p": {
            "text": [{"text_id": 1, "text": "short"}],
            "xref": {
                "$c": 1,
                "n": 1,
                "k": ["text_id", "start", "end", "contents"],
                "d": {
                    "text_id": ["c", 1],
                    "start": ["c", 0],
                    "end": ["c", 99],
                    "contents": ["dslice", "text_id", "start", "end", True, []],
                },
            },
        },
    }
    with pytest.raises(ValueError, match="dslice bounds"):
        decode_paper(bad_slice)

    # 5. Duplicate ZIP members rejected cleanly.
    dup_zip = tmp_path / "dup.bibr"
    with zipfile.ZipFile(dup_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("mimetype", ARCHIVE_MIMETYPE)
        zf.writestr("manifest.json", "{}")
        zf.writestr("manifest.json", "{}")
    with pytest.raises(ArchiveError, match="Duplicate ZIP member"):
        inspect_archive(dup_zip)

    # 6. Directory path refused cleanly by ArchiveWriter.
    with pytest.raises(IsADirectoryError):
        ArchiveWriter(tmp_path)


# ── Folders of results, single bad papers and repeated runs ─────────────


def _chew_result(folder: Path, name: str, *, before: dict, after: dict) -> None:
    """What ``bibr chew -o <folder>/<name>`` leaves: result, checkpoint and receipt."""
    from types import SimpleNamespace

    from bibr.pipeline.artifacts import RunState

    fs = SimpleNamespace(artifact_disposition=None, core_sha256="0" * 64, path=folder / "p.pdf")
    sink = LocalArtifactSink(folder / name)
    sink.write_core(fs, before)
    sink.materialize(fs, after)
    sink.record(fs, RunState.CORE_WRITTEN)


def _titles(files: list[Path]) -> list[str]:
    from bibr.export.tables import _payloads

    return [payload["metadata"]["title"] for _, payload, _ in _payloads(files) if payload]


def test_a_folder_gives_the_result_and_not_the_checkpoint(tmp_path: Path, capsys):
    before, after = _make_payload("p", title="Before"), _make_payload("p", title="After")
    _chew_result(tmp_path, "p.bibr", before=before, after=after)
    assert (tmp_path / "p.core.bibr").is_file()

    assert _titles(export_files([str(tmp_path)])[0]) == ["After"]
    assert read_archive(tmp_path)["metadata"]["title"] == "After"
    assert [doc["metadata"]["title"] for doc in iter_archive(tmp_path)] == ["After"]
    args = _build_parser().parse_args(["export-json", str(tmp_path), "-o", "-"])
    assert run_export_json(args) == 0
    assert json.loads(capsys.readouterr().out)["metadata"]["title"] == "After"
    # Named on its own, the checkpoint can still be read.
    assert _titles([tmp_path / "p.core.bibr"]) == ["Before"]


def test_exports_in_subfolders_are_read(tmp_path: Path):
    for folder, name in (("", "one"), ("sub", "two")):
        with ShardedJsonlZstWriter(tmp_path / "jsonl" / folder) as writer:
            writer.add(_make_payload(name, title=name))
        write_archive(
            [_make_payload(name, title=name)], tmp_path / "bibr" / folder / f"{name}.bibr"
        )

    for kind in ("jsonl", "bibr"):
        assert sorted(_titles(export_files([str(tmp_path / kind)])[0])) == ["one", "two"]


def test_other_json_does_not_hide_the_papers_of_a_batch(tmp_path: Path):
    paper = _make_payload("p", title="Paper")
    with ShardedArchiveWriter(tmp_path / "bibr" / "shards") as writer:
        writer.add(paper)
    write_tables([paper], tmp_path / "parquet" / "tables")
    for root in ("bibr", "parquet"):
        (tmp_path / root / "run_info.json").write_text("{}", encoding="utf-8")
        (tmp_path / root / "report.json").write_text('{"total": 1}', encoding="utf-8")
        files, _ = export_files([str(tmp_path / root)], allow_tables_dir=True)
        assert _titles(files) == ["Paper"]


def test_two_kinds_of_exports_in_a_folder_are_refused(tmp_path: Path):
    """Reading both would count most papers twice, reading one would lose some."""
    (tmp_path / "a.json").write_text(json.dumps(_make_payload("a")), encoding="utf-8")
    write_archive([_make_payload("b")], tmp_path / "b.bibr")

    with pytest.raises(ValueError, match="found .bibr archives and JSON exports"):
        export_files([str(tmp_path)])
    files, _ = export_files([str(tmp_path / "a.json"), str(tmp_path / "b.bibr")])
    assert len(_titles(files)) == 2


def test_pack_replaces_its_archive_inside_the_packed_folder(tmp_path: Path):
    json_dir, batch = tmp_path / "json", tmp_path / "batch"
    json_dir.mkdir()
    with ShardedArchiveWriter(batch / "shards") as writer:
        writer.add(_make_payload("p", title="Old"))
    for title in ("Old", "New"):
        paper = _make_payload("p", title=title)
        (json_dir / "p.json").write_text(json.dumps(paper), encoding="utf-8")
        with ShardedArchiveWriter(batch / "shards") as writer:
            writer.add(paper)
        for source, out in ((json_dir, json_dir / "all.bibr"), (batch, batch / "shards/x.bibr")):
            assert write_archive([source], out).papers == 1
            assert read_archive(out)["metadata"]["title"] == title


def test_a_paper_that_cannot_be_stored_fails_alone(tmp_path: Path):
    from types import SimpleNamespace

    from rich.console import Console

    from bibr.local.cli.process import _write_chunk_results

    bad = _make_payload("bad")
    bad["source"]["file_name"] = "caf\udce9.pdf"  # a file name that is not UTF-8

    verdicts: list[dict] = []
    ledger = Ledger(tmp_path / "batch" / "outcomes.jsonl")
    publisher = ShardPublisher(
        ShardedArchiveWriter(tmp_path / "batch" / SHARDS_DIRNAME), ledger, verdicts.append
    )
    for paper in (_make_payload("a"), bad, _make_payload("b")):
        entry = {"run_id": "r", "attempt": 1, "status": "ok", "path": "x.pdf"}
        publisher.add(paper, {"paper_id": paper["paper_id"], **entry})
    publisher.close()
    assert {v["paper_id"]: v["status"] for v in verdicts} == {"a": "ok", "bad": "failed", "b": "ok"}

    states = [
        SimpleNamespace(path=tmp_path / f"{paper['paper_id']}.pdf", error=None, result_json=paper)
        for paper in (_make_payload("a"), bad, _make_payload("b"))
    ]
    with ArchiveWriter(tmp_path / "bundle.bibr") as writer:
        counts = _write_chunk_results(
            states,
            output_path=tmp_path / "bundle.bibr",
            json_kwargs={},
            console=Console(quiet=True),
            is_batch=True,
            total_files=3,
            total_t0=0.0,
            archive_writer=writer,
        )
    assert counts == (2, 1)
    assert list_paper_ids_from_archive(tmp_path / "bundle.bibr") == ["a", "b"]


@pytest.mark.parametrize(
    ("keys", "columns"),
    [
        (["url"], {"url": ["c", "x" * 5_000]}),
        (["url"], {"url": ["c", ["x" * 5_000]]}),
        (["url"], {"url": ["sp", "x" * 5_000, [], []]}),
        (["text_id", "caption"], {"text_id": ["c", 1], "caption": ["dref", "text_id", True, []]}),
        (
            ["text_id", "start", "end", "contents"],
            {
                "text_id": ["c", 1],
                "start": ["c", 0],
                "end": ["c", 5_000],
                "contents": ["dslice", "text_id", "start", "end", True, []],
            },
        ),
    ],
)
def test_text_that_rows_repeat_has_a_limit(keys, columns):
    """200,000 rows of 5,000 characters fit into a few bytes and decode to one gigabyte."""
    record = {
        "$v": 1,
        "$t": ["url"],
        "p": {
            "text": [{"text_id": 1, "text": "x" * 5_000}],
            "url": {"$c": 1, "n": 200_000, "k": keys, "d": columns},
        },
    }
    with pytest.raises(ValueError, match="repeats more than"):
        decode_paper(record)

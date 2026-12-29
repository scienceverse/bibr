"""A partition's paper file commits all of that version's child rows, even empty ones."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bibr.export import tables
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import (
    StreamingTablesWriter,
    iter_papers_from_tables,
    list_paper_ids_from_tables,
    read_paper_from_tables,
    write_tables,
)
from tests.export.conftest import _demo_paper


def _paper(pid: str, *, reduced: bool = False) -> dict:
    paper = _demo_paper(with_refs=not reduced)
    if reduced:
        paper.metadata.title = "Updated"
        paper.contents.links.clear()
        paper.contents.figures.clear()
    else:
        paper.contents.figures[0].image_b64 = "aW1hZ2U="
    return {**_export_paper_payload(paper), "paper_id": pid}


def test_newest_paper_part_owns_even_empty_child_tables(tmp_path: Path):
    old = _paper("replaced")
    new = _paper("replaced", reduced=True)
    untouched = _paper("untouched")
    added = _paper("added")
    for key in ("bib", "bib_match", "bib_author", "url", "figure"):
        assert old[key] and not new[key]
    with StreamingTablesWriter(tmp_path, papers_per_shard=2, allow_duplicate_ids=True) as writer:
        for paper in (old, untouched, new, added):
            writer.add(paper)

    assert read_paper_from_tables(tmp_path, "replaced") == new
    bulk = list(iter_papers_from_tables(tmp_path))
    assert len(bulk) == 3
    assert {p["paper_id"]: p for p in bulk} == {
        "untouched": untouched,
        "replaced": new,
        "added": added,
    }
    assert tables.latest_paper_shards(tmp_path) == {"replaced": 2, "untouched": 1, "added": 2}


def test_unpublished_child_parts_never_override_committed_version(tmp_path: Path, monkeypatch):
    original = _paper("p")
    replacement = _paper("p")
    replacement["bib"][0]["title"] = "Uncommitted"
    writer = StreamingTablesWriter(tmp_path, papers_per_shard=1, allow_duplicate_ids=True)
    writer.add(original)
    rename = os.replace

    def interrupt(src, dst):
        if Path(dst).parent.name == "paper":
            # At this point all child files are visible to a raw scan.
            assert (tmp_path / "bib" / "part-00002.parquet").is_file()
            assert read_paper_from_tables(tmp_path, "p") == original
            assert list(iter_papers_from_tables(tmp_path)) == [original]
            raise OSError("failed to publish parent")
        rename(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="failed to publish parent"):
            writer.add(replacement)

    assert read_paper_from_tables(tmp_path, "p") == original
    assert list(iter_papers_from_tables(tmp_path)) == [original]
    assert writer.pending_count == 0
    assert writer.shard_index == 3
    assert not list(tmp_path.glob("*/part-00002.parquet"))
    report = writer.close()
    assert report.papers == report.shards == report.rows["bib"] == 1


def test_part_files_are_on_disk_before_they_get_their_names(tmp_path: Path, monkeypatch):
    fsync, rename = os.fsync, os.replace
    synced: set[int] = set()

    def record(fd):
        fsync(fd)
        synced.add(os.fstat(fd).st_ino)

    def require_sync(src, dst):
        assert os.stat(src).st_ino in synced, f"{dst} published before it was synced"
        rename(src, dst)

    monkeypatch.setattr(os, "fsync", record)
    monkeypatch.setattr(os, "replace", require_sync)
    with StreamingTablesWriter(tmp_path) as writer:
        writer.add(_paper("p"))
    assert tables.latest_paper_shards(tmp_path) == {"p": 1}


def test_missing_child_part_does_not_fall_back_to_old_version(tmp_path: Path):
    original = _paper("p")
    unaffected = _paper("q")
    replacement = _paper("p", reduced=True)
    with StreamingTablesWriter(tmp_path, papers_per_shard=2, allow_duplicate_ids=True) as writer:
        writer.add(original)
        writer.add(unaffected)
        writer.add(replacement)
    (tmp_path / "bib" / "part-00002.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="bib.*part-00002"):
        read_paper_from_tables(tmp_path, "p")
    with pytest.raises(FileNotFoundError, match="bib.*part-00002"):
        list(iter_papers_from_tables(tmp_path))
    assert read_paper_from_tables(tmp_path, "q") == unaffected
    assert tables.latest_paper_shards(tmp_path, skip_incomplete=True) == {"q": 1}

    # A later repair completely supersedes the damaged part.
    with StreamingTablesWriter(tmp_path) as writer:
        writer.add(replacement)
    assert read_paper_from_tables(tmp_path, "p") == replacement
    assert tables.latest_paper_shards(tmp_path) == {"p": 3, "q": 1}


def test_duplicate_ids_require_distinct_parts(tmp_path: Path):
    original = _paper("p")
    replacement = _paper("p", reduced=True)
    with StreamingTablesWriter(tmp_path, allow_duplicate_ids=True) as writer:
        writer.add(original)
        with pytest.raises(ValueError, match="same shard"):
            writer.add(replacement)
        assert writer.commit_shard() == 1
        writer.add(replacement)
    assert list(iter_papers_from_tables(tmp_path)) == [replacement]

    # A pre-fix part may already contain duplicate parent IDs. Its child
    # versions cannot be disambiguated.
    path = tmp_path / "paper" / "part-00002.parquet"
    rows = pq.read_table(path)
    pq.write_table(pa.concat_tables([rows, rows]), path)
    with pytest.raises(ValueError, match="duplicate paper_id"):
        read_paper_from_tables(tmp_path, "p")
    with pytest.raises(ValueError, match="duplicate paper_id"):
        list(iter_papers_from_tables(tmp_path))
    assert tables.latest_paper_shards(tmp_path, skip_incomplete=True) == {}


@pytest.mark.parametrize("bad_column", ["completed_at", "score"])
def test_conversion_rolls_back_every_column_and_allows_retry(tmp_path: Path, bad_column: str):
    first = _paper("first")
    second = _paper("second", reduced=True)
    bad = _paper("second")
    if bad_column == "completed_at":
        bad["extraction"]["completed_at"] = "not a timestamp"
    else:
        bad["bib_match"][0]["score"] = "not a number"

    with StreamingTablesWriter(tmp_path) as writer:
        writer.add(first)
        with pytest.raises(ValueError, match="paper_id second"):
            writer.add(bad)
        assert writer.pending_count == 1
        writer.add(second)
    assert list(iter_papers_from_tables(tmp_path)) == [first, second]


def test_only_failed_conversions_leave_no_staging_or_empty_part(tmp_path: Path):
    bad = _paper("bad")
    bad["extraction"]["completed_at"] = "not a timestamp"
    writer = StreamingTablesWriter(tmp_path)
    with pytest.raises(ValueError, match="paper_id bad"):
        writer.add(bad)
    assert writer.commit_shard() is None
    report = writer.close()
    assert report.papers == report.shards == 0
    assert not list(tmp_path.iterdir())


def test_failed_row_group_flush_discards_shard_before_next_add(tmp_path: Path, monkeypatch):
    first = _paper("first")
    second = _paper("second")
    writer = StreamingTablesWriter(tmp_path, papers_per_shard=10)
    flush = tables._Table.flush

    def fail_paper_flush(table):
        if table.name == "paper":
            raise OSError("row group failure")
        flush(table)

    with monkeypatch.context() as patch:
        patch.setattr(tables, "_ROWS_PER_ROW_GROUP", 2)
        patch.setattr(tables._Table, "flush", fail_paper_flush)
        writer.add(first)
        with pytest.raises(ValueError, match="row group failure"):
            writer.add(second)
    assert writer.pending_count == 0
    assert writer.shard_index == 2
    assert not list(tmp_path.glob(".bibr-shard-*"))
    writer.add(first)
    report = writer.close()
    assert report.papers == report.rows["paper"] == report.shards == 1
    assert list(iter_papers_from_tables(tmp_path)) == [first]


def test_flat_and_partitioned_tables_cannot_shadow_each_other(tmp_path: Path):
    flat = tmp_path / "flat"
    partitioned = tmp_path / "partitioned"
    write_tables([_paper("a")], flat)
    with StreamingTablesWriter(partitioned) as writer:
        writer.add(_paper("b"))
    with pytest.raises(ValueError, match="flat"):
        StreamingTablesWriter(flat)
    with pytest.raises(ValueError, match="partitioned"):
        write_tables([_paper("a")], partitioned)
    assert tables.latest_paper_shards(flat) == {"a": 0}
    assert list_paper_ids_from_tables(partitioned) == ["b"]

    (flat / "paper.parquet").rename(partitioned / "paper.parquet")
    with pytest.raises(ValueError, match="flat.*partitioned"):
        list_paper_ids_from_tables(partitioned)
    with pytest.raises(ValueError, match="flat.*partitioned"):
        read_paper_from_tables(partitioned, "a")
    with pytest.raises(ValueError, match="flat.*partitioned"):
        list(iter_papers_from_tables(partitioned))


def test_jsonl_zst_shards_deduplicate_latest_wins_in_tables_and_references(tmp_path: Path):
    from bibr.export.citations import write_references
    from bibr.export.corpus import ShardedJsonlZstWriter
    from bibr.local.cli.tables import export_files

    batch_root = tmp_path / "batch"
    shards = batch_root / "shards"
    v1 = _paper("dup", reduced=False)
    v1["metadata"]["title"] = "Version 1"
    v2 = _paper("dup", reduced=True)
    v2["metadata"]["title"] = "Version 2"
    with ShardedJsonlZstWriter(shards, shard_size=1) as writer:
        writer.add(v1)
        writer.add(v2)

    files, missing = export_files([str(batch_root)], allow_tables_dir=True)
    assert missing == []
    assert files == [shards]

    out_tables = tmp_path / "flat_out"
    report = write_tables(files, out_tables, require_exports=True)
    assert report.papers == 1
    rebuilt = read_paper_from_tables(out_tables, "dup")
    assert rebuilt["metadata"]["title"] == "Version 2"
    assert rebuilt["bib"] == []

    ref_report = write_references(files, tmp_path / "refs.bib", format="bibtex")
    assert ref_report.papers == 1
    assert ref_report.references == 0

    # Mixed legacy batch root holding both tables/ and shards/ is rejected loudly.
    write_tables([v2], batch_root / "tables")
    with pytest.raises(ValueError, match="Multiple corpora"):
        export_files([str(batch_root)], allow_tables_dir=True)


def test_flat_write_tables_commits_paper_last_and_commit_shard_fsyncs_dirs(
    tmp_path: Path, monkeypatch
):
    import os

    import bibr.local.artifacts as artifacts_mod

    replaced: list[str] = []
    real_replace = os.replace

    def track_replace(src, dst):
        replaced.append(Path(dst).name)
        return real_replace(src, dst)

    flat = tmp_path / "flat"
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", track_replace)
        write_tables([_paper("a")], flat)
    assert replaced[-1] == "paper.parquet"

    synced_dirs: list[str] = []

    def track_fsync_dir(path: Path) -> None:
        synced_dirs.append(path.name)

    part_dir = tmp_path / "part"
    with monkeypatch.context() as patch:
        patch.setattr(artifacts_mod, "_fsync_directory", track_fsync_dir)
        with StreamingTablesWriter(part_dir, papers_per_shard=1) as writer:
            writer.add(_paper("b"))
    assert synced_dirs[-1] == "paper"
    assert len(synced_dirs) == len(tables.TABLES) + 1

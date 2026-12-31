"""``bibr.write_tables`` and ``bibr.write_references`` take one result, one file or one folder as it is."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import bibr
from bibr.api import Result
from bibr.export.citations import write_references
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import write_tables
from tests.export.conftest import _demo_paper


def _export(pid: str = "a") -> dict:
    return {**_export_paper_payload(_demo_paper(with_refs=True)), "paper_id": pid}


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "a.json"
    path.write_text(json.dumps(_export()), encoding="utf-8")
    return path


@pytest.mark.parametrize("kind", ["name", "path", "dict", "result"])
def test_one_result_needs_no_list(kind, file, tmp_path):
    source = {"name": str(file), "path": file, "dict": _export(), "result": Result(_export())}[kind]
    report = write_tables(source, tmp_path / "tables")
    assert (report.papers, report.skipped) == (1, ())
    assert write_references(source, tmp_path / "references.bib", format="bibtex").papers == 1


def test_a_folder_stands_for_the_results_in_it(file, tmp_path):
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "b.json").write_text(json.dumps(_export("b")), encoding="utf-8")
    # What a run writes beside its results is not a result.
    (tmp_path / "a.json.receipt.json").write_text("{}", encoding="utf-8")
    for source in (tmp_path, str(tmp_path), [tmp_path]):
        report = bibr.write_tables(source, tmp_path.parent / f"{tmp_path.name}-tables")
        assert (report.papers, report.skipped) == (2, ())


def test_a_folder_without_results_says_so(tmp_path):
    (tmp_path / "notes").mkdir()
    report = write_tables(tmp_path / "notes", tmp_path / "tables")
    assert report.papers == 0
    assert report.skipped == ((str(tmp_path / "notes"), "no bibr results in this folder"),)


def test_a_name_that_is_no_file_is_named_in_the_report(tmp_path):
    report = write_tables(str(tmp_path / "missing.json"), tmp_path / "tables")
    ((source, reason),) = report.skipped
    assert source == str(tmp_path / "missing.json")
    assert "No such file" in reason


def test_batch_folders_in_all_formats_read_with_ledger_files_present(tmp_path):
    """Batch output folders hold outcomes.jsonl and runs.jsonl alongside results.

    write_tables, write_references and write_archive must read the actual exports
    in every batch format rather than treating the ledger files as empty JSONL shards.
    """
    from bibr.export.archive import write_archive
    from bibr.export.corpus import ShardedJsonlZstWriter
    from bibr.export.tables import StreamingTablesWriter

    exp = _export("p1")

    def add_logs(folder: Path) -> None:
        (folder / "outcomes.jsonl").write_text(
            json.dumps({"paper_id": "p1", "status": "ok"}) + "\n", encoding="utf-8"
        )
        (folder / "runs.jsonl").write_text(json.dumps({"run_id": "r1"}) + "\n", encoding="utf-8")
        (folder / "run_info.json").write_text(json.dumps({"run_id": "r1"}), encoding="utf-8")

    # 1. Parquet batch folder (tables/)
    pq_dir = tmp_path / "out-pq"
    with StreamingTablesWriter(pq_dir / "tables", papers_per_shard=10) as writer:
        writer.add(exp)
    add_logs(pq_dir)

    # 2. JSON batch folder
    json_dir = tmp_path / "out-json"
    json_dir.mkdir()
    (json_dir / "p1.json").write_text(json.dumps(exp), encoding="utf-8")
    add_logs(json_dir)

    # 3. Sharded JSONL+Zst batch folder (shards/)
    zst_dir = tmp_path / "out-jsonl-zst"
    with ShardedJsonlZstWriter(zst_dir / "shards", shard_size=10) as writer:
        writer.add(exp)
    add_logs(zst_dir)

    # 4. Sharded .bibr batch folder (shards/)
    bibr_dir = tmp_path / "out-bibr"
    (bibr_dir / "shards").mkdir(parents=True)
    write_archive([exp], bibr_dir / "shards" / "part-00001.bibr")
    add_logs(bibr_dir)

    for idx, folder in enumerate((pq_dir, json_dir, zst_dir, bibr_dir)):
        for src in (folder, str(folder), [folder]):
            tag = f"{idx}-{type(src).__name__}"
            assert write_tables(src, tmp_path / f"t-{tag}").papers == 1
            assert write_references(src, tmp_path / f"r-{tag}.bib").papers == 1
            assert write_archive(src, tmp_path / f"a-{tag}.bibr").papers == 1


def test_empty_sources_never_overwrite_existing_tables_references_or_archive(tmp_path):
    """Existing outputs stay intact byte-for-byte when empty or failed inputs are passed."""
    from bibr.api import ChewFailure
    from bibr.export.archive import write_archive
    from bibr.export.tables import NoExportsError

    exp = _export("p1")
    tables_dir = tmp_path / "tables"
    refs_file = tmp_path / "library.bib"
    archive_file = tmp_path / "corpus.bibr"

    write_tables([exp], tables_dir)
    write_references([exp], refs_file)
    write_archive([exp], archive_file)

    orig_parquet = (tables_dir / "paper.parquet").read_bytes()
    orig_refs = refs_file.read_bytes()
    orig_archive = archive_file.read_bytes()

    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    failed = [ChewFailure("bad.pdf", "OCR failed")]

    for bad_source in ([], failed, empty_dir, str(tmp_path / "missing.json")):
        with pytest.raises(NoExportsError):
            write_tables(bad_source, tables_dir)
        with pytest.raises(NoExportsError):
            write_references(bad_source, refs_file)
        with pytest.raises(NoExportsError):
            write_archive(bad_source, archive_file)

    assert (tables_dir / "paper.parquet").read_bytes() == orig_parquet
    assert refs_file.read_bytes() == orig_refs
    assert archive_file.read_bytes() == orig_archive

    # Explicit require_exports=False still allows intentional overwrite.
    assert write_tables([], tables_dir, require_exports=False).papers == 0
    assert write_references([], refs_file, require_exports=False).papers == 0
    assert write_archive([], archive_file, require_exports=False).papers == 0


@pytest.mark.parametrize("suffix", [".bib", ".ris", ".json"])
def test_zero_reference_paper_and_invalid_mapping_do_not_wipe_existing_bibliography(
    tmp_path, suffix
):
    """Default write_references refuses to overwrite an existing bibliography with 0 refs."""
    from bibr.export.tables import NoExportsError

    populated = _export("with-refs")
    no_refs = {**_export_paper_payload(_demo_paper(with_refs=False)), "paper_id": "no-refs"}
    target = tmp_path / f"refs{suffix}"

    # Fresh target with a 0-ref paper still succeeds.
    fresh = tmp_path / f"fresh{suffix}"
    fresh_report = write_references(no_refs, fresh)
    assert (fresh_report.papers, fresh_report.references) == (1, 0)
    assert fresh.exists()

    # Populated existing target is protected against 0-ref papers and invalid mappings.
    write_references(populated, target)
    original_bytes = target.read_bytes()
    assert len(original_bytes) > 10

    with pytest.raises(NoExportsError, match="no references found"):
        write_references(no_refs, target)
    assert target.read_bytes() == original_bytes

    for invalid_mapping in ({}, {"foo": "bar"}):
        with pytest.raises(NoExportsError):
            write_references(invalid_mapping, target)
        assert target.read_bytes() == original_bytes

    # Explicit require_exports=False intentionally replaces the existing file.
    opt_out = write_references(no_refs, target, require_exports=False)
    assert (opt_out.papers, opt_out.references) == (1, 0)
    assert target.read_bytes() != original_bytes


@pytest.mark.parametrize("suffix", [".bib", ".ris", ".json"])
def test_cli_references_does_not_overwrite_existing_bibliography_with_empty_output(
    tmp_path, suffix, capsys
):
    """`bibr references` CLI must not wipe an existing bibliography when inputs have 0 refs."""
    from types import SimpleNamespace

    from bibr.local.cli.references import run_references

    populated = _export("with-refs")
    no_refs = {**_export_paper_payload(_demo_paper(with_refs=False)), "paper_id": "no-refs"}
    no_refs_file = tmp_path / "no_refs.json"
    no_refs_file.write_text(json.dumps(no_refs), encoding="utf-8")

    # Fresh target succeeds cleanly.
    fresh = tmp_path / f"fresh{suffix}"
    assert (
        run_references(
            SimpleNamespace(
                inputs=[str(no_refs_file)],
                out=str(fresh),
                format=None,
                prefer="printed",
                no_check_note=False,
            )
        )
        == 0
    )
    assert fresh.exists()

    # Existing populated target is preserved and CLI exits non-zero explaining no references found.
    target = tmp_path / f"library{suffix}"
    write_references(populated, target)
    original_bytes = target.read_bytes()
    assert (
        run_references(
            SimpleNamespace(
                inputs=[str(no_refs_file)],
                out=str(target),
                format=None,
                prefer="printed",
                no_check_note=False,
            )
        )
        == 1
    )
    assert target.read_bytes() == original_bytes
    err = capsys.readouterr().err
    assert "no references found" in err
    assert "require_exports=False" not in err

    # Repeating an already-empty bibliography succeeds idempotently.
    assert write_references(no_refs, fresh).references == 0
    assert (
        run_references(
            SimpleNamespace(
                inputs=[str(no_refs_file)],
                out=str(fresh),
                format=None,
                prefer="printed",
                no_check_note=False,
            )
        )
        == 0
    )

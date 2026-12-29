"""``bibr tables``: write bibr JSON exports as Parquet tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.artifacts import chew_export_of
from bibr.local.cli import ui

_QUARANTINE_DIR = "_quarantine"
# JSON that bibr writes into a batch output directory beside the exports:
# ``bibr batch``'s run_info.json and the evaluation's validation_report.json.
# Skipped without a warning when they are not exports.
_OWN_NON_EXPORTS = frozenset({"run_info.json", "validation_report.json"})
_OWN_NON_EXPORT_JSONL = frozenset({"outcomes.jsonl", "runs.jsonl"})


def export_files(
    inputs: list[str], *, allow_tables_dir: bool = False
) -> tuple[list[Path], list[str]]:
    """Export files (``.json``, ``.jsonl.zst``, ``.jsonl``, explicit ``.bibr``)
    named in *inputs*, and inputs that do not exist.

    Directories are searched recursively, leaving out what ``bibr chew -o``
    writes beside each export and ``bibr batch``'s own ledger files. When a
    directory holds ``.bibr`` shards (or ``shards/*.bibr``) and no JSON exports,
    the shard directory is returned directly; when *allow_tables_dir* is true
    and a directory holds Parquet corpus tables (``paper.parquet`` or
    ``paper/``), the tables directory itself is returned as a source for
    :func:`bibr.export.tables._payloads`.
    """
    from bibr.export.archive import archive_files
    from bibr.export.corpus import jsonl_files
    from bibr.export.tables import PAPER_TABLE, _table_source_path

    files: list[Path] = []
    missing: list[str] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            if allow_tables_dir and _table_source_path(path, PAPER_TABLE) is not None:
                files.append(path)
                continue
            direct_json = [
                p
                for p in path.rglob("*.json")
                if not p.name.startswith(".")
                and _QUARANTINE_DIR not in p.relative_to(path).parts[:-1]
                and chew_export_of(p) is None
                and p.name not in _OWN_NON_EXPORTS
            ]
            has_tables_subdir = (path / "tables").is_dir() and _table_source_path(
                path / "tables", PAPER_TABLE
            ) is not None
            shards_subdir = path / "shards"
            has_jsonl_shards = shards_subdir.is_dir() and any(
                p.name not in _OWN_NON_EXPORT_JSONL for p in jsonl_files(shards_subdir)
            )
            has_archive_shards = shards_subdir.is_dir() and bool(archive_files(shards_subdir))
            has_shards_subdir = has_jsonl_shards or has_archive_shards
            has_direct_jsonl = any(p.name not in _OWN_NON_EXPORT_JSONL for p in jsonl_files(path))
            has_direct_archive = bool(archive_files(path))
            if not direct_json:
                if allow_tables_dir and has_tables_subdir and has_shards_subdir:
                    raise ValueError(
                        f"Multiple corpora at {path}: found both tables/ and shards/. "
                        "Pass one directory explicitly."
                    )
                if has_shards_subdir:
                    files.append(shards_subdir)
                    continue
                if has_direct_jsonl:
                    files.append(path)
                    continue
                if allow_tables_dir and has_tables_subdir:
                    files.append(path / "tables")
                    continue
                if has_direct_archive:
                    files.append(path)
                    continue
            found_in_dir: list[Path] = []
            for pattern in ("*.json", "*.jsonl.zst", "*.jsonl"):
                found_in_dir.extend(
                    p
                    for p in path.rglob(pattern)
                    if not p.name.startswith(".")
                    and _QUARANTINE_DIR not in p.relative_to(path).parts[:-1]
                    and chew_export_of(p) is None
                    and p.name not in _OWN_NON_EXPORT_JSONL
                )
            files.extend(sorted(found_in_dir))
        elif path.is_file():
            files.append(path)
        else:
            missing.append(raw)
    files = list(dict.fromkeys(files))
    found = set(files)
    return [f for f in files if chew_export_of(f) not in found], missing


def papers_given(files: list[Path]) -> tuple[list[Path], list[Path]]:
    """*files* split into the papers among them (a PDF, a DOCX, ...) and the rest."""
    from bibr.input.supported_files import SUPPORTED_EXTENSIONS

    papers = [f for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    return papers, [f for f in files if f not in papers]


def warn_papers(console: Any, papers: list[Path]) -> None:
    """Say that each of *papers* is a paper, not an export, and how to get one."""
    for paper in papers:
        ui.warn(
            console,
            f"{escape(paper.name)} is a paper, not a bibr export: run "
            f"bibr chew {escape(str(paper))} -o {escape(paper.stem)}.json first "
            f"and pass {escape(paper.stem)}.json",
        )


def warn_skipped(console: Any, skipped: Any) -> None:
    """Warn about each skipped input, except bibr's own files beside the exports."""
    for source, reason in skipped:
        if Path(str(source)).name in _OWN_NON_EXPORTS and str(reason).startswith(
            "not a bibr export"
        ):
            continue
        ui.warn(console, f"skipped {escape(str(source))}: {escape(str(reason))}")


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def report_tables(console: Any, report: Any) -> None:
    """One summary line per written run, plus the skipped inputs."""
    warn_skipped(console, report.skipped)
    table_rows = {name: n for name, n in report.rows.items() if name != "paper"}
    non_empty = sum(1 for n in table_rows.values() if n)
    kind = (
        f"{len(report.files)} Parquet tables ({plural(report.shards, 'shard')})"
        if getattr(report, "shards", 0)
        else f"{len(report.files)} Parquet files"
    )
    ui.ok(
        console,
        f"{plural(report.papers, 'paper')} {ui.ARROW} {escape(str(report.out_dir))}/ "
        f"({kind}, {non_empty} with rows)",
    )


def run_tables(args: Any) -> int:
    """Entry point for ``bibr tables``; returns the exit code."""
    from rich.console import Console

    from bibr.export.tables import DEFAULT_COMPRESSION_LEVEL, NoExportsError, write_tables

    console = Console(stderr=True)
    try:
        files, missing = export_files(list(args.inputs or []))
    except ValueError as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    for raw in missing:
        ui.warn(console, f"not found: {escape(raw)}")
    papers, files = papers_given(files)
    warn_papers(console, papers)
    if not files:
        if papers:
            ui.error(console, "No bibr exports to read; nothing written.")
            return 1
        ui.error(console, "No JSON exports found.", hint="bibr tables results/ --out tables/")
        return 2
    out = Path(args.out)
    resolved_out = out.resolve()
    files = [f for f in files if resolved_out not in f.resolve().parents]
    compression_level = getattr(args, "compression_level", None)
    if compression_level is None:
        compression_level = DEFAULT_COMPRESSION_LEVEL
    try:
        report = write_tables(
            files, out, require_exports=True, compression_level=int(compression_level)
        )
    except NoExportsError as exc:
        warn_skipped(console, exc.skipped)
        ui.error(console, "No bibr exports among the inputs; nothing written.")
        return 1
    except (ValueError, OSError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    report_tables(console, report)
    return 0

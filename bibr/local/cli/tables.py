"""``bibr tables``: write bibr JSON exports as Parquet tables."""

from __future__ import annotations

import json
import re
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
_SHARD_NAME_RE = re.compile(r"part-\d+\.(?:jsonl|jsonl\.zst|bibr)")


def _holds_an_export(files: list[Path]) -> bool:
    """Whether one of these JSON files is an export. Other tools write JSON too."""
    from bibr.export.tables import _not_an_export

    for path in files:
        try:
            payload = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if _not_an_export(payload) is None:
            return True
    return False


def _exports_below(directory: Path, *, allow_tables_dir: bool) -> list[Path]:
    """The export files below *directory*, with one entry for a directory of numbered shards."""
    from bibr.export.tables import PAPER_TABLE, _table_source_path

    found = sorted(
        path
        for pattern in ("*.json", "*.jsonl.zst", "*.jsonl", "*.bibr")
        for path in directory.rglob(pattern)
        if not path.name.startswith(".")
        and _QUARANTINE_DIR not in path.relative_to(directory).parts[:-1]
        and chew_export_of(path) is None
        and path.name not in _OWN_NON_EXPORT_JSONL
    )
    archives = [path for path in found if path.suffix == ".bibr"]
    json_files = [path for path in found if path.suffix == ".json"]
    jsonl = len(found) > len(archives) + len(json_files)
    tables_dir = directory / "tables"
    has_tables = allow_tables_dir and _table_source_path(tables_dir, PAPER_TABLE) is not None
    has_json = bool(archives or has_tables) and _holds_an_export(
        [path for path in json_files if path.name not in _OWN_NON_EXPORTS]
    )
    if has_tables and not has_json:
        if any(path.parent == directory / "shards" for path in found):
            raise ValueError(
                f"Multiple corpora at {directory}: found both tables/ and shards/. "
                "Pass one directory explicitly."
            )
        if not archives and not jsonl:
            return [tables_dir]
    if archives and (has_json or jsonl):
        # Most often the same papers in two formats.
        raise ValueError(
            f"Multiple corpora at {directory}: found .bibr archives and "
            f"{'JSON' if has_json else 'JSONL'} exports. Pass the files of one kind."
        )
    # Of a paper that is in several numbered shards, only the newest version counts.
    shard_dirs = {
        path.parent
        for path in found
        if _SHARD_NAME_RE.fullmatch(path.name)
        and _table_source_path(path.parent, PAPER_TABLE) is None
    }
    return list(
        dict.fromkeys(
            path.parent if path.parent in shard_dirs and path.suffix != ".json" else path
            for path in found
        )
    )


def export_files(
    inputs: list[str], *, allow_tables_dir: bool = False
) -> tuple[list[Path], list[str]]:
    """Export files (``.json``, ``.jsonl.zst``, ``.jsonl``, ``.bibr``) named in
    *inputs*, and inputs that do not exist.

    Directories are searched recursively, leaving out what ``bibr chew -o``
    writes beside each export and ``bibr batch``'s own ledger files. A
    directory of numbered shards (``part-00001.bibr``) is returned itself.
    When *allow_tables_dir* is true and a directory holds Parquet corpus tables
    (``paper.parquet`` or ``paper/``), the tables directory itself is returned
    as a source for :func:`bibr.export.tables._payloads`. A directory that
    holds two corpora raises ``ValueError``.
    """
    from bibr.export.tables import PAPER_TABLE, _table_source_path

    files: list[Path] = []
    missing: list[str] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            if allow_tables_dir and _table_source_path(path, PAPER_TABLE) is not None:
                files.append(path)
            else:
                files.extend(_exports_below(path, allow_tables_dir=allow_tables_dir))
        elif path.is_file():
            files.append(path)
        else:
            missing.append(raw)
    files = list(dict.fromkeys(files))
    found = set(files)
    return [f for f in files if chew_export_of(f) not in found], missing


def papers_given(files: list[Path]) -> tuple[list[Path], list[Path]]:
    """*files* split into the papers among them (a PDF, a DOCX, ...) and the rest."""
    from bibr.input.supported_files import SUPPORTED_EXTENSIONS, file_extension_of

    papers = [f for f in files if file_extension_of(f) in SUPPORTED_EXTENSIONS]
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


def warn_failed_in_inputs(console: Any, inputs: list[str]) -> None:
    """Note failed or unfinished batch papers in any input folder with a ledger."""
    from bibr.local.inspect import _failed_papers_line

    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.is_dir():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if failed := _failed_papers_line(path):
            ui.warn(console, escape(failed.lstrip("! ")))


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
        warn_failed_in_inputs(console, list(args.inputs or []))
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
        warn_failed_in_inputs(console, list(args.inputs or []))
        ui.error(console, "No bibr exports among the inputs; nothing written.")
        return 1
    except (ValueError, OSError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    report_tables(console, report)
    warn_failed_in_inputs(console, list(args.inputs or []))
    return 0

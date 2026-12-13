"""``bibr export-json``: reconstruct v13.0 JSON exports from Parquet tables or JSONL+Zstd shards."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui


def _resolve_corpus_source(raw: str) -> tuple[str, Path] | None:
    """Resolve *raw* to ``('parquet', tables_dir)`` or ``('jsonl', path_or_dir)``."""
    from bibr.export.tables import PAPER_TABLE, _table_source_path

    path = Path(raw)
    if not path.exists():
        return None
    if path.is_file():
        return ("jsonl", path)
    if _table_source_path(path, PAPER_TABLE) is not None:
        return ("parquet", path)
    tables_sub = path / "tables"
    if tables_sub.is_dir() and _table_source_path(tables_sub, PAPER_TABLE) is not None:
        return ("parquet", tables_sub)
    shards_sub = path / "shards"
    if shards_sub.is_dir() and any(
        p.name.endswith(".jsonl.zst") or p.name.endswith(".jsonl") for p in shards_sub.iterdir()
    ):
        return ("jsonl", shards_sub)
    if any(p.name.endswith(".jsonl.zst") or p.name.endswith(".jsonl") for p in path.iterdir()):
        return ("jsonl", path)
    return None


def _iter_selected(
    kind: str, path: Path, paper_ids: list[str] | None
) -> Iterator[dict[str, Any]]:
    if kind == "parquet":
        from bibr.export.tables import iter_papers_from_tables, read_paper_from_tables

        if paper_ids:
            for pid in paper_ids:
                yield read_paper_from_tables(path, pid)
        else:
            yield from iter_papers_from_tables(path)
        return

    from bibr.export.corpus import iter_jsonl_zst

    if not paper_ids:
        for _, doc in iter_jsonl_zst(path):
            yield doc
        return
    wanted = set(paper_ids)
    found: dict[str, dict[str, Any]] = {}
    for _, doc in iter_jsonl_zst(path):
        pid = str(doc.get("paper_id") or "")
        if pid in wanted:
            found[pid] = doc
    missing = [pid for pid in paper_ids if pid not in found]
    if missing:
        raise KeyError(f"paper_id(s) not found in {path}: {', '.join(missing)}")
    for pid in paper_ids:
        yield found[pid]


def run_export_json(args: Any) -> int:
    """Entry point for ``bibr export-json``; returns the exit code."""
    from rich.console import Console

    from bibr.local.artifacts import atomic_write_json
    from bibr.utils.json_fast import dumps_bytes

    console = Console(stderr=True)
    resolved = _resolve_corpus_source(args.source)
    if resolved is None:
        ui.error(
            console,
            f"No Parquet tables or JSONL+Zstd shards found at {escape(str(args.source))}.",
            hint="Pass a batch output directory, a tables/ directory, or a .jsonl.zst shard.",
        )
        return 2

    kind, source_path = resolved
    paper_ids: list[str] | None = list(args.paper_id) if args.paper_id else None
    pretty = bool(getattr(args, "pretty", False))
    out = Path(args.out) if args.out and args.out != "-" else None

    try:
        papers = list(_iter_selected(kind, source_path, paper_ids))
    except KeyError as exc:
        ui.error(console, escape(str(exc).strip("'\"")))
        return 1
    except (OSError, ValueError) as exc:
        ui.error(console, escape(str(exc)))
        return 1

    if not papers:
        ui.error(console, "No papers found to export.")
        return 1

    # Single-paper stdout or explicit single .json destination file.
    if out is None:
        if len(papers) == 1:
            if pretty:
                sys.stdout.write(json.dumps(papers[0], ensure_ascii=False, indent=2) + "\n")
            else:
                sys.stdout.buffer.write(dumps_bytes(papers[0]) + b"\n")
            sys.stdout.flush()
        else:
            for doc in papers:
                sys.stdout.buffer.write(dumps_bytes(doc) + b"\n")
            sys.stdout.flush()
        return 0

    if len(papers) == 1 and out.suffix.lower() == ".json":
        atomic_write_json(out, papers[0], indent=2 if pretty else None)
        ui.ok(console, f"1 paper {ui.ARROW} {escape(str(out))}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    indent = 2 if pretty else None
    for doc in papers:
        pid = str(doc.get("paper_id") or "paper")
        dest = out / f"{pid}.json"
        atomic_write_json(dest, doc, fsync=False, indent=indent)
    label = "1 paper" if len(papers) == 1 else f"{len(papers)} papers"
    ui.ok(console, f"{label} {ui.ARROW} {escape(str(out))}/")
    return 0

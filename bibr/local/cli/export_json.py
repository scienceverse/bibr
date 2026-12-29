"""``bibr export-json``: reconstruct JSON exports from Parquet tables or JSONL shards."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from itertools import chain, islice
from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui
from bibr.local.cli.tables import _OWN_NON_EXPORT_JSONL, plural


def _jsonl_sources(path: Path) -> list[Path]:
    """The same set of candidates for discovery and reading, excluding batch logs."""
    from bibr.export.corpus import jsonl_files

    if path.is_dir():
        return [p for p in jsonl_files(path) if p.name not in _OWN_NON_EXPORT_JSONL]
    if path.is_file() and path.name.endswith((".jsonl", ".jsonl.zst")):
        if path.name in _OWN_NON_EXPORT_JSONL:
            raise ValueError(f"{path} is a batch log. Pass the batch output directory instead.")
        return [path]
    return []


def _bibr_sources(path: Path) -> list[Path]:
    """Candidate ``.bibr`` archive files, excluding chew sidecars."""
    from bibr.export.archive import archive_files, is_bibr_archive
    from bibr.local.artifacts import chew_export_of

    if path.is_dir():
        return [p for p in archive_files(path) if chew_export_of(p) is None]
    if path.is_file() and (path.suffix.lower() == ".bibr" or is_bibr_archive(path)):
        return [path]
    return []


def _resolve_corpus_source(raw: str) -> tuple[str, Path] | None:
    """Resolve one unambiguous corpus, either directly or under a batch root."""
    from bibr.export.tables import PAPER_TABLE, _table_source_path

    path = Path(raw)
    candidates = [
        ("parquet", p)
        for p in (path, path / "tables")
        if _table_source_path(p, PAPER_TABLE) is not None
    ]
    candidates.extend(("jsonl", p) for p in (path, path / "shards") if _jsonl_sources(p))
    candidates.extend(("archive", p) for p in (path, path / "shards") if _bibr_sources(p))
    if len(candidates) > 1:
        raise ValueError(f"Multiple corpora at {path}. Pass a specific tables or shard path.")
    if candidates:
        return candidates[0]
    if any((path / name).is_file() for name in _OWN_NON_EXPORT_JSONL):
        raise ValueError(
            f"Batch output {path} contains no Parquet tables, JSONL shards or .bibr archives. "
            "For a JSON-only batch, use its individual .json files directly."
        )
    return None


def _validate_paper(label: str, doc: dict[str, Any]) -> None:
    """Check the reader contract while preserving the original keys and values."""
    from pydantic import ValidationError

    from bibr.export.models import PaperExportReader

    try:
        PaperExportReader.model_validate(doc)
    except ValidationError as exc:
        issue = exc.errors(include_input=False)[0]
        field = ".".join(map(str, issue["loc"])) or "<root>"
        raise ValueError(f"{label} is not a valid bibr export ({field}: {issue['msg']})") from exc


def _iter_selected(kind: str, path: Path, paper_ids: list[str] | None) -> Iterator[dict[str, Any]]:
    if kind == "parquet":
        from bibr.export.tables import iter_papers_from_tables, read_paper_from_tables

        papers = (
            (read_paper_from_tables(path, pid) for pid in paper_ids)
            if paper_ids
            else iter_papers_from_tables(path)
        )
        for doc in papers:
            _validate_paper(f"{path}:{doc.get('paper_id', '?')}", doc)
            yield doc
        return

    if kind == "archive":
        from bibr.export.archive import iter_archive, read_archive
        from bibr.export.schema_artifact import SCHEMA_MAJOR

        papers = (
            (read_archive(path, pid, verify=True) for pid in paper_ids)
            if paper_ids
            else iter_archive(path, verify=True, latest_only=True)
        )
        for doc in papers:
            if str(doc.get("schema_version", "")).split(".")[0] == SCHEMA_MAJOR:
                _validate_paper(f"{path}:{doc.get('paper_id', '?')}", doc)
            yield doc
        return

    from bibr.export.corpus import iter_jsonl_zst

    # As with Parquet, only the last committed version of an ID is exported.
    wanted = set(paper_ids or ())
    found: dict[str, dict[str, Any]] = {}
    for shard in _jsonl_sources(path):
        for label, doc in iter_jsonl_zst(shard):
            _validate_paper(label, doc)
            pid = doc["paper_id"]
            if not wanted or pid in wanted:
                found[pid] = doc
    ids = paper_ids or list(found)
    missing = [pid for pid in ids if pid not in found]
    if missing:
        raise KeyError(f"paper_id(s) not found in {path}: {', '.join(missing)}")
    for pid in ids:
        yield found.pop(pid)


def _encode_papers(
    docs: Iterator[dict[str, Any]], *, pretty: bool, stdout: bool
) -> dict[str, bytes]:
    """Finish serialization before publishing any result, including 13.x extension fields."""
    from bibr.utils.json_fast import dumps_bytes

    # Multiple papers on stdout are always one compact JSON object per line.
    first = list(islice(docs, 2))
    pretty = pretty and (not stdout or len(first) == 1)
    return {
        doc["paper_id"]: (
            json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode()
            if pretty
            else dumps_bytes(doc)
        )
        for doc in chain(first, docs)
    }


def _write_files(out: Path, papers: dict[str, bytes]) -> None:
    from bibr.batch.manifest import NAME_MAX, RESERVED_IDS, id_key, is_device_name
    from bibr.export.corpus import _atomic_write_bytes

    if out.suffix.lower() == ".json" and not out.is_dir():
        if len(papers) != 1:
            raise ValueError(
                "A .json output file requires one paper. Pass a directory or --paper-id."
            )
        _atomic_write_bytes(out, next(iter(papers.values())))
        return

    # An external corpus can supply arbitrary IDs. Check every filename before
    # replacing even the first output, including case and Unicode collisions.
    seen: set[str] = set()
    for pid in papers:
        name = f"{pid}.json"
        key = id_key(pid)
        if (
            Path(name).name != name
            or "\0" in name
            or key in RESERVED_IDS
            or is_device_name(pid)
            or len(name.encode()) > NAME_MAX
            or (out / name).is_dir()
        ):
            raise ValueError(f"Cannot use paper_id {pid!r} as a filename in {out}.")
        if key in seen:
            raise ValueError(f"Multiple paper IDs map to the same output filename {name!r}.")
        seen.add(key)
    out.mkdir(parents=True, exist_ok=True)
    for pid, payload in papers.items():
        _atomic_write_bytes(out / f"{pid}.json", payload, fsync=False)


def run_export_json(args: Any) -> int:
    """Entry point for ``bibr export-json``, returning the exit code."""
    from rich.console import Console

    console = Console(stderr=True)
    paper_ids = list(dict.fromkeys(args.paper_id)) if args.paper_id else None
    pretty = bool(getattr(args, "pretty", False))
    out = Path(args.out) if args.out and args.out != "-" else None

    try:
        resolved = _resolve_corpus_source(args.source)
        if resolved is None:
            ui.error(
                console,
                f"No Parquet tables, JSONL shards or .bibr archives found at {escape(str(args.source))}.",
                hint="Pass a batch output directory, a tables/ directory, a .bibr archive, or a JSONL shard.",
            )
            return 2

        papers = _encode_papers(
            _iter_selected(*resolved, paper_ids), pretty=pretty, stdout=out is None
        )
        if not papers:
            ui.error(console, "No papers found to export.")
            return 1
        if out is not None:
            _write_files(out, papers)
            ui.ok(console, f"{plural(len(papers), 'paper')} {ui.ARROW} {escape(str(out))}")
        else:
            for payload in papers.values():
                sys.stdout.buffer.write(payload + b"\n")
            sys.stdout.flush()
    except KeyError as exc:
        ui.error(console, escape(str(exc).strip("'\"")))
        return 1
    except (OSError, ValueError) as exc:
        ui.error(console, escape(str(exc)))
        return 1
    return 0

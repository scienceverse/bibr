"""CLI handlers for ``bibr locate``, ``bibr crop``, and ``bibr view``."""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui

_LOCATE_HINT = "bibr locate results/ findings.jsonl -o located.jsonl"
_CROP_HINT = "bibr crop paper.json paper.pdf --table 1 -o table1.png"
_VIEW_HINT = "bibr view paper.json --include method,results,tables"


def load_exports_map(
    inputs: list[str],
    *,
    console: Any,
    hint: str,
    paper_id: str | None = None,
) -> tuple[dict[str, Mapping[str, Any]], int]:
    """Load one or more bibr exports keyed by ``paper_id``.

    Accepts ``.json``, ``.bibr``, ``.jsonl``/``.jsonl.zst``, Parquet ``tables/``
    directories, or ``bibr batch`` output directories. Returns
    ``(papers_by_id, exit_code)`` where ``exit_code == 0`` on success.
    """
    from bibr.export.tables import (
        PAPER_TABLE,
        _payloads,
        _table_source_path,
        read_paper_from_tables,
    )
    from bibr.local.cli.tables import (
        _OWN_NON_EXPORTS,
        export_files,
        papers_given,
        warn_failed_in_inputs,
        warn_papers,
        warn_skipped,
    )

    try:
        files, missing = export_files(inputs, allow_tables_dir=True)
    except (ValueError, OSError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return {}, 1
    for raw in missing:
        ui.warn(console, f"not found: {escape(raw)}")
    papers_raw, files = papers_given(files)
    warn_papers(console, papers_raw)
    if papers_raw and not files:
        ui.error(console, "No bibr exports to read.")
        return {}, 1
    if not files:
        warn_failed_in_inputs(console, inputs)
        ui.error(console, "No bibr exports found.", hint=hint)
        return {}, 2

    # Resolve mixed corpora and numbered shards before selecting a paper.
    # An arbitrary folder of JSON files has no ordering by revision.
    sources = [f for f in files if f.name not in _OWN_NON_EXPORTS]
    if paper_id is not None and len(sources) == 1:
        from bibr.export.archive import archive_files, read_archive

        target = sources[0]
        try:
            if target.is_dir() and _table_source_path(target, PAPER_TABLE) is not None:
                return {paper_id: read_paper_from_tables(target, paper_id)}, 0
            if (target.is_file() and target.suffix.lower() == ".bibr") or (
                target.is_dir() and archive_files(target)
            ):
                return {paper_id: read_archive(target, paper_id=paper_id, verify=True)}, 0
        except (KeyError, ValueError, OSError) as exc:
            ui.error(console, escape(str(exc)))
            return {}, 1

    loaded: dict[str, Mapping[str, Any]] = {}
    skipped: list[tuple[str, str]] = []
    for label, payload, reason in _payloads(files):
        if payload is None:
            skipped.append((label, reason or "skipped"))
            continue
        key = str(payload["paper_id"])
        if paper_id is not None and key != paper_id:
            continue
        if key in loaded:
            ui.error(
                console,
                f"Duplicate paper_id {escape(key)}. Pass a single export or shard directory.",
            )
            return {}, 1
        loaded[key] = payload

    warn_skipped(console, skipped)
    if not loaded and paper_id is not None:
        ui.error(console, f"paper_id {escape(repr(paper_id))} not found.")
        return {}, 1
    if not loaded:
        warn_failed_in_inputs(console, inputs)
        ui.error(console, "No bibr exports among the inputs.")
        return {}, 1
    return loaded, 0


def load_single_export(
    source: str,
    *,
    paper_id: str | None,
    console: Any,
    hint: str,
) -> tuple[Mapping[str, Any] | None, int]:
    """Load exactly one bibr export from a JSON file, archive, or corpus."""
    target = Path(source)
    if not target.exists():
        ui.error(console, f"Not found: {escape(source)}", hint=hint)
        return None, 2

    loaded, code = load_exports_map([source], console=console, hint=hint, paper_id=paper_id)
    if code != 0:
        return None, code

    if len(loaded) > 1:
        ui.error(
            console,
            f"{escape(source)} contains {len(loaded)} papers; pass --paper-id to choose one.",
            hint=hint,
        )
        return None, 2

    return next(iter(loaded.values())), 0


def _iter_jsonl_findings(path: str) -> Iterator[Mapping[str, Any]]:
    """Read findings as JSONL (or a single JSON array) from *path* or stdin ('-')."""
    if path == "-":
        raw_text = sys.stdin.read()
        source_label = "standard input"
    else:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"findings file not found: {path}")
        raw_text = target.read_text(encoding="utf-8")
        source_label = path

    stripped = raw_text.lstrip()
    if stripped.startswith("["):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"{source_label} must contain JSON objects")
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise ValueError(f"{source_label}[{idx}] must be a JSON object")
            yield item
        return

    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source_label}:{lineno}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{source_label}:{lineno}: expected a JSON object")
        yield obj


def run_locate(args: Any) -> int:
    """Entry point for ``bibr locate``; returns the exit code."""
    from rich.console import Console

    from bibr.evidence.locate import write_located_findings
    from bibr.local.cli.tables import plural

    console = Console(stderr=True)
    out = args.out if args.out not in (None, "-") else None

    if args.max_matches < 1:
        ui.error(console, "--max-matches must be positive.")
        return 2
    loaded, code = load_exports_map([args.exports], console=console, hint=_LOCATE_HINT)
    if code != 0:
        return code

    try:
        findings = list(_iter_jsonl_findings(args.findings))
    except (FileNotFoundError, OSError, ValueError) as exc:
        ui.error(console, escape(str(exc)))
        return 1

    try:
        destination = out if out is not None else io.StringIO()
        summary = write_located_findings(
            loaded,
            findings,
            destination,
            quote_field=args.quote_field,
            paper_id_field=args.paper_id_field,
            include_reviews=bool(args.include_reviews),
            max_matches=int(args.max_matches),
        )
        if isinstance(destination, io.StringIO):
            sys.stdout.buffer.write(destination.getvalue().encode("utf-8"))
            sys.stdout.flush()
    except (OSError, ValueError) as exc:
        ui.error(console, escape(str(exc)))
        return 1

    target = escape(out) if out is not None else "standard output"
    status_parts = [f"{k}={v}" for k, v in sorted(summary.by_status.items())]
    detail = f" ({', '.join(status_parts)})" if status_parts else ""
    ui.ok(
        console,
        f"{plural(summary.total, 'finding')} across {plural(summary.papers_used, 'paper')} "
        f"{ui.ARROW} {target}{detail}",
    )
    if summary.sign_or_operator_diffs:
        ui.warn(
            console,
            f"{plural(summary.sign_or_operator_diffs, 'finding')} matched only with a sign, "
            "decimal, or operator difference — inspect against the paper.",
        )
    return 0


def run_crop(args: Any) -> int:
    """Entry point for ``bibr crop``; returns the exit code."""
    from rich.console import Console

    from bibr.evidence.crop import render_crop
    from bibr.local.cli.tables import plural

    console = Console(stderr=True)
    paper, code = load_single_export(
        args.export, paper_id=args.paper_id, console=console, hint=_CROP_HINT
    )
    if code != 0 or paper is None:
        return code

    try:
        result = render_crop(
            args.pdf,
            paper,
            table_id=args.table,
            figure_id=args.figure,
            text_id=args.text,
            page=args.page,
            dpi=int(args.dpi),
            margin_pt=float(args.margin),
            include_page_overview=not bool(args.no_overview),
            overview_dpi=int(args.overview_dpi),
        )
        written = result.save(args.out)
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        ui.error(console, escape(str(exc).strip("'\"")))
        return 1

    sources = ", ".join(dict.fromkeys(c.geometry_source for c in result.crops))
    ui.ok(
        console,
        f"{result.target_type} {result.target_id} ({plural(len(result.crops), 'crop')}, "
        f"{sources}) {ui.ARROW} {', '.join(escape(str(p)) for p in written)}",
    )
    return 0


def run_view(args: Any) -> int:
    """Entry point for ``bibr view``; returns the exit code."""
    from rich.console import Console

    from bibr.evidence.view import content_blocks, render_view

    console = Console(stderr=True)
    paper, code = load_single_export(
        args.export, paper_id=args.paper_id, console=console, hint=_VIEW_HINT
    )
    if code != 0 or paper is None:
        return code

    include: list[str] | None = None
    if args.include:
        include = [tok.strip() for item in args.include for tok in item.split(",") if tok.strip()]

    try:
        if args.blocks:
            blocks = content_blocks(
                paper,
                include=include,
                include_checks=not bool(args.no_checks),
                include_reviews=bool(args.include_reviews),
            )
            payload = [b.to_dict() for b in blocks]
            output_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        else:
            output_text = render_view(
                paper,
                include=include,
                include_checks=not bool(args.no_checks),
                include_reviews=bool(args.include_reviews),
            )
    except ValueError as exc:
        ui.error(console, escape(str(exc)))
        return 2

    out = args.out if args.out not in (None, "-") else None
    if out is not None:
        try:
            target = Path(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(output_text, encoding="utf-8", newline="\n")
        except OSError as exc:
            ui.error(console, escape(str(exc)))
            return 1
        ui.ok(console, f"wrote view {ui.ARROW} {escape(out)}")
    else:
        sys.stdout.buffer.write(output_text.encode("utf-8"))
        sys.stdout.flush()
    return 0

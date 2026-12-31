"""``bibr references``: write the reference lists of bibr JSON exports as
CSL-JSON, BibTeX or RIS."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui

_HINT = "bibr references results/ -o refs.bib"


def run_references(args: Any) -> int:
    """Entry point for ``bibr references``; returns the exit code."""
    from rich.console import Console

    from bibr.export.citations import format_for_path, render_references, write_references
    from bibr.export.tables import NoExportsError, _payloads
    from bibr.local.cli.tables import (
        export_files,
        papers_given,
        plural,
        warn_failed_in_inputs,
        warn_papers,
        warn_skipped,
    )

    console = Console(stderr=True)
    out = args.out if args.out not in (None, "-") else None
    fmt = args.format or (format_for_path(out) if out else None)
    if fmt is None:
        if out:
            ui.error(
                console,
                f"Cannot tell the format from {escape(Path(out).name)}.",
                hint="pass --format csl-json|bibtex|ris, or use a .json, .bib or .ris file",
            )
        else:
            ui.error(console, "Writing to standard output needs --format.", hint=_HINT)
        return 2
    try:
        files, missing = export_files(list(args.inputs or []), allow_tables_dir=True)
    except ValueError as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    for raw in missing:
        ui.warn(console, f"not found: {escape(raw)}")
    papers, files = papers_given(files)
    warn_papers(console, papers)
    if papers and not files:
        ui.error(console, "No bibr exports to read; nothing written.")
        return 1
    if out:
        # A CSL-JSON file written into a directory of exports is not an input.
        resolved_out = Path(out).resolve()
        files = [f for f in files if f.resolve() != resolved_out]
    if not files:
        warn_failed_in_inputs(console, list(args.inputs or []))
        ui.error(console, "No JSON exports found.", hint=_HINT)
        return 2
    check_note = not args.no_check_note
    try:
        if out:
            report = write_references(
                files,
                out,
                format=fmt,
                prefer=args.prefer,
                check_note=check_note,
                require_exports=True,
            )
            skipped, count, n_papers = report.skipped, report.references, report.papers
        else:
            exports, skipped_list = [], []
            for label, payload, reason in _payloads(files):
                if payload is None:
                    skipped_list.append((label, reason or "skipped"))
                else:
                    exports.append(payload)
            if not exports:
                raise NoExportsError(tuple(skipped_list))
            text, count = render_references(exports, fmt, prefer=args.prefer, check_note=check_note)
            skipped, n_papers = tuple(skipped_list), len(exports)
            # Bytes, so RIS's CRLF line endings pass through unchanged.
            sys.stdout.buffer.write(text.encode("utf-8"))
            sys.stdout.flush()
    except NoExportsError as exc:
        warn_skipped(console, exc.skipped)
        warn_failed_in_inputs(console, list(args.inputs or []))
        if "no references found" in str(exc):
            msg = str(exc).replace(
                "(delete it first; from Python: require_exports=False)",
                "(delete it first or write to a new path)",
            )
            ui.error(console, escape(msg))
        else:
            ui.error(console, "No bibr exports among the inputs; nothing written.")
        return 1
    except (OSError, ValueError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    warn_skipped(console, skipped)
    target = escape(out) if out else "standard output"
    ui.ok(
        console,
        f"{plural(count, 'reference')} from {plural(n_papers, 'paper')} {ui.ARROW} "
        f"{target} ({fmt})",
    )
    warn_failed_in_inputs(console, list(args.inputs or []))
    return 0

"""``bibr statistics``: write the statistics of bibr JSON exports, each with its
sentence, as one CSV file for a spreadsheet program."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui

_HINT = "bibr statistics results/ -o statistics.csv"
_NAMES_SHOWN = 5


def run_statistics(args: Any) -> int:
    """Entry point for ``bibr statistics``; returns the exit code."""
    from rich.console import Console

    from bibr.export.spreadsheet import write_statistics
    from bibr.export.tables import NoExportsError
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
    if out and Path(out).suffix.lower() != ".csv":
        ui.error(
            console,
            f"{escape(Path(out).name)} does not end in .csv.",
            hint=f"bibr writes a CSV file, which Excel opens: -o {Path(out).with_suffix('.csv')}",
        )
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
    if not files:
        warn_failed_in_inputs(console, list(args.inputs or []))
        ui.error(console, "No JSON exports found.", hint=_HINT)
        return 2
    try:
        if out:
            report = write_statistics(files, out, p_values_only=args.p_values)
        else:
            text = io.StringIO(newline="")
            report = write_statistics(files, text, p_values_only=args.p_values)
            # Bytes, so the line endings pass through unchanged on Windows.
            sys.stdout.buffer.write(text.getvalue().encode("utf-8"))
            sys.stdout.flush()
    except NoExportsError as exc:
        warn_skipped(console, exc.skipped)
        warn_failed_in_inputs(console, list(args.inputs or []))
        ui.error(console, "No bibr exports among the inputs; nothing written.")
        return 1
    except PermissionError as exc:
        ui.error(
            console,
            f"Cannot write {escape(str(out))}: {escape(exc.strerror or str(exc))}",
            hint="Close it in Excel or another program that has it open, then try again.",
        )
        return 1
    except (OSError, ValueError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1
    warn_skipped(console, report.skipped)
    what = "p-value" if args.p_values else "statistic"
    target = escape(out) if out else "standard output"
    ui.ok(
        console,
        f"{plural(report.statistics, what)} from {plural(report.papers, 'paper')} "
        f"{ui.ARROW} {target}",
    )
    if report.papers_without:
        names = ", ".join(report.papers_without[:_NAMES_SHOWN])
        more = len(report.papers_without) - _NAMES_SHOWN
        ui.note(console, f"None found in {names}{f' and {more} more' if more > 0 else ''}.")
    warn_failed_in_inputs(console, list(args.inputs or []))
    ui.note(
        console,
        'Not in this list: values in words, such as "α was .94", and numbers that are '
        "only in a table or a formula.",
    )
    return 0

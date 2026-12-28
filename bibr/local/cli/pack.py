"""``bibr pack``: pack one or more bibr exports into a compressed ``.bibr`` archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.markup import escape

from bibr.local.cli import ui
from bibr.local.cli.tables import plural, warn_skipped


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def run_pack(args: Any) -> int:
    """Entry point for ``bibr pack``; returns the exit code."""
    from rich.console import Console

    from bibr.export.archive import (
        DEFAULT_ARCHIVE_COMPRESSION_LEVEL,
        write_archive,
    )
    from bibr.export.tables import NoExportsError

    console = Console(stderr=True)
    inputs: list[Path] = []
    missing: list[str] = []
    for raw in args.inputs or []:
        path = Path(raw)
        if path.exists():
            inputs.append(path)
        else:
            missing.append(raw)

    for raw in missing:
        ui.warn(console, f"not found: {escape(raw)}")

    if not inputs:
        ui.error(
            console,
            "No input exports found.",
            hint="bibr pack results/ -o corpus.bibr",
        )
        return 2

    out = Path(args.out)
    resolved_out = out.resolve()
    inputs = [p for p in inputs if p.resolve() != resolved_out]
    if not inputs:
        ui.error(console, "Output archive cannot also be the only input.")
        return 2

    level = (
        int(args.compression_level)
        if getattr(args, "compression_level", None) is not None
        else DEFAULT_ARCHIVE_COMPRESSION_LEVEL
    )
    raw_profile = getattr(args, "profile", "full") or "full"
    profile: Any = raw_profile if raw_profile in ("full", "core") else "full"
    drop_table_html = bool(getattr(args, "drop_table_html", False))
    validate = not bool(getattr(args, "no_validate", False))

    try:
        report = write_archive(
            inputs,
            out,
            profile=profile,
            compression_level=level,
            drop_table_html=drop_table_html,
            validate=validate,
            require_exports=True,
        )
    except NoExportsError as exc:
        warn_skipped(console, exc.skipped)
        ui.error(console, "No bibr exports among the inputs; nothing written.")
        return 1
    except (ValueError, OSError) as exc:
        ui.error(console, escape(str(exc).splitlines()[0]))
        return 1

    warn_skipped(console, report.skipped)
    ratio = f"{report.compression_ratio:.1f}×" if report.compression_ratio > 0 else "—"
    fig_part = f" {ui.SEP} {plural(report.figures, 'figure blob')}" if report.figures else ""
    ui.ok(
        console,
        f"{plural(report.papers, 'paper')} {ui.ARROW} {escape(str(report.path))} "
        f"({report.profile} {ui.SEP} zstd-{report.compression_level} {ui.SEP} "
        f"{_fmt_bytes(report.raw_json_bytes)} JSON {ui.ARROW} {_fmt_bytes(report.archive_bytes)}, "
        f"{ratio}{fig_part})",
    )
    return 0

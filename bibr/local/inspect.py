"""``bibr inspect`` — human-readable summary of a bibr export.

Reads a single extraction-output export (a v11–v13 export from
``bibr.export.json_export.export_paper_to_json``, plus pre-v11 legacy
exports that keep metadata under ``info``) and prints title/authors/
DOI/paper-type, structure counts (sections/sentences [text rows]/tables/
figures/equations/stats), reference stats (bib count, in-text citation coverage,
enrichment state), the output-validation summary, and per-model LLM token
usage.

Degradation contract: any missing block renders as ``—`` (scalars) or "not
present" (blocks/lists) and the command exits 0 — a file that legitimately
lacks a block (e.g. ``--refs off``, ``--no-llm``) is not an error. A file that
isn't valid UTF-8/JSON, or is JSON but clearly not a bibr export (no root
``schema_version`` and none of the bibr-only top-level blocks — see
``_looks_like_bibr_export``), exits 1 with a single clear error line and
never a traceback.

A folder of results, in any format that ``bibr batch`` writes, gives the list of its
papers, and with ``paper_id`` the report on one of them.

Field names below are read verbatim from the export models
(``bibr/export/models.py``) — see the symbol cited in each helper (class or
field name, not a line number: the top-of-file changelog comment in that
module grows with every schema version, which makes line-number citations
rot silently) rather than re-deriving them here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Reused verbatim from Task 5 (bibr/local/cli.py) rather than forked: these
# helpers are already hardened against malformed ``validation`` payloads
# (non-int counts coerce to 0, non-dict issues are skipped, missing keys
# render "?") — exactly the crash-safety this command's degrade contract
# needs. cli.py is a light import (argparse/json/stdlib + a couple of lazy
# in-function imports), so importing it here doesn't pull in heavy deps.
from bibr.local.cli import _format_validation_line, ui
from bibr.local.cli.process import (
    _ROUTINE_NOTES,
    _review_counts,
    incomplete_part,
    incomplete_parts,
    processing_notes,
    validation_issues,
    validation_subject,
)
from bibr.validation import payload_validation

_BIBR_EXPORT_BLOCKS = (
    "author",
    "bib",
    "xref",
    "text",
    "section",
    "validation",
    "extraction",
    "equation",
    "stat",
)


def _looks_like_bibr_export(data: Any) -> bool:
    """Return True if *data* looks like a bibr JSON export (v11–v13 or legacy).

    A string root ``schema_version`` is only accepted alongside at least one
    export block (or ``metadata``/``source``/``info``/``paper_id``), so
    non-export versioned JSON files such as bibr presets
    (``{"schema_version": 1, "settings": ...}``) are rejected. Without
    ``schema_version``, require an actual bibr export block so pre-v11 exports
    and hand-built degraded fixtures still work while unrelated JSON (e.g. an
    OpenAPI spec with ``info`` or a batch ledger record with only ``paper_id``)
    is rejected."""
    if not isinstance(data, dict):
        return False
    if "schema_version" in data:
        if not isinstance(data["schema_version"], str):
            return False
        return any(
            key in data for key in (*_BIBR_EXPORT_BLOCKS, "metadata", "source", "info", "paper_id")
        )
    return any(key in data for key in _BIBR_EXPORT_BLOCKS)


def _scalar(block: dict, key: str) -> str:
    val = block.get(key)
    if val in (None, ""):
        return "—"
    return str(val)


def _software(block: Any) -> str | None:
    """``name version`` of a ``ProducerExport``, or None for anything else."""
    if not isinstance(block, dict) or not block.get("name"):
        return None
    return f"{block['name']} {block.get('version') or ''}".strip()


def _extracted_by(data: dict) -> str:
    """Who extracted the paper, and who converted it into this format if another did.

    ``extraction.producer`` and ``extraction.converter`` (``ExtractionExport``);
    exports before those carry bibr's version alone.
    """
    extraction = data.get("extraction")
    extraction = extraction if isinstance(extraction, dict) else {}
    producer = _software(extraction.get("producer"))
    if producer is None:
        info = data.get("info")
        version = extraction.get("bibr_version") or (
            info.get("bibr_version") if isinstance(info, dict) else None
        )
        producer = f"bibr {version}" if version else "—"
    converter = _software(extraction.get("converter"))
    return f"{producer}, converted by {converter}" if converter else producer


def _count_or_dash(data: dict, key: str) -> str:
    """``len(data[key])`` when present as a list, else "—" — distinguishes a
    block that's entirely absent from one that's present-but-empty (a real
    zero, e.g. a short paper with no tables)."""
    val = data.get(key)
    if isinstance(val, list):
        return str(len(val))
    return "—"


# Names and characters that a line of the report has room for.
_AUTHORS_SHOWN = 10
_REFERENCE_WIDTH = 100


def _authors_line(data: dict) -> str:
    """``author`` (``PaperExport.author``, ``models.py::AuthorExport``):
    count plus the names as "Given Family", folding those of a long list into
    a "+N more" marker."""
    authors = data.get("author")
    if not isinstance(authors, list):
        return "not present"
    if not authors:
        return "0"
    names = []
    for a in authors[:_AUTHORS_SHOWN]:
        if isinstance(a, dict):
            given = (a.get("given") or "").strip()
            family = (a.get("family") or "").strip()
            literal = (a.get("literal") or "").strip()  # a group author
            full = f"{given} {family}".strip() or literal or "?"
        else:
            full = "?"
        names.append(full)
    more = len(authors) - _AUTHORS_SHOWN
    suffix = f", … +{more} more" if more > 0 else ""
    return f"{len(authors)} ({', '.join(names)}{suffix})"


def _reference_ends(data: dict) -> list[str]:
    """The first and the last entry of ``bib``: a list that was cut short shows there."""
    bib = data.get("bib")
    rows = [row for row in bib if isinstance(row, dict)] if isinstance(bib, list) else []
    lines = []
    for label, row in zip(("First", "Last"), dict.fromkeys((0, len(rows) - 1)), strict=False):
        if not rows:
            break
        entry = rows[row]
        year = f"({entry['year']})." if entry.get("year") else ""
        text = " ".join(str(p) for p in (entry.get("authors"), year, entry.get("title")) if p)
        if len(text) > _REFERENCE_WIDTH:
            text = f"{text[: _REFERENCE_WIDTH - 1]}…"
        lines.append(f"  {label}: {text or '—'}")
    return lines


def _citation_coverage(data: dict) -> str:
    """Count linked and unresolved occurrences separately from reference coverage."""
    xref = data.get("xref")
    if not isinstance(xref, list):
        return "not present"
    bib_xrefs = [x for x in xref if isinstance(x, dict) and x.get("xref_type") == "bib"]
    n = len(bib_xrefs)
    if n == 0:
        return "none linked" if data.get("bib") else "none linked, as there is no reference list"
    cited_ids = {x.get("target_id") for x in bib_xrefs if x.get("target_id") is not None}
    missing = sum(x.get("target_id") is None for x in bib_xrefs)
    summary = f"{n - missing} linked"
    if missing:
        summary += f", {missing} unresolved"
    m = len(cited_ids)
    bib = data.get("bib")
    k = len(bib) if isinstance(bib, list) else 0
    if k > 0:
        pct = round(100 * m / k)
        return f"{summary} → {m} of {k} references cited ({pct}%)"
    return f"{summary} → {m} of {k} references cited"


def _as_nonneg_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return max(value, 0)
    return 0


def _enrichment_state(data: dict) -> str:
    """Prefer the dedicated ``extraction.enrichment`` block
    (``EnrichmentExport``: ``complete``/``refs_enriched``/``refs_total`` —
    absent when enrichment never ran). When absent, fall back to counting
    unique ``bib_id``s covered by ``bib_match`` (flattened enrichment matches —
    one row per external-service hit) against the ``bib`` count."""
    enrichment = (data.get("extraction") or {}).get("enrichment")
    if isinstance(enrichment, dict):
        complete = bool(enrichment.get("complete"))
        enriched = _as_nonneg_int(enrichment.get("refs_enriched"))
        total = _as_nonneg_int(enrichment.get("refs_total"))
        state = "complete" if complete else "partial"
        return f"{state} ({enriched}/{total} refs enriched)"

    bib_match = data.get("bib_match")
    bib = data.get("bib")
    if isinstance(bib_match, list) and bib_match and isinstance(bib, list) and bib:
        matched_ids = {
            m.get("bib_id")
            for m in bib_match
            if isinstance(m, dict) and m.get("bib_id") is not None
        }
        pct = round(100 * len(matched_ids) / len(bib))
        return f"{len(matched_ids)}/{len(bib)} refs matched ({pct}%, from bib_match — no enrichment block)"

    return "not present"


def _llm_usage_lines(data: dict) -> list[str]:
    """Per-engine token counts from ``extraction.usage.breakdown`` (one row per
    ``(label, provider, model)``; ``UsageExport``). Rows are folded to one line
    per model here — the label dimension is more detail than a summary wants.
    No cost estimate: there is no $/token price table anywhere in the codebase,
    and inventing one is forbidden — tokens only."""
    usage = (data.get("extraction") or {}).get("usage")
    if not isinstance(usage, dict):
        return ["  not present"]
    breakdown = usage.get("breakdown")
    if not isinstance(breakdown, list) or not breakdown:
        return ["  not present"]
    by_model: dict[str, dict[str, int]] = {}
    for row in breakdown:
        if not isinstance(row, dict):
            continue
        model = str(row.get("model") or "unknown")
        bucket = by_model.setdefault(
            model, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        for name in bucket:
            bucket[name] += _as_nonneg_int(row.get(name))
    lines = [
        f"  {model}: in={counts['input_tokens']:,} out={counts['output_tokens']:,} "
        f"total={counts['total_tokens']:,}"
        for model, counts in by_model.items()
    ]
    return lines or ["  not present"]


def _validation_lines(data: dict) -> list[str]:
    """Reuses Task 5's ``_format_validation_line`` (bibr/local/cli.py) —
    same rendering, same hardening against malformed ``errors``/``warnings``/
    ``issues`` shapes."""
    if payload_validation(data) is None:
        return ["  not present"]
    line = _format_validation_line(data)
    if line is None:
        return ["  clean (0 errors, 0 warnings)"]
    lines = [f"  {line.strip()}"]
    # Every finding, errors first: what it is about, what was found, and the
    # code to look up or search for.
    for issue in validation_issues(data):
        glyph = "✗" if issue.get("severity") == "error" else "!"
        subject = validation_subject(issue.get("code"))
        about = f"{subject}: " if subject else ""
        lines.append(
            f"  {glyph} {about}{issue.get('message') or '?'}  [{issue.get('code') or '?'}]"
        )
    return lines


def _processing_note_lines(data: dict) -> list[str]:
    """``extraction.warnings`` (``ExtractionInfo.warnings``): what the run did
    differently from the plain path — a fallback taken, a field recovered, or a
    legacy routine note. Notes about content that may be missing come first, marked
    like a warning."""
    notes = processing_notes(data)
    if not notes:
        return ["  none"]
    lines: list[str] = []
    for note in sorted(notes, key=lambda note: incomplete_part(note) is None):
        code = note.get("code")
        glyph = "!" if incomplete_part(note) else "·"
        tag = "  (routine)" if code in _ROUTINE_NOTES else ""
        lines.append(f"  {glyph} {note.get('message') or '?'}  [{code or '?'}]{tag}")
    return lines


def _print_report(console, data: dict, source: str) -> None:
    from rich.markup import escape

    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        legacy_info = data.get("info")
        metadata = legacy_info if isinstance(legacy_info, dict) else {}

    console.print(f"[bold]bibr inspect[/bold] — {escape(source)}\n", soft_wrap=True)

    console.print(f"Title: {_scalar(metadata, 'title')}", markup=False, soft_wrap=True)
    console.print(f"Authors: {_authors_line(data)}", markup=False, soft_wrap=True)
    console.print(f"DOI: {_scalar(metadata, 'doi')}", markup=False)
    console.print(f"Published: {_scalar(metadata, 'published')}", markup=False)
    console.print(f"Paper type: {_scalar(metadata, 'paper_type')}", markup=False)
    if metadata.get("article_type"):
        console.print(f"Article type: {_scalar(metadata, 'article_type')}", markup=False)
    console.print(f"Extracted by: {_extracted_by(data)}", markup=False)
    console.print()

    console.print(f"Sections: {_count_or_dash(data, 'section')}")
    console.print(f"Sentences: {_count_or_dash(data, 'text')}")
    eq_count = (
        _count_or_dash(data, "equation") if "equation" in data else _count_or_dash(data, "eq")
    )
    stat_part = f"   Stats: {_count_or_dash(data, 'stat')}" if "stat" in data else ""
    console.print(
        f"Tables: {_count_or_dash(data, 'table')}   "
        f"Figures: {_count_or_dash(data, 'figure')}   "
        f"Footnotes: {_count_or_dash(data, 'footnote')}   "
        f"Equations: {eq_count}{stat_part}"
    )
    pub_counts = [
        f"{label}: {len(rows)}"
        for key, label in (
            ("supplement", "Supplements"),
            ("subject", "Subjects"),
            ("contributor", "Contributors"),
            ("review", "Reviews"),
        )
        if isinstance((rows := data.get(key)), list) and rows
    ]
    if pub_counts:
        console.print("   ".join(pub_counts), markup=False)
    console.print()

    console.print("[bold]References[/bold]")
    console.print(f"  Bibliography entries: {_count_or_dash(data, 'bib')}", markup=False)
    for line in _reference_ends(data):
        console.print(line, markup=False, soft_wrap=True)
    console.print(f"  In-text citations: {_citation_coverage(data)}", markup=False)
    console.print(f"  Enrichment: {_enrichment_state(data)}", markup=False)
    console.print()

    console.print("[bold]Validation[/bold]")
    for line in _validation_lines(data):
        console.print(line, markup=False, soft_wrap=True)
    console.print()

    console.print("[bold]Processing notes[/bold]")
    for line in _processing_note_lines(data):
        console.print(line, markup=False, soft_wrap=True)
    console.print()

    console.print("[bold]LLM usage[/bold]")
    for line in _llm_usage_lines(data):
        console.print(line, markup=False)


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _print_archive_summary(console, info, source: str) -> None:
    from rich.markup import escape

    console.print(f"[bold]bibr inspect[/bold] — {escape(source)} [dim](.bibr archive)[/dim]\n")
    ratio = f"{info.compression_ratio:.1f}×" if info.compression_ratio > 0 else "—"
    transforms = f"   Transforms: {', '.join(info.transforms)}" if info.transforms else ""
    console.print(
        f"Format: bibr-archive v{info.format_version} (codec v{info.codec_version})   "
        f"Profile: {info.profile}   Compression: zstd-{info.compression_level}{transforms}",
        markup=False,
    )
    console.print(
        f"Papers: {info.papers}   Blocks: {info.blocks}   "
        f"Figure blobs: {info.figures} ({_fmt_bytes(info.figure_bytes)})",
        markup=False,
    )
    console.print(
        f"Size: {_fmt_bytes(info.archive_bytes)} on disk "
        f"({_fmt_bytes(info.raw_json_bytes)} compact JSON → {ratio})",
        markup=False,
    )
    console.print()
    if info.entries:
        console.print("[bold]Papers[/bold]")
        for entry in info.entries[:10]:
            title = (entry.title or "—")[:68]
            doi = entry.doi or "—"
            console.print(
                f"  {entry.paper_id}   DOI: {doi}   {title}",
                markup=False,
            )
        if len(info.entries) > 10:
            console.print(f"  … +{len(info.entries) - 10} more papers", markup=False)
        console.print()
        first_id = info.entries[0].paper_id
        console.print(
            f"[dim]Inspect one paper: bibr inspect {escape(source)} --paper-id {escape(first_id)}[/dim]"
        )


_PAPERS_LISTED = 20
_ID_WIDTH = 44
_TITLE_WIDTH = 68


def _exports_in(path: Path) -> Iterator[dict[str, Any]]:
    """The exports in one file or shard folder of a folder of results. A JSON file of an
    older bibr counts too, as it does when it is named itself."""
    from bibr.export.tables import _payloads

    if path.suffix.lower() != ".json":
        for _label, payload, _reason in _payloads([path]):
            if payload is not None:
                yield dict(payload)
        return
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return
    if _looks_like_bibr_export(data):
        yield data if data.get("paper_id") else {**data, "paper_id": path.stem}


def _results_in(folder: Path, wanted: str | None = None) -> tuple[int, list[dict[str, Any]]]:
    """How many results *folder* holds and the first of them, or only the one named *wanted*."""
    from bibr.export.tables import (
        PAPER_TABLE,
        _table_source_path,
        list_paper_ids_from_tables,
        read_paper_from_tables,
    )
    from bibr.local.cli.tables import export_files

    total = 0
    first: list[dict[str, Any]] = []
    files, _missing = export_files([str(folder)], allow_tables_dir=True)
    for path in files:
        room = _PAPERS_LISTED - len(first)
        if path.is_dir() and _table_source_path(path, PAPER_TABLE) is not None:
            ids = [i for i in list_paper_ids_from_tables(path) if wanted in (None, i)]
            total += len(ids)
            first += [read_paper_from_tables(path, i) for i in ids[:room]]
            continue
        for paper in _exports_in(path):
            if wanted not in (None, paper["paper_id"], path.stem):
                continue
            total += 1
            if len(first) < _PAPERS_LISTED:
                first.append(paper)
    return total, first


def _inspect_command(folder: Path, paper_id: str | None = None) -> str:
    """The command for *folder*, ready to copy also where a name holds a space."""
    paper = ["--paper-id", paper_id] if paper_id is not None else []
    return ui.command("bibr", "inspect", str(folder), *paper)


def _folder_ledger_report(folder: Path) -> dict[str, Any] | None:
    """Batch report for *folder* (including unclosed ``started`` attempts), or None."""
    from bibr.batch.ledger import LEDGER_FILENAME, Ledger
    from bibr.batch.report import compute_report
    from bibr.batch.runner import _read_run_info, is_out_dir_locked

    ledger = Ledger(folder / LEDGER_FILENAME)
    if not ledger.path.is_file():
        return None
    try:
        locked = is_out_dir_locked(folder)
        active_run_id = _read_run_info(folder).get("run_id") if locked else None
        return compute_report(
            ledger.read(started=True),
            active_lock=locked,
            active_run_id=str(active_run_id) if active_run_id else None,
        )
    except (OSError, ValueError):
        return None


def _failed_papers_line(folder: Path) -> str | None:
    """The papers that a batch in *folder* could not read, and where the reasons are."""
    from bibr.batch.report import name_papers

    report = _folder_ledger_report(folder)
    if report is None:
        return None
    failures = report["failures"]
    failed_names = [name for group in failures["papers"].values() for name in group]
    in_progress_names = list(failures.get("in_progress_papers") or ())
    unfinished_names = list(
        failures.get("unfinished_papers")
        or (() if in_progress_names else (failures.get("unfinished") or ()))
    )
    parts: list[str] = []
    if failed_names:
        count = "1 paper" if len(failed_names) == 1 else f"{len(failed_names)} papers"
        parts.append(f"{count} failed: {name_papers(failed_names)}")
    if in_progress_names:
        count = "1 paper" if len(in_progress_names) == 1 else f"{len(in_progress_names)} papers"
        parts.append(f"{count} in progress (no result yet): {name_papers(in_progress_names)}")
    if unfinished_names:
        count = "1 paper" if len(unfinished_names) == 1 else f"{len(unfinished_names)} papers"
        parts.append(f"{count} ended without a result: {name_papers(unfinished_names)}")
    if not parts:
        return None
    command = ui.command("bibr", "batch", "report", str(folder))
    return f"! {'; '.join(parts)}. The reasons: {command}"


def _failed_paper_reason(folder: Path, paper_id: str) -> str | None:
    """Why *paper_id* has no export in *folder* according to its batch ledger, or None."""
    report = _folder_ledger_report(folder)
    if report is None:
        return None
    failures = report["failures"]
    command = ui.command("bibr", "batch", "report", str(folder))
    for code, names in failures["papers"].items():
        if paper_id in names:
            return (
                f"{folder} has no export for {paper_id!r} because it failed ({code}). "
                f"The reasons: {command}"
            )
    in_progress_names = set(failures.get("in_progress_papers") or ())
    unfinished_names = set(failures.get("unfinished_papers") or ())
    if paper_id in in_progress_names:
        return (
            f"{folder} has no export for {paper_id!r} (is still in progress). "
            f"The details: {command}"
        )
    if paper_id in unfinished_names or paper_id in (failures.get("unfinished") or ()):
        state = (
            "is still in progress"
            if (not unfinished_names and failures.get("in_progress"))
            else "ended without a verdict"
        )
        return f"{folder} has no export for {paper_id!r} ({state}). The details: {command}"
    return None


def _print_results(console, folder: Path, total: int, papers: list[dict[str, Any]]) -> None:
    """The papers of a folder of results: name, title and what to look at."""
    from rich.markup import escape

    console.print(
        f"[bold]bibr inspect[/bold] — {escape(str(folder))} [dim]({total} papers)[/dim]\n",
        soft_wrap=True,
    )
    width = min(max(len(paper["paper_id"]) for paper in papers), _ID_WIDTH)
    for paper in papers:
        metadata = paper.get("metadata")
        title = metadata.get("title") if isinstance(metadata, dict) else None
        title = title if isinstance(title, str) and title else "no title"
        if len(title) > _TITLE_WIDTH:
            title = title[: _TITLE_WIDTH - 1].rstrip() + "…"
        marks = []
        if parts := incomplete_parts(paper):
            marks.append(f"! {', '.join(parts)} may be incomplete")
        if review := _review_counts(paper):
            marks.append(f"{ui.SEP} {review}")
        console.print(
            f"  {paper['paper_id']:<{width}}   {'   '.join([title, *marks])}",
            markup=False,
            soft_wrap=True,
        )
    if total > len(papers):
        console.print(f"  … and {total - len(papers)} more", markup=False)
    console.print()
    console.print(
        f"One paper: {_inspect_command(folder, papers[0]['paper_id'])}",
        markup=False,
        soft_wrap=True,
    )


def _inspect_folder(folder: Path, paper_id: str | None) -> int:
    """The report on a folder of results; the exit code as for one file."""
    import sys

    from rich.console import Console

    try:
        total, papers = _results_in(folder, paper_id)
    except (OSError, KeyError, ValueError) as e:
        print(f"bibr inspect: {e}", file=sys.stderr)
        return 1
    if not papers:
        if paper_id is None:
            failed = _failed_papers_line(folder)
            message = (
                f"{folder} holds no results of bibr ({failed.lstrip('! ')})"
                if failed
                else f"{folder} holds no results of bibr"
            )
        else:
            message = _failed_paper_reason(folder, paper_id) or (
                f"{folder} holds no paper {paper_id!r}. For the list: {_inspect_command(folder)}"
            )
        print(f"bibr inspect: {message}", file=sys.stderr)
        return 1
    console = Console(width=120)
    if total == 1 or paper_id is not None:
        _print_report(console, papers[0], f"{folder}: {papers[0]['paper_id']}")
    else:
        _print_results(console, folder, total, papers)
    if paper_id is None and (failed := _failed_papers_line(folder)):
        console.print()
        console.print(failed, markup=False, soft_wrap=True)
    return 0


def _in_the_tables_instead(path: Path) -> str | None:
    """The command for a result that was asked for as ``<folder>/<paper>.json`` and is in
    the tables or shards of that folder."""
    if not path.parent.is_dir():
        return None
    try:
        found = _results_in(path.parent, path.stem)[0]
    except (OSError, KeyError, ValueError):
        return None
    return _inspect_command(path.parent, path.stem) if found else None


def run_inspect(json_file: str, *, paper_id: str | None = None) -> int:
    """Print the report for *json_file* (JSON, ``.bibr`` archive or a folder of results) to
    stdout; return the process exit code (0 on success, 1 on a read/parse/shape error).
    Never raises — every error path is caught and reported as a single clear stderr line."""
    import sys

    from rich.console import Console

    path = Path(json_file)
    if path.is_dir():
        return _inspect_folder(path, paper_id)
    if not path.exists() and (command := _in_the_tables_instead(path)):
        print(
            f"bibr inspect: there is no file {json_file}. This batch did not write one file for "
            f"each paper. Use: {command}",
            file=sys.stderr,
        )
        return 1

    from bibr.export.archive import ArchiveError, inspect_archive, is_bibr_archive, read_archive

    if path.suffix.lower() == ".bibr" or is_bibr_archive(path):
        console = Console(width=120)
        try:
            info = inspect_archive(path)
            if info.papers > 1 and paper_id is None:
                _print_archive_summary(console, info, json_file)
                return 0
            data = read_archive(path, paper_id=paper_id, verify=True)
            _print_report(console, data, json_file)
            ratio = f"{info.compression_ratio:.1f}×" if info.compression_ratio > 0 else "—"
            entry = next((e for e in info.entries if e.paper_id == data.get("paper_id")), None)
            console.print()
            console.print("[bold]Archive[/bold]")
            console.print(
                f"  Profile: {info.profile} (zstd-{info.compression_level})   "
                f"Size: {_fmt_bytes(info.archive_bytes)} "
                f"({_fmt_bytes(info.raw_json_bytes)} compact JSON → {ratio})",
                markup=False,
            )
            if entry is not None:
                console.print(
                    f"  Content SHA-256: {entry.content_sha256[:16]}…   "
                    f"Export SHA-256: {entry.export_sha256[:16]}…",
                    markup=False,
                )
            return 0
        except (OSError, KeyError, ValueError, ArchiveError) as e:
            print(f"bibr inspect: {e}", file=sys.stderr)
            return 1

    if paper_id is not None:
        print(
            "bibr inspect: --paper-id is for a folder of results or a .bibr archive",
            file=sys.stderr,
        )
        return 1

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"bibr inspect: cannot read {json_file}: {e}", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        # Binary/non-UTF-8 input (e.g. the wrong file entirely) — a
        # UnicodeDecodeError is a ValueError subclass, not an OSError, so it
        # needs its own clause; without it, this crashes with a raw
        # traceback instead of the required clean exit-1 message.
        print(
            f"bibr inspect: {json_file} is not valid UTF-8 text (not a bibr export)",
            file=sys.stderr,
        )
        return 1

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(
            f"bibr inspect: {json_file} is not valid JSON ({e.msg} at line {e.lineno})",
            file=sys.stderr,
        )
        return 1

    if not _looks_like_bibr_export(data):
        print(
            f"bibr inspect: {json_file} does not look like a bibr export "
            "(no recognizable bibr fields)",
            file=sys.stderr,
        )
        return 1

    console = Console(width=120)
    try:
        _print_report(console, data, json_file)
    except Exception as e:  # noqa: BLE001 — a rendering bug must not traceback on the user
        print(f"bibr inspect: internal error rendering {json_file}: {e}", file=sys.stderr)
        return 1
    return 0

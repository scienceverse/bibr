"""Ledger statistics for ``bibr batch report`` and the end-of-run summary.

Everything here is computed from ``outcomes.jsonl`` lines alone — no export
is re-read. Paper-level counts use the *latest* attempt per ``paper_id``
(a resumed run's earlier failures are history, not state); latency,
stage shares, tokens and reference counts use successful attempts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from bibr.batch.ledger import (
    INTERRUPTED,
    MAX_UNSETTLED_FAILURES,
    MODEL_OVERRIDE_FAILED,
    PROCESS_KILLED,
    STARTED,
    fell_back_on_override,
    is_unsettled_failure,
)
from bibr.pipeline.stages.export import _OVERLAPPED_TIMINGS
from bibr.processing_warnings import INCOMPLETE_PARTS, WarningCode

TOP_WARNINGS = 10
# Papers the table names for each part that may be missing; the JSON has them all.
NAMED_PAPERS = 5

# Steps whose name in the code says little, or is wrong for a run without an OCR model.
STAGE_NAMES = {"ocr": "reading", "parse_segment": "parsing"}

# Warning codes that describe the run, not a problem with the paper: older
# fast/lite exports recorded LLM_SKIPPED on every paper. Kept so reports over
# older ledgers keep it under warnings.expected and out of the warnings count.
EXPECTED_WARNINGS = frozenset({WarningCode.LLM_SKIPPED})

# What the warnings row says for the codes a batch meets most; any other code is
# shown as it is. ``bibr batch --json`` and ``bibr batch report --json`` keep the codes.
WARNING_PHRASES = {
    "OCR_REGION_FAILED": "OCR region failed",
    "OCR_PAGE_FAILED": "OCR page failed",
    "OCR_SPECIALIST_FAILED": "formula or table recognition failed",
    "OCR_OUTPUT_TRUNCATED": "OCR output cut off",
    "OCR_TABLE_DROPPED": "table dropped",
    "OCR_TEXT_LAYER_FALLBACK": "OCR fell back to the text layer",
    "OCR_BACKEND_UNAVAILABLE": "no OCR backend, text layer only",
    "TEXT_LAYER_PAGE_UNUSABLE": "page without a usable text layer",
    "TEXT_LAYER_REGION_UNREAD": "regions not in the text layer",
    "TEXT_LAYER_TABLE_REBUILT": "table rebuilt from the text layer",
    "TEXT_LAYER_FORMULA_TEXT": "formula read as plain text",
    "TEXT_LAYER_GLYPHS_UNMAPPED": "unmapped glyphs",
    "TEXT_LAYER_PRIVATE_USE_DROPPED": "private-use characters dropped",
    "LOW_TEXT_QUALITY": "low text quality",
    "SECTION_CLASSIFIER_FAILED": "section classifier failed",
    "PAPER_CLASSIFICATION_FAILED": "paper classification failed",
    "AUTHORS_EMPTY": "no authors",
    "FRONT_TAGGER_UNAVAILABLE": "front matter not read",
    "FRONT_TAGGER_FLAGGED": "front matter flagged",
    "FRONT_MATTER_NOT_READ": "front matter not read (no layout)",
    "SELF_CITATION_FILLED": "title/authors from the paper's own citation",
    "REF_SECTION_NOT_FOUND": "no reference section",
    "REF_SECTION_INFERRED": "reference section inferred",
    "REF_FOOTNOTE_CITATIONS": "references read from footnotes",
    "REF_SEG_GEOM_CASCADE": "reference split: geometry declined",
    "REF_SEG_REGION_CASCADE": "reference split: regions declined",
    "REF_SEG_REGION_RECOVERY": "reference split: recovered from regions",
    "REF_SEG_CRF_FALLBACK": "reference split without the LLM",
    "REF_SEG_MARKER_SPLIT_RECOVERY": "reference split: on printed markers",
    "REF_SEG_FAILED": "no references split",
    "REF_SEG_NOT_SPLIT": "reference list not split",
    "REF_SEG_MERGE_SPLIT": "merged references split",
    "REF_PARSE_TRUNCATED": "long reference parsed in part",
    "REF_PARSE_LOST": "references lost",
    "REF_UNDER_EXTRACTION_SUSPECTED": "fewer references than cited",
    "CROSSREF_ENRICHMENT_TIMEOUT": "Crossref timed out",
    "CROSSREF_ENRICHMENT_FAILED": "Crossref failed",
    "ROR_MATCHING_TIMEOUT": "ROR timed out",
    "ROR_MATCHING_FAILED": "ROR failed",
    "MODEL_OVERRIDE_INFERENCE_FAILED": "overridden model failed",
    "PUBLICATION_DATE_COMPLETED": "publication date completed",
    "STATEMENT_TAGGER": "statement found by its content",
    "STATEMENT_LEXICAL_FALLBACK": "statement found by its wording",
}


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def compute_report(
    entries: Iterable[Mapping[str, Any]],
    *,
    run_id: str | None = None,
    active_lock: bool = False,
    active_run_id: str | None = None,
) -> dict[str, Any]:
    """Aggregate ledger *entries* (optionally only those from *run_id*).

    When ``started`` lines are included (``Ledger.read(started=True)``), papers
    whose run died before writing a verdict are surfaced instead of disappearing:
    one that hit :data:`MAX_UNSETTLED_FAILURES` unclosed attempts is reported
    under ``process_killed``, while fewer open attempts are reported under
    ``unfinished`` (or ``in_progress`` for the active run when *active_lock* is True).
    """
    entries = list(entries)
    scoped = [dict(e) for e in entries if run_id is None or e.get("run_id") == run_id]
    rows = [r for r in scoped if r.get("status") != STARTED]
    # Track unclosed ``started`` attempts across the full ledger so papers that
    # repeatedly killed the process (OOM / native crash) are never invisible.
    unsettled_counts: dict[str, int] = {}
    open_started: dict[str, dict[str, Any]] = {}
    for entry in entries:
        pid = str(entry.get("paper_id"))
        status = entry.get("status")
        if status == STARTED:
            if pid in open_started:
                unsettled_counts[pid] = unsettled_counts.get(pid, 0) + 1
            open_started[pid] = dict(entry)
            continue
        open_started.pop(pid, None)
        if status == "ok":
            unsettled_counts.pop(pid, None)
        elif is_unsettled_failure(entry):
            unsettled_counts[pid] = unsettled_counts.get(pid, 0) + 1
    for pid in open_started:
        unsettled_counts[pid] = unsettled_counts.get(pid, 0) + 1

    # Attempt counts using the same pairing rule as Ledger.attempts(): a verdict
    # closes the attempt its matching started line opened; unclosed starts each
    # count as an attempt.
    scoped_attempts: dict[str, int] = {}
    open_attempt_ids: dict[str, tuple[Any, Any]] = {}
    for entry in scoped:
        pid = str(entry.get("paper_id"))
        identity = entry.get("run_id"), entry.get("attempt")
        if entry.get("status") == STARTED:
            open_attempt_ids[pid] = identity
        elif open_attempt_ids.pop(pid, None) == identity:
            continue
        scoped_attempts[pid] = scoped_attempts.get(pid, 0) + 1

    # Fallbacks in a row per paper over the whole ledger: a resume runs a paper
    # whose export fell back again until it has fallen back the cap's times.
    in_a_row: dict[str, int] = {}
    for entry in entries:
        if entry.get("status") == "ok":
            pid = str(entry.get("paper_id"))
            in_a_row[pid] = in_a_row.get(pid, 0) + 1 if fell_back_on_override(entry) else 0

    latest: dict[str, dict] = {}
    for row in rows:
        latest[str(row.get("paper_id"))] = row

    # When a lock is active, only open ``started`` entries from the active run
    # are genuinely in progress; older orphaned starts stay unfinished or capped.
    live_run_id: str | None = None
    if active_lock:
        if active_run_id is not None:
            live_run_id = active_run_id
        elif open_started:
            live_run_id = next(
                (
                    str(e.get("run_id"))
                    for e in reversed(entries)
                    if e.get("status") == STARTED
                    and str(e.get("paper_id")) in open_started
                    and e.get("run_id") is not None
                ),
                None,
            )

    # Papers in scope that have an open ``started`` line. A single killed forced
    # re-run leaves an earlier ``ok`` intact, but hitting MAX_UNSETTLED_FAILURES
    # kills surfaces the paper as process_killed.
    scoped_open_pids = [
        pid
        for pid, entry in open_started.items()
        if (run_id is None or entry.get("run_id") == run_id)
        and (
            pid not in latest
            or latest[pid].get("status") != "ok"
            or unsettled_counts.get(pid, 0) >= MAX_UNSETTLED_FAILURES
        )
    ]
    killed_capped: list[dict[str, Any]] = []
    unfinished_papers: list[str] = []
    in_progress_papers: list[str] = []
    for pid in scoped_open_pids:
        if (
            pid in latest
            and latest[pid].get("status") != "ok"
            and latest[pid].get("error_code")
            not in (
                None,
                INTERRUPTED,
                MODEL_OVERRIDE_FAILED,
            )
        ):
            continue  # already counted under its real failure verdict
        entry_run = open_started[pid].get("run_id")
        is_live = active_lock and (live_run_id is None or str(entry_run) == str(live_run_id))
        if is_live:
            latest.pop(pid, None)
            in_progress_papers.append(pid)
        elif unsettled_counts.get(pid, 0) >= MAX_UNSETTLED_FAILURES:
            killed_capped.append(
                {"paper_id": pid, "status": "failed", "error_code": PROCESS_KILLED}
            )
            latest[pid] = killed_capped[-1]
        elif pid not in latest or latest[pid].get("status") != "ok":
            latest.pop(pid, None)
            unfinished_papers.append(pid)

    ok_latest = [r for r in latest.values() if r.get("status") == "ok"]
    # A paper the run stopped on a model override before it finished has no
    # verdict of its own (bibr.utils.model_overrides): not a failed paper.
    not_finished = [
        r
        for r in latest.values()
        if r.get("status") != "ok" and r.get("error_code") == MODEL_OVERRIDE_FAILED
    ]
    # Interrupted (Ctrl-C, SIGTERM) before it finished: no verdict either, and a
    # resumed run processes it again.
    interrupted = [
        r for r in latest.values() if r.get("status") != "ok" and r.get("error_code") == INTERRUPTED
    ]
    failed_latest = [
        r
        for r in latest.values()
        if r.get("status") != "ok"
        and r.get("error_code") not in (MODEL_OVERRIDE_FAILED, INTERRUPTED)
    ]
    ok_attempts = [r for r in rows if r.get("status") == "ok"]

    # Run window: earliest start to latest finish across every attempt.
    starts = [d for d in (_parse_iso(r.get("started_at")) for r in rows) if d is not None]
    ends = [d for d in (_parse_iso(r.get("finished_at")) for r in rows) if d is not None]
    window_start = min(starts) if starts else None
    window_end = max(ends) if ends else None
    hours = (
        max((window_end - window_start).total_seconds(), 0.0) / 3600.0
        if window_start and window_end
        else 0.0
    )
    throughput = (len(ok_latest) / hours) if hours > 0 else None

    durations = [d for d in (_number(r.get("duration_s")) for r in ok_attempts) if d is not None]

    stage_totals: dict[str, float] = {}
    for row in ok_attempts:
        times = row.get("stage_times")
        if not isinstance(times, Mapping):
            continue
        for stage, seconds in times.items():
            if str(stage) in _OVERLAPPED_TIMINGS:
                # Timers that overlap another stage's wall clock (e.g. the
                # prefetch runs under extract) are already inside that stage's
                # share; counting them again deflates the real stages.
                continue
            value = _number(seconds)
            if value is None:
                continue
            stage_totals[str(stage)] = stage_totals.get(str(stage), 0.0) + value
    stage_sum = sum(stage_totals.values())
    stage_shares = (
        {
            stage: round(seconds / stage_sum * 100.0, 1)
            for stage, seconds in sorted(stage_totals.items(), key=lambda kv: -kv[1])
        }
        if stage_sum > 0
        else {}
    )

    token_rows = [t for t in (_number(r.get("llm_tokens")) for r in ok_attempts) if t is not None]
    total_tokens = int(sum(token_rows))

    refs = [n for n in (_number(r.get("n_refs")) for r in ok_latest) if n is not None]
    matched = [n for n in (_number(r.get("n_matched")) for r in ok_latest) if n is not None]
    total_refs = int(sum(refs))
    total_matched = int(sum(matched))

    by_code: dict[str, int] = {}
    by_stage: dict[str, int] = {}
    failed_papers: dict[str, list[str]] = {}
    for row in failed_latest:
        code = str(row.get("error_code") or "unknown")
        by_code[code] = by_code.get(code, 0) + 1
        failed_papers.setdefault(code, []).append(str(row.get("paper_id")))
        stage = row.get("failed_stage")
        if stage:
            by_stage[str(stage)] = by_stage.get(str(stage), 0) + 1

    warning_counts: dict[str, int] = {}
    expected_counts: dict[str, int] = {}
    papers_with_warnings = 0
    incomplete: dict[str, list[str]] = {}
    for row in ok_latest:
        warnings = row.get("warnings")
        if not isinstance(warnings, Mapping):
            continue
        count = _number(warnings.get("count")) or 0
        codes = warnings.get("codes")
        expected = 0
        if isinstance(codes, Mapping):
            for key, value in codes.items():
                n = _number(value)
                if n is None:
                    continue
                target = expected_counts if str(key) in EXPECTED_WARNINGS else warning_counts
                target[str(key)] = target.get(str(key), 0) + int(n)
                if str(key) in EXPECTED_WARNINGS:
                    expected += int(n)
                part = INCOMPLETE_PARTS.get(str(key))
                name = str(row.get("paper_id"))
                if part and name not in incomplete.setdefault(part, []):
                    incomplete[part].append(name)
        if count - expected > 0:
            papers_with_warnings += 1
    top_warnings = sorted(warning_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_WARNINGS]
    versions = _versions(latest)
    # The table at the end of a resumed run is about its own papers. The folder can hold
    # more of them, read by the version before an update.
    folder = _versions({str(e.get("paper_id")): e for e in entries if e.get("status") != STARTED})

    papers_block: dict[str, Any] = {
        "total": len(latest) + len(unfinished_papers) + len(in_progress_papers),
        "ok": len(ok_latest),
        "failed": len(failed_latest),
        # Interrupted before it finished; a resume runs them.
        "interrupted": len(interrupted),
        # Not finished because the run stopped on a model override; a resume runs them.
        "stopped_on_model_override": len(not_finished),
        # ok, but an overridden model raised on them and they fell back; a resume runs
        # them, until they have fallen back MAX_UNSETTLED_FAILURES times in a row.
        "fell_back_on_model_override": sum(1 for r in ok_latest if fell_back_on_override(r)),
        # Of those, the papers that have reached that cap: they wait for --retry-failed.
        "fell_back_capped": sum(
            1
            for r in ok_latest
            if fell_back_on_override(r)
            and in_a_row.get(str(r.get("paper_id")), 0) >= MAX_UNSETTLED_FAILURES
        ),
        "attempts": sum(scoped_attempts.values()),
    }
    if unfinished_papers or in_progress_papers:
        papers_block["unfinished"] = len(unfinished_papers) + len(in_progress_papers)
    if in_progress_papers:
        papers_block["in_progress"] = len(in_progress_papers)

    failures_block: dict[str, Any] = {
        "by_error_code": dict(sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_failed_stage": dict(sorted(by_stage.items(), key=lambda kv: (-kv[1], kv[0]))),
        "papers": failed_papers,
    }
    if unfinished_papers or in_progress_papers:
        failures_block["unfinished"] = [*unfinished_papers, *in_progress_papers]
        failures_block["in_progress"] = bool(in_progress_papers)
    if in_progress_papers:
        failures_block["in_progress_papers"] = in_progress_papers
    if unfinished_papers:
        failures_block["unfinished_papers"] = unfinished_papers

    return {
        "run_id": run_id,
        "papers": papers_block,
        # One file under several names: each name is a paper in the counts above.
        "same_file": _same_files(ok_latest),
        # The papers whose latest result is there, by the bibr that read them.
        "bibr_versions": versions,
        **({"bibr_versions_in_folder": folder} if run_id is not None else {}),
        "window": {
            "started_at": window_start.isoformat(timespec="seconds") if window_start else None,
            "finished_at": window_end.isoformat(timespec="seconds") if window_end else None,
            "hours": round(hours, 3),
        },
        "throughput_per_hour": round(throughput, 2) if throughput is not None else None,
        "latency_s": {
            "n": len(durations),
            "p50": _round(_percentile(durations, 0.5)),
            "p90": _round(_percentile(durations, 0.9)),
            "max": _round(max(durations)) if durations else None,
            "mean": _round(sum(durations) / len(durations)) if durations else None,
        },
        "stage_shares_pct": stage_shares,
        "llm_tokens": {
            "total": total_tokens,
            "papers": len(token_rows),
            "mean_per_paper": _round(total_tokens / len(token_rows)) if token_rows else None,
        },
        "references": {
            "total": total_refs,
            "matched": total_matched,
            # Whether any run looked the references up; without that, none can match.
            "looked_up": total_matched > 0 or "enrich" in stage_totals,
            "match_rate": _round(total_matched / total_refs) if total_refs else None,
            "mean_per_paper": _round(total_refs / len(refs)) if refs else None,
        },
        "failures": failures_block,
        "warnings": {
            # Papers with a warning other than an EXPECTED_WARNINGS one.
            "papers_with_warnings": papers_with_warnings,
            "top": [{"warning": key, "count": count} for key, count in top_warnings],
            # EXPECTED_WARNINGS codes (legacy LLM_SKIPPED): not counted above.
            "expected": [
                {"warning": key, "count": count}
                for key, count in sorted(expected_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
            # Papers that may lack content, by the part (INCOMPLETE_PARTS).
            "incomplete": {
                "papers": len({name for names in incomplete.values() for name in names}),
                "parts": incomplete,
            },
        },
    }


def _papers(n: int) -> str:
    return "paper" if n == 1 else "papers"


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _fmt_seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}s"


def _fmt_length(seconds: float) -> str:
    """A length of time in the two units that fit it: 43 s, 12 min 30 s, 18 h 12 min, 2 d 3 h."""
    left = round(seconds)
    if left < 60:
        return f"{left} s"
    for large, big, small, unit in ((3600, 60, 1, "min s"), (86400, 3600, 60, "h min")):
        if left < large:
            first, second = unit.split()
            return f"{left // big} {first} {left % big // small} {second}"
    return f"{left // 86400} d {left % 86400 // 3600} h"


def _fmt_window(started_at: str, finished_at: str) -> str:
    """When a run started and ended on this computer's clock, and how long that is."""
    start, end = (datetime.fromisoformat(at).astimezone() for at in (started_at, finished_at))
    until = f"{end:%H:%M:%S}" if start.date() == end.date() else f"{end:%Y-%m-%d %H:%M:%S}"
    length = _fmt_length((end - start).total_seconds())
    return f"{start:%Y-%m-%d %H:%M:%S} → {until} ({length})"


def name_papers(names: Sequence[str]) -> str:
    """The first of *names*, and how many more there are."""
    more = len(names) - NAMED_PAPERS
    return ", ".join(names[:NAMED_PAPERS]) + (f" and {more} more" if more > 0 else "")


def _same_files(rows: Iterable[Mapping[str, Any]]) -> list[list[str]]:
    """The papers of *rows* that are one file, for each file that has several names."""
    by_content: dict[str, list[str]] = {}
    for row in rows:
        if sha := row.get("sha256"):
            by_content.setdefault(str(sha), []).append(str(row.get("paper_id")))
    return [names for names in by_content.values() if len(names) > 1]


def _versions(latest: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """How many papers each bibr has read, from the *latest* line of each paper."""
    read = Counter(
        str(row["bibr_version"])
        for row in latest.values()
        if row.get("status") == "ok" and row.get("bibr_version")
    )
    return dict(read.most_common())


def _fmt_counts(counts: Mapping[str, int], *, limit: int | None = None) -> str:
    items = list(counts.items())
    if limit is not None:
        items = items[:limit]
    return " · ".join(f"{key} ×{count}" for key, count in items) if items else "—"


def render_report(report: Mapping[str, Any], *, title: str = "bibr batch report") -> str:
    """Compact, plain-text table of :func:`compute_report`'s output."""
    papers = report["papers"]
    window = report["window"]
    latency = report["latency_s"]
    tokens = report["llm_tokens"]
    refs = report["references"]
    failures = report["failures"]
    warnings = report["warnings"]

    rows: list[tuple[str, str]] = []
    stopped = papers.get("stopped_on_model_override") or 0
    capped = papers.get("fell_back_capped") or 0
    fell_back = (papers.get("fell_back_on_model_override") or 0) - capped
    interrupted = papers.get("interrupted") or 0
    in_progress_n = papers.get("in_progress") or 0
    unfinished_total = papers.get("unfinished") or 0
    in_progress_flag = bool(failures.get("in_progress"))
    if in_progress_n:
        dead_unfinished_n = max(unfinished_total - in_progress_n, 0)
    elif in_progress_flag:
        in_progress_n = unfinished_total
        dead_unfinished_n = 0
    else:
        dead_unfinished_n = unfinished_total
    attempts = papers["attempts"]
    rows.append(
        (
            "papers",
            f"{papers['ok']} ok · {papers['failed']} failed · "
            + (f"{interrupted} interrupted · " if interrupted else "")
            + (f"{in_progress_n} in progress · " if in_progress_n else "")
            + (f"{dead_unfinished_n} unfinished · " if dead_unfinished_n else "")
            + (f"{stopped} not finished · " if stopped else "")
            + f"{papers['total']} total ({attempts} {'attempt' if attempts == 1 else 'attempts'})",
        )
    )
    if stopped or fell_back:
        parts = []
        if stopped:
            parts.append(
                f"the run stopped on a model override: {stopped} "
                f"{_papers(stopped)} not finished, through no fault of the PDF"
            )
        if fell_back:
            parts.append(
                f"{fell_back} {_papers(fell_back)} fell back from an overridden model "
                "(MODEL_OVERRIDE_INFERENCE_FAILED)"
            )
        tail = "a resumed run processes them again"
        if fell_back:
            tail += f", until each has fallen back {MAX_UNSETTLED_FAILURES} times in a row"
        rows.append(("override", "; ".join(parts) + "; " + tail))
    if capped:
        rows.append(
            (
                "override",
                f"{capped} {_papers(capped)} fell back on a model override "
                f"{MAX_UNSETTLED_FAILURES} times in a row; a resumed run skips them: rerun with "
                "--retry-failed after fixing the model",
            )
        )
    if same := report.get("same_file"):
        files = name_papers([" = ".join(names) for names in same])
        rows.append(("same file", f"{files} (counted as separate papers)"))
    versions = report.get("bibr_versions") or {}
    in_folder = report.get("bibr_versions_in_folder") or {}
    where = ""
    if versions and len(in_folder) > 1:
        versions, where = in_folder, " in this folder"
    if len(versions) == 1:
        rows.append(("version", next(iter(versions))))
    elif versions:
        rows.append(
            (
                "versions",
                f"{_fmt_counts(versions)}{where}: their results can differ; "
                "bibr batch --force reads every paper again",
            )
        )
    if window["started_at"]:
        rows.append(
            (
                "window",
                _fmt_window(window["started_at"], window["finished_at"]),
            )
        )
    tp = report["throughput_per_hour"]
    rows.append(("throughput", "—" if tp is None else f"{tp:.1f} papers/h"))
    rows.append(
        (
            "per paper",
            f"half within {_fmt_seconds(latency['p50'])} · "
            f"9 in 10 within {_fmt_seconds(latency['p90'])} · "
            f"longest {_fmt_seconds(latency['max'])}",
        )
    )
    # Stages under half a percent would print as 0%.
    shares = {
        STAGE_NAMES.get(stage, stage): pct
        for stage, pct in report["stage_shares_pct"].items()
        if pct >= 0.5
    }
    rows.append(
        (
            "stage share",
            " · ".join(f"{stage} {pct:.0f}%" for stage, pct in shares.items()) if shares else "—",
        )
    )
    mean_tokens = tokens["mean_per_paper"]
    if tokens["total"]:
        rows.append(
            (
                "llm tokens",
                f"{tokens['total']:,} total"
                + (f" · {mean_tokens:,.0f} / paper" if mean_tokens is not None else ""),
            )
        )
    rate = refs["match_rate"]
    mean_refs = refs["mean_per_paper"]
    matched = ""
    if refs.get("looked_up", True):
        share = f" ({rate * 100:.0f}%)" if rate is not None else ""
        matched = f" · {refs['matched']:,} matched{share}"
    rows.append(
        (
            "references",
            f"{refs['total']:,} refs{matched}"
            + (f" · {mean_refs:.1f} / paper" if mean_refs is not None else ""),
        )
    )
    named = failures.get("papers") or {}
    failure_text = (
        " · ".join(
            f"{code} ×{count}" + (f": {name_papers(named[code])}" if code in named else "")
            for code, count in failures["by_error_code"].items()
        )
        or "—"
    )
    if failures["by_failed_stage"]:
        failure_text += f" | stage: {_fmt_counts(failures['by_failed_stage'])}"
    rows.append(("failures", failure_text))
    in_progress_names = failures.get("in_progress_papers") or (
        failures.get("unfinished") if in_progress_flag and not dead_unfinished_n else ()
    )
    dead_unfinished_names = failures.get("unfinished_papers") or (
        failures.get("unfinished") if not in_progress_flag else ()
    )
    if in_progress_names:
        rows.append(
            ("in progress", f"{name_papers(in_progress_names)} (no result yet (batch is running))")
        )
    if dead_unfinished_names:
        rows.append(
            (
                "unfinished",
                f"{name_papers(dead_unfinished_names)} "
                "(ended without a verdict; a resumed run tries them alone)",
            )
        )
    gaps = warnings.get("incomplete") or {"papers": 0, "parts": {}}
    if gaps["papers"]:
        missing = " · ".join(
            f"{part}: {name_papers(names)}" for part, names in gaps["parts"].items()
        )
        rows.append(
            ("gaps", f"{gaps['papers']} {_papers(gaps['papers'])} may lack content · {missing}")
        )
    n_warned = warnings["papers_with_warnings"]
    rows.append(
        (
            "notes",
            f"{n_warned} {_papers(n_warned)}"
            + (
                " · "
                + _fmt_counts(
                    {WARNING_PHRASES.get(w["warning"], w["warning"]): w["count"] for w in top}
                )
                if (top := warnings["top"])
                else ""
            ),
        )
    )

    width = max(len(label) for label, _ in rows)
    lines = [title]
    lines.extend(f"  {label:<{width}}  {value}" for label, value in rows)
    return "\n".join(lines)

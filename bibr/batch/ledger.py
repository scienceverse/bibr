"""The ``outcomes.jsonl`` ledger: one JSON verdict line per attempt, append-only.

Every paper a run touches gets exactly one verdict line per attempt, success
or failure, so the run is auditable even for papers that produced no export.
The local executor also writes a ``started`` line before each paper runs;
one with no verdict after it is a run killed outright (out of memory, a
native crash). :meth:`Ledger.read` returns verdict lines unless asked for
both. Resume semantics read the *latest* verdict per ``paper_id``:

* ``ok`` → skipped (unless ``--force``, or the input is now other bytes),
  except an export on which an overridden model raised and the paper fell
  back (:func:`fell_back_on_override`), which is run again, as a crash is,
  until it has fallen back :data:`MAX_UNSETTLED_FAILURES` times in a row;
* ``failed`` → skipped unless ``--retry-failed`` (or ``--force``), except
  (:func:`reruns_by_default`) a paper that never got a verdict — the run was
  interrupted, or the serve refused the token — which is always picked up
  again, and a crash or a service outage (a killed run included), which is
  picked up again until the paper has failed that way
  :data:`MAX_UNSETTLED_FAILURES` times.

Schema (see ``docs/guides/batch.md`` for the table):

``paper_id, stem, path, sha256, bytes, status, error_code, failed_stage,
error, started_at, finished_at, duration_s, stage_times, llm_tokens,
llm_input_tokens, llm_output_tokens, n_refs, n_matched, n_sentences,
warnings, bibr_version, build_sha, executor, attempt, run_id`` plus
``companion_path`` and ``companion_sha256`` for a paired PDF, or ``job_id``
and ``retries`` for the remote executor.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bibr.batch.manifest import BatchItem, resolved_path, sha256_file, sha256_if_readable
from bibr.validation import payload_validation

logger = logging.getLogger(__name__)

LEDGER_FILENAME = "outcomes.jsonl"
ERROR_TEXT_LIMIT = 800
WARNING_SAMPLE = 3
WARNING_TEXT_LIMIT = 200
STARTED = "started"  # the status of a line written before the paper runs
INTERRUPTED = "interrupted"
PROCESS_KILLED = "process_killed"
UPSTREAM_UNAVAILABLE = "upstream_unavailable"
CHUNK_ERROR = "chunk_error"
# The export could not be written: usually the machine's (a full disk, a
# permission), so it counts as a crash below.
OUTPUT_WRITE_FAILED = "output_write_failed"
# A model setting changed from its default names a model that does not exist;
# the run stops (bibr.utils.model_overrides).
MODEL_OVERRIDE_FAILED = "model_override_failed"
# Failed lines that say nothing about the paper, which never got a verdict:
# the run was stopped, or the serve refused the token. Resume always runs the
# paper again.
NEVER_RAN_CODES = frozenset({INTERRUPTED, MODEL_OVERRIDE_FAILED, "http_401", "http_403"})
# A crash or a service outage (``chunk_error``, a run killed mid-paper, an
# export that could not be written, ``upstream_unavailable``, or a remote line
# whose transient retries ran out) is usually the machine's or the service's,
# but it can be the paper's: a bug its content triggers, a prompt that brings an
# LLM server down, a model reply the serve reports as a 502. Resume runs such a
# paper again until it has failed this way this many times since its last
# success; then it waits for ``--retry-failed``, so a batch still converges.
# Timeouts are not here at all: a paper can be too slow on its own.
MAX_UNSETTLED_FAILURES = 3


# The export warning of a paper on which an overridden model raised at inference:
# the paper fell back, so its export does not hold the candidate's answer
# (bibr.utils.model_overrides). Kept as text so the ledger does not import the
# pipeline's warning codes.
OVERRIDE_FALLBACK_WARNING = "MODEL_OVERRIDE_INFERENCE_FAILED"


def fell_back_on_override(entry: Mapping[str, Any]) -> bool:
    """Is this an ``ok`` line whose export fell back from an overridden model?

    A run asked to use a candidate model either uses it or stops; an export
    written with the fallback is not the candidate's answer, so a resumed run
    takes the paper again (:meth:`Ledger.plan`).
    """
    if entry.get("status") != "ok":
        return False
    warnings = entry.get("warnings")
    codes = warnings.get("codes") if isinstance(warnings, Mapping) else None
    return isinstance(codes, Mapping) and bool(codes.get(OVERRIDE_FALLBACK_WARNING))


def is_unsettled_failure(entry: Mapping[str, Any]) -> bool:
    """Is this ledger line a crash or a service outage (see ``MAX_UNSETTLED_FAILURES``)?"""
    if _shard_failure(entry):
        return False
    return (
        entry.get("error_code") in (UPSTREAM_UNAVAILABLE, CHUNK_ERROR, OUTPUT_WRITE_FAILED)
        or entry.get("transient_exhausted") is True
    )


def _shard_failure(entry: Mapping[str, Any]) -> bool:
    # A failed publication can affect hundreds of healthy extractions.
    return entry.get("error_code") == OUTPUT_WRITE_FAILED and entry.get("failed_stage") == "shard"


def reruns_by_default(entry: Mapping[str, Any], *, unsettled: int = 1) -> bool:
    """Does a resumed run pick up this failed ledger line without ``--retry-failed``?

    *unsettled* is how many crash or outage lines (and killed attempts) the
    paper has had since its last ``ok`` line, this one included.
    """
    if entry.get("error_code") in NEVER_RAN_CODES or _shard_failure(entry):
        return True
    return is_unsettled_failure(entry) and unsettled < MAX_UNSETTLED_FAILURES


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def bounded_text(text: object, limit: int = ERROR_TEXT_LIMIT) -> str | None:
    """Clip *text* to *limit* characters (``None`` stays ``None``)."""
    if text is None:
        return None
    value = str(text)
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def warning_key(warning: str) -> str:
    """Collapse a pre-12.0 prose warning to a frequency key.

    ``VALIDATION:<severity>:<CODE>: message`` keeps its first three segments;
    anything else keeps the text before the first ``:`` (or its first 60
    characters), so the report can count warning *kinds* across a corpus.
    """
    text = warning.strip()
    if text.startswith("VALIDATION:"):
        parts = text.split(":")
        return ":".join(p.strip() for p in parts[:3])
    head, sep, _ = text.partition(":")
    key = head.strip() if sep else text
    return key[:60]


def _warning_entry(warning: object) -> tuple[str, str] | None:
    """``(frequency key, sample text)`` of one export warning; None when malformed.

    A 12.x warning is a ``{code, message}`` object counted by its code; an older
    export's prose string is counted by :func:`warning_key`.
    """
    if isinstance(warning, str):
        return warning_key(warning), warning
    if isinstance(warning, Mapping):
        code, message = warning.get("code"), warning.get("message")
        if isinstance(code, str) and code:
            return code, f"{code}: {message}" if isinstance(message, str) and message else code
    return None


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    return 0


def _llm_tokens(usage: object) -> tuple[int, int, int]:
    """``(input, output, total)`` summed over the export's ``llm_usage`` block."""
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    total_in = total_out = total = 0
    for counts in usage.values():
        if not isinstance(counts, Mapping):
            continue
        n_in = _as_int(counts.get("input_tokens", counts.get("prompt_tokens")))
        n_out = _as_int(counts.get("output_tokens", counts.get("completion_tokens")))
        n_total = _as_int(counts.get("total_tokens")) or (n_in + n_out)
        total_in += n_in
        total_out += n_out
        total += n_total
    return total_in, total_out, total


def summarize_export(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Per-paper facts for the ledger — never the export itself."""
    if not isinstance(data, Mapping):
        return {}
    extraction = data.get("extraction")
    timings = extraction.get("timings") if isinstance(extraction, Mapping) else None
    stage_values = timings.get("stages", timings) if isinstance(timings, Mapping) else None
    stage_times = (
        {str(k): float(v) for k, v in stage_values.items() if isinstance(v, (int, float))}
        if isinstance(stage_values, Mapping)
        else None
    )
    total_seconds = extraction.get("total_seconds") if isinstance(extraction, Mapping) else None

    # v11–v13 share the ``extraction.usage``/``timings`` shape; earlier
    # exports carry root ``llm_usage`` and no ``schema_version``.
    if str(data.get("schema_version") or "").split(".")[0] in ("11", "12", "13"):
        extraction = extraction if isinstance(extraction, Mapping) else {}
        total_seconds = timings.get("total_seconds") if isinstance(timings, Mapping) else None
        usage = extraction.get("usage") or {}
        n_in, n_out, n_total = _llm_tokens({"totals": usage.get("totals")})
    else:
        n_in, n_out, n_total = _llm_tokens(data.get("llm_usage"))

    bib = data.get("bib")
    bib_match = data.get("bib_match")
    enrichment = (extraction or {}).get("enrichment", data.get("enrichment"))
    n_refs = len(bib) if isinstance(bib, list) else 0
    if isinstance(bib_match, list):
        n_matched = len(bib_match)
    elif isinstance(enrichment, Mapping):
        n_matched = _as_int(enrichment.get("refs_enriched"))
    else:
        n_matched = 0

    text = data.get("text")
    raw_warnings = (extraction or {}).get("warnings", data.get("processing_warnings"))
    warnings = (
        [entry for entry in map(_warning_entry, raw_warnings) if entry is not None]
        if isinstance(raw_warnings, list)
        else []
    )
    codes: dict[str, int] = {}
    for key, _ in warnings:
        codes[key] = codes.get(key, 0) + 1

    validation = payload_validation(data)
    n_val_errors = n_val_warnings = 0
    if isinstance(validation, Mapping):
        n_val_errors = _as_int(validation.get("errors", validation.get("error_count")))
        n_val_warnings = _as_int(validation.get("warnings", validation.get("warning_count")))

    return {
        "stage_times": stage_times,
        "total_seconds": float(total_seconds)
        if isinstance(total_seconds, (int, float)) and not isinstance(total_seconds, bool)
        else None,
        "llm_tokens": n_total,
        "llm_input_tokens": n_in,
        "llm_output_tokens": n_out,
        "n_refs": n_refs,
        "n_matched": n_matched,
        "n_sentences": len(text) if isinstance(text, list) else 0,
        "n_validation_errors": n_val_errors,
        "n_validation_warnings": n_val_warnings,
        "warnings": {
            "count": len(warnings),
            "first": [
                bounded_text(text, WARNING_TEXT_LIMIT) for _, text in warnings[:WARNING_SAMPLE]
            ],
            "codes": codes,
        },
    }


@dataclass
class Outcome:
    """What happened to one paper in one attempt."""

    status: str  # "ok" | "failed"
    error_code: str | None = None
    failed_stage: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    export: Mapping[str, Any] | None = None
    sha256: str | None = None
    size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True)
class LedgerContext:
    """Run-level fields stamped on every line."""

    run_id: str
    executor: str
    bibr_version: str
    build_sha: str | None


@dataclass(frozen=True)
class _Started:
    """Input identity captured at the start of a local attempt."""

    attempt: int
    sha256: str | None
    size: int | None
    companion: dict[str, str | None]


@dataclass
class ResumePlan:
    to_run: list[BatchItem]
    skipped_ok: list[BatchItem]
    skipped_failed: list[BatchItem]
    # Papers whose last attempt never finished: the local executor runs each
    # alone, so one that kills the run takes no chunk neighbours with it.
    unfinished: set[str] = field(default_factory=set)
    # Papers in ``to_run`` whose last export fell back from an overridden model.
    override_fallbacks: set[str] = field(default_factory=set)
    # Papers skipped because their export fell back from an overridden model
    # MAX_UNSETTLED_FAILURES times in a row: they wait for ``--retry-failed``.
    # Not in ``skipped_failed``: none of them failed.
    override_capped: list[BatchItem] = field(default_factory=list)


def _companion_fields(path: Path | None) -> dict[str, str | None]:
    if path is None:
        return {}
    return {"companion_path": str(path), "companion_sha256": sha256_if_readable(path)}


def _same_input(entry: Mapping[str, Any], item: BatchItem) -> bool:
    """Compare the primary input and any companion used in this attempt."""
    if not _same_primary(entry, item):
        return False
    if item.companion_pdf is None:
        return entry.get("companion_path") is None
    # Older verdicts have no companion fields. Refresh them once when
    # paired, then require a content match even for same-size replacements.
    expected = entry.get("companion_sha256")
    return bool(expected) and sha256_if_readable(item.companion_pdf) == expected


def _same_primary(entry: Mapping[str, Any], item: BatchItem) -> bool:
    """Is *item*'s file the one *entry* recorded? A line without a sha256 cannot tell: yes.

    The file at the recorded path is compared by size, so a resume does not
    read every input again; any other file by its sha256.
    """
    recorded = entry.get("sha256")
    if not isinstance(recorded, str) or not recorded:
        return True
    sha = item.sha256
    if sha is None:
        path = resolved_path(item.path)
        if path is not None and path == resolved_path(entry.get("path")):
            size = entry.get("bytes")
            try:
                return not isinstance(size, int) or item.path.stat().st_size == size
            except OSError:
                return True
        try:
            sha = sha256_file(item.path)
        except OSError:
            return True  # unreadable now: keep the verdict it has
    return sha == recorded


class Ledger:
    """Append-only JSONL ledger at ``<out>/outcomes.jsonl``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._attempts: dict[str, int] | None = None
        self._started: dict[str, _Started] = {}
        self._tail_checked = False

    # -- reading ---------------------------------------------------------

    def read(self, *, started: bool = False) -> list[dict[str, Any]]:
        """All well-formed lines, in file order. Malformed lines are skipped.

        ``started`` lines are left out unless *started*: every reader that
        looks for a verdict (the report, the tables) sees only verdicts.
        """
        if not self.path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        bad = 0
        # A crash can split a UTF-8 character. Decode each line separately
        # so a torn record cannot hide the valid lines on either side.
        with self.path.open("rb") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    bad += 1
                    continue
                if isinstance(entry, dict) and entry.get("paper_id"):
                    if started or entry.get("status") != STARTED:
                        entries.append(entry)
                else:
                    bad += 1
        if bad:
            logger.warning("%s: skipped %d malformed ledger line(s)", self.path, bad)
        return entries

    def latest(self, entries: Iterable[Mapping[str, Any]] | None = None) -> dict[str, dict]:
        """Latest verdict line per ``paper_id`` (file order wins ties)."""
        out: dict[str, dict] = {}
        for entry in self.read() if entries is None else entries:
            if entry.get("status") != STARTED:
                out[str(entry["paper_id"])] = dict(entry)
        return out

    def attempts(self, entries: Iterable[Mapping[str, Any]] | None = None) -> dict[str, int]:
        """Attempts per ``paper_id``: a verdict closes the attempt its started line opened."""
        counts: dict[str, int] = {}
        open_attempts: dict[str, tuple[Any, Any]] = {}
        for entry in self.read(started=True) if entries is None else entries:
            pid = str(entry["paper_id"])
            identity = entry.get("run_id"), entry.get("attempt")
            if entry.get("status") == STARTED:
                open_attempts[pid] = identity
            elif open_attempts.pop(pid, None) == identity:
                # A remote attempt has no started line of its own. It
                # doesn't close a previous local run killed mid-extraction.
                continue
            counts[pid] = counts.get(pid, 0) + 1
        return counts

    # -- planning --------------------------------------------------------

    def plan(
        self,
        items: Sequence[BatchItem],
        *,
        force: bool = False,
        retry_failed: bool = False,
        entries: Sequence[Mapping[str, Any]] | None = None,
        missing_outputs: Collection[str] = (),
        force_ids: Collection[str] = (),
        force_run_ids: Collection[str] | None = None,
    ) -> ResumePlan:
        """Split *items* into run / skip buckets from the latest verdict per paper.

        *entries* are the ledger lines (``started`` lines included) when the
        caller has read them already. An ``ok`` line counts only for the bytes
        it recorded: a paper whose input is now another file runs again. A
        ``started`` line with no verdict after it is an attempt the run never
        finished — killed by the OOM killer or a native crash — and counts as
        a crash. An ``ok`` line whose export fell back from an overridden model
        (:func:`fell_back_on_override`) runs again until the paper has fallen
        back :data:`MAX_UNSETTLED_FAILURES` times in a row; then it waits for
        ``--retry-failed`` in :attr:`ResumePlan.override_capped`.
        *force_ids* names papers still pending in an interrupted ``--force`` pass;
        when *force_run_ids* is also given, retry caps for those papers are counted
        within that pass so untouched papers still get refreshed once while
        repeated crashes or fallbacks converge after :data:`MAX_UNSETTLED_FAILURES`
        attempts.
        """
        entries = self.read(started=True) if entries is None else entries
        latest = self.latest(entries)
        self._attempts = self.attempts(entries)
        unsettled: dict[str, int] = {}
        unfinished: set[str] = set()
        fallbacks = self.fallbacks_in_a_row(entries)
        for entry in entries:
            pid = str(entry["paper_id"])
            status = entry.get("status")
            if status == STARTED:
                if pid in unfinished:  # the attempt before never finished either
                    unsettled[pid] = unsettled.get(pid, 0) + 1
                unfinished.add(pid)
                continue
            unfinished.discard(pid)
            if status == "ok":
                unsettled.pop(pid, None)
            elif is_unsettled_failure(entry):
                unsettled[pid] = unsettled.get(pid, 0) + 1
        for pid in unfinished:
            unsettled[pid] = unsettled.get(pid, 0) + 1

        # Scoped accounting for an unfinished --force pass so papers untouched
        # in the pass still refresh once while papers attempted in the pass
        # respect MAX_UNSETTLED_FAILURES for crashes and override fallbacks.
        pass_touched: set[str] = set()
        pass_unsettled: dict[str, int] = {}
        pass_unfinished: set[str] = set()
        pass_fallbacks: dict[str, int] = {}
        if force_run_ids is not None:
            run_set = set(force_run_ids)
            for entry in entries:
                if str(entry.get("run_id")) not in run_set:
                    continue
                pid = str(entry["paper_id"])
                pass_touched.add(pid)
                status = entry.get("status")
                if status == STARTED:
                    if pid in pass_unfinished:
                        pass_unsettled[pid] = pass_unsettled.get(pid, 0) + 1
                    pass_unfinished.add(pid)
                    continue
                pass_unfinished.discard(pid)
                if status == "ok":
                    pass_unsettled.pop(pid, None)
                    pass_fallbacks[pid] = (
                        pass_fallbacks.get(pid, 0) + 1 if fell_back_on_override(entry) else 0
                    )
                elif is_unsettled_failure(entry):
                    pass_unsettled[pid] = pass_unsettled.get(pid, 0) + 1
            for pid in pass_unfinished:
                pass_unsettled[pid] = pass_unsettled.get(pid, 0) + 1

        forced_set = set(force_ids)
        plan = ResumePlan(to_run=[], skipped_ok=[], skipped_failed=[])
        for item in items:
            pid = item.paper_id
            last = latest.get(pid)
            n_unsettled = unsettled.get(pid, 0)
            pending = pid in forced_set
            untouched_in_pass = pending and force_run_ids is not None and pid not in pass_touched
            eff_unsettled = (
                pass_unsettled.get(pid, 0) if force_run_ids is not None and pending else n_unsettled
            )
            eff_fallbacks = (
                pass_fallbacks.get(pid, 0)
                if force_run_ids is not None and pending
                else fallbacks.get(pid, 0)
            )
            # Plain resumes of an unfinished --force pass obey the same retry
            # caps as ordinary resumes once a paper has been attempted in the pass.
            killed_capped = (
                pending
                and not force
                and not retry_failed
                and not untouched_in_pass
                and eff_unsettled >= MAX_UNSETTLED_FAILURES
            )
            fallback_capped = (
                pending
                and not force
                and not retry_failed
                and not untouched_in_pass
                and eff_fallbacks >= MAX_UNSETTLED_FAILURES
            )
            if killed_capped:
                plan.skipped_failed.append(item)
                continue
            if fallback_capped:
                plan.override_capped.append(item)
                continue
            item_forced = force or pending
            if last is not None and last.get("status") == "ok" and not item_forced:
                # A paper that hit MAX_UNSETTLED_FAILURES unclosed kills after an
                # earlier ok is reported as process_killed; --retry-failed must run it.
                if retry_failed and pid in unfinished and n_unsettled >= MAX_UNSETTLED_FAILURES:
                    plan.unfinished.add(pid)
                    plan.to_run.append(item)
                    continue
                # A later killed extraction can leave this version intact.
                # The batch planner also checks the actual published shard.
                if pid in missing_outputs or not _same_input(last, item):
                    plan.to_run.append(item)
                elif not fell_back_on_override(last):
                    plan.skipped_ok.append(item)
                elif retry_failed or fallbacks.get(pid, 0) < MAX_UNSETTLED_FAILURES:
                    # Written with the fallback, not the candidate's answer.
                    plan.to_run.append(item)
                    plan.override_fallbacks.add(pid)
                else:
                    plan.override_capped.append(item)
                continue
            if pid in unfinished:
                plan.unfinished.add(pid)
                runs = retry_failed or n_unsettled < MAX_UNSETTLED_FAILURES
            else:
                runs = (
                    last is None or retry_failed or reruns_by_default(last, unsettled=n_unsettled)
                )
            if item_forced or runs:
                plan.to_run.append(item)
            else:
                plan.skipped_failed.append(item)
        return plan

    def fallbacks_in_a_row(
        self, entries: Iterable[Mapping[str, Any]] | None = None
    ) -> dict[str, int]:
        """``ok`` lines in a row per ``paper_id`` whose export fell back from an overridden model.

        Counted back from the paper's last ``ok`` line; an ``ok`` line the
        candidate answered ends the run of them. Failed lines do not count and
        do not end it.
        """
        fallbacks: dict[str, int] = {}
        for entry in self.read() if entries is None else entries:
            if entry.get("status") != "ok":
                continue
            pid = str(entry["paper_id"])
            if fell_back_on_override(entry):
                fallbacks[pid] = fallbacks.get(pid, 0) + 1
            else:
                fallbacks.pop(pid, None)
        return fallbacks

    # -- writing ---------------------------------------------------------

    def append(self, entry: Mapping[str, Any]) -> None:
        from bibr.local.artifacts import escape_json_surrogates

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            escape_json_surrogates(json.dumps(dict(entry), ensure_ascii=False, default=str)) + "\n"
        )
        if not self._tail_checked:
            # A run killed mid-append (OOM, SIGKILL, a full disk) leaves a
            # last line with no newline; appending straight after it would
            # glue this record onto the fragment and lose both.
            self._tail_checked = True
            if self._ends_mid_line():
                line = "\n" + line
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        except OSError:
            # A caller that can continue (e.g. the shard journal) must
            # check again before appending after a partially written line.
            self._tail_checked = False
            raise

    def _ends_mid_line(self) -> bool:
        try:
            with self.path.open("rb") as handle:
                if handle.seek(0, os.SEEK_END) == 0:
                    return False
                handle.seek(-1, os.SEEK_END)
                return handle.read(1) != b"\n"
        except OSError:
            return False

    def next_attempt(self, paper_id: str) -> int:
        if self._attempts is None:
            self._attempts = self.attempts()
        count = self._attempts.get(paper_id, 0) + 1
        self._attempts[paper_id] = count
        return count

    def start(self, item: BatchItem, *, context: LedgerContext) -> dict[str, Any]:
        """Append a ``started`` line for *item* just before it runs, and return it.

        Its verdict (:meth:`record`) repeats the attempt number. A run killed
        before the verdict leaves the line alone, which :meth:`plan` counts
        as a crash.
        """
        sha256, size = item.sha256, None
        try:
            sha256 = sha256 or sha256_file(item.path)
            size = item.path.stat().st_size
        except OSError:
            pass
        attempt = self.next_attempt(item.paper_id)
        companion = _companion_fields(item.companion_pdf)
        self._started[item.paper_id] = _Started(attempt, sha256, size, companion)
        entry: dict[str, Any] = {
            "paper_id": item.paper_id,
            "stem": item.stem,
            "path": str(item.path),
            "sha256": sha256,
            "bytes": size,
            **companion,
            "status": STARTED,
            "started_at": utc_now_iso(),
            "bibr_version": context.bibr_version,
            "build_sha": context.build_sha,
            "executor": context.executor,
            "attempt": attempt,
            "run_id": context.run_id,
        }
        self.append(entry)
        return entry

    def record(
        self,
        item: BatchItem,
        outcome: Outcome,
        *,
        context: LedgerContext,
    ) -> dict[str, Any]:
        """Append one line for *item* and return it."""
        entry = self.prepare(item, outcome, context=context)
        self.append(entry)
        return entry

    def prepare(
        self,
        item: BatchItem,
        outcome: Outcome,
        *,
        context: LedgerContext,
    ) -> dict[str, Any]:
        """Build a verdict without retaining the export or publishing the verdict.

        ``sha256``/``bytes`` come from the outcome when the executor already
        read the file (remote uploads), or from the :meth:`start` line of
        this attempt, else are computed here.
        """
        sha256 = outcome.sha256
        size = outcome.size
        started = self._started.pop(item.paper_id, None)
        if started is None:
            companion = _companion_fields(item.companion_pdf)
        else:
            sha256 = sha256 or started.sha256
            size = size if size is not None else started.size
            companion = started.companion
        if sha256 is None or size is None:
            try:
                sha256 = sha256 or sha256_file(item.path)
                size = size if size is not None else item.path.stat().st_size
            except OSError:
                pass
        summary = summarize_export(outcome.export) if outcome.ok else {}
        duration = outcome.duration_s
        if duration is None and summary.get("total_seconds") is not None:
            duration = summary["total_seconds"]
        entry: dict[str, Any] = {
            "paper_id": item.paper_id,
            "stem": item.stem,
            "path": str(item.path),
            "sha256": sha256,
            "bytes": size,
            **companion,
            "status": outcome.status,
            "error_code": outcome.error_code,
            "failed_stage": outcome.failed_stage,
            "error": bounded_text(outcome.error),
            "started_at": outcome.started_at,
            "finished_at": outcome.finished_at or utc_now_iso(),
            "duration_s": round(duration, 3) if isinstance(duration, (int, float)) else None,
            "pipeline_seconds": summary.get("total_seconds"),
            "stage_times": summary.get("stage_times"),
            "llm_tokens": summary.get("llm_tokens"),
            "llm_input_tokens": summary.get("llm_input_tokens"),
            "llm_output_tokens": summary.get("llm_output_tokens"),
            "n_refs": summary.get("n_refs"),
            "n_matched": summary.get("n_matched"),
            "n_sentences": summary.get("n_sentences"),
            "n_validation_errors": summary.get("n_validation_errors"),
            "n_validation_warnings": summary.get("n_validation_warnings"),
            "warnings": summary.get("warnings"),
            "bibr_version": context.bibr_version,
            "build_sha": context.build_sha,
            "executor": context.executor,
            "attempt": started.attempt if started is not None else self.next_attempt(item.paper_id),
            "run_id": context.run_id,
        }
        entry.update(outcome.extra)
        return entry

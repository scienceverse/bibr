"""Ledger append/read, resume planning, and per-line export summaries."""

from __future__ import annotations

import json
from pathlib import Path

from bibr.batch.ledger import (
    ERROR_TEXT_LIMIT,
    INTERRUPTED,
    Ledger,
    LedgerContext,
    Outcome,
    bounded_text,
    summarize_export,
    warning_key,
)
from bibr.batch.manifest import BatchItem, sha256_file
from bibr.batch.runner import BatchOptions, build_plan

CTX = LedgerContext(run_id="run1", executor="local", bibr_version="9.9.9", build_sha="abc123")


def _item(tmp_path: Path, name: str = "paper", body: bytes = b"%PDF-1.4\nx") -> BatchItem:
    path = tmp_path / f"{name}.pdf"
    path.write_bytes(body)
    return BatchItem(path=path, paper_id=name, stem=name)


def _export(**overrides) -> dict:
    data = {
        "info": {"title": "T"},
        "text": [{"id": 1}, {"id": 2}, {"id": 3}],
        "bib": [{"id": "b1"}, {"id": "b2"}],
        "bib_match": [{"bib_id": "b1"}],
        "llm_usage": {
            "gemini": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            "local": {"input_tokens": 10, "output_tokens": 5},
        },
        "extraction": {
            "bibr_version": "9.9.9",
            "timings": {"ocr": 10.0, "extract": 4.0, "enrich": 1.0},
            "total_seconds": 15.5,
        },
        "processing_warnings": [
            "VALIDATION:warning:REF_YEAR_MISSING: 3 refs without a year",
            "VALIDATION:warning:REF_YEAR_MISSING: again",
            "STATEMENT_LEXICAL_FALLBACK: used lexical",
        ],
        "validation": {"errors": 0, "warnings": 2, "issues": []},
    }
    data.update(overrides)
    return data


# --- append / read -------------------------------------------------------------


def test_v11_summary_preserves_timings_usage_and_warnings():
    legacy = _export()
    current = {
        **legacy,
        "schema_version": "11.0",
        "metadata": legacy["info"],
        "extraction": {
            "timings": {
                "stages": legacy["extraction"]["timings"],
                "total_seconds": legacy["extraction"]["total_seconds"],
            },
            "usage": {
                "totals": {"input_tokens": 110, "output_tokens": 25, "total_tokens": 135},
                "breakdown": [{"input_tokens": 110, "output_tokens": 25, "total_tokens": 135}],
            },
            "warnings": legacy["processing_warnings"],
        },
    }
    for key in ("info", "llm_usage", "processing_warnings"):
        del current[key]
    assert summarize_export(current) == summarize_export(legacy)


def test_v12_summary_counts_warnings_by_code():
    """12.0 warnings are ``{code, message}`` objects: counted by code, sampled
    as ``CODE: message``; an entry without a code is skipped, not miscounted."""
    page = "OCR failed for a page; its text is missing (page 2): TimeoutError: slow"
    data = {
        "schema_version": "12.0",
        "extraction": {
            "warnings": [
                {"code": "OCR_PAGE_FAILED", "message": page},
                {"code": "OCR_PAGE_FAILED", "message": page.replace("page 2", "page 5")},
                {"code": "STATEMENT_LEXICAL_FALLBACK", "message": ""},
                {"message": "no code"},
                7,
            ]
        },
    }
    assert summarize_export(data)["warnings"] == {
        "count": 3,
        "first": [
            f"OCR_PAGE_FAILED: {page}",
            f"OCR_PAGE_FAILED: {page.replace('page 2', 'page 5')}",
            "STATEMENT_LEXICAL_FALLBACK",
        ],
        "codes": {"OCR_PAGE_FAILED": 2, "STATEMENT_LEXICAL_FALLBACK": 1},
    }


def test_append_and_read_roundtrip_skips_malformed_lines(tmp_path):
    ledger = Ledger(tmp_path / "out" / "outcomes.jsonl")
    ledger.append({"paper_id": "a", "status": "ok"})
    ledger.append({"paper_id": "b", "status": "failed"})
    with ledger.path.open("a") as fh:
        fh.write("not json\n{}\n")
    rows = ledger.read()
    assert [r["paper_id"] for r in rows] == ["a", "b"]
    assert ledger.latest()["b"]["status"] == "failed"
    assert ledger.attempts() == {"a": 1, "b": 1}


def test_read_missing_ledger_is_empty(tmp_path):
    assert Ledger(tmp_path / "none.jsonl").read() == []


# --- resume planning -----------------------------------------------------------


def _items(tmp_path: Path, names: list[str]) -> list[BatchItem]:
    return [_item(tmp_path, n) for n in names]


def test_plan_skips_ok_and_failed_by_default_but_reruns_interrupted(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "ok1", "status": "ok"})
    ledger.append({"paper_id": "bad1", "status": "failed", "error_code": "http_422"})
    ledger.append({"paper_id": "int1", "status": "failed", "error_code": INTERRUPTED})
    items = _items(tmp_path, ["ok1", "bad1", "int1", "new1"])
    plan = ledger.plan(items)
    assert [i.paper_id for i in plan.to_run] == ["int1", "new1"]
    assert [i.paper_id for i in plan.skipped_ok] == ["ok1"]
    assert [i.paper_id for i in plan.skipped_failed] == ["bad1"]


def test_plan_retry_failed_reruns_failed(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "ok1", "status": "ok"})
    ledger.append({"paper_id": "bad1", "status": "failed", "error_code": "x"})
    plan = ledger.plan(_items(tmp_path, ["ok1", "bad1"]), retry_failed=True)
    assert [i.paper_id for i in plan.to_run] == ["bad1"]
    assert [i.paper_id for i in plan.skipped_ok] == ["ok1"]
    assert plan.skipped_failed == []


def test_plan_force_reruns_everything(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "ok1", "status": "ok"})
    ledger.append({"paper_id": "bad1", "status": "failed"})
    plan = ledger.plan(_items(tmp_path, ["ok1", "bad1"]), force=True)
    assert [i.paper_id for i in plan.to_run] == ["ok1", "bad1"]


def test_plan_reruns_failures_that_say_nothing_about_the_paper(tmp_path):
    """Outage, rejected token, exhausted transient retries: the paper never
    got a verdict. A paper's own failure and a timeout stay skipped."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    lines = [
        {"paper_id": "outage", "error_code": "upstream_unavailable"},
        {"paper_id": "token401", "error_code": "http_401", "http_status": 401},
        {"paper_id": "token403", "error_code": "http_403", "http_status": 403},
        {"paper_id": "gateway", "error_code": "http_503", "transient_exhausted": True},
        {"paper_id": "lost", "error_code": "job_lost", "transient_exhausted": True},
        {"paper_id": "ocr", "error_code": "ocr_failed", "failed_stage": "ocr"},
        {"paper_id": "slow", "error_code": "pipeline_timeout", "http_status": 504},
        {"paper_id": "rejected", "error_code": "http_413", "http_status": 413},
    ]
    for line in lines:
        ledger.append({**line, "status": "failed"})

    plan = ledger.plan(_items(tmp_path, [line["paper_id"] for line in lines]))

    assert [i.paper_id for i in plan.to_run] == [
        "outage",
        "token401",
        "token403",
        "gateway",
        "lost",
    ]
    assert [i.paper_id for i in plan.skipped_failed] == ["ocr", "slow", "rejected"]


def _run_ids(ledger: Ledger, tmp_path, ids=("p",), **kwargs) -> list[str]:
    return [i.paper_id for i in ledger.plan(_items(tmp_path, list(ids)), **kwargs).to_run]


def test_plan_reruns_a_crash_or_an_outage_until_the_paper_failed_that_way_three_times(tmp_path):
    """A crash or an outage is usually the machine's, but it can be the
    paper's own: retried by default, but not forever, whatever the mix."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "p", "status": "failed", "error_code": "upstream_unavailable"})
    assert _run_ids(ledger, tmp_path) == ["p"]
    ledger.append({"paper_id": "p", "status": "failed", "error_code": "chunk_error"})
    assert _run_ids(ledger, tmp_path) == ["p"]

    ledger.append(
        {"paper_id": "p", "status": "failed", "error_code": "http_502", "transient_exhausted": True}
    )
    plan = ledger.plan(_items(tmp_path, ["p"]))
    assert plan.to_run == []
    assert [i.paper_id for i in plan.skipped_failed] == ["p"]
    assert _run_ids(ledger, tmp_path, retry_failed=True) == ["p"]


def test_other_failures_do_not_count_toward_the_rerun_limit(tmp_path):
    """Only crash and outage lines since the paper's last success count; an
    interruption or a rejected token always runs again."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    for code in ("interrupted", "http_401", "ocr_failed", "upstream_unavailable"):
        ledger.append({"paper_id": "p", "status": "failed", "error_code": code})
    assert _run_ids(ledger, tmp_path) == ["p"]  # one outage so far
    for _ in range(2):
        ledger.append({"paper_id": "p", "status": "failed", "error_code": "chunk_error"})
    assert _run_ids(ledger, tmp_path) == []  # three
    ledger.append({"paper_id": "p", "status": "failed", "error_code": "interrupted"})
    assert _run_ids(ledger, tmp_path) == ["p"]

    ledger.append({"paper_id": "p", "status": "ok"})
    ledger.append({"paper_id": "p", "status": "failed", "error_code": "upstream_unavailable"})
    assert _run_ids(ledger, tmp_path) == ["p"]  # counting starts over after a success


def test_a_torn_last_line_does_not_swallow_the_next_record(tmp_path):
    """A run killed mid-append leaves a line with no newline; the next run's
    first record must land on a line of its own."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "p", "status": "ok"})
    with ledger.path.open("a") as fh:
        fh.write('{"paper_id": "q", "status": "ok", "attem')

    resumed = Ledger(tmp_path / "outcomes.jsonl")
    resumed.append({"paper_id": "z", "status": "ok"})
    resumed.append({"paper_id": "y", "status": "ok"})

    assert sorted(resumed.latest()) == ["p", "y", "z"]
    assert resumed.path.read_text().splitlines()[1:] == [
        '{"paper_id": "q", "status": "ok", "attem',
        '{"paper_id": "z", "status": "ok"}',
        '{"paper_id": "y", "status": "ok"}',
    ]


def test_torn_utf8_is_skipped_before_and_after_a_resumed_verdict(tmp_path, caplog):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    first, second = _items(tmp_path, ["résumé", "café"])
    ledger.record(first, Outcome("ok"), context=CTX)
    with ledger.path.open("ab") as handle:
        handle.write(b'{"paper_id":"caf\xc3')

    resumed = Ledger(ledger.path)
    plan = resumed.plan([first, second])
    assert plan.skipped_ok == [first]
    assert plan.to_run == [second]
    assert caplog.messages == [f"{ledger.path}: skipped 1 malformed ledger line(s)"]
    caplog.clear()
    resumed.record(second, Outcome("ok"), context=CTX)
    assert list(Ledger(ledger.path).latest()) == ["résumé", "café"]
    assert caplog.messages == [f"{ledger.path}: skipped 1 malformed ledger line(s)"]


def test_resume_on_companion_addition_replacement_and_removal(tmp_path):
    xml = tmp_path / "study.xml"
    xml.write_text("<article/>")
    pdf = tmp_path / "study.pdf"
    options = BatchOptions(inputs=[str(tmp_path)], out=tmp_path / "out", tables=False)
    ledger = Ledger(options.out / "outcomes.jsonl")
    (original,) = build_plan(options, ledger).to_run
    ledger.record(original, Outcome("ok"), context=CTX)
    assert not build_plan(options, ledger).to_run

    pdf.write_bytes(b"%PDF-1.4\nA")
    (paired,) = build_plan(options, ledger).to_run
    assert paired.path == xml and paired.companion_pdf == pdf
    assert paired.paper_id == original.paper_id
    start = ledger.start(paired, context=CTX)
    verdict = ledger.record(paired, Outcome("ok"), context=CTX)
    assert start["companion_path"] == verdict["companion_path"] == str(pdf)
    assert start["companion_sha256"] == verdict["companion_sha256"] == sha256_file(pdf)
    assert not build_plan(options, ledger).to_run

    pdf.write_bytes(b"%PDF-1.4\nB")  # same path and size, different bytes
    (replacement,) = build_plan(options, ledger).to_run
    assert replacement.paper_id == original.paper_id
    ledger.record(replacement, Outcome("ok"), context=CTX)
    assert not build_plan(options, ledger).to_run

    options.pair_pdf = False
    separate = build_plan(options, ledger).to_run
    assert {item.path for item in separate} == {xml, pdf}
    assert all(item.companion_pdf is None for item in separate)

    options.pair_pdf = True
    pdf.unlink()
    (unpaired,) = build_plan(options, ledger).to_run
    assert unpaired.paper_id == original.paper_id and unpaired.companion_pdf is None


def test_companion_refreshes_an_old_verdict_even_without_primary_digest(tmp_path):
    xml = tmp_path / "study.xml"
    xml.write_text("<article/>")
    pdf = tmp_path / "study.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    item = BatchItem(xml, "study", "study", companion_pdf=pdf)
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "study", "status": "ok"})
    assert ledger.plan([item]).to_run == [item]

    # Preserve the input of this attempt if a new PDF arrives before its verdict.
    digest = sha256_file(pdf)
    ledger.start(item, context=CTX)
    pdf.write_bytes(b"%PDF-1.5")
    verdict = ledger.record(item, Outcome("ok"), context=CTX)
    assert verdict["companion_sha256"] == digest
    assert ledger.plan([item]).to_run == [item]


def test_unreadable_pdf_does_not_count_as_an_unchanged_pair(tmp_path):
    xml = tmp_path / "study.xml"
    xml.write_text("<article/>")
    item = BatchItem(xml, "study", "study", companion_pdf=xml.with_suffix(".pdf"))
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    verdict = ledger.record(item, Outcome("ok"), context=CTX)
    assert verdict["companion_sha256"] is None
    assert ledger.plan([item]).to_run == [item]
    standalone = BatchItem(xml, "study", "study")
    assert ledger.plan([standalone]).to_run == [standalone]


def test_adding_xml_keeps_the_id_reserved_for_the_existing_standalone_pdf(tmp_path):
    pdf = tmp_path / "study.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    options = BatchOptions(inputs=[str(tmp_path)], out=tmp_path / "out", tables=False)
    ledger = Ledger(options.out / "outcomes.jsonl")
    (original,) = build_plan(options, ledger).to_run
    ledger.record(original, Outcome("ok"), context=CTX)
    xml = tmp_path / "study.xml"
    xml.write_text("<article/>")
    (paired,) = build_plan(options, ledger).to_run
    assert paired.path == xml and paired.companion_pdf == pdf
    assert paired.paper_id != original.paper_id
    ledger.record(paired, Outcome("ok"), context=CTX)
    assert not build_plan(options, ledger).to_run


def test_plan_uses_the_latest_line_per_paper(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append({"paper_id": "p", "status": "ok"})
    ledger.append({"paper_id": "p", "status": "failed", "error_code": "later"})
    plan = ledger.plan(_items(tmp_path, ["p"]))
    assert plan.skipped_failed and not plan.skipped_ok
    ledger.append({"paper_id": "p", "status": "ok"})
    plan = ledger.plan(_items(tmp_path, ["p"]))
    assert plan.skipped_ok and not plan.skipped_failed


# --- record ----------------------------------------------------------------------


def test_record_ok_line_carries_identity_summary_and_context(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    item = _item(tmp_path)
    outcome = Outcome(
        "ok",
        export=_export(),
        started_at="2026-09-02T10:00:00+00:00",
        finished_at="2026-09-02T10:00:20+00:00",
        duration_s=20.0,
    )
    entry = ledger.record(item, outcome, context=CTX)
    on_disk = json.loads(ledger.path.read_text().splitlines()[-1])
    assert on_disk == entry
    assert entry["paper_id"] == "paper"
    assert entry["stem"] == "paper"
    assert entry["path"] == str(item.path)
    assert entry["sha256"] == sha256_file(item.path)
    assert entry["bytes"] == item.path.stat().st_size
    assert entry["status"] == "ok"
    assert entry["error_code"] is None and entry["failed_stage"] is None
    assert entry["duration_s"] == 20.0
    assert entry["pipeline_seconds"] == 15.5
    assert entry["stage_times"] == {"ocr": 10.0, "extract": 4.0, "enrich": 1.0}
    assert entry["llm_tokens"] == 135  # 120 (total) + 15 (in+out fallback)
    assert entry["llm_input_tokens"] == 110
    assert entry["llm_output_tokens"] == 25
    assert entry["n_refs"] == 2
    assert entry["n_matched"] == 1
    assert entry["n_sentences"] == 3
    assert entry["warnings"]["count"] == 3
    assert entry["warnings"]["codes"] == {
        "VALIDATION:warning:REF_YEAR_MISSING": 2,
        "STATEMENT_LEXICAL_FALLBACK": 1,
    }
    assert len(entry["warnings"]["first"]) == 3
    assert entry["bibr_version"] == "9.9.9"
    assert entry["build_sha"] == "abc123"
    assert entry["executor"] == "local"
    assert entry["run_id"] == "run1"
    assert entry["attempt"] == 1


def test_record_failed_line_bounds_error_text_and_increments_attempt(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    item = _item(tmp_path)
    ledger.record(item, Outcome("ok", export=_export()), context=CTX)
    long_error = "boom " * 1000
    entry = ledger.record(
        item,
        Outcome(
            "failed",
            error_code="REF_PARSE",
            failed_stage="extract",
            error=long_error,
            extra={"job_id": "j1", "retries": 2},
        ),
        context=CTX,
    )
    assert entry["attempt"] == 2
    assert entry["status"] == "failed"
    assert entry["error_code"] == "REF_PARSE"
    assert entry["failed_stage"] == "extract"
    assert len(entry["error"]) == ERROR_TEXT_LIMIT
    assert entry["error"].endswith("…")
    assert entry["stage_times"] is None and entry["n_refs"] is None
    assert entry["job_id"] == "j1" and entry["retries"] == 2


def test_record_uses_outcome_hash_when_provided(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    item = _item(tmp_path)
    entry = ledger.record(
        item, Outcome("failed", error_code="x", sha256="deadbeef", size=7), context=CTX
    )
    assert entry["sha256"] == "deadbeef" and entry["bytes"] == 7


def test_record_duration_falls_back_to_export_total_seconds(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    entry = ledger.record(_item(tmp_path), Outcome("ok", export=_export()), context=CTX)
    assert entry["duration_s"] == 15.5


# --- summaries -----------------------------------------------------------------


def test_summarize_export_enrichment_fallback_and_missing_blocks():
    summary = summarize_export(
        {"bib": [{}, {}, {}], "enrichment": {"refs_enriched": 2, "refs_total": 3}}
    )
    assert summary["n_refs"] == 3
    assert summary["n_matched"] == 2
    assert summary["stage_times"] is None
    assert summary["llm_tokens"] == 0
    assert summary["warnings"] == {"count": 0, "first": [], "codes": {}}
    assert summarize_export(None) == {}
    assert summarize_export("nope") == {}


def test_warning_key_shapes():
    assert warning_key("VALIDATION:warning:REF_YEAR: 3 refs") == "VALIDATION:warning:REF_YEAR"
    assert warning_key("STATEMENT_LEXICAL_FALLBACK: details") == "STATEMENT_LEXICAL_FALLBACK"
    assert warning_key("x" * 100) == "x" * 60


def test_bounded_text():
    assert bounded_text(None) is None
    assert bounded_text("short") == "short"
    assert len(bounded_text("y" * 2000, 10)) == 10


# --- audit S8: the ledger keeps the documented validation counts ---


def test_record_ok_line_carries_validation_counts(tmp_path):
    """summarize_export computes n_validation_*, and the ledger line keeps them."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    item = _item(tmp_path)
    export = _export(
        schema_version="12.0",
        extraction={
            **_export()["extraction"],
            "validation": {"errors": 2, "warnings": 5, "issues": []},
        },
    )
    entry = ledger.record(item, Outcome("ok", export=export), context=CTX)

    assert entry["n_validation_errors"] == 2
    assert entry["n_validation_warnings"] == 5
    on_disk = json.loads(ledger.path.read_text().splitlines()[-1])
    assert on_disk["n_validation_errors"] == 2
    assert on_disk["n_validation_warnings"] == 5


def test_record_failed_line_leaves_validation_counts_empty(tmp_path):
    """A failed paper has no export to validate: the fields stay null, not invented."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    item = _item(tmp_path)
    entry = ledger.record(item, Outcome("failed", error_code="chunk_error"), context=CTX)

    assert entry["n_validation_errors"] is None
    assert entry["n_validation_warnings"] is None


def _fell_back(paper_id: str = "p") -> dict:
    return {
        "paper_id": paper_id,
        "status": "ok",
        "warnings": {"count": 1, "codes": {"MODEL_OVERRIDE_INFERENCE_FAILED": 1}},
    }


def test_plan_reruns_an_export_that_fell_back_from_an_overridden_model(tmp_path):
    """Written with the fallback, it does not hold the candidate's answer: run it again."""
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    ledger.append(_fell_back())
    ledger.append({"paper_id": "q", "status": "ok", "warnings": {"count": 0, "codes": {}}})
    plan = ledger.plan(_items(tmp_path, ["p", "q"]))
    assert [i.paper_id for i in plan.to_run] == ["p"]
    assert plan.override_fallbacks == {"p"}
    assert [i.paper_id for i in plan.skipped_ok] == ["q"]


def test_a_paper_that_keeps_falling_back_waits_for_retry_failed(tmp_path):
    ledger = Ledger(tmp_path / "outcomes.jsonl")
    for _ in range(2):
        ledger.append(_fell_back())
    assert _run_ids(ledger, tmp_path) == ["p"]
    ledger.append(_fell_back())
    plan = ledger.plan(_items(tmp_path, ["p"]))
    # Skipped, but not as a failure: it waits for --retry-failed in a bucket of its own.
    assert plan.to_run == [] and plan.skipped_failed == []
    assert [i.paper_id for i in plan.override_capped] == ["p"]
    assert ledger.fallbacks_in_a_row() == {"p": 3}
    assert _run_ids(ledger, tmp_path, retry_failed=True) == ["p"]
    # An export the candidate answered settles it; a later fallback counts from one.
    ledger.append({"paper_id": "p", "status": "ok"})
    assert _run_ids(ledger, tmp_path) == []
    ledger.append(_fell_back())
    assert _run_ids(ledger, tmp_path) == ["p"]


def test_ledger_and_run_info_survive_surrogateescape_filenames(tmp_path):
    from bibr.batch.runner import write_run_info
    from bibr.local.artifacts import atomic_write_json

    bad_path = tmp_path / "M\udcfcller.pdf"
    item = BatchItem(bad_path, "Mller", "M\udcfcller", sha256="abc123")
    ledger = Ledger(tmp_path / "outcomes.jsonl")

    started = ledger.start(item, context=CTX)
    verdict = ledger.record(item, Outcome("ok", sha256="abc123", size=12), context=CTX)
    assert started["path"] == str(bad_path)
    assert verdict["stem"] == "M\udcfcller"

    # File on disk is valid UTF-8 and round-trips losslessly through json.loads.
    entries = ledger.read()
    assert len(entries) == 1
    assert entries[-1]["path"] == str(bad_path)
    assert entries[-1]["stem"] == "M\udcfcller"

    info_path = write_run_info(
        tmp_path, {"inputs": [str(bad_path)], "name": "Müller"}, append_history=True
    )
    loaded = json.loads(info_path.read_text(encoding="utf-8"))
    assert loaded == {"inputs": [str(bad_path)], "name": "Müller"}

    compact_path = tmp_path / "compact.json"
    atomic_write_json(compact_path, {"path": str(bad_path)})
    assert json.loads(compact_path.read_text(encoding="utf-8")) == {"path": str(bad_path)}

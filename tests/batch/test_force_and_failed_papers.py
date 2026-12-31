"""Regression tests for interrupted --force runs and visibility of failed/killed papers."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from bibr.batch.ledger import (
    LEDGER_FILENAME,
    MAX_UNSETTLED_FAILURES,
    PROCESS_KILLED,
    Ledger,
    LedgerContext,
    Outcome,
)
from bibr.batch.manifest import BatchItem
from bibr.batch.publication import RUN_INFO_FILENAME
from bibr.batch.report import compute_report, render_report
from bibr.batch.runner import BatchOptions, LocalOptions, out_dir_lock, run_batch
from bibr.export.json_export import _export_paper_payload
from bibr.local.cli.batch import _print_report
from bibr.local.cli.parser import _build_parser
from bibr.local.cli.references import run_references
from bibr.local.cli.statistics_csv import run_statistics
from bibr.local.cli.tables import run_tables
from bibr.local.inspect import run_inspect
from tests.export.conftest import _demo_paper

CTX = LedgerContext(run_id="r0", executor="local", bibr_version="0.9.6", build_sha=None)


def _pdf(path: Path, body: bytes = b"%PDF-1.4\n%%EOF\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def _export(paper_id: str) -> dict:
    return {**_export_paper_payload(_demo_paper(with_refs=True)), "paper_id": paper_id}


def _fake_result(paper_id: str) -> SimpleNamespace:
    return SimpleNamespace(ok=True, data=_export(paper_id))


def _run_local(
    monkeypatch,
    inputs: list[Path],
    out: Path,
    chew_many,
    *,
    force: bool = False,
    limit: int = 0,
    batch_size: int = 1,
    output_format: str = "parquet",
    tables: bool = True,
    stop=None,
) -> tuple[int, str]:
    import bibr.batch.runner as runner

    monkeypatch.setattr(runner, "open_chew_many", lambda _local: chew_many)
    buf = io.StringIO()
    console = Console(file=buf, width=200, no_color=True)
    opts = BatchOptions(
        inputs=[str(p) for p in inputs],
        out=out,
        force=force,
        limit=limit,
        output_format=output_format,
        tables=tables,
        local=LocalOptions(batch_size=batch_size),
    )
    code = run_batch(opts, console=console, stop=stop)
    return code, buf.getvalue()


# ---------------------------------------------------------------------------
# Finding 7: Interrupted --force runs
# ---------------------------------------------------------------------------


def test_interrupted_force_run_resumes_remaining_papers_without_force(tmp_path, monkeypatch):
    papers = tmp_path / "papers"
    for name in ("p1", "p2", "p3", "p4"):
        _pdf(papers / f"{name}.pdf", name.encode())
    out = tmp_path / "out"

    # Initial complete run.
    calls: list[list[str]] = []

    def ok_chew(paths, _bs):
        calls.append([p.stem for p in paths])
        return [_fake_result(p.stem) for p in paths]

    code, _ = _run_local(monkeypatch, [papers], out, ok_chew)
    assert code == 0
    assert calls == [["p1"], ["p2"], ["p3"], ["p4"]]

    # Now start a --force pass and interrupt during p2 (p1 refreshed, p2 interrupted, p3 & p4 untouched).
    calls.clear()

    def interrupt_on_p2(paths, _bs):
        stems = [p.stem for p in paths]
        calls.append(stems)
        if stems == ["p2"]:
            raise KeyboardInterrupt
        return [_fake_result(s) for s in stems]

    code, err = _run_local(monkeypatch, [papers], out, interrupt_on_p2, force=True)
    assert code == 130
    assert calls == [["p1"], ["p2"]]
    assert "re-run without --force" in err

    # Resuming WITHOUT --force must skip p1 (already refreshed) and finish p2, p3, p4.
    calls.clear()
    code, _ = _run_local(monkeypatch, [papers], out, ok_chew, force=False)
    assert code == 0
    assert calls == [["p2"], ["p3"], ["p4"]]

    # A subsequent plain run has nothing left to do.
    calls.clear()
    code, err = _run_local(monkeypatch, [papers], out, ok_chew, force=False)
    assert code == 0
    assert calls == []
    assert "nothing to do" in err


def test_killed_force_run_resumes_remaining_papers_without_force(tmp_path, monkeypatch):
    """If a --force run is SIGKILL'd mid-run, run_info.json still holds force_pass.completed=False."""
    papers = tmp_path / "papers"
    files = [_pdf(papers / f"{name}.pdf", name.encode()) for name in ("p1", "p2", "p3")]
    out = tmp_path / "out"
    ledger = Ledger(out / LEDGER_FILENAME)
    for f in files:
        ledger.record(
            BatchItem(f, f.stem, f.stem), Outcome("ok", export=_export(f.stem)), context=CTX
        )

    # Simulate a --force run (run_id="r-force") that finished p1, started p2, then got SIGKILL'd.
    force_ctx = LedgerContext(
        run_id="r-force", executor="local", bibr_version="0.10.0", build_sha=None
    )
    ledger.record(
        BatchItem(files[0], "p1", "p1"), Outcome("ok", export=_export("p1")), context=force_ctx
    )
    ledger.start(BatchItem(files[1], "p2", "p2"), context=force_ctx)
    (out / RUN_INFO_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "r-force",
                "output_format": "json",
                "tables": False,
                "force_pass": {
                    "run_ids": ["r-force"],
                    "paper_ids": ["p1", "p2", "p3"],
                    "completed": False,
                },
            }
        ),
        encoding="utf-8",
    )

    calls: list[list[str]] = []

    def ok_chew(paths, _bs):
        stems = [p.stem for p in paths]
        calls.append(stems)
        return [_fake_result(s) for s in stems]

    code, _ = _run_local(
        monkeypatch, [papers], out, ok_chew, force=False, output_format="json", tables=False
    )
    assert code == 0
    # p1 is skipped (already refreshed); p3 runs first and killed p2 runs alone and last.
    assert calls == [["p3"], ["p2"]]


def test_force_with_limit_completes_cleanly_without_leaving_pending_force_pass(
    tmp_path, monkeypatch
):
    papers = tmp_path / "papers"
    for name in ("p1", "p2", "p3"):
        _pdf(papers / f"{name}.pdf", name.encode())
    out = tmp_path / "out"

    calls: list[list[str]] = []

    def ok_chew(paths, _bs):
        stems = [p.stem for p in paths]
        calls.append(stems)
        return [_fake_result(s) for s in stems]

    assert _run_local(monkeypatch, [papers], out, ok_chew)[0] == 0

    calls.clear()
    assert _run_local(monkeypatch, [papers], out, ok_chew, force=True, limit=1)[0] == 0
    assert calls == [["p1"]]

    # Plain run afterwards must NOT think p2/p3 belong to an unfinished --force pass.
    calls.clear()
    assert _run_local(monkeypatch, [papers], out, ok_chew, force=False)[0] == 0
    assert calls == []


def test_json_mode_tables_keep_prior_ok_paper_when_force_rerun_is_interrupted(
    tmp_path, monkeypatch
):
    import pyarrow.parquet as pq

    papers = tmp_path / "papers"
    for name in ("p1", "p2"):
        _pdf(papers / f"{name}.pdf", name.encode())
    out = tmp_path / "out"

    def ok_chew(paths, _bs):
        return [_fake_result(p.stem) for p in paths]

    assert (
        _run_local(monkeypatch, [papers], out, ok_chew, output_format="json", tables=True)[0] == 0
    )
    assert pq.read_table(out / "tables" / "paper.parquet").num_rows == 2

    def interrupt_p2(paths, _bs):
        if paths[0].stem == "p2":
            raise KeyboardInterrupt
        return [_fake_result(p.stem) for p in paths]

    assert (
        _run_local(
            monkeypatch, [papers], out, interrupt_p2, force=True, output_format="json", tables=True
        )[0]
        == 130
    )
    # p2.json is still intact on disk, so tables/ must still hold both p1 and p2.
    assert pq.read_table(out / "tables" / "paper.parquet").num_rows == 2


# ---------------------------------------------------------------------------
# Finding 8: Failed / killed papers surfaced everywhere
# ---------------------------------------------------------------------------


def test_repeatedly_killed_paper_appears_in_report_inspect_and_batch_summary(
    tmp_path, monkeypatch, capsys
):
    papers = tmp_path / "papers"
    good = _pdf(papers / "good.pdf", b"good")
    killer = _pdf(papers / "killer.pdf", b"killer")
    out = tmp_path / "out"

    # Write one ok export in JSON format + 3 unclosed started lines for killer.
    out.mkdir()
    (out / "good.json").write_text(json.dumps(_export("good")), encoding="utf-8")
    ledger = Ledger(out / LEDGER_FILENAME)
    ledger.record(
        BatchItem(good, "good", "good"), Outcome("ok", export=_export("good")), context=CTX
    )
    for attempt in range(MAX_UNSETTLED_FAILURES):
        ctx = LedgerContext(
            run_id=f"rk{attempt}", executor="local", bibr_version="0.10.0", build_sha=None
        )
        ledger.start(BatchItem(killer, "killer", "killer"), context=ctx)

    # 1. bibr batch report names killer under process_killed instead of hiding it.
    assert _print_report(out, json_output=False, console=Console(stderr=True)) == 0
    rep_out = capsys.readouterr().out
    assert "1 ok · 1 failed" in rep_out
    assert f"{PROCESS_KILLED} ×1: killer" in rep_out

    # 2. bibr inspect <folder> warns about killer.
    assert run_inspect(str(out)) == 0
    insp_out = capsys.readouterr().out.replace("\n", " ")
    assert "1 paper failed: killer" in insp_out

    # 3. bibr inspect <folder> --paper-id killer explains why there is no export.
    assert run_inspect(str(out), paper_id="killer") == 1
    insp_err = capsys.readouterr().err
    assert "killer" in insp_err and PROCESS_KILLED in insp_err

    # 4. bibr batch on the same folder names killer in its nothing-to-do message.
    code, batch_err = _run_local(
        monkeypatch, [papers], out, lambda paths, _bs: [], output_format="json", tables=False
    )
    assert code == 0
    assert "killer" in batch_err and "--retry-failed" in batch_err


def test_unfinished_started_paper_distinguishes_live_lock_from_dead_run(tmp_path):
    out = tmp_path / "out"
    pdf = _pdf(tmp_path / "slow.pdf", b"slow")
    ledger = Ledger(out / LEDGER_FILENAME)
    ledger.start(BatchItem(pdf, "slow", "slow"), context=CTX)
    entries = ledger.read(started=True)

    # When no batch is running: reported as unfinished, not failed.
    dead = compute_report(entries, active_lock=False)
    assert dead["papers"]["failed"] == 0
    assert dead["papers"]["unfinished"] == 1
    assert "unfinished" in render_report(dead)
    assert "slow" in render_report(dead)

    # When a batch holds the lock: reported as in progress, never failed.
    with out_dir_lock(out):
        live = compute_report(entries, active_lock=True)
        assert live["papers"]["failed"] == 0
        assert live["papers"]["unfinished"] == 1
        assert live["failures"]["in_progress"] is True
        text = render_report(live)
        assert "in progress" in text and "no result yet" in text


def test_inspect_all_failed_folder_and_export_commands_surface_failed_papers(tmp_path, capsys):
    # All-failed batch folder: inspect mentions the failed papers even with 0 exports.
    all_failed = tmp_path / "all-failed"
    all_failed.mkdir()
    (all_failed / LEDGER_FILENAME).write_text(
        json.dumps({"paper_id": "broken", "status": "failed", "error_code": "corrupted_file"})
        + "\n",
        encoding="utf-8",
    )
    assert run_inspect(str(all_failed)) == 1
    err = capsys.readouterr().err
    assert "1 paper failed: broken" in err

    # Mixed batch folder: statistics, tables and references all note the failed paper on stderr.
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "good.json").write_text(json.dumps(_export("good")), encoding="utf-8")
    (mixed / LEDGER_FILENAME).write_text(
        json.dumps({"paper_id": "good", "status": "ok"})
        + "\n"
        + json.dumps({"paper_id": "broken", "status": "failed", "error_code": "encrypted_file"})
        + "\n",
        encoding="utf-8",
    )

    parser = _build_parser()
    assert (
        run_statistics(parser.parse_args(["statistics", str(mixed), "-o", str(tmp_path / "s.csv")]))
        == 0
    )
    assert "1 paper failed: broken" in capsys.readouterr().err

    assert run_tables(SimpleNamespace(inputs=[str(mixed)], out=str(tmp_path / "t"))) == 0
    assert "1 paper failed: broken" in capsys.readouterr().err

    assert (
        run_references(
            SimpleNamespace(
                inputs=[str(mixed)],
                out=str(tmp_path / "r.bib"),
                format=None,
                prefer="printed",
                no_check_note=False,
            )
        )
        == 0
    )
    assert "1 paper failed: broken" in capsys.readouterr().err


def test_pending_force_pass_caps_repeated_kills_and_override_fallbacks(tmp_path):
    """Plain resumes of an unfinished --force pass converge at MAX_UNSETTLED_FAILURES."""
    from bibr.batch.runner import _remaining_force_ids

    pdf_a = _pdf(tmp_path / "papers" / "a.pdf", b"a")
    item_a = BatchItem(pdf_a, "a", "a")

    # 1. Three unclosed starts after an earlier ok: stops retrying, marks skipped_failed.
    ledger_kill = Ledger(tmp_path / "out_kill" / LEDGER_FILENAME)
    ledger_kill.record(item_a, Outcome("ok", export=_export("a")), context=CTX)
    run_ids = ["r1", "r2", "r3"]
    for idx, rid in enumerate(run_ids):
        ctx = LedgerContext(run_id=rid, executor="local", bibr_version="0.10.0", build_sha=None)
        assert ledger_kill.plan(
            [item_a], force_ids=["a"], force_run_ids=run_ids[: idx + 1]
        ).to_run == [item_a]
        ledger_kill.start(item_a, context=ctx)

    entries_kill = ledger_kill.read(started=True)
    assert _remaining_force_ids(["a"], run_ids, entries_kill) == []
    # Both scoped (build_plan) and direct force_ids calls enforce the cap.
    for plan in (
        ledger_kill.plan([item_a], force_ids=["a"], force_run_ids=run_ids),
        ledger_kill.plan([item_a], force_ids=["a"]),
    ):
        assert plan.to_run == []
        assert plan.skipped_failed == [item_a]
    assert ledger_kill.plan([item_a], force_ids=["a"], retry_failed=True).to_run == [item_a]
    assert ledger_kill.plan([item_a], force=True).to_run == [item_a]

    # 2. Three override fallbacks during the pass: converges as override_capped.
    ledger_fb = Ledger(tmp_path / "out_fb" / LEDGER_FILENAME)
    ledger_fb.record(item_a, Outcome("ok", export=_export("a")), context=CTX)
    fb_export = _export("a")
    fb_export["extraction"] = {
        "warnings": [{"code": "MODEL_OVERRIDE_INFERENCE_FAILED", "message": "fallback"}]
    }
    for rid in run_ids:
        ctx = LedgerContext(run_id=rid, executor="local", bibr_version="0.10.0", build_sha=None)
        ledger_fb.record(item_a, Outcome("ok", export=fb_export), context=ctx)

    entries_fb = ledger_fb.read(started=True)
    assert _remaining_force_ids(["a"], run_ids, entries_fb) == []
    plan_fb = ledger_fb.plan([item_a], force_ids=["a"], force_run_ids=run_ids)
    assert plan_fb.to_run == []
    assert plan_fb.override_capped == [item_a]
    assert ledger_fb.plan([item_a], force_ids=["a"], retry_failed=True).to_run == [item_a]

    # 3. Untouched paper in the force pass still refreshes once even with prior failures.
    pdf_b = _pdf(tmp_path / "papers" / "b.pdf", b"b")
    item_b = BatchItem(pdf_b, "b", "b")
    ledger_old = Ledger(tmp_path / "out_old" / LEDGER_FILENAME)
    for idx in range(MAX_UNSETTLED_FAILURES):
        ctx = LedgerContext(
            run_id=f"old{idx}", executor="local", bibr_version="0.10.0", build_sha=None
        )
        ledger_old.start(item_b, context=ctx)
    assert _remaining_force_ids(["b"], ["new_force"], ledger_old.read(started=True)) == ["b"]
    plan_untouched = ledger_old.plan([item_b], force_ids=["b"], force_run_ids=["new_force"])
    assert plan_untouched.to_run == [item_b]


def test_report_counts_distinct_papers_attempts_and_run_scoped_liveness():
    """Verify no double-counting, accurate attempt totals, and run-scoped active lock."""
    # 1. Interrupted verdict followed by an unclosed start for the same ID: 1 paper, 2 attempts.
    entries_1 = [
        {"paper_id": "p1", "status": "started", "run_id": "r1", "attempt": 1},
        {
            "paper_id": "p1",
            "status": "failed",
            "error_code": "interrupted",
            "run_id": "r1",
            "attempt": 1,
        },
        {"paper_id": "p1", "status": "started", "run_id": "r2", "attempt": 2},
    ]
    rep_1 = compute_report(entries_1, active_lock=False)
    assert rep_1["papers"]["total"] == 1
    assert rep_1["papers"]["interrupted"] == 0
    assert rep_1["papers"]["unfinished"] == 1
    assert rep_1["papers"]["attempts"] == 2

    # 2. Three unclosed starts for the same ID: 1 process-killed paper, 3 attempts.
    entries_2 = [
        {"paper_id": "p1", "status": "started", "run_id": "r1", "attempt": 1},
        {"paper_id": "p1", "status": "started", "run_id": "r2", "attempt": 2},
        {"paper_id": "p1", "status": "started", "run_id": "r3", "attempt": 3},
    ]
    rep_2 = compute_report(entries_2, active_lock=False)
    assert rep_2["papers"]["total"] == 1
    assert rep_2["papers"]["failed"] == 1
    assert rep_2["papers"]["attempts"] == 3
    assert rep_2["failures"]["papers"][PROCESS_KILLED] == ["p1"]

    # 3. Three prior unclosed starts for A, then a different active run starts B with lock held:
    # A stays capped as process_killed; only B is in progress.
    entries_3 = [
        {"paper_id": "A", "status": "started", "run_id": "r1", "attempt": 1},
        {"paper_id": "A", "status": "started", "run_id": "r2", "attempt": 2},
        {"paper_id": "A", "status": "started", "run_id": "r3", "attempt": 3},
        {"paper_id": "B", "status": "started", "run_id": "r4", "attempt": 1},
    ]
    rep_3 = compute_report(entries_3, active_lock=True)
    assert rep_3["papers"]["total"] == 2
    assert rep_3["papers"]["failed"] == 1
    assert rep_3["failures"]["papers"][PROCESS_KILLED] == ["A"]
    assert rep_3["failures"]["in_progress_papers"] == ["B"]
    assert rep_3["papers"]["attempts"] == 4


def test_export_clis_warn_about_failed_and_unfinished_papers_when_folder_has_no_exports(
    tmp_path, capsys
):
    """All-failed and unfinished-only folders still explain why there are no exports."""
    parser = _build_parser()
    for name, line, needle in (
        (
            "all-failed",
            {"paper_id": "broken", "status": "failed", "error_code": "corrupted_file"},
            "1 paper failed: broken",
        ),
        (
            "unfinished-only",
            {"paper_id": "killed", "status": "started", "run_id": "r1", "attempt": 1},
            "1 paper ended without a result: killed",
        ),
    ):
        folder = tmp_path / name
        folder.mkdir()
        (folder / LEDGER_FILENAME).write_text(json.dumps(line) + "\n", encoding="utf-8")
        # Include run_info.json so both NoExportsError and empty-folder paths are covered.
        (folder / "run_info.json").write_text(json.dumps({"run_id": "r1"}), encoding="utf-8")

        assert (
            run_tables(SimpleNamespace(inputs=[str(folder)], out=str(tmp_path / f"t-{name}"))) != 0
        )
        assert needle in capsys.readouterr().err

        assert (
            run_references(
                SimpleNamespace(
                    inputs=[str(folder)],
                    out=str(tmp_path / f"r-{name}.bib"),
                    format=None,
                    prefer="printed",
                    no_check_note=False,
                )
            )
            != 0
        )
        assert needle in capsys.readouterr().err

        assert (
            run_statistics(
                parser.parse_args(
                    ["statistics", str(folder), "-o", str(tmp_path / f"s-{name}.csv")]
                )
            )
            != 0
        )
        assert needle in capsys.readouterr().err


def test_retry_failed_actually_refreshes_paper_capped_in_force_pass(tmp_path, monkeypatch):
    """After 3 kills in a --force pass and a plain resume that recommends --retry-failed,
    running --retry-failed must actually run and refresh the paper."""
    import io

    import bibr.batch.runner as runner
    from bibr.batch.publication import RUN_INFO_FILENAME

    pdf = _pdf(tmp_path / "papers" / "k.pdf", b"k")
    out = tmp_path / "out"
    read: list[str] = []

    def chew(paths, _batch_size):
        read.extend(p.stem for p in paths)
        return [_fake_result(p.stem) for p in paths]

    def run_one(**opts) -> str:
        monkeypatch.setattr(runner, "open_chew_many", lambda _local: chew)
        buf = io.StringIO()
        run_batch(
            BatchOptions(
                inputs=[str(pdf)], out=out, output_format="json", local=LocalOptions(), **opts
            ),
            console=Console(file=buf, width=200, no_color=True),
        )
        return buf.getvalue()

    run_one()
    ledger = Ledger(out / LEDGER_FILENAME)
    ids = [f"rf{n}" for n in range(MAX_UNSETTLED_FAILURES)]
    for rid in ids:
        ledger.start(
            BatchItem(pdf, "k", "k"),
            context=LedgerContext(
                run_id=rid, executor="local", bibr_version="0.10.0", build_sha=None
            ),
        )
    info = json.loads((out / RUN_INFO_FILENAME).read_text(encoding="utf-8"))
    info["force_pass"] = {"run_ids": ids, "paper_ids": ["k"], "completed": False}
    (out / RUN_INFO_FILENAME).write_text(json.dumps(info), encoding="utf-8")

    # Plain resume skips k, recommends --retry-failed, and keeps force_pass open for retry.
    read.clear()
    plain_out = " ".join(run_one().split())
    assert "1 failed paper skipped" in plain_out
    assert "--retry-failed" in plain_out
    assert read == []

    # Explicit --retry-failed runs and refreshes k, clearing process_killed from report.
    run_one(retry_failed=True)
    assert read == ["k"]
    rep = compute_report(ledger.read(started=True), active_lock=False)
    assert rep["papers"]["ok"] == 1 and rep["papers"]["failed"] == 0
    assert "nothing to do" in run_one()


def test_inspect_paper_reason_distinguishes_dead_unfinished_from_live_in_progress(tmp_path):
    """In a locked folder with dead paper A and live paper B, inspect distinguishes each."""
    from bibr.batch.publication import RUN_INFO_FILENAME
    from bibr.local.inspect import _failed_paper_reason

    out = tmp_path / "mixed-live"
    out.mkdir()
    (out / LEDGER_FILENAME).write_text(
        json.dumps({"paper_id": "a", "status": "started", "run_id": "r_old", "attempt": 1})
        + "\n"
        + json.dumps({"paper_id": "b", "status": "started", "run_id": "r_live", "attempt": 1})
        + "\n",
        encoding="utf-8",
    )
    (out / RUN_INFO_FILENAME).write_text(json.dumps({"run_id": "r_live"}), encoding="utf-8")

    with out_dir_lock(out):
        reason_a = _failed_paper_reason(out, "a")
        reason_b = _failed_paper_reason(out, "b")
    assert reason_a is not None and "ended without a verdict" in reason_a
    assert reason_b is not None and "is still in progress" in reason_b

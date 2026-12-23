"""Batch recovery across the boundaries between extraction, publication and acknowledgement."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from bibr.batch import PUBLISH_INTERVAL_S
from bibr.batch.ledger import LEDGER_FILENAME, OUTPUT_WRITE_FAILED, Ledger
from bibr.batch.publication import ShardPublisher
from bibr.batch.runner import (
    EXIT_FAILURES,
    EXIT_OK,
    EXIT_USAGE,
    BatchOptions,
    LocalOptions,
    build_plan,
    run_batch,
)
from bibr.export.corpus import iter_jsonl_zst
from bibr.export.tables import list_paper_ids_from_tables
from tests.batch.test_batch_formats import _V13StubChewMany


@pytest.fixture(params=["parquet", "jsonl-zst"])
def batch(request, tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("alpha", "beta", "gamma"):
        (inputs / f"{name}.pdf").write_bytes(name.encode())
    options = BatchOptions(
        inputs=[str(inputs)],
        out=tmp_path / "out",
        output_format=request.param,
        local=LocalOptions(batch_size=2),
        shard_size=2,
    )
    stub = _V13StubChewMany()
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub)
    monkeypatch.setattr("bibr.batch.runner.local_build_sha", lambda: "test")
    monkeypatch.setattr("bibr.batch.runner.redacted_settings_snapshot", dict)
    return options, Ledger(options.out / LEDGER_FILENAME), stub


def _part(options, index=1):
    if options.output_format == "parquet":
        return options.out / "tables" / "paper" / f"part-{index:05d}.parquet"
    return options.out / "shards" / f"part-{index:05d}.jsonl.zst"


def _ids(options):
    if options.output_format == "parquet":
        return list_paper_ids_from_tables(options.out / "tables")
    return [doc["paper_id"] for _, doc in iter_jsonl_zst(options.out / "shards")]


@pytest.mark.parametrize("count", [1, 2, 3])
def test_failure_at_publication_retries_whole_part_only(batch, count, monkeypatch):
    options, ledger, stub = batch
    options.limit = count
    replace = os.replace

    def fail_first_part(src, dest):
        if Path(dest) == _part(options):
            # Neither a partial nor a full shard can count as a successful export yet.
            assert ledger.read() == []
            raise OSError("no space for shard")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_first_part)
        assert run_batch(options) == EXIT_FAILURES

    failed = ["alpha", "beta"][:count]
    info = json.loads((options.out / "run_info.json").read_bytes())
    assert (info["n_ok"], info["n_failed"]) == (count - len(failed), len(failed))
    latest = ledger.latest()
    assert len(latest) == count
    for pid in failed:
        assert latest[pid]["status"] == "failed"
        assert latest[pid]["error_code"] == OUTPUT_WRITE_FAILED
        assert "no space for shard" in latest[pid]["error"]
    if count == 3:
        assert latest["gamma"]["status"] == "ok"
        assert _ids(options) == ["gamma"]

    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [failed]
    assert sorted(_ids(options)) == ["alpha", "beta", "gamma"][:count]
    assert all(ledger.latest()[pid]["attempt"] == 2 for pid in failed)


def test_lost_latest_part_cannot_be_satisfied_by_an_older_version(batch):
    options, ledger, stub = batch
    options.limit = 2
    assert run_batch(options) == EXIT_OK
    options.force = True
    options.limit = 1
    assert run_batch(options) == EXIT_OK
    _part(options, 2).unlink()
    options.force = False
    stub.calls.clear()
    assert [item.paper_id for item in build_plan(options, ledger).to_run] == ["alpha"]
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["alpha"]]


def test_legacy_ok_without_published_part_is_retried(batch):
    options, ledger, stub = batch
    options.limit = 2
    assert run_batch(options) == EXIT_OK
    rows = ledger.read(started=True)
    for row in rows:
        row.pop("shard_index", None)
    ledger.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stub.calls.clear()
    options.inputs = [str(Path(options.inputs[0]) / "alpha.pdf")]
    assert run_batch(options) == EXIT_OK
    assert stub.calls == []
    _part(options).unlink()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["alpha"]]


def test_crash_after_publication_replays_only_unacknowledged_verdicts(batch, monkeypatch):
    options, ledger, stub = batch
    append = Ledger.append
    options.inputs = [str(Path(options.inputs[0]) / f"{pid}.pdf") for pid in ("alpha", "beta")]

    def crash_before_beta(self, entry):
        if self.path == ledger.path and entry["status"] == "ok" and entry["paper_id"] == "beta":
            raise SystemExit("lost power")
        append(self, entry)

    with monkeypatch.context() as patch:
        patch.setattr(Ledger, "append", crash_before_beta)
        with pytest.raises(SystemExit, match="lost power"):
            run_batch(options)
    assert _ids(options) == ["alpha", "beta"]
    assert list(ledger.latest()) == ["alpha"]
    stub.calls.clear()
    options.dry_run = True
    assert run_batch(options) == EXIT_OK
    assert list(ledger.latest()) == ["alpha"]
    options.dry_run = False
    assert run_batch(options) == EXIT_OK
    assert stub.calls == []
    assert [(row["paper_id"], row["status"]) for row in ledger.read()] == [
        ("alpha", "ok"),
        ("beta", "ok"),
    ]
    assert ledger.attempts() == {"alpha": 1, "beta": 1}
    assert not _part(options, 2).exists()


def test_crash_before_commit_retries_healthy_papers_together_even_after_force(batch, monkeypatch):
    options, ledger, stub = batch
    options.limit = 2
    assert run_batch(options) == EXIT_OK
    options.force = True
    replace = os.replace

    def crash_before_publication(src, dest):
        if Path(dest) == _part(options, 2):
            raise SystemExit("crashed before rename")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", crash_before_publication)
        for _ in range(3):
            with pytest.raises(SystemExit, match="crashed before rename"):
                run_batch(options)
            options.force = False
            plan = build_plan(options, ledger)
            assert [item.paper_id for item in plan.to_run] == ["alpha", "beta"]
            assert not plan.resume.unfinished

    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["alpha", "beta"]]
    assert ledger.latest()["alpha"]["attempt"] == 5


def test_reject_incompatible_layout_before_extraction_in_both_directions(batch):
    options, ledger, stub = batch
    first_format = options.output_format
    options.limit = 1
    assert run_batch(options) == EXIT_OK
    info = options.out / "run_info.json"
    before = info.read_bytes(), ledger.path.read_bytes()
    options.output_format = "json"
    stub.calls.clear()
    assert run_batch(options) == EXIT_USAGE
    assert not stub.calls
    assert (info.read_bytes(), ledger.path.read_bytes()) == before

    options.out = options.out.with_name("other")
    assert run_batch(options) == EXIT_OK
    options.output_format = first_format
    stub.calls.clear()
    assert run_batch(options) == EXIT_USAGE
    assert not stub.calls


def test_bad_middle_export_does_not_lose_neighbors(batch, monkeypatch):
    options, ledger, stub = batch

    def broken_export(paths, batch_size):
        results = stub(paths, batch_size)
        for path, result in zip(paths, results, strict=True):
            if path.stem == "beta":
                if options.output_format == "parquet":
                    result.data["bib_match"][0]["score"] = "invalid"
                else:
                    result.data["invalid"] = float("nan")
        return results

    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: broken_export)
    assert run_batch(options) == EXIT_FAILURES
    assert _ids(options) == ["alpha", "gamma"]
    assert {pid: row["status"] for pid, row in ledger.latest().items()} == {
        "alpha": "ok",
        "beta": "failed",
        "gamma": "ok",
    }
    assert ledger.latest()["beta"]["failed_stage"] == "export"
    assert not (options.out / ".batch-pending").exists()


def test_remote_verdict_after_killed_local_attempt_has_its_own_number(batch, monkeypatch):
    import httpx

    from bibr.batch.ledger import LedgerContext
    from bibr.batch.remote import RemoteOptions
    from tests.batch.test_remote import FakeServe

    options, ledger, stub = batch
    options.inputs = [str(Path(options.inputs[0]) / "alpha.pdf")]
    (item,) = build_plan(options, ledger).to_run
    ledger.start(item, context=LedgerContext("crash", "local", "test", None))
    options.remote = RemoteOptions(serve_url="http://serve", poll_interval=0.001)
    options.local = None
    serve = FakeServe(polls_to_finish=1)
    monkeypatch.setattr(
        "tests.batch.test_remote._export", lambda stem: stub([item.path], 1)[0].data
    )
    assert run_batch(options, transport=httpx.MockTransport(serve.handler)) == EXIT_OK
    assert run_batch(options, transport=httpx.MockTransport(serve.handler)) == EXIT_OK
    assert len(serve.submits) == 1
    options.force = True
    assert run_batch(options, transport=httpx.MockTransport(serve.handler)) == EXIT_OK
    assert [row["attempt"] for row in ledger.read(started=True)] == [1, 2, 3]
    assert [row["job_id"] for row in ledger.read()] == ["job1", "job2"]
    assert all(row["build_sha"] == "serve-sha-1" for row in ledger.read())


def test_no_tables_cannot_leave_previously_built_flat_tables_stale(tmp_path, monkeypatch):
    papers = tmp_path / "papers"
    papers.mkdir()
    for pid in ("a", "b"):
        (papers / f"{pid}.pdf").write_bytes(pid.encode())
    options = BatchOptions(
        inputs=[str(papers)], out=tmp_path / "out", output_format="json", limit=1
    )
    stub = _V13StubChewMany()
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub)
    monkeypatch.setattr("bibr.batch.runner.local_build_sha", lambda: "test")
    assert run_batch(options) == EXIT_OK
    options.tables = False
    assert run_batch(options) == EXIT_USAGE
    assert stub.calls == [["a"]]
    options.tables = True
    assert run_batch(options) == EXIT_OK
    assert list_paper_ids_from_tables(options.out / "tables") == ["a", "b"]


def test_journal_failure_does_not_confirm_a_force_replacement(batch, monkeypatch):
    options, ledger, stub = batch
    options.inputs = [str(Path(options.inputs[0]) / f"{pid}.pdf") for pid in ("alpha", "beta")]
    assert run_batch(options) == EXIT_OK
    options.force = True
    append = Ledger.append

    def fail_journal(self, entry):
        if entry["status"] == "pending" and entry["paper_id"] == "beta":
            raise OSError("journal unavailable")
        append(self, entry)

    with monkeypatch.context() as patch:
        patch.setattr(Ledger, "append", fail_journal)
        assert run_batch(options) == EXIT_FAILURES
    assert ledger.latest()["alpha"]["status"] == "ok"
    assert ledger.latest()["beta"]["status"] == "failed"
    options.force = False
    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["beta"]]


def test_acknowledgement_io_failure_recovers_committed_outputs(batch, monkeypatch):
    options, ledger, stub = batch
    options.inputs = [str(Path(options.inputs[0]) / f"{pid}.pdf") for pid in ("alpha", "beta")]
    append = Ledger.append

    def fail_ack(self, entry):
        if self.path == ledger.path and entry["status"] == "ok":
            raise OSError("ledger unavailable")
        append(self, entry)

    with monkeypatch.context() as patch:
        patch.setattr(Ledger, "append", fail_ack)
        assert run_batch(options) == EXIT_FAILURES
    assert not ledger.read()
    assert _ids(options) == ["alpha", "beta"]
    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert not stub.calls
    assert len(ledger.read()) == 2
    assert not (options.out / ".batch-pending").exists()


@pytest.mark.parametrize("shard_size", [1, 2])
def test_jsonl_sync_error_after_rename_reconciles_the_visible_file(
    tmp_path, monkeypatch, shard_size
):
    """Stop when durability is uncertain. An intact shard is usable on resume."""
    from bibr.local import artifacts

    path = tmp_path / "study.pdf"
    path.write_bytes(b"study")
    options = BatchOptions(
        inputs=[str(path)], out=tmp_path / "out", output_format="jsonl-zst", shard_size=shard_size
    )
    stub = _V13StubChewMany()
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: stub)
    monkeypatch.setattr("bibr.batch.runner.local_build_sha", lambda: "test")
    sync = artifacts._fsync_directory

    def fail_shard_sync(directory):
        if directory == options.out / "shards":
            raise OSError("sync failed")
        sync(directory)

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_fsync_directory", fail_shard_sync)
        assert run_batch(options) == EXIT_FAILURES
    assert _ids(options) == ["study"]
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["study"]]
    assert _ids(options) == ["study"]
    assert Ledger(options.out / LEDGER_FILENAME).latest()["study"]["attempt"] == 1


def test_success_without_an_export_is_never_acknowledged(batch, monkeypatch):
    from types import SimpleNamespace

    options, ledger, _ = batch
    options.limit = 1
    monkeypatch.setattr(
        "bibr.batch.runner.open_chew_many",
        lambda local: lambda paths, size: [SimpleNamespace(ok=True)],
    )
    assert run_batch(options) == EXIT_FAILURES
    assert ledger.latest()["alpha"]["error_code"] == OUTPUT_WRITE_FAILED
    assert not _part(options).exists()


# --- a shard that never fills is published on time ----------------------------------


class _SlowChewMany(_V13StubChewMany):
    """Each call takes half the publish interval, on a clock that only this stub moves."""

    def __init__(self, ledger: Ledger, *, broken: tuple[str, ...] = ()):
        super().__init__()
        self.ledger = ledger
        self.broken = broken
        self.now = 0.0
        # The verdicts in the ledger as each call begins.
        self.verdicts: list[dict[str, str]] = []

    def __call__(self, paths, batch_size):
        self.verdicts.append({pid: row["status"] for pid, row in self.ledger.latest().items()})
        self.now += PUBLISH_INTERVAL_S / 2
        if any(path.stem in self.broken for path in paths):
            raise RuntimeError("chunk crashed")
        return super().__call__(paths, batch_size)

    def install(self, patch: pytest.MonkeyPatch) -> None:
        patch.setattr("bibr.batch.runner.open_chew_many", lambda local: self)
        patch.setattr(
            "bibr.batch.runner.ShardPublisher", partial(ShardPublisher, clock=lambda: self.now)
        )


@pytest.fixture
def slow_batch(batch, monkeypatch):
    """*batch* with a fourth paper, one paper per chunk and a shard that never fills."""
    options, ledger, _ = batch
    (Path(options.inputs[0]) / "delta.pdf").write_bytes(b"delta")
    options.shard_size = 1000
    options.local.batch_size = 1
    stub = _SlowChewMany(ledger)
    stub.install(monkeypatch)
    return options, ledger, stub


@pytest.fixture(params=["local", "remote"])
def run_slow(request, slow_batch, monkeypatch):
    """``run_batch`` for *slow_batch*, on this machine or through a serve that asks the stub."""
    if request.param == "local":
        return run_batch
    import httpx

    from bibr.batch.remote import RemoteOptions
    from tests.batch.test_remote import FakeServe

    options, _, stub = slow_batch
    options.local = None
    options.remote = RemoteOptions(
        serve_url="http://serve", poll_interval=0.001, concurrency=1, max_concurrency=1
    )
    monkeypatch.setattr(
        "tests.batch.test_remote._export", lambda stem: stub([Path(stem)], 1)[0].data
    )
    return partial(run_batch, transport=httpx.MockTransport(FakeServe(polls_to_finish=1).handler))


@pytest.mark.parametrize("shard_size", [1000, 2])
def test_open_shard_is_published_once_the_interval_has_passed(slow_batch, run_slow, shard_size):
    options, ledger, stub = slow_batch
    options.shard_size = shard_size  # a full shard restarts the clock, so 2 gives the same parts
    assert run_slow(options) == EXIT_OK
    # Every second paper completes an interval. The papers between do not publish.
    first_part = {"alpha": "ok", "beta": "ok"}
    assert stub.verdicts == [{}, {}, first_part, first_part]
    assert _ids(options) == ["alpha", "beta", "delta", "gamma"]
    assert {pid: row["shard_index"] for pid, row in ledger.latest().items()} == {
        "alpha": 1,
        "beta": 1,
        "delta": 2,
        "gamma": 2,
    }
    assert not _part(options, 3).exists()


def test_papers_of_one_chunk_are_published_together(slow_batch):
    options, ledger, _ = slow_batch
    options.local.batch_size = 2
    assert run_batch(options) == EXIT_OK
    # The interval ends with the second chunk, whose two papers arrive at once.
    assert [row["shard_index"] for row in ledger.latest().values()] == [1, 1, 1, 1]


def test_papers_that_only_fail_do_not_hold_back_a_finished_one(slow_batch, run_slow):
    options, ledger, stub = slow_batch
    stub.broken = ("beta", "delta", "gamma")
    assert run_slow(options) == EXIT_FAILURES
    assert stub.verdicts[:3] == [{}, {}, {"alpha": "ok", "beta": "failed"}]
    assert _ids(options) == ["alpha"]


def test_failed_timed_publication_retries_only_its_papers(slow_batch, monkeypatch):
    options, ledger, stub = slow_batch
    replace = os.replace

    def fail_first_part(src, dest):
        if Path(dest) == _part(options):
            raise OSError("no space for shard")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_first_part)
        assert run_batch(options) == EXIT_FAILURES
    latest = ledger.latest()
    for pid in ("alpha", "beta"):
        assert latest[pid]["error_code"] == OUTPUT_WRITE_FAILED
        assert latest[pid]["failed_stage"] == "shard"
        assert "no space for shard" in latest[pid]["error"]
    assert latest["delta"]["status"] == latest["gamma"]["status"] == "ok"
    assert _ids(options) == ["delta", "gamma"]
    assert not (options.out / ".batch-pending").exists()

    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["alpha"], ["beta"]]
    assert sorted(_ids(options)) == ["alpha", "beta", "delta", "gamma"]


def test_interrupted_timed_publication_records_no_paper_as_done(slow_batch, monkeypatch):
    options, ledger, stub = slow_batch
    replace, interrupted = os.replace, []

    def interrupt_once(src, dest):
        if Path(dest) == _part(options) and not interrupted:
            interrupted.append(dest)
            raise KeyboardInterrupt
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            run_batch(options)
    assert ledger.read() == []

    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["alpha"], ["beta"], ["delta"], ["gamma"]]


@pytest.mark.parametrize("batch", ["jsonl-zst"], indirect=True)
def test_sync_error_of_a_timed_publication_stops_the_run(slow_batch, monkeypatch):
    from bibr.local import artifacts

    options, ledger, stub = slow_batch
    sync = artifacts._fsync_directory

    def fail_shard_sync(directory):
        if directory == options.out / "shards":
            raise OSError("sync failed")
        sync(directory)

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_fsync_directory", fail_shard_sync)
        assert run_batch(options) == EXIT_FAILURES
    assert stub.calls == [["alpha"], ["beta"]]
    assert _ids(options) == ["alpha", "beta"]
    assert ledger.read() == []

    # The file is intact, so its papers get their verdicts without a second extraction.
    stub.calls.clear()
    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["delta"], ["gamma"]]
    assert _ids(options) == ["alpha", "beta", "delta", "gamma"]
    assert set(ledger.attempts().values()) == {1}


def _run_until_killed(papers: str, out: str, output_format: str) -> None:
    """The first run of the test below, in a process of its own."""

    class Killed(_SlowChewMany):
        def __call__(self, paths, batch_size):
            if len(self.calls) == 3:
                os.kill(os.getpid(), signal.SIGKILL)
            return super().__call__(paths, batch_size)

    with pytest.MonkeyPatch.context() as patch:
        Killed(Ledger(Path(out) / LEDGER_FILENAME)).install(patch)
        run_batch(
            BatchOptions(
                inputs=[papers],
                out=Path(out),
                output_format=output_format,
                local=LocalOptions(batch_size=1),
            )
        )


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
def test_run_after_a_hard_kill_repeats_only_unpublished_papers(slow_batch):
    options, ledger, stub = slow_batch
    killed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tests.batch.test_publication import _run_until_killed as run; "
            "run(*sys.argv[1:])",
            options.inputs[0],
            str(options.out),
            options.output_format,
        ],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    # alpha and beta are published, delta is finished and gamma was running.
    assert {pid: row["status"] for pid, row in ledger.latest().items()} == {
        "alpha": "ok",
        "beta": "ok",
    }
    assert _ids(options) == ["alpha", "beta"]

    assert run_batch(options) == EXIT_OK
    assert stub.calls == [["delta"], ["gamma"]]
    assert _ids(options) == ["alpha", "beta", "delta", "gamma"]
    assert ledger.attempts() == {"alpha": 1, "beta": 1, "delta": 2, "gamma": 2}
    assert not list(options.out.glob("*/.bibr-*"))


def test_staging_of_a_killed_run_is_removed_only_under_the_lock(batch, monkeypatch):
    options, _, _ = batch
    staging = options.out / "tables" / ".bibr-shard-0123456789ab"
    staging.mkdir(parents=True)
    (staging / "text.parquet").write_bytes(b"PAR1")
    options.dry_run = True
    assert run_batch(options) == EXIT_OK
    assert staging.is_dir()

    def no_locks(handle):
        raise OSError("this filesystem has no locks")

    options.dry_run = False
    with monkeypatch.context() as patch:
        patch.setattr("bibr.batch.runner._try_lock", no_locks)
        assert run_batch(options) == EXIT_OK
    assert staging.is_dir()  # it could belong to a run that is still active

    assert run_batch(options) == EXIT_OK
    assert not staging.exists()

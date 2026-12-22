"""bibr.utils.heap — returning freed C-heap pages to the OS between windows/chunks."""

from __future__ import annotations

import asyncio
import ctypes
import os
import platform
import signal
import threading
import time

import pytest

from bibr.utils import heap


@pytest.fixture
def fake_trim(monkeypatch):
    calls: list[int] = []

    def trim(pad: int) -> int:
        calls.append(pad)
        return 1

    monkeypatch.setattr(heap, "_malloc_trim", trim)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    return calls


def test_trims_with_zero_padding(fake_trim):
    assert heap.release_free_heap() is True
    assert fake_trim == [0]


def test_calls_closer_than_min_interval_are_skipped(fake_trim, monkeypatch):
    clock = iter([100.0, 100.5, 101.6])
    monkeypatch.setattr(heap.time, "monotonic", lambda: next(clock))

    assert heap.release_free_heap(min_interval=1.0) is True
    assert heap.release_free_heap(min_interval=1.0) is False
    assert heap.release_free_heap(min_interval=1.0) is True
    assert len(fake_trim) == 2


def test_no_malloc_trim_is_a_noop(monkeypatch):
    monkeypatch.setattr(heap, "_malloc_trim", None)
    assert heap.release_free_heap(min_interval=0) is False


def test_resolves_once_and_caches_absence(monkeypatch):
    resolved = []

    def resolve():
        resolved.append(1)

    monkeypatch.setattr(heap, "_malloc_trim", heap._UNRESOLVED)
    monkeypatch.setattr(heap, "_resolve", resolve)
    assert heap.release_free_heap(min_interval=0) is False
    assert heap.release_free_heap(min_interval=0) is False
    assert resolved == [1]


def test_a_failing_trim_never_raises(monkeypatch):
    def trim(pad: int) -> int:
        raise OSError("no")

    monkeypatch.setattr(heap, "_malloc_trim", trim)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    assert heap.release_free_heap(min_interval=0) is False


def test_off_linux_and_macos_there_is_nothing_to_resolve(monkeypatch):
    monkeypatch.setattr(heap.sys, "platform", "win32")
    assert heap._resolve() is None


def test_macos_resolves_malloc_zone_pressure_relief(monkeypatch):
    calls: list[tuple[object, int]] = []

    def _pressure_relief(zone, goal):
        calls.append((zone, goal))
        return 0

    class _DarwinLibc:
        def __init__(self, name):
            self.malloc_zone_pressure_relief = _pressure_relief

    monkeypatch.setattr(heap.sys, "platform", "darwin")
    monkeypatch.setattr(heap.ctypes, "CDLL", _DarwinLibc)
    fn = heap._resolve()
    assert fn is not None
    assert fn(0) == 1
    assert calls == [(None, 0)]


def test_libc_without_malloc_trim_resolves_to_none(monkeypatch):
    class _NoTrim:
        def __init__(self, name):
            pass

        def __getattr__(self, name):
            raise AttributeError(name)

    monkeypatch.setattr(heap.sys, "platform", "linux")
    monkeypatch.setattr(heap.ctypes, "CDLL", _NoTrim)
    assert heap._resolve() is None


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.libc_ver()[0] != "glibc", reason="glibc only"
)
def test_real_malloc_trim_runs_on_glibc(monkeypatch):
    monkeypatch.setattr(heap, "_malloc_trim", heap._UNRESOLVED)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    assert heap.release_free_heap(min_interval=0) is True
    assert isinstance(heap._malloc_trim, ctypes._CFuncPtr)


@pytest.mark.asyncio
async def test_async_form_trims_on_its_own_thread_not_the_shared_executor(monkeypatch):
    threads: list[str] = []

    def trim(pad: int) -> int:
        threads.append(threading.current_thread().name)
        return 1

    monkeypatch.setattr(heap, "_malloc_trim", trim)
    monkeypatch.setattr(heap, "_last_trim", float("-inf"))
    # Saturate the loop's default executor: a trim queued behind its jobs
    # (page rendering, back-half work) would wait for them.
    gate = threading.Event()
    loop = asyncio.get_running_loop()
    busy = [loop.run_in_executor(None, gate.wait) for _ in range(64)]
    try:
        assert await asyncio.wait_for(heap.arelease_free_heap(), timeout=5) is True
    finally:
        gate.set()
        await asyncio.gather(*busy)
    assert threads == [threads[0]]
    assert threads[0].startswith("bibr-heap-trim")
    assert threads[0] != threading.current_thread().name


def test_a_forked_child_gets_a_fresh_executor(monkeypatch):
    monkeypatch.setattr(heap, "_executor", object())
    heap._reset_after_fork()
    assert heap._executor is None
    assert heap._trim_executor() is heap._trim_executor()


def _settings(mode):
    class _Pipeline:
        heap_trim = mode

    class _Settings:
        pipeline = _Pipeline()

    return _Settings()


@pytest.fixture
def async_trims(monkeypatch):
    calls: list[str] = []

    async def trim():
        calls.append("trim")
        return True

    monkeypatch.setattr(heap, "arelease_free_heap", trim)
    return calls


@pytest.mark.parametrize(
    ("mode", "after_chunk", "between_windows"),
    [("off", 0, 0), ("chunk", 1, 0), ("window", 1, 1)],
)
@pytest.mark.asyncio
async def test_modes_say_where_the_batch_trims(async_trims, mode, after_chunk, between_windows):
    settings = _settings(mode)

    await heap.trim_after_chunk(settings)
    assert len(async_trims) == after_chunk
    await heap.trim_between_windows(settings)
    assert len(async_trims) == after_chunk + between_windows


@pytest.mark.asyncio
async def test_settings_without_the_field_trim_after_chunks_only(async_trims):
    assert heap.heap_trim_mode(None) == "chunk"
    assert heap.heap_trim_mode(_settings("bogus")) == "chunk"
    await heap.trim_between_windows(None)
    assert async_trims == []
    await heap.trim_after_chunk(None)
    assert async_trims == ["trim"]


@pytest.mark.asyncio
async def test_release_after_work_skips_the_collection_right_after_a_trim(monkeypatch):
    # A collection costs more than a small input does, so it shares the
    # trim's one-second limit.
    events: list[str] = []

    async def trim(*, min_interval=heap.MIN_INTERVAL_SECONDS):
        events.append("trim")
        return True

    monkeypatch.setattr(heap, "arelease_free_heap", trim)
    monkeypatch.setattr(heap.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(heap.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(heap, "_last_trim", 99.5)

    assert await heap.release_after_work(None) is False
    assert events == []
    assert await heap.release_after_work(None, min_interval=0) is True
    assert events == ["gc", "trim"]
    events.clear()
    monkeypatch.setattr(heap, "_last_trim", 98.0)
    assert await heap.release_after_work(_settings("off"), min_interval=0) is False
    assert events == []
    assert await heap.release_after_work(_settings("window")) is True
    assert events == ["gc", "trim"]


def test_the_setting_defaults_to_chunk_and_reads_the_env(monkeypatch):
    from pydantic import ValidationError

    from bibr.config import PipelineOptions

    monkeypatch.delenv("PIPELINE_HEAP_TRIM", raising=False)
    assert PipelineOptions().heap_trim == "chunk"
    monkeypatch.setenv("PIPELINE_HEAP_TRIM", " Window ")
    assert PipelineOptions().heap_trim == "window"
    monkeypatch.setenv("PIPELINE_HEAP_TRIM", "always")
    with pytest.raises(ValidationError):
        PipelineOptions()


class _NoThread:
    def submit(self, *args, **kwargs):
        raise RuntimeError("can't start new thread")


@pytest.mark.asyncio
async def test_a_trim_that_cannot_be_scheduled_is_skipped(fake_trim, monkeypatch):
    monkeypatch.setattr(heap, "_trim_executor", lambda: _NoThread())
    assert await heap.arelease_free_heap() is False
    assert await heap.trim_after_chunk(_settings("chunk")) is False
    assert fake_trim == []


@pytest.mark.parametrize("unresolved", [False, True])
@pytest.mark.asyncio
async def test_without_malloc_trim_no_trim_thread_starts(monkeypatch, unresolved):
    if unresolved:
        monkeypatch.setattr(heap, "_malloc_trim", heap._UNRESOLVED)
        monkeypatch.setattr(heap, "_resolve", lambda: None)
    else:
        monkeypatch.setattr(heap, "_malloc_trim", None)
    executors: list[int] = []

    def executor():
        executors.append(1)
        raise RuntimeError("no trim thread should start")

    monkeypatch.setattr(heap, "_trim_executor", executor)
    assert await heap.arelease_free_heap(min_interval=0) is False
    assert await heap.trim_after_chunk(_settings("chunk")) is False
    assert await heap.trim_between_windows(_settings("window")) is False
    assert executors == []
    assert heap._malloc_trim is None


def test_the_default_spacing_is_one_second(fake_trim, monkeypatch):
    clock = iter([100.0, 100.9, 101.1])
    monkeypatch.setattr(heap.time, "monotonic", lambda: next(clock))
    assert heap.release_free_heap() is True
    assert heap.release_free_heap() is False
    assert heap.release_free_heap() is True


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_real_forked_child_trims_on_a_fresh_thread(fake_trim):
    async def once():
        return await asyncio.wait_for(heap.arelease_free_heap(min_interval=0), timeout=3)

    assert asyncio.run(once()) is True  # the parent's trim thread now exists
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child
        try:
            os._exit(0 if asyncio.run(once()) else 2)
        except BaseException:
            os._exit(3)
    # Bounded: a child that deadlocks must fail the test, not hang the job.
    deadline = time.monotonic() + 10
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked child's trim did not finish within 10 s")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0


# --- malloc arena cap (PIPELINE_MALLOC_ARENAS) ---


@pytest.fixture
def fake_libc(monkeypatch):
    """A C library whose mallopt records (param, value); ``state["result"]`` is its return."""
    state = {"calls": [], "result": 1, "has_mallopt": True}

    class _Libc:
        def __init__(self, name):
            pass

        def __getattr__(self, name):
            if name != "mallopt" or not state["has_mallopt"]:
                raise AttributeError(name)

            def mallopt(param, value):
                state["calls"].append((param, value))
                return state["result"]

            return mallopt

    monkeypatch.setattr(heap.sys, "platform", "linux")
    monkeypatch.setattr(heap.ctypes, "CDLL", _Libc)
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    return state


def test_the_arena_cap_sets_m_arena_max(fake_libc):
    assert heap.limit_malloc_arenas(2) is True
    assert fake_libc["calls"] == [(-8, 2)]


def test_malloc_arena_max_in_the_environment_wins(fake_libc, monkeypatch):
    monkeypatch.setenv("MALLOC_ARENA_MAX", "4")
    assert heap.limit_malloc_arenas(2) is False
    assert fake_libc["calls"] == []


def test_zero_leaves_the_glibc_default(fake_libc):
    assert heap.limit_malloc_arenas(0) is False
    assert fake_libc["calls"] == []


@pytest.mark.parametrize("system", ["darwin", "win32"])
def test_the_arena_cap_is_a_noop_off_linux(fake_libc, monkeypatch, system):
    monkeypatch.setattr(heap.sys, "platform", system)
    assert heap.limit_malloc_arenas(2) is False
    assert fake_libc["calls"] == []


def test_a_libc_without_mallopt_or_refusing_it_is_skipped(fake_libc):
    fake_libc["result"] = 0
    assert heap.limit_malloc_arenas(2) is False
    fake_libc["has_mallopt"] = False
    assert heap.limit_malloc_arenas(2) is False


def test_the_batch_cap_reads_the_setting_and_applies_once(fake_libc, monkeypatch):
    monkeypatch.setattr(heap, "_arena_limit_applied", False)
    monkeypatch.setenv("PIPELINE_MALLOC_ARENAS", "3")
    assert heap.limit_arenas_for_batch() is True
    assert heap.limit_arenas_for_batch() is False
    assert fake_libc["calls"] == [(-8, 3)]


def test_the_batch_cap_prefers_the_settings_it_is_given(fake_libc, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(heap, "_arena_limit_applied", False)
    settings = SimpleNamespace(pipeline=SimpleNamespace(malloc_arenas=0))
    assert heap.limit_arenas_for_batch(settings) is False
    assert fake_libc["calls"] == []


def test_the_arena_setting_defaults_to_two(monkeypatch):
    from pydantic import ValidationError

    from bibr.config import PipelineOptions

    monkeypatch.delenv("PIPELINE_MALLOC_ARENAS", raising=False)
    assert PipelineOptions().malloc_arenas == 2
    monkeypatch.setenv("PIPELINE_MALLOC_ARENAS", "-1")
    with pytest.raises(ValidationError):
        PipelineOptions()


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.libc_ver()[0] != "glibc", reason="glibc only"
)
def test_real_mallopt_accepts_the_cap_on_glibc():
    """In a child process, so the test run itself keeps the glibc default."""
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "MALLOC_ARENA_MAX"}
    code = (
        "import sys; from bibr.utils import heap; sys.exit(0 if heap.limit_malloc_arenas(2) else 1)"
    )
    assert subprocess.run([sys.executable, "-c", code], env=env, timeout=60).returncode == 0

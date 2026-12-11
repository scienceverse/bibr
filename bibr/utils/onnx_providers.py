"""Shared ONNX Runtime execution provider configuration.

Builds the provider chain for ONNX Runtime sessions. All model deployments
call ``get_ort_providers()`` (or ``create_session()``) instead of constructing
providers ad-hoc.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import math
import os
import platform
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as _wait_futures
from pathlib import Path
from typing import TypeVar

logger = logging.getLogger(__name__)

GPU_ONNX_RUNTIME_DOCS = "https://bibr.org/getting-started/install/#gpu-onnx-runtime"

_preload_lock = threading.Lock()
_cuda_libraries_preloaded = False


def _preload_cuda_libraries(ort) -> None:
    """Load the CUDA and cuDNN libraries the CUDA provider needs, once per process.

    ``onnxruntime-gpu[cuda,cudnn]`` installs CUDA and cuDNN as ``nvidia-*``
    wheels, but ORT's CUDA provider library does not look in their
    directories. Unless something loaded them first (a PyTorch built for the
    same CUDA major, imported earlier, or ``LD_LIBRARY_PATH``), the provider
    fails to load and ORT runs the session on CPU. ``onnxruntime.preload_dlls()`` (ORT >= 1.21) loads
    them. It reports failures with ``print``; those go to the log instead of
    stdout, next to the fallback warning in :func:`session_device`.
    """
    global _cuda_libraries_preloaded
    with _preload_lock:
        if _cuda_libraries_preloaded:
            return
        _cuda_libraries_preloaded = True
        preload = getattr(ort, "preload_dlls", None)
        if preload is None:
            return
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                preload()
        except Exception as exc:  # noqa: BLE001 — a failed preload must not break ORT setup
            logger.warning("onnxruntime.preload_dlls() failed: %s", exc)
        lines = [line.strip() for line in printed.getvalue().splitlines() if line.strip()]
        if lines:
            logger.warning("onnxruntime.preload_dlls(): %s", " ".join(lines))


def cuda_provider_available() -> bool:
    """True when onnxruntime exposes ``CUDAExecutionProvider`` in this process.

    The auto-detect signal for ONNX models (sentence segmenter): if the GPU
    execution provider is present, default to using it. Degrades to ``False``
    when onnxruntime is missing or fails to import — never raises.
    """
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:  # noqa: BLE001 — absence/breakage just means "no CUDA EP"
        return False


def onnxruntime_gpu_reinstall_command(
    version: str, *, uv: str | None = "uv", python: str | None = None
) -> list[str]:
    """The command that makes ``onnxruntime-gpu`` ``version`` the build that loads.

    The core ``onnxruntime`` dependency and the ``gpu`` extra's
    ``onnxruntime-gpu`` are separate distributions that write the same
    ``onnxruntime/`` directory, so the build that loads is whichever wheel's
    files were written last. Reinstalling ``onnxruntime-gpu`` rewrites all of
    them from the GPU wheel. ``onnxruntime`` stays installed: ``uv run``
    reinstalls a missing one, and its files would replace the GPU build's.
    ``uv=None`` gives the pip form, for environments pip manages.
    """
    python = python or sys.executable
    if uv:
        return [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "--reinstall-package",
            "onnxruntime-gpu",
            f"onnxruntime-gpu[cuda,cudnn]=={version}",
        ]
    return [
        python,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-deps",
        f"onnxruntime-gpu=={version}",
    ]


_gpu_build_check_lock = threading.Lock()
_gpu_build_shadowed: bool | None = None


def _cpu_build_shadows_gpu(available: set[str]) -> bool:
    """True when ``onnxruntime-gpu`` is installed but the CPU build is the one loaded.

    ``available`` is ``ort.get_available_providers()``, and only the GPU
    build's binary registers ``CUDAExecutionProvider``. Without it, both
    distributions installed means the CPU wheel's files won: installing both
    in one step races, and reinstalling ``onnxruntime`` later writes its files
    over the GPU build's. Every ONNX model then runs on CPU. The loaded build
    cannot change within a process, so this is checked once; finding it logs
    a warning with the command that repairs it.
    """
    global _gpu_build_shadowed
    with _gpu_build_check_lock:
        if _gpu_build_shadowed is None:
            builds = None if "CUDAExecutionProvider" in available else _installed_builds()
            _gpu_build_shadowed = builds is not None
            if builds is not None:
                import shlex

                cpu_version, gpu_version, installer = builds
                command = onnxruntime_gpu_reinstall_command(
                    gpu_version, uv="uv" if installer == "uv" else None
                )
                logger.warning(
                    "onnxruntime %s and onnxruntime-gpu %s are both installed, and the CPU "
                    "build is the one loaded: the two share the onnxruntime/ directory and "
                    "the CPU wheel's files are the ones on disk, so ONNX models run on CPU. "
                    "To load the GPU build, reinstall it so its files are written last: %s",
                    cpu_version,
                    gpu_version,
                    shlex.join(command),
                )
        return _gpu_build_shadowed


def _installed_builds() -> tuple[str, str, str] | None:
    """``(onnxruntime version, onnxruntime-gpu version, onnxruntime-gpu installer)``
    when both distributions are installed, else ``None``."""
    from importlib import metadata

    try:
        cpu_version = metadata.version("onnxruntime")
        gpu = metadata.distribution("onnxruntime-gpu")
        return cpu_version, gpu.version, (gpu.read_text("INSTALLER") or "").strip()
    except metadata.PackageNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 — unreadable metadata must not break ORT setup
        logger.debug("Could not read the installed onnxruntime distributions: %s", exc)
        return None


def _installed_onnxruntime_version() -> str | None:
    """The ``onnxruntime`` distribution's version, or ``None`` when its metadata is missing."""
    from importlib import metadata

    try:
        return metadata.version("onnxruntime")
    except Exception:  # noqa: BLE001 — not installed, or unreadable metadata
        return None


def onnxruntime_repair_command() -> list[str]:
    """The command that rewrites the ``onnxruntime`` distribution's files.

    It pins the installed version when metadata still has one. The uv form
    names this interpreter, so it works in a uv project and in a plain venv
    that ``uv pip install`` filled alike; the pip form is for environments pip
    manages. Either one writes the CPU build's files (see
    :func:`onnxruntime_repair_hint`).
    """
    from importlib import metadata

    try:
        dist = metadata.distribution("onnxruntime")
        installer = (dist.read_text("INSTALLER") or "").strip()
        requirement = f"onnxruntime=={dist.version}"
    except Exception:  # noqa: BLE001 — missing or unreadable metadata: uv, unpinned
        installer, requirement = "uv", "onnxruntime"
    if installer == "pip":
        return [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
            requirement,
        ]
    return [
        "uv",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--reinstall-package",
        "onnxruntime",
        requirement,
    ]


def onnxruntime_repair_hint(*, lines: bool = False) -> str:
    """The repair command, then the GPU step to repeat after it.

    One line for an error message, or two lines for a ``bibr doctor`` hint.
    """
    import shlex

    command = f"Reinstall it with: {shlex.join(onnxruntime_repair_command())}"
    gpu = (
        "a GPU install, repeat the onnxruntime-gpu reinstall afterwards, since this "
        f"writes the CPU build: {GPU_ONNX_RUNTIME_DOCS}"
    )
    return f"{command}\nOn {gpu}" if lines else f"{command}; on {gpu}"


def import_onnxruntime(feature: str = "ONNX Runtime inference"):
    """Import ``onnxruntime``, raising a fixable error when it is missing or broken.

    ``onnxruntime`` and ``onnxruntime-gpu`` write the same ``onnxruntime/``
    directory, so uninstalling one deletes files the other still needs. A
    ``uv sync`` without ``--extra gpu`` after a GPU install does exactly that,
    and ``onnxruntime`` stays installed per its metadata. When ``import
    onnxruntime`` then finds only a namespace package, without
    ``get_available_providers``, this raises :class:`ConfigurationError` with
    the repair command instead of an ``AttributeError`` somewhere later. When
    the import itself fails while the metadata is there (the whole directory
    gone, a CPU/GPU file mix, a missing native library), the ``ImportError``
    gives the same repair: ``pip install onnxruntime`` would do nothing, since
    the requirement is already satisfied.
    """
    try:
        import onnxruntime as ort
    except ImportError as e:
        version = _installed_onnxruntime_version()
        if version is None:
            from bibr.utils.ml_extra import onnxruntime_import_error

            raise onnxruntime_import_error(feature) from e
        raise ImportError(
            f"{feature} requires onnxruntime, but onnxruntime {version} is installed and "
            f"importing it failed: {e}. {onnxruntime_repair_hint()}"
        ) from e

    if not hasattr(ort, "get_available_providers"):
        from bibr.exceptions import ConfigurationError

        raise ConfigurationError(
            f"{feature} requires onnxruntime, but the onnxruntime package is empty: its "
            "files were deleted, typically by uninstalling onnxruntime-gpu (which a "
            "`uv sync` without `--extra gpu` does after a GPU install), since the two "
            f"share the onnxruntime/ directory. {onnxruntime_repair_hint()}"
        )
    return ort


def get_ort_providers(
    *,
    enable_cuda: bool = True,
    model_name: str = "",
    gpu_mem_limit: int | None = None,
    enable_coreml: bool = False,
    cuda_device_id: int | None = None,
) -> list[str | tuple[str, dict]]:
    """Build ONNX Runtime provider list.

    Falls back gracefully: CUDA → CPU, with CoreML before the CPU only on
    request. Including CUDA first loads the CUDA libraries it needs (see
    :func:`_preload_cuda_libraries`).

    Args:
        enable_cuda: Whether to include CUDAExecutionProvider.
        model_name: Human-readable model name for logging and import errors.
        gpu_mem_limit: Optional cap on the CUDA EP arena size in bytes.
        enable_coreml: Whether to include CoreMLExecutionProvider. Off by
            default: it may compute in FP16, and the layout model fails on it.
        cuda_device_id: GPU the CUDA provider runs on (ORT's default is 0).

    Returns:
        Ordered list of providers suitable for ``ort.InferenceSession(providers=...)``.

    Raises:
        ConfigurationError: onnxruntime is installed but its files are gone
            (see :func:`import_onnxruntime`).
        ImportError: onnxruntime is missing or fails to import.
    """
    ort = import_onnxruntime(model_name or "ONNX Runtime inference")
    available = set(ort.get_available_providers())
    providers: list[str | tuple[str, dict]] = []

    if enable_cuda and "CUDAExecutionProvider" in available:
        _preload_cuda_libraries(ort)
        cuda_opts: dict[str, str | int | bool] = {
            "arena_extend_strategy": "kSameAsRequested",
            "do_copy_in_default_stream": True,
        }
        if gpu_mem_limit is not None:
            cuda_opts["gpu_mem_limit"] = gpu_mem_limit
        if cuda_device_id is not None:
            cuda_opts["device_id"] = cuda_device_id
        providers.append(("CUDAExecutionProvider", cuda_opts))

    if enable_coreml and "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")

    providers.append("CPUExecutionProvider")

    # Checked whether or not this chain asks for CUDA: the segmenter asks for
    # CPU when cuda_provider_available() finds no CUDA EP, and a shadowed GPU
    # build is one reason it finds none.
    shadowed = _cpu_build_shadows_gpu(available)
    if enable_cuda and "CUDAExecutionProvider" not in available and not shadowed:
        # Only consult a torch that is *already* loaded: the ONNX path must not
        # import torch just to phrase this warning (and a core install has none).
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available():
                logger.warning(
                    "CUDA GPU detected but onnxruntime-gpu is not installed — "
                    "%s will run on CPU. Install the gpu extra as described at %s",
                    model_name or "model",
                    GPU_ONNX_RUNTIME_DOCS,
                )
        except Exception as exc:  # noqa: BLE001 — a broken torch must not break ORT setup
            logger.debug("torch CUDA probe failed while building ORT providers: %s", exc)

    return providers


def selected_device(providers: list[str | tuple[str, dict]]) -> str:
    """``"cuda"`` when the CUDA provider heads the chain, else ``"cpu"``."""
    for provider in providers:
        name = provider[0] if isinstance(provider, tuple) else provider
        if name == "CUDAExecutionProvider":
            return "cuda"
    return "cpu"


def session_device(
    session, requested: list[str | tuple[str, dict]], *, model_name: str = ""
) -> str:
    """The device ``session`` actually runs on: ``"cuda"`` or ``"cpu"``.

    Read from the session's own providers, not the ``requested`` chain: ORT
    drops a provider that fails to start (a CUDA library it cannot load, no
    visible GPU, a driver too old for its CUDA) and runs the session on the
    next one without raising. Losing requested CUDA that way logs a warning.
    """
    device = selected_device(session.get_providers())
    if device != "cuda" and selected_device(requested) == "cuda":
        logger.warning(
            "%s requested CUDA, but onnxruntime could not start its CUDA execution "
            "provider and runs it on CPU. onnxruntime's own error names the cause, "
            "usually a CUDA or cuDNN library it cannot load (install "
            "'onnxruntime-gpu[cuda,cudnn]') or no visible GPU.",
            model_name or "ONNX model",
        )
    return device


_ARENA_SHRINKAGE = "memory.enable_memory_arena_shrinkage"


class _ArenaShrinkingSession:
    """A CUDA or CPU session whose runs free arena memory they no longer use.

    Everything but ``run`` passes through to the wrapped ``InferenceSession``.
    Multi-chunk batch callers may wrap non-final chunks in
    :func:`defer_arena_shrink` so the arena is shrunk once at batch end rather
    than torn down and re-allocated on every micro-batch.
    """

    def __init__(self, session, run_options) -> None:
        self._session = session
        self._run_options = run_options
        self._local = threading.local()

    @contextlib.contextmanager
    def defer_shrink(self):
        depth = getattr(self._local, "defer", 0)
        self._local.defer = depth + 1
        try:
            yield
        finally:
            self._local.defer = depth

    def run(self, output_names, input_feed, run_options=None):
        if run_options is not None:
            return self._session.run(output_names, input_feed, run_options)
        if getattr(self._local, "defer", 0) > 0:
            return self._session.run(output_names, input_feed)
        return self._session.run(output_names, input_feed, self._run_options)

    def __getattr__(self, name: str):
        return getattr(self._session, name)


def defer_arena_shrink(session):
    """Context manager suppressing per-run ORT arena shrinkage on non-final chunks."""
    defer = getattr(session, "defer_shrink", None)
    return defer() if callable(defer) else contextlib.nullcontext()


def shrink_arena_after_runs(session, *, shrink_cpu_arena: bool = False):
    """Make each run of a CUDA or arena-enabled CPU ``session`` give unused memory back.

    ORT's CUDA arena keeps every block it allocates, and bibr grows it by
    exactly the size a run asks for (``kSameAsRequested``). Input shapes change
    from call to call (page batches, reference and header lengths), so new
    shapes keep asking for blocks that no free one fits, and over a batch of
    papers the arenas grow until the GPU is full. A ``gpu_mem_limit`` only turns
    that into an earlier allocation failure. With
    ``memory.enable_memory_arena_shrinkage`` each run ends by freeing the
    arena regions nothing uses any more, so the arena holds the weights and
    what the runs in flight need.

    For CPU sessions, pass ``shrink_cpu_arena=True`` only when the session was
    opened with ``enable_cpu_mem_arena=True`` (ORT rejects shrinkage on a
    device that has no arena). Otherwise a non-CUDA session comes back
    unchanged.
    """
    device = selected_device(session.get_providers())
    if device == "cuda":
        import onnxruntime as ort

        cuda_options = session.get_provider_options().get("CUDAExecutionProvider", {})
        run_options = ort.RunOptions()
        run_options.add_run_config_entry(
            _ARENA_SHRINKAGE, f"gpu:{cuda_options.get('device_id', '0')}"
        )
        return _ArenaShrinkingSession(session, run_options)
    if shrink_cpu_arena:
        import onnxruntime as ort

        run_options = ort.RunOptions()
        run_options.add_run_config_entry(_ARENA_SHRINKAGE, "cpu:0")
        return _ArenaShrinkingSession(session, run_options)
    return session


def enable_cuda_for(device: str | None) -> bool:
    """Map a torch-style device request onto the CUDA provider switch.

    ``None`` means auto (use CUDA when the provider exists); ``cpu`` forces the
    CPU provider; anything else (``cuda``, ``cuda:1``, ``mps``) allows CUDA and
    otherwise falls through the provider chain.
    """
    if device is None:
        return True
    return str(device).split(":", 1)[0].strip().lower() != "cpu"


def coreml_requested(device: str | None) -> bool:
    """Whether a device request names Apple's accelerator: ``mps``, never the default."""
    return str(device or "").partition(":")[0].strip().lower() == "mps"


def cuda_device_id_for(device: str | None) -> int | None:
    """The GPU index in a ``cuda:N`` request, else ``None`` (ORT's default GPU)."""
    kind, _, index = str(device or "").partition(":")
    if kind.strip().lower() != "cuda" or not index.strip().isdigit():
        return None
    return int(index)


def _read_quota(quota_file: str, period_file: str | None = None) -> float | None:
    """CPUs a cgroup quota file allows (quota / period), or ``None`` when unlimited or unreadable."""
    try:
        with open(quota_file, encoding="utf-8") as fh:
            fields = fh.read().split()
        if period_file is None:  # cgroup v2 ``cpu.max``: "<quota|max> <period>"
            quota, period = fields[0], fields[1] if len(fields) > 1 else "100000"
        else:  # cgroup v1: separate quota and period files
            with open(period_file, encoding="utf-8") as fh:
                quota, period = fields[0], fh.read().split()[0]
        if quota in ("max", "-1"):
            return None
        return int(quota) / int(period)
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        return None


def _cgroup_v2_dirs(
    proc_cgroup: str = "/proc/self/cgroup", fs_root: str = "/sys/fs/cgroup"
) -> list[str]:
    """The process's cgroup v2 folder and every parent up to the mount root, deepest first.

    Inside a container the root is the container's own cgroup. Only the root is
    returned when ``/proc/self/cgroup`` cannot be read or names no v2 hierarchy.
    """
    parts: list[str] = []
    try:
        with open(proc_cgroup, encoding="utf-8") as fh:
            for line in fh:
                hierarchy, _, rest = line.strip().partition(":")
                if hierarchy == "0":
                    parts = [p for p in rest.partition(":")[2].split("/") if p]
    except (OSError, UnicodeDecodeError):
        pass
    return [os.path.join(fs_root, *parts[:depth]) for depth in range(len(parts), -1, -1)]


def _cgroup_cpu_limit(
    proc_cgroup: str = "/proc/self/cgroup", fs_root: str = "/sys/fs/cgroup"
) -> float | None:
    """CPUs the cgroup CPU quota allows (``docker --cpus``, Kubernetes limits), or ``None``.

    Reads cgroup v2 ``cpu.max`` of the process's cgroup and of every parent up to
    the mount root (the smallest quota wins; inside a container the root is the
    container's own cgroup), then cgroup v1 ``cpu.cfs_quota_us``.
    """
    quotas = [
        _read_quota(os.path.join(folder, "cpu.max"))
        for folder in _cgroup_v2_dirs(proc_cgroup, fs_root)
    ]
    found = [q for q in quotas if q is not None]
    if found:
        return min(found)
    return _read_quota(
        os.path.join(fs_root, "cpu", "cpu.cfs_quota_us"),
        os.path.join(fs_root, "cpu", "cpu.cfs_period_us"),
    )


def available_cpu_count() -> int:
    """How many CPUs this process can actually run on (at least 1).

    ``os.cpu_count()`` is the machine's CPU count. A CPU affinity mask (``taskset``,
    Slurm and cpuset containers) and a cgroup CPU quota (``docker --cpus``,
    Kubernetes limits) cut the process down to fewer, and onnxruntime ignores both
    when it sizes a session's thread pool: on a 16-thread machine every session gets
    16 workers, whatever the process may use. The smaller of the three is returned.
    """
    count = os.cpu_count() or 1
    with contextlib.suppress(AttributeError, OSError):
        count = min(count, len(os.sched_getaffinity(0)))
    quota = _cgroup_cpu_limit()
    if quota is not None:
        count = min(count, max(1, math.ceil(quota)))
    return max(1, count)


#: Default per-session intra-op thread cap for CPU ONNX Runtime sessions.
#: Narrow-batch CPU ONNX models waste CPU cycles when fanned across all logical
#: cores; capping automatic intra-op threads to 4 balances single-document
#: latency (both short 2-page PDFs and single-batch classifiers) with bounded
#: data-parallel page/chunk scaling (``workers * 4 <= cores``) and concurrent
#: ``bibr serve`` throughput with bit-identical outputs.
_DEFAULT_CPU_INTRA_THREADS = 4

_cpu_pool_lock = threading.Lock()
_cpu_inference_pool: ThreadPoolExecutor | None = None
_cpu_inference_pool_workers: int = 0
_ml_settings_cache_key: tuple | None = None
_ml_settings_cache_val: tuple[int, bool, bool, bool] = (0, False, False, True)


def cpu_session_threads(requested: int = 0) -> int:
    """Intra-op threads for a CPU session: *requested* when positive, else capped default.

    ``requested`` is the ``ML_ONNX_THREADS`` setting (0 = automatic, capped at
    ``min(available_cpu_count(), 4)`` so data-parallel page/chunk workers and
    concurrent ``bibr serve`` requests do not oversubscribe cores).
    """
    if requested > 0:
        return requested
    return min(available_cpu_count(), _DEFAULT_CPU_INTRA_THREADS)


def cpu_data_parallel_workers(intra_threads: int | None = None, *, cap: int = 6) -> int:
    """Bounded data-parallel worker count for CPU ONNX inference.

    Sizes ``workers = floor(available_cpu_count() / intra)`` clamped to
    ``[1, cap]``, so ``workers * intra`` never oversubscribes the host or cgroup
    CPU quota even when ``ML_ONNX_THREADS`` is raised manually.
    """
    cores = available_cpu_count()
    if intra_threads is None:
        req, _spin = _onnx_thread_settings()
        intra = cpu_session_threads(req)
    else:
        intra = max(1, int(intra_threads))
    return max(1, min(cap, cores // intra))


def get_cpu_inference_pool() -> ThreadPoolExecutor:
    """Shared bounded worker pool for CPU ONNX data-parallel inference."""
    global _cpu_inference_pool, _cpu_inference_pool_workers
    target = cpu_data_parallel_workers(cap=8)
    with _cpu_pool_lock:
        if _cpu_inference_pool is None or _cpu_inference_pool_workers != target:
            _cpu_inference_pool = ThreadPoolExecutor(
                max_workers=target,
                thread_name_prefix="ort-cpu-dp",
            )
            _cpu_inference_pool_workers = target
        return _cpu_inference_pool


_T = TypeVar("_T")
_R = TypeVar("_R")


def run_cpu_dp_bounded(
    items: Sequence[_T],
    fn: Callable[[_T], _R],
    *,
    workers: int,
) -> list[_R]:
    """Run *fn* over *items* on the shared CPU inference pool with a sliding window.

    Keeps at most *workers* items in flight simultaneously (matching fixed-wave
    peak activation RAM) while submitting the next item as soon as any worker
    finishes so straggler pages/chunks never idle sibling threads at wave
    boundaries. Output order matches *items*.
    """
    n = len(items)
    if n == 0:
        return []
    cap = max(1, min(int(workers), n))
    if cap == 1:
        return [fn(item) for item in items]

    pool = get_cpu_inference_pool()
    results: list[_R] = [None] * n  # type: ignore[list-item]
    in_flight: dict[Future[_R], int] = {}
    next_idx = 0

    def _fill() -> None:
        nonlocal next_idx
        while next_idx < n and len(in_flight) < cap:
            fut = pool.submit(fn, items[next_idx])
            in_flight[fut] = next_idx
            next_idx += 1

    try:
        _fill()
        while in_flight:
            done, _ = _wait_futures(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                idx = in_flight.pop(fut)
                results[idx] = fut.result()
            _fill()
    except BaseException:
        for fut in in_flight:
            fut.cancel()
        if in_flight:
            _wait_futures(in_flight)
        raise
    return results


def _read_onnx_ml_settings() -> tuple[int, bool, bool, bool]:
    """Read all 4 ONNX CPU settings from one ``MlOptions`` construction (env-cached)."""
    global _ml_settings_cache_key, _ml_settings_cache_val
    try:
        from bibr.config import MlOptions

        key = (
            id(MlOptions),
            os.environ.get("ML_ONNX_THREADS"),
            os.environ.get("ML_ONNX_SPINNING"),
            os.environ.get("ML_ONNX_CPU_ARENA"),
            os.environ.get("ML_ONNX_CPU_ARENA_SHRINK"),
            os.environ.get("BIBR_ENV_FILE"),
            os.environ.get("BIBR_DISABLE_DOTENV"),
        )
        if _ml_settings_cache_key == key:
            return _ml_settings_cache_val

        options = MlOptions()  # type: ignore[call-arg]
        val = (
            int(options.onnx_threads),
            bool(options.onnx_spinning),
            bool(options.onnx_cpu_arena),
            bool(options.onnx_cpu_arena_shrink),
        )
        _ml_settings_cache_key = key
        _ml_settings_cache_val = val
        return val
    except Exception:  # noqa: BLE001 — a bad .env never stops a session from opening
        return 0, False, False, True


def _onnx_thread_settings() -> tuple[int, bool]:
    """``(ML_ONNX_THREADS, ML_ONNX_SPINNING)``: the environment, then bibr's ``.env`` chain."""
    threads, spinning, _arena, _shrink = _read_onnx_ml_settings()
    return threads, spinning


def apply_cpu_threading(
    options, *, requested: int | None = None, spinning: bool | None = None
) -> None:
    """Size and tune a CPU session's thread pool on ``options`` (an ``ort.SessionOptions``).

    Intra-op threads default to the CPUs this process can use (see
    :func:`available_cpu_count`; ``ML_ONNX_THREADS`` overrides), inter-op
    threads stay at 1 (sequential graph execution avoids spinning up a second
    thread pool), and workers block when idle instead of spinning
    (``ML_ONNX_SPINNING=true`` restores ORT's spin-wait).
    """
    if requested is None or spinning is None:
        req, spin = _onnx_thread_settings()
        if requested is None:
            requested = req
        if spinning is None:
            spinning = spin
    options.intra_op_num_threads = cpu_session_threads(requested)
    options.inter_op_num_threads = 1
    if not spinning:
        options.add_session_config_entry(_INTRA_OP_SPINNING, "0")


_INTRA_OP_SPINNING = "session.intra_op.allow_spinning"


def _onnx_cpu_arena_setting() -> bool:
    """``ML_ONNX_CPU_ARENA``: the environment, then bibr's ``.env`` chain; ``False`` when unreadable."""
    _threads, _spinning, arena, _shrink = _read_onnx_ml_settings()
    return arena


def _onnx_cpu_arena_shrink_setting() -> bool:
    """``ML_ONNX_CPU_ARENA_SHRINK``: the environment, then ``.env``; ``True`` when unreadable."""
    _threads, _spinning, _arena, shrink = _read_onnx_ml_settings()
    return shrink


def apply_cpu_memory(
    options, *, disable_arena: bool = False, cpu_arena_setting: bool | None = None
) -> bool:
    """Choose a CPU session's memory arena on ``options`` (an ``ort.SessionOptions``).

    Returns ``True`` when ORT's CPU memory arena stays enabled on *options* and
    ``False`` when it was turned off.

    By default (``ML_ONNX_CPU_ARENA=true`` + ``ML_ONNX_CPU_ARENA_SHRINK=true``),
    non-excluded CPU sessions keep the CPU arena for intra-run buffer reuse and
    return unused blocks after every run via :func:`shrink_arena_after_runs`.
    ``ML_ONNX_CPU_ARENA=false`` disables the arena completely, and
    ``disable_arena=True`` keeps it off unconditionally (for layout, the
    sentence segmenter, and single-input GPU-OOM CPU fallbacks).
    """
    arena_on = _onnx_cpu_arena_setting() if cpu_arena_setting is None else cpu_arena_setting
    if disable_arena or not arena_on:
        options.enable_cpu_mem_arena = False
        return False
    return True


def cpu_ort_session_options():
    """``SessionOptions`` with ORT's CPU memory arena disabled, if available.

    The CPU arena keeps its peak allocation for the life of the session
    (audit-measured: layout ~5 GB at batch 8, SaT ~2.8 GB after one paper),
    so CPU-only sessions for those models opt out and return freed blocks to
    the OS. Returns ``None`` when onnxruntime cannot be imported, so callers
    that build ``ort_kwargs`` for wtpsplit's ``SaT`` can skip the option.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    apply_cpu_threading(options)
    return options


def _ort_graph_cache_dir() -> Path | None:
    """Directory for cached ORT pre-optimized CPU graphs, or ``None`` when disabled."""
    raw = os.environ.get("BIBR_ORT_GRAPH_CACHE", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return None
    override = os.environ.get("BIBR_ORT_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "bibr" / "ort_opt"


def _has_external_data(model_path: Path) -> bool:
    """True when ``model_path`` sits next to external tensor weight files."""
    try:
        parent = model_path.parent
        for entry in parent.iterdir():
            name = entry.name
            if name == model_path.name:
                continue
            if name.endswith((".onnx_data", ".onnx.data", ".data")):
                return True
    except OSError:
        return True
    return False


_MIN_DEFAULT_CACHE_BYTES = 1_048_576


def _graph_cache_path(model_path: Path, providers, ort) -> Path | None:
    """Deterministic cache file for a CPU-optimized ONNX graph, or ``None`` to bypass."""
    if selected_device(providers) != "cpu":
        return None
    ort_version = getattr(ort, "__version__", None)
    if not isinstance(ort_version, str) or not hasattr(ort, "GraphOptimizationLevel"):
        return None
    cache_dir = _ort_graph_cache_dir()
    if cache_dir is None:
        return None
    try:
        if not model_path.is_file():
            return None
        resolved = model_path.resolve()
        st = resolved.stat()
    except OSError:
        return None
    if (
        not os.environ.get("BIBR_ORT_CACHE_DIR", "").strip()
        and st.st_size < _MIN_DEFAULT_CACHE_BYTES
    ):
        return None
    if _has_external_data(resolved):
        return None
    digest = hashlib.sha256(
        f"v1|{resolved}|{st.st_size}|{st.st_mtime_ns}|{ort_version}|cpu|{platform.machine()}".encode()
    ).hexdigest()[:24]
    return cache_dir / f"{digest}.onnx"


def open_ort_session(
    ort,
    model_path: str | Path,
    options,
    providers,
    *,
    use_graph_cache: bool = True,
):
    """Open an ``ort.InferenceSession``, caching ORT's pre-optimized CPU graph on disk.

    Graph optimization (constant folding, layout transforms, node fusion) runs
    once per immutable ``(model, size, mtime, ort_version, arch)`` and writes an
    atomic cache file. Subsequent starts load the cached graph with
    ``ORT_DISABLE_ALL``, skipping redundant graph optimization (~3.7x faster cold
    startup across bibr's ONNX models, bit-identical outputs).
    """
    path = Path(model_path)
    cached = _graph_cache_path(path, providers, ort) if use_graph_cache else None
    if cached is not None:
        try:
            if cached.is_file() and cached.stat().st_size > 0:
                saved_level = getattr(options, "graph_optimization_level", None)
                try:
                    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    return ort.InferenceSession(
                        str(cached), sess_options=options, providers=providers
                    )
                except Exception:  # noqa: BLE001 — corrupt/stale cache falls back to source
                    logger.debug(
                        "Failed to load cached ORT graph %s; rebuilding from %s",
                        cached,
                        model_path,
                        exc_info=True,
                    )
                    with contextlib.suppress(OSError):
                        cached.unlink()
                    if saved_level is not None:
                        options.graph_optimization_level = saved_level
                    else:
                        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        except OSError:
            pass

        tmp_path: Path | None = None
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cached.parent / f".{cached.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.onnx"
            options.optimized_model_filepath = str(tmp_path)
        except OSError:
            tmp_path = None

        try:
            session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=providers
            )
        except Exception:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
            raise

        if tmp_path is not None:
            try:
                if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                    os.replace(tmp_path, cached)
                else:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
            except OSError:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        return session

    return ort.InferenceSession(str(model_path), sess_options=options, providers=providers)


def create_session(
    model_path: str | Path,
    *,
    device: str | None = None,
    model_name: str = "",
    gpu_mem_limit: int | None = None,
    disable_cpu_arena: bool = False,
    allow_coreml: bool = True,
):
    """Open an ``InferenceSession`` on ``model_path`` and report its device.

    Returns ``(session, device)`` where ``device`` is ``"cuda"`` or ``"cpu"``,
    the one the session got (see :func:`session_device`). A CUDA session comes
    back wrapped by :func:`shrink_arena_after_runs`. Graph optimisations are
    left at ORT's default (all), which is what the wtpsplit segmenter already
    runs with.

    A CPU-only session runs without ORT's CPU memory arena unless
    ``ML_ONNX_CPU_ARENA=true`` (see :func:`apply_cpu_memory`).
    ``disable_cpu_arena`` keeps the arena off even then: layout and SaT, whose
    arena alone costs gigabytes, and the CPU sessions that run single inputs
    after a GPU out-of-memory failure (layout, NER parser, section
    classifier). Sessions whose provider chain includes CUDA are not touched:
    the CUDA EP has its own arena (``kSameAsRequested`` plus per-run
    shrinkage) and disabling the CPU arena there is unverified.

    CoreML joins the chain only when ``device`` asks for ``mps`` (see
    :func:`coreml_requested`). ``allow_coreml=False`` refuses even that, for a
    model known to fail on it.

    When the CUDA session cannot be opened because the GPU is out of memory
    (:func:`is_session_gpu_oom`), the model is opened on the CPU instead, with
    a warning, and ``device`` is ``"cpu"``: the same last resort the models
    take for a single input that does not fit at run time. Other failures
    raise.
    """
    ort = import_onnxruntime(model_name or "ONNX Runtime inference")
    allow_accelerators = enable_cuda_for(device)
    providers = get_ort_providers(
        enable_cuda=allow_accelerators,
        model_name=model_name,
        gpu_mem_limit=gpu_mem_limit,
        # CoreML may compute in FP16, which breaks the parity with a CPU run,
        # so a run gets it only by asking for it.
        enable_coreml=allow_coreml and coreml_requested(device),
        cuda_device_id=cuda_device_id_for(device),
    )
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only; ORT's warnings are noisy at load
    cpu_arena_enabled = False
    onnx_ml_settings: tuple[int, bool, bool, bool] | None = None
    if selected_device(providers) != "cuda":
        onnx_ml_settings = _read_onnx_ml_settings()
        req_threads, spinning, cpu_arena_opt, _shrink_opt = onnx_ml_settings
        apply_cpu_threading(options, requested=req_threads, spinning=spinning)
        cpu_arena_enabled = apply_cpu_memory(
            options, disable_arena=disable_cpu_arena, cpu_arena_setting=cpu_arena_opt
        )
    session = None
    try:
        session = open_ort_session(ort, model_path, options, providers)
    except Exception as exc:
        if not is_session_gpu_oom(exc, providers):
            raise
        warn_session_on_cpu(model_name, exc)
    if session is None:
        # Opened outside the handler, so the failed session's buffers are
        # released first. The CPU session gets the options a CPU request for
        # this model would have had.
        providers = get_ort_providers(enable_cuda=False, enable_coreml=False, model_name=model_name)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if onnx_ml_settings is None:
            onnx_ml_settings = _read_onnx_ml_settings()
        req_threads, spinning, cpu_arena_opt, _shrink_opt = onnx_ml_settings
        apply_cpu_threading(options, requested=req_threads, spinning=spinning)
        cpu_arena_enabled = apply_cpu_memory(
            options, disable_arena=disable_cpu_arena, cpu_arena_setting=cpu_arena_opt
        )
        session = open_ort_session(ort, model_path, options, providers)
    device = session_device(session, providers, model_name=model_name)
    shrink_opt = (
        onnx_ml_settings[3] if onnx_ml_settings is not None else _onnx_cpu_arena_shrink_setting()
    )
    shrink_cpu = device == "cpu" and cpu_arena_enabled and shrink_opt
    return shrink_arena_after_runs(session, shrink_cpu_arena=shrink_cpu), device


def is_session_gpu_oom(exc: BaseException, providers: list[str | tuple[str, dict]]) -> bool:
    """Whether opening a session on *providers* failed because the GPU is out of memory.

    ORT places a CUDA session's weights in its CUDA arena while it initialises
    the session, so on a nearly full card the ``InferenceSession`` constructor
    itself raises the arena's ``BFCArena ... Failed to allocate memory`` (the
    sentence segmenter on an 8 GB card beside the managed vLLM server and a
    desktop, 2026-10-26). That is the shortage the run-time batch splits handle
    (:func:`bibr.utils.gpu_oom.is_gpu_oom_error` recognises it); any other
    failure, and any failure of a chain without CUDA, is not.
    """
    from bibr.utils.gpu_oom import is_gpu_oom_error

    return selected_device(providers) == "cuda" and is_gpu_oom_error(exc)


def warn_session_on_cpu(model_name: str, exc: BaseException) -> None:
    """Log that a model whose CUDA session could not be opened runs on the CPU instead."""
    logger.warning(
        "%s could not open its CUDA session: GPU out of memory (%s); opening it on the CPU",
        model_name or "ONNX model",
        type(exc).__name__,
    )

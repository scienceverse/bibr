"""Shared ONNX Runtime execution provider configuration.

Builds the provider chain for ONNX Runtime sessions. All model deployments
call ``get_ort_providers()`` (or ``create_session()``) instead of constructing
providers ad-hoc.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import importlib
import io
import logging
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as _wait_futures
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypeVar

if TYPE_CHECKING:
    from bibr.config import MlOptions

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


def _cuda_devices_hidden() -> bool:
    """A GPU wheel still advertises its CUDA EP when the job has hidden all GPUs."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible is not None and visible.strip() in {"", "-1"}


def cuda_provider_available() -> bool:
    """True when onnxruntime exposes ``CUDAExecutionProvider`` in this process.

    The auto-detect signal for ONNX models (sentence segmenter): if the GPU
    execution provider is present, default to using it. Degrades to ``False``
    when onnxruntime is missing or fails to import — never raises.
    """
    if _cuda_devices_hidden():
        return False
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
    # Sessions set a level of their own. At its default, the general log prints a dozen
    # lines about "ScatterND" each time the layout model opens on an NVIDIA card.
    with contextlib.suppress(AttributeError):
        ort.set_default_logger_severity(3)
    _stop_usage_events(ort)
    return ort


def _stop_usage_events(ort) -> None:
    """Keep ONNX Runtime from handing its usage events to Windows.

    Windows passes them on to Microsoft if its user allows optional diagnostic data.
    The builds for other systems read ``ORT_DISABLE_TELEMETRY``, which ``bibr/__init__.py``
    sets; the one for Windows needs this call before the first model opens.
    """
    chosen = os.environ.get("ORT_DISABLE_TELEMETRY", "").strip().lower()
    if chosen in {"1", "true", "yes", "on", "y"}:
        with contextlib.suppress(AttributeError):
            ort.disable_telemetry_events()


def _coreml_cache_dir() -> Path:
    """Directory for CoreML EP compiled ``.mlmodelc`` cache on macOS."""
    override = os.environ.get("BIBR_COREML_CACHE_DIR", "").strip()
    if override:
        path = Path(override)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".cache"
        path = base / "bibr" / "coreml_cache"
    with contextlib.suppress(OSError):
        path.mkdir(parents=True, exist_ok=True)
    return path


_REGISTERED_CUDA_ARENAS: set[int] = set()
_CUDA_ARENA_LOCK = threading.Lock()


def _cuda_shared_arena_enabled(gpu_mem_limit: int | None) -> bool:
    """Whether to register a shared ``kNextPowerOfTwo`` CUDA env arena.

    Opt-in via ``BIBR_CUDA_SHARED_ARENA=1``. Default off: per-session
    ``kSameAsRequested`` arenas with per-run shrinkage keep peak VRAM rock-flat
    (~3.8–4.0 GB per worker across unlimited papers, enabling multi-worker GPU
    sharing) at equal or better end-to-end throughput once layout uses fixed
    batches and MFR uses amortized step shrinkage.
    """
    if gpu_mem_limit is not None:
        return False
    raw = os.environ.get("BIBR_CUDA_SHARED_ARENA", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _ensure_shared_cuda_arena(ort, device_id: int) -> bool:
    """Idempotently register a shared ``kNextPowerOfTwo`` CUDA arena on *device_id*."""
    if device_id in _REGISTERED_CUDA_ARENAS:
        return True
    create_v2 = getattr(ort, "create_and_register_allocator_v2", None)
    mem_info_cls = getattr(ort, "OrtMemoryInfo", None)
    alloc_type = getattr(ort, "OrtAllocatorType", None)
    mem_type = getattr(ort, "OrtMemType", None)
    arena_cfg_cls = getattr(ort, "OrtArenaCfg", None)
    if not (create_v2 and mem_info_cls and alloc_type and mem_type and arena_cfg_cls):
        return False
    with _CUDA_ARENA_LOCK:
        if device_id in _REGISTERED_CUDA_ARENAS:
            return True
        try:
            mi = mem_info_cls(
                "Cuda", alloc_type.ORT_ARENA_ALLOCATOR, int(device_id), mem_type.DEFAULT
            )
            cfg = arena_cfg_cls(
                {
                    "arena_extend_strategy": 0,
                    "max_dead_bytes_per_chunk": 128 * 1024 * 1024,
                }
            )
            create_v2("CUDAExecutionProvider", mi, {}, cfg)
            _REGISTERED_CUDA_ARENAS.add(device_id)
            return True
        except Exception as exc:  # noqa: BLE001 — fail closed to per-session arena
            if "already registered" in str(exc).lower():
                _REGISTERED_CUDA_ARENAS.add(device_id)
                return True
            logger.debug("Shared CUDA env arena registration skipped: %s", exc)
            return False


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

    # Select CPU *before* graph optimization and session construction. Otherwise
    # ORT retries on CPU with the CUDA graph and default thread pool (notably SaT).
    if enable_cuda and not _cuda_devices_hidden() and "CUDAExecutionProvider" in available:
        _preload_cuda_libraries(ort)
        # Always default to HEURISTIC: ORT's EXHAUSTIVE cuDNN search only
        # caches a single input shape per Conv node, so variable batch sizes
        # (e.g. layout chunks 4 -> 1 -> 4 or MFR chunks 16 -> 3 -> 16) evict
        # the cache and trigger multi-second re-benchmarking + GB workspace
        # spikes on every batch-size transition.
        algo = os.environ.get("BIBR_CUDNN_CONV_ALGO_SEARCH", "").strip().upper() or "HEURISTIC"
        # Note: sessions opened via create_session()/cuda_ort_session_options()
        # bind the shared kNextPowerOfTwo env arena (session.use_env_allocators=1)
        # when BIBR_CUDA_SHARED_ARENA=1. Autoregressive decoder_step sessions grow
        # tiny KV caches by +1 token per step (hundreds of calls per formula), so
        # kNextPowerOfTwo avoids per-step cudaMalloc stalls (~1.4x faster MFR).
        arena_strategy = (
            "kNextPowerOfTwo"
            if gpu_mem_limit is None and "decoder_step" in model_name.lower()
            else "kSameAsRequested"
        )
        cuda_opts: dict[str, str | int | bool] = {
            "arena_extend_strategy": arena_strategy,
            "do_copy_in_default_stream": True,
            "cudnn_conv_algo_search": algo,
            "use_tf32": 1,
        }
        if gpu_mem_limit is not None:
            cuda_opts["gpu_mem_limit"] = gpu_mem_limit
        if cuda_device_id is not None:
            cuda_opts["device_id"] = cuda_device_id
        providers.append(("CUDAExecutionProvider", cuda_opts))

    if enable_coreml and "CoreMLExecutionProvider" in available:
        coreml_opts: dict[str, str] = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "ModelCacheDirectory": str(_coreml_cache_dir()),
        }
        providers.append(("CoreMLExecutionProvider", coreml_opts))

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
_DEFAULT_SHARED_CUDA_SHRINK_INTERVAL_S = 30.0


def _cuda_arena_shrink_interval(
    gpu_mem_limit: int | None, *, shared_arena: bool = False
) -> float | None:
    """Seconds between CUDA arena shrinkages (0 = every non-deferred run, None = disabled).

    When ``BIBR_CUDA_ARENA_SHRINK_INTERVAL`` is set explicitly, honor it
    (``off``/``none``/``-1`` disables per-run shrinkage). Otherwise:
    - Under a shared ``kNextPowerOfTwo`` CUDA env arena with no explicit
      ``gpu_mem_limit``, return 30.0 s so consecutive batches run with zero
      ``cudaFree``/``cudaMalloc`` stalls while long-run VRAM stays bounded.
    - Under ``kSameAsRequested`` or an explicit ``gpu_mem_limit``, return ``0.0``
      so unused exact-size blocks are freed after every non-deferred run and
      cannot accumulate across variable sequence lengths.
    """
    raw = os.environ.get("BIBR_CUDA_ARENA_SHRINK_INTERVAL", "").strip().lower()
    if raw:
        if raw in {"off", "none", "false", "disabled", "-1"}:
            return None
        try:
            val = float(raw)
            return None if val < 0 else val
        except ValueError:
            pass
    if gpu_mem_limit is not None or not shared_arena:
        return 0.0
    return _DEFAULT_SHARED_CUDA_SHRINK_INTERVAL_S


class _ArenaShrinkingSession:
    """A CUDA or CPU session whose runs free arena memory they no longer use.

    Everything but ``run`` passes through to the wrapped ``InferenceSession``.
    Multi-chunk batch callers may wrap non-final chunks in
    :func:`defer_arena_shrink` so the arena is shrunk once at batch end rather
    than torn down and re-allocated on every micro-batch. When
    ``shrink_interval_s > 0``, consecutive non-deferred calls within the
    interval reuse warm arena blocks and shrink once the interval elapses.
    """

    def __init__(self, session, run_options, *, shrink_interval_s: float = 0.0) -> None:
        self._session = session
        self._run_options = run_options
        self._shrink_interval_s = max(0.0, float(shrink_interval_s))
        self._last_shrink = 0.0
        self._shrink_lock = threading.Lock()
        self._local = threading.local()

    def _should_shrink(self) -> bool:
        if getattr(self._local, "defer", 0) > 0:
            return False
        interval = self._shrink_interval_s
        if interval <= 0.0:
            return True
        now = time.monotonic()
        if self._last_shrink > 0.0 and (now - self._last_shrink) < interval:
            return False
        with self._shrink_lock:
            if self._last_shrink > 0.0 and (now - self._last_shrink) < interval:
                return False
            self._last_shrink = now
            return True

    @contextlib.contextmanager
    def defer_shrink(self):
        depth = getattr(self._local, "defer", 0)
        self._local.defer = depth + 1
        try:
            yield
        finally:
            self._local.defer = depth

    @contextlib.contextmanager
    def _noting_faults(self):
        """Note a CUDA fault that ends this process's use of the card (``gpu_fault``)."""
        try:
            yield
        except Exception as exc:
            from bibr.utils.gpu_fault import note_gpu_fault

            note_gpu_fault(exc)
            raise

    def run(self, output_names, input_feed, run_options=None):
        with self._noting_faults():
            if run_options is not None:
                return self._session.run(output_names, input_feed, run_options)
            if not self._should_shrink():
                return self._session.run(output_names, input_feed)
            return self._session.run(output_names, input_feed, self._run_options)

    def run_with_ort_values(self, output_names, input_dict_ort_values, run_options=None):
        with self._noting_faults():
            if run_options is not None:
                return self._session.run_with_ort_values(
                    output_names, input_dict_ort_values, run_options
                )
            if not self._should_shrink():
                return self._session.run_with_ort_values(output_names, input_dict_ort_values)
            return self._session.run_with_ort_values(
                output_names, input_dict_ort_values, self._run_options
            )

    def run_with_iobinding(self, iobinding, run_options=None):
        with self._noting_faults():
            if run_options is not None:
                return self._session.run_with_iobinding(iobinding, run_options)
            if not self._should_shrink():
                return self._session.run_with_iobinding(iobinding)
            return self._session.run_with_iobinding(iobinding, self._run_options)

    def __getattr__(self, name: str):
        return getattr(self._session, name)


def defer_arena_shrink(session):
    """Context manager suppressing per-run ORT arena shrinkage on non-final chunks."""
    defer = getattr(session, "defer_shrink", None)
    return defer() if callable(defer) else contextlib.nullcontext()


def shrink_arena_after_runs(
    session,
    *,
    shrink_cpu_arena: bool = False,
    gpu_mem_limit: int | None = None,
    shared_cuda_arena: bool = False,
):
    """Make runs of a CUDA or arena-enabled CPU ``session`` give unused memory back.

    ORT's per-session ``kSameAsRequested`` CUDA arena keeps every exact-size
    block it allocates across variable shapes, so without per-run shrinkage it
    fragments until VRAM is exhausted. When a shared ``kNextPowerOfTwo`` CUDA
    environment arena is active (``shared_cuda_arena=True``, no ``gpu_mem_limit``),
    power-of-2 blocks are reused across all sessions and shapes, so per-run
    shrinkage is skipped by default unless ``BIBR_CUDA_ARENA_SHRINK_INTERVAL``
    opts back in.

    For CPU sessions, pass ``shrink_cpu_arena=True`` only when the session was
    opened with ``enable_cpu_mem_arena=True`` (ORT rejects shrinkage on a
    device that has no arena). Otherwise a non-CUDA session comes back
    unchanged.
    """
    device = selected_device(session.get_providers())
    if device == "cuda":
        interval = _cuda_arena_shrink_interval(gpu_mem_limit, shared_arena=shared_cuda_arena)
        if interval is None:
            return session
        import onnxruntime as ort

        cuda_options = session.get_provider_options().get("CUDAExecutionProvider", {})
        run_options = ort.RunOptions()
        run_options.add_run_config_entry(
            _ARENA_SHRINKAGE, f"gpu:{cuda_options.get('device_id', '0')}"
        )
        return _ArenaShrinkingSession(session, run_options, shrink_interval_s=interval)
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


def cpu_session_threads(requested: int = 0) -> int:
    """Intra-op threads for a CPU session: *requested* when positive, else capped default.

    ``requested`` is the ``ML_ONNX_THREADS`` setting (0 = automatic, capped at
    ``min(available_cpu_count(), 4)`` so data-parallel page/chunk workers and
    concurrent ``bibr serve`` requests do not oversubscribe cores).
    """
    if requested > 0:
        return requested
    return min(available_cpu_count(), _DEFAULT_CPU_INTRA_THREADS)


def single_call_cpu_threads(requested: int = 0) -> int:
    """Intra-op threads for a CPU session that runs one large forward pass per paper.

    Models like the front-matter tagger run a single ``(1, ~2000)`` sequence per
    document and cannot data-parallelize across chunks. When ``ML_ONNX_THREADS``
    is automatic (0), allow up to 6 threads on 12+ logical-CPU hosts (matching
    P-core count without spilling onto E-cores); explicit ``ML_ONNX_THREADS``
    always overrides.
    """
    if requested > 0:
        return requested
    cores = available_cpu_count()
    target = max(_DEFAULT_CPU_INTRA_THREADS, min(6, cores // 2))
    return min(cores, target)


def cpu_data_parallel_workers(intra_threads: int | None = None, *, cap: int = 6) -> int:
    """Bounded data-parallel worker count for CPU ONNX inference.

    Each concurrent data-parallel call shares the session's ``intra - 1`` pool
    threads plus its own calling thread, so ``workers + (intra - 1) <= cores``
    keeps all cores utilized without oversubscribing the host or cgroup quota.
    """
    cores = available_cpu_count()
    if intra_threads is None:
        req, _spin = _onnx_thread_settings()
        intra = cpu_session_threads(req)
    else:
        intra = max(1, int(intra_threads))
    shared_budget = max(1, (cores - max(0, intra - 1)) // 2)
    return max(1, min(cap, max(cores // intra, shared_budget)))


def get_cpu_inference_pool() -> ThreadPoolExecutor:
    """Shared bounded worker pool for CPU ONNX data-parallel inference."""
    global _cpu_inference_pool, _cpu_inference_pool_workers
    target = cpu_data_parallel_workers(cap=8)
    req_threads, _spin = _onnx_thread_settings()
    if req_threads <= 0 and available_cpu_count() >= 8:
        # Cover SaT's 2-thread CPU sessions on 8-18 CPU hosts without resizing
        # the shared pool per caller.
        target = max(target, cpu_data_parallel_workers(2, cap=8))
    old_pool: ThreadPoolExecutor | None = None
    with _cpu_pool_lock:
        if _cpu_inference_pool is None or _cpu_inference_pool_workers != target:
            old_pool = _cpu_inference_pool
            _cpu_inference_pool = ThreadPoolExecutor(
                max_workers=target,
                thread_name_prefix="ort-cpu-dp",
            )
            _cpu_inference_pool_workers = target
        pool = _cpu_inference_pool
    if old_pool is not None:
        old_pool.shutdown(wait=False)
    return pool


_T = TypeVar("_T")
_R = TypeVar("_R")


def run_bounded_pool(pool: ThreadPoolExecutor, fn, items: Sequence, max_in_flight: int) -> list:
    """Submit *items* to *pool* keeping at most *max_in_flight* concurrent tasks.

    Unlike fixed wave barriers (where a single straggler blocks all other
    workers until the wave finishes), a sliding window submits the next item as
    soon as any worker finishes, preserving input order in the returned list.
    """
    n = len(items)
    if n == 0:
        return []
    limit = max(1, min(int(max_in_flight), n))
    if limit == 1:
        return [fn(item) for item in items]
    results: list = [None] * n
    in_flight: dict[Future, int] = {}
    next_idx = 0

    def _fill() -> None:
        nonlocal next_idx
        while next_idx < n and len(in_flight) < limit:
            in_flight[pool.submit(fn, items[next_idx])] = next_idx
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
    return run_bounded_pool(get_cpu_inference_pool(), fn, items, cap)


class OnnxCpuSettings(NamedTuple):
    """Immutable CPU options shared by the model cache and its ONNX sessions."""

    threads: int
    spinning: bool
    arena: bool
    shrink: bool

    @classmethod
    def from_ml(cls, ml: MlOptions) -> OnnxCpuSettings:
        return cls(
            int(ml.onnx_threads),
            bool(ml.onnx_spinning),
            bool(ml.onnx_cpu_arena),
            bool(ml.onnx_cpu_arena_shrink),
        )


_ml_settings_cache: tuple[tuple, OnnxCpuSettings] | None = None


def _read_onnx_ml_settings() -> OnnxCpuSettings:
    """Read all 4 ONNX CPU settings from one ``MlOptions`` construction (env-cached)."""
    global _ml_settings_cache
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
        cached = _ml_settings_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        val = OnnxCpuSettings.from_ml(MlOptions())
        _ml_settings_cache = key, val
        return val
    except Exception:  # noqa: BLE001 — a bad .env never stops a session from opening
        return OnnxCpuSettings(0, False, False, True)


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


@functools.cache
def cpu_clips_int8_sums(ort) -> bool:
    """:func:`~bibr.statement_tagger.runtime.clips_int8_sums`, asked once per process.

    The function lives there because that module may not import from bibr.
    """
    from bibr.statement_tagger.runtime import clips_int8_sums

    return clips_int8_sums(ort)


def apply_exact_int8(options, ort) -> None:
    """Have ORT add INT8 products in 32 bits on a processor that would clip the sums.

    Only there: on a processor with AVX-VNNI the option would replace exact
    kernels by slower ones.
    """
    if cpu_clips_int8_sums(ort):
        options.add_session_config_entry("session.x64quantprecision", "1")


def _cpu_has_avx512() -> bool:
    """Whether this processor has AVX-512, by NumPy's table; ``False`` for a NumPy without one."""
    for module in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):  # NumPy 2, 1
        with contextlib.suppress(Exception):
            return bool(importlib.import_module(module).__cpu_features__["AVX512F"])
    return False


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
    apply_exact_int8(options, ort)
    return options


def apply_cuda_cpu_threading(options, *, spinning: bool = False) -> None:
    """Cap the host CPU thread pool on a CUDA session to avoid idle spinning bloat.

    By default ORT creates a spinning CPU thread pool sized to every logical core
    for *each* CUDA session (8+ sessions x N cores contending with PDF rendering,
    tokenization, and async workers). Cap CUDA host intra-op threads to
    ``min(2, available_cpu_count())`` with spinning off, independent of CPU-only
    ``ML_ONNX_THREADS`` settings.
    """
    options.intra_op_num_threads = min(2, available_cpu_count())
    options.inter_op_num_threads = 1
    if not spinning:
        options.add_session_config_entry(_INTRA_OP_SPINNING, "0")


def cuda_ort_session_options(
    *, gpu_mem_limit: int | None = None, device_id: int = 0
) -> tuple[object | None, bool]:
    """``(SessionOptions, shared_arena)`` tuned for CUDA callers outside :func:`create_session`.

    Used by callers like ``wtpsplit_lite.SaT`` that open their own
    ``InferenceSession``. Caps the CUDA session's host CPU thread pool and
    disables idle spin-waiting; also binds the shared ``kNextPowerOfTwo`` CUDA
    env arena when ``BIBR_CUDA_SHARED_ARENA=1``.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return None, False
    options = ort.SessionOptions()
    options.log_severity_level = 3
    apply_cuda_cpu_threading(options)
    shared = False
    if _cuda_shared_arena_enabled(gpu_mem_limit) and _ensure_shared_cuda_arena(ort, device_id):
        with contextlib.suppress(Exception):
            options.add_session_config_entry("session.use_env_allocators", "1")
            shared = True
    return options, shared


def _ort_graph_cache_dir() -> Path | None:
    """Directory for cached ORT pre-optimized CPU graphs, or ``None`` when disabled."""
    raw = os.environ.get("BIBR_ORT_GRAPH_CACHE", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return None
    override = os.environ.get("BIBR_ORT_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        base = Path(xdg)
    else:
        try:
            base = Path.home() / ".cache"
        except RuntimeError:
            return None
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


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _model_content_fingerprint(
    model_path: Path, resolved: Path, size: int, *, verify_layout: bool = False
) -> str:
    """Content fingerprint shared by the graph caches and layout calibration.

    A cache blob can have an opaque name, even one that looks like a digest.
    For files eligible for CPU layout calibration, hash all the bytes before
    cache lookup or return an empty key to skip caching on a read error.
    The distinct prefix also retires graphs keyed by old aliases.
    """
    from bibr.utils._layout_v4_calib import PINNED_LAYOUT_V4_BYTES

    if verify_layout and size == PINNED_LAYOUT_V4_BYTES:
        try:
            with resolved.open("rb") as fh:
                return "sha256:" + hashlib.file_digest(fh, "sha256").hexdigest()
        except OSError:
            return ""
    name = resolved.name
    if len(name) in (40, 64) and all(ch in _HEX_CHARS for ch in name):
        return f"blob:{name.lower()}"
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    sample = 65_536
    try:
        with open(resolved, "rb") as fh:
            if size <= sample * 3:
                h.update(fh.read())
            else:
                h.update(fh.read(sample))
                fh.seek(size // 2 - sample // 2)
                h.update(fh.read(sample))
                fh.seek(max(0, size - sample))
                h.update(fh.read(sample))
    except OSError:
        h.update(str(model_path).encode())
    return h.hexdigest()


_GRAPH_CACHE_VERSION = "v4"
_MIN_PREPACK_ORT_VERSION = (1, 20)


def _ort_version_tuple(ort) -> tuple[int, int]:
    ver = getattr(ort, "__version__", "")
    if not isinstance(ver, str):
        return (0, 0)
    parts = ver.split(".")
    try:
        return (int(parts[0]), int(re.match(r"\d+", parts[1]).group()))  # type: ignore[union-attr]
    except (IndexError, ValueError, AttributeError):
        return (0, 0)


def _ort_prepack_cache_enabled(ort) -> bool:
    """Whether to save & zero-copy mmap prepacked constant initializers in the CPU graph cache."""
    raw = os.environ.get("BIBR_ORT_PREPACK_CACHE", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    return _ort_version_tuple(ort) >= _MIN_PREPACK_ORT_VERSION


@functools.lru_cache(maxsize=1)
def _os_cpu_feature_flags() -> frozenset[str]:
    """Read OS-reported CPU feature flags not exposed in NumPy (e.g. ARM I8MM, x86 AMX)."""
    flags: set[str] = set()
    if sys.platform.startswith("linux"):
        with (
            contextlib.suppress(OSError),
            open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh,
        ):
            for line in fh:
                if line.startswith(("flags", "Features")):
                    _, _, val = line.partition(":")
                    flags.update(tok.lower() for tok in val.split())
                    break
    elif sys.platform == "darwin":
        with contextlib.suppress(Exception):
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            for sysctl_key, flag in (
                (b"hw.optional.arm.FEAT_I8MM", "i8mm"),
                (b"hw.optional.arm.FEAT_DotProd", "asimddp"),
            ):
                val = ctypes.c_int(0)
                sz = ctypes.c_size_t(ctypes.sizeof(val))
                if (
                    libc.sysctlbyname(sysctl_key, ctypes.byref(val), ctypes.byref(sz), None, 0) == 0
                    and val.value == 1
                ):
                    flags.add(flag)
    return frozenset(flags)


def _cpu_extra_isa_flags() -> str:
    """Extra ISA flags that change MLAS prepacked weight layouts across CPUs."""
    is_x86 = platform.machine().lower() in ("x86_64", "amd64", "i386", "i686")
    tags: list[str] = []
    for module in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        with contextlib.suppress(Exception):
            feats = importlib.import_module(module).__cpu_features__
            pairs: tuple[tuple[str, str], ...]
            if is_x86:
                pairs = (
                    ("AVX512VNNI", "avx512vnni"),
                    ("AVX512BF16", "avx512bf16"),
                    ("AVX512FP16", "avx512fp16"),
                    ("AVX512_SPR", "avx512spr"),
                )
            else:
                pairs = (
                    ("ASIMDDP", "dotprod"),
                    ("SVE", "sve"),
                )
            tags.extend(flag for key, flag in pairs if feats.get(key))
            break
    os_flags = _os_cpu_feature_flags()
    if is_x86:
        for key, flag in (("amx_int8", "amxint8"), ("amx_bf16", "amxbf16")):
            if key in os_flags and flag not in tags:
                tags.append(flag)
    else:
        for key, flag in (("asimddp", "dotprod"), ("i8mm", "i8mm")):
            if key in os_flags and flag not in tags:
                tags.append(flag)
    return "".join(f"|{t}" for t in tags)


def _graph_cache_path(
    model_path: Path,
    providers,
    ort,
    *,
    old_format: bool = False,
    opt_tag: str | None = None,
) -> Path | None:
    """Path without suffix of a CPU-optimized ONNX graph in the cache, or ``None`` to bypass.

    ``old_format`` asks for the graph of bibr 0.9.5, which had its weights inside.
    """
    # Only cache pure-CPU chains: CUDA and CoreML perform EP-specific graph
    # partitioning that must not be shared with CPUExecutionProvider cache files.
    if not providers or any(
        (p[0] if isinstance(p, tuple) else p) != "CPUExecutionProvider" for p in providers
    ):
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
    # Check both unresolved (HF snapshot symlink dir) and resolved (blob dir).
    if _has_external_data(model_path) or (resolved != model_path and _has_external_data(resolved)):
        return None
    fingerprint = _model_content_fingerprint(
        model_path, resolved, st.st_size, verify_layout=not old_format
    )
    if not fingerprint:
        return None
    key = f"{fingerprint}|{st.st_size}|{ort_version}|cpu|{platform.machine()}"
    if old_format:
        key = f"v2|{key}"
    else:
        ver = _GRAPH_CACHE_VERSION if _ort_prepack_cache_enabled(ort) else "v3"
        key = f"{ver}|{key}"
        if cpu_clips_int8_sums(ort):
            key += "|exact-int8"
        if _cpu_has_avx512():
            # ORT stores convolution weights in blocks of 16 numbers there and of 8
            # elsewhere. The other kind loads without an error and finds nothing.
            key += "|avx512"
        key += _cpu_extra_isa_flags()
        if opt_tag:
            key += f"|opt={opt_tag}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return cache_dir / digest


def mark_graph_used(graph: Path) -> None:
    """Renew the time of a cached graph and its weights: see :func:`_remove_unused_graphs`."""
    for file in (graph, graph.with_suffix(".weights")):
        with contextlib.suppress(OSError):  # no weights file, or a read-only cache directory
            os.utime(file)


# Graphs, their weights, split MFR decoders, and what a crash or bibr 0.9.5 left beside them.
_GRAPH_FILES = re.compile(
    r"\.?[0-9a-f]{24}(?:(?:_opt|_prefill|_step)?(?:\..+)?\.(?:onnx|weights|tmp)|_sat|_sat_src)"
)


def _remove_unused_graphs(cache_dir: Path, *, replaced: Path | None) -> None:
    """Delete the graph ``replaced`` and all that nobody opened for 30 days.

    bibr 0.9.5 does not renew the time of a graph it opens, so the last read
    counts too, where the system records it.
    """
    limit = time.time() - 30 * 86_400
    for file in list(cache_dir.glob("*")):
        if not _GRAPH_FILES.fullmatch(file.name):
            continue
        with contextlib.suppress(OSError):
            times = file.lstat()
            if file == replaced or max(times.st_mtime, times.st_atime) < limit:
                if file.is_dir():
                    shutil.rmtree(file)
                else:
                    file.unlink()


def _cached_graphs(cached: Path) -> list[Path]:
    """The graphs in the cache for ``cached``: none where this user may not enter the folder."""
    try:
        return sorted(cached.parent.glob(f"{cached.name}.*.onnx"))
    except OSError:  # Python 3.11 and 3.12 raise it
        return []


def _open_cached_graph(ort, cached: Path, options, providers, *, use_direct_buffers: bool = False):
    """A session on a graph that :func:`_write_cached_graph` saved, or ``None`` if none loads."""
    level = options.graph_optimization_level
    direct_set = False
    for graph in _cached_graphs(cached):
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if use_direct_buffers and not direct_set:
            with contextlib.suppress(Exception):
                options.add_session_config_entry(
                    "session.use_external_initializer_file_buffers_directly", "1"
                )
            direct_set = True
        try:
            session = ort.InferenceSession(str(graph), sess_options=options, providers=providers)
        except Exception:  # noqa: BLE001 — a missing or cut file only costs a rebuild
            logger.debug("Failed to load cached ORT graph %s; rebuilding it", graph, exc_info=True)
            options.graph_optimization_level = level
            with contextlib.suppress(OSError):
                graph.unlink()
        else:
            mark_graph_used(graph)
            return session
    return None


# Serialize first-run cache builds across threads within one process so
# concurrent model startup (e.g. ClassifierResources.start) does not spike RAM
# by running 5 graph rewrites + ORT optimizations simultaneously. Reentrant so
# in-thread test hooks (test_two_processes_write_at_once) never deadlock.
_CACHE_BUILD_LOCK = threading.RLock()

_save_failure_said = False


def _say_save_failure(exc: Exception, model_path: Path, tmp_dir: Path) -> None:
    """Say once per process that the optimized copies cannot be saved: every model hits it."""
    global _save_failure_said
    logger.debug("ORT graph cache write failed for %s", model_path, exc_info=exc)
    if _save_failure_said:
        return
    _save_failure_said = True
    reason: Exception = exc
    if not isinstance(exc, OSError):
        # ONNX Runtime only says that it failed to write. Its cut file still fills
        # the disk, so the system refuses the next write too and says why.
        try:
            with tempfile.TemporaryFile(dir=tmp_dir) as probe:
                probe.write(bytes(1 << 20))
        except OSError as refused:
            reason = refused
    text = getattr(reason, "strerror", None) or str(reason)
    logger.warning(
        "bibr could not save its optimized copies of the models in %s (about 3 GB): %s. "
        "It still works, but opening the models takes longer each time.",
        tmp_dir.parent,
        textwrap.shorten(text, 160, placeholder=" …"),
    )


def _write_cached_graph(
    ort,
    model_path: Path,
    cached: Path,
    options,
    providers,
    *,
    prepack: bool = False,
    build_source: Callable[[Path], Path] | None = None,
) -> Path | None:
    """Have ORT optimize ``model_path`` and save the graph with its weights in a second file.

    A session maps the weights instead of copying them, so nobody may replace
    or delete a file that another process could have open: Windows refuses it,
    and a process that maps the file from another machine would crash. Every
    write therefore adds a pair with a name of its own, ``<cached>.<token>``.
    Returns the new weights file.
    """
    with _CACHE_BUILD_LOCK:
        if _cached_graphs(cached):
            return None
        stem = f"{cached.name}.{uuid.uuid4().hex[:12]}"
        weights = cached.with_name(f"{stem}.weights")
        tmp_dir = cached.with_name(f".{stem}.tmp")
        try:
            tmp_dir.mkdir(parents=True)
        except OSError as exc:  # a read-only cache directory
            logger.debug("ORT graph cache directory %s is not writable (%s)", cached.parent, exc)
            return None
        try:
            effective_src = build_source(tmp_dir) if build_source is not None else model_path
            options.optimized_model_filepath = str(tmp_dir / f"{stem}.onnx")
            options.add_session_config_entry(
                "session.optimized_model_external_initializers_file_name", weights.name
            )
            if prepack:
                with contextlib.suppress(Exception):
                    options.add_session_config_entry(
                        "session.save_external_prepacked_constant_initializers", "1"
                    )
                    options.add_session_config_entry("session.prepack.enable_parallel", "1")
            build_sess = ort.InferenceSession(
                str(effective_src), sess_options=options, providers=providers
            )
            del build_sess
            # Weights first: a graph in the cache then has them. A graph without
            # large tensors comes without a weights file.
            files = [f for f in (tmp_dir / weights.name, tmp_dir / f"{stem}.onnx") if f.is_file()]
            for file in files:
                # Without this a graph could find zeros after a power cut. Windows
                # flushes only a file that is open for writing.
                with open(file, "rb+") as fh:
                    os.fsync(fh.fileno())
            if _cached_graphs(cached):
                return None  # another process was faster
            for file in files:
                os.replace(file, cached.with_name(file.name))
            return weights
        except Exception as exc:  # noqa: BLE001 — a full disk must not fail model load
            with contextlib.suppress(OSError):
                weights.unlink()
            _say_save_failure(exc, model_path, tmp_dir)
            return None
        finally:
            options.optimized_model_filepath = ""
            shutil.rmtree(tmp_dir, ignore_errors=True)
            # First-ever cache builds run once per model and allocate hundreds of
            # MB of transient protobuf/prepack buffers across concurrent startup
            # threads; return freed glibc arena pages immediately so multi-model
            # cold startup does not accumulate dead arena holes across threads.
            import gc

            from bibr.utils.heap import release_free_heap

            gc.collect()
            release_free_heap(min_interval=0.0)


def open_ort_session(
    ort,
    model_path: str | Path,
    options,
    providers,
    *,
    use_graph_cache: bool = True,
    opt_tag: str | None = None,
    build_source: Callable[[Path], Path] | None = None,
):
    """Open an ``ort.InferenceSession``, caching ORT's pre-optimized CPU graph on disk.

    Graph optimization (constant folding, layout transforms, node fusion) runs
    once per immutable ``(model, size, mtime, ort_version, arch)``. Every
    session, the first one too, is opened on the cached files with
    ``ORT_DISABLE_ALL``: that skips redundant graph optimization (~3.7x faster
    cold startup across bibr's ONNX models, bit-identical outputs) and zero-copy
    mmaps prepacked weights directly from ``.weights`` (~92% lower ``RssAnon``).
    """
    path = Path(model_path)
    prepack = _ort_prepack_cache_enabled(ort)
    cached = _graph_cache_path(path, providers, ort, opt_tag=opt_tag) if use_graph_cache else None
    if cached is not None:
        session = _open_cached_graph(ort, cached, options, providers, use_direct_buffers=prepack)
        if session is None:
            weights = _write_cached_graph(
                ort,
                path,
                cached,
                options,
                providers,
                prepack=prepack,
                build_source=build_source,
            )
            session = _open_cached_graph(
                ort, cached, options, providers, use_direct_buffers=prepack
            )
            if session is not None:
                old = _graph_cache_path(path, providers, ort, old_format=True)
                _remove_unused_graphs(cached.parent, replaced=old and old.with_suffix(".onnx"))
            elif weights is not None:
                with contextlib.suppress(OSError):
                    weights.unlink()  # its graph does not load here
        if session is not None:
            return session
    with contextlib.ExitStack() as stack:
        eff_path: str | Path = model_path
        if build_source is not None:
            td = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="bibr-gopt-")))
            eff_path = build_source(td)
        try:
            return ort.InferenceSession(str(eff_path), sess_options=options, providers=providers)
        except Exception as exc:
            if selected_device(providers) != "cpu" or not cpu_clips_int8_sums(ort):
                raise
            if opt_tag and "lint8=1" in opt_tag:
                # Never silently fall back to clipping INT8 sums on the layout detector;
                # let create_session reopen the unquantized FP32 source graph instead.
                raise
            # ORT's exact mode refuses a weight or zero point that several INT8 products share.
            logger.warning(
                "%s does not open with exact INT8 sums (%s); opening it without", eff_path, exc
            )
            options.add_session_config_entry("session.x64quantprecision", "0")
            return ort.InferenceSession(str(eff_path), sess_options=options, providers=providers)


def create_session(
    model_path: str | Path,
    *,
    device: str | None = None,
    model_name: str = "",
    gpu_mem_limit: int | None = None,
    disable_cpu_arena: bool = False,
    allow_coreml: bool = True,
    allow_openvino: bool = True,
    allow_mlx: bool = True,
    allow_graph_opt: bool = True,
    cpu_intra_threads: int | None = None,
    cpu_settings: OnnxCpuSettings | None = None,
):
    """Open an ``InferenceSession`` on ``model_path`` and report its device.

    Returns ``(session, device)`` where ``device`` is ``"cuda"`` or ``"cpu"``,
    the one the session got (see :func:`session_device`). A CUDA session comes
    back wrapped by :func:`shrink_arena_after_runs`. Graph optimisations are
    left at ORT's default (all), which is what the wtpsplit segmenter already
    runs with.

    When provided, ``cpu_settings`` replaces the process defaults, including
    for a CPU fallback after GPU failure. ``cpu_intra_threads`` is a model's
    preferred thread count when the configured thread count is automatic.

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
    if allow_openvino and providers == ["CPUExecutionProvider"]:
        from bibr.utils.openvino_runtime import openvino_layout_precision

        precision = openvino_layout_precision(model_name)
        if precision:
            from bibr.utils.openvino_runtime import create_static_layout_session

            return create_static_layout_session(model_path, precision), "cpu"

    # Native Apple Silicon Metal GPU (MLX float32) for float ModernBERT models
    # and PP-DocLayout ONNX graphs. Fails closed cleanly to ORT for unsupported graphs.
    if allow_mlx and len(providers) == 1 and providers[0] == "CPUExecutionProvider":
        from bibr.utils.mlx_layout import (
            create_mlx_layout_session,
            mlx_layout_mode,
            should_try_mlx_layout,
        )
        from bibr.utils.mlx_modernbert import (
            create_mlx_mmbert_session,
            mlx_mmbert_mode,
            should_try_mlx_mmbert,
        )

        if should_try_mlx_mmbert(Path(model_path), model_name=model_name):
            try:
                mlx_session = create_mlx_mmbert_session(model_path, model_name=model_name)
                if mlx_session is not None:
                    return mlx_session, "cpu"
            except Exception as exc:  # noqa: BLE001 — auto mode falls back cleanly to ORT
                if mlx_mmbert_mode() == "on":
                    raise
                logger.warning(
                    "MLX ModernBERT load failed for %s (%s); falling back to ONNX Runtime",
                    model_name or Path(model_path).name,
                    exc,
                )
        if should_try_mlx_layout(Path(model_path), model_name=model_name):
            try:
                mlx_layout_session = create_mlx_layout_session(model_path, model_name=model_name)
                if mlx_layout_session is not None:
                    return mlx_layout_session, "cpu"
            except Exception as exc:  # noqa: BLE001 — auto mode falls back cleanly to ORT
                if mlx_layout_mode() == "on":
                    raise
                logger.warning(
                    "MLX layout load failed for %s (%s); falling back to ONNX Runtime",
                    model_name or Path(model_path).name,
                    exc,
                )
    # Optional OpenVINO CPU backend (pip install 'bibr[openvino]'): when this
    # session targets pure CPU and OpenVINO is installed + compatible with the
    # graph, route through OpenVINO (1.45x-3.5x faster & ~50% less RAM via
    # cached WC-INT8_SYM / hybrid INT8). Falls back to ORT in auto mode.
    if allow_openvino and len(providers) == 1 and providers[0] == "CPUExecutionProvider":
        from bibr.utils.openvino_runtime import (
            create_openvino_session,
            openvino_backend_mode,
            should_use_openvino_cpu,
        )

        if should_use_openvino_cpu(Path(model_path), model_name=model_name):
            try:
                ov_session = create_openvino_session(
                    model_path,
                    model_name=model_name,
                    requested_threads=cpu_settings.threads if cpu_settings is not None else None,
                )
                return ov_session, "cpu"
            except Exception as exc:  # noqa: BLE001 — auto mode falls back cleanly to ORT
                if openvino_backend_mode() == "openvino":
                    raise
                logger.warning(
                    "OpenVINO CPU load failed for %s (%s); falling back to ONNX Runtime",
                    model_name or Path(model_path).name,
                    exc,
                )

    def _cpu_options():
        cpu = cpu_settings if cpu_settings is not None else _read_onnx_ml_settings()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        apply_cpu_threading(
            opts, requested=cpu.threads or cpu_intra_threads or 0, spinning=cpu.spinning
        )
        apply_exact_int8(opts, ort)
        enabled = apply_cpu_memory(
            opts, disable_arena=disable_cpu_arena, cpu_arena_setting=cpu.arena
        )
        return opts, enabled and cpu.shrink

    shrink_cpu = False
    shared_cuda_arena = False
    if selected_device(providers) == "cuda":
        options = ort.SessionOptions()
        options.log_severity_level = 3
        apply_cuda_cpu_threading(options)
        cuda_dev_id = cuda_device_id_for(device)
        eff_dev_id = int(cuda_dev_id) if cuda_dev_id is not None else 0
        if _cuda_shared_arena_enabled(gpu_mem_limit) and _ensure_shared_cuda_arena(ort, eff_dev_id):
            with contextlib.suppress(Exception):
                options.add_session_config_entry("session.use_env_allocators", "1")
                shared_cuda_arena = True
    else:
        options, shrink_cpu = _cpu_options()

    def _resolve_opt(target_dev: str) -> Path:
        if not allow_graph_opt:
            return Path(model_path)
        from bibr.utils.onnx_graph_opt import get_optimized_model_path

        return get_optimized_model_path(model_path, target_device=target_dev, model_name=model_name)

    def _open_with_fallback(target_dev: str, sess_opts, sess_providers):
        # On pure CPU with the ORT graph cache enabled, optimize directly into
        # the ORT cache build step so we do not persist duplicate *_opt.onnx
        # copies alongside .onnx + .weights (~1.3 GB disk savings across models).
        if (
            allow_graph_opt
            and target_dev == "cpu"
            and _ort_graph_cache_dir() is not None
            and sess_providers == ["CPUExecutionProvider"]
        ):
            from bibr.utils.onnx_graph_opt import cpu_opt_cache_tag, write_optimized_model_temp

            exact_int8 = cpu_clips_int8_sums(ort)
            opt_tag = cpu_opt_cache_tag(model_path, model_name=model_name, exact_int8=exact_int8)
            if opt_tag is not None:
                try:
                    return open_ort_session(
                        ort,
                        model_path,
                        sess_opts,
                        sess_providers,
                        opt_tag=opt_tag,
                        build_source=lambda td: write_optimized_model_temp(
                            model_path,
                            td / "gopt_input.onnx",
                            target_device="cpu",
                            model_name=model_name,
                            exact_int8=exact_int8,
                        ),
                    )
                except Exception as opt_exc:
                    logger.warning(
                        "Optimized ONNX graph failed to load for %s (%s); falling back to source graph",
                        model_name or Path(model_path).name,
                        opt_exc,
                    )
                    return open_ort_session(ort, model_path, sess_opts, sess_providers)
        opt_p = _resolve_opt(target_dev)
        if opt_p == Path(model_path):
            return open_ort_session(ort, model_path, sess_opts, sess_providers)
        fallback_opt_tag: str | None = None
        if target_dev == "cpu":
            from bibr.utils.onnx_graph_opt import cpu_opt_cache_tag

            fallback_opt_tag = cpu_opt_cache_tag(
                model_path, model_name=model_name, exact_int8=cpu_clips_int8_sums(ort)
            )
        try:
            return open_ort_session(ort, opt_p, sess_opts, sess_providers, opt_tag=fallback_opt_tag)
        except Exception as opt_exc:
            if is_session_gpu_oom(opt_exc, sess_providers):
                raise
            if opt_p.name.endswith("_opt.onnx"):
                with contextlib.suppress(OSError):
                    opt_p.unlink()
            logger.warning(
                "Optimized ONNX graph failed to load for %s (%s); falling back to source graph",
                model_name or Path(model_path).name,
                opt_exc,
            )
            return open_ort_session(ort, model_path, sess_opts, sess_providers)

    target_dev = selected_device(providers)
    session = None
    try:
        session = _open_with_fallback(target_dev, options, providers)
    except Exception as exc:
        if not is_session_gpu_oom(exc, providers):
            raise
        warn_session_on_cpu(model_name, exc)
    if session is None:
        # Opened outside the handler, so the failed session's buffers are
        # released first. The CPU session gets the options a CPU request for
        # this model would have had.
        providers = get_ort_providers(enable_cuda=False, enable_coreml=False, model_name=model_name)
        options, shrink_cpu = _cpu_options()
        session = _open_with_fallback("cpu", options, providers)
    device = session_device(session, providers, model_name=model_name)
    if device == "cpu" and selected_device(providers) == "cuda":
        # ORT silently dropped the CUDA provider (e.g. missing cuDNN) and
        # opened on CPU with unbounded threads, spinning, and unshrunk arena.
        # Drop that session and reopen cleanly with tuned CPU options and CPU graph.
        session = None
        cpu_providers = get_ort_providers(
            enable_cuda=False, enable_coreml=False, model_name=model_name
        )
        options, shrink_cpu = _cpu_options()
        session = _open_with_fallback("cpu", options, cpu_providers)
    return (
        shrink_arena_after_runs(
            session,
            shrink_cpu_arena=device == "cpu" and shrink_cpu,
            gpu_mem_limit=gpu_mem_limit,
            shared_cuda_arena=shared_cuda_arena,
        ),
        device,
    )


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

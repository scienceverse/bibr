"""Local single-machine pipeline orchestrator.

Runs the full bibr paper processing pipeline on a single machine
with sequential GPU model loading to avoid VRAM conflicts.

Key optimisation: OCR engine startup (30-90 s) runs in a background
thread *during* layout detection, hiding most of the latency.  SGLang
spawns child processes with their own CUDA contexts, and vllm-mlx runs
as a managed subprocess — both coexist safely with the PyTorch layout
model in the main process.

Batch mode: ``process_chunk()`` processes multiple files through shared
pipeline stages.  Each model loads once per chunk and loops over files
within its stage.  HTTP OCR fires concurrent requests across files;
local OCR stays sequential.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from bibr.pipeline.pipeline import Pipeline

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.pipeline.context import (
        ConsolidationMode,
        MemoryMode,
        RefParseStrategy,
        RefSegStrategy,
    )
    from bibr.pipeline.enricher import Enricher

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cgroup_memory_limit_bytes(
    proc_cgroup: str = "/proc/self/cgroup", fs_root: str = "/sys/fs/cgroup"
) -> int | None:
    """Bytes a cgroup memory limit allows (``docker --memory``, Kubernetes, Slurm), or ``None``.

    Reads cgroup v2 ``memory.max`` of the process's cgroup and of every parent (the
    smallest limit wins), then cgroup v1 ``memory.limit_in_bytes``. cgroup v1 writes
    "no limit" as a number near 2**63; the caller takes the smaller of this and the
    machine's RAM, so that needs no special case here.
    """
    from bibr.utils.onnx_providers import _cgroup_v2_dirs

    def read(path: str) -> int | None:
        try:
            with open(path, encoding="utf-8") as fh:
                value = int(fh.read().split()[0])  # "max" is no limit: ValueError
        except (OSError, ValueError, IndexError):
            return None
        return value if value > 0 else None

    limits = [
        read(os.path.join(folder, "memory.max")) for folder in _cgroup_v2_dirs(proc_cgroup, fs_root)
    ]
    found = [limit for limit in limits if limit is not None]
    if found:
        return min(found)
    return read(os.path.join(fs_root, "memory", "memory.limit_in_bytes"))


def _get_system_memory_gb() -> float:
    """RAM this process can use, in GB, on Windows, macOS and Linux.

    The machine's physical RAM; on Linux, a smaller cgroup memory limit instead
    (a container or a batch job given 8 GB on a 64 GB host has 8 GB).
    """
    if os.name == "nt":
        try:
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(  # type: ignore[attr-defined]
                ctypes.byref(status)
            ):
                return float(status.total_physical) / (1024**3)
        except (AttributeError, OSError, ValueError):
            pass
    # macOS: sysctl
    try:
        import subprocess

        result = subprocess.run(  # noqa: S603
            ["sysctl", "-n", "hw.memsize"],  # noqa: S607
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return int(result.stdout.strip()) / (1024**3)
    except Exception:  # noqa: S110
        pass
    # Linux: os.sysconf
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        limit = _cgroup_memory_limit_bytes()
        if limit is not None:
            total = min(total, limit)
        return total / (1024**3)
    except (ValueError, OSError):
        pass
    return 16.0  # safe default


# Managed local LLM backends — bibr launches and owns the server process for
# each of these (vllm on Linux/CUDA, MLX runtimes on Apple Silicon). Used to gate
# OCR VRAM teardown, doctor checks, preflight, and --no-llm suppression.
LOCAL_LLM_BACKENDS = frozenset({"vllm", "vllm-mlx", "rapid-mlx", "llama-cpp", "llmster"})

# Every accepted ``--llm`` / ``LLM_BACKEND`` value once the ``local`` alias is
# resolved: cloud plus the managed local backends.
_VALID_LLM_BACKENDS = frozenset({"cloud"}) | LOCAL_LLM_BACKENDS


def resolve_llm_backend(raw: str, settings: GlobalSettings | None = None) -> str:
    """Resolve the ``local`` LLM-backend alias to a concrete backend.

    ``local`` auto-picks rapid-mlx (falling back to vllm-mlx when the
    rapid-mlx executable is missing) on Apple Silicon, llama.cpp on Windows
    and VRAM-constrained CUDA cards, and vLLM on larger Linux CUDA systems.
    Concrete names pass through unchanged. Any value outside the documented
    backend set raises ``InputValidationError`` rather than silently falling
    through to cloud. Shared by the CLI and ``LocalPipeline`` so the library
    API accepts everything ``bibr chew --llm`` does.

    ``settings`` is the pipeline's settings snapshot: the rapid-mlx
    availability check must consult it, not the process-global Settings,
    so an injected ``rapid_mlx.executable`` resolves the same way the
    server later launches.
    """
    if raw == "local":
        import platform
        import sys

        is_mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
        if is_mac_arm:
            # Prefer the supported Apple Silicon runtime, falling back when it is unavailable.
            from bibr.local.rapid_mlx import rapid_mlx_unavailable_reason

            if rapid_mlx_unavailable_reason(settings=settings) is None:
                return "rapid-mlx"
            return "vllm-mlx"
        if sys.platform == "win32":
            return "llama-cpp"
        from bibr.local.llm_models import cuda_llm_backend_for, detect_hardware

        platform_key, memory_gb = detect_hardware()
        if platform_key == "cuda":
            return cuda_llm_backend_for(memory_gb)
        return "vllm"

    if raw not in _VALID_LLM_BACKENDS:
        from bibr.exceptions import InputValidationError

        raise InputValidationError(
            f"Unknown LLM backend {raw!r}. Valid values: cloud, local, vllm, vllm-mlx, "
            "rapid-mlx, llama-cpp, llmster."
        )
    return raw


#: CUDA cards below this size (GiB of nvidia-smi's ``memory.total``, within the
#: registry's ``CARD_SIZE_TOLERANCE_GB``) run the aggressive memory mode when
#: bibr manages the LLM server on the same card (``GPU_LLM_SERVER_BACKENDS``).
#: There the managed vLLM LLM server starts every chunk with only about 1 GiB
#: to spare (the 4B's W4A16 build needed 8 GiB free on vLLM 0.31, 7.75 on
#: vLLM 0.32; a 10 GB card beside a desktop has about 9 GiB), and aggressive
#: mode unloads bibr's GPU sessions
#: before it starts (0.27 GiB left, against about 2.4 GiB once balanced
#: mode's have grown). A 12 GB card finished 100 papers in balanced mode
#: beside a desktop, its last starts finding 8.6 GiB free. Without a local LLM
#: server on the card (a cloud or remote LLM, or ``--no-llm``) nothing needs
#: that room, and the rule is the one before: aggressive up to 8 GB.
CUDA_BALANCED_MIN_GB = 12

#: The ``--llm`` / ``LLM_BACKEND`` values for which bibr starts and manages the
#: LLM server on the CUDA card itself (``local`` resolves to one of them
#: there). Other managed backends (``llmster``) and every remote one keep the
#: card-size rule from before ``CUDA_BALANCED_MIN_GB``.
GPU_LLM_SERVER_BACKENDS = frozenset({"local", "vllm", "llama-cpp"})

#: The largest CUDA card (GiB) that runs aggressive mode when no LLM server of
#: bibr's shares the card: OCR alone (PaddleOCR-VL needs 8 GB) and bibr's own
#: GPU sessions.
CUDA_AGGRESSIVE_MAX_GB_WITHOUT_LOCAL_LLM = 8


def _auto_memory_mode(
    platform_key: str | None,
    accel_gb: float | None,
    system_ram_gb: float,
    *,
    llm_backend: str | None = None,
) -> MemoryMode:
    """Pure hardware → memory-mode rule (shared by runtime default and setup).

    ``accel_gb`` is discrete-GPU VRAM for ``cuda`` and unified memory for
    ``mlx``. On Apple Silicon the OCR and local-LLM servers never coexist
    within a chunk (``_should_unload_ocr_after_chunk`` hands unified memory
    from one to the other), and the current MLX models are small (GLM-OCR
    8-bit ≈1.5 GB, LLM ≤5 GB), so 16 GB Macs run ``balanced`` fine. Compared
    to ``aggressive`` that saves a 30-60 s OCR server reload per chunk and
    keeps layout+segmenter resident; only ≤8 GB machines still need
    ``aggressive`` (caught by the ``system_ram_gb`` rule below, since
    ``accel_gb`` is unified memory on mlx).

    On CUDA the rule depends on ``llm_backend``, the run's ``--llm`` /
    ``LLM_BACKEND``: when bibr manages the LLM server on the card
    (``GPU_LLM_SERVER_BACKENDS``), cards below ``CUDA_BALANCED_MIN_GB`` run
    ``aggressive``; otherwise (a cloud or remote LLM, ``--no-llm``, or None)
    only cards of ``CUDA_AGGRESSIVE_MAX_GB_WITHOUT_LOCAL_LLM`` or less do, so
    such runs keep batches of 8, a resident OCR server and the streaming back
    half.
    """
    if platform_key == "cuda" and accel_gb is not None:
        if llm_backend in GPU_LLM_SERVER_BACKENDS:
            from bibr.local.llm_models import fits_card

            if not fits_card(CUDA_BALANCED_MIN_GB, accel_gb):
                return "aggressive"
        elif accel_gb <= CUDA_AGGRESSIVE_MAX_GB_WITHOUT_LOCAL_LLM:
            return "aggressive"
    if system_ram_gb <= 8:
        return "aggressive"
    return "balanced"


def _default_memory_mode(
    settings: GlobalSettings | None = None,
    *,
    llm_backend: str | None = None,
    ocr_backend: str | None = None,
    ocr_url: str | None = None,
) -> MemoryMode:
    """Default memory mode: ``PIPELINE_MEMORY_MODE`` if set, else hardware auto-detect.

    ``llm_backend`` is the run's resolved ``--llm`` / ``LLM_BACKEND`` (``"cloud"``
    for ``--no-llm``); see ``_auto_memory_mode``. ``ocr_backend`` and ``ocr_url``
    are the run's resolved OCR route: a CUDA card nothing in the run can load
    onto (see ``_cuda_card_stays_empty``) is planned for as if it were absent,
    so a small card beside a CPU-only install does not put a text-layer run in
    the aggressive mode (3 papers a chunk, the layout model reloaded for each).

    Such a run is not asked for its card at all. ``detect_hardware`` runs
    ``nvidia-smi``, and on a laptop whose NVIDIA card is asleep that wakes the
    card, which took 1.9 s at the start of every run; ``_run_memory_mode``
    gives the same mode for a card that stays empty whatever its size.
    """
    from bibr.config import snapshot_settings

    effective = settings if settings is not None else snapshot_settings()
    configured = effective.pipeline.memory_mode
    if configured:
        return configured
    system_ram_gb = _get_system_memory_gb()
    if _cuda_card_stays_empty(ocr_backend, ocr_url, llm_backend):
        return _auto_memory_mode(None, None, system_ram_gb)
    from bibr.local.llm_models import detect_hardware

    platform_key, memory_gb = detect_hardware()
    return _run_memory_mode(
        platform_key,
        memory_gb,
        system_ram_gb,
        llm_backend=llm_backend,
        ocr_backend=ocr_backend,
        ocr_url=ocr_url,
    )


def _run_memory_mode(
    platform_key: str | None,
    accel_gb: float | None,
    system_ram_gb: float,
    *,
    llm_backend: str | None,
    ocr_backend: str | None,
    ocr_url: str | None,
) -> MemoryMode:
    """``_auto_memory_mode`` for one run: its route decides whether the card counts."""
    mode = _auto_memory_mode(platform_key, accel_gb, system_ram_gb, llm_backend=llm_backend)
    if (
        mode == "aggressive"
        and platform_key == "cuda"
        and _cuda_card_stays_empty(ocr_backend, ocr_url, llm_backend)
    ):
        return _auto_memory_mode(None, None, system_ram_gb)
    return mode


def _cuda_card_stays_empty(
    ocr_backend: str | None, ocr_url: str | None, llm_backend: str | None
) -> bool:
    """Whether nothing this run starts can load onto the machine's CUDA card.

    True only when all three hold: bibr manages no LLM server on the card, the
    OCR route starts no engine (the text-layer backend, a cloud vision backend,
    or a server behind a URL), and bibr's own models cannot leave the CPU
    because onnxruntime has no CUDA provider and torch could not use the card
    either (see ``torch_cuda_possible``). An unknown OCR route counts as one
    that uses the card.
    """
    from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS, TEXT_LAYER_BACKEND

    if llm_backend in GPU_LLM_SERVER_BACKENDS:
        return False
    if not ocr_url and ocr_backend not in {TEXT_LAYER_BACKEND, *CLOUD_VISION_OCR_BACKENDS}:
        return False
    from bibr.utils.device import torch_cuda_possible
    from bibr.utils.onnx_providers import cuda_provider_available

    return not cuda_provider_available() and not torch_cuda_possible()


def _auto_batch_size(memory_mode: str) -> int:
    """Auto-select chunk size based on memory mode.

    Returns number of files per chunk for batch processing.
    """
    if memory_mode == "aggressive":
        return 3
    elif memory_mode == "keep_all":
        return 20
    return 8  # balanced default


def _managed_gpu_fraction(
    llm_backend: str,
    ocr_backend: str,
    settings: GlobalSettings,
    *,
    dedicated_ocr_gpu: bool = False,
) -> float:
    """Share of total VRAM the classifiers must leave to the managed vLLM servers.

    The classifiers load before these servers start (before Paddle OCR in the
    streaming plan, before the LLM in the barrier plan), and a vLLM server will
    not start unless its whole share is still free. With a local vLLM LLM and
    Paddle OCR vLLM both managed, the barrier plan can run them at once (OCR
    kept resident under ``keep_all``, or a later chunk's OCR beside the LLM),
    so both shares are claimed when they fit together with bibr's ONNX reserve
    (``managed_vllm_shares_fit``). When they do not (a share the user set, or
    the default 0.85 on a card ``_resident_llm_cap`` plans no smaller cap
    for), one server stops for the other and restarts every chunk beside
    bibr's resident ONNX sessions: the larger share and that reserve are what
    the classifiers must leave free.
    """
    from bibr.ocr.registry import (
        managed_vllm_onnx_reserve_share,
        managed_vllm_shares_fit,
        paddle_vllm_gpu_memory_utilization,
        requests_managed_paddle_vllm,
    )

    llm_share = settings.llm.local_mem_fraction if llm_backend in ("local", "vllm") else 0.0
    # The automatic ``paddle`` chain lists paddle-vllm only on hardware that
    # can run it, so a small GPU keeps its room for the classifiers.
    starts_paddle_gpu = ocr_backend == "paddle-sglang" or requests_managed_paddle_vllm(
        ocr_backend, llm_backend=llm_backend
    )
    ocr_share = (
        paddle_vllm_gpu_memory_utilization(dedicated_gpu=dedicated_ocr_gpu)
        if starts_paddle_gpu
        else 0.0
    )
    if not (llm_share and ocr_share):
        return llm_share + ocr_share
    if managed_vllm_shares_fit(llm_share, ocr_share):
        return llm_share + ocr_share
    return min(1.0, max(llm_share, ocr_share) + managed_vllm_onnx_reserve_share())


def _plan_dedicated_no_llm_ocr(
    *,
    no_llm: bool,
    ocr_backend: str,
    ocr_url: str | None,
    memory_mode: str,
    llm_backend: str,
    settings: GlobalSettings,
) -> bool:
    """Grant extra VRAM headroom and seq=96 for dedicated ``--no-llm`` OCR on 32+ GB GPUs.

    When ``--no-llm`` runs with a managed Paddle GPU server (``paddle`` /
    ``paddle-vllm`` / ``paddle-sglang``) on a 32+ GB GPU, no local LLM server
    competes for VRAM. Granting 6.5 GiB (0.21 on RTX 5090) avoids the tight
    KV-cache startup margin under vLLM 0.35 / CUDA 13.5 and lets default
    concurrency scale safely from 64 to 96 without touching any colocated LLM
    VRAM invariants. Explicit user settings are always preserved.
    """
    if not no_llm or ocr_url or memory_mode == "aggressive":
        return False
    from bibr.ocr import registry

    if not registry.paddle_ocr_dedicated_gpu_eligible():
        return False
    if ocr_backend != "paddle-sglang" and not registry.requests_managed_paddle_vllm(
        ocr_backend, llm_backend=llm_backend
    ):
        return False

    target_seqs = registry.PADDLE_VLLM_DEDICATED_MAX_NUM_SEQS
    ocr_cfg = settings.ocr
    fields_set = ocr_cfg.model_fields_set
    if "paddle_vllm_max_num_seqs" not in fields_set and ocr_cfg.paddle_vllm_max_num_seqs == 64:
        ocr_cfg.paddle_vllm_max_num_seqs = target_seqs
    if (
        "paddle_sglang_max_running_requests" not in fields_set
        and ocr_cfg.paddle_sglang_max_running_requests == 64
    ):
        ocr_cfg.paddle_sglang_max_running_requests = target_seqs
    default_concurrent = 64 * ocr_cfg.local_gpus
    user_set_conc: frozenset[str] = getattr(ocr_cfg, "user_set_concurrency", frozenset())
    if (
        "max_concurrent_regions" not in user_set_conc
        and ocr_cfg.max_concurrent_regions == default_concurrent
    ):
        ocr_cfg.max_concurrent_regions = target_seqs * ocr_cfg.local_gpus

    vram_gb = registry._managed_gpu_vram_gb() or 0.0
    share = registry.paddle_vllm_gpu_memory_utilization(dedicated_gpu=True)
    effective_seqs = (
        ocr_cfg.paddle_sglang_max_running_requests
        if ocr_backend == "paddle-sglang"
        else ocr_cfg.paddle_vllm_max_num_seqs
    )
    logger.info(
        "Dedicated no-LLM OCR on %.0f GiB GPU: granting %.2f VRAM share and concurrency=%d",
        vram_gb,
        share,
        effective_seqs,
    )
    return True


def _resident_llm_cap(
    llm_backend: str,
    ocr_backend: str,
    ocr_url: str | None,
    memory_mode: str,
    settings: GlobalSettings,
) -> float | None:
    """A smaller LLM share cap that keeps both managed vLLM servers up, or None.

    A managed vLLM LLM server and a managed PaddleOCR-VL server whose shares
    do not fit together take turns: each chunk stops and restarts both, about
    a minute of every two on a 32 GB card at eight papers a chunk. When the
    user left the LLM share alone and the card has the room
    (``bibr.local.vllm_share.resident_llm_cap``), capping the LLM share lower
    lets both stay up for the run. None leaves the configured share and the
    swap as they are: another LLM or OCR runtime, an OCR URL (someone else's
    server), the aggressive memory mode (which frees everything between
    stages), a share the user set, or a card too small or too full.
    """
    if llm_backend not in ("local", "vllm") or memory_mode == "aggressive" or ocr_url:
        return None
    from bibr.local import vllm_share
    from bibr.ocr import registry

    if vllm_share.llm_share_user_set(settings):
        return None
    if not registry.requests_managed_paddle_vllm(ocr_backend, llm_backend=llm_backend):
        return None
    model = vllm_share.managed_llm_model(settings)
    return vllm_share.resident_llm_cap(
        registry.managed_gpu_memory(),
        configured=settings.llm.local_mem_fraction,
        ocr_share=registry.paddle_vllm_gpu_memory_utilization(),
        vram_gb=registry._managed_gpu_vram_gb(),
        floor_gb=vllm_share.managed_llm_floor_gb(model, settings),
        reserve_gb=vllm_share.overshoot_reserve_gb(model, settings.llm.vllm_extra_args),
    )


class LocalPipeline(Pipeline):
    """Single-machine pipeline orchestrator.

    Processes PDF/DOCX/JATS-XML/HTML/ePub files through the full bibr pipeline
    using sequential GPU model loading. Memory management is controlled by ``memory_mode``:

    - ``"aggressive"``: Load/unload each model per phase (8 GB machines)
    - ``"balanced"``: Keep layout + segmenter loaded; OCR engine stays
      resident across chunks unless a local LLM server needs the VRAM. A
      managed vLLM LLM server and a managed PaddleOCR-VL server both stay up
      when their shares fit together, under a smaller LLM cap bibr plans
      where the card has the room (``_resident_llm_cap``).
      Resident RSS includes the models' ORT CPU arenas, which keep their
      peak allocation — CPU-only layout/SaT sessions opt out of the arena,
      but the weights stay resident across files by design.
    - ``"keep_all"``: Keep everything loaded (24+ GB GPU or cloud LLM only)
    - ``None`` (default): ``PIPELINE_MEMORY_MODE`` if set, else auto-detect
      (≤8 GB of system RAM, a CUDA card below ``CUDA_BALANCED_MIN_GB`` that a
      managed local LLM server shares, or one of 8 GB or less → aggressive,
      else balanced)

    For batch processing, use ``process_chunk()`` which loads each model once
    per chunk and loops over files within each stage.
    """

    def __init__(
        self,
        memory_mode: MemoryMode | None = None,
        ocr_backend: str | bool | None = None,
        ocr_url: str | None = None,
        ocr_model: str | None = None,
        ocr_profile: str | None = None,
        device: str | None = None,
        crossref: bool | None = None,
        equations: bool = True,
        start_page: int | None = None,
        end_page: int | None = None,
        llm_backend: str | bool | None = None,
        no_llm: bool = False,
        figure_images: bool | None = None,
        include_regions: bool = False,
        include_region_meta: bool = False,
        include_diagnostics: bool = False,
        consolidate: ConsolidationMode | None = None,
        ref_seg_strategy: RefSegStrategy | None = None,
        ref_parse_strategy: RefParseStrategy | None = None,
        settings: GlobalSettings | None = None,
        mode: str | None = None,
        ocr_requested: bool | None = None,
        *,
        ocr: str | bool | None = None,
        llm: str | bool | None = None,
    ):
        from bibr.config import snapshot_settings
        from bibr.local.vllm_share import llm_share_user_set

        # Alias/platform resolution ("glm", None → OCR_BACKEND or
        # platform default) — same table as the CLI, so the library API
        # accepts everything `bibr chew --ocr` does.
        from bibr.ocr.registry import (
            CLOUD_VISION_OCR_BACKENDS,
            TEXT_LAYER_BACKEND,
            resolve_backend_name,
        )
        from bibr.pipeline.context import RunConfig
        from bibr.pipeline.enricher import CrossrefEnricher, RorEnricher
        from bibr.pipeline.plans import build_stage_plan
        from bibr.pipeline.resources import ResourceManager
        from bibr.run_mode import (
            LLM_PARSE_STRATEGIES,
            normalize_mode,
            resolve_ocr_request,
            resolve_run_mode,
        )

        settings_snapshot = snapshot_settings(settings)

        if ocr is not None:
            if ocr_backend is not None:
                raise TypeError("pass ocr or ocr_backend, not both")
            ocr_backend = ocr
        if llm is not None:
            if llm_backend is not None:
                raise TypeError("pass llm or llm_backend, not both")
            llm_backend = llm
        # A pre-resolved standard pipeline can carry a nominal cloud backend
        # for memory planning. Only a user request opts into LLM extraction.
        llm_flags = []
        if llm_backend and (llm is not None or normalize_mode(mode) != "standard"):
            llm_flags.append(f"llm={llm_backend!r}")
        if ref_parse_strategy in LLM_PARSE_STRATEGIES:
            llm_flags.append(f"refs={ref_parse_strategy!r}")
        if ref_seg_strategy == "llm":
            llm_flags.append("ref_seg='llm'")
        run_mode = resolve_run_mode(
            settings_snapshot,
            explicit=mode,
            llm_backend=llm_backend,
            llm_flags=llm_flags,
            no_llm=no_llm,
            standard_label="mode='standard'",
        )
        ocr_backend, _ = resolve_ocr_request(
            settings_snapshot,
            explicit=mode,
            ocr=ocr_backend,
            url=ocr_url,
            model=ocr_model,
            profile=ocr_profile,
            no_llm=no_llm,
            requested=ocr_requested,
            llm_requested=llm_backend is not None or bool(llm_flags),
        )
        if ocr_url:
            if ocr_backend in CLOUD_VISION_OCR_BACKENDS:
                logger.warning(
                    "ocr_url is ignored by the %s OCR backend, which calls its provider's "
                    "API; set OCR_VISION_BASE_URL to change that endpoint.",
                    ocr_backend,
                )
                # Unused, so it must not split the OCR cache key either.
                ocr_url = None
            elif ocr_backend == TEXT_LAYER_BACKEND:
                logger.warning(
                    "ocr_url is ignored by the text-layer OCR backend, which reads the PDF's "
                    "embedded text layer and runs no OCR model."
                )
                ocr_url = None
        elif ocr_backend != "paddle":
            # Keep the automatic selector for ResourceManager's fallback chain.
            ocr_backend = resolve_backend_name(ocr_backend, settings=settings_snapshot)
        llm_backend = resolve_llm_backend(
            llm_backend if isinstance(llm_backend, str) else settings_snapshot.llm.backend,
            settings=settings_snapshot,
        )
        if run_mode == "standard":
            # No managed server, so memory planning follows the cloud backend.
            llm_backend = "cloud"
        # None → PIPELINE_MEMORY_MODE, else hardware auto-detect (which looks
        # at whether a managed LLM server shares the card) — same resolution
        # ladder as the CLI, so the library API behaves identically.
        if memory_mode is None:
            memory_mode = _default_memory_mode(
                settings_snapshot,
                llm_backend="cloud" if no_llm else llm_backend,
                ocr_backend=ocr_backend,
                ocr_url=ocr_url,
            )

        # --no-llm implies no Crossref and no equation extraction, and no
        # managed local LLM server (which would never be called — forcing
        # "cloud" makes LlmServerStage a no-op regardless of LLM_BACKEND).
        # ``crossref`` is tri-state: None follows CROSSREF_ENRICH (off by
        # default), True/False force it for this pipeline.
        if no_llm:
            crossref = False
            equations = False
            llm_backend = "cloud"

        config = RunConfig(
            memory_mode=memory_mode,
            ocr_backend=ocr_backend,
            ocr_url=ocr_url,
            ocr_model=ocr_model,
            ocr_profile=ocr_profile,
            device=device,
            crossref=crossref,
            equations=equations,
            start_page=start_page,
            end_page=end_page,
            llm_backend=llm_backend,
            no_llm=no_llm,
            include_figures=figure_images,
            include_regions=include_regions,
            include_region_meta=include_region_meta,
            include_diagnostics=include_diagnostics,
            consolidate=consolidate,
            ref_seg_strategy=ref_seg_strategy,
            ref_parse_strategy=ref_parse_strategy,
            mode=run_mode,
        )
        # Read the user's choice before the plan below writes a cap onto the
        # snapshot, which would then read as one the user set.
        llm_share_fixed = llm_share_user_set(settings_snapshot)
        resident_cap = _resident_llm_cap(
            llm_backend, ocr_backend, ocr_url, memory_mode, settings_snapshot
        )
        if resident_cap is not None:
            logger.info(
                "Keeping the vLLM LLM and PaddleOCR-VL servers up together: LLM share "
                "capped at %.2f, not %.2f (set LLM_LOCAL_MEM_FRACTION to choose it)",
                resident_cap,
                settings_snapshot.llm.local_mem_fraction,
            )
            # On the snapshot, so the classifiers' claim, the server start and
            # the per-chunk OCR teardown rule all see the same share.
            settings_snapshot.llm.local_mem_fraction = resident_cap
        dedicated_ocr_gpu = _plan_dedicated_no_llm_ocr(
            no_llm=no_llm,
            ocr_backend=ocr_backend,
            ocr_url=ocr_url,
            memory_mode=memory_mode,
            llm_backend=llm_backend,
            settings=settings_snapshot,
        )
        resources = ResourceManager(
            memory_mode=memory_mode,
            ocr_backend=ocr_backend,
            ocr_url=ocr_url,
            ocr_model=ocr_model,
            ocr_profile=ocr_profile,
            device=device,
            managed_vllm_fraction=(
                settings_snapshot.llm.local_mem_fraction
                if llm_backend in ("local", "vllm")
                else 0.0
            ),
            managed_gpu_fraction=_managed_gpu_fraction(
                llm_backend,
                ocr_backend,
                settings_snapshot,
                dedicated_ocr_gpu=dedicated_ocr_gpu,
            ),
            managed_llm_share_fixed=llm_share_fixed,
            dedicated_ocr_gpu=dedicated_ocr_gpu,
            llm_backend=llm_backend,
            settings=settings_snapshot,
        )

        # refs=off produces an empty bib table — Crossref enrichment (which
        # works on references) would be a per-paper no-op; skip the enricher
        # so the enrich stage disappears rather than silently idling.
        refs_off = (
            ref_parse_strategy or settings_snapshot.REF_PARSE_STRATEGY or ""
        ).lower() == "off"

        enrichers: list[Enricher] = []
        if config.enrichment_enabled(settings_snapshot) and not refs_off:
            enrichers.append(CrossrefEnricher(settings=settings_snapshot))
            if settings_snapshot.ror.enrich:
                enrichers.append(RorEnricher(settings=settings_snapshot))

        # Cloud LLM has no OCR→LLM VRAM handoff, so each OCR window's back
        # half (parse → extract → enrich → export) streams under subsequent
        # windows' OCR instead of waiting at each stage barrier. Managed
        # local backends keep the barrier (LlmServerStage needs the OCR
        # teardown handoff); aggressive mode would thrash the segmenter.
        stream_backhalf = (
            llm_backend == "cloud"
            and memory_mode != "aggressive"
            and settings_snapshot.pipeline.stream_backhalf
        )
        stages = build_stage_plan(
            mode="local", stream_backhalf=stream_backhalf, enrichers=enrichers
        )
        super().__init__(
            stages=stages,
            resources=resources,
            config=config,
            settings=settings_snapshot,
        )

        # Back-compat attribute access for callers inspecting the pipeline.
        self.memory_mode = memory_mode
        self.ocr_backend = ocr_backend
        self.ocr_url = ocr_url
        self.ocr_model = ocr_model
        self.ocr_profile = ocr_profile
        self.device = device
        self.crossref = crossref
        self.equations = equations
        self.start_page = start_page
        self.end_page = end_page
        self.llm_backend = llm_backend
        self.no_llm = no_llm
        self.mode = run_mode

    def llm_usage_snapshot(self) -> dict[str, dict[str, int]]:
        """Cumulative LLM token usage by model, captured before pipeline teardown.

        Returns an empty dict if no LLM client was instantiated (e.g. ``--no-llm``)
        or if usage tracking is disabled (``LLM_TRACK_USAGE=false``). A standard run
        makes no call, so it builds no client to ask.
        """
        if self._config.mode == "standard":
            return {}
        client = self._resources.llm_client
        return {model: dict(counts) for model, counts in client.usage.items()}

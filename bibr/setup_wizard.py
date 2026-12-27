"""Interactive setup wizard for bibr.

Run with ``bibr setup`` after installation for the recommended easy flow, or
``bibr setup --advanced`` for the detailed provider/backend picker. Both write
``PIPELINE_MODE`` (``standard``: local models only, no LLM and no key; ``xl``:
OCR and the configured LLM), so the mode a run takes is explicit.
"""

import contextlib
import dataclasses
import importlib.metadata
import importlib.resources as resources
import importlib.util
import logging
import os
import platform as platform_lib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rich.console import Console
from rich.prompt import Confirm, Prompt

from bibr.config import DEFAULT_LLM_MODELS
from bibr.env_utils import _format_env_value, write_env_text
from bibr.env_utils import merge_env as _merge_env  # re-exported for tests
from bibr.local.cli import ui
from bibr.local.llm_models import (
    REGISTRY,
    VLLM_LLM_MIN_CARD_GB,
    cuda_llm_backend_for,
    default_variant,
    detect_hardware,
    fits_card,
    get_model,
    variants_for,
)
from bibr.presets import PresetManager
from bibr.utils.hosts import refuse_plaintext_llm_key
from bibr.utils.onnx_providers import onnxruntime_gpu_reinstall_command

if TYPE_CHECKING:
    from typing import Protocol

    from bibr.config import GlobalSettings

    class _SetupLlmServer(Protocol):
        @property
        def base_url(self) -> str: ...

        def shutdown(self) -> None: ...

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXTRAS = {
    "ml": "PyTorch for bibr's local models: runs them on an NVIDIA or Apple GPU and adds the torch-only reference splitter (the default ONNX models run without it)",
    "vllm": "Managed vLLM runtime for PaddleOCR-VL OCR and the local LLM on Linux/CUDA (Python 3.11.5-3.13)",
    "local": "In-process local OCR/LLM runtime (vllm-mlx) for Apple Silicon",
    "local-mlx": "Local OCR optimized for Apple Silicon Macs",
    "cache": "Response caching for the HTTP API (requires Redis)",
    "gpu": "GPU ONNX Runtime: runs layout, sentence splitting, reference parsing and classifiers on an NVIDIA card",
    "demo": "Interactive web demo UI",
}

#: What makes an extra a large download, for the install prompts. Only the
#: extras whose dependencies are known to be large are listed: torch (ml, and
#: vllm, which depends on it) and NVIDIA's CUDA and cuDNN wheels (gpu:
#: ``onnxruntime-gpu[cuda,cudnn]`` in pyproject.toml).
_LARGE_EXTRAS: dict[str, str] = {
    "ml": "PyTorch",
    "vllm": "vLLM and PyTorch",
    "gpu": "NVIDIA CUDA and cuDNN libraries",
}

#: The private-server plan's default OCR server URL.
_PRIVATE_OCR_URL_DEFAULT = "http://localhost:8080"

#: Where to create the key the cloud plan asks for.
_ANTHROPIC_KEY_URL = "https://platform.claude.com/settings/keys"

# Prints whether the onnxruntime that imports is the GPU build: only its binary
# registers the CUDA execution provider, with or without a GPU present.
_GPU_BUILD_PROBE = (
    "import onnxruntime; print('CUDAExecutionProvider' in onnxruntime.get_available_providers())"
)

# Models come from bibr.config.DEFAULT_LLM_MODELS, which also fills LLM_MODEL
# when LLM_PROVIDER is set by hand. Haiku 5.5 is the recommended hosted
# extraction model: on the 9 Oct harness (252 dev papers) it passes 221 against
# Qwen3.8-27B's 223, at about $0.004 a paper (docs/guides/extraction-models.md).
LLM_DEFAULTS: dict[str, dict[str, str]] = {
    "google": {"model": DEFAULT_LLM_MODELS["google"], "key_env": "GOOGLE_API_KEY"},
    "openai": {"model": DEFAULT_LLM_MODELS["openai"], "key_env": "LLM_API_KEY"},
    "anthropic": {"model": DEFAULT_LLM_MODELS["anthropic"], "key_env": "ANTHROPIC_API_KEY"},
    "groq": {"model": DEFAULT_LLM_MODELS["groq"], "key_env": "GROQ_API_KEY"},
    "ollama": {"model": DEFAULT_LLM_MODELS["ollama"], "key_env": ""},
}

# Vision model per cloud OCR backend, written as OCR_VISION_MODEL. Unset, the
# vision model is the Gemini default, which the anthropic backend cannot call.
CLOUD_OCR_MODELS: dict[str, str] = {"anthropic": LLM_DEFAULTS["anthropic"]["model"]}

WTPSPLIT_MODELS: dict[str, str] = {
    "scienceverse/bibr-sat-6l-sm-v31": "Scholarly multilingual SaT 6-layer, recommended (default)",
    "sat-6l-sm": "Upstream Segment any Text 6-layer model",
    "sat-12l-sm": "Higher quality, slower",
    "sat-3l-sm": "Faster, but 3l and lower produce more frequent text artifacts",
    "sat-1l-sm": "Fastest, but 3l and lower produce more frequent text artifacts",
}

# The first question of the easy flow. Yes writes PIPELINE_MODE=standard and finishes;
# no goes on to the XL tiers, which write PIPELINE_MODE=xl.
STANDARD_MODE_PROMPT = "Keep standard mode (local models only, no LLM and no API key)?"

# Honest first-run download note per resolved OCR backend, for the smoke-test
# step. Sizes are approximate. Cloud vision backends and external HTTP servers
# need no local download.
_OCR_BACKEND_DOWNLOAD_NOTES: dict[str, str] = {
    "paddle": "tries the local Paddle OCR candidates on first run; GLM remains a fallback",
    "paddle-vllm": "downloads the PaddleOCR-VL weights (~1.8 GB) on first run",
    "paddle-rapid-mlx": "downloads the PaddleOCR-VL weights (~1 GB quantized) on first run",
    "paddle-mlx-vlm": "downloads the PaddleOCR-VL weights (~1 GB quantized) on first run",
    "paddle-http": "uses your external Paddle OCR server — no local download, but it must "
    "already be running",
    "glm-llama": "downloads the quantized GLM-OCR weights (~1-2 GB GGUF) on first run",
    "glm-http": "uses your external GLM-OCR server — no local download, but it must "
    "already be running",
    "text-layer": "reads the PDF's own text layer — no OCR model to download",
    "gemini": "cloud vision OCR — no local model download",
    "openai": "cloud vision OCR — no local model download",
    "anthropic": "cloud vision OCR — no local model download",
}

# "OCR server unreachable" hints, per resolved backend. HTTP backends point at
# an externally-managed server the user must launch themselves (commands
# mirror the ones documented in README.md's "external OCR server" section);
# managed backends are started by bibr itself, so an unreachable managed
# server usually means a missing dependency/launcher, not a manual command.
_OCR_HTTP_LAUNCH_HINTS: dict[str, str] = {
    "glm-http": "python -m sglang.launch_server --model-path zai-org/GLM-OCR --port 8080"
    "  (or: vllm serve zai-org/GLM-OCR --port 8080 --dtype auto)",
}

# Substrings that show up in auth/API-key failures across providers'
# underlying SDK exceptions (OpenAI, Google genai, Anthropic, Groq).
_AUTH_ERROR_MARKERS = (
    "api key",
    "apikey",
    "unauthorized",
    "401",
    "invalid_api_key",
    "permission_denied",
    "authentication",
)


def _available_extras() -> dict[str, str]:
    """Return setup extras that make sense on the current platform."""
    extras = dict(EXTRAS)

    if sys.platform == "win32":
        # Native Windows uses llama.cpp for local OCR/LLM. The vLLM and
        # vllm-mlx extras are Linux/macOS only and otherwise steer users into
        # marker-only installs that cannot help the Windows path.
        extras.pop("local", None)
        extras.pop("local-mlx", None)
        extras.pop("vllm", None)
        extras["ml"] = (
            "Torch for the local models: the CRF reference segmenter and torch inference "
            "(the default ONNX models, and Windows glm-llama OCR, run without it)"
        )
    elif sys.platform == "linux":
        # ``local`` / ``local-mlx`` resolve to nothing on Linux (their only
        # member carries an Apple-Silicon marker), so offering them would
        # install nothing and hide that the runtime the plan needs is ``vllm``.
        extras.pop("local", None)
        extras.pop("local-mlx", None)
    elif sys.platform == "darwin":
        extras.pop("gpu", None)
        extras.pop("vllm", None)
        import platform as _platform

        if _platform.machine() != "arm64":
            extras.pop("local", None)
            extras.pop("local-mlx", None)
    else:
        extras.pop("gpu", None)
        extras.pop("local", None)
        extras.pop("local-mlx", None)
        extras.pop("vllm", None)

    return extras


def _ml_extra_available() -> bool:
    """Best-effort check for the heavy deps that make up the ml extra."""
    return all(
        importlib.util.find_spec(module) is not None for module in ("torch", "transformers", "cv2")
    )


def _looks_like_auth_error(exc: BaseException) -> bool:
    """Best-effort sniff of *exc* for an auth/API-key failure signature."""
    text = str(exc).lower()
    return any(marker in text for marker in _AUTH_ERROR_MARKERS)


def _caused_by_configuration_error(exc: BaseException) -> bool:
    """Whether *exc* is or wraps a :class:`ConfigurationError`.

    chew() reports a bad setting wrapped — the pipeline raises
    ``ProcessingError('Layout initialization failed: ...')`` from the
    ``ConfigurationError`` — so walk ``__cause__``/``__context__``, not just
    the top exception.
    """
    from bibr.exceptions import ConfigurationError

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ConfigurationError):
            return True
        cause = current.__cause__
        current = cause if cause is not None else current.__context__
    return False


SetupPrompt = Literal["install_extras", "cloud_api_key", "private_server_url", "smoke_test"]
SetupTier = Literal["standard", "fully_local", "mostly_local", "private_server", "cloud_fallback"]


@dataclass(frozen=True)
class RecommendedSetup:
    tier: SetupTier
    env: dict[str, str]
    extras: set[str]
    preset_name: str
    privacy_summary: str
    download_summary: str
    runtime_summary: str
    required_prompts: tuple[SetupPrompt, ...]
    #: One line printed under the plan (a llama.cpp server found but not used).
    note: str = ""
    #: The memory mode bibr picks for this plan's runs on this machine. Shown in
    #: the plan and not written to ``.env``: the mode is chosen for each run, so
    #: it follows the run's own LLM and OCR route and the memory it finds.
    memory_mode: str = "balanced"
    #: Printed when the LLM server test or the smoke test fails.
    fallback_hint: str = ""
    #: What a paper costs on this plan, where the docs give a figure.
    cost: str = ""
    #: Why this plan cannot start on this machine (what ``bibr chew``'s preflight
    #: would refuse), empty when it can; set by :func:``_plan_blocker``.
    blocked: str = ""
    #: What unblocks it: the command or URL to install the missing piece.
    unblock: str = ""


@dataclass(frozen=True)
class SetupLlamaServer:
    """The llama.cpp server easy setup found for the 10–11 GB llama.cpp pair.

    ``command`` is the server on PATH (empty when there is none), ``build`` its
    build number, and ``rejected`` why it does not qualify
    (``bibr.local.llama_cpp.cuda_llama_server_for_setup``), empty when it does.
    """

    command: tuple[str, ...] = ()
    build: int | None = None
    rejected: str = ""

    @property
    def qualifies(self) -> bool:
        return bool(self.command) and not self.rejected


def _llama_pair_card(
    platform_key: str | None, memory_gb: float | None, sys_platform_name: str
) -> bool:
    """Whether easy setup runs this card's LLM and OCR on a qualifying llama.cpp server.

    Linux and an Ampere or newer NVIDIA card whose default is otherwise the 4B's
    W4A16 build on vLLM in the aggressive memory mode: 9.75 to under 11.75 GiB
    (``VLLM_LLM_MIN_CARD_GB`` up to ``bibr.local.pipeline.CUDA_BALANCED_MIN_GB``),
    in practice an RTX 3080 10 GB. There, on an RTX 3090 cut to 10 GB beside a
    0.5 GiB desktop, the 4B GGUF Q8_0 with GLM-OCR, both on llama.cpp, ran 148
    papers an hour against W4A16's 85 on the same 48 papers, passing 40 against
    39, because W4A16 restarts two vLLM servers every chunk of 3 papers. Smaller
    and older cards get the llama.cpp pair from the size and compute-capability
    rules, and larger ones keep vLLM.
    """
    if sys_platform_name != "linux" or platform_key != "cuda" or memory_gb is None:
        return False
    from bibr.local.pipeline import CUDA_BALANCED_MIN_GB

    return (
        cuda_llm_backend_for(memory_gb) == "vllm"
        and fits_card(VLLM_LLM_MIN_CARD_GB, memory_gb)
        and not fits_card(CUDA_BALANCED_MIN_GB, memory_gb)
    )


def _probe_llama_server() -> tuple[list[str] | None, str | None]:
    """Setup's one look at PATH for the llama.cpp pair; the test suite pins it to none found."""
    from bibr.local.llama_cpp import cuda_llama_server_for_setup

    return cuda_llama_server_for_setup()


def _llama_server_for_card(
    platform_key: str | None, memory_gb: float | None, sys_platform_name: str
) -> SetupLlamaServer:
    """The llama.cpp server on PATH, probed only on a card that may get the pair."""
    if not _llama_pair_card(platform_key, memory_gb, sys_platform_name):
        return SetupLlamaServer()
    prefix, reason = _probe_llama_server()
    from bibr.local.llama_cpp import find_llama_server, probe_build_number

    if prefix:
        return SetupLlamaServer(command=tuple(prefix), build=probe_build_number(prefix))
    if reason:
        found = find_llama_server()
        return SetupLlamaServer(command=tuple(found or ("llama-server",)), rejected=reason)
    return SetupLlamaServer()


def _llama_pair_summary(server: SetupLlamaServer) -> str:
    from rich.markup import escape

    build = f"build {server.build}" if server.build is not None else "build unknown"
    return (
        "The 4B GGUF build (Q8_0) and GLM-OCR both run on the CUDA llama.cpp server at "
        f"{escape(' '.join(server.command))} ({build}), which bibr does not install. On an "
        "RTX 3090 cut to 10 GB this pair ran 148 papers an hour against 85 for the 4B W4A16 "
        "build on vLLM, with the same accuracy (40 and 39 of 48 papers); stopping the LLM "
        "for each chunk's OCR, as bibr now does here, the same pair cut to 8 GB ran 150 "
        "papers an hour over 48 papers and 141 an hour over 100. `bibr setup --advanced` "
        "sets up the W4A16 build on vLLM instead. Run plain `bibr chew`: `--llm local` "
        "picks vLLM on this card, which cannot serve the GGUF build."
    )


def _local_llm_env(
    platform_key: str,
    memory_gb: float | None,
    sys_platform_name: str,
    *,
    llama_server_ok: bool = False,
) -> dict[str, str]:
    """Choose the default managed local LLM env for easy setup."""
    backend = _default_local_llm_backend(
        platform_key, memory_gb, sys_platform_name, llama_server_ok=llama_server_ok
    )
    runtime = _BACKEND_RUNTIME.get(backend)
    # The runtime serves the same variant when LLM_LOCAL_MODEL is unset
    # (bibr.local.llm_models.default_local_model).
    picked = default_variant(platform_key, memory_gb, runtime)
    if picked is None:  # pragma: no cover - registry invariant
        raise ValueError(f"no recommended local model for {platform_key}/{backend}")
    model, variant = picked
    return {"LLM_BACKEND": backend, "LLM_LOCAL_MODEL": variant.hf_id, **model.env}


#: Registry runtime filter per managed CUDA backend. MLX variants carry no
#: runtime, so the MLX backends filter by platform alone.
_BACKEND_RUNTIME: dict[str, str] = {"vllm": "vllm", "llama-cpp": "llama-cpp"}


def _default_local_llm_backend(
    platform_key: str,
    memory_gb: float | None,
    sys_platform_name: str,
    *,
    llama_server_ok: bool = False,
) -> str:
    """The managed LLM backend setup writes for a machine.

    ``llama_server_ok``: easy setup found a qualifying CUDA llama.cpp server
    (``SetupLlamaServer``), which moves a 10–11 GB card (``_llama_pair_card``)
    to llama.cpp. The runtime's ``--llm local`` never reads PATH, so it keeps
    the W4A16 build on vLLM there.
    """
    if platform_key == "mlx":
        from bibr.local.rapid_mlx import rapid_mlx_unavailable_reason

        if rapid_mlx_unavailable_reason() is None:
            return "rapid-mlx"
        return "vllm-mlx"
    if sys_platform_name == "win32":
        return "llama-cpp"
    if llama_server_ok and _llama_pair_card(platform_key, memory_gb, sys_platform_name):
        return "llama-cpp"
    return cuda_llm_backend_for(memory_gb)


def _runtime_for_variant(variant, default_backend: str) -> str:
    return variant.runtime or default_backend


def _setup_variants_for(model, platform_key: str, memory_gb: float | None, backend: str):
    """Show fitting variants, ordered with this machine's default backend first."""
    fitting = variants_for(model, platform_key, memory_gb)
    shown = fitting or variants_for(model, platform_key, None)
    return sorted(
        shown,
        key=lambda variant: (
            _runtime_for_variant(variant, backend) != backend,
            model.variants.index(variant),
        ),
    )


def _platform_local_extra(
    sys_platform_name: str,
    machine: str,
    *,
    ocr_backend: str | None = None,
) -> set[str]:
    """Pip extras needed for the in-process local OCR/LLM runtime.

    ``glm-llama`` uses an external llama.cpp binary (not a Python extra), so
    low-VRAM / Windows paths must not pull the vLLM runtime. On Linux/CUDA the
    runtime is the ``vllm`` extra: both ``paddle-vllm`` OCR and the managed
    local LLM launch through it. The ``local`` extra resolves to nothing on
    Linux (its only member is Apple-Silicon-only vllm-mlx); selecting it here
    used to leave the first ``bibr chew`` to bootstrap vLLM through
    ``uv tool run`` in the middle of the run.
    """
    if ocr_backend == "glm-llama":
        return set()
    if sys_platform_name == "linux":
        return {"vllm"}
    if sys_platform_name == "darwin" and machine == "arm64":
        return {"local"}
    return set()


#: The oldest NVIDIA cards (compute capability) whose recommended plan installs
#: the ``gpu`` extra: Ampere, like every card the plan's defaults ran on.
_GPU_EXTRA_MIN_COMPUTE_CAPABILITY = 8.0


#: The CUDA major version the locked ``onnxruntime-gpu`` (1.26.0) is built for:
#: its ``cuda`` extra pulls the ``nvidia-*-cu12`` wheels (uv.lock), so the driver
#: must support CUDA 12.
_GPU_EXTRA_CUDA_MAJOR = 12


def _driver_cuda_version() -> tuple[int, int] | None:
    """The newest CUDA version the NVIDIA driver supports, or None when it cannot be read.

    Asks the driver itself (``cuDriverGetVersion`` in libcuda, the number torch
    reports as "found version 12040"); nothing is initialised or started.
    """
    import ctypes

    name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        library = ctypes.CDLL(name)
        version = ctypes.c_int()
        if library.cuDriverGetVersion(ctypes.byref(version)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return version.value // 1000, (version.value % 1000) // 10


def _recommends_gpu_extra(sys_platform_name: str, machine: str) -> bool:
    """Whether the recommended plan for an NVIDIA card installs the ``gpu`` extra.

    Without ``onnxruntime-gpu``, layout, SaT, NER and the classifiers run on
    the CPU beside an idle GPU (169 vs 591 papers an hour on an RTX 5090), and
    every run behind the plan's CUDA defaults had it: Linux on x86_64, Ampere
    and newer cards. Elsewhere the plan stays as it was:

    - Windows: no run with ``onnxruntime-gpu`` has been measured there.
    - Linux on Arm: none measured either, and the locked ``onnxruntime-gpu``
      (1.26.0) has no Linux Arm wheel; the ``vllm`` extra is x86_64-only too.
    - Cards older than Ampere: none measured with it, and the CUDA 13 builds
      that follow 1.26.0 carry no kernels for cards older than Turing. An
      unreadable compute capability counts as Ampere, as in the OCR and LLM
      routing (``bibr.ocr.registry.vllm_compute_capability_blocker``).
    - A driver that does not support CUDA 12, the CUDA the locked wheel is
      built for: the GPU build could not load there, so the extra would be a
      large download for nothing. A driver version ``nvidia-smi`` does not
      report counts as one that does, as an unreadable compute capability does.
    """
    if sys_platform_name != "linux" or machine != "x86_64":
        return False
    from bibr.ocr import registry

    capability = registry._nvidia_compute_capability()
    if capability is not None and capability < _GPU_EXTRA_MIN_COMPUTE_CAPABILITY:
        return False
    driver = _driver_cuda_version()
    return driver is None or driver[0] >= _GPU_EXTRA_CUDA_MAJOR


def _registry_short_label(hf_id: str) -> str | None:
    """Friendly display name for a registry model, matched by exact ``hf_id``.

    Returns the leading name of the model's registry label (before the first
    ``" — "`` blurb or ``" ("`` qualifier), e.g. ``"bibr extract 4B"``; ``None`` for
    an id not in the curated registry.
    """
    for model in REGISTRY:
        for variant in model.variants:
            if variant.hf_id == hf_id:
                return model.label.split(" — ")[0].split(" (")[0].strip()
    return None


def _local_download_summary(env: Mapping[str, str]) -> str:
    """The first-run download of a local LLM plan, with the LLM's size from the registry."""
    hf_id = env.get("LLM_LOCAL_MODEL", "")
    size = next(
        (
            variant.approx_download_gb
            for model in REGISTRY
            for variant in model.variants
            if variant.hf_id == hf_id
        ),
        None,
    )
    llm = f"the LLM (about {size:.1f} GB)" if size else "the LLM"
    return f"downloads {llm}, the OCR weights and bibr's own models on first use, once"


def _standard_mode_download_summary() -> str | None:
    """What a standard run downloads on first use, counted as ``bibr chew --dry-run`` counts it.

    The same model list and Hugging Face cache check as the dry run's Models
    section, for a standard run on a PDF with no OCR route; nothing is fetched.
    None when the cache cannot be read.
    """
    try:
        from bibr.local.cli.dry_run import (
            _download_total,
            _dry_run_model_specs,
            _dry_run_ref_strategies,
            _hf_cache_status,
        )
        from bibr.local.cli.run_config import ResolvedRunConfig
        from bibr.ocr.registry import TEXT_LAYER_BACKEND

        config = ResolvedRunConfig(
            ocr_backend=TEXT_LAYER_BACKEND,
            memory_mode="balanced",
            llm_backend="cloud",
            mode="standard",
            ocr_requested=False,
        )
        seg, parse = _dry_run_ref_strategies(config)
        specs = _dry_run_model_specs(config, seg, parse, needs_ocr=True)
        statuses = [_hf_cache_status(repo_id) for _label, repo_id in specs]
    except Exception:  # noqa: BLE001 — a preview line must never stop setup
        return None
    pending = [status for status in statuses if status.startswith("will download")]
    if pending:
        return f"downloads {_download_total(pending)} on first use, once"
    if statuses and all(
        status.startswith("cached") or status == "available locally" for status in statuses
    ):
        return "bibr's models are already downloaded"
    return None


def _plan_blocker(env: Mapping[str, str]) -> tuple[str, str] | None:
    """``(why, what unblocks it)`` when a local plan cannot start here, else None.

    Asks what ``bibr chew``'s preflight and ``bibr doctor`` ask (the managed LLM
    backend's launcher and hardware, then the OCR startup chain), so the plan
    and the first run agree. A missing llama.cpp is named once, with its
    install hint, whichever half needs it.
    """
    from bibr.local.cli.run_config import _local_llm_backend_blocker, _ocr_runtime_blocker
    from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS, TEXT_LAYER_BACKEND

    llm_backend = env.get("LLM_BACKEND") or None
    problems: list[str] = []
    if llm_backend in _MANAGED_LLM_BACKENDS:
        problem = _local_llm_backend_blocker(llm_backend)
        if problem:
            problems.append(problem)
    ocr = env.get("OCR_BACKEND") or ""
    if (
        ocr
        and not env.get("OCR_BASE_URL")
        and ocr not in {TEXT_LAYER_BACKEND, *CLOUD_VISION_OCR_BACKENDS}
        and not ocr.endswith("-http")
    ):
        problem = _ocr_runtime_blocker(ocr, llm_backend=llm_backend)
        if problem:
            problems.append(problem)
    if not problems:
        return None
    from bibr.local.llama_cpp import find_llama_server, install_hint

    if find_llama_server() is None and any("llama" in problem for problem in problems):
        hint = install_hint()
        return (
            "llama.cpp (llama-server) is not installed, and bibr does not install it",
            hint if hint.endswith(".") else f"{hint}.",
        )
    first, _, rest = problems[0].partition("\n")
    return first, rest.strip()


_MANAGED_LLM_BACKENDS = ("vllm", "vllm-mlx", "rapid-mlx", "llama-cpp")


def _start_local_llm_server(backend: str) -> "_SetupLlmServer":
    """Load only the managed backend selected for the setup check."""
    if backend == "vllm":
        from bibr.local.vllm_llm import VllmLlmServer

        return VllmLlmServer()
    if backend == "vllm-mlx":
        from bibr.local.llm import VllmMlxLlmServer

        return VllmMlxLlmServer()
    if backend == "rapid-mlx":
        from bibr.local.rapid_mlx import RapidMlxLlmServer

        return RapidMlxLlmServer()
    from bibr.local.llama_cpp import LlamaCppLlmServer

    return LlamaCppLlmServer()


@contextlib.contextmanager
def _quiet_internals() -> Iterator[None]:
    """Keep bibr's and the SDKs' log lines and Python warnings out of the wizard's screen.

    The connection test and the test extraction run the real pipeline, which
    logs (a traceback for an OCR backend that cannot start, the Instructor
    retry lines, "Reference section not found") and warns (torch about an old
    driver). The wizard prints one line of its own for each failure instead.
    """
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


def _ocr_server_answers(url: str) -> bool:
    """Whether anything answers at the OCR server *url* (``bibr doctor``'s probe)."""
    from bibr.local.cli.doctor import _probe_ocr_url

    return _probe_ocr_url(url)


def _build_recommended_setup(
    *,
    platform_key: str | None = None,
    accelerator_memory_gb: float | None = None,
    system_memory_gb: float | None = None,
    sys_platform: str | None = None,
    machine: str | None = None,
    allow_cloud: bool = False,
    llama_server: SetupLlamaServer | None = None,
    standard: bool = False,
    skip_local: bool = False,
) -> RecommendedSetup:
    """Build the easy setup recommendation without touching terminal state.

    ``standard`` asks for standard mode, which runs on any machine: local models,
    no LLM and no key. Every other plan is an XL tier (OCR + LLM) and gets only
    what the hardware allows (``local_platform``). Each plan carries its
    ``PIPELINE_MODE``, so what setup writes says explicitly what the user chose.

    ``llama_server`` is the llama.cpp server found on PATH
    (``_llama_server_for_card``). When it is not given, PATH is read only when
    the hardware is probed here too (no machine argument given); otherwise
    there is none, so a recommendation for a described machine stays pure.

    ``skip_local`` leaves the local plan out on a machine that could run it, for
    the private-server and cloud plans offered after the local one is declined.
    """
    probe_machine = (
        platform_key is None
        and accelerator_memory_gb is None
        and system_memory_gb is None
        and sys_platform is None
        and machine is None
    )
    if probe_machine:
        platform_key, accelerator_memory_gb = detect_hardware()

    sys_platform_name = sys_platform or sys.platform
    machine_name = machine or platform_lib.machine()
    if llama_server is None:
        llama_server = (
            _llama_server_for_card(platform_key, accelerator_memory_gb, sys_platform_name)
            if probe_machine
            else SetupLlamaServer()
        )
    if system_memory_gb is None:
        from bibr.local.pipeline import _get_system_memory_gb

        system_memory_gb = _get_system_memory_gb()
    from bibr.local.pipeline import _run_memory_mode

    def memory_mode_for(
        llm_backend: str | None, ocr_backend: str | None, ocr_url: str | None = None
    ) -> str:
        # The rule each run applies (bibr.local.pipeline._run_memory_mode): on a
        # CUDA card it depends on whether the LLM server bibr manages shares the
        # card, and a card nothing of the run loads onto, with what is installed
        # now, is left out (_cuda_card_stays_empty). An extra the plan only
        # offers changes nothing until it is installed.
        return _run_memory_mode(
            platform_key,
            accelerator_memory_gb,
            system_memory_gb,
            llm_backend=llm_backend,
            ocr_backend=ocr_backend,
            ocr_url=ocr_url,
        )

    base_env = {
        "PIPELINE_MODE": "standard" if standard else "xl",
        "WTPSPLIT_MODEL": "scienceverse/bibr-sat-6l-sm-v31",
        "REF_SEG_STRATEGY": "geom",
        "REF_PARSE_STRATEGY": "ner",
        "CROSSREF_CONSOLIDATE": "off",
    }

    # Only the optional XL (OCR + LLM) tiers need a card or an Apple chip.
    local_platform = (
        platform_key
        if platform_key in {"cuda", "mlx"}
        and (accelerator_memory_gb is None or accelerator_memory_gb >= 5)
        else None
    )
    if standard:
        # No OCR_BACKEND and no LLM settings: a standard run reads the PDF text layer
        # and calls no LLM. Torch (the ml extra) is not needed either; the web
        # demo is not needed to extract (the closing screen says how to add it).
        extras: set[str] = set()
        if platform_key == "cuda" and _recommends_gpu_extra(sys_platform_name, machine_name):
            extras.add("gpu")
        local = "a local model, " if local_platform else ""
        from bibr.ocr.registry import TEXT_LAYER_BACKEND

        return RecommendedSetup(
            tier="standard",
            env=base_env,
            extras=extras,
            preset_name="recommended-standard",
            privacy_summary=(
                "no LLM and no key; document contents stay on this machine unless you "
                "configure a cloud OCR route"
            ),
            download_summary="downloads bibr's local models on first use, once",
            runtime_summary=(
                "No LLM: nothing to host and no per-paper cost. bibr XL adds OCR and an LLM "
                "for scanned PDFs, complex tables and equations, and uncertain front matter."
            ),
            required_prompts=("install_extras", "smoke_test"),
            note=(
                f"Answer no to set up bibr XL instead ({local}a private server or Claude in "
                "the cloud); `bibr setup` switches later."
            ),
            # A standard run: no LLM, the text layer.
            memory_mode=memory_mode_for(None, TEXT_LAYER_BACKEND),
        )
    if local_platform and not skip_local:
        ocr_backend = "paddle"
        env = {**base_env, "OCR_BACKEND": ocr_backend}
        pair_card = _llama_pair_card(local_platform, accelerator_memory_gb, sys_platform_name)
        llama_pair = pair_card and llama_server.qualifies
        env.update(
            _local_llm_env(
                local_platform,
                accelerator_memory_gb,
                sys_platform_name,
                llama_server_ok=llama_pair,
            )
        )
        # On Linux each half has its own VRAM gate: the automatic OCR chain
        # runs paddle-vllm from 8 GB (bibr.ocr.registry), and the LLM runs on
        # vLLM only from the card size where a vLLM variant of a recommended
        # model is the default (bibr.local.llm_models). Below its gate a half
        # runs through llama.cpp, which needs llama-server on PATH — something
        # only the user can install. bibr hands GPU memory between two vLLM
        # servers and between two llama.cpp servers, but not between
        # PaddleOCR-VL on vLLM and a llama.cpp LLM, so a card that could run
        # paddle-vllm but gets its LLM on llama.cpp runs GLM-OCR on llama.cpp
        # too: the pair that finished a batch on an emulated 8 GB card.
        llm_on_llama_cpp = sys_platform_name == "linux" and env.get("LLM_BACKEND") == "llama-cpp"
        # Native Windows has no vLLM: the automatic chain is glm-llama alone
        # (bibr.ocr.registry), so OCR always runs through llama.cpp there.
        ocr_on_llama_cpp = sys_platform_name == "win32"
        if sys_platform_name == "linux" and accelerator_memory_gb is not None:
            from bibr.ocr.registry import paddle_vllm_unavailable_reason

            ocr_on_llama_cpp = (
                paddle_vllm_unavailable_reason(vram_gb=accelerator_memory_gb) is not None
            )
            if llm_on_llama_cpp and not ocr_on_llama_cpp:
                ocr_backend = "glm-llama"
                env["OCR_BACKEND"] = ocr_backend
                ocr_on_llama_cpp = True
        runtime = "Fully local runs can be slow."
        note = fallback_hint = ""
        if pair_card and llama_server.rejected:
            from rich.markup import escape

            note = (
                f"Found llama.cpp at {escape(' '.join(llama_server.command))} but not using it: "
                f"{escape(llama_server.rejected)}. The 4B W4A16 build runs on vLLM instead."
            )
        if llama_pair:
            runtime = _llama_pair_summary(llama_server)
            fallback_hint = (
                "If llama.cpp keeps failing here, `bibr setup --advanced` sets up the 4B "
                "W4A16 build on vLLM instead."
            )
        elif sys_platform_name == "win32" or ocr_on_llama_cpp or llm_on_llama_cpp:
            runtime = (
                "OCR and the LLM run on llama.cpp (llama-server), which bibr does not "
                "install. Fully local runs can be slow."
            )
        elif platform_key == "mlx" and env.get("LLM_BACKEND") == "rapid-mlx":
            runtime = (
                "local LLM inference on Apple Silicon (rapid-mlx) typically takes a few "
                "minutes per paper — slower on weaker hardware. OCR-only stages are faster."
            )
        elif platform_key == "mlx":
            runtime = (
                "local LLM inference on Apple Silicon (vllm-mlx) is slow — a full paper "
                "extraction typically takes 15-30+ minutes. This is a known limitation, "
                "not a hang; OCR-only stages are much faster."
            )
        extras = _platform_local_extra(
            sys_platform_name,
            machine_name,
            ocr_backend="glm-llama" if ocr_on_llama_cpp else ocr_backend,
        )
        if platform_key == "cuda" and _recommends_gpu_extra(sys_platform_name, machine_name):
            extras.add("gpu")
        if "vllm" in extras and sys.version_info >= (3, 14):
            runtime += (
                " The vllm extra installs nothing on Python 3.14. "
                "bibr runs vLLM through uv with a managed Python 3.13 instead."
            )
        return RecommendedSetup(
            tier="fully_local",
            env=env,
            extras=extras,
            preset_name="recommended-local",
            privacy_summary="document contents stay on this machine",
            download_summary=_local_download_summary(env),
            runtime_summary=runtime,
            required_prompts=("install_extras", "smoke_test"),
            note=note,
            fallback_hint=fallback_hint,
            memory_mode=memory_mode_for(env.get("LLM_BACKEND"), env.get("OCR_BACKEND")),
        )

    if allow_cloud:
        return RecommendedSetup(
            tier="cloud_fallback",
            env={
                **base_env,
                # One provider and one key: Claude reads the pages and extracts
                # the metadata with the recommended hosted model.
                "OCR_BACKEND": "anthropic",
                "OCR_VISION_MODEL": CLOUD_OCR_MODELS["anthropic"],
                "LLM_PROVIDER": "anthropic",
                "LLM_MODEL": LLM_DEFAULTS["anthropic"]["model"],
            },
            # The Anthropic SDK is an extra, not a core dependency.
            extras={"anthropic"},
            preset_name="recommended-cloud",
            privacy_summary="page images and extracted text are sent to Anthropic",
            download_summary=(
                "downloads bibr's local layout and reference models; OCR and the LLM run "
                "in the cloud"
            ),
            runtime_summary="Usually faster on weak local hardware than fully local processing.",
            # docs/guides/extraction-models.md; the OCR calls are billed on top.
            cost=(
                "about $0.004 a paper for the Claude Haiku 5.5 extraction, plus the page "
                "images sent for OCR"
            ),
            required_prompts=("install_extras", "cloud_api_key", "smoke_test"),
            memory_mode=memory_mode_for("cloud", "anthropic"),
        )

    return RecommendedSetup(
        tier="private_server",
        env={**base_env, "OCR_BACKEND": "glm-http"},
        extras=set(),
        preset_name="private-server",
        privacy_summary="document contents stay on your machine or your private server",
        download_summary=(
            "downloads bibr's local layout and reference models; the OCR and LLM weights "
            "live on your servers"
        ),
        runtime_summary=(
            "Needs a GLM-OCR server (vLLM or SGLang) and an OpenAI-compatible LLM server "
            "that you run."
        ),
        required_prompts=("install_extras", "private_server_url", "smoke_test"),
        # The OCR server is behind a URL the user gives next.
        memory_mode=memory_mode_for("cloud", "glm-http", _PRIVATE_OCR_URL_DEFAULT),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _redact(text: str, *secrets: str) -> str:
    """Mask each of *secrets* in *text*, then anything credential-shaped (see ``utils.redact``)."""
    from bibr.utils.redact import redact_key, scrub_secrets

    # Longest first, so a key that contains another is masked whole.
    for secret in sorted(set(secrets), key=len, reverse=True):
        text = redact_key(text, secret)
    return scrub_secrets(text)


def _secret_values(answers: Mapping[str, str]) -> list[str]:
    """Every configured secret: in the answers, the environment and the ``.env`` chain.

    A smoke-test or OCR failure can quote any of them (``?key=`` for
    ``GOOGLE_API_KEY``, an ``OCR_API_KEY``), not only the LLM provider's key.
    """
    from bibr.config import _default_env_files
    from bibr.config_introspect import iter_setting_docs
    from bibr.env_utils import read_dotenv

    names = {
        name.upper()
        for doc in iter_setting_docs()
        if doc.is_secret
        for name in (doc.env_name, *doc.aliases)
    }
    sources: list[Mapping[str, str | None]] = [answers, os.environ]
    for path in _default_env_files():
        if path.is_file():
            try:
                sources.append(read_dotenv(path))
            except (OSError, UnicodeDecodeError):
                continue
    return [
        value
        for source in sources
        for key, value in source.items()
        if value and key.upper() in names
    ]


def _setup_env_file() -> Path:
    """The ``.env`` the wizard writes: the file the settings read last, so its values win.

    ``./.env`` by default (it overrides ``~/.bibr/.env``), else the last path
    in ``BIBR_ENV_FILE``. :func:`main` refuses to run while ``.env`` loading is
    disabled; ``./.env`` only stands in then.
    """
    from bibr.config import _default_env_files

    chain = _default_env_files()
    return (chain[-1] if chain else Path(".env")).absolute()


_MEMORY_MODE_KEY = "PIPELINE_MEMORY_MODE"

# The settings that make a standard run use an OCR route instead of the PDF text layer
# (bibr.ocr.registry.ocr_route_chosen).
_OCR_ROUTE_KEYS = ("OCR_BACKEND", "OCR_MODEL", "OCR_PROFILE")


def _earlier_ocr_route_keys(env_vars: dict[str, str]) -> tuple[str, ...]:
    """The OCR route settings a merge must turn off for *env_vars* to mean what setup said.

    A standard setup that picked no OCR route promises the text layer and no cloud
    calls, but an ``OCR_BACKEND`` left by an earlier setup (the cloud plan
    writes ``anthropic``) would still choose a route.
    """
    if env_vars.get("PIPELINE_MODE") != "standard" or any(k in env_vars for k in _OCR_ROUTE_KEYS):
        return ()
    return _OCR_ROUTE_KEYS


def _with_llm_routing(env_vars: dict[str, str]) -> dict[str, str]:
    """The wizard's answers plus a value for every LLM routing setting it left unset.

    What gets written to ``.env``, and what the connection test tests. When
    the wizard configures a provider, the settings that decide where LLM
    requests go and with which key must all come from its answers. Otherwise
    a value left by an earlier setup, in the ``.env`` being merged into or in
    ``~/.bibr/.env``, stays in effect: the google, anthropic and groq adapters
    send ``LLM_API_KEY`` in place of their own key whenever it is set, the
    openai adapter sends every request to ``LLM_BASE_URL`` when it is set,
    and a managed ``LLM_BACKEND`` does not use the provider at all. The test
    would then pass on the values just typed while ``bibr chew`` used the old
    ones. So ``LLM_BACKEND`` is written as ``cloud``, and ``LLM_API_KEY`` and
    ``LLM_BASE_URL`` as blank where the answers do not set them.
    """
    provider = env_vars.get("LLM_PROVIDER")
    if not provider:
        return dict(env_vars)
    routing = {"LLM_BACKEND": "cloud"}
    if provider != "ollama":
        routing["LLM_API_KEY"] = ""
    if provider == "openai":
        routing["LLM_BASE_URL"] = ""
    return {**env_vars, **{k: v for k, v in routing.items() if k not in env_vars}}


def _connection_test_settings(env_vars: dict[str, str]) -> "GlobalSettings":
    """Settings for the LLM connection test: the current ones plus the wizard's answers.

    The provider, model, keys and endpoint come from the answers, as
    :func:`_with_llm_routing` writes them to ``.env``. Everything else
    (token caps, thinking budget, Instructor mode) comes from a snapshot of
    the current settings, which a merge into the existing ``.env`` keeps, so
    the test sends what the first ``bibr chew`` will send.
    """
    from bibr.config import snapshot_settings

    answers = _with_llm_routing(env_vars)
    settings = snapshot_settings()
    llm = settings.llm
    llm.provider = answers.get("LLM_PROVIDER", llm.provider)  # type: ignore[assignment]
    llm.model = answers.get("LLM_MODEL", llm.model)
    if "LLM_API_KEY" in answers:
        llm.api_key = answers["LLM_API_KEY"] or None
    if "LLM_BASE_URL" in answers:
        llm.base_url = answers["LLM_BASE_URL"] or None
    llm.ollama_base_url = answers.get("LLM_OLLAMA_BASE_URL") or llm.ollama_base_url
    for key_env in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"):
        if answers.get(key_env):
            setattr(settings, key_env, answers[key_env])
    if "LLM_ALLOW_INSECURE_HTTP" in answers:
        llm.allow_insecure_http = answers["LLM_ALLOW_INSECURE_HTTP"].strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    return settings


_OPENAI_FILTER_PATTERNS = (
    "embed",
    "tts",
    "whisper",
    "dall-e",
    "moderation",
    "realtime",
    "transcri",
)


def _fetch_models(
    provider: str, api_key: str, base_url: str = "", *, allow_insecure_http: bool = False
) -> list[str]:
    """Fetch available model IDs from a provider's API.

    Returns a sorted list of model ID strings, or an empty list on any error,
    including a public plain-HTTP address the key must not be sent to:
    ``base_url``, or the one the provider's SDK reads from the environment.
    """
    try:
        if provider in ("google", "anthropic", "openai"):
            refuse_plaintext_llm_key(
                base_url, api_key, allow_insecure_http=allow_insecure_http, provider=provider
            )
        if provider == "google":
            return _fetch_google_models(api_key)
        elif provider == "anthropic":
            return _fetch_anthropic_models(api_key)
        elif provider == "groq":
            return _fetch_openai_compat_models(
                api_key,
                base_url="https://api.groq.com/openai/v1",
                filter_non_chat=True,
            )
        elif provider == "ollama":
            from bibr.clients.providers.ollama import ollama_openai_base_url

            return _fetch_openai_compat_models(
                "ollama",
                base_url=ollama_openai_base_url(base_url or "http://localhost:11434"),
                filter_non_chat=False,
            )
        elif provider == "openai":
            if base_url:
                return _fetch_openai_compat_models(
                    api_key, base_url=base_url, filter_non_chat=False
                )
            return _fetch_openai_compat_models(api_key, filter_non_chat=True)
        return []
    except Exception:
        return []


def _fetch_openai_compat_models(
    api_key: str,
    base_url: str = "",
    filter_non_chat: bool = True,
) -> list[str]:
    import openai

    kwargs: dict = {"api_key": api_key, "timeout": 10.0}
    if base_url:
        kwargs["base_url"] = base_url
    client = openai.OpenAI(**kwargs)
    models = client.models.list()
    ids = [m.id for m in models]
    if filter_non_chat:
        ids = [mid for mid in ids if not any(p in mid.lower() for p in _OPENAI_FILTER_PATTERNS)]
    return sorted(ids)


def _fetch_google_models(api_key: str) -> list[str]:
    from google.genai import Client

    client = Client(api_key=api_key, http_options={"timeout": 10_000})
    ids: list[str] = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if "generateContent" in actions:
            name = model.name
            if name is None:
                continue
            if name.startswith("models/"):
                name = name[len("models/") :]
            ids.append(name)
    return sorted(ids)


def _fetch_anthropic_models(api_key: str) -> list[str]:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key, timeout=10.0)
    response = client.models.list()
    ids = [m.id for m in response.data]
    return sorted(ids)


_MANUAL_ENTRY = "Enter model name manually..."


def _select_model(models: list[str], default: str, console: Console) -> str | None:
    """Present model list for selection. Returns chosen model ID or None for manual entry."""
    if not models:
        return None

    if len(models) == 1:
        console.print(f"  [green]One model available:[/green] {models[0]}")
        return models[0]

    import questionary

    choices = [*models, _MANUAL_ENTRY]
    effective_default = default if default in models else None

    answer = questionary.select(
        "Select a model:",
        choices=choices,
        default=effective_default,
    ).ask()

    if answer is None or answer == _MANUAL_ENTRY:
        return None
    selected: str = answer
    return selected


#: The line that marks a .env as written by setup (a merge only turns off
#: what an earlier setup wrote when the file carries it).
_SETUP_HEADER = "# Generated by bibr setup"


def _write_env_fresh(path: Path, env_vars: dict[str, str]) -> None:
    """Write a new ``.env`` file with comment section headers."""
    sections: dict[str, list[str]] = {
        "Run mode": ["PIPELINE_MODE"],
        "LLM Provider": [
            "LLM_PROVIDER",
            "LLM_MODEL",
            "LLM_BACKEND",
            "LLM_LOCAL_MODEL",
            "LLM_INSTRUCTOR_MODE",
            "GOOGLE_API_KEY",
            "LLM_API_KEY",
            "ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "LLM_BASE_URL",
            "LLM_OLLAMA_BASE_URL",
            "LLM_RATE_LIMIT_RPM",
        ],
        "Models": [
            "WTPSPLIT_MODEL",
            "OCR_BACKEND",
            "OCR_VISION_MODEL",
            "OCR_BASE_URL",
            "REF_SEG_STRATEGY",
            "REF_PARSE_STRATEGY",
            "PIPELINE_MEMORY_MODE",
        ],
        "External Services": [
            "CROSSREF_API_EMAIL",
            "CROSSREF_CONSOLIDATE",
        ],
        "API (optional)": [
            "REDIS_PASSWORD",
            "REDIS_URL",
        ],
        "General": [],  # catch-all
    }

    # Map keys to their section
    key_to_section: dict[str, str] = {}
    for section, keys in sections.items():
        for k in keys:
            key_to_section[k] = section

    # Group env_vars by section
    grouped: dict[str, list[tuple[str, str]]] = {s: [] for s in sections}
    for k, v in env_vars.items():
        sec = key_to_section.get(k, "General")
        grouped[sec].append((k, v))

    lines: list[str] = [
        "# bibr environment configuration",
        _SETUP_HEADER,
        "",
    ]

    for section, pairs in grouped.items():
        if not pairs:
            continue
        lines.append(f"# --- {section} ---")
        for k, v in pairs:
            lines.append(f"{k}={_format_env_value(v)}")
        lines.append("")

    write_env_text(path, "\n".join(lines))


def _project_name(cwd: Path) -> str | None:
    """Return the current project's ``[project].name`` when a pyproject exists."""
    pyproject = cwd / "pyproject.toml"
    if not pyproject.exists():
        return None
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project")
    if not isinstance(project, dict):
        return None
    name = project.get("name")
    return name if isinstance(name, str) else None


def _runs_in_project_env(cwd: Path) -> bool:
    """Whether this interpreter is the environment of the project at *cwd*.

    ``uv add`` edits the project uv finds from *cwd*; it only lands in the
    interpreter running bibr when that interpreter IS the project
    environment (``cwd/.venv`` or ``UV_PROJECT_ENVIRONMENT``). Otherwise the
    extras must go through ``uv pip install --python sys.executable``.
    """
    candidate = os.environ.get("UV_PROJECT_ENVIRONMENT", "")
    if not candidate:
        candidate = str(cwd / ".venv")
    try:
        return Path(sys.prefix).resolve() == Path(candidate).expanduser().resolve()
    except OSError:
        return False


def _extras_spec(extras: set[str]) -> str:
    return ",".join(sorted(extras))


def _is_uv_tool_env(prefix: Path | None = None) -> bool:
    """Whether *prefix* (default ``sys.prefix``) is a ``uv tool`` environment."""
    return ((prefix or Path(sys.prefix)) / "uv-receipt.toml").is_file()


def _uv_tool_bibr_requirement(prefix: Path | None = None) -> tuple[set[str], str] | None:
    """Return ``(existing_extras, version_specifier)`` for a PyPI ``uv tool`` bibr install.

    Returns ``None`` when not running inside a ``uv tool`` environment, when
    the receipt is unreadable, when ``--with`` added extra tool requirements,
    or when bibr came from a local path/git/URL source (in which case
    ``uv pip install --python sys.executable`` avoids clobbering the custom
    tool install).
    """
    receipt_path = (prefix or Path(sys.prefix)) / "uv-receipt.toml"
    if not receipt_path.is_file():
        return None
    try:
        data = tomllib.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return None
    requirements = tool.get("requirements")
    if not isinstance(requirements, list) or len(requirements) != 1:
        return None
    entry = requirements[0]
    if not isinstance(entry, dict) or entry.get("name") != "bibr":
        return None
    if any(key in entry for key in ("directory", "path", "git", "url", "editable")):
        return None
    raw_extras = entry.get("extras") or []
    if not isinstance(raw_extras, list) or not all(isinstance(e, str) for e in raw_extras):
        return None
    raw_specifier = entry.get("specifier") or ""
    if not isinstance(raw_specifier, str):
        return None
    return set(raw_extras), raw_specifier


def _install_command_for_extras(
    extras: set[str],
    *,
    cwd: Path,
    uv_bin: str | None,
) -> tuple[list[str], str]:
    """Pick the right install command for source vs installed-package users."""
    spec = f"bibr[{_extras_spec(extras)}]"
    project_name = _project_name(cwd)

    if project_name == "bibr":
        if not uv_bin:
            raise RuntimeError(
                "uv not found on PATH. Source checkouts install bibr extras with uv sync."
            )
        # ``--inexact``: keep packages the tester installed outside these extras
        # (e.g. a full ``--extra all`` env, or a hand-installed vllm-mlx). A bare
        # ``uv sync --extra=...`` is an EXACT sync and would remove them.
        return (
            [uv_bin, "sync", "--inexact", *(f"--extra={extra}" for extra in sorted(extras))],
            "Installing extras for this bibr source checkout",
        )

    if uv_bin and (tool_req := _uv_tool_bibr_requirement()) is not None:
        existing_extras, specifier = tool_req
        merged_spec = f"bibr[{_extras_spec(existing_extras | extras)}]{specifier}"
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        return (
            [uv_bin, "tool", "install", "--python", py_ver, merged_spec],
            "Updating bibr tool with extras",
        )

    if uv_bin and project_name and _runs_in_project_env(cwd):
        return (
            [uv_bin, "add", spec],
            "Adding bibr extras to this project dependency",
        )
    if uv_bin:
        # ``--python`` pins the install to the interpreter running bibr: uv
        # otherwise picks a venv from VIRTUAL_ENV or cwd, which may belong
        # to an unrelated project (or not exist at all).
        return (
            [uv_bin, "pip", "install", "--python", sys.executable, spec],
            "Installing bibr extras into the current uv environment",
        )
    return (
        [sys.executable, "-m", "pip", "install", spec],
        "Installing bibr extras into the current Python environment",
    )


def _without_cwd_imports(cmd: list[str]) -> list[str]:
    """*cmd* with ``-P`` when it starts this interpreter on ``-m`` or ``-c``.

    Both put the working directory first on ``sys.path``, so a ``pip.py`` or
    ``onnxruntime.py`` lying in the folder ``bibr setup`` runs from (unpacked
    with a set of papers, say) would run in place of the real one. The command
    shown to the user stays the plain one.
    """
    if len(cmd) > 1 and cmd[0] == sys.executable and cmd[1] in ("-m", "-c"):
        return [cmd[0], "-P", *cmd[1:]]
    return cmd


def _command_label(cmd: list[str]) -> str:
    if len(cmd) >= 4 and cmd[1:3] == ["-m", "pip"]:
        return "python -m pip"
    executable = Path(cmd[0]).name
    return f"{executable} {cmd[1]}" if len(cmd) > 1 else executable


def _reload_settings_in_place() -> None:
    """Refresh the ``bibr.config.Settings`` singleton from the ``.env`` the
    wizard just wrote, WITHOUT changing its identity.

    Many modules on the ``chew()`` path already did ``from bibr.config import
    Settings`` at module level before this function runs (e.g.
    ``bibr.clients.llm``, ``bibr.local.ocr``) — their ``Settings`` name is
    bound to the *same object* ``bibr.config.Settings`` currently points at,
    not a copy. Rebinding ``bibr.config.Settings = GlobalSettings()`` would
    only update the module attribute; those already-imported modules would
    keep pointing at the old object and silently miss everything the wizard
    just configured. Copying every top-level section onto the *existing*
    singleton, instead, mutates the one object all of them share — exactly
    the same trick ``_test_local_server`` uses for a single field
    (``Settings.llm.local_model = model``), generalized here to every
    section since the smoke test can touch any of them.
    """
    from bibr.config import GlobalSettings, Settings

    fresh = GlobalSettings()
    target = Settings._get() if hasattr(Settings, "_get") else Settings
    for name in type(fresh).model_fields:
        setattr(target, name, getattr(fresh, name))
    object.__setattr__(target, "__pydantic_fields_set__", set(fresh.model_fields_set))


# ---------------------------------------------------------------------------
# Main wizard class
# ---------------------------------------------------------------------------


def _global_env_file() -> Path:
    """``~/.bibr/.env``: the user-wide file bibr reads first, wherever it runs (bibr.config)."""
    return Path.home() / ".bibr" / ".env"


class SetupWizard:
    def __init__(self, *, global_env: bool = False) -> None:
        self.console = Console()
        self.env_vars: dict[str, str] = {}
        self.selected_extras: set[str] = set()
        self._declined_extras: set[str] = set()
        self._extras_installed = False
        self._env_written = False
        self._save_skipped = False
        self.global_env = global_env
        self.env_path = _global_env_file() if global_env else _setup_env_file()
        self._warned_env_overrides: set[str] = set()
        self._fallback_hint = ""
        #: Each check that failed, as ``(what failed, what to do about it)``: the
        #: closing screen reports them and ``main`` exits non-zero.
        self.failed_checks: list[tuple[str, str]] = []

    def _record_failure(self, what: str, fix: str = "") -> None:
        self.failed_checks.append((what, fix))

    # ---- public -----------------------------------------------------------

    def run(self) -> None:
        self._print_intro(advanced=False)

        # Detect the hardware ONCE and hand the values to the recommendation
        # builder so nothing probes nvidia-smi / sysctl twice.
        from bibr.local.pipeline import _get_system_memory_gb

        platform_key, accel_gb = detect_hardware()
        system_gb = _get_system_memory_gb()
        self._print_detection(platform_key, accel_gb)

        # Standard mode first: it needs no key, no server and no particular hardware, so
        # every machine can finish setup with something that works. The XL tiers
        # below are the optional OCR + LLM upgrade.
        standard = _build_recommended_setup(
            platform_key=platform_key,
            accelerator_memory_gb=accel_gb,
            system_memory_gb=system_gb,
            standard=True,
        )
        self._print_recommendation(standard)
        if Confirm.ask(STANDARD_MODE_PROMPT, default=True):
            self._finish_recommended_setup(standard)
            return

        llama_server = SetupLlamaServer()
        if _llama_pair_card(platform_key, accel_gb, sys.platform):
            # Up to two 8 s probes of the server on PATH (a CUDA build can be
            # slow on its first run).
            with self.console.status("Checking the llama.cpp server on PATH …"):
                llama_server = _llama_server_for_card(platform_key, accel_gb, sys.platform)

        setup = _build_recommended_setup(
            platform_key=platform_key,
            accelerator_memory_gb=accel_gb,
            system_memory_gb=system_gb,
            llama_server=llama_server,
        )

        if setup.tier == "fully_local":
            blocker = _plan_blocker(setup.env)
            if blocker is not None:
                setup = dataclasses.replace(setup, blocked=blocker[0], unblock=blocker[1])
            self._print_recommendation(setup)
            question = (
                "Use this configuration anyway (it cannot run until that is fixed)?"
                if setup.blocked
                else "Use this configuration?"
            )
            if Confirm.ask(question, default=not setup.blocked):
                self._finish_recommended_setup(setup)
                return
            # Declining the local plan leaves the other two LLM routes to offer.
            self.console.print(
                "\nOther ways to add an LLM: a private server or Claude in the cloud."
            )
            private = _build_recommended_setup(
                platform_key=platform_key,
                accelerator_memory_gb=accel_gb,
                system_memory_gb=system_gb,
                skip_local=True,
            )
        else:
            # Local OCR/LLM models are not viable here, so an LLM needs a server.
            self.console.print(
                "\nLocal OCR and LLM models aren't a good fit for this machine's hardware."
            )
            private = setup
        if Confirm.ask("Do you have a private OCR/LLM server bibr can use?", default=False):
            self._print_recommendation(private)
            self._finish_recommended_setup(private)
            return

        # No local, no private server: the only remaining LLM path is the cloud.
        self.console.print(
            "\nWithout a local or private server, bibr can process papers with Claude "
            "Haiku 5.5 in the cloud. This sends document-derived content (page images and "
            "extracted text) to Anthropic."
        )
        if not Confirm.ask("Send document-derived content to Anthropic Claude?", default=False):
            self._handle_decline(standard)
            return

        cloud_setup = _build_recommended_setup(
            platform_key=platform_key,
            accelerator_memory_gb=accel_gb,
            system_memory_gb=system_gb,
            allow_cloud=True,
            skip_local=True,
        )
        self._print_recommendation(cloud_setup)
        self._finish_recommended_setup(cloud_setup)

    def _print_detection(self, platform_key: str | None, accel_gb: float | None) -> None:
        if platform_key == "mlx":
            mem = f"{accel_gb:.0f} GB unified memory" if accel_gb is not None else "unified memory"
            line = f"Detected: Apple Silicon, {mem}"
        elif platform_key == "cuda":
            mem = f"{accel_gb:.0f} GB VRAM" if accel_gb is not None else "VRAM"
            line = f"Detected: NVIDIA GPU, {mem}"
        else:
            line = "Detected: no NVIDIA GPU or Apple Silicon — the local models run on the CPU."
        self.console.print(f"[dim]{line}[/dim]")

    def _handle_decline(self, standard: RecommendedSetup) -> None:
        """No XL route was chosen: hand off to --advanced, or settle on standard mode.

        ``standard`` is the standard-mode plan the first question offered. Standard mode
        needs no LLM, so declining every XL route leaves it to set up instead of an empty
        configuration; only a user who declines that too leaves nothing saved.
        """
        if Confirm.ask("Switch to the advanced wizard for exact control now?", default=True):
            self.run_advanced(handoff=True)
            return
        self.console.print("\nNo XL route chosen. Standard mode needs none.")
        if Confirm.ask("Set up standard mode instead?", default=True):
            self._finish_recommended_setup(standard)
            return
        self.console.print(
            "[dim]Nothing was saved. bibr still runs in standard mode with no setup; run "
            "[cyan]bibr setup[/cyan] or [cyan]bibr setup --advanced[/cyan] when you're "
            "ready.[/dim]"
        )

    def _finish_recommended_setup(self, setup: RecommendedSetup) -> None:
        """Collect prompts, persist config, install, validate — in that order.

        Config is written to ``.env`` BEFORE the extras install so a failing
        install never discards the URLs/keys the user just typed.
        """
        self.env_vars.update(setup.env)
        self.selected_extras.update(setup.extras)
        self._fallback_hint = setup.fallback_hint

        self._collect_required_prompts(setup)
        self._step_write_env(save_preset_name=setup.preset_name, header="Save configuration")
        if setup.blocked:
            self._record_failure(f"This plan cannot start here: {setup.blocked}", setup.unblock)
        self._offer_extras_install()
        self._run_validation(setup)
        if "smoke_test" in setup.required_prompts:
            self._step_smoke_test(header="Test extraction", confirm_default=not setup.blocked)
        self._print_done()

    def _collect_required_prompts(self, setup: RecommendedSetup) -> None:
        """Gather the credentials/URLs a tier needs, without installing anything."""
        if "private_server_url" in setup.required_prompts:
            from rich.markup import escape

            self.console.print(
                "[dim]bibr needs two servers you run: a GLM-OCR server that reads page "
                "images, for example\n  "
                f"{escape(_OCR_HTTP_LAUNCH_HINTS['glm-http'])}\nand an OpenAI-compatible "
                "LLM server (vLLM, SGLang and Ollama serve one).[/dim]"
            )
            self.env_vars["OCR_BASE_URL"] = Prompt.ask(
                "GLM-OCR server URL",
                default=_PRIVATE_OCR_URL_DEFAULT,
            )
            llm_url = Prompt.ask(
                "LLM server URL (OpenAI-compatible API)",
                default="http://localhost:8000/v1",
            )
            self.env_vars["LLM_PROVIDER"] = "openai"
            self.env_vars["LLM_BASE_URL"] = llm_url
            self.env_vars["LLM_API_KEY"] = Prompt.ask(
                "LLM server API key (Enter keeps the placeholder 'local', for a server "
                "that needs none)",
                password=True,
                default="local",
            )
            self.env_vars["LLM_MODEL"] = Prompt.ask(
                "Model name the LLM server serves (bibr's fine-tuned 4B by default)",
                default="scienceverse/bibr-extract-qwen35-4b",
            )

        if "cloud_api_key" in setup.required_prompts:
            self.env_vars["ANTHROPIC_API_KEY"] = self._ask_api_key(
                "Anthropic API key", where=f"Create one at {_ANTHROPIC_KEY_URL}"
            )

    def _ask_api_key(self, label: str, *, where: str = "") -> str:
        """Ask for an API key until one is given: an empty key only fails the first run."""
        quit_hint = "Press Ctrl+C to quit without saving."
        while True:
            key = Prompt.ask(label, password=True, default="", show_default=False).strip()
            if key:
                return key
            ui.warn(
                self.console,
                "This route needs an API key; an empty one would fail every run.",
                hint=f"{where}. {quit_hint}" if where else quit_hint,
            )

    def _install_command_text(self, extras: set[str]) -> str | None:
        """The install command for *extras* in this environment, as one shell line."""
        try:
            cmd, _label = _install_command_for_extras(
                extras, cwd=Path.cwd(), uv_bin=shutil.which("uv")
            )
        except RuntimeError:
            return None
        return shlex.join(cmd)

    def _offer_extras_install(self) -> None:
        if not self.selected_extras:
            return
        from rich.markup import escape

        names = ", ".join(sorted(self.selected_extras))
        command = self._install_command_text(self.selected_extras)
        large = [_LARGE_EXTRAS[n] for n in sorted(self.selected_extras) if n in _LARGE_EXTRAS]
        self.console.print(f"\nRecommended extras: [cyan]{escape(names)}[/cyan]")
        if command:
            self.console.print(f"[dim]Installs with:[/dim] [cyan]{escape(command)}[/cyan]")
        if large:
            self.console.print(f"[dim]A large download ({escape(', '.join(large))}).[/dim]")
        if not Confirm.ask(f"Install the recommended extras ({names}) now?", default=not large):
            later = f": [cyan]{escape(command)}[/cyan]" if command else "."
            self.console.print(f"[dim]Skipped. Install them later with[/dim]{later}")
            return
        self._install_selected_extras("Recommended setup", config_saved=True)

    def _run_validation(self, setup: RecommendedSetup) -> None:
        """Offer the tier-appropriate connectivity check after config is saved."""
        backend = self.env_vars.get("LLM_BACKEND")
        if backend in _MANAGED_LLM_BACKENDS:
            if setup.blocked:
                self.console.print(
                    "[dim]Skipped the local server test: the server cannot start until "
                    "the plan's blocker is fixed.[/dim]"
                )
                return
            self._offer_local_server_test()
        elif setup.tier in ("cloud_fallback", "private_server"):
            # The private-server URL, key and model were just collected; a
            # wrong one otherwise passes setup silently and fails the first chew.
            self._offer_llm_connection_test()
            if setup.tier == "private_server":
                self._check_ocr_server()

    def _check_ocr_server(self) -> None:
        """Say whether anything answers at the OCR server URL: a GET, no document sent."""
        from rich.markup import escape

        url = self.env_vars.get("OCR_BASE_URL", "")
        if not url:
            return
        with self.console.status(f"Checking the OCR server at {escape(url)} …"):
            answers = _ocr_server_answers(url)
        if answers:
            ui.ok(self.console, f"OCR server answers at {escape(url)}")
            return
        launch = _OCR_HTTP_LAUNCH_HINTS.get(self.env_vars.get("OCR_BACKEND", ""), "")
        fix = f"Start it, for example: {launch}" if launch else "Start it, then run bibr doctor"
        ui.fail(self.console, f"No OCR server answers at {escape(url)}", hint=escape(fix))
        self._record_failure(f"No OCR server answers at {url}", fix)

    def run_advanced(self, *, handoff: bool = False) -> None:
        if handoff:
            # The easy flow's banner and intro are already on the screen.
            self.console.print("\n[bold]Advanced setup[/bold]")
        else:
            self._print_intro(advanced=True)

        self._step_llm_provider()
        self._step_test_connection()
        self._step_extras()
        self._step_external_services()
        self._step_memory_mode()
        self._step_write_env()
        self._step_smoke_test()

        self._print_done()

    # ---- steps ------------------------------------------------------------

    def _print_intro(self, advanced: bool = False) -> None:
        subtitle = (
            "full control over providers, backends, and your .env file."
            if advanced
            else "recommended, private-first setup — exact control lives in --advanced."
        )
        ui.brand_header(self.console, "bibr setup", subtitle=subtitle)
        self.console.print("[dim]press Ctrl+C at any time to quit without saving.[/dim]")
        self.console.print(
            "[yellow]bibr is experimental, and some papers or machines may need "
            "a little tuning.[/yellow]"
        )
        self.console.print()

    # Lowercase, human tier names for the plan preview (cloud_fallback -> "cloud").
    _TIER_LABELS = {
        "standard": "standard mode",
        "fully_local": "XL (fully local)",
        "mostly_local": "XL (mostly local)",
        "private_server": "XL (private server)",
        "cloud_fallback": "XL (cloud)",
    }

    def _print_recommendation(self, setup: RecommendedSetup) -> None:
        """Print the tier header plus a concrete, itemised plan preview.

        Rows are derived from ``setup.env`` (+ the model registry) so the user
        confirms an explicit plan rather than an opaque label. Two aligned
        columns: a value that wraps keeps to its column, so the labels stay
        readable at 80 columns.
        """
        from rich.padding import Padding
        from rich.table import Table

        tier_label = self._TIER_LABELS.get(setup.tier, setup.tier.replace("_", " "))
        self.console.print(f"\n[bold]Recommended for this machine:[/bold] {tier_label}")
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", no_wrap=True)
        grid.add_column()
        for label, value in self._plan_rows(setup):
            grid.add_row(label, value)
        self.console.print(Padding(grid, (0, 0, 0, 2)))
        if setup.note:
            self.console.print(f"[dim]{setup.note}[/dim]")

    def _plan_rows(self, setup: RecommendedSetup) -> list[tuple[str, str]]:
        from rich.markup import escape

        rows = [
            ("OCR", self._plan_ocr_value(setup)),
            ("LLM", self._plan_llm_value(setup)),
        ]
        if setup.extras:
            rows.append(("Extras", self._plan_extras_value(setup)))
        rows += [
            ("Memory", self._plan_memory_value(setup)),
            ("Privacy", setup.privacy_summary),
            ("First run", self._plan_download_value(setup)),
        ]
        if setup.cost:
            rows.append(("Cost", setup.cost))
        rows.append(("Notes", setup.runtime_summary))
        if setup.blocked:
            status = f"[red]blocked[/red] — {escape(setup.blocked)}"
            if setup.unblock:
                status += f"\n{escape(setup.unblock)}"
            rows.append(("Status", status))
        return rows

    def _plan_extras_value(self, setup: RecommendedSetup) -> str:
        names = ", ".join(sorted(setup.extras))
        large = any(name in _LARGE_EXTRAS for name in setup.extras)
        size = " (a large download)" if large else ""
        return f"{names}: offered after saving{size}, not installed yet"

    def _plan_download_value(self, setup: RecommendedSetup) -> str:
        if setup.tier == "standard":
            return _standard_mode_download_summary() or setup.download_summary
        return setup.download_summary

    def _plan_ocr_value(self, setup: RecommendedSetup) -> str:
        backend = setup.env.get("OCR_BACKEND", "")
        if setup.tier == "standard":
            return (
                "none — reads the PDF's text layer; scanned PDFs need an OCR route "
                "(bibr doctor lists them)"
            )
        if setup.tier == "private_server":
            return f"your GLM-OCR server ({backend})"
        if setup.tier == "cloud_fallback":
            model = setup.env.get("OCR_VISION_MODEL", "")
            return f"{backend} / {model} (vision, cloud)"
        if backend == "paddle":
            return self._automatic_ocr_value(setup)
        if backend == "glm-llama":
            return "glm-llama (GLM-OCR via llama.cpp, local)"
        return f"{backend} (local OCR)"

    def _automatic_ocr_value(self, setup: RecommendedSetup) -> str:
        """The automatic chain, named by the route it starts on this machine."""
        from bibr.config import Settings
        from bibr.ocr.registry import resolve_backend_candidates

        labels = {
            "paddle-vllm": "PaddleOCR-VL on vLLM",
            "glm-llama": "GLM-OCR via llama.cpp",
            "paddle-rapid-mlx": "PaddleOCR-VL on Rapid-MLX",
            "paddle-mlx-vlm": "PaddleOCR-VL on MLX-VLM",
            "glm-rapid-mlx": "GLM-OCR on Rapid-MLX",
        }
        try:
            candidates = resolve_backend_candidates(
                "paddle", Settings, llm_backend=setup.env.get("LLM_BACKEND")
            )
        except Exception:  # noqa: BLE001 — the preview falls back to the chain's name
            return "paddle (automatic local chain)"
        names = [labels.get(c.backend, c.backend) for c in candidates]
        if len(names) == 1:
            return f"{names[0]}, local (paddle, the automatic chain)"
        return f"{names[0]}, local; falls back to {', '.join(names[1:])}"

    def _plan_llm_value(self, setup: RecommendedSetup) -> str:
        if setup.tier == "standard":
            return "none (standard mode makes no LLM call)"
        if setup.tier == "private_server":
            return "your OpenAI-compatible LLM server"
        if setup.tier == "cloud_fallback":
            provider = setup.env.get("LLM_PROVIDER", "")
            model = setup.env.get("LLM_MODEL", "")
            return f"{provider} / {model} (cloud)"
        backend = setup.env.get("LLM_BACKEND", "")
        hf_id = setup.env.get("LLM_LOCAL_MODEL", "")
        name = _registry_short_label(hf_id) or "local model"
        return f"{name} — {hf_id} via {backend}, local"

    def _plan_memory_value(self, setup: RecommendedSetup) -> str:
        if setup.memory_mode == "aggressive":
            return "aggressive — models load one at a time to fit limited memory"
        return setup.memory_mode

    def _demo_available(self) -> bool:
        """Whether ``bibr demo`` can run: demo extra actually installed this run
        (selecting it and then declining the install doesn't count), or gradio
        already importable."""
        if "demo" in self.selected_extras and self._extras_installed:
            return True
        return importlib.util.find_spec("gradio") is not None

    def _scope_line(self) -> str:
        """Where the saved file applies: what bibr reads, and from which folder."""
        from rich.markup import escape

        from bibr.config import ENV_FILE_OVERRIDE_VAR

        if os.environ.get(ENV_FILE_OVERRIDE_VAR):
            return f"bibr reads it while {ENV_FILE_OVERRIDE_VAR} names it."
        if self.global_env:
            return (
                "bibr reads it wherever you run it; a ./.env in the folder you run bibr "
                "from overrides the settings it also sets."
            )
        folder = escape(str(self.env_path.parent))
        return (
            f"It applies when you run bibr from {folder}. "
            "[cyan]bibr setup --global[/cyan] saves to ~/.bibr/.env for every folder instead."
        )

    def _local_env_overrides(self) -> list[str]:
        """With --global: the saved settings this folder's ./.env sets to other values."""
        local = Path(".env").absolute()
        if not self.global_env or not local.is_file() or local == self.env_path.absolute():
            return []
        from bibr.env_utils import parse_env

        try:
            here = parse_env(local)
        except (OSError, UnicodeDecodeError):
            return []
        saved = _with_llm_routing(self.env_vars)
        return sorted(key for key, value in saved.items() if key in here and here[key] != value)

    def _print_done(self) -> None:
        from rich.markup import escape

        if self._env_written and (overridden := self._local_env_overrides()):
            self._record_failure(
                f"{Path('.env').absolute()} sets {', '.join(overridden)} differently, and "
                "it wins when bibr runs from this folder",
                "Remove them from that file, or run bibr setup here without --global",
            )
        self.console.print()
        mode = self.env_vars.get("PIPELINE_MODE")
        mode_text = f" ({mode} mode)" if mode in ("standard", "xl") else ""
        path = escape(str(self.env_path))
        if self._env_written:
            saved = f"Saved to {path}{mode_text}."
        elif self._save_skipped:
            saved = f"{path} was left unchanged."
        else:
            saved = "Nothing was saved."
        failed = len(self.failed_checks)
        if failed:
            noun = "check" if failed == 1 else "checks"
            head = "Setup saved, but" if self._env_written else "Setup finished, but"
            ui.warn(self.console, f"[bold]{head} {failed} {noun} failed.[/bold] {saved}")
        else:
            ui.ok(self.console, f"[bold]Setup complete.[/bold] {saved}")
        if self._env_written:
            from rich.padding import Padding
            from rich.text import Text

            scope = Text.from_markup(self._scope_line(), style="dim")
            self.console.print(Padding(scope, (0, 0, 0, 4)))
        for what, fix in self.failed_checks:
            ui.fail(self.console, escape(what), hint=escape(fix))

        rows: list[tuple[str, str]] = []
        if failed:
            rows.append(("bibr doctor", "check what failed above"))
        rows.append(("bibr chew paper.pdf -o result.json", "extract a paper to a JSON file"))
        rows.append(("bibr chew --sample -o sample.json", "try the sample paper bibr ships"))
        if not failed:
            rows.append(("bibr doctor", "check this setup"))
        if self._demo_available():
            rows.append(("bibr demo", "open the web demo"))
        width = max(len(command) for command, _ in rows)
        lines = ["\n[dim]Next:[/dim]"]
        lines += [f"  [cyan]{command:<{width}}[/cyan]  — {what}" for command, what in rows]
        if not self._demo_available():
            command = self._install_command_text({"demo"})
            how = f" [cyan]{escape(command)}[/cyan]" if command else " the demo extra"
            lines.append(f"  [dim]bibr demo, the web demo, needs the demo extra:[/dim]{how}")
        if shutil.which("bibr") is None:
            if _is_uv_tool_env():
                lines.append(
                    "  [dim]bibr is not on PATH yet — run[/dim] [cyan]uv tool update-shell[/cyan]"
                    " [dim]and open a new terminal.[/dim]"
                )
            elif shutil.which("uv") and _project_name(Path.cwd()) != "bibr":
                lines.append(
                    "  [dim]bibr is not on PATH here: prefix commands with[/dim]"
                    " [cyan]uv run[/cyan][dim], or install globally with[/dim]"
                    " [cyan]uv tool install --python 3.13 bibr[/cyan][dim].[/dim]"
                )
        self.console.print("\n".join(lines))

    def _step_extras(self) -> None:
        ui.step(self.console, 3, 6, "Optional extras")
        self.console.print("These add functionality — skip any you don't need.\n")

        for key, desc in _available_extras().items():
            large = (
                f" [dim](a large download: {_LARGE_EXTRAS[key]})[/dim]"
                if key in _LARGE_EXTRAS
                else ""
            )
            if Confirm.ask(f"  [cyan]{key}[/cyan] — {desc}{large}", default=False):
                self.selected_extras.add(key)
            else:
                # Remember the decline: step 4 must not install it anyway.
                self._declined_extras.add(key)

        if self.selected_extras:
            self._install_selected_extras()
        else:
            self.console.print("[dim]No extras selected.[/dim]")

    def _ensure_sdk_extra(self, extra: str | None, reason: str) -> None:
        """Install the extra carrying a cloud provider's SDK when it is missing.

        The Google and Anthropic SDKs are extras (``bibr.clients.sdk_extras``):
        choosing that provider installs its extra, as choosing a local GPU route
        installs ``ml``. Nothing happens when the SDK is already importable.
        """
        from bibr.clients.sdk_extras import missing_packages

        if extra is None or not missing_packages(extra):
            return
        self.selected_extras.add(extra)
        self._install_selected_extras(reason)
        # The same process lists the provider's models next: let it see the
        # packages the install just wrote.
        importlib.invalidate_caches()

    def _install_selected_extras(self, reason: str = "", *, config_saved: bool = False) -> None:
        if not self.selected_extras:
            return

        names = ", ".join(sorted(self.selected_extras))
        if reason:
            self.console.print(f"\n[dim]{reason}.[/dim]")
        self.console.print(f"\nInstalling extras: [cyan]{names}[/cyan]")
        uv_bin = shutil.which("uv")
        try:
            cmd, install_label = _install_command_for_extras(
                self.selected_extras,
                cwd=Path.cwd(),
                uv_bin=uv_bin,
            )
        except RuntimeError as exc:
            self.console.print(
                f"[red]{exc}[/red]\n"
                "  Install uv from: [link=https://docs.astral.sh/uv/]"
                "https://docs.astral.sh/uv/[/link]"
            )
            if config_saved:
                self.console.print(
                    "[dim]Your configuration was already saved to .env — rerun the "
                    "install manually once uv is available.[/dim]"
                )
            raise SystemExit(1) from None
        cmd_label = _command_label(cmd)
        from rich.markup import escape

        self.console.print(f"[dim]{install_label}:[/dim] [cyan]{escape(shlex.join(cmd))}[/cyan]")
        with self.console.status(f"Running {cmd_label} …"):
            result = subprocess.run(  # noqa: S603
                _without_cwd_imports(cmd),
                capture_output=True,
                text=True,
            )
        if result.returncode == 0:
            self._extras_installed = True
            ui.ok(self.console, "Extras installed")
        else:
            detail = result.stderr.strip() or result.stdout.strip() or f"{cmd_label} failed"
            from rich.markup import escape

            self.console.print(f"[red]{cmd_label} failed:[/red]\n  [dim]{escape(detail)}[/dim]")
            if config_saved:
                self.console.print(
                    "[dim]Your configuration was already saved to .env before this "
                    "install — rerun the install manually, then `bibr doctor`.[/dim]"
                )
            raise SystemExit(result.returncode)

        if "gpu" in self.selected_extras:
            self._reinstall_onnxruntime_gpu(uv_bin)

    def _reinstall_onnxruntime_gpu(self, uv_bin: str | None) -> None:
        """Make the GPU build of onnxruntime the one that loads.

        The core ``onnxruntime`` dependency and the ``gpu`` extra's
        ``onnxruntime-gpu`` write the same ``onnxruntime/`` directory. The
        extras install just wrote both wheels at once, and which one's files
        landed last is a race. Reinstalling the ``onnxruntime-gpu`` version that
        install chose rewrites every shared file from the GPU wheel.
        ``onnxruntime`` stays installed: ``uv run`` reinstalls a missing one,
        and its files would replace the GPU build's.
        """
        from rich.markup import escape

        importlib.invalidate_caches()  # the install above ran in another process
        try:
            version = importlib.metadata.version("onnxruntime-gpu")
        except importlib.metadata.PackageNotFoundError:
            ui.warn(
                self.console,
                "onnxruntime-gpu is not installed, so ONNX models will run on CPU",
            )
            return
        cmd = onnxruntime_gpu_reinstall_command(version, uv=uv_bin)
        with self.console.status(f"Reinstalling onnxruntime-gpu {version} over the CPU build …"):
            result = subprocess.run(  # noqa: S603
                _without_cwd_imports(cmd),
                capture_output=True,
                text=True,
            )
            # A fresh interpreter: this one may hold a build it imported earlier.
            probe = (
                subprocess.run(  # noqa: S603
                    [sys.executable, "-P", "-c", _GPU_BUILD_PROBE],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0
                else None
            )
        if probe is not None and probe.stdout.strip() == "True":
            ui.ok(self.console, f"onnxruntime-gpu {version} is the onnxruntime build that loads")
            return
        if probe is None:
            reason = (
                result.stderr.strip() or result.stdout.strip() or f"exit status {result.returncode}"
            )
        else:
            lines = probe.stderr.strip().splitlines()
            reason = lines[-1] if lines else "The CPU build still loads."
        ui.warn(
            self.console,
            f"onnxruntime-gpu {version} is not the onnxruntime build that loads, "
            "so ONNX models will run on CPU",
            hint=escape(f"{reason}\nRun: {shlex.join(cmd)}"),
        )

    def _step_llm_provider(self) -> None:
        ui.step(self.console, 1, 6, "LLM provider")
        self.console.print(
            "[dim]none: standard mode, local models only, no LLM and no key (the default).\n"
            "tip: bibr's extraction tasks don't need a frontier model. hosted, the\n"
            "recommended claude-haiku-5-5 is within a point of Qwen3.8-27B on bibr's\n"
            "dev set, at about $0.004 a paper. self-hosting? choose local for bibr's\n"
            "fine-tuned 4B or 2B model.[/dim]"
        )
        provider = Prompt.ask(
            "Provider",
            choices=["none", "google", "openai", "anthropic", "groq", "ollama", "local"],
            default="none",
        )
        # The mode is written whichever way this goes: a later key, or one left in
        # .env by an earlier setup, must not decide it.
        if provider == "none":
            self.env_vars["PIPELINE_MODE"] = "standard"
            return
        self.env_vars["PIPELINE_MODE"] = "xl"
        if provider == "local":
            self._step_llm_local()
            return
        self.env_vars["LLM_PROVIDER"] = provider
        defaults = LLM_DEFAULTS[provider]
        from bibr.clients.sdk_extras import llm_provider_extra

        # Before the model listing, which goes through the provider's SDK.
        self._ensure_sdk_extra(
            llm_provider_extra(provider), f"LLM_PROVIDER={provider} needs its provider SDK"
        )

        # --- Collect credentials first (needed for model listing) ---
        api_key = ""
        base_url = ""

        if provider in ("google", "openai", "anthropic", "groq"):
            where = f"Create one at {_ANTHROPIC_KEY_URL}" if provider == "anthropic" else ""
            api_key = self._ask_api_key(f"API key for {provider}", where=where)
            self.env_vars[defaults["key_env"]] = api_key

        if provider == "openai":
            base_url = self._ask_llm_base_url(api_key)
            if base_url:
                self.env_vars["LLM_BASE_URL"] = base_url

        if provider == "ollama":
            base_url = Prompt.ask("Ollama base URL", default="http://localhost:11434")
            self.env_vars["LLM_OLLAMA_BASE_URL"] = base_url
            self.env_vars["LLM_RATE_LIMIT_RPM"] = "10"

        # --- Fetch and select model ---
        model = None
        with self.console.status("Fetching available models …"):
            models = _fetch_models(
                provider,
                api_key,
                base_url,
                allow_insecure_http=self._allows_insecure_llm_http(),
            )

        if models:
            model = _select_model(models, defaults["model"], self.console)

        if model is None:
            if not models:
                self.console.print(
                    "[yellow]Couldn't fetch available models — you can type one manually.[/yellow]"
                )
            model = Prompt.ask("Model name", default=defaults["model"])

        self.env_vars["LLM_MODEL"] = model

    def _allows_insecure_llm_http(self) -> bool:
        value = self.env_vars.get("LLM_ALLOW_INSECURE_HTTP") or os.environ.get(
            "LLM_ALLOW_INSECURE_HTTP", ""
        )
        return value.strip().lower() in ("1", "true", "yes", "on")

    def _ask_llm_base_url(self, api_key: str) -> str:
        """Ask for ``LLM_BASE_URL`` before the key is first sent to it.

        Listing models and the connection test both send the key, so a public
        ``http://`` URL (or, on a blank answer, one in ``OPENAI_BASE_URL``) is
        refused here, as the pipeline would refuse it, unless the user opts in;
        the opt-in is saved as ``LLM_ALLOW_INSECURE_HTTP``.
        """
        while True:
            base_url = Prompt.ask("Custom base URL (leave blank for OpenAI default)", default="")
            try:
                refuse_plaintext_llm_key(
                    base_url,
                    api_key,
                    allow_insecure_http=self._allows_insecure_llm_http(),
                    provider="openai",
                )
            except ValueError as exc:
                from rich.markup import escape

                ui.error(self.console, escape(str(exc)))
                if Confirm.ask("Send the key over plain HTTP anyway?", default=False):
                    self.env_vars["LLM_ALLOW_INSECURE_HTTP"] = "true"
                    return base_url
                continue
            return base_url

    def _step_llm_local(self) -> None:
        """Managed local LLM: pick a curated model/quant for this machine."""
        platform_key, memory_gb = detect_hardware()
        if platform_key is None:
            self.console.print(
                "[yellow]No NVIDIA GPU or Apple Silicon detected — a local LLM "
                "may be slow or unsupported. Showing all options.[/yellow]"
            )
            platform_key = "cuda"
        elif memory_gb:
            kind = "VRAM" if platform_key == "cuda" else "unified memory"
            self.console.print(f"[dim]Detected {platform_key}: {memory_gb:.0f} GB {kind}[/dim]")

        backend = _default_local_llm_backend(platform_key, memory_gb, sys.platform)
        if backend == "vllm-mlx":
            self.console.print(
                "[yellow]Note: local LLM inference on Apple Silicon (vllm-mlx) is slow — "
                "single-digit tokens/sec is typical, and a full paper extraction can take "
                "15-30+ minutes even with the validated 0.4.x BatchedEngine path. "
                "This is a known limitation, not a hang. For throughput, use an external "
                "hosted model or a cloud API and keep OCR local.[/yellow]"
            )

        # Models with at least one variant for this platform, plus escape hatch.
        keys = [m.key for m in REGISTRY if _setup_variants_for(m, platform_key, None, backend)]
        self.console.print("\n[dim]Available models:[/dim]")
        for m in REGISTRY:
            if m.key not in keys:
                continue
            tag = (
                " [yellow]\\[experimental][/yellow]"
                if platform_key in m.experimental_platforms
                else ""
            )
            self.console.print(f"  [bold]{m.key}[/bold] — {m.label}{tag}")
        self.console.print("  [bold]custom[/bold] — any HF model id (you own quant/flags)")

        recommended = default_variant(platform_key, memory_gb, _BACKEND_RUNTIME.get(backend))
        default_key = (
            recommended[0].key
            if recommended and recommended[0].key in keys
            else (keys[0] if keys else "custom")
        )
        choice = Prompt.ask(
            "Model",
            choices=[*keys, "custom"],
            default=default_key,
        )

        if choice == "custom":
            hf_id = Prompt.ask("HF model id (org/name)")
            self.env_vars["LLM_BACKEND"] = backend
            self.env_vars["LLM_LOCAL_MODEL"] = hf_id
            return

        model = get_model(choice)
        fitting = variants_for(model, platform_key, memory_gb)
        shown = _setup_variants_for(model, platform_key, memory_gb, backend)
        if not fitting and shown:
            self.console.print(
                "[yellow]No variant fits the detected memory — showing all; "
                "the server may fail to load.[/yellow]"
            )
        self.console.print("\n[dim]Variants (best quality first):[/dim]")
        for i, v in enumerate(shown, 1):
            runtime = _runtime_for_variant(v, backend)
            self.console.print(
                f"  {i}. {runtime} / {v.quant} — needs ~{v.min_vram_gb:.0f} GB, "
                f"downloads ~{v.approx_download_gb:.1f} GB ({v.hf_id})"
            )
        idx = Prompt.ask(
            "Variant",
            choices=[str(i) for i in range(1, len(shown) + 1)],
            default="1",
        )
        variant = shown[int(idx) - 1]

        self.env_vars["LLM_BACKEND"] = _runtime_for_variant(variant, backend)
        self.env_vars["LLM_LOCAL_MODEL"] = variant.hf_id
        for k, v in model.env.items():
            self.env_vars[k] = v
        if platform_key in model.experimental_platforms:
            self.console.print(
                "[yellow]Note: this platform is experimental for this model — "
                "extraction quality is not yet eval-gated.[/yellow]"
            )

    def _test_local_server(self) -> None:
        """Launch the managed server once, confirm it comes up, shut it down."""
        backend = self.env_vars["LLM_BACKEND"]
        model = self.env_vars["LLM_LOCAL_MODEL"]
        os.environ["LLM_LOCAL_MODEL"] = model  # constructor reads Settings.llm.local_model
        from bibr.config import Settings

        Settings.llm.local_model = model
        try:
            with contextlib.ExitStack() as cleanup:
                with self.console.status(f"Starting local server ({model}) …"), _quiet_internals():
                    server = _start_local_llm_server(backend)
                    cleanup.callback(server.shutdown)
                ui.ok(self.console, f"Server healthy at {server.base_url}")
        except Exception as e:  # noqa: BLE001
            from rich.markup import escape

            message = self._redact(str(e)).strip().splitlines()
            ui.error(
                self.console,
                f"Local server test failed: {escape(message[0] if message else type(e).__name__)}",
            )
            self.console.print("[dim]Config kept — fix and retry with `bibr chew`.[/dim]")
            if self._fallback_hint:
                self.console.print(f"[dim]{self._fallback_hint}[/dim]")
            self._record_failure("Local LLM server test", "Run bibr doctor")

    def _step_test_connection(self) -> None:
        ui.step(self.console, 2, 6, "Test connection")

        if self.env_vars.get("PIPELINE_MODE") == "standard":
            self.console.print("[dim]Standard mode makes no LLM call — nothing to test.[/dim]")
            return
        if self.env_vars.get("LLM_BACKEND") in _MANAGED_LLM_BACKENDS:
            blocker = _plan_blocker({"LLM_BACKEND": self.env_vars["LLM_BACKEND"]})
            if blocker is not None:
                from rich.markup import escape

                ui.fail(
                    self.console,
                    f"This LLM backend cannot start here: {escape(blocker[0])}",
                    hint=escape(blocker[1]),
                )
                self._record_failure(f"LLM backend cannot start here: {blocker[0]}", blocker[1])
                return
            self._offer_local_server_test()
            return

        self._offer_llm_connection_test()

    def _offer_local_server_test(self) -> None:
        """Optionally launch the managed local LLM server once to health-check it."""
        self.console.print(
            "[dim]First launch downloads the model (several GB) and can take several minutes.[/dim]"
        )
        if not Confirm.ask("Launch the local server once to test it now?", default=False):
            self.console.print("[dim]Skipped — `bibr chew` starts it automatically.[/dim]")
            return
        self._test_local_server()

    def _offer_llm_connection_test(self) -> None:
        """Optionally send one round-trip to the configured LLM, with a retry that fits the failure.

        A rejected key asks for another key; a server that does not answer, at a
        URL the user typed (a private server, Ollama), asks for the URL again.
        Each failure is one line plus the hint ``bibr doctor`` gives for it.
        """
        if not Confirm.ask("Test the LLM connection now?", default=True):
            self.console.print("[dim]Skipped.[/dim]")
            return

        from rich.markup import escape

        from bibr.clients.llm import ping_llm
        from bibr.exceptions import ConfigurationError
        from bibr.local.cli.doctor import _llm_connection_hint

        provider = self.env_vars.get("LLM_PROVIDER", "")
        key_env = LLM_DEFAULTS[provider]["key_env"] if provider in LLM_DEFAULTS else ""
        url_env = (
            "LLM_OLLAMA_BASE_URL"
            if provider == "ollama"
            else "LLM_BASE_URL"
            if provider == "openai" and self.env_vars.get("LLM_BASE_URL")
            else ""
        )
        changed: set[str] = set()
        self._warn_environment_overrides()

        while True:
            settings = None
            try:
                settings = _connection_test_settings(self.env_vars)
                with self.console.status("Connecting to LLM …"), _quiet_internals():
                    # The provider adapter extraction uses, so this sends what
                    # the first ``bibr chew`` will send.
                    reply = ping_llm(settings)
                ui.ok(self.console, f"Connected — LLM responded: {escape(reply.strip())}")
                self._save_corrections(changed)
                return
            except ConfigurationError as exc:
                # An invalid value already in .env, ~/.bibr/.env or the
                # environment, not in the answers: chew stops on it too.
                ui.error(
                    self.console, f"Can't test the connection: {escape(self._redact(str(exc)))}"
                )
                self.console.print(
                    "[dim]That value comes from your existing configuration, not from "
                    "this setup. `bibr chew` stops on it too until it is fixed or "
                    "overwritten; run `bibr doctor` after saving to check again.[/dim]"
                )
                self._record_failure("LLM connection test: a setting is invalid", "Run bibr doctor")
                return
            except Exception as exc:  # noqa: BLE001 — every SDK raises its own types
                lines = self._redact(str(exc)).strip().splitlines()
                hint = (
                    _llm_connection_hint(settings)
                    if settings is not None
                    else "Check your API key, the model name and your network connection"
                )
                ui.error(
                    self.console,
                    f"Couldn't connect: {escape(lines[0] if lines else type(exc).__name__)}",
                    hint=escape(hint),
                )
                if key_env and _looks_like_auth_error(exc):
                    if Confirm.ask("Retry with a different API key?", default=True):
                        self.env_vars[key_env] = self._ask_api_key("API key")
                        changed.add(key_env)
                        continue
                elif url_env:
                    label = "Ollama base URL" if provider == "ollama" else "LLM server URL"
                    if Confirm.ask(f"Retry with a different {label}?", default=True):
                        self.env_vars[url_env] = Prompt.ask(
                            label, default=self.env_vars.get(url_env, "")
                        )
                        changed.add(url_env)
                        continue
                elif Confirm.ask("Try the connection again?", default=False):
                    continue
                self._save_corrections(changed)
                self._record_failure("LLM connection test", hint)
                return

    def _save_corrections(self, keys: set[str]) -> None:
        """Write the values re-entered during the connection test to the saved .env."""
        if not keys or not self._env_written:
            return
        from rich.markup import escape

        try:
            _merge_env(self.env_path, {key: self.env_vars[key] for key in sorted(keys)})
        except OSError as exc:
            self.console.print(
                f"[dim]Couldn't save the corrected {', '.join(sorted(keys))} to "
                f"{escape(str(self.env_path))}: {escape(str(exc))}[/dim]"
            )

    def _step_external_services(self) -> None:
        ui.step(self.console, 4, 6, "Models & external services")

        email = Prompt.ask(
            "Crossref API email (for polite access, optional)",
            default="",
        )
        if email:
            self.env_vars["CROSSREF_API_EMAIL"] = email

        self.console.print(
            "\n[dim]Reference enrichment: look each extracted reference up in\n"
            "Crossref (and the optional bibr-resolver) to attach the DOI and record\n"
            "it matches. Off by default — it adds network round-trips per\n"
            "paper. Per-run switches: `bibr chew --crossref` / `--no-crossref`.[/dim]"
        )
        if Confirm.ask("  Enable Crossref reference enrichment?", default=False):
            self.env_vars["CROSSREF_ENRICH"] = "true"
            self.console.print(
                "\n[dim]Reference consolidation: fill fields missing from extracted\n"
                "references (DOI, pages, ...) with matched Crossref data. Printed\n"
                "values are never overwritten ('replace' mode exists via\n"
                "CROSSREF_CONSOLIDATE in .env).[/dim]"
            )
            if Confirm.ask("  Enable reference consolidation?", default=False):
                self.env_vars["CROSSREF_CONSOLIDATE"] = "fill"

        if "cache" in self.selected_extras:
            self.console.print("\n[dim]You selected the cache extra — additional config:[/dim]")
            redis_pw = Prompt.ask("Redis password", password=True, default="")
            if redis_pw:
                self.env_vars["REDIS_PASSWORD"] = redis_pw

        # Sentence segmentation model
        self.console.print(
            "\n[dim]Sentence splitting model (Segment any Text; larger is better but slower):[/dim]"
        )
        for name, desc in WTPSPLIT_MODELS.items():
            self.console.print(f"  [cyan]{name}[/cyan] — {desc}")
        model = Prompt.ask(
            "Model",
            choices=list(WTPSPLIT_MODELS.keys()),
            default="scienceverse/bibr-sat-6l-sm-v31",
        )
        if model != "scienceverse/bibr-sat-6l-sm-v31":
            self.env_vars["WTPSPLIT_MODEL"] = model

        self._step_ocr_route()

        # Reference parsing strategy (mirrors the ``--refs`` chew flag)
        if self.env_vars.get("PIPELINE_MODE") == "standard":
            # The llm parser calls an LLM, which standard mode never does.
            self.console.print(
                "\n[dim]Reference parsing: the local ner parser (the llm parser needs an LLM, "
                "which standard mode never calls).[/dim]"
            )
            refs = "ner"
        else:
            self.console.print("\n[dim]Reference parsing (bibliography → structured fields):[/dim]")
            self.console.print(
                "  [cyan]ner[/cyan] — local encoder-CRF parser (default): cuts most of\n"
                "        bibr's LLM token use (references are the bulk of it); reference\n"
                "        field precision is lower (runs on the ONNX runtime, no torch)\n"
                "  [cyan]llm[/cyan] — batched LLM parsing: full reference precision, at the\n"
                "        cost of more tokens"
            )
            refs = Prompt.ask(
                "Reference parsing",
                choices=["ner", "llm"],
                default="ner",
            )
            if refs != "ner":
                self.env_vars["REF_PARSE_STRATEGY"] = refs

        # `bibr setup` installs the full local stack: the ONNX runtime in core
        # serves these models too, but the ml (torch) extra is what gives this
        # machine the GPU/MPS path and the CRF segmenter the wizard's defaults
        # can reach.
        if "ml" not in self.selected_extras and not _ml_extra_available():
            if "ml" in self._declined_extras:
                # The extras step's answer stands: a hint only, no install, no re-ask.
                from rich.markup import escape

                try:
                    later_cmd, _label = _install_command_for_extras(
                        {"ml"}, cwd=Path.cwd(), uv_bin=shutil.which("uv")
                    )
                    later = f" Add it later with: {escape(shlex.join(later_cmd))}"
                except RuntimeError:
                    later = ""
                self.console.print(
                    "[dim]Skipped the ml extra (declined in step 3): layout "
                    "detection and reference parsing run on the ONNX runtime "
                    f"instead of torch.{later}[/dim]"
                )
            else:
                self.selected_extras.add("ml")
                reason = "PDF layout detection runs fastest with the ml extra"
                if refs == "ner":
                    reason = (
                        "PDF layout detection and NER reference parsing run fastest "
                        "with the ml extra"
                    )
                self._install_selected_extras(reason)

    def _ocr_menu(self) -> list[tuple[str, str]]:
        """The OCR routes this platform can run, as ``(name, description)``, the default first."""
        machine = platform_lib.machine()
        menu = [
            (
                "text-layer",
                "no OCR model: reads the PDF's own text layer; scanned PDFs are not read",
            ),
            ("paddle", "automatic local chain: PaddleOCR-VL first, GLM-OCR as the fallback"),
        ]
        if sys.platform == "linux":
            menu.append(("paddle-vllm", "PaddleOCR-VL on a vLLM server bibr starts (NVIDIA GPU)"))
        if sys.platform == "darwin" and machine == "arm64":
            menu += [
                ("paddle-rapid-mlx", "PaddleOCR-VL on Rapid-MLX (Apple Silicon)"),
                ("paddle-mlx-vlm", "PaddleOCR-VL on MLX-VLM (Apple Silicon)"),
                ("glm-rapid-mlx", "GLM-OCR on Rapid-MLX (Apple Silicon)"),
            ]
        menu += [
            ("glm-llama", "GLM-OCR on llama.cpp, which you install (Windows, small GPUs)"),
            ("paddle-http", "your own PaddleOCR-VL server"),
            ("glm-http", "your own GLM-OCR server (vLLM, SGLang)"),
            ("gemini", "Google Gemini vision (cloud: page images leave this machine)"),
            ("openai", "OpenAI vision (cloud: page images leave this machine)"),
            ("anthropic", "Anthropic vision (cloud: page images leave this machine)"),
        ]
        return menu

    def _ocr_route_blocker(self, backend: str) -> str | None:
        """Why the local OCR route *backend* cannot start here (``bibr chew``'s preflight), or None."""
        from bibr.local.cli.run_config import _ocr_runtime_blocker
        from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS, TEXT_LAYER_BACKEND

        if backend in {TEXT_LAYER_BACKEND, *CLOUD_VISION_OCR_BACKENDS} or backend.endswith("-http"):
            return None
        llm_backend = self.env_vars.get("LLM_BACKEND") or None
        try:
            return _ocr_runtime_blocker(backend, llm_backend=llm_backend)
        except Exception:  # noqa: BLE001 — an unreadable chain is reported by bibr doctor
            return None

    def _step_ocr_route(self) -> None:
        """Pick the OCR route; the default is one that can start on this machine."""
        from rich.markup import escape

        from bibr.ocr.registry import TEXT_LAYER_BACKEND

        standard = self.env_vars.get("PIPELINE_MODE") == "standard"
        menu = self._ocr_menu()
        blockers = {name: self._ocr_route_blocker(name) for name, _desc in menu}
        # Standard mode reads the text layer unless a route is chosen; an XL run
        # gets the automatic local chain where it can start, else the text layer.
        default = (
            "paddle" if not standard and blockers.get("paddle") is None else TEXT_LAYER_BACKEND
        )
        width = max(len(name) for name, _desc in menu)
        self.console.print("\n[dim]OCR route (how bibr reads PDF pages):[/dim]")
        for name, desc in menu:
            note = " [yellow](cannot start here)[/yellow]" if blockers[name] else ""
            mark = " (default)" if name == default else ""
            self.console.print(f"  [cyan]{name:<{width}}[/cyan] — {desc}{mark}{note}")
        ocr_backend = Prompt.ask(
            "OCR route", choices=[name for name, _desc in menu], default=default
        )
        if ocr_backend == TEXT_LAYER_BACKEND and standard:
            # As the easy flow: no route chosen, so a standard run reads the text layer.
            self.env_vars.pop("OCR_BACKEND", None)
        else:
            self.env_vars["OCR_BACKEND"] = ocr_backend
        if ocr_backend in CLOUD_OCR_MODELS:
            self.env_vars["OCR_VISION_MODEL"] = CLOUD_OCR_MODELS[ocr_backend]
        if ocr_backend.endswith("-http"):
            self.env_vars["OCR_BASE_URL"] = Prompt.ask(
                "OCR server URL", default=self.env_vars.get("OCR_BASE_URL", "http://localhost:8080")
            )
        blocker = blockers.get(ocr_backend)
        if blocker:
            first, _, rest = blocker.partition("\n")
            ui.warn(
                self.console,
                f"{escape(ocr_backend)} cannot start on this machine: {escape(first)}",
                hint=escape(rest.strip()),
            )
            self._record_failure(f"OCR route {ocr_backend} cannot start here", first)
        from bibr.clients.sdk_extras import ocr_backend_extra

        self._ensure_sdk_extra(
            ocr_backend_extra(ocr_backend), f"OCR_BACKEND={ocr_backend} needs its provider SDK"
        )

    def _step_memory_mode(self) -> None:
        """Say which memory mode bibr picks for a run with these answers.

        Nothing is written: the mode is chosen for each run from the machine's
        memory, the LLM server bibr manages and the OCR route, so one run's
        ``--llm`` or ``--ocr`` and a container's memory limit are followed. A
        line in ``.env`` would hold every later run to today's answer. It runs
        after the LLM step, whose ``LLM_BACKEND`` the rule depends on, and lets
        a low-memory machine see why it is in ``aggressive`` mode.
        """
        from bibr.local.pipeline import _get_system_memory_gb, _run_memory_mode
        from bibr.ocr.registry import TEXT_LAYER_BACKEND

        platform_key, accel_gb = detect_hardware()
        ocr_backend = self.env_vars.get("OCR_BACKEND")
        if not ocr_backend and self.env_vars.get("PIPELINE_MODE") == "standard":
            ocr_backend = TEXT_LAYER_BACKEND
        mode = _run_memory_mode(
            platform_key,
            accel_gb,
            _get_system_memory_gb(),
            llm_backend=self.env_vars.get("LLM_BACKEND"),
            ocr_backend=ocr_backend,
            ocr_url=self.env_vars.get("OCR_BASE_URL") or None,
        )
        why = (
            " — models are loaded one at a time to fit limited memory"
            if mode == "aggressive"
            else ""
        )
        self.console.print(
            f"\n[dim]Memory mode: [cyan]{mode}[/cyan]{why}. bibr chooses it for each run; "
            "--memory or PIPELINE_MEMORY_MODE overrides.[/dim]"
        )

    def _step_write_env(
        self,
        save_preset_name: str | None = None,
        header: str | None = None,
    ) -> None:
        ui.phase(self.console, header or ui.step_label(5, 6, "Save configuration"))

        if not self.env_vars:
            self.console.print("[dim]Nothing to save — no settings were collected.[/dim]")
            return

        from rich.markup import escape

        self._announce_mode_change()
        if self.env_path.exists():
            name = self.env_path.name
            self.console.print(
                f"[dim]  merge      update the settings this setup chose, keep everything else "
                f"in the file\n"
                f"  overwrite  replace the file with this setup's settings only (the old one "
                f"is kept as {escape(name)}.bak)\n"
                f"  skip       leave the file as it is and save nothing[/dim]"
            )
            action = Prompt.ask(
                f"{escape(str(self.env_path))} already exists — what should I do?",
                choices=["merge", "overwrite", "skip"],
                default="merge",
            )
            if action == "skip":
                self.console.print(f"[dim]Skipped — {escape(name)} unchanged[/dim]")
                self._save_skipped = True
                self._note_mode_not_saved()
                return
            if action == "merge":
                self._merge_into_existing()
                self._warn_environment_overrides()
                if save_preset_name:
                    self._save_preset(save_preset_name)
                else:
                    self._offer_save_preset()
                return
            self._back_up_before_overwrite()

        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        _write_env_fresh(self.env_path, _with_llm_routing(self.env_vars))
        self._env_written = True
        ui.ok(self.console, f"Wrote {escape(str(self.env_path))}")
        self._warn_environment_overrides()
        if save_preset_name:
            self._save_preset(save_preset_name)
        else:
            self._offer_save_preset()

    def _written_by_setup(self) -> bool:
        """Whether the existing .env carries the header ``_write_env_fresh`` writes."""
        try:
            head = self.env_path.read_text(encoding="utf-8").splitlines()[:5]
        except (OSError, UnicodeDecodeError):
            return False
        return _SETUP_HEADER in head

    def _merge_into_existing(self) -> None:
        """Merge the answers into the existing .env, turning off only what setup itself wrote.

        In a file setup wrote (its header is there), an earlier setup's OCR
        route and memory pin are commented out, as standard mode and the per-run
        memory rule need. In a hand-written file they are the user's own: an
        OCR route is commented out only when the user says so, and a memory
        mode stays.
        """
        from rich.markup import escape

        from bibr.env_utils import parse_env
        from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS

        by_setup = self._written_by_setup()
        route_keys = _earlier_ocr_route_keys(self.env_vars)
        memory_pin = self._memory_pin_of_an_earlier_setup() if by_setup else ()
        if not by_setup and _MEMORY_MODE_KEY not in self.env_vars:
            try:
                pinned = parse_env(self.env_path).get(_MEMORY_MODE_KEY)
            except (OSError, UnicodeDecodeError):
                pinned = None
            if pinned:
                self.console.print(
                    f"[dim]Kept {_MEMORY_MODE_KEY}={escape(pinned)} from your .env: it holds "
                    "every run to that memory mode.[/dim]"
                )
        if route_keys and not by_setup:
            try:
                existing = parse_env(self.env_path)
            except (OSError, UnicodeDecodeError):
                existing = {}
            present = {key: existing[key] for key in route_keys if existing.get(key)}
            if present:
                listed = ", ".join(f"{key}={value}" for key, value in present.items())
                cloud = present.get("OCR_BACKEND") in CLOUD_VISION_OCR_BACKENDS
                where = " (a cloud route: page images leave this machine)" if cloud else ""
                self.console.print(
                    f"[yellow]Your .env sets {escape(listed)}{where}, so standard runs use that OCR "
                    "route instead of the PDF's text layer.[/yellow]"
                )
                if Confirm.ask(
                    "Comment it out so standard mode reads the text layer?", default=False
                ):
                    route_keys = tuple(present)
                else:
                    route_keys = ()
                    self.console.print(f"[dim]Kept {escape(listed)}.[/dim]")
            else:
                route_keys = ()
        commented = _merge_env(
            self.env_path,
            _with_llm_routing(self.env_vars),
            comment_out=(*route_keys, *memory_pin),
        )
        self._env_written = True
        ui.ok(self.console, f"Merged new settings into {escape(str(self.env_path))}")
        if _MEMORY_MODE_KEY in commented:
            commented.remove(_MEMORY_MODE_KEY)
            self.console.print(
                f"[yellow]Commented out {_MEMORY_MODE_KEY}, written by an earlier "
                "setup: bibr now chooses the memory mode for each run. Uncomment the "
                "line to hold every run to it.[/yellow]"
            )
        if commented:
            origin = "an OCR route from an earlier setup" if by_setup else "your OCR route"
            self.console.print(
                f"[yellow]Commented out {', '.join(commented)}, {origin}: standard mode reads "
                "the PDF's text layer, so document contents stay on this machine. "
                "`bibr chew --ocr <route>` picks an OCR route for one run.[/yellow]"
            )

    def _back_up_before_overwrite(self) -> None:
        """Keep the file an overwrite replaces as ``<name>.bak`` and name what it drops."""
        from rich.markup import escape

        from bibr.env_utils import parse_env

        backup = self.env_path.with_name(self.env_path.name + ".bak")
        try:
            old_text = self.env_path.read_text(encoding="utf-8")
            old_keys = set(parse_env(self.env_path))
            write_env_text(backup, old_text)
            os.chmod(backup, 0o600)  # it holds the same keys as the .env
        except (OSError, UnicodeDecodeError) as exc:
            self.console.print(
                f"[yellow]Couldn't back up the old file: {escape(str(exc))}[/yellow]"
            )
            return
        dropped = sorted(old_keys - set(_with_llm_routing(self.env_vars)))
        self.console.print(f"[dim]Kept the old file as {escape(str(backup))}.[/dim]")
        if dropped:
            self.console.print(
                f"[yellow]Overwriting drops {escape(', '.join(dropped))} (still in "
                f"{escape(backup.name)}).[/yellow]"
            )

    def _memory_pin_of_an_earlier_setup(self) -> tuple[str, ...]:
        """``PIPELINE_MEMORY_MODE`` when the ``.env`` being merged into holds setup's own value.

        Setup used to write the automatic rule's answer for this machine. Such
        a line now only stops a run from following its own LLM and OCR route,
        so a merge comments it out. A value the rule never gives on this
        machine (``keep_all``, or ``aggressive`` where there is room) is the
        user's choice and stays.
        """
        from bibr.env_utils import parse_env
        from bibr.local.pipeline import _auto_memory_mode, _get_system_memory_gb

        if _MEMORY_MODE_KEY in self.env_vars:
            return ()
        try:
            pinned = parse_env(self.env_path).get(_MEMORY_MODE_KEY)
        except OSError:
            return ()
        if not pinned:
            return ()
        platform_key, accel_gb = detect_hardware()
        system_ram_gb = _get_system_memory_gb()
        setup_values = {
            _auto_memory_mode(platform_key, accel_gb, system_ram_gb, llm_backend=backend)
            for backend in (None, "local")
        }
        return (_MEMORY_MODE_KEY,) if pinned in setup_values else ()

    def _announce_mode_change(self) -> None:
        """Say when saving switches the mode bibr runs in today.

        Setup run again over a working XL configuration and answered with Enter
        would otherwise move the user to standard mode without a word. What bibr
        runs today is the resolver's answer over the settings this process loaded:
        ``.env`` files and the shell.
        """
        new = self.env_vars.get("PIPELINE_MODE")
        if new not in ("standard", "xl"):
            return
        from bibr.config import snapshot_settings
        from bibr.run_mode import normalize_mode, resolve_mode

        exported = os.environ.get("PIPELINE_MODE", "").strip().lower()
        norm_exported = normalize_mode(exported) if exported else ""
        if exported and norm_exported != new:
            # The shell's value beats .env, so saving switches nothing: say which wins.
            self._warned_env_overrides.add("PIPELINE_MODE")
            ui.warn(
                self.console,
                f"Your shell exports PIPELINE_MODE={exported}, which overrides .env: bibr keeps "
                f"running in {norm_exported} mode until you unset it, whatever this setup saves.",
            )
            self._record_failure(
                f"Your shell exports PIPELINE_MODE={exported}, so the {new} mode saved here "
                "does not apply",
                "Run: unset PIPELINE_MODE",
            )
            return
        try:
            today = resolve_mode(snapshot_settings())
        except Exception:  # noqa: BLE001 — a bad setting is reported where it is used
            return
        if today != new:
            kept = (
                " Standard mode never calls an LLM; yours stay as they are."
                if new == "standard"
                else ""
            )
            self.console.print(
                f"[yellow]With your current settings bibr runs in {today} mode; saving "
                f"this switches it to {new}.{kept}[/yellow]"
            )

    def _note_mode_not_saved(self) -> None:
        """After a skipped save: the mode this setup chose was not written."""
        mode = self.env_vars.get("PIPELINE_MODE")
        if mode in ("standard", "xl"):
            self.console.print(
                f"[yellow]PIPELINE_MODE={mode} was not saved, so bibr keeps the mode your "
                f"settings already give it. `bibr chew --{mode}` runs one paper in {mode} "
                "mode.[/yellow]"
            )

    def _redact(self, text: str) -> str:
        """*text* with every configured secret and anything key-shaped masked."""
        return _redact(text, *_secret_values(self.env_vars))

    def _warn_environment_overrides(self) -> None:
        """Name the settings this setup writes that the shell exports differently.

        Exported variables beat ``.env`` at runtime, so ``bibr chew`` would
        keep using them (an older ``LLM_API_KEY`` or ``LLM_BASE_URL``, or a
        ``GEMINI_API_KEY`` for ``GOOGLE_API_KEY``), while the connection test
        uses the answers. The exported spelling is named; values are not
        shown: most are keys. Each name is reported once.
        """
        from bibr.config_introspect import iter_setting_docs

        spellings = {
            doc.env_name.upper(): (doc.env_name, *doc.aliases) for doc in iter_setting_docs()
        }
        exported = {key.upper(): value for key, value in os.environ.items()}
        shadowed: set[str] = set()
        for key, value in _with_llm_routing(self.env_vars).items():
            # The first exported spelling is the one the settings read.
            names = spellings.get(key.upper(), (key,))
            name = next((n.upper() for n in names if n.upper() in exported), None)
            if name and exported[name] != value and name not in self._warned_env_overrides:
                shadowed.add(name)
        self._warn_exported_ocr_route()
        if not shadowed:
            return
        self._warned_env_overrides.update(shadowed)
        ui.warn(
            self.console,
            f"Your shell exports {', '.join(sorted(shadowed))} with a different value.",
            hint="Environment variables override .env, so bibr keeps using the exported "
            "values. Unset or update them before running bibr.",
        )

    def _warn_exported_ocr_route(self) -> None:
        """In standard mode, name an OCR route the shell exports: it replaces the text layer.

        A standard setup chooses no OCR route, so nothing it writes is shadowed, yet an
        exported ``OCR_BACKEND`` (or model or profile) still picks the route a standard
        run takes, a cloud one included.
        """
        if self.env_vars.get("PIPELINE_MODE") != "standard" or any(
            key in self.env_vars for key in _OCR_ROUTE_KEYS
        ):
            return
        from rich.markup import escape

        from bibr.ocr.registry import CLOUD_VISION_OCR_BACKENDS

        exported = {
            key: os.environ[key]
            for key in _OCR_ROUTE_KEYS
            if os.environ.get(key, "").strip() and key not in self._warned_env_overrides
        }
        if not exported:
            return
        self._warned_env_overrides.update(exported)
        listed = ", ".join(f"{key}={value}" for key, value in exported.items())
        cloud = exported.get("OCR_BACKEND", "").strip().lower() in CLOUD_VISION_OCR_BACKENDS
        ui.warn(
            self.console,
            f"Your shell exports {escape(listed)}, so standard runs use that OCR route instead "
            "of the PDF's text layer" + (": page images go to the cloud." if cloud else "."),
            hint="Unset it to keep document contents on this machine, as this plan says."
            if cloud
            else "Unset it for standard mode to read the text layer.",
        )
        if cloud:
            self._record_failure(
                f"Your shell exports {listed}: standard runs send page images to the cloud",
                f"Run: unset {' '.join(exported)}",
            )

    def _offer_save_preset(self) -> None:
        if not self.env_vars:
            return
        if not Confirm.ask("\nSave this configuration as a named preset?", default=False):
            return

        name = Prompt.ask(
            "Preset name (alphanumeric, ., -, _)",
        )
        self._save_preset(name)

    def _save_preset(self, name: str) -> None:
        try:
            from bibr.presets import carries_credentials, is_secret_key, is_secret_setting

            # Strip secrets — presets are intended to be shareable, so API keys
            # / tokens / passwords, and URLs carrying one, stay only in .env.
            shareable = {k: v for k, v in self.env_vars.items() if not is_secret_setting(k, v)}
            manager = PresetManager()
            manager.save(name, shareable)
            ui.ok(
                self.console,
                f"Saved preset [cyan]{name}[/cyan] "
                f"({len(shareable)} settings; secrets stay in .env). "
                f"Switch with [cyan]bibr preset use {name}[/cyan]",
            )
            # Name what the secret filter took beyond the obvious keys, as
            # ``bibr preset save`` does.
            withheld = sorted(
                k
                for k, v in self.env_vars.items()
                if not is_secret_key(k) and carries_credentials(v)
            )
            if withheld:
                self.console.print(
                    f"  [dim]Left out {', '.join(withheld)}: a URL with a password or key "
                    "stays only in .env.[/dim]"
                )
        except Exception as exc:
            from rich.markup import escape

            self.console.print(f"[yellow]! Couldn't save preset:[/yellow] {escape(str(exc))}")

    def _smoke_test_note(self) -> str:
        """Honest first-run download note for what the test extraction runs."""
        if self.env_vars.get("PIPELINE_MODE") == "standard":
            downloads = _standard_mode_download_summary() or "downloads bibr's local models, once"
            return (
                "[dim]Reads the sample paper shipped with bibr in standard mode, the pipeline a "
                f"plain `bibr chew` runs. It {downloads}.[/dim]"
            )
        from bibr.ocr.registry import resolve_backend_name

        backend = self.env_vars.get("OCR_BACKEND") or None
        resolved = resolve_backend_name(backend)
        note = _OCR_BACKEND_DOWNLOAD_NOTES.get(resolved, "may download model weights on first run")
        return (
            "[dim]Reads page 1 of the sample paper shipped with bibr, skips the LLM and "
            f"the references for speed, and {note}. Layout and sentence models may also "
            "download on first run.[/dim]"
        )

    def _smoke_test_options(self) -> dict[str, Any]:
        """The ``chew`` options of the test extraction.

        A standard setup runs the real standard pipeline on the whole sample, so the test
        verifies what a plain ``bibr chew`` will run (references included). The XL
        tiers keep the structure-only check on page 1: an XL run would start the
        LLM server, which ``_run_validation`` tests on its own.
        """
        if self.env_vars.get("PIPELINE_MODE") == "standard":
            return {"mode": "standard"}
        return {"pages": "1", "no_llm": True, "refs": "off"}

    def _ocr_unreachable_hint(self) -> str:
        """Hint text for an unreachable/failed OCR backend."""
        from bibr.ocr.registry import resolve_backend_name

        backend = self.env_vars.get("OCR_BACKEND") or None
        resolved = resolve_backend_name(backend)
        launch_cmd = _OCR_HTTP_LAUNCH_HINTS.get(resolved)
        if launch_cmd:
            return (
                f"Start the external OCR server, e.g.:\n    {launch_cmd}\n"
                "  then confirm OCR_BASE_URL points at it."
            )
        return (
            f"bibr manages the '{resolved}' OCR server automatically — "
            "run `bibr doctor` to check the launcher/dependency is installed."
        )

    def _llm_key_env_hint(self) -> str | None:
        """Env var to check for an auth failure with the configured LLM provider."""
        provider = self.env_vars.get("LLM_PROVIDER")
        if not provider:
            return None
        return LLM_DEFAULTS.get(provider, {}).get("key_env") or None

    def _smoke_failure_hint(self, exc: Exception) -> str:
        """Map a chew() failure to what to do about it, under the one-line error.

        Never repeats the error (the line above it carries it). Always ends with
        a pointer to ``bibr doctor`` — the wizard's config is already written to
        disk by this point, so every branch here just informs, it never re-raises.
        """
        from bibr.exceptions import UpstreamServiceError

        doctor_line = "[dim]Run `bibr doctor` for a full check.[/dim]"
        key_env = self._llm_key_env_hint()

        if isinstance(exc, ImportError):
            # ml_import_error() (bibr/utils/ml_extra.py) already bakes the
            # exact `uv sync --extra ...` line into the message above.
            return doctor_line

        if _caused_by_configuration_error(exc):
            # chew() reports a bad setting wrapped (a ProcessingError whose
            # cause is the ConfigurationError), so walk the chain, not just the top.
            return (
                "[dim]Fix the configuration value above in your .env, then "
                f"rerun the test.[/dim]\n{doctor_line}"
            )

        if isinstance(exc, UpstreamServiceError):
            service = (exc.service_name or "").lower()
            if service == "ocr":
                return f"[dim]{self._ocr_unreachable_hint()}[/dim]\n{doctor_line}"
            if service == "llm":
                underlying = exc.original_error if exc.original_error is not None else exc
                if _looks_like_auth_error(underlying):
                    if key_env:
                        return (
                            f"[dim]The LLM provider rejected the request — check "
                            f"{key_env} in your .env.[/dim]\n{doctor_line}"
                        )
                    return (
                        "[dim]The LLM provider rejected the request — check your "
                        f"local LLM server logs.[/dim]\n{doctor_line}"
                    )
            return doctor_line

        return f"[dim]Your configuration is already saved.[/dim]\n{doctor_line}"

    def _step_smoke_test(
        self,
        header: str | None = None,
        confirm_default: bool = False,
    ) -> None:
        from rich.markup import escape

        ui.phase(self.console, header or ui.step_label(6, 6, "Test extraction"))
        self.console.print(
            "Run a test extraction on the sample paper shipped with bibr, using the "
            "configuration just saved."
        )
        self.console.print(self._smoke_test_note())

        if not Confirm.ask("Run a test extraction now?", default=confirm_default):
            self.console.print("[dim]Skipped.[/dim]")
            return

        # Reload the process-global Settings singleton from the .env file we
        # just wrote, in place, so chew() picks up what was just configured
        # instead of whatever was loaded when this process started. Must
        # preserve the Settings object's identity — see
        # _reload_settings_in_place's docstring for why a plain rebind of
        # bibr.config.Settings would leave modules that already imported it
        # (e.g. bibr.clients.llm, bibr.local.ocr) silently stale.
        try:
            _reload_settings_in_place()
        except Exception as exc:  # noqa: BLE001 — best-effort; fall back to current Settings
            self.console.print(f"[dim]Couldn't reload settings from .env: {escape(str(exc))}[/dim]")

        try:
            resource = resources.files("bibr.data").joinpath("sample_paper.pdf")
        except (ModuleNotFoundError, TypeError):
            resource = resources.files("bibr").joinpath("data", "sample_paper.pdf")

        from bibr.api import chew_file

        options = self._smoke_test_options()
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / "sample_paper.pdf"
            sample_path.write_bytes(resource.read_bytes())

            t0 = time.monotonic()
            try:
                with (
                    self.console.status(
                        "Running test extraction (first run may download models) …"
                    ),
                    _quiet_internals(),
                ):
                    result = chew_file(sample_path, **options)
            except Exception as exc:  # noqa: BLE001 — must never crash the wizard
                msg = self._redact(str(exc)).strip() or type(exc).__name__
                ui.error(self.console, f"Test extraction failed: {escape(msg)}")
                self.console.print(self._smoke_failure_hint(exc))
                if self._fallback_hint:
                    self.console.print(f"[dim]{self._fallback_hint}[/dim]")
                self._record_failure("Test extraction failed", "Run bibr doctor")
                return

        elapsed = time.monotonic() - t0
        data = result.data
        metadata = data.get("metadata") or {}
        title = metadata.get("title") or "(no title extracted)"
        n_authors = len(data.get("author") or [])
        n_refs = len(data.get("bib") or [])
        ui.ok(self.console, f"Test extraction succeeded ({elapsed:.1f}s)")
        lines = [f"  [dim]Title:[/dim] {escape(title)}", f"  [dim]Authors:[/dim] {n_authors}"]
        if options.get("refs") != "off":
            lines.append(f"  [dim]References:[/dim] {n_refs}")
        self.console.print("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


_HELP_TEXT = """\
usage: bibr setup [--advanced] [--global]

Configure bibr for this machine in a few questions.

bibr works without any setup: by default it runs in standard mode,
where bibr's local models read born-digital PDFs with no LLM, no API key and
nothing sent off this machine. Answer "no" to the first question to set up
bibr XL (OCR + LLM): a local model, your own server, or Claude Haiku 5.5 in the
cloud (you are asked before any document content leaves this machine).

Your answers are saved to ./.env, which applies when you run bibr from this
folder; --global saves them to ~/.bibr/.env, which bibr reads from every
folder (a folder's own ./.env still wins for the settings it sets). Nothing is
written before the "Save configuration" step; if the file exists you choose
to merge (the default), overwrite (the old file is kept as .env.bak) or skip.
Exported environment variables override .env; BIBR_ENV_FILE picks another
file.

options:
  --advanced   choose every setting yourself (provider, OCR, models)
  --global     save to ~/.bibr/.env instead of ./.env
  -h, --help   show this help and exit

Afterwards: bibr doctor checks the setup; bibr chew paper.pdf -o result.json
"""

#: Printed instead of the interview when stdin is not a terminal.
_NOT_A_TERMINAL = (
    "bibr setup asks questions, so it needs a terminal (stdin is not one).\n"
    "bibr already works without setup: by default it runs in standard mode "
    "(local models, no LLM, no API key).\n"
    "To configure bibr without a terminal: bibr config set KEY VALUE, or "
    "bibr config example > .env and edit the file."
)


def main() -> None:
    args = sys.argv[1:]
    if any(a in {"-h", "--help"} for a in args):
        print(_HELP_TEXT, end="")
        return
    advanced = "--advanced" in args
    global_env = "--global" in args
    unknown = [a for a in args if a not in ("--advanced", "--global")]
    if unknown:
        from rich.markup import escape

        Console().print(
            f"[red]Unknown option:[/red] {escape(unknown[0])}. Run [cyan]bibr setup --help[/cyan] "
            "for the options."
        )
        raise SystemExit(2)
    from bibr.config import ENV_FILE_OVERRIDE_VAR, dotenv_disabled_by, dotenv_enable_hint

    if variable := dotenv_disabled_by():
        # The wizard's only output is a .env file; bibr would not read it.
        ui.error(
            Console(),
            f"Dotenv loading is disabled by {variable}, so bibr would not read the "
            ".env this setup writes.",
            hint=f"{dotenv_enable_hint(variable)}, then run bibr setup again.",
        )
        raise SystemExit(2)
    if global_env and os.environ.get(ENV_FILE_OVERRIDE_VAR) is not None:
        # BIBR_ENV_FILE replaces the chain ~/.bibr/.env is part of.
        ui.error(
            Console(),
            f"--global saves to ~/.bibr/.env, which bibr does not read while "
            f"{ENV_FILE_OVERRIDE_VAR} is set.",
            hint=f"Unset {ENV_FILE_OVERRIDE_VAR}, or run bibr setup without --global to "
            "write the file it names.",
        )
        raise SystemExit(2)
    env_file = _global_env_file() if global_env else _setup_env_file()
    if not global_env and not env_file.parent.is_dir():
        from rich.markup import escape

        # Only a BIBR_ENV_FILE path can lack its folder; say so before the
        # interview rather than fail writing at its end.
        ui.error(
            Console(),
            f"The folder for {escape(str(env_file))} does not exist, so this setup "
            "cannot write it.",
            hint="Create the folder, or point BIBR_ENV_FILE at a file in an existing one.",
        )
        raise SystemExit(2)
    if not _stdin_is_a_terminal():
        print(_NOT_A_TERMINAL, file=sys.stderr)
        raise SystemExit(2)
    wizard: SetupWizard | None = None
    try:
        wizard = SetupWizard(global_env=global_env)
        if advanced:
            wizard.run_advanced()
        else:
            wizard.run()
    except (KeyboardInterrupt, EOFError) as exc:
        from rich.markup import escape

        if wizard is not None and wizard._env_written:
            message = f"Aborted — settings already saved to {escape(str(wizard.env_path))}."
        else:
            message = "Aborted — nothing was saved."
        Console().print(f"\n[dim]{message}[/dim]")
        raise SystemExit(1) from exc
    if wizard.failed_checks:
        raise SystemExit(1)


def _stdin_is_a_terminal() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):  # a closed or replaced stdin
        return False

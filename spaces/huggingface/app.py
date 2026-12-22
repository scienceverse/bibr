"""Hugging Face Gradio SDK entry point for bibr.

Serves the ``bibr demo`` page in Standard mode (local ONNX models, no LLM) from
one pipeline that loads its models while the Space starts and keeps them loaded
on the CPU. A paper then costs its inference time only: a few seconds for a
short one, on free CPU basic hardware too.

ZeroGPU is opt-in, with the Space variable ``DEMO_ZEROGPU=true`` on ZeroGPU
hardware. Each ZeroGPU request runs in a newly forked worker that loads every
model again (about 50 s before the first page is read) and reserves
``DEMO_ZEROGPU_DURATION`` of the visitor's daily GPU quota, so it pays off for
long papers only.
"""

from __future__ import annotations

# ZeroGPU requires ``spaces`` to be imported before any CUDA/ML library.
try:
    import spaces  # noqa: F401
except ImportError:
    spaces = None

import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "on"}


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _zerogpu_route() -> bool:
    """Whether papers run inside ``@spaces.GPU``: asked for, and on ZeroGPU hardware."""
    if not _env_true("DEMO_ZEROGPU"):
        return False
    if spaces is None or not _env_true("SPACES_ZERO_GPU"):
        print(
            "DEMO_ZEROGPU is set, but this Space is not on ZeroGPU hardware: running on the CPU.",
            flush=True,
        )
        return False
    return True


def _has_ort_cuda_provider_binary() -> bool:
    """Check for the ONNX Runtime CUDA EP library without importing onnxruntime."""
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return False
    for location in spec.submodule_search_locations:
        if (Path(location) / "capi" / "libonnxruntime_providers_cuda.so").is_file():
            return True
    return False


def _ensure_onnxruntime_gpu() -> None:
    """Swap CPU ``onnxruntime`` for ``onnxruntime-gpu`` for the ZeroGPU route.

    ``bibr`` depends on CPU ``onnxruntime`` by default; both wheels write into
    the same ``onnxruntime/`` namespace, so removing CPU ``onnxruntime`` before
    installing ``onnxruntime-gpu[cuda,cudnn]`` ensures CUDAExecutionProvider is
    loaded cleanly inside ``@spaces.GPU`` workers.
    """
    if _has_ort_cuda_provider_binary():
        return
    print("ZeroGPU route: installing onnxruntime-gpu[cuda,cudnn]…", flush=True)
    subprocess.run(  # noqa: S603 - fixed pip invocation at Space startup
        [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"],
        check=False,
    )
    subprocess.run(  # noqa: S603 - fixed pip invocation at Space startup
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "onnxruntime-gpu[cuda,cudnn]"],
        check=True,
    )


def _configure_space_defaults(*, zerogpu: bool) -> Path:
    """Apply public-Space defaults and return the private Gradio temp folder."""
    defaults = {
        "PIPELINE_MODE": "standard",
        "ML_RUNTIME": "onnx",
        "PIPELINE_MEMORY_MODE": "balanced",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "DEMO_PUBLIC_NOTICE": "true",
        "DEMO_MAX_FILE_SIZE_MB": "10",
        "DEMO_MAX_PAGES": "50",
        "DEMO_CACHE_TTL_SECONDS": "300",
        "DEMO_QUEUE_MAX_SIZE": "16",
        "DEMO_ZEROGPU_DURATION": "120",
        # The CPU route starts serving immediately so a sleeping Space wakes fast,
        # and loads all Standard models directly onto the demo's pipeline in the
        # background. The ZeroGPU route must keep the serving process model-free.
        "DEMO_WARMUP": "false" if zerogpu else "background",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    # Decided above; a bibr that enables ZeroGPU from the hardware alone must not.
    os.environ["DEMO_ZEROGPU"] = "true" if zerogpu else "false"

    temp_dir = os.environ.get("GRADIO_TEMP_DIR")
    if not temp_dir:
        temp_dir = tempfile.mkdtemp(prefix="bibr-space-")
        os.environ["GRADIO_TEMP_DIR"] = temp_dir
    temp_path = Path(temp_dir)
    temp_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return temp_path


def _start_temp_sweeper(temp_dir: Path, ttl_seconds: int) -> None:
    """Sweep stale files and empty Gradio hash directories in the background."""
    max_age = max(ttl_seconds, 60) + 120

    def _loop() -> None:
        while True:
            time.sleep(300)
            cutoff = time.time() - max_age
            dir_cutoff = time.time() - 300
            try:
                for root, dirs, files in os.walk(temp_dir, topdown=False):
                    root_path = Path(root)
                    for name in files:
                        path = root_path / name
                        try:
                            if path.stat().st_mtime < cutoff:
                                path.unlink(missing_ok=True)
                        except OSError:
                            continue
                    for name in dirs:
                        subdir = root_path / name
                        try:
                            if subdir.stat().st_mtime < dir_cutoff and not any(subdir.iterdir()):
                                subdir.rmdir()
                        except OSError:
                            continue
            except OSError:
                continue

    thread = threading.Thread(target=_loop, name="bibr-space-sweeper", daemon=True)
    thread.start()


def _cpu_count() -> int:
    """The CPUs this container may use, as bibr sizes its thread pools."""
    try:
        from bibr.utils.onnx_providers import available_cpu_count

        return available_cpu_count()
    except Exception:  # noqa: BLE001 - a start-up log line must not stop the Space
        return os.cpu_count() or 1


def build_space_demo():
    """Cache the models, load them (CPU route), and build the Gradio Blocks app."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # How long each paper took, in the Space's log; the public notice keeps file names out.
    logging.getLogger("bibr.demo.local_app").setLevel(logging.INFO)

    zerogpu = _zerogpu_route()
    if zerogpu:
        _ensure_onnxruntime_gpu()

    temp_dir = _configure_space_defaults(zerogpu=zerogpu)
    ttl = int(os.environ.get("DEMO_CACHE_TTL_SECONDS", "300"))
    if ttl > 0:
        _start_temp_sweeper(temp_dir, ttl)

    # README.md's preload_from_hub puts the pinned models in the image; this
    # finds them in the cache and downloads only what is missing. It uses
    # huggingface_hub alone, so ZeroGPU's serving process stays CUDA-free.
    # bibr then opens each pinned file from the cache without asking the Hub.
    # (Setting HF_HUB_OFFLINE here would change nothing: huggingface_hub reads
    # it once, on import. Set it as a Space variable to skip this step.)
    if not _env_true("HF_HUB_OFFLINE"):
        from prefetch_models import prefetch_standard_models

        prefetch_standard_models()

    from bibr.demo.local_app import create_local_demo

    demo = create_local_demo(mode="standard", memory_mode="balanced", defer_warmup=True)
    warm_up = getattr(demo, "warm_up_seconds", None)
    warmup_done = getattr(demo, "warmup_done", None)
    if warm_up is not None:
        warm_status = f"models loaded in {warm_up:.1f}s"
    elif warmup_done is not None and not warmup_done.is_set():
        warm_status = "warming models in background"
    else:
        warm_status = "models load on demand"
    print(
        f"bibr Space ready: route={'zerogpu' if zerogpu else 'cpu'}, cpus={_cpu_count()}, "
        + warm_status,
        flush=True,
    )
    return demo


if __name__ == "__main__":
    # This process is bibr's own: cap the malloc arenas before the models start
    # their threads (PIPELINE_MALLOC_ARENAS).
    from bibr.utils.heap import limit_arenas_for_batch

    limit_arenas_for_batch()

    # Build first so GRADIO_TEMP_DIR and GRADIO_ANALYTICS_ENABLED are set before
    # Gradio is imported, and onnxruntime-gpu is swapped before any ML import.
    demo = build_space_demo()

    import gradio as gr

    from bibr.demo.local_app import DEMO_CSS, DEMO_JS, _max_file_size_mb

    demo.launch(
        theme=gr.themes.Soft(),
        css=DEMO_CSS,
        js=DEMO_JS,
        footer_links=["gradio", "settings"],
        max_file_size=f"{_max_file_size_mb()}mb",
        ssr_mode=False,
        prevent_thread_lock=True,
    )
    # Start background model warmup only after port 7860 is bound and Gradio's
    # localhost startup check has succeeded (prevents CPU starvation on 2 vCPU).
    start_warmup = getattr(demo, "start_background_warmup", None)
    if callable(start_warmup):
        start_warmup()
    demo.block_thread()

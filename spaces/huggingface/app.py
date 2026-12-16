"""Hugging Face Gradio SDK entry point for bibr (CPU basic + ZeroGPU).

Runs ``bibr demo`` in Standard mode (local ONNX models, no LLM). On CPU basic
it runs with a warm in-process CPU pipeline; when the Space hardware is set to
ZeroGPU (``SPACES_ZERO_GPU=1``), it swaps in ``onnxruntime-gpu`` and runs
extraction inside ``@spaces.GPU`` automatically.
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

_ZEROGPU_ACTIVE = os.environ.get("SPACES_ZERO_GPU", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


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
    """Swap CPU ``onnxruntime`` for ``onnxruntime-gpu`` on ZeroGPU runtimes.

    ``bibr`` depends on CPU ``onnxruntime`` by default; both wheels write into
    the same ``onnxruntime/`` namespace, so removing CPU ``onnxruntime`` before
    installing ``onnxruntime-gpu[cuda,cudnn]`` ensures CUDAExecutionProvider is
    loaded cleanly inside ``@spaces.GPU`` workers.
    """
    if _has_ort_cuda_provider_binary():
        return
    print("ZeroGPU detected: installing onnxruntime-gpu[cuda,cudnn]…", flush=True)
    subprocess.run(  # noqa: S603 - fixed pip invocation at Space startup
        [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"],
        check=False,
    )
    subprocess.run(  # noqa: S603 - fixed pip invocation at Space startup
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "onnxruntime-gpu[cuda,cudnn]"],
        check=True,
    )


def _configure_space_defaults() -> Path:
    """Apply public-Space defaults and return the private Gradio temp folder."""
    defaults = {
        "PIPELINE_MODE": "standard",
        "ML_RUNTIME": "onnx",
        "PIPELINE_MEMORY_MODE": "balanced",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "DEMO_PUBLIC_NOTICE": "true",
        "DEMO_MAX_FILE_SIZE_MB": "10",
        "DEMO_MAX_PAGES": "50",
        "DEMO_CACHE_TTL_SECONDS": "300",
        "DEMO_QUEUE_MAX_SIZE": "16",
        "DEMO_ZEROGPU_DURATION": "120",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)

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


def build_space_demo():
    """Prefetch models, enforce offline runtime, and build the Gradio Blocks app."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    if _ZEROGPU_ACTIVE:
        _ensure_onnxruntime_gpu()

    temp_dir = _configure_space_defaults()
    ttl = int(os.environ.get("DEMO_CACHE_TTL_SECONDS", "300"))
    if ttl > 0:
        _start_temp_sweeper(temp_dir, ttl)

    # Prefetch all pinned Standard-mode models before switching to offline mode.
    # Uses huggingface_hub only — never touches CUDA or ONNX Runtime before @spaces.GPU.
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() not in {"1", "true", "yes"}:
        from prefetch_models import prefetch_standard_models

        prefetch_standard_models()
        os.environ["HF_HUB_OFFLINE"] = "1"

    from bibr.demo.local_app import create_local_demo

    return create_local_demo(mode="standard", memory_mode="balanced")


if __name__ == "__main__":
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
    )

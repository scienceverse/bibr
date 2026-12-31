"""``bibr doctor`` — validate the local setup and environment."""

import importlib
import logging
import re
import sys

from bibr.exceptions import ConfigurationError
from bibr.local.cli import ui
from bibr.local.cli.run_config import _managed_llm_model
from bibr.utils.extras import install_hint as extra_hint
from bibr.utils.redact import redact_url_secrets


def _probe_ocr_url(url: str, timeout: float = 2.0) -> bool:
    """Reachability probe for an OCR HTTP server.

    Returns True if any of the standard endpoints respond (status doesn't
    matter — even 404 means *something* is listening). Returns False on
    connection refused / DNS failure / timeout. Kept synchronous because
    doctor itself is synchronous; a tiny stdlib HTTP request avoids
    pulling httpx eagerly into the doctor path.
    """
    import http.client
    import urllib.parse

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False

    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    base_path = parsed.path.rstrip("/")
    for path in ("/v1/models", "/health", "/"):
        conn = None
        try:
            conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
            conn.request("GET", f"{base_path}{path}" if base_path else path)
            conn.getresponse()
            return True
        except (OSError, TimeoutError, http.client.HTTPException, ValueError):
            continue
        finally:
            if conn is not None:
                conn.close()
    return False


def _opencv_unavailable_reason() -> str | None:
    try:
        import cv2
    except ImportError:
        return "opencv (cv2) not installed"
    if not hasattr(cv2, "resize"):
        return "cv2 module is incomplete (missing 'resize')"
    return None


def _paddle_mlx_vlm_status(model: str) -> tuple[bool, str]:
    """Return managed MLX-VLM launch/cache evidence without starting it."""
    import importlib.util
    import shutil

    try:
        package_available = importlib.util.find_spec("mlx_vlm.server") is not None
    except ModuleNotFoundError:
        package_available = False
    if not package_available and shutil.which("uv") is None:
        return False, "launch unavailable (mlx-vlm package and uv runner are both absent)"

    from bibr.local.cli.dry_run import _hf_cache_status

    launch = "installed mlx-vlm package" if package_available else "uv-managed mlx-vlm runner"
    cache_status = _hf_cache_status(model)
    return not cache_status.startswith("damaged"), f"launch: {launch}; model cache: {cache_status}"


def _paddle_vllm_status(model: str) -> tuple[bool, str]:
    """Return vLLM launch/cache evidence without loading Paddle weights."""
    import importlib.util
    import shutil

    package_available = importlib.util.find_spec("vllm") is not None
    uv_available = shutil.which("uv") is not None
    if not package_available and not uv_available:
        return (
            False,
            "launch unavailable; vllm package absent and uv runner unavailable; model cache not checked",
        )

    from bibr.local.cli.dry_run import _hf_cache_status

    launch = "importable vllm package" if package_available else "uv isolated vllm runner"
    cache_status = _hf_cache_status(model)
    return not cache_status.startswith("damaged"), f"launch: {launch}; model cache: {cache_status}"


def _check_paddle_rapid_mlx(backend: str, ok, warn, fail) -> None:  # noqa: ARG001
    """Report Rapid-MLX as a candidate until image OCR smoke proves it."""
    from bibr.local.rapid_mlx import rapid_mlx_install_command, rapid_mlx_unavailable_reason

    unavailable_reason = rapid_mlx_unavailable_reason()
    if unavailable_reason is not None:
        fail(
            f"OCR backend: {backend} — Rapid-MLX executable unavailable ({unavailable_reason})",
            hint=f"Install with: {rapid_mlx_install_command()}",
        )
        return
    warn(
        f"OCR backend: {backend} — Rapid-MLX executable found, but Paddle OCR capability "
        "unverified",
        hint="Requires a real managed startup OCR smoke with an image and Paddle prompt.",
    )


def _check_paddle_http(backend: str, url: str | None, ok, warn) -> None:
    """Check the selected external Paddle server instead of declaring it local-ready."""
    label = f"OCR backend: {backend} (Paddle OCR remote"
    if not url:
        warn(f"{label}: not set)", hint="Set OCR_BASE_URL in .env")
        return
    # Doctor output gets pasted into bug reports: never show a URL's password.
    shown = redact_url_secrets(url)
    if not _probe_ocr_url(url):
        warn(
            f"{label}: {shown} — unreachable)",
            hint="Server may be offline; check OCR_BASE_URL and network",
        )
        return
    ok(f"{label}: {shown})")


def _scan_reading_line(settings, llm_backend: str | None) -> str:
    """Whether local OCR could read a scan on this machine, and if not, what it lacks.

    A run that refuses a scan sends its reader here, so this line must not
    recommend ``--ocr local`` where that cannot start.
    """
    from bibr.ocr.registry import (
        LOCAL_OCR_SETUP_URL,
        automatic_chain_blockers,
        first_startable,
        resolve_backend_candidates,
    )

    candidates = resolve_backend_candidates("paddle", settings, llm_backend=llm_backend)
    runtime = first_startable(candidates)
    if runtime is not None:
        return (
            "Scanned PDFs: add --ocr local to read them with a local model "
            f"({runtime.backend} can start here)"
        )
    blockers = automatic_chain_blockers(settings, llm_backend=llm_backend)
    # Where several programs could read a scan, the page says which one to install here.
    # A run with ``--ocr local`` that cannot start still names what each of them lacks.
    reason = f"{blockers[0].partition(': ')[2].rstrip('.')}. " if len(blockers) == 1 else ""
    return (
        f"Scanned PDFs: local OCR is not set up (optional). {reason}"
        f"Step by step: {LOCAL_OCR_SETUP_URL}"
    )


_VISION_OCR_KEY_HINTS = {
    "gemini": "Set GOOGLE_API_KEY (or LLM_API_KEY) in .env",
    "openai": "Set LLM_API_KEY in .env",
    "anthropic": "Set ANTHROPIC_API_KEY in .env",
}


def _check_ocr_backend(
    ok, warn, fail, *, llm_backend: str | None = None, text_layer: bool = False
) -> None:
    """Probe whether the configured OCR backend is importable and instantiable.

    The check stops short of actually starting a server / loading weights —
    it just verifies the necessary Python deps are present so users don't
    discover ``vllm-mlx not installed`` halfway through their first run.
    ``llm_backend`` is the configured LLM backend as chew resolves it: the
    automatic ``paddle`` chain leaves paddle-vllm out beside a llama.cpp LLM;
    ``text_layer`` is true for a standard run that did not choose an OCR route, which
    reads the PDF text layer whatever ``OCR_BACKEND`` would otherwise resolve to.
    """
    import importlib.util

    from bibr.ocr.registry import TEXT_LAYER_BACKEND

    try:
        from bibr.config import Settings

        backend = TEXT_LAYER_BACKEND if text_layer else Settings.ocr.backend
    except Exception as e:  # noqa: BLE001
        fail(f"OCR config: {e}")
        return

    if backend == TEXT_LAYER_BACKEND:
        ok("OCR backend: text-layer — bibr reads the text that a PDF holds, without an OCR model")
        ok(_scan_reading_line(Settings, llm_backend))
        return
    # OCR_FALLBACK_TO_TEXT_LAYER=auto: an automatic chain that cannot start here
    # is not fatal, since chew and batch then read the text layer instead.
    fallback_auto = (
        backend == "paddle" and getattr(Settings.ocr, "fallback_to_text_layer", "off") == "auto"
    )
    fallback_note = (
        "OCR_FALLBACK_TO_TEXT_LAYER=auto: born-digital PDFs will be read from their text layer; "
        "scanned PDFs need OCR."
    )

    if backend == "paddle-http":
        _check_paddle_http(backend, getattr(Settings, "OCR_BASE_URL", None), ok, warn)
        return
    if backend == "paddle-rapid-mlx":
        _check_paddle_rapid_mlx(backend, ok, warn, fail)
        return
    if backend == "paddle-vllm":
        from bibr.local.cli.run_config import _ocr_candidate_unavailable_reason

        # chew refuses paddle-vllm without a GPU that fits it; say so here too.
        blocker = _ocr_candidate_unavailable_reason(backend)
        if blocker is not None:
            fail(
                f"OCR backend: {backend} — cannot start here: {blocker}",
                hint="Set OCR_BACKEND=local to use the local runtime this machine supports, "
                "or use an external or cloud OCR backend.",
            )
            return
        available, status = _paddle_vllm_status(Settings.ocr.paddle_model)
        reporter = warn if available else fail
        reporter(
            f"OCR backend: {backend} — {status}; Paddle OCR capability unverified",
            hint="Requires managed startup and model smoke before it can be declared ready.",
        )
        return
    if backend == "paddle-sglang":
        from bibr.local.cli.run_config import _ocr_candidate_unavailable_reason

        blocker = _ocr_candidate_unavailable_reason(backend)
        if blocker is not None:
            fail(
                f"OCR backend: {backend} — cannot start here: {blocker}",
                hint="Install SGLang, set OCR_BACKEND=paddle-vllm, or use an external/cloud OCR backend.",
            )
            return
        warn(
            f"OCR backend: {backend} — SGLang runtime found ({Settings.ocr.paddle_model}); "
            "Paddle OCR capability unverified",
            hint="Requires managed startup before it can be declared ready.",
        )
        return
    if backend == "paddle-mlx-vlm":
        from bibr.ocr.registry import resolve_backend_candidates

        candidate = resolve_backend_candidates(backend, Settings)[0]
        available, status = _paddle_mlx_vlm_status(candidate.model)
        reporter = warn if available else fail
        reporter(
            f"OCR backend: {backend} — {status}; Paddle OCR capability unverified",
            hint="Requires managed startup before the fallback can be declared ready.",
        )
        return

    # ``paddle`` is an automatic startup chain, not proof that a particular
    # local engine can OCR. In particular, finding a Rapid-MLX executable does
    # not prove it accepts an image plus the Paddle prompt; only the managed
    # startup smoke can establish that capability. Keep doctor honest and name
    # the managed MLX-VLM fallback rather than declaring the chain ready.
    #
    # A one-candidate chain (Windows, and Linux without a GPU that fits
    # paddle-vllm, where it is glm-llama alone) is checked as that backend
    # below, which looks for llama.cpp exactly as chew's preflight does.
    from bibr.ocr.registry import resolve_backend_candidates

    candidates = (
        resolve_backend_candidates(backend, Settings, llm_backend=llm_backend)
        if backend == "paddle"
        else ()
    )
    if len(candidates) > 1:
        from bibr.local.cli.run_config import _ocr_runtime_blocker

        # chew refuses the run when no candidate can start; so does doctor.
        blocker = _ocr_runtime_blocker(backend, llm_backend=llm_backend)
        if blocker is not None:
            if fallback_auto:
                warn(
                    "OCR backend: paddle (automatic) — no OCR runtime can start here; "
                    "falling back to the PDF text layer",
                    hint=f"{fallback_note}\n{blocker}",
                )
                return
            fail("OCR backend: paddle (automatic) — no OCR runtime can start here", hint=blocker)
            return

        primary = candidates[0]
        if primary.backend == "paddle-vllm":
            _available, status = _paddle_vllm_status(Settings.ocr.paddle_model)
            warn(
                "OCR backend: paddle (automatic) — paddle-vllm primary: "
                f"{status}; Paddle OCR capability unverified",
                hint="Automatic fallback continues to GLM if managed Paddle startup fails.",
            )
            return
        fallback = next(
            (candidate for candidate in candidates if candidate.backend == "paddle-mlx-vlm"),
            None,
        )
        if fallback is None:
            fallback_label = "The automatic chain retains explicit GLM fallback candidates."
        else:
            try:
                package_available = importlib.util.find_spec("mlx_vlm.server") is not None
            except ModuleNotFoundError:
                package_available = False
            if not package_available:
                fallback_label = (
                    f"Managed MLX-VLM fallback: {fallback.backend} ({fallback.model}); "
                    "package unavailable (mlx-vlm is not installed), so its model cache was not checked."
                )
            else:
                from bibr.local.cli.dry_run import _hf_cache_status

                fallback_label = (
                    f"Managed MLX-VLM fallback: {fallback.backend} ({fallback.model}); "
                    f"package available; model cache: {_hf_cache_status(fallback.model)}."
                )
        if primary.backend == "paddle-rapid-mlx":
            from bibr.local.rapid_mlx import rapid_mlx_unavailable_reason

            unavailable_reason = rapid_mlx_unavailable_reason()
            if unavailable_reason is not None:
                warn(
                    "OCR backend: paddle (automatic) — Rapid-MLX executable unavailable "
                    f"({unavailable_reason})",
                    hint=fallback_label,
                )
                return
            warn(
                "OCR backend: paddle (automatic) — Rapid-MLX executable found, "
                "but Paddle OCR capability unverified",
                hint="Requires a real managed startup OCR smoke. " + fallback_label,
            )
            return
        warn(
            f"OCR backend: paddle (automatic) — {primary.backend} package availability and "
            "model-cache readiness are unverified",
            hint=fallback_label,
        )
        return

    # Resolve auto-aliases to a concrete backend on this platform (shared
    # registry table) so the dependency check below inspects the right package.
    from bibr.ocr.registry import resolve_backend_name

    # A one-candidate automatic chain was resolved above with the LLM backend.
    resolved = candidates[0].backend if len(candidates) == 1 else resolve_backend_name(backend)

    label = f"OCR backend: {backend}"
    if resolved != backend:
        label = f"OCR backend: {backend} → {resolved}"

    # Soft issues (e.g. CPU-only llama.cpp) are reported as warnings after the
    # OpenCV check so a broken opencv install still hard-fails first.
    soft_warn: tuple[str, str] | None = None

    # Each backend has a known dependency profile. Check the deps without
    # actually starting any server / loading any model.
    if resolved == "glm-mlx":
        # Disabled outright (bibr.local.ocr.raise_vllm_mlx_ocr_disabled): the
        # vllm-mlx --mllm path emitted corrupted text and leaks memory, so a
        # config that still names it fails here instead of at the first chew.
        from bibr.local.rapid_mlx import rapid_mlx_install_command

        fail(
            f"{label}: the vllm-mlx OCR backend is disabled (it produced corrupted text and "
            "leaks memory on bibr's workload)",
            hint="Use OCR_BACKEND=local (automatic selector) or OCR_BACKEND=glm-rapid-mlx "
            f"({rapid_mlx_install_command()})",
        )
        return
    elif resolved == "glm-rapid-mlx":
        from bibr.local.rapid_mlx import rapid_mlx_install_command, rapid_mlx_unavailable_reason

        unavailable_reason = rapid_mlx_unavailable_reason()
        if unavailable_reason is not None:
            fail(
                f"{label}: rapid-mlx launcher not available ({unavailable_reason})",
                hint=f"Install with: {rapid_mlx_install_command()}",
            )
            return
    elif resolved == "glm-llama":
        from bibr.local.llama_cpp import (
            find_llama_server,
            install_hint,
            probe_gpu_backend,
        )

        prefix = find_llama_server()
        if prefix is None:
            if fallback_auto:
                warn(
                    f"{label}: llama.cpp not installed; falling back to the PDF text layer",
                    hint=f"{fallback_note}\n{install_hint()}",
                )
                return
            fail(
                f"{label}: llama.cpp not installed",
                hint=install_hint(),
            )
            return
        gpu = probe_gpu_backend(prefix)
        if gpu is False:
            soft_warn = (
                f"{label}: llama.cpp looks CPU-only (no CUDA/Metal/Vulkan backend)",
                install_hint(),
            )
        elif gpu is True:
            label = f"{label} (GPU backend detected)"
        else:
            label = f"{label} (llama.cpp found; GPU backend not verified)"
    elif resolved in ("glm-http", "serve-http"):
        # Remote — probe the URL with a short timeout so we catch the case
        # where the OCR host is down or the URL is stale (a misleading green
        # check is worse than a slightly slower doctor).
        ocr_url = getattr(Settings, "OCR_BASE_URL", None)
        if not ocr_url:
            warn(f"{label} (remote: not set)", hint="Set OCR_BASE_URL in .env")
            return
        shown = redact_url_secrets(ocr_url)
        if not _probe_ocr_url(ocr_url):
            warn(
                f"{label} (remote: {shown} — unreachable)",
                hint="Server may be offline; check OCR_BASE_URL and network",
            )
            return
        ok(f"{label} (remote: {shown})")
        return
    elif resolved in ("gemini", "openai", "anthropic"):
        # Vision-LLM OCR — uses the LLM provider keys, resolved the way the
        # OCR client resolves them. Without one every page's OCR call fails.
        import os

        from bibr.local.ocr_cloud import _api_key_for_provider

        # The OpenAI SDK also reads OPENAI_API_KEY from the process environment.
        sdk_key = resolved == "openai" and bool(os.environ.get("OPENAI_API_KEY"))
        if not (_api_key_for_provider(resolved, Settings) or sdk_key):
            fail(f"{label}: no API key", hint=_VISION_OCR_KEY_HINTS[resolved])
            return
        ok(f"{label}")
        return

    # Verify cv2 is functional — a broken opencv install is a common silent
    # failure (layout post-processing crashes mid-run). Only the torch layout
    # path can reach it: transformers' image processor imports cv2, while the
    # ONNX path a core install uses is Pillow/numpy throughout.
    if importlib.util.find_spec("torch") is not None:
        opencv_reason = _opencv_unavailable_reason()
        if opencv_reason is not None:
            fail(
                f"{label}: {opencv_reason}",
                hint=(
                    f"Install with: {extra_hint('torch')}"
                    if "not installed" in opencv_reason
                    else "Reinstall: uv pip install --reinstall opencv-python-headless"
                ),
            )
            return

    if soft_warn is not None:
        msg, hint = soft_warn
        warn(msg, hint=hint)
        return

    ok(label)


def _check_device(ok, warn, fail) -> None:
    """Report the torch device the pipeline will actually use.

    A CUDA GPU that is present but unsupported by the installed torch wheel
    (e.g. Pascal sm_61 with a sm_75+ build) is the one case that must NOT be
    a green check: ``is_available()`` is True, yet every kernel launch would
    crash. The device ladder skips such GPUs; surface that here.
    """
    try:
        from bibr.utils.device import cuda_incompatibility, detect_torch_device

        # Probe the installed module directly, independent of any cached device.
        torch = importlib.import_module("torch")
        reason = cuda_incompatibility()
        device = detect_torch_device()
        if reason is not None:
            warn(
                f"Device: {device} (GPU present but unusable for PyTorch: {reason})",
                hint=(
                    "Layout/NER fall back to CPU automatically. On older cards (e.g. GTX 10-series) "
                    "use --ocr glm-llama and --llm llama-cpp for GPU inference via llama.cpp; "
                    "do not install the gpu/local-cuda extras or try a different PyTorch wheel"
                ),
            )
        elif device == "cuda":
            ok(f"Device: cuda ({torch.cuda.get_device_name(0)})")
        elif device == "mps":
            ok("Device: mps (Apple Silicon)")
        else:
            ok("Device: cpu")
    except ImportError:
        # Core install: bibr's own models run on ONNX Runtime, so report the
        # provider it would pick rather than calling a missing torch a failure.
        # A broken onnxruntime reads as cpu here; the ONNX Runtime check that
        # follows reports it with the repair.
        from bibr.utils.onnx_providers import cuda_provider_available

        device = "cuda" if cuda_provider_available() else "cpu"
        ok(f"Device: {device} (ONNX Runtime)")
    except Exception as e:  # noqa: BLE001
        fail(f"Device: {e}")


def _check_uv(ok, *, platform: str = sys.platform) -> None:
    """Report uv, or what it would be for. A pip install works without it.

    Only the vLLM and MLX-VLM servers come through uv, and their own checks fail when they
    need it. Neither runs on Windows.
    """
    import shutil

    if shutil.which("uv"):
        ok("uv available")
    elif platform != "win32":
        ok("No uv: only the vLLM and MLX-VLM servers need it (https://docs.astral.sh/uv/)")


def _check_native(ok, warn) -> None:
    """Report the state of the optional ``bibr-native`` accelerators, where they are installed."""
    from bibr.utils.native import NOT_INSTALLED, format_status

    level, msg = format_status()
    if msg == NOT_INSTALLED:
        return
    if level == "ok":
        ok(msg)
    else:
        warn(
            msg,
            hint="Rebuild/reinstall bibr-native (uv pip install ./native) or set BIBR_NATIVE=0",
        )


def _check_onnx_runtime(ok, warn, fail) -> None:
    """Report the onnxruntime build that loads (CPU or GPU) and its version.

    bibr's own models run on ONNX Runtime whether or not torch is installed,
    and the device line above reports torch's device when it is. The core
    ``onnxruntime`` and the gpu extra's ``onnxruntime-gpu`` write the same
    ``onnxruntime/`` directory: the build that loads is whichever wheel's
    files were written last, and uninstalling one deletes files the other
    needs. Both states are silent at run time, so they are checked here.
    """
    import shlex

    from rich.markup import escape

    from bibr.utils.onnx_providers import (
        _installed_builds,
        _installed_onnxruntime_version,
        import_onnxruntime,
        onnxruntime_gpu_reinstall_command,
        onnxruntime_repair_hint,
    )

    try:
        ort = import_onnxruntime()
    except ConfigurationError:
        fail(
            "ONNX Runtime: onnxruntime is installed, but its files are missing",
            hint=escape(onnxruntime_repair_hint(lines=True)),
        )
        return
    except ImportError as e:
        installed = _installed_onnxruntime_version()
        if installed is None:
            fail(
                "ONNX Runtime: not installed",
                hint="Reinstall bibr; onnxruntime is a core dependency",
            )
        else:
            # The metadata is there, so reinstalling bibr or `pip install
            # onnxruntime` would change nothing: rewrite the package's files.
            cause = e.__cause__ if isinstance(e.__cause__, ImportError) else e
            fail(
                f"ONNX Runtime: onnxruntime {installed} is installed, but importing it "
                f"failed: {cause}",
                hint=escape(onnxruntime_repair_hint(lines=True)),
            )
        return
    except Exception as e:  # noqa: BLE001 — e.g. a native library that fails to load
        fail(f"ONNX Runtime: {e}")
        return

    try:
        gpu_loaded = "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception as e:  # noqa: BLE001
        fail(f"ONNX Runtime: {e}")
        return
    version = getattr(ort, "__version__", "unknown version")
    if gpu_loaded:
        ok(f"ONNX Runtime: GPU build {version}")
        return

    builds = _installed_builds()
    if builds is not None:
        _cpu_version, gpu_version, installer = builds
        command = onnxruntime_gpu_reinstall_command(
            gpu_version, uv="uv" if installer == "uv" else None
        )
        warn(
            f"ONNX Runtime: CPU build {version} loaded, though onnxruntime-gpu {gpu_version} "
            "is installed; ONNX models run on CPU",
            hint=escape(
                f"Reinstall the GPU build so its files are written last: {shlex.join(command)}"
            ),
        )
        return
    ok(f"ONNX Runtime: CPU build {version}")


def _check_ref_strategies(ok, fail, settings=None) -> None:
    """Doctor check: resolved reference strategies, plus ML deps when needed."""
    import importlib.util

    from bibr.run_mode import describe_ref_strategies, resolve_ref_strategies

    seg_strategy, parse_strategy = resolve_ref_strategies(settings=settings)
    if parse_strategy == "off":
        # No segmentation or parsing runs at all — no deps to verify.
        ok("References: extraction disabled (parse=off)")
        return
    label = f"References: {describe_ref_strategies(seg_strategy, parse_strategy)}"
    from bibr.config import Settings

    torch_missing = importlib.util.find_spec("torch") is None
    text_seg = getattr(Settings, "REF_TEXT_SEG_MODEL_ID", None)
    if seg_strategy == "crf" and torch_missing and not text_seg:
        # The CRF segmenter has no ONNX export; it is a torch-only opt-in.
        fail(
            f"{label}: the crf segmenter is torch-only",
            hint=f"Install with: {extra_hint('torch')}, or set REF_SEG_STRATEGY=geom",
        )
        return
    if parse_strategy == "ner" and torch_missing:
        if Settings.ml.runtime == "torch":
            fail(
                f"{label}: ML_RUNTIME=torch but torch is not installed",
                hint=f"Install with: {extra_hint('torch')}, or set ML_RUNTIME=auto",
            )
            return
        # A core install parses references through the ONNX bundle, which is
        # fetched from the Hub on first use — nothing to verify offline here.
        ok(f"{label} (ONNX Runtime)")
        return
    # The geom segmenter is a bibr-gbm/1 bundle read with numpy, a core
    # dependency: nothing to check before it is fetched.
    ok(label)


def _check_reference_model(ok, fail, settings=None) -> None:
    """Describe optional reference review without claiming an endpoint probe."""
    from bibr.clients.ref_llm import refuse_plaintext_key
    from bibr.config import Settings
    from bibr.run_mode import resolve_ref_strategies

    _, parse_strategy = resolve_ref_strategies(settings=settings)
    settings = settings if settings is not None else Settings
    if parse_strategy == "ref-llm" or (parse_strategy == "ner" and settings.REF_NER_LLM_FALLBACK):
        endpoint, model = settings.REF_LLM_BASE_URL, settings.REF_LLM_MODEL
        if bool(endpoint) != bool(model) or (parse_strategy == "ref-llm" and not endpoint):
            fail(
                "Reference model: incomplete configuration",
                hint="Set both REF_LLM_BASE_URL and REF_LLM_MODEL to the fine-tuned server",
            )
        elif endpoint and model:
            try:
                refuse_plaintext_key(settings)
            except ValueError as e:
                fail(f"Reference model: {e}", hint="Until then, bibr does not call the server")
                return
            ok(
                f"Reference model: {model} configured (reachability and adapter loading unverified); "
                f"automatic NER review={'on' if parse_strategy == 'ner' else 'off'}"
            )
        else:
            ok("Reference model: not configured; local NER only")
    elif settings.REF_LLM_BASE_URL or settings.REF_LLM_MODEL:
        ok("Reference model: configured but not used; automatic NER review=off")


def _check_llm_local_backend(backend: str, model: str, ok, fail) -> None:
    """Report a managed local LLM backend + launcher availability.

    Local backends own their own server, so there is no API key to check.
    The pass/fail verdict is ``bibr chew``'s own preflight (launcher and
    hardware), so doctor refuses exactly what a run would refuse; the lines
    below it only describe how the backend will launch.
    """
    import importlib.util

    from bibr.local.cli.run_config import _local_llm_backend_blocker

    problem = _local_llm_backend_blocker(backend)
    if problem is not None:
        fail(f"LLM backend: {backend} — cannot start here", hint=problem)
        return

    if backend == "vllm" and importlib.util.find_spec("vllm") is None:
        # Honest about the cost: the first chew bootstraps vLLM through uv
        # (several GB), and on Python 3.14 — where the vllm extra installs
        # nothing (it is marked python_version < 3.14) — inside a managed
        # Python 3.13.
        note = "uv-managed vLLM runner; the first run downloads several GB"
        if sys.version_info >= (3, 14):
            note += " into a managed Python 3.13 (the vllm extra installs nothing on Python 3.14)"
        ok(f"LLM backend: {backend} ({note}, model={model})")
        return
    if backend == "llama-cpp":
        from bibr.local.llama_cpp import (
            find_llama_server,
            install_hint,
            probe_gpu_backend,
        )

        # Found: the blocker check above refused a missing server.
        prefix = find_llama_server()
        gpu = probe_gpu_backend(prefix)
        if gpu is False:
            # Soft: binary is present but will crawl on CPU. Doctor's ok/fail
            # API has no warn channel here, so encode the upgrade path in the
            # status line (install_hint is also on the OCR glm-llama check).
            ok(
                f"LLM backend: {backend} (CPU-only llama.cpp, model={model}) — "
                f"very slow; {install_hint()}"
            )
            return
        if gpu is True:
            ok(f"LLM backend: {backend} (GPU, managed local server, model={model})")
            return
    ok(f"LLM backend: {backend} (managed local server, model={model})")


def _llm_connection_hint(settings) -> str:
    """What to check when the LLM connection test fails, for the configured endpoint."""
    provider = settings.llm.provider
    model = settings.llm.model
    if provider == "ollama":
        url = redact_url_secrets(settings.llm.ollama_base_url)
        return f"Check that Ollama is running at {url} and has the model (ollama pull {model})"
    if provider == "openai" and settings.llm.base_url:
        url = redact_url_secrets(settings.llm.base_url)
        return f"Check that the server at {url} is running and serves {model}"
    return "Check your API key, the model name and your network connection"


def _redact_llm_keys(text: str, settings) -> str:
    """Mask every configured LLM key in ``text``, plus anything key-shaped."""
    from bibr.utils.redact import redact_key, scrub_secrets

    for key in (
        settings.llm.api_key,
        settings.GOOGLE_API_KEY,
        settings.ANTHROPIC_API_KEY,
        settings.GROQ_API_KEY,
    ):
        text = redact_key(text, key or "")
    return scrub_secrets(text)


def _check_llm_connection(settings, console, ok, fail) -> None:
    """Ping the configured LLM provider once to confirm the key, endpoint and model work.

    The request goes through :func:`bibr.clients.llm.ping_llm`, the provider
    adapter extraction uses, so doctor tests what ``bibr chew`` will send.

    On failure the raw SDK exception is redacted before display: google-genai and
    other SDKs frequently embed ``?key=<API_KEY>`` in exception URLs, and doctor
    output is routinely pasted into bug reports (audit M2). A public plain-HTTP
    ``base_url`` fails the check without sending the key, as the pipeline would
    refuse it.
    """
    from bibr.clients.llm import ping_llm
    from bibr.config import snapshot_settings

    # The client's retry logger repeats the provider's raw error body for each
    # attempt; the one line below is the report.
    retry_log = logging.getLogger("instructor")
    retry_level = retry_log.level
    retry_log.setLevel(logging.CRITICAL)
    try:
        with console.status(f"  [dim]contacting {settings.llm.provider}…[/dim]"):
            ping_llm(snapshot_settings(settings))
        ok("LLM connection OK")
    except Exception as e:
        fail(
            f"LLM connection failed: {_provider_message(_redact_llm_keys(str(e), settings))}",
            hint=_llm_connection_hint(settings),
        )
    finally:
        retry_log.setLevel(retry_level)


_ERROR_BODY_MESSAGE = re.compile(r"""['"]message['"]:\s*(['"])(?P<message>.+?)\1\s*[,}]""")


def _provider_message(text: str) -> str:
    """The provider's own sentence from an SDK error that quotes the whole response body.

    ``400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'API key not valid…', …}}``
    becomes ``400 INVALID_ARGUMENT: API key not valid…``; anything else is returned as it is.
    """
    found = _ERROR_BODY_MESSAGE.search(text)
    if found is None:
        return text
    head = text[: text.find("{")].strip(" .:") if "{" in text else ""
    return f"{head}: {found['message']}" if head else found["message"]


def _check_model_settings(ok, warn) -> None:
    """Name the models that are not this version's own, and where they are set.

    A name or a commit that was the default of an earlier bibr is a warning: an
    update brings better models, and a settings file from before it keeps the
    old one. Any other one is the user's choice and is only listed.
    """
    from bibr.config_cli import format_value, resolve_provenance
    from bibr.config_introspect import iter_setting_docs
    from bibr.utils.model_overrides import (
        FORMER_DEFAULTS,
        FORMER_REVISIONS,
        MODEL_SETTINGS,
        REVISION_SETTINGS,
    )

    names = {
        "LAYOUT_ONNX_MODEL_ID",
        "OCR_FORMULA_SPECIALIST_MODEL_ID",
        *FORMER_DEFAULTS,
        *REVISION_SETTINGS,
        *(spec.env for spec in MODEL_SETTINGS),
    }
    chosen: list[str] = []
    outdated = False
    for doc in iter_setting_docs():
        if doc.env_name not in names:
            continue
        found = resolve_provenance(doc)
        own = doc.default_repr.strip('"')
        if found.tier == "default" or found.value == own:
            continue
        if not found.value:
            chosen.append(f"{doc.env_name} (off)")
        elif found.value in FORMER_DEFAULTS.get(doc.env_name, FORMER_REVISIONS):
            outdated = True
            remedy = (
                f"Remove the line from {found.path}"
                if found.tier == "dotenv"
                else "Unset it in your environment"
            )
            warn(
                f"{doc.env_name}={found.value} is the model of an earlier bibr",
                hint=f"{remedy} to use this version's own"
                + ("" if doc.env_name in REVISION_SETTINGS else f", {own}"),
            )
        else:
            chosen.append(f"{doc.env_name}={format_value(doc, found.value)}")
    if chosen:
        ok(f"Models: bibr's own, except {', '.join(chosen)}")
    elif not outdated:
        ok("Models: bibr's own")


def _check_models_here(ok, warn) -> None:
    """Say how many of the models are on this computer, as ``bibr models`` counts them."""
    from bibr.local.cli import dry_run, models
    from bibr.utils.hf_cache import FETCH_MODELS_HINT, hub_offline

    try:
        rows = models.setup_rows()
    except Exception:  # noqa: BLE001 — the checks above judge the settings; this only counts
        return
    damaged = [row for row in rows if dry_run.is_damaged(row)]
    if damaged:
        names = ", ".join(label for label, *_ in damaged[:5])
        verb = "is" if len(damaged) == 1 else "are"
        hint = (
            "Turn HF_HUB_OFFLINE off and run: bibr models download"
            if hub_offline()
            else "Re-fetch with: bibr models download"
        )
        warn(f"{len(damaged)} of {len(rows)} models {verb} damaged ({names})", hint=hint)
        return
    missing = sum(dry_run.is_missing(row) for row in rows)
    unknown = sum(dry_run.is_unknown(row) for row in rows)
    if unknown and not missing:
        warn(
            f"{unknown} of {len(rows)} models could not be checked in the Hugging Face cache",
            hint="Run bibr models to inspect the local cache",
        )
        return
    if not missing:
        off = "; downloads are off (HF_HUB_OFFLINE)" if hub_offline() else ""
        ok(f"All {len(rows)} models are on this computer{off}")
        return
    count = (
        f"{missing} of {len(rows)} models {'is' if missing == 1 else 'are'} not on this computer"
    )
    if hub_offline():
        warn(f"{count}, and HF_HUB_OFFLINE is set", hint=FETCH_MODELS_HINT)
        return
    ok(
        f"{count} yet; bibr fetches {'it' if missing == 1 else 'each'} when a paper first needs it "
        "(bibr models lists them)"
    )


def _check_redis(ok, warn) -> None:
    """Check a configured Redis. ``bibr serve`` and shared rate limits can use one."""
    from urllib.parse import urlsplit

    from bibr.config import Settings

    url, password = Settings.redis.url, Settings.redis.password
    if not url:
        return
    try:
        password_in_url = urlsplit(url).password
    except ValueError:
        warn("Redis: REDIS_URL cannot be read", hint="Write it as redis://host:6379/0")
        return
    # A production server asks for REDIS_PASSWORD itself (validate_production_settings).
    if password or (password_in_url and Settings.ENVIRONMENT != "production"):
        ok(f"Redis: configured ({redact_url_secrets(url.split('@')[-1])})")
    else:
        found = "REDIS_PASSWORD is not set" if password_in_url else "no password"
        warn(f"Redis: configured ({found})", hint="Set REDIS_PASSWORD for production")


def _check_run_mode(settings, backend_setting: str, ok, fail) -> str | None:
    """Report the run mode a plain ``bibr chew`` would take, and why; ``None`` if it can't be told."""
    from bibr.ocr.registry import TEXT_LAYER_BACKEND, ocr_route_chosen
    from bibr.run_mode import llm_configured, resolve_mode

    try:
        mode = resolve_mode(settings, None, backend_setting)
        configured = settings.pipeline.mode
        llm_ready = llm_configured(settings, backend_setting)
    except Exception as e:  # noqa: BLE001 — a bad PIPELINE_MODE is a failed check, not a crash
        fail(f"Mode: {e}", hint="Set PIPELINE_MODE to standard, xl or auto")
        return None
    if configured == "auto":
        why = (
            "auto: a model or API key is configured"
            if llm_ready
            else "auto: no model or API key is configured"
        )
    elif "mode" in settings.pipeline.model_fields_set:
        why = f"PIPELINE_MODE={configured}"
    else:
        why = "default"
    if mode == "standard":
        # A chosen OCR route can send page images to a provider's LLM.
        what = (
            "local metadata extraction, no LLM checks"
            if ocr_route_chosen(settings)
            else "local models only, no LLM calls"
        )
        ok(f"Mode: standard ({why}); {what} (pass --xl for OCR + LLM)")
    else:
        ocr = "" if settings.ocr.backend == TEXT_LAYER_BACKEND else "OCR and "
        ok(f"Mode: xl ({why}); adds {ocr}the configured LLM for uncertain fields")
    return mode


def _check_python(ok, fail) -> None:
    version = sys.version_info[:3]
    label = "Python " + ".".join(map(str, version))
    if (3, 11, 5) <= version < (3, 15):
        ok(label)
    else:
        fail(label, hint="bibr requires Python 3.11.5 through 3.14")


def _run_doctor() -> None:
    """Validate the bibr setup and print a diagnostic report."""
    from rich.console import Console

    console = Console()
    counts = {"ok": 0, "warn": 0, "fail": 0}

    def ok(msg: str) -> None:
        counts["ok"] += 1
        ui.ok(console, msg)

    def warn(msg: str, hint: str = "") -> None:
        counts["warn"] += 1
        ui.warn(console, msg, hint=hint)

    def fail(msg: str, hint: str = "") -> None:
        counts["fail"] += 1
        ui.fail(console, msg, hint=hint)

    ui.brand_header(console, "bibr doctor", subtitle="validating your bibr setup")

    # --- Environment (Settings-free) ----------------------------------------
    ui.section(console, "Environment")

    _check_python(ok, fail)

    _check_uv(ok)

    # --- Configuration -------------------------------------------------------
    ui.section(console, "Configuration")

    # Settings load ~/.bibr/.env, then ./.env (or BIBR_ENV_FILE's list), so
    # name the files actually read. None at all is fine when the environment
    # carries the configuration; the checks below judge the settings.
    import bibr.config

    if bibr.config.dotenv_disabled():
        ok(".env files ignored (BIBR_DISABLE_DOTENV); settings come from the environment")
    elif env_files := bibr.config.dotenv_files_present():
        ok(".env: " + ", ".join(str(path) for path in env_files))
    else:
        # Not a warning: bibr runs on its defaults, and nothing is missing.
        ok(
            "No .env file: settings come from the environment and bibr's defaults "
            "(bibr setup writes one)"
        )

    # Settings validity — a bad .env value would otherwise crash every check
    # below on first access. Surface it as a failed check (naming the env
    # var(s) + allowed values) and keep running the Settings-free diagnostics.
    from bibr.exceptions import InputValidationError
    from bibr.local.pipeline import LOCAL_LLM_BACKENDS, resolve_llm_backend

    settings = bibr.config.Settings
    config_ok = True
    backend_setting = "cloud"
    try:
        backend_setting = settings.llm.backend
    except ConfigurationError as e:
        config_ok = False
        for problem in e.problems or [str(e)]:
            fail(
                f"Config: {problem}", hint="Fix it in your .env or environment, then re-run doctor"
            )

    # --- Mode (standard runs on the local models alone; xl uses the LLM) ------
    mode = None
    if config_ok:
        ui.section(console, "Mode")
        mode = _check_run_mode(settings, backend_setting, ok, fail)

    # --- LLM (provider + key, or managed local backend; needs Settings) ------
    llm_backend: str | None = None
    if config_ok:
        ui.section(console, "LLM")
        try:
            # Resolve ``local`` to the backend chew would start on this machine.
            llm_backend = resolve_llm_backend(backend_setting)
        except InputValidationError as e:
            fail(f"LLM backend: {e}", hint="Fix LLM_BACKEND in your .env or environment")

    if mode == "standard":
        # A standard run makes no LLM call, so a missing key or an unreachable
        # server is not a failure of the setup; the Mode line above says why.
        ok("LLM: not used in standard mode (no provider or key checked)")
    elif llm_backend is None:
        pass
    elif llm_backend in LOCAL_LLM_BACKENDS:
        # Managed local server: report backend + model, check the launcher and
        # hardware, and skip the provider key + connection tests below
        # (nothing to reach yet).
        _check_llm_local_backend(llm_backend, _managed_llm_model(llm_backend, settings), ok, fail)
    else:
        # The same credential check chew runs before any work: the provider
        # adapter builds its client (LLM_API_KEY or the provider's own key; an
        # OpenAI-compatible server with LLM_BASE_URL needs none).
        from bibr.clients.llm import preflight_credentials

        provider = settings.llm.provider
        try:
            preflight_credentials()
        except Exception as e:  # noqa: BLE001 — missing key, unknown provider or SDK
            message = _redact_llm_keys(str(e), settings)
            fail(
                f"LLM provider: {provider} — {message}",
                # A missing or unsupported SDK names its own install command.
                hint=(
                    "Until then, bibr does not send the key"
                    if message.startswith("Refusing to send")
                    else "Install the package the message names"
                    if "install" in message.lower() and "key" not in message.lower()
                    else "Run bibr setup or set the key in .env"
                ),
            )
            fail("LLM connection: skipped", hint="Fix the LLM provider first")
        else:
            ok(f"LLM provider: {provider} ({settings.llm.model})")
            # The one check that can take seconds, so it gets a spinner.
            _check_llm_connection(settings, console, ok, fail)

    # --- OCR (needs Settings) -------------------------------------------------
    if config_ok:
        ui.section(console, "OCR")
        # A standard run starts no LLM server, so its OCR chain is the cloud one, and
        # with no OCR route chosen it reads the PDF text layer.
        from bibr.ocr.registry import ocr_route_chosen

        standard = mode == "standard"
        _check_ocr_backend(
            ok,
            warn,
            fail,
            llm_backend="cloud" if standard else llm_backend,
            text_layer=standard and not ocr_route_chosen(settings),
        )

    # --- Models ---------------------------------------------------------------
    if config_ok:
        ui.section(console, "Models")
        _check_model_settings(ok, warn)
        _check_models_here(ok, warn)

    # --- Pipeline -------------------------------------------------------------
    ui.section(console, "Pipeline")
    _check_device(ok, warn, fail)
    _check_onnx_runtime(ok, warn, fail)
    _check_native(ok, warn)
    if config_ok:
        from bibr.run_mode import standard_settings

        ref_settings = standard_settings(settings) if mode == "standard" else None
        _check_ref_strategies(ok, fail, ref_settings)
        _check_reference_model(ok, fail, ref_settings)

    # --- Services --------------------------------------------------------------
    if config_ok and settings.redis.url:
        ui.section(console, "Services")
        _check_redis(ok, warn)

    # --- Summary ---------------------------------------------------------------
    console.print()
    ui.rule(console)
    parts = [f"[green]{counts['ok']} ok[/green]"]
    if counts["warn"]:
        n = counts["warn"]
        parts.append(f"[yellow]{n} warning{'s' if n != 1 else ''}[/yellow]")
    if counts["fail"]:
        parts.append(f"[red]{counts['fail']} failed[/red]")
    sep = f" [dim]{ui.SEP}[/dim] "
    console.print(f"  {sep.join(parts)}")

    if counts["fail"]:
        console.print("  [dim]Fix the failing checks above, then re-run bibr doctor.[/dim]")
        sys.exit(1)

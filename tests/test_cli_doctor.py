"""Tests for ``bibr doctor`` check helpers."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest


class _Recorder:
    """Collects ok/warn/fail calls the way ``_run_doctor`` closures would."""

    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []

    def ok(self, msg: str) -> None:
        self.calls.append(("ok", msg, ""))

    def warn(self, msg: str, hint: str = "") -> None:
        self.calls.append(("warn", msg, hint))

    def fail(self, msg: str, hint: str = "") -> None:
        self.calls.append(("fail", msg, hint))


@pytest.mark.parametrize(
    ("version", "status"),
    [((3, 11, 4), "fail"), ((3, 11, 5), "ok"), ((3, 14, 1), "ok"), ((3, 15, 0), "fail")],
)
def test_doctor_checks_python_patch_and_upper_bound(monkeypatch, version, status):
    from bibr.local.cli.doctor import _check_python

    rec = _Recorder()
    monkeypatch.setattr(sys, "version_info", version)
    _check_python(rec.ok, rec.fail)

    assert rec.calls[0][0] == status
    if status == "fail":
        assert "3.11.5 through 3.14" in rec.calls[0][2]


@pytest.mark.parametrize("endpoint,model", [("http://reference.test/v1", None), (None, "trained")])
def test_reference_model_doctor_rejects_partial_configuration(monkeypatch, endpoint, model):
    from bibr.config import Settings
    from bibr.local.cli.doctor import _check_reference_model

    monkeypatch.setattr(Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(Settings, "REF_NER_LLM_FALLBACK", True)
    monkeypatch.setattr(Settings, "REF_LLM_BASE_URL", endpoint)
    monkeypatch.setattr(Settings, "REF_LLM_MODEL", model)
    rec = _Recorder()
    _check_reference_model(rec.ok, rec.fail)
    assert rec.calls[0][0] == "fail"
    assert "both REF_LLM_BASE_URL and REF_LLM_MODEL" in rec.calls[0][2]


def test_reference_model_doctor_does_not_claim_adapter_probe(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli.doctor import _check_reference_model

    monkeypatch.setattr(Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(Settings, "REF_NER_LLM_FALLBACK", True)
    monkeypatch.setattr(Settings, "REF_LLM_BASE_URL", "http://reference.test/v1")
    monkeypatch.setattr(Settings, "REF_LLM_MODEL", "trained")
    rec = _Recorder()
    _check_reference_model(rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "unverified" in rec.calls[0][1]
    assert "automatic NER review=on" in rec.calls[0][1]


def test_reference_model_doctor_refuses_a_key_over_public_http(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli.doctor import _check_reference_model

    monkeypatch.setattr(Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(Settings, "REF_NER_LLM_FALLBACK", True)
    monkeypatch.setattr(Settings, "REF_LLM_BASE_URL", "http://ref.example.org/v1")
    monkeypatch.setattr(Settings, "REF_LLM_MODEL", "trained")
    monkeypatch.setattr(Settings, "REF_LLM_API_KEY", "ref-key-placeholder")
    monkeypatch.setattr(Settings.llm, "allow_insecure_http", False)
    rec = _Recorder()
    _check_reference_model(rec.ok, rec.fail)
    assert [status for status, _msg, _hint in rec.calls] == ["fail"]
    assert "over plain HTTP to the public host 'ref.example.org'" in rec.calls[0][1]


def _run_check_device(rec: _Recorder) -> None:
    from bibr.local.cli import _check_device

    _check_device(rec.ok, rec.warn, rec.fail)


def test_check_device_warns_on_incompatible_gpu():
    """Present-but-unusable GPU must be a yellow warn with the reason, not a green ok."""
    pytest.importorskip("torch")
    rec = _Recorder()
    reason = "NVIDIA GeForce GTX 1060 6GB is sm_61; this PyTorch build supports sm_75+"
    with (
        mock.patch("bibr.utils.device.cuda_incompatibility", return_value=reason),
        mock.patch("bibr.utils.device.detect_torch_device", return_value="cpu"),
    ):
        _run_check_device(rec)

    assert len(rec.calls) == 1
    status, msg, hint = rec.calls[0]
    assert status == "warn"
    assert msg.startswith("Device: cpu")  # reports the device actually selected
    assert "GPU present but unusable" in msg
    assert reason in msg  # says exactly why the GPU was skipped
    assert "glm-llama" in hint  # points at llama.cpp path for older cards
    assert "PyTorch" in msg or "falls back" in hint.lower() or "CPU" in hint


def test_check_device_ok_on_compatible_gpu():
    pytest.importorskip("torch")
    rec = _Recorder()
    with (
        mock.patch("bibr.utils.device.cuda_incompatibility", return_value=None),
        mock.patch("bibr.utils.device.detect_torch_device", return_value="cuda"),
        mock.patch("torch.cuda.get_device_name", return_value="NVIDIA RTX 4090"),
    ):
        _run_check_device(rec)

    assert rec.calls == [("ok", "Device: cuda (NVIDIA RTX 4090)", "")]


def test_check_device_ok_on_plain_cpu():
    """No GPU at all is still a green ok — CPU is a supported configuration."""
    pytest.importorskip("torch")
    rec = _Recorder()
    with (
        mock.patch("bibr.utils.device.cuda_incompatibility", return_value=None),
        mock.patch("bibr.utils.device.detect_torch_device", return_value="cpu"),
    ):
        _run_check_device(rec)

    assert rec.calls == [("ok", "Device: cpu", "")]


def test_opencv_runtime_reason_reports_incomplete_cv2(monkeypatch):
    from bibr.local.cli import _opencv_unavailable_reason

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())

    reason = _opencv_unavailable_reason()

    assert reason == "cv2 module is incomplete (missing 'resize')"


def test_probe_ocr_url_rejects_non_http_scheme(monkeypatch):
    """Doctor must not hand file:// or other local schemes to the HTTP probe."""
    import http.client

    from bibr.local.cli import _probe_ocr_url

    connector = mock.Mock(side_effect=AssertionError("HTTP connection must not be opened"))
    monkeypatch.setattr(http.client, "HTTPConnection", connector)
    monkeypatch.setattr(http.client, "HTTPSConnection", connector)

    assert _probe_ocr_url("file:///etc/passwd") is False


def test_check_llm_local_backend_vllm_ok_with_uv():
    """A managed local backend reports the backend + model, not an API-key check."""
    import importlib.util
    import shutil

    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=None),
        mock.patch.object(shutil, "which", return_value="/usr/bin/uv"),
        mock.patch("bibr.local.llm_models.detect_hardware", return_value=("cuda", 24.0)),
    ):
        _check_llm_local_backend("vllm", "org/model", rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "vllm" in rec.calls[0][1]
    assert "org/model" in rec.calls[0][1]


def test_check_llm_local_backend_vllm_uv_runner_is_honest_about_python_314(monkeypatch):
    """No vllm package on 3.14: the extra installs nothing, so say what will happen."""
    import importlib.util
    import shutil
    import sys

    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    monkeypatch.setattr(sys, "version_info", (3, 14, 0, "final", 0))
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=None),
        mock.patch.object(shutil, "which", return_value="/usr/bin/uv"),
        mock.patch("bibr.local.llm_models.detect_hardware", return_value=("cuda", 24.0)),
    ):
        _check_llm_local_backend("vllm", "org/model", rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "several GB" in rec.calls[0][1]
    assert "Python 3.13" in rec.calls[0][1]
    assert "installs nothing" in rec.calls[0][1]
    assert "uv sync --extra vllm" not in rec.calls[0][1]


def test_check_llm_local_backend_vllm_missing_launcher():
    """No vllm package and no uv → red fail with an install hint (no API key)."""
    import importlib.util
    import shutil

    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=None),
        mock.patch.object(shutil, "which", return_value=None),
        mock.patch("bibr.local.llm_models.detect_hardware", return_value=("cuda", 24.0)),
    ):
        _check_llm_local_backend("vllm", "org/model", rec.ok, rec.fail)
    assert rec.calls == [
        (
            "fail",
            "LLM backend: vllm — cannot start here",
            "vllm backend selected but neither the 'vllm' package nor 'uv' is available. "
            "Install uv (https://astral.sh/uv) to run vLLM in an isolated environment.",
        )
    ]


def test_check_llm_local_backend_refuses_vllm_without_a_gpu():
    """chew refuses vLLM on a host with no NVIDIA GPU or Apple Silicon; doctor must too."""
    import importlib.util
    import shutil

    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=None),
        mock.patch.object(shutil, "which", return_value="/usr/bin/uv"),
        mock.patch("bibr.local.llm_models.detect_hardware", return_value=(None, None)),
    ):
        _check_llm_local_backend("vllm", "org/model", rec.ok, rec.fail)
    assert rec.calls == [
        (
            "fail",
            "LLM backend: vllm — cannot start here",
            "--llm local needs an NVIDIA GPU (vLLM) or Apple Silicon (vllm-mlx); neither was "
            "detected. Use --llm cloud (hosted API) or run a local Ollama server "
            "(LLM_PROVIDER=ollama, LLM_BACKEND=cloud).",
        )
    ]


def test_check_llm_local_backend_vllm_mlx_missing():
    import importlib.util

    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch.object(importlib.util, "find_spec", return_value=None),
        mock.patch("bibr.local.llm_models.detect_hardware", return_value=("mlx", 32.0)),
    ):
        _check_llm_local_backend("vllm-mlx", "org/model", rec.ok, rec.fail)
    assert rec.calls[0][0] == "fail"
    assert "vllm-mlx" in rec.calls[0][1]
    assert rec.calls[0][2].startswith("vllm-mlx backend selected but not installed")


def test_check_llm_local_backend_vllm_mlx_stale_namespace_fails(monkeypatch):
    """A leftover ``vllm_mlx`` directory is not a runnable vllm-mlx install."""
    import importlib.metadata
    import importlib.util

    from bibr.local.cli import _check_llm_local_backend

    def fake_find_spec(name):
        if name == "vllm_mlx":
            return object()
        if name == "vllm_mlx.server":
            return None
        return None

    def fake_version(name):
        if name == "vllm-mlx":
            raise importlib.metadata.PackageNotFoundError(name)
        return "0"

    rec = _Recorder()
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("mlx", 32.0))

    _check_llm_local_backend("vllm-mlx", "org/model", rec.ok, rec.fail)

    assert rec.calls[0][0] == "fail"
    assert "vllm-mlx" in rec.calls[0][1]


def test_check_ocr_backend_glm_mlx_stale_namespace_fails(monkeypatch):
    """The OCR doctor check must reject incomplete vllm-mlx installs too."""
    import importlib.metadata
    import importlib.util

    import bibr.config
    from bibr.local.cli import _check_ocr_backend

    def fake_find_spec(name):
        if name == "vllm_mlx":
            return object()
        if name == "vllm_mlx.server":
            return None
        return None

    def fake_version(name):
        if name == "vllm-mlx":
            raise importlib.metadata.PackageNotFoundError(name)
        return "0"

    rec = _Recorder()
    monkeypatch.setattr(bibr.config.Settings.ocr, "backend", "glm-mlx")
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "fail"
    assert "vllm-mlx" in rec.calls[0][1]


def _pin_apple_silicon_paddle_chain(monkeypatch) -> None:
    """Make the ``paddle`` automatic chain resolve as it does on Apple Silicon.

    ``resolve_backend_candidates`` branches on the host platform, so without
    this the Rapid-MLX assertions below only hold on darwin/arm64 and fail on a
    Linux CI runner (which resolves ``paddle-vllm`` first). Mirrors what
    ``test_check_automatic_linux_paddle_uses_vllm_package_runner_cache_status``
    does for the Linux chain.
    """
    from bibr.ocr.registry import OcrBackendCandidate

    monkeypatch.setattr(
        "bibr.ocr.registry.resolve_backend_candidates",
        lambda backend, settings, **_: (
            OcrBackendCandidate("paddle-rapid-mlx", "PaddlePaddle/PaddleOCR-VL-1.6", "paddle"),
            OcrBackendCandidate("paddle-mlx-vlm", "PaddlePaddle/PaddleOCR-VL-1.6", "paddle"),
            OcrBackendCandidate("glm-rapid-mlx", "THUDM/GLM-OCR", "glm"),
            OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),
        ),
    )


def test_check_ocr_backend_paddle_rapid_candidate_is_unverified_not_ready(monkeypatch):
    """An executable alone cannot prove Paddle image OCR works through Rapid-MLX."""
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle")
    _pin_apple_silicon_paddle_chain(monkeypatch)
    monkeypatch.setattr("bibr.local.rapid_mlx.rapid_mlx_unavailable_reason", lambda: None)
    # doctor calls its own module-level helper, so patching the re-export on
    # bibr.local.cli is a no-op here (same reason as in
    # test_check_ocr_backend_glm_llama_vulkan_on_nvidia_warns).
    monkeypatch.setattr("bibr.local.cli.doctor._opencv_unavailable_reason", lambda: None)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "capability unverified" in rec.calls[0][1]
    assert "startup OCR smoke" in rec.calls[0][2]
    assert "MLX-VLM fallback" in rec.calls[0][2]


def test_check_ocr_backend_paddle_reports_rapid_executable_failure_separately(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle")
    _pin_apple_silicon_paddle_chain(monkeypatch)
    monkeypatch.setattr(
        "bibr.local.rapid_mlx.rapid_mlx_unavailable_reason",
        lambda: "'rapid-mlx' was not found or is not executable",
    )
    monkeypatch.setattr("bibr.local.cli.doctor._opencv_unavailable_reason", lambda: None)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "executable unavailable" in rec.calls[0][1]
    assert "MLX-VLM fallback" in rec.calls[0][2]


def test_check_explicit_paddle_rapid_mlx_never_claims_ready_without_smoke(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle-rapid-mlx")
    monkeypatch.setattr("bibr.local.rapid_mlx.rapid_mlx_unavailable_reason", lambda: None)
    monkeypatch.setattr("bibr.local.cli.doctor._opencv_unavailable_reason", lambda: None)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "capability unverified" in rec.calls[0][1]
    assert "startup OCR smoke" in rec.calls[0][2]


def test_check_explicit_paddle_http_probes_the_configured_remote_url(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle-http")
    monkeypatch.setattr(Settings, "OCR_BASE_URL", "http://ocr.example", raising=False)
    # doctor calls its own module-level probe, so patching the re-export on
    # bibr.local.cli is a no-op (the real stdlib probe would run against
    # http://ocr.example and the expected 'warn' would come only from DNS).
    monkeypatch.setattr("bibr.local.cli.doctor._probe_ocr_url", lambda url: False)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "Paddle OCR" in rec.calls[0][1]
    assert "unreachable" in rec.calls[0][1]


def test_check_explicit_paddle_http_stub_controls_the_verdict(monkeypatch):
    """Pin the patch target: doctor reads its own module-level probe.

    Patching the ``bibr.local.cli`` re-export must not change the verdict
    (it never reaches the code under test); patching
    ``bibr.local.cli.doctor._probe_ocr_url`` must. A stubbed reachable probe
    reports 'ok' without touching the network (the socket guard fails the
    test if the real probe runs).
    """
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle-http")
    monkeypatch.setattr(Settings, "OCR_BASE_URL", "http://ocr.example", raising=False)
    monkeypatch.setattr("bibr.local.cli._probe_ocr_url", lambda url: True)
    monkeypatch.setattr("bibr.local.cli.doctor._probe_ocr_url", lambda url: False)

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "unreachable" in rec.calls[0][1]

    rec2 = _Recorder()
    monkeypatch.setattr("bibr.local.cli.doctor._probe_ocr_url", lambda url: True)

    _check_ocr_backend(rec2.ok, rec2.warn, rec2.fail)

    assert rec2.calls[0][0] == "ok"
    assert "http://ocr.example" in rec2.calls[0][1]


def test_check_explicit_paddle_mlx_vlm_reports_launch_and_cache_state(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle-mlx-vlm")
    monkeypatch.setattr(
        "bibr.local.cli.doctor._paddle_mlx_vlm_status",
        lambda model: (False, "launch unavailable; model cache not checked"),
    )

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "fail"
    assert "launch unavailable" in rec.calls[0][1]
    assert "capability unverified" in rec.calls[0][1]


def test_check_explicit_paddle_vllm_reports_uv_runner_and_cache_without_green(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle-vllm")
    monkeypatch.setattr(
        "bibr.local.cli.run_config._ocr_candidate_unavailable_reason", lambda backend: None
    )
    monkeypatch.setattr(
        "bibr.local.cli.doctor._paddle_vllm_status",
        lambda model: (True, "launch: uv isolated vllm runner; model cache: cached"),
    )

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "uv isolated vllm runner" in rec.calls[0][1]
    assert "model cache: cached" in rec.calls[0][1]
    assert "capability unverified" in rec.calls[0][1]


def test_check_automatic_linux_paddle_uses_vllm_package_runner_cache_status(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend
    from bibr.ocr.registry import OcrBackendCandidate

    rec = _Recorder()
    monkeypatch.setattr(Settings.ocr, "backend", "paddle")
    monkeypatch.setattr(
        "bibr.ocr.registry.resolve_backend_candidates",
        lambda backend, settings, **_: (
            OcrBackendCandidate("paddle-vllm", "PaddlePaddle/PaddleOCR-VL-1.6", "paddle"),
            OcrBackendCandidate("glm-llama", "THUDM/GLM-OCR", "glm"),
        ),
    )
    monkeypatch.setattr(
        "bibr.local.cli.doctor._paddle_vllm_status",
        lambda model: (False, "launch unavailable; package absent; model cache not checked"),
    )
    # paddle-vllm cannot launch, but the glm-llama fallback can, so the chain
    # still starts and doctor describes the primary instead of failing.
    monkeypatch.setattr(
        "bibr.local.cli.run_config._ocr_candidate_unavailable_reason",
        lambda backend: "vllm is not installed" if backend == "paddle-vllm" else None,
    )

    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls[0][0] == "warn"
    assert "paddle-vllm" in rec.calls[0][1]
    assert "package absent" in rec.calls[0][1]
    assert "model cache not checked" in rec.calls[0][1]


def test_preflight_local_backend_vllm_mlx_stale_namespace_fails(monkeypatch):
    """The chew preflight should stop before pipeline startup in this state."""
    import importlib.metadata
    import importlib.util

    from bibr.local.cli import _preflight_local_backend

    def fake_find_spec(name):
        if name == "vllm_mlx":
            return object()
        if name == "vllm_mlx.server":
            return None
        return None

    def fake_version(name):
        if name == "vllm-mlx":
            raise importlib.metadata.PackageNotFoundError(name)
        return "0"

    monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("mlx", 32.0))
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    msg = _preflight_local_backend("vllm-mlx")

    assert msg is not None
    assert "vllm-mlx backend selected" in msg


def test_check_llm_local_backend_llama_cpp():
    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch("bibr.local.llama_cpp.find_llama_server", return_value=["llama", "serve"]),
        mock.patch("bibr.local.llama_cpp.probe_gpu_backend", return_value=None),
    ):
        _check_llm_local_backend("llama-cpp", "org/model:Q4", rec.ok, rec.fail)
    assert rec.calls == [
        ("ok", "LLM backend: llama-cpp (managed local server, model=org/model:Q4)", "")
    ]


def test_check_llm_local_backend_llama_cpp_gpu():
    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch("bibr.local.llama_cpp.find_llama_server", return_value=["llama-server"]),
        mock.patch("bibr.local.llama_cpp.probe_gpu_backend", return_value=True),
        # A CUDA build needs no steering, so the plain GPU line is reported.
        mock.patch("bibr.local.llama_cpp.probe_backend_kind", return_value="cuda"),
    ):
        _check_llm_local_backend("llama-cpp", "org/model:Q4", rec.ok, rec.fail)
    assert rec.calls == [
        ("ok", "LLM backend: llama-cpp (GPU, managed local server, model=org/model:Q4)", "")
    ]


def test_check_llm_local_backend_llama_cpp_vulkan_on_nvidia_steers():
    """A Vulkan build on an NVIDIA GPU must surface the CUDA steering hint."""
    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch("bibr.local.llama_cpp.find_llama_server", return_value=["llama-server"]),
        mock.patch("bibr.local.llama_cpp.probe_gpu_backend", return_value=True),
        mock.patch("bibr.local.llama_cpp.probe_backend_kind", return_value="vulkan"),
        mock.patch("bibr.local.llama_cpp.cuda_steering_hint", return_value="STEER-CUDA-LLM"),
    ):
        _check_llm_local_backend("llama-cpp", "org/model:Q4", rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "STEER-CUDA-LLM" in rec.calls[0][1]
    assert "org/model:Q4" in rec.calls[0][1]


def test_check_ocr_backend_glm_llama_vulkan_on_nvidia_warns(monkeypatch):
    """The OCR doctor check surfaces the steering hint as a warning line."""
    import bibr.config
    from bibr.local.cli import _check_ocr_backend

    rec = _Recorder()
    monkeypatch.setattr(bibr.config.Settings.ocr, "backend", "glm-llama")
    # Reach the soft-warn branch (a real broken opencv install must not mask it).
    # ``doctor`` calls its own module-level helper, so patching the re-export on
    # ``bibr.local.cli`` (which is what the chew preflight resolves) is a no-op
    # here — on a torch-free install cv2 is genuinely absent and this test hit
    # the opencv hard-fail instead of the branch under test.
    monkeypatch.setattr("bibr.local.cli.doctor._opencv_unavailable_reason", lambda: None)
    with (
        mock.patch("bibr.local.llama_cpp.find_llama_server", return_value=["llama-server"]),
        mock.patch("bibr.local.llama_cpp.probe_gpu_backend", return_value=True),
        mock.patch("bibr.local.llama_cpp.probe_backend_kind", return_value="vulkan"),
        mock.patch("bibr.local.llama_cpp.cuda_steering_hint", return_value="STEER-CUDA-OCR"),
    ):
        _check_ocr_backend(rec.ok, rec.warn, rec.fail)
    assert rec.calls[0][0] == "warn"
    assert "vulkan" in rec.calls[0][1].lower()
    assert "STEER-CUDA-OCR" in rec.calls[0][2]


def test_preflight_llama_cpp_vulkan_on_nvidia_warns(monkeypatch, caplog):
    """Chew preflight logs the steering hint for a Vulkan-on-NVIDIA build."""
    import logging

    from bibr.local.cli import _preflight_local_backend

    monkeypatch.setattr("bibr.local.llama_cpp.find_llama_server", lambda: ["llama-server"])
    monkeypatch.setattr("bibr.local.llama_cpp.probe_gpu_backend", lambda prefix: True)
    monkeypatch.setattr("bibr.local.llama_cpp.probe_backend_kind", lambda prefix: "vulkan")
    monkeypatch.setattr(
        "bibr.local.llama_cpp.cuda_steering_hint",
        lambda kind: "STEER-CUDA-PREFLIGHT" if kind == "vulkan" else None,
    )
    with caplog.at_level(logging.WARNING):
        msg = _preflight_local_backend("llama-cpp")

    assert msg is None  # steering is a soft warning, not a preflight blocker
    assert any("STEER-CUDA-PREFLIGHT" in r.getMessage() for r in caplog.records)


def test_preflight_llama_cpp_cpu_only_still_warns_without_steering(monkeypatch, caplog):
    """CPU-only detection is unchanged; no steering hint is probed/emitted."""
    import logging

    from bibr.local.cli import _preflight_local_backend

    steering_calls = {"n": 0}

    def _steering(kind):
        steering_calls["n"] += 1
        return None

    monkeypatch.setattr("bibr.local.llama_cpp.find_llama_server", lambda: ["llama-server"])
    monkeypatch.setattr("bibr.local.llama_cpp.probe_gpu_backend", lambda prefix: False)
    monkeypatch.setattr("bibr.local.llama_cpp.cuda_steering_hint", _steering)
    with caplog.at_level(logging.WARNING):
        msg = _preflight_local_backend("llama-cpp")

    assert msg is None
    assert any("CPU-only build" in r.getMessage() for r in caplog.records)
    # CPU-only path must not probe the backend kind for steering.
    assert steering_calls["n"] == 0


def test_check_llm_local_backend_llama_cpp_missing_uses_install_hint():
    from bibr.local.cli import _check_llm_local_backend

    rec = _Recorder()
    with (
        mock.patch("bibr.local.llama_cpp.find_llama_server", return_value=None),
        mock.patch(
            "bibr.local.llama_cpp.install_hint",
            return_value="Install a CUDA build from releases",
        ),
    ):
        _check_llm_local_backend("llama-cpp", "org/model:Q4", rec.ok, rec.fail)
    assert rec.calls == [
        (
            "fail",
            "LLM backend: llama-cpp — cannot start here",
            "llama.cpp backend selected but no server executable was found. "
            "Install a CUDA build from releases",
        )
    ]


def test_check_ref_strategies_llm_ok(monkeypatch):
    """Explicit llm/llm strategies need no ML deps and report ok."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "llm")
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "llm")
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls == [("ok", "References: the LLM (llm, llm)", "")]


def test_check_ref_strategies_geom_needs_no_sklearn(monkeypatch):
    """The geom segmenter is read with numpy: no scikit-learn is no failure."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "geom")
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "llm")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls == [
        ("ok", "References: split by bibr's own model, read by the LLM (geom, llm)", "")
    ]


def test_check_ref_strategies_ner_without_torch_is_ok_on_onnx(monkeypatch):
    """A core install parses references on ONNX Runtime — not a failure."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", None)
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "ner")
    # conftest pins ML_RUNTIME=torch so nothing reaches the Hub; this is the
    # default-install case.
    monkeypatch.setattr(bibr.config.Settings.ml, "runtime", "auto")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "ONNX Runtime" in rec.calls[0][1]


def test_check_ref_strategies_ner_fails_when_torch_runtime_is_forced(monkeypatch):
    """ML_RUNTIME=torch with no torch is a real misconfiguration."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", None)
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(bibr.config.Settings.ml, "runtime", "torch")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls[0][0] == "fail"
    assert "ML_RUNTIME=torch" in rec.calls[0][1]
    assert "uv sync --extra torch" in rec.calls[0][2]


def test_check_ref_strategies_crf_segmenter_without_torch_fails(monkeypatch):
    """The CRF segmenter has no ONNX export, so it still needs the extra."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "crf")
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls[0][0] == "fail"
    assert "torch-only" in rec.calls[0][1]


def test_check_ref_strategies_off_reports_disabled(monkeypatch):
    """parse=off disables reference extraction — no ML deps required, always ok."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", None)
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "off")
    # Even with no ML deps installed the check must pass.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "off" in rec.calls[0][1]


def test_run_doctor_exits_1_when_a_check_fails(monkeypatch):
    """``bibr doctor`` must exit 1 if any check reports a hard failure.

    Forces the LLM-provider check to fail without hitting the network:
    ``provider="openai"`` with no ``api_key`` and no ``base_url`` makes the
    adapter's credential check raise, so the provider check fails and the
    connection test is reported as skipped instead of being sent.
    """
    import bibr.config
    from bibr.local.cli import _run_doctor

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "openai")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", None)
    monkeypatch.setattr(bibr.config.Settings.llm, "base_url", None)

    with pytest.raises(SystemExit) as exc_info:
        _run_doctor()
    assert exc_info.value.code == 1


def test_check_ref_strategies_off_with_geom_seg_still_ok(monkeypatch):
    """parse=off short-circuits the geom-seg dep check too — seg never runs."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "geom")
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "off")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert rec.calls[0][0] == "ok"
    assert "off" in rec.calls[0][1]


# --- LLM connection check redaction (audit M2) --------------------------------


def _run_check_llm_connection(rec, monkeypatch, *, api_key, ping):
    import io

    from rich.console import Console

    import bibr.config
    from bibr.local.cli.doctor import _check_llm_connection

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "google")
    monkeypatch.setattr(bibr.config.Settings, "GOOGLE_API_KEY", api_key)
    monkeypatch.setattr("bibr.clients.llm.ping_llm", ping)
    console = Console(file=io.StringIO())
    _check_llm_connection(bibr.config.Settings, console, rec.ok, rec.fail)


def test_llm_connection_failure_redacts_api_key(monkeypatch):
    """A transient SDK error whose text embeds ``?key=<API_KEY>`` must not leak the
    key into doctor output (which users paste into GitHub issues)."""
    key = "AIzaSyA1234567890abcdefGHIJKLMNOPqrstuv"
    boom = RuntimeError(
        f"403 Forbidden: GET https://generativelanguage.googleapis.com/v1?key={key}"
    )

    def ping(settings=None):
        raise boom

    rec = _Recorder()
    _run_check_llm_connection(rec, monkeypatch, api_key=key, ping=ping)

    assert len(rec.calls) == 1
    status, msg, _hint = rec.calls[0]
    assert status == "fail"
    assert "LLM connection failed" in msg
    assert key not in msg, "raw API key leaked into doctor output"
    assert key[:12] not in msg


def test_llm_connection_ok_reports_success(monkeypatch):
    rec = _Recorder()
    _run_check_llm_connection(
        rec, monkeypatch, api_key="AIzaSyAsomethinglongenough12345", ping=lambda settings=None: "OK"
    )

    assert rec.calls == [("ok", "LLM connection OK", "")]


# --- the whole doctor run, with the device and OCR checks stubbed ------------


class _Completion:
    """What the fake Instructor client returns; awaitable, like the async client's result."""

    reply = "OK"

    def __await__(self):
        async def _result():
            return self

        return _result().__await__()


class _FakeInstructor:
    """Stands in for ``instructor.from_provider``: records clients built and requests sent."""

    def __init__(self):
        self.clients: list[tuple[str, dict]] = []
        self.requests: list[dict] = []

    def __call__(self, model, **kwargs):
        self.clients.append((model, kwargs))
        return self

    def create(self, **kwargs):
        self.requests.append(
            {
                k: v
                for k, v in kwargs.items()
                if k not in {"response_model", "messages", "max_retries"}
            }
        )
        return _Completion()


def _run_doctor_lines(monkeypatch) -> tuple[list[str], int, _FakeInstructor]:
    """Run ``bibr doctor`` offline; return its output lines, exit code and fake client."""
    import io

    import rich.console

    import bibr.local.cli.doctor as doctor

    out = io.StringIO()
    real_console = rich.console.Console
    monkeypatch.setattr(
        rich.console,
        "Console",
        lambda *a, **k: real_console(file=out, width=400, color_system=None),
    )
    monkeypatch.setattr(doctor, "_check_device", lambda ok, warn, fail: ok("Device: stub"))
    monkeypatch.setattr(
        doctor, "_check_ocr_backend", lambda ok, warn, fail, **_: ok("OCR backend: stub")
    )
    fake = _FakeInstructor()
    monkeypatch.setattr("instructor.from_provider", fake)
    code = 0
    try:
        doctor._run_doctor()
    except SystemExit as exc:
        code = exc.code
    return [line.strip() for line in out.getvalue().splitlines() if line.strip()], code, fake


def test_doctor_pings_gemini_with_the_adapters_thinking_config(monkeypatch):
    """gemini-3.5-flash-lite cannot turn thinking off; the adapter always sends a budget.

    doctor's hand-built ping sent none (and a 64-token cap), so it did not test
    the request extraction sends.
    """
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "google")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "gemini-3.5-flash-lite")

    lines, _code, fake = _run_doctor_lines(monkeypatch)

    assert "✓ LLM connection OK" in lines
    assert fake.requests == [
        {
            "generation_config": {"temperature": 0.0, "max_tokens": 4096},
            "thinking_config": {"thinking_budget": 1},
        }
    ]


def test_doctor_pings_openai_with_max_completion_tokens(monkeypatch):
    """OpenAI reasoning models (the wizard's gpt-5-nano) reject ``max_tokens``."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "openai")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "gpt-5-nano")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", "sk-test-key-placeholder")
    monkeypatch.setattr(bibr.config.Settings.llm, "base_url", None)

    lines, _code, fake = _run_doctor_lines(monkeypatch)

    assert "✓ LLM connection OK" in lines
    assert fake.requests == [{"max_completion_tokens": 4096, "reasoning_effort": "minimal"}]


def test_doctor_accepts_llm_api_key_for_google(monkeypatch):
    """The adapter reads LLM_API_KEY before GOOGLE_API_KEY, and chew runs with it."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "google")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", "AIza-test-key-placeholder")
    monkeypatch.setattr(bibr.config.Settings, "GOOGLE_API_KEY", None)

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert [line for line in lines if line.startswith(("✓ LLM", "✗ LLM"))] == [
        "✓ LLM provider: google (gemini-3.5-flash-lite)",
        "✓ LLM connection OK",
    ]
    assert code == 0


def test_doctor_accepts_a_keyless_openai_compatible_server(monkeypatch):
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "openai")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "served-model")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", None)
    monkeypatch.setattr(bibr.config.Settings.llm, "base_url", "http://gpu-box:8000/v1")

    lines, code, fake = _run_doctor_lines(monkeypatch)

    assert [line for line in lines if line.startswith(("✓ LLM", "✗ LLM"))] == [
        "✓ LLM provider: openai (served-model)",
        "✓ LLM connection OK",
    ]
    assert fake.clients[-1][1]["base_url"] == "http://gpu-box:8000/v1"
    assert code == 0


def test_doctor_reports_a_missing_google_key_and_sends_nothing(monkeypatch):
    """The most common first-run failure: the adapter's own message, and no request."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "google")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", None)
    monkeypatch.setattr(bibr.config.Settings, "GOOGLE_API_KEY", None)

    lines, code, fake = _run_doctor_lines(monkeypatch)

    start = lines.index("LLM")
    assert lines[start + 1 : start + 5] == [
        "✗ LLM provider: google — Google API key required. Set LLM_API_KEY or GOOGLE_API_KEY "
        "environment variable.",
        "Run bibr setup or set the key in .env",
        "✗ LLM connection: skipped",
        "Fix the LLM provider first",
    ]
    assert fake.clients == []
    assert fake.requests == []
    assert code == 1


def test_doctor_says_that_a_refused_key_is_not_sent(monkeypatch):
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "openai")
    monkeypatch.setattr(bibr.config.Settings.llm, "base_url", None)
    monkeypatch.setattr(bibr.config.Settings.llm, "api_key", "llm-key-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://llm.example.org/v1")

    lines, code, fake = _run_doctor_lines(monkeypatch)

    start = lines.index("LLM")
    assert lines[start + 1 : start + 4] == [
        "✗ LLM provider: openai — Refusing to send the LLM API key over plain HTTP to the public "
        "host 'llm.example.org' (from OPENAI_BASE_URL). Use an https:// URL, or set "
        "LLM_ALLOW_INSECURE_HTTP=true if the network path is trusted.",
        "Until then, bibr does not send the key",
        "✗ LLM connection: skipped",
    ]
    assert fake.clients == []
    assert code == 1


def _failing_ping(monkeypatch, error):
    import bibr.config

    def ping(settings=None):
        raise error

    monkeypatch.setattr("bibr.clients.llm.ping_llm", ping)
    return bibr.config


def test_doctor_ping_failure_for_ollama_names_the_server_and_model(monkeypatch):
    config = _failing_ping(monkeypatch, ConnectionError("Connection error."))
    monkeypatch.setattr(config.Settings.llm, "provider", "ollama")
    monkeypatch.setattr(config.Settings.llm, "model", "gpt-oss:20b")
    monkeypatch.setattr(config.Settings.llm, "ollama_base_url", "http://gpu-box:11434")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    start = lines.index("✗ LLM connection failed: Connection error.")
    assert lines[start + 1] == (
        "Check that Ollama is running at http://gpu-box:11434 and has the model "
        "(ollama pull gpt-oss:20b)"
    )
    assert code == 1


def test_doctor_ping_failure_for_a_custom_server_hides_its_key(monkeypatch):
    """A self-hosted server's key need not look like a vendor key; it is masked anyway."""
    key = "local-server-secret-42"
    config = _failing_ping(monkeypatch, RuntimeError(f"401 Unauthorized: bad token {key}"))
    monkeypatch.setattr(config.Settings.llm, "provider", "openai")
    monkeypatch.setattr(config.Settings.llm, "model", "served-model")
    monkeypatch.setattr(config.Settings.llm, "api_key", key)
    monkeypatch.setattr(config.Settings.llm, "base_url", "http://gpu-box:8000/v1")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    start = lines.index("✗ LLM connection failed: 401 Unauthorized: bad token ***")
    assert lines[start + 1] == (
        "Check that the server at http://gpu-box:8000/v1 is running and serves served-model"
    )
    assert not [line for line in lines if key in line or key[:12] in line]
    assert code == 1


def test_doctor_with_dotenv_disabled_says_so_and_passes(monkeypatch):
    monkeypatch.setenv("BIBR_DISABLE_DOTENV", "1")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert [line for line in lines if ".env" in line] == [
        "✓ .env files ignored (BIBR_DISABLE_DOTENV); settings come from the environment"
    ]
    assert code == 0


def test_doctor_tests_ollama_on_its_v1_api(monkeypatch):
    """Ollama was reported as "not tested"; it is now pinged like any provider."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "provider", "ollama")
    monkeypatch.setattr(bibr.config.Settings.llm, "model", "gpt-oss:20b")
    monkeypatch.setattr(bibr.config.Settings.llm, "ollama_base_url", "http://localhost:11434")

    lines, _code, fake = _run_doctor_lines(monkeypatch)

    assert "✓ LLM connection OK" in lines
    assert fake.clients[-1] == (
        "ollama/gpt-oss:20b",
        {"async_client": True, "base_url": "http://localhost:11434/v1"},
    )


def test_doctor_resolves_the_local_backend_alias(monkeypatch):
    """LLM_BACKEND=local is checked as the backend chew resolves, not as a cloud key."""
    import platform

    import bibr.config
    from bibr.local.cli.run_config import _managed_llm_model

    monkeypatch.setattr(bibr.config.Settings.llm, "backend", "local")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("bibr.local.llm_models.detect_hardware", lambda: ("cuda", 24.0))
    checked = []
    monkeypatch.setattr(
        "bibr.local.cli.doctor._check_llm_local_backend",
        lambda backend, model, ok, fail: checked.append((backend, model)),
    )

    lines, _code, fake = _run_doctor_lines(monkeypatch)

    assert checked == [("vllm", _managed_llm_model("vllm", bibr.config.Settings))]
    assert not [line for line in lines if line.startswith(("✓ LLM provider", "✗ LLM provider"))]
    assert fake.requests == []


def test_doctor_names_the_home_env_file(monkeypatch, tmp_path):
    """Settings read ~/.bibr/.env, so a project directory without .env is not a failure."""
    from pathlib import Path

    home = tmp_path / "home"
    (home / ".bibr").mkdir(parents=True)
    env_file = home / ".bibr" / ".env"
    env_file.write_text("LLM_PROVIDER=google\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("BIBR_ENV_FILE", raising=False)
    monkeypatch.delenv("BIBR_DISABLE_DOTENV", raising=False)

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert [line for line in lines if ".env" in line] == [f"✓ .env: {env_file.resolve()}"]
    assert code == 0


def test_doctor_without_env_file_is_ok_not_a_warning(monkeypatch):
    """Configuration from the environment alone is legitimate (containers, CI):
    bibr runs on its defaults, so a missing .env is not something to fix."""
    monkeypatch.setenv("BIBR_ENV_FILE", "")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert (
        "✓ No .env file: settings come from the environment and bibr's defaults "
        "(bibr setup writes one)"
    ) in lines
    assert not any("No .env" in line and line.startswith("!") for line in lines)
    assert code == 0


def test_doctor_checks_the_models(monkeypatch):
    monkeypatch.setattr(
        "bibr.local.cli.models.setup_rows",
        lambda: [("a", "org/a", "cached (revision 1234)"), ("b", "org/b", "available locally")],
    )
    monkeypatch.setenv("WTPSPLIT_MODEL", "sat-6l-sm")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert "! WTPSPLIT_MODEL=sat-6l-sm is the model of an earlier bibr" in lines
    assert "✓ All 2 models are on this computer" in lines
    assert code == 0


def test_doctor_says_that_downloads_are_off(monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(
        "bibr.local.cli.models.setup_rows", lambda: [("a", "org/a", "cached (revision 1234)")]
    )

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    assert "✓ All 1 models are on this computer; downloads are off (HF_HUB_OFFLINE)" in lines


def test_doctor_unconfigured_redis_is_ok_not_a_warning(monkeypatch):
    """bibr serve and the shared rate limits use Redis; not having it is the normal setup."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.redis, "url", "")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert (
        "✓ Redis: not configured (optional; for bibr serve and rate limits shared between processes)"
    ) in lines
    assert not any(line.startswith("!") and "Redis" in line for line in lines)
    assert code == 0


def test_doctor_redis_without_a_password_still_warns(monkeypatch):
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.redis, "url", "redis://localhost:6379")
    monkeypatch.setattr(bibr.config.Settings.redis, "password", "")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    assert "! Redis: configured (no password)" in lines


def test_doctor_sees_the_password_in_the_redis_url(monkeypatch):
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.redis, "url", "redis://:hunter2@localhost:6379")
    monkeypatch.setattr(bibr.config.Settings.redis, "password", "")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    assert "✓ Redis: configured (localhost:6379)" in lines


def test_doctor_asks_for_redis_password_in_production(monkeypatch):
    """A production server refuses to start without it, whatever the URL holds."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(bibr.config.Settings.redis, "url", "redis://:hunter2@localhost:6379")
    monkeypatch.setattr(bibr.config.Settings.redis, "password", "")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    at = lines.index("! Redis: configured (REDIS_PASSWORD is not set)")
    assert "Set REDIS_PASSWORD for production" in lines[at + 1]


def test_doctor_warns_about_a_redis_url_it_cannot_read(monkeypatch):
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.redis, "url", "redis://[::1:6379/0")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    assert "! Redis: REDIS_URL cannot be read" in lines


def test_provider_message_extracts_the_sentence_from_a_quoted_error_body():
    from bibr.local.cli.doctor import _provider_message

    raw = (
        "400 INVALID_ARGUMENT. {'error': {'code': 400, "
        "'message': 'API key not valid. Please pass a valid API key.', 'status': 'INVALID_ARGUMENT'}}"
    )

    assert (
        _provider_message(raw)
        == "400 INVALID_ARGUMENT: API key not valid. Please pass a valid API key."
    )
    # Anything that does not quote a body is returned as it is.
    assert _provider_message("Connection refused") == "Connection refused"


def test_llm_ping_runs_with_the_instructor_retry_logger_silenced_then_restores_it(monkeypatch):
    """The client's retry logger repeats the provider's raw error body for every
    attempt; doctor prints one line instead, and puts the logger back after."""
    import logging

    logger = logging.getLogger("instructor")
    monkeypatch.setattr(logger, "level", logging.WARNING)
    seen: list[int] = []

    def ping(settings=None):
        seen.append(logger.level)
        raise RuntimeError(
            "400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'API key not valid.'}}"
        )

    rec = _Recorder()
    _run_check_llm_connection(rec, monkeypatch, api_key="not-a-real-key-value", ping=ping)

    assert seen == [logging.CRITICAL]
    assert logger.level == logging.WARNING
    (status, msg, _hint) = rec.calls[0]
    assert status == "fail"
    assert msg == "LLM connection failed: 400 INVALID_ARGUMENT: API key not valid."


def test_doctor_without_uv_warns_and_passes(monkeypatch):
    """``pip install bibr`` is a documented setup; only the uv-managed runners need uv."""
    import shutil

    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda name, *a, **k: None if name == "uv" else real_which(name, *a, **k)
    )

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert "! uv not on PATH" in lines
    assert code == 0


# --- OCR: the same verdict as chew's preflight --------------------------------


def _linux_chain(monkeypatch, *backends):
    from bibr.ocr.registry import OcrBackendCandidate

    monkeypatch.setattr(
        "bibr.ocr.registry.resolve_backend_candidates",
        lambda backend, settings, **_: tuple(
            OcrBackendCandidate(name, f"model-for-{name}", "paddle" if "paddle" in name else "glm")
            for name in backends
        ),
    )


def test_check_ocr_backend_fails_a_glm_llama_only_chain_without_llama_cpp(monkeypatch):
    """CPU-only Linux and Windows resolve ``paddle`` to glm-llama alone; chew needs llama.cpp."""
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    monkeypatch.setattr(Settings.ocr, "backend", "paddle")
    _linux_chain(monkeypatch, "glm-llama")
    monkeypatch.setattr("bibr.local.llama_cpp.find_llama_server", lambda: None)
    monkeypatch.setattr("bibr.local.llama_cpp.install_hint", lambda: "Install llama.cpp")

    rec = _Recorder()
    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls == [
        ("fail", "OCR backend: paddle → glm-llama: llama.cpp not installed", "Install llama.cpp")
    ]


def test_check_ocr_backend_fails_when_no_chain_candidate_can_start(monkeypatch):
    from types import SimpleNamespace

    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend, run_config

    monkeypatch.setattr(Settings.ocr, "backend", "paddle")
    _linux_chain(monkeypatch, "paddle-vllm", "glm-llama")
    monkeypatch.setattr(
        run_config, "_ocr_candidate_unavailable_reason", lambda backend: f"{backend} is missing"
    )
    chew_refusal = run_config._preflight_ocr_runtime(
        SimpleNamespace(ocr_backend="paddle", ocr_url=None, llm_backend="cloud", no_llm=False)
    )

    rec = _Recorder()
    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert chew_refusal is not None
    assert rec.calls == [
        ("fail", "OCR backend: paddle (automatic) — no OCR runtime can start here", chew_refusal)
    ]


def test_check_explicit_paddle_vllm_fails_without_a_gpu(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    monkeypatch.setattr(Settings.ocr, "backend", "paddle-vllm")
    monkeypatch.setattr("bibr.ocr.registry._cuda_vram_gb", lambda: None)

    rec = _Recorder()
    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls == [
        (
            "fail",
            "OCR backend: paddle-vllm — cannot start here: no NVIDIA GPU detected "
            "(paddle-vllm needs CUDA)",
            "Set OCR_BACKEND=local to use the local runtime this machine supports, "
            "or use an external or cloud OCR backend.",
        )
    ]


_NO_GEMINI_KEY = (
    "fail",
    "OCR backend: gemini: no API key",
    "Set GOOGLE_API_KEY (or LLM_API_KEY) in .env",
)
_NO_OPENAI_KEY = ("fail", "OCR backend: openai: no API key", "Set LLM_API_KEY in .env")


@pytest.mark.parametrize(
    ("backend", "llm_key", "google_key", "openai_env_key", "expected"),
    [
        ("gemini", None, None, None, _NO_GEMINI_KEY),
        ("gemini", None, "AIza-test-key", None, ("ok", "OCR backend: gemini", "")),
        ("gemini", "AIza-test-key", None, None, ("ok", "OCR backend: gemini", "")),
        ("openai", None, None, None, _NO_OPENAI_KEY),
        ("openai", "sk-test-key", None, None, ("ok", "OCR backend: openai", "")),
        # The OpenAI SDK reads OPENAI_API_KEY from the process environment itself.
        ("openai", None, None, "sk-test-key", ("ok", "OCR backend: openai", "")),
    ],
)
def test_check_ocr_backend_vision_needs_a_key(
    monkeypatch, backend, llm_key, google_key, openai_env_key, expected
):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    monkeypatch.setattr(Settings.ocr, "backend", backend)
    # A configured LLM key counts only when the LLM runs on the vision provider.
    monkeypatch.setattr(Settings.llm, "provider", backend)
    monkeypatch.setattr(Settings.llm, "base_url", None)
    monkeypatch.setattr(Settings.llm, "api_key", llm_key)
    monkeypatch.setattr(Settings, "GOOGLE_API_KEY", google_key)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if openai_env_key:
        monkeypatch.setenv("OPENAI_API_KEY", openai_env_key)

    rec = _Recorder()
    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls == [expected]


def test_check_ocr_backend_vision_ignores_another_providers_llm_key(monkeypatch):
    from bibr.config import Settings
    from bibr.local.cli import _check_ocr_backend

    monkeypatch.setattr(Settings.ocr, "backend", "openai")
    monkeypatch.setattr(Settings.llm, "provider", "gemini")
    monkeypatch.setattr(Settings.llm, "base_url", None)
    monkeypatch.setattr(Settings.llm, "api_key", "AIza-test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    rec = _Recorder()
    _check_ocr_backend(rec.ok, rec.warn, rec.fail)

    assert rec.calls == [_NO_OPENAI_KEY]


def test_doctor_reports_an_unknown_llm_backend(monkeypatch):
    """chew rejects an unknown LLM_BACKEND; doctor used to check it as cloud."""
    import bibr.config

    monkeypatch.setattr(bibr.config.Settings.llm, "backend", "vlm")

    lines, code, fake = _run_doctor_lines(monkeypatch)

    assert _section(lines, "LLM") == [
        "✗ LLM backend: Unknown LLM backend 'vlm'. Valid values: cloud, local, vllm, "
        "vllm-mlx, rapid-mlx, llama-cpp, llmster.",
        "Fix LLM_BACKEND in your .env or environment",
    ]
    assert fake.requests == []
    assert code == 1


@pytest.mark.parametrize("backend", ["llama-cpp", "vllm"])
def test_doctor_checks_the_ocr_chain_beside_the_configured_llm_backend(monkeypatch, backend):
    """doctor hands the resolved LLM backend to its OCR check, as chew's preflight does.

    Beside a llama.cpp LLM the automatic chain is GLM-OCR alone; without the
    backend doctor would vet paddle-vllm on a card where chew never starts it.
    """
    import io

    import rich.console

    import bibr.config
    import bibr.local.cli.doctor as doctor

    monkeypatch.setattr(bibr.config.Settings.llm, "backend", backend)
    real_console = rich.console.Console
    monkeypatch.setattr(
        rich.console,
        "Console",
        lambda *a, **k: real_console(file=io.StringIO(), width=400, color_system=None),
    )
    monkeypatch.setattr(doctor, "_check_device", lambda ok, warn, fail: ok("Device: stub"))
    monkeypatch.setattr(
        doctor, "_check_llm_local_backend", lambda backend, model, ok, fail: ok("LLM: stub")
    )
    seen = []

    def check_ocr(ok, warn, fail, **kwargs):
        seen.append(kwargs)
        ok("OCR backend: stub")

    monkeypatch.setattr(doctor, "_check_ocr_backend", check_ocr)
    with contextlib.suppress(SystemExit):
        doctor._run_doctor()

    assert seen == [{"llm_backend": backend, "text_layer": False}]


# --- the Mode section: doctor says which run a plain `bibr chew` takes ------------------

_MODE_ENV = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "LANGEXTRACT_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_BACKEND",
    "PIPELINE_MODE",
    "OCR_BACKEND",
)


def _mode_settings(monkeypatch, *, key=None, mode=None, backend="cloud", ocr=None):
    """Replace the global settings with ones holding exactly what the test names."""
    from bibr.config import GlobalSettings

    for var in _MODE_ENV:
        monkeypatch.delenv(var, raising=False)
    settings = GlobalSettings()
    settings.GOOGLE_API_KEY = key
    settings.llm.backend = backend
    if mode is not None:
        settings.pipeline.mode = mode
    if ocr is not None:
        settings.ocr.backend = ocr
        settings.ocr.model_fields_set.add("backend")
    monkeypatch.setattr("bibr.config.Settings", settings)
    return settings


def _section(lines: list[str], name: str) -> list[str]:
    """The lines of one report section (up to the next heading)."""
    start = lines.index(name)
    end = next((i for i in range(start + 1, len(lines)) if lines[i] in _SECTION_NAMES), len(lines))
    return lines[start + 1 : end]


_SECTION_NAMES = {
    "Environment",
    "Configuration",
    "Mode",
    "LLM",
    "OCR",
    "Pipeline",
    "Data",
    "Services",
}


def test_doctor_reports_standard_by_default_even_with_a_stray_key(monkeypatch):
    _mode_settings(monkeypatch, key="test-key")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert mode_line.startswith("✓ Mode: standard (default)")
    assert "no LLM calls" in mode_line


def _reference_lines(monkeypatch, **settings) -> list[str]:
    configured = _mode_settings(monkeypatch)
    for name, value in settings.items():
        setattr(configured, name, value)
    lines, _code, _fake = _run_doctor_lines(monkeypatch)
    return [line for line in _section(lines, "Pipeline") if "Reference" in line]


@pytest.mark.parametrize(
    "server",
    [
        {"REF_LLM_BASE_URL": "http://localhost:9/v1", "REF_LLM_MODEL": "trained"},
        {"REF_LLM_MODEL": "trained"},
    ],
)
def test_doctor_reports_no_reference_review_in_standard_mode(monkeypatch, server):
    """A standard run never calls the reference server, whole or half configured."""
    assert _reference_lines(monkeypatch, **server)[1:] == [
        "✓ Reference model: configured but not used; automatic NER review=off"
    ]


def test_doctor_reports_the_reference_strategies_a_standard_run_takes(monkeypatch):
    lines = _reference_lines(monkeypatch, REF_SEG_STRATEGY="llm", REF_PARSE_STRATEGY="ref-llm")

    assert len(lines) == 1
    assert "References: bibr's own models (geom, ner)" in lines[0]


def test_doctor_names_no_ocr_when_xl_reads_the_text_layer(monkeypatch):
    _mode_settings(monkeypatch, key="test-key", mode="xl", ocr="text-layer")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert mode_line.endswith("adds the configured LLM for uncertain fields")


def test_doctor_does_not_call_a_chosen_ocr_route_local(monkeypatch):
    """OCR_BACKEND=anthropic sends page images to a provider in standard mode too."""
    _mode_settings(monkeypatch, ocr="anthropic")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert "local models only" not in mode_line and "no LLM calls" not in mode_line
    assert "no LLM checks" in mode_line


def test_doctor_reports_standard_when_auto_has_no_llm_configured(monkeypatch):
    _mode_settings(monkeypatch, mode="auto")

    lines, _code, fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert mode_line.startswith("✓ Mode: standard (auto: no model or API key is configured)")
    assert "no LLM calls" in mode_line
    assert fake.requests == []


def test_doctor_reports_xl_when_auto_has_an_llm_configured(monkeypatch):
    _mode_settings(monkeypatch, key="test-key", mode="auto")

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert mode_line.startswith("✓ Mode: xl (auto: a model or API key is configured)")


@pytest.mark.parametrize(("setting", "key"), [("standard", "test-key"), ("xl", None)])
def test_doctor_names_a_pipeline_mode_override(monkeypatch, setting, key):
    _mode_settings(monkeypatch, key=key, mode=setting)

    lines, _code, _fake = _run_doctor_lines(monkeypatch)

    (mode_line,) = _section(lines, "Mode")
    assert f"Mode: {setting} (PIPELINE_MODE={setting})" in mode_line


def test_doctor_in_standard_mode_does_not_fail_on_the_llm(monkeypatch):
    """No key, no provider: the LLM section does not fail the report in standard mode."""
    # The local reference parser of a standard run needs no torch.
    _mode_settings(monkeypatch).ml.runtime = "auto"

    lines, code, fake = _run_doctor_lines(monkeypatch)

    assert _section(lines, "LLM") == [
        "✓ LLM: not used in standard mode (no provider or key checked)"
    ]
    assert fake.requests == []  # no connection ping either
    assert not [line for line in lines if line.startswith("✗")]
    assert code == 0


def test_doctor_in_xl_mode_still_fails_on_a_missing_key(monkeypatch):
    _mode_settings(monkeypatch, mode="xl")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert any(line.startswith("✗ LLM provider") for line in _section(lines, "LLM"))
    assert code == 1


def test_doctor_reports_a_bad_pipeline_mode_as_a_failed_check(monkeypatch):
    settings = _mode_settings(monkeypatch)
    monkeypatch.setattr(settings.pipeline, "mode", "turbo")

    lines, code, _fake = _run_doctor_lines(monkeypatch)

    assert any(line.startswith("✗ Mode:") for line in _section(lines, "Mode"))
    assert "Set PIPELINE_MODE to standard, xl or auto" in " ".join(_section(lines, "Mode"))
    assert code == 1


def _ocr_calls(monkeypatch, **mode_args):
    """The kwargs ``_run_doctor`` hands its OCR check."""
    import contextlib
    import io

    import rich.console

    import bibr.local.cli.doctor as doctor

    _mode_settings(monkeypatch, **mode_args)
    real_console = rich.console.Console
    monkeypatch.setattr(
        rich.console,
        "Console",
        lambda *a, **k: real_console(file=io.StringIO(), width=400, color_system=None),
    )
    monkeypatch.setattr(doctor, "_check_device", lambda ok, warn, fail: ok("Device: stub"))
    monkeypatch.setattr(doctor, "_check_llm_connection", lambda *a, **k: None)
    seen = []
    monkeypatch.setattr(
        doctor,
        "_check_ocr_backend",
        lambda ok, warn, fail, **kw: seen.append(kw) or ok("OCR: stub"),
    )
    with contextlib.suppress(SystemExit):
        doctor._run_doctor()
    return seen


def test_doctor_vets_a_standard_run_with_no_ocr_route_as_the_text_layer(monkeypatch):
    assert _ocr_calls(monkeypatch) == [{"llm_backend": "cloud", "text_layer": True}]


def test_doctor_vets_a_standard_run_that_chose_the_ocr_route_against_the_cloud_chain(monkeypatch):
    assert _ocr_calls(monkeypatch, ocr="paddle") == [{"llm_backend": "cloud", "text_layer": False}]


def test_doctor_passes_an_xl_runs_llm_backend_to_the_ocr_check(monkeypatch):
    assert _ocr_calls(monkeypatch, key="test-key", mode="xl") == [
        {"llm_backend": "cloud", "text_layer": False}
    ]


def test_check_ref_strategies_crf_place_taken_by_the_text_segmenter_needs_no_torch(monkeypatch):
    """With REF_TEXT_SEG_MODEL_ID set, the crf strategy runs the ONNX text segmenter."""
    import importlib.util

    import bibr.config

    monkeypatch.setattr(bibr.config.Settings, "REF_SEG_STRATEGY", "crf")
    monkeypatch.setattr(bibr.config.Settings, "REF_PARSE_STRATEGY", "ner")
    monkeypatch.setattr(bibr.config.Settings, "REF_TEXT_SEG_MODEL_ID", "org/text-seg")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    from bibr.local.cli import _check_ref_strategies

    rec = _Recorder()
    _check_ref_strategies(rec.ok, rec.fail)
    assert all("torch-only" not in call[1] for call in rec.calls)


@pytest.mark.parametrize(
    ("statuses", "expected_level", "needle"),
    [
        (
            {
                "_bibr_pdfium": "active",
                "_bibr_crf": "active",
                "_bibr_resize": "active",
                "_bibr_gbm": "active",
                "_bibr_tokenizer": "active",
            },
            "ok",
            "5/5",
        ),
        (
            {
                "_bibr_pdfium": "absent",
                "_bibr_crf": "absent",
                "_bibr_resize": "absent",
                "_bibr_gbm": "absent",
                "_bibr_tokenizer": "absent",
            },
            "ok",
            "not installed (optional)",
        ),
        (
            {
                "_bibr_pdfium": "disabled",
                "_bibr_crf": "disabled",
                "_bibr_resize": "disabled",
                "_bibr_gbm": "disabled",
                "_bibr_tokenizer": "disabled",
            },
            "ok",
            "disabled by BIBR_NATIVE",
        ),
        (
            {
                "_bibr_pdfium": "active",
                "_bibr_crf": "broken: undefined symbol",
                "_bibr_resize": "active",
                "_bibr_gbm": "incompatible (expected api 1, got None)",
                "_bibr_tokenizer": "active",
            },
            "warn",
            "3/5 active",
        ),
    ],
)
def test_check_native_reports_all_states(monkeypatch, statuses, expected_level, needle):
    from bibr.local.cli.doctor import _check_native
    from bibr.utils import native as native_loader

    monkeypatch.setattr(native_loader, "collect_status", lambda: dict(statuses))
    rec = _Recorder()
    _check_native(rec.ok, rec.warn)
    assert len(rec.calls) == 1
    assert rec.calls[0][0] == expected_level
    assert needle in rec.calls[0][1]

"""Tests for bibr.utils.onnx_providers — provider chain construction."""

import logging
import os
import platform
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Load OpenVINO's adapter and NumPy before any patch.dict restores sys.modules.
# Otherwise a later test can use a stale adapter or try to load NumPy twice.
from bibr.utils import onnx_providers, openvino_runtime


@pytest.fixture(autouse=True)
def _fresh_cuda_preload(monkeypatch):
    """The CUDA library preload runs once per process; give each test a fresh one."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(onnx_providers, "_cuda_libraries_preloaded", False)


@pytest.fixture(autouse=True)
def _exact_int8_processor(monkeypatch):
    """The session options compared here are those of a processor that clips no INT8 sums."""
    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: False)


def _cuda_build_ort():
    """A mock onnxruntime whose build includes the CUDA provider (onnxruntime-gpu)."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    return mock_ort


@pytest.mark.parametrize("visible", ["", " -1 "])
def test_hidden_cuda_uses_cpu_settings_even_with_gpu_wheel(monkeypatch, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    ort = _cuda_build_ort()
    with patch.dict("sys.modules", {"onnxruntime": ort}):
        assert not onnx_providers.cuda_provider_available()
        assert onnx_providers.get_ort_providers(enable_cuda=True) == ["CPUExecutionProvider"]
        ort.preload_dlls.assert_not_called()
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        assert onnx_providers.cuda_provider_available()


def test_cpu_only_provider_chain():
    """When no GPU EPs are available, returns CPUExecutionProvider only."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]

    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import get_ort_providers

        providers = get_ort_providers(enable_cuda=False)

    assert providers == ["CPUExecutionProvider"]


def test_cuda_provider_chain():
    """When CUDA EP is available and enabled, it appears before CPU with options."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import get_ort_providers

        providers = get_ort_providers(enable_cuda=True)

    assert len(providers) == 2
    assert isinstance(providers[0], tuple)
    assert providers[0][0] == "CUDAExecutionProvider"
    cuda_opts = providers[0][1]
    assert cuda_opts["arena_extend_strategy"] == "kSameAsRequested"
    assert cuda_opts["do_copy_in_default_stream"] is True
    assert cuda_opts["cudnn_conv_algo_search"] == "HEURISTIC"
    assert providers[1] == "CPUExecutionProvider"


def test_cuda_with_gpu_mem_limit():
    """gpu_mem_limit is forwarded into CUDA EP options when set."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import get_ort_providers

        providers = get_ort_providers(enable_cuda=True, gpu_mem_limit=1024 * 1024 * 1024)

    assert providers[0][1]["gpu_mem_limit"] == 1024 * 1024 * 1024


def test_coreml_included_only_when_asked_for():
    """CoreMLExecutionProvider exists on macOS, but a chain has it only on request."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import get_ort_providers

        default = get_ort_providers(enable_cuda=False)
        asked_for = get_ort_providers(enable_cuda=False, enable_coreml=True)

    assert default == ["CPUExecutionProvider"]
    assert len(asked_for) == 2
    assert isinstance(asked_for[0], tuple)
    assert asked_for[0][0] == "CoreMLExecutionProvider"
    assert asked_for[0][1]["ModelFormat"] == "MLProgram"
    assert asked_for[0][1]["MLComputeUnits"] == "ALL"
    assert "ModelCacheDirectory" in asked_for[0][1]
    assert asked_for[1] == "CPUExecutionProvider"


def test_cuda_provider_available_true():
    """True when onnxruntime exposes CUDAExecutionProvider in this process."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import cuda_provider_available

        assert cuda_provider_available() is True


def test_cuda_provider_available_false():
    """False when only the CPU EP is available."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        from bibr.utils.onnx_providers import cuda_provider_available

        assert cuda_provider_available() is False


def test_cuda_provider_available_handles_missing_onnxruntime():
    """A missing/broken onnxruntime must degrade to False, not raise."""
    with patch.dict("sys.modules", {"onnxruntime": None}):
        from bibr.utils.onnx_providers import cuda_provider_available

        assert cuda_provider_available() is False


def test_cuda_chain_preloads_cuda_libraries_once():
    """The CUDA provider cannot find onnxruntime-gpu's pip-installed CUDA and
    cuDNN libraries until preload_dlls() loads them; a CUDA chain calls it once."""
    mock_ort = _cuda_build_ort()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        onnx_providers.get_ort_providers(enable_cuda=True)
        onnx_providers.get_ort_providers(enable_cuda=True)

    mock_ort.preload_dlls.assert_called_once_with()


def test_cpu_chain_skips_the_cuda_preload():
    mock_ort = _cuda_build_ort()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        onnx_providers.get_ort_providers(enable_cuda=False)

    mock_ort.preload_dlls.assert_not_called()


def test_preload_messages_go_to_the_log_not_stdout(capsys, caplog):
    """preload_dlls() print()s the libraries it could not load."""
    mock_ort = _cuda_build_ort()
    mock_ort.preload_dlls.side_effect = lambda: print(
        "Failed to load libcudnn.so.9: cannot open shared object file\n"
        "Please follow https://onnxruntime.ai/docs/install/#cuda-and-cudnn to install CUDA and CuDNN."
    )
    with (
        caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"),
        patch.dict("sys.modules", {"onnxruntime": mock_ort}),
    ):
        providers = onnx_providers.get_ort_providers(enable_cuda=True)

    assert capsys.readouterr().out == ""
    assert "Failed to load libcudnn.so.9" in caplog.text
    assert providers[0][0] == "CUDAExecutionProvider"


def test_preload_error_does_not_break_the_chain(caplog):
    mock_ort = _cuda_build_ort()
    mock_ort.preload_dlls.side_effect = RuntimeError("Invalid parameter of directory")
    with (
        caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"),
        patch.dict("sys.modules", {"onnxruntime": mock_ort}),
    ):
        providers = onnx_providers.get_ort_providers(enable_cuda=True)

    assert providers[0][0] == "CUDAExecutionProvider"
    assert "preload_dlls() failed: Invalid parameter of directory" in caplog.text


def test_onnxruntime_without_preload_dlls_still_builds_the_chain():
    """onnxruntime < 1.21 has no preload_dlls()."""
    mock_ort = _cuda_build_ort()
    del mock_ort.preload_dlls
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        providers = onnx_providers.get_ort_providers(enable_cuda=True)

    assert providers[0][0] == "CUDAExecutionProvider"


def _open_session(session_providers, **kwargs):
    mock_ort = _cuda_build_ort()
    mock_ort.InferenceSession.return_value.get_providers.return_value = session_providers
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        return onnx_providers.create_session("model.onnx", model_name="layout", **kwargs)


def test_create_session_reports_cpu_when_the_session_dropped_cuda(caplog):
    """ORT runs the session on CPU when the CUDA provider fails to start;
    create_session reports that device, not the CUDA it requested."""
    with caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"):
        _, device = _open_session(["CPUExecutionProvider"])

    assert device == "cpu"
    assert "layout requested CUDA" in caplog.text


def test_create_session_reports_cuda_when_the_session_has_it(caplog):
    with caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"):
        _, device = _open_session(["CUDAExecutionProvider", "CPUExecutionProvider"])

    assert device == "cuda"
    assert "requested CUDA" not in caplog.text


def test_create_session_on_cpu_request_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"):
        _, device = _open_session(["CPUExecutionProvider"], device="cpu")

    assert device == "cpu"
    assert "requested CUDA" not in caplog.text


def _open_cuda_session(device_id: str = "0"):
    mock_ort = _cuda_build_ort()
    opened = mock_ort.InferenceSession.return_value
    opened.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    opened.get_provider_options.return_value = {
        "CUDAExecutionProvider": {"device_id": device_id},
        "CPUExecutionProvider": {},
    }
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, device = onnx_providers.create_session("model.onnx", model_name="ner")
    return mock_ort, opened, session, device


def test_cuda_session_runs_free_unused_arena_memory():
    """ORT's CUDA arena keeps every block it allocates; with input shapes that
    change from call to call it grows until the GPU is full. Every run of a CUDA
    session ends with arena shrinkage, on the session's own device."""
    mock_ort, opened, session, device = _open_cuda_session(device_id="1")

    session.run(["emissions"], {"input_ids": 1})

    assert device == "cuda"
    mock_ort.RunOptions.return_value.add_run_config_entry.assert_called_once_with(
        "memory.enable_memory_arena_shrinkage", "gpu:1"
    )
    opened.run.assert_called_once_with(
        ["emissions"], {"input_ids": 1}, mock_ort.RunOptions.return_value
    )


def test_cuda_session_wrapper_passes_everything_else_through():
    _, opened, session, _ = _open_cuda_session()

    assert session.get_inputs() is opened.get_inputs.return_value
    assert session.get_providers()[0] == "CUDAExecutionProvider"


def test_cpu_session_runs_free_unused_arena_memory_by_default(monkeypatch):
    """By default CPU sessions keep ORT's CPU arena and shrink unused blocks after each run."""
    monkeypatch.delenv("ML_ONNX_CPU_ARENA", raising=False)
    monkeypatch.delenv("ML_ONNX_CPU_ARENA_SHRINK", raising=False)
    mock_ort = _cuda_build_ort()
    opened = mock_ort.InferenceSession.return_value
    opened.get_providers.return_value = ["CPUExecutionProvider"]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, device = onnx_providers.create_session("model.onnx", device="cpu")

    session.run(["emissions"], {"input_ids": 1})

    assert device == "cpu"
    mock_ort.RunOptions.return_value.add_run_config_entry.assert_called_once_with(
        "memory.enable_memory_arena_shrinkage", "cpu:0"
    )
    opened.run.assert_called_once_with(
        ["emissions"], {"input_ids": 1}, mock_ort.RunOptions.return_value
    )


def test_cpu_session_without_arena_is_returned_as_opened(monkeypatch):
    """Shrinkage is never asked for a CPU session whose arena is disabled."""
    monkeypatch.setenv("ML_ONNX_CPU_ARENA", "false")
    mock_ort = _cuda_build_ort()
    opened = mock_ort.InferenceSession.return_value
    opened.get_providers.return_value = ["CPUExecutionProvider"]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, device = onnx_providers.create_session("model.onnx", device="cpu")

    assert device == "cpu"
    assert session is opened
    mock_ort.RunOptions.assert_not_called()


def test_arena_shrinkage_run_option_is_accepted_by_onnxruntime():
    """The config key and value format are onnxruntime's own; a real RunOptions takes them."""
    ort = pytest.importorskip("onnxruntime")
    opened = MagicMock()
    opened.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    opened.get_provider_options.return_value = {"CUDAExecutionProvider": {"device_id": "0"}}

    session = onnx_providers.shrink_arena_after_runs(opened)
    session.run(None, {})

    run_options = opened.run.call_args.args[2]
    assert isinstance(run_options, ort.RunOptions)
    assert run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "gpu:0"


def _cpu_only_ort_with_recording_options():
    """A mock onnxruntime exposing only the CPU provider with a SessionOptions
    stand-in that records attribute writes (a MagicMock would auto-create any
    attribute on read, so absence could not be asserted)."""
    mock_ort = MagicMock()
    mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    mock_ort.InferenceSession.return_value.get_providers.return_value = ["CPUExecutionProvider"]
    recorded: dict = {}

    class _RecordingOptions:
        def __setattr__(self, name, value):
            recorded[name] = value

        def add_session_config_entry(self, key, value):
            recorded[f"config:{key}"] = value

    mock_ort.SessionOptions = _RecordingOptions
    return mock_ort, recorded


def test_create_session_disables_cpu_arena_for_cpu_only_when_asked():
    """CPU-only sessions pass enable_cpu_mem_arena=False: the CPU arena keeps
    its peak allocation for the session's life (layout ~5 GB, SaT ~2.8 GB)."""
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session(
            "model.onnx", device="cpu", model_name="layout", disable_cpu_arena=True
        )

    assert device == "cpu"
    assert recorded.get("enable_cpu_mem_arena") is False


def test_create_session_enables_shrunk_cpu_arena_by_default(monkeypatch):
    """CPU sessions keep ORT's CPU arena with per-run shrinkage by default;
    ML_ONNX_CPU_ARENA=false turns it off completely."""
    monkeypatch.delenv("ML_ONNX_CPU_ARENA", raising=False)
    monkeypatch.delenv("ML_ONNX_CPU_ARENA_SHRINK", raising=False)
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session("model.onnx", device="cpu", model_name="parser")

    assert device == "cpu"
    assert "enable_cpu_mem_arena" not in recorded
    mock_ort.RunOptions.return_value.add_run_config_entry.assert_called_once_with(
        "memory.enable_memory_arena_shrinkage", "cpu:0"
    )

    monkeypatch.setenv("ML_ONNX_CPU_ARENA", "false")
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session("model.onnx", device="cpu", model_name="parser")

    assert device == "cpu"
    assert recorded.get("enable_cpu_mem_arena") is False
    mock_ort.RunOptions.assert_not_called()


def test_create_session_respects_cpu_arena_shrink_and_disable_flags(monkeypatch):
    """ML_ONNX_CPU_ARENA_SHRINK=false keeps the unshrunk arena, while callers
    that pass disable_cpu_arena=True always run without an arena."""
    monkeypatch.setenv("ML_ONNX_CPU_ARENA", "true")
    monkeypatch.setenv("ML_ONNX_CPU_ARENA_SHRINK", "false")
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, _ = onnx_providers.create_session("model.onnx", device="cpu", model_name="parser")
    assert "enable_cpu_mem_arena" not in recorded
    assert session is mock_ort.InferenceSession.return_value
    mock_ort.RunOptions.assert_not_called()

    monkeypatch.setenv("ML_ONNX_CPU_ARENA_SHRINK", "true")
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, _ = onnx_providers.create_session(
            "model.onnx", device="cpu", model_name="layout", disable_cpu_arena=True
        )
    assert recorded.get("enable_cpu_mem_arena") is False
    assert session is mock_ort.InferenceSession.return_value
    mock_ort.RunOptions.assert_not_called()


def test_apply_cpu_memory_falls_back_to_no_arena_when_settings_fail(monkeypatch):
    """An unreadable setting must not stop a session from opening; the default (off) holds."""

    class _Broken:
        def __init__(self):
            raise ValueError("bad .env")

    monkeypatch.setattr("bibr.config.MlOptions", _Broken)
    options = SimpleNamespace()
    onnx_providers.apply_cpu_memory(options)
    assert options.enable_cpu_mem_arena is False


def test_create_session_cpu_arena_opt_in_is_noop_for_cuda():
    """The flag must not change CUDA sessions: the CUDA EP manages its own
    arena and disabling the CPU arena there is unverified."""
    mock_ort = _cuda_build_ort()
    recorded: dict = {}

    class _RecordingOptions:
        def __setattr__(self, name, value):
            recorded[name] = value

        def add_session_config_entry(self, key, value):
            recorded[f"config:{key}"] = value

    mock_ort.SessionOptions = _RecordingOptions
    mock_ort.InferenceSession.return_value.get_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session(
            "model.onnx", device="cuda", model_name="layout", disable_cpu_arena=True
        )

    assert device == "cuda"
    assert "enable_cpu_mem_arena" not in recorded


def test_cpu_ort_session_options_disables_the_arena():
    """The wtpsplit ort_kwargs helper carries enable_cpu_mem_arena=False."""
    ort = pytest.importorskip("onnxruntime")

    options = onnx_providers.cpu_ort_session_options()

    assert isinstance(options, ort.SessionOptions)
    assert options.enable_cpu_mem_arena is False


def test_cpu_ort_session_options_is_none_without_onnxruntime():
    """Without onnxruntime there is nothing to build options for (SaT skips
    ort_kwargs then)."""
    with patch.dict("sys.modules", {"onnxruntime": None}):
        assert onnx_providers.cpu_ort_session_options() is None


_SESSION_ARENA_OOM = (
    "[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: "
    "/onnxruntime_src/onnxruntime/core/framework/bfc_arena.cc:358 void* "
    "onnxruntime::BFCArena::AllocateRawInternal(size_t, bool, onnxruntime::Stream*) "
    "Failed to allocate memory for requested buffer of size 384003072"
)


def _ort_whose_sessions_fail(message: str, *, fail_on: str = "CUDAExecutionProvider"):
    """A mock CUDA-build onnxruntime whose sessions with *fail_on* in their chain raise *message*."""
    mock_ort = _cuda_build_ort()
    opened: list[dict] = []

    class _RecordingOptions:
        def __init__(self):
            object.__setattr__(self, "written", {})

        def __setattr__(self, name, value):
            self.written[name] = value

        def add_session_config_entry(self, key, value):
            self.written[f"config:{key}"] = value

    cpu_session = MagicMock()
    cpu_session.get_providers.return_value = ["CPUExecutionProvider"]

    def open_session(path, sess_options=None, providers=None):
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        opened.append({"providers": names, "options": dict(sess_options.written)})
        if fail_on in names:
            raise RuntimeError(message)
        return cpu_session

    mock_ort.SessionOptions = _RecordingOptions
    mock_ort.InferenceSession.side_effect = open_session
    return mock_ort, opened, cpu_session


@pytest.mark.parametrize("disable_cpu_arena", [True, False])
def test_create_session_opens_on_cpu_when_the_cuda_session_is_out_of_memory(
    caplog, disable_cpu_arena
):
    mock_ort, opened, cpu_session = _ort_whose_sessions_fail(_SESSION_ARENA_OOM)
    with (
        patch.dict("sys.modules", {"onnxruntime": mock_ort}),
        caplog.at_level(logging.WARNING, logger="bibr.utils.onnx_providers"),
    ):
        session, device = onnx_providers.create_session(
            "model.onnx", model_name="layout", disable_cpu_arena=disable_cpu_arena
        )

    assert device == "cpu"
    if disable_cpu_arena:
        assert session is cpu_session
    else:
        assert session._session is cpu_session
    assert [o["providers"] for o in opened] == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    expected = {
        "log_severity_level": 3,
        "intra_op_num_threads": onnx_providers.cpu_session_threads(),
        "inter_op_num_threads": 1,
        "config:session.intra_op.allow_spinning": "0",
    }
    if disable_cpu_arena:
        expected["enable_cpu_mem_arena"] = False
    assert opened[1]["options"] == expected
    # The CUDA attempt caps host CPU threads independently of CPU-only settings.
    assert 1 <= opened[0]["options"]["intra_op_num_threads"] <= 2
    assert opened[0]["options"]["inter_op_num_threads"] == 1
    assert opened[0]["options"]["config:session.intra_op.allow_spinning"] == "0"
    assert (
        "layout could not open its CUDA session: GPU out of memory (RuntimeError); "
        "opening it on the CPU"
    ) in caplog.text
    assert "requested CUDA" not in caplog.text


@pytest.mark.parametrize("fail_on", ["CUDAExecutionProvider", "none"])
def test_explicit_cpu_options_survive_cuda_oom_or_provider_drop(monkeypatch, fail_on):
    monkeypatch.setenv("ML_ONNX_THREADS", "7")
    cpu = onnx_providers.OnnxCpuSettings(threads=2, spinning=True, arena=False, shrink=False)
    mock_ort, opened, cpu_session = _ort_whose_sessions_fail(_SESSION_ARENA_OOM, fail_on=fail_on)
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        session, device = onnx_providers.create_session(
            "model.onnx", device="cuda", cpu_settings=cpu
        )
    assert device == "cpu"
    assert session is cpu_session
    assert len(opened) == 2
    assert 1 <= opened[0]["options"]["intra_op_num_threads"] <= 2
    assert opened[0]["options"]["config:session.intra_op.allow_spinning"] == "0"
    assert opened[1]["options"]["intra_op_num_threads"] == 2
    assert opened[1]["options"]["enable_cpu_mem_arena"] is False
    assert "config:session.intra_op.allow_spinning" not in opened[1]["options"]


def test_explicit_threads_reach_openvino_compilation(monkeypatch, tmp_path):
    monkeypatch.setenv("ML_ONNX_THREADS", "3")
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(openvino_runtime, "should_use_openvino_cpu", lambda *a, **k: True)
    monkeypatch.setattr(openvino_runtime, "openvino_int8_enabled", lambda: False)
    monkeypatch.setattr(openvino_runtime, "_ov_cache_root", lambda: tmp_path)
    core = MagicMock()
    monkeypatch.setattr(openvino_runtime, "_get_ov_core", lambda: core)
    cpu = onnx_providers.OnnxCpuSettings(threads=2, spinning=False, arena=False, shrink=False)
    with patch.dict("sys.modules", {"onnxruntime": _cuda_build_ort(), "openvino": MagicMock()}):
        session, _ = onnx_providers.create_session(
            "model.onnx",
            model_name="NER reference parser (ONNX)",
            device="cpu",
            allow_mlx=False,
            cpu_settings=cpu,
        )
    assert isinstance(session, openvino_runtime.OpenVinoSession)
    assert core.compile_model.call_args.args[2]["INFERENCE_NUM_THREADS"] == "2"


def test_create_session_raises_other_cuda_session_failures():
    mock_ort, opened, _ = _ort_whose_sessions_fail(
        "[ONNXRuntimeError] : 1 : FAIL : CUDA failure 100: no CUDA-capable device is detected"
    )
    with (
        patch.dict("sys.modules", {"onnxruntime": mock_ort}),
        pytest.raises(RuntimeError, match="no CUDA-capable device"),
    ):
        onnx_providers.create_session("model.onnx", model_name="layout")
    assert len(opened) == 1


def test_create_session_raises_a_cpu_sessions_arena_failure():
    """ORT's CPU arena words its failures like the CUDA one; that is no GPU shortage."""
    mock_ort, opened, _ = _ort_whose_sessions_fail(
        _SESSION_ARENA_OOM, fail_on="CPUExecutionProvider"
    )
    with (
        patch.dict("sys.modules", {"onnxruntime": mock_ort}),
        pytest.raises(RuntimeError, match="BFCArena"),
    ):
        onnx_providers.create_session("model.onnx", device="cpu", model_name="layout")
    assert len(opened) == 1


# -- CPU thread sizing --------------------------------------------------------


def _cgroup_tree(tmp_path, *, own="/", files=None):
    """A fake /proc/self/cgroup and /sys/fs/cgroup; *files* maps relative path to content."""
    proc = tmp_path / "proc_cgroup"
    proc.write_text(f"0::{own}\n")
    root = tmp_path / "cg"
    root.mkdir()
    for rel, content in (files or {}).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return str(proc), str(root)


def test_cgroup_cpu_limit_reads_the_container_quota(tmp_path):
    proc, root = _cgroup_tree(tmp_path, files={"cpu.max": "250000 100000\n"})
    assert onnx_providers._cgroup_cpu_limit(proc, root) == 2.5


def test_cgroup_cpu_limit_is_none_when_unlimited(tmp_path):
    proc, root = _cgroup_tree(tmp_path, files={"cpu.max": "max 100000\n"})
    assert onnx_providers._cgroup_cpu_limit(proc, root) is None


def test_cgroup_cpu_limit_takes_the_smallest_quota_up_the_tree(tmp_path):
    proc, root = _cgroup_tree(
        tmp_path,
        own="/a/b",
        files={
            "a/b/cpu.max": "max 100000\n",
            "a/cpu.max": "400000 100000\n",
            "cpu.max": "800000 100000\n",
        },
    )
    assert onnx_providers._cgroup_cpu_limit(proc, root) == 4.0


def test_cgroup_cpu_limit_reads_cgroup_v1(tmp_path):
    proc, root = _cgroup_tree(
        tmp_path,
        files={"cpu/cpu.cfs_quota_us": "150000\n", "cpu/cpu.cfs_period_us": "100000\n"},
    )
    assert onnx_providers._cgroup_cpu_limit(proc, root) == 1.5


def test_cgroup_cpu_limit_v1_unlimited_is_none(tmp_path):
    proc, root = _cgroup_tree(
        tmp_path,
        files={"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"},
    )
    assert onnx_providers._cgroup_cpu_limit(proc, root) is None


def test_cgroup_cpu_limit_is_none_without_cgroup_files(tmp_path):
    assert (
        onnx_providers._cgroup_cpu_limit(str(tmp_path / "missing"), str(tmp_path / "none")) is None
    )


def test_available_cpu_count_follows_the_affinity_mask(monkeypatch):
    monkeypatch.setattr(onnx_providers.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        onnx_providers.os, "sched_getaffinity", lambda _pid: {4, 5, 6, 7}, raising=False
    )
    monkeypatch.setattr(onnx_providers, "_cgroup_cpu_limit", lambda: None)
    assert onnx_providers.available_cpu_count() == 4


def test_available_cpu_count_follows_the_cgroup_quota_rounded_up(monkeypatch):
    monkeypatch.setattr(onnx_providers.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        onnx_providers.os, "sched_getaffinity", lambda _pid: set(range(16)), raising=False
    )
    monkeypatch.setattr(onnx_providers, "_cgroup_cpu_limit", lambda: 2.5)
    assert onnx_providers.available_cpu_count() == 3
    monkeypatch.setattr(onnx_providers, "_cgroup_cpu_limit", lambda: 0.25)
    assert onnx_providers.available_cpu_count() == 1


def test_available_cpu_count_without_affinity_support(monkeypatch):
    """macOS has no sched_getaffinity: the machine's CPU count stands."""
    monkeypatch.setattr(onnx_providers.os, "cpu_count", lambda: 8)
    monkeypatch.delattr(onnx_providers.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(onnx_providers, "_cgroup_cpu_limit", lambda: None)
    assert onnx_providers.available_cpu_count() == 8


def test_cpu_session_threads_caps_default_and_prefers_explicit_setting(monkeypatch):
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 1)
    assert onnx_providers.cpu_session_threads(0) == 1
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 8)
    assert onnx_providers.cpu_session_threads(0) == 4
    assert onnx_providers.cpu_session_threads(3) == 3
    assert onnx_providers.cpu_data_parallel_workers(2, cap=6) == 4
    assert onnx_providers.cpu_data_parallel_workers(4, cap=6) == 2


class _Options:
    def __init__(self):
        self.entries: dict[str, str] = {}

    def add_session_config_entry(self, key, value):
        self.entries[key] = value


def test_apply_cpu_threading_sizes_the_pool_and_stops_spinning(monkeypatch):
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(onnx_providers, "_onnx_thread_settings", lambda: (0, False))
    options = _Options()
    onnx_providers.apply_cpu_threading(options)
    assert options.intra_op_num_threads == 4
    assert options.entries == {"session.intra_op.allow_spinning": "0"}


def test_apply_cpu_threading_honours_settings(monkeypatch):
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 16)
    monkeypatch.setattr(onnx_providers, "_onnx_thread_settings", lambda: (2, True))
    options = _Options()
    onnx_providers.apply_cpu_threading(options)
    assert options.intra_op_num_threads == 2
    assert options.entries == {}


def test_ml_options_read_the_ml_env(monkeypatch):
    from bibr.config import MlOptions

    monkeypatch.setenv("ML_ONNX_THREADS", "3")
    monkeypatch.setenv("ML_ONNX_SPINNING", "true")
    options = MlOptions()
    assert (options.onnx_threads, options.onnx_spinning) == (3, True)
    monkeypatch.delenv("ML_ONNX_THREADS")
    monkeypatch.delenv("ML_ONNX_SPINNING")
    options = MlOptions()
    assert (options.onnx_threads, options.onnx_spinning) == (0, False)


def test_onnx_thread_settings_read_the_environment(monkeypatch):
    monkeypatch.setenv("BIBR_DISABLE_DOTENV", "1")
    monkeypatch.setenv("ML_ONNX_THREADS", "5")
    monkeypatch.setenv("ML_ONNX_SPINNING", "true")
    assert onnx_providers._onnx_thread_settings() == (5, True)


def test_onnx_thread_settings_read_the_dotenv_chain(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("ML_ONNX_THREADS=3\nML_ONNX_SPINNING=true\n")
    monkeypatch.setenv("BIBR_ENV_FILE", str(env_file))
    monkeypatch.delenv("BIBR_DISABLE_DOTENV", raising=False)
    monkeypatch.delenv("ML_ONNX_THREADS", raising=False)
    monkeypatch.delenv("ML_ONNX_SPINNING", raising=False)
    assert onnx_providers._onnx_thread_settings() == (3, True)
    monkeypatch.setenv("ML_ONNX_THREADS", "2")  # a real environment variable wins
    assert onnx_providers._onnx_thread_settings() == (2, True)


def test_onnx_thread_settings_default_when_unset_or_invalid(monkeypatch):
    monkeypatch.setenv("BIBR_DISABLE_DOTENV", "1")
    monkeypatch.delenv("ML_ONNX_THREADS", raising=False)
    monkeypatch.delenv("ML_ONNX_SPINNING", raising=False)
    assert onnx_providers._onnx_thread_settings() == (0, False)
    monkeypatch.setenv("ML_ONNX_THREADS", "many")
    assert onnx_providers._onnx_thread_settings() == (0, False)
    monkeypatch.setenv("ML_ONNX_THREADS", "-2")
    assert onnx_providers._onnx_thread_settings() == (0, False)


def test_cpu_session_gets_the_thread_settings_and_cuda_session_does_not():
    mock_ort, recorded = _cpu_only_ort_with_recording_options()
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        onnx_providers.create_session("model.onnx", device="cpu", model_name="layout")
    assert recorded["intra_op_num_threads"] == onnx_providers.cpu_session_threads()
    assert recorded["config:session.intra_op.allow_spinning"] == "0"


def test_cuda_session_caps_host_cpu_threads_without_spinning():
    mock_ort = _cuda_build_ort()
    recorded: dict = {}

    class _RecordingOptions:
        def __setattr__(self, name, value):
            recorded[name] = value

        def add_session_config_entry(self, key, value):
            recorded[f"config:{key}"] = value

    mock_ort.SessionOptions = _RecordingOptions
    mock_ort.InferenceSession.return_value.get_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session("model.onnx", device="cuda", model_name="layout")
    assert device == "cuda"
    assert 1 <= recorded["intra_op_num_threads"] <= 2
    assert recorded["inter_op_num_threads"] == 1
    assert recorded["config:session.intra_op.allow_spinning"] == "0"
    assert {k for k in recorded if k.startswith("config:")} <= {
        "config:session.intra_op.allow_spinning",
        "config:session.use_env_allocators",
    }


def test_cpu_ort_session_options_carry_the_thread_settings(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(onnx_providers, "_onnx_thread_settings", lambda: (3, False))

    options = onnx_providers.cpu_ort_session_options()

    assert isinstance(options, ort.SessionOptions)
    assert options.intra_op_num_threads == 3
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_open_ort_session_caches_and_reloads_preoptimized_cpu_graph(monkeypatch, tmp_path):
    """The first CPU open writes a pre-optimized graph; it and all later ones run on that file."""
    cache_dir = tmp_path / "ort_cache"
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)

    model_path = tmp_path / "tiny.onnx"
    model_path.write_bytes(b"fake-onnx-model")

    calls: list[dict] = []

    class _FakeLevel:
        ORT_DISABLE_ALL = 0
        ORT_ENABLE_ALL = 99

    class _FakeOptions:
        graph_optimization_level = _FakeLevel.ORT_ENABLE_ALL
        optimized_model_filepath = ""
        add_session_config_entry = MagicMock()

    class _FakeOrt:
        __version__ = "1.99.0"
        GraphOptimizationLevel = _FakeLevel

        @staticmethod
        def InferenceSession(path, sess_options=None, providers=None):
            calls.append(
                {
                    "path": path,
                    "level": sess_options.graph_optimization_level,
                    "opt_out": sess_options.optimized_model_filepath,
                }
            )
            if sess_options.optimized_model_filepath:
                from pathlib import Path

                Path(sess_options.optimized_model_filepath).write_bytes(b"optimized-graph")
            return MagicMock()

    # 1. Cache miss: opens the original model to fill the cache, then the cached file.
    opts1 = _FakeOptions()
    onnx_providers.open_ort_session(_FakeOrt, model_path, opts1, ["CPUExecutionProvider"])
    assert calls[0]["path"] == str(model_path)
    assert calls[0]["level"] == _FakeLevel.ORT_ENABLE_ALL
    (cached,) = cache_dir.iterdir()
    assert calls[0]["opt_out"].endswith(f".tmp{os.sep}{cached.name}")
    assert cached.read_bytes() == b"optimized-graph"

    # 2. Cache hit: opens cached file directly with ORT_DISABLE_ALL.
    opts2 = _FakeOptions()
    onnx_providers.open_ort_session(_FakeOrt, model_path, opts2, ["CPUExecutionProvider"])
    from_cache = {"path": str(cached), "level": _FakeLevel.ORT_DISABLE_ALL, "opt_out": ""}
    assert calls[1:] == [from_cache, from_cache]


def test_open_ort_session_falls_back_on_corrupt_cache(monkeypatch, tmp_path):
    cache_dir = tmp_path / "ort_cache"
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)

    model_path = tmp_path / "tiny.onnx"
    model_path.write_bytes(b"fake-onnx-model")

    class _FakeLevel:
        ORT_DISABLE_ALL = 0
        ORT_ENABLE_ALL = 99

    class _FakeOptions:
        graph_optimization_level = _FakeLevel.ORT_ENABLE_ALL
        optimized_model_filepath = ""
        add_session_config_entry = MagicMock()

    class _FakeOrt:
        __version__ = "1.99.0"
        GraphOptimizationLevel = _FakeLevel

        @staticmethod
        def InferenceSession(path, sess_options=None, providers=None):
            if str(cache_dir) in path:
                raise RuntimeError("corrupt cache")
            return "recovered"

    path = onnx_providers._graph_cache_path(model_path, ["CPUExecutionProvider"], _FakeOrt)
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = path.with_name(f"{path.name}.0123456789ab.onnx")
    cached.write_bytes(b"corrupt")

    opts = _FakeOptions()
    sess = onnx_providers.open_ort_session(_FakeOrt, model_path, opts, ["CPUExecutionProvider"])
    assert sess == "recovered"
    assert not cached.exists()
    assert opts.graph_optimization_level == _FakeLevel.ORT_ENABLE_ALL


def test_cached_graphs_of_avx512_processors_are_kept_apart(monkeypatch, tmp_path):
    """A graph written with AVX-512 gives empty papers without it: one home directory, two machines."""
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BIBR_ORT_GRAPH_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"a model")

    paths = {}
    for table in ({"AVX2": True, "AVX512F": False}, {"AVX2": True, "AVX512F": True}, {}, None):
        features = SimpleNamespace() if table is None else SimpleNamespace(__cpu_features__=table)
        monkeypatch.setattr(onnx_providers.importlib, "import_module", lambda name, f=features: f)
        paths[str(table)] = onnx_providers._graph_cache_path(model, ["CPUExecutionProvider"], ort)

    avx2, avx512, no_entry, no_table = paths.values()
    assert avx512 != avx2
    # A NumPy without its private table, or without this entry, means no flag.
    assert no_entry == no_table == avx2


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="x86 only")
def test_numpy_still_lists_avx512():
    """If this fails, NumPy moved its table and _cpu_has_avx512 needs another source."""
    from numpy._core._multiarray_umath import __cpu_features__

    assert isinstance(__cpu_features__["AVX512F"], bool)
    assert onnx_providers._cpu_has_avx512() is __cpu_features__["AVX512F"]


def test_single_call_cpu_threads_and_run_cpu_dp_bounded(monkeypatch):
    import threading
    import time

    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 20)
    assert onnx_providers.single_call_cpu_threads(0) == 6
    assert onnx_providers.single_call_cpu_threads(3) == 3

    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 8)
    assert onnx_providers.single_call_cpu_threads(0) == 4

    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 2)
    assert onnx_providers.single_call_cpu_threads(0) == 2

    # Rolling-window helper preserves input order and caps concurrent tasks.
    assert onnx_providers.run_cpu_dp_bounded([], lambda x: x * 2, workers=4) == []
    assert onnx_providers.run_cpu_dp_bounded([7], lambda x: x * 2, workers=4) == [14]

    lock = threading.Lock()
    active = 0
    peak = 0

    def _work(val: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01 * (5 - (val % 5)))
        with lock:
            active -= 1
        return val * 10

    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 16)
    out = onnx_providers.run_cpu_dp_bounded(list(range(8)), _work, workers=3)
    assert out == [i * 10 for i in range(8)]
    assert 1 <= peak <= 3


def test_arena_shrinking_session_run_with_ort_values_respects_defer():
    seen: list[object] = []

    class _FakeSess:
        def run_with_ort_values(self, output_names, input_dict, run_options=None):
            seen.append(run_options)
            return ["ok"]

    shrink_opt = object()
    wrapped = onnx_providers._ArenaShrinkingSession(_FakeSess(), shrink_opt)
    assert wrapped.run_with_ort_values(["y"], {"x": 1}) == ["ok"]
    with onnx_providers.defer_arena_shrink(wrapped):
        assert wrapped.run_with_ort_values(["y"], {"x": 1}) == ["ok"]
    assert wrapped.run_with_ort_values(["y"], {"x": 1}) == ["ok"]
    assert seen == [shrink_opt, None, shrink_opt]


def test_cpu_data_parallel_workers_scales_on_wide_hosts(monkeypatch):
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 12)
    assert onnx_providers.cpu_data_parallel_workers(4, cap=6) == 4
    monkeypatch.setattr(onnx_providers, "available_cpu_count", lambda: 20)
    assert onnx_providers.cpu_data_parallel_workers(4, cap=6) == 6
    assert onnx_providers.cpu_data_parallel_workers(4, cap=8) == 8


def test_create_session_registers_shared_cuda_arena_when_enabled(monkeypatch):
    monkeypatch.setenv("BIBR_CUDA_SHARED_ARENA", "1")
    monkeypatch.setattr(onnx_providers, "_REGISTERED_CUDA_ARENAS", set())
    mock_ort = _cuda_build_ort()
    recorded: dict = {}

    class _RecordingOptions:
        def __setattr__(self, name, value):
            recorded[name] = value

        def add_session_config_entry(self, key, value):
            recorded[f"config:{key}"] = value

    mock_ort.SessionOptions = _RecordingOptions
    mock_ort.InferenceSession.return_value.get_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
        _, device = onnx_providers.create_session("model.onnx", device="cuda", model_name="layout")
    assert device == "cuda"
    mock_ort.create_and_register_allocator_v2.assert_called_once()
    assert recorded.get("config:session.use_env_allocators") == "1"

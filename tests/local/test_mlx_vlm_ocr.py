"""Managed Apple Silicon PaddleOCR-VL runtime tests."""

from unittest.mock import AsyncMock, MagicMock

import pytest


def _mk_server(monkeypatch, **kwargs):
    from bibr.local import mlx_vlm_ocr as mod

    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod.subprocess, "Popen", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(mod.MlxVlmOcrServer, "_wait_until_ready", lambda self: None)
    return mod, mod.MlxVlmOcrServer(**kwargs)


def test_uv_fallback_launches_exact_pinned_mlx_vlm_tool(monkeypatch):
    mod, _server = _mk_server(monkeypatch, model="olragon/PaddleOCR-VL-1.6-8bit")

    cmd = mod.subprocess.Popen.call_args.args[0]
    assert cmd[:10] == [
        "uv",
        "tool",
        "run",
        "--from",
        "mlx-vlm==0.6.3",
        # mlx-vlm 0.6.3 takes any newer mlx-lm, and with 0.32 its /health
        # answers 500 for ever: every scan on such a Mac failed to start.
        "--with",
        "mlx-lm<0.32",
        "mlx_vlm.server",
        "--model",
        "olragon/PaddleOCR-VL-1.6-8bit",
    ]
    assert cmd[-4:] == ["--host", "127.0.0.1", "--port", "8775"]


@pytest.mark.parametrize(
    ("on_path", "starts"),
    [({"uv"}, True), ({"mlx_vlm.server"}, True), (set(), False)],
)
def test_the_preflight_knows_whether_mlx_vlm_can_be_launched(monkeypatch, on_path, starts):
    """Without uv and mlx-vlm the run failed only after the layout model had loaded."""
    from bibr.local import mlx_vlm_ocr
    from bibr.ocr.registry import local_runtime_unavailable_reason

    monkeypatch.setattr(
        mlx_vlm_ocr.shutil, "which", lambda name: f"/usr/bin/{name}" if name in on_path else None
    )
    monkeypatch.setattr(mlx_vlm_ocr.importlib.util, "find_spec", lambda name: None)

    reason = local_runtime_unavailable_reason("paddle-mlx-vlm")

    assert (reason is None) == starts
    if reason is not None:
        assert "https://docs.astral.sh/uv/" in reason


def test_mlx_vlm_ignores_the_rapid_mlx_extra_args(monkeypatch):
    """Each Paddle Apple-Silicon runtime reads only its own extra args (local-runtimes-17)."""
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.ocr.paddle_mlx_extra_args = "--mlx-vlm-only-flag 1"
    settings.ocr.paddle_rapid_mlx_extra_args = "--rapid-mlx-only-flag 2"
    mod, _server = _mk_server(monkeypatch, settings=settings)

    cmd = mod.subprocess.Popen.call_args.args[0]
    assert cmd[-2:] == ["--mlx-vlm-only-flag", "1"]
    assert "--rapid-mlx-only-flag" not in cmd


def test_mlx_vlm_server_smoke_uses_paddle_client(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    settings = GlobalSettings()
    server = mod.MlxVlmOcrServer.__new__(mod.MlxVlmOcrServer)
    server._settings = settings
    server._model = "olragon/PaddleOCR-VL-1.6-8bit"
    server._port = 8775
    client = MagicMock()
    client.recognize = AsyncMock(return_value="OCR OK")
    client.shutdown = AsyncMock()
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock(return_value=client))

    server._run_smoke()

    client.recognize.assert_awaited_once()
    assert client.recognize.call_args.args[1] == "OCR:"
    client.shutdown.assert_awaited_once()


def test_mlx_vlm_smoke_tears_the_client_down_in_its_own_loop(monkeypatch):
    """The httpx pool is bound to the loop that created it.

    Running the request in one ``asyncio.run`` and the teardown in a second
    raised ``RuntimeError: Event loop is closed`` out of the ``finally``,
    replacing a successful smoke result — so the backend could never start.
    """
    import asyncio

    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    class LoopBoundClient:
        def __init__(self, **_kwargs):
            self.loop = None

        async def recognize(self, _image, _prompt):
            self.loop = asyncio.get_running_loop()
            return "OCR OK"

        async def shutdown(self):
            if asyncio.get_running_loop() is not self.loop:
                raise RuntimeError("Event loop is closed")

    settings = GlobalSettings()
    server = mod.MlxVlmOcrServer.__new__(mod.MlxVlmOcrServer)
    server._settings = settings
    server._model = "olragon/PaddleOCR-VL-1.6-8bit"
    server._port = 8775
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", LoopBoundClient)

    server._run_smoke()


def test_mlx_vlm_reused_listener_must_pass_strict_smoke(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    popen = MagicMock()
    killpg = MagicMock()
    client = MagicMock()
    client.recognize = AsyncMock(return_value="OCR OK")
    client.shutdown = AsyncMock()
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock(return_value=client))

    server = mod.MlxVlmOcrServer(settings=GlobalSettings())

    client.recognize.assert_awaited_once()
    assert server.loaded is True
    assert server._process is None
    popen.assert_not_called()
    killpg.assert_not_called()


def test_mlx_vlm_reuse_rejects_failed_smoke_without_shutdown(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import mlx_vlm_ocr as mod

    popen = MagicMock()
    killpg = MagicMock()
    client = MagicMock()
    client.recognize = AsyncMock(return_value="")
    client.shutdown = AsyncMock()
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock(return_value=client))

    with pytest.raises(UpstreamServiceError, match="smoke"):
        mod.MlxVlmOcrServer(settings=GlobalSettings())

    popen.assert_not_called()
    killpg.assert_not_called()


@pytest.mark.parametrize("result", ["", "OCR missing", "OK missing"])
def test_mlx_vlm_server_rejects_nonmatching_smoke(monkeypatch, result):
    from bibr.config import GlobalSettings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import mlx_vlm_ocr as mod

    server = mod.MlxVlmOcrServer.__new__(mod.MlxVlmOcrServer)
    server._settings = GlobalSettings()
    server._model = "olragon/PaddleOCR-VL-1.6-8bit"
    server._port = 8775
    client = MagicMock()
    client.recognize = AsyncMock(return_value=result)
    client.shutdown = AsyncMock()
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock(return_value=client))

    with pytest.raises(UpstreamServiceError, match="smoke"):
        server._run_smoke()


@pytest.mark.asyncio
async def test_client_delegates_to_paddle_http_client(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    server = MagicMock(loaded=True)
    http = MagicMock()
    http.recognize = AsyncMock(return_value="text")
    http.shutdown = AsyncMock()
    monkeypatch.setattr(mod, "MlxVlmOcrServer", MagicMock(return_value=server))
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock(return_value=http))

    client = mod.PaddleMlxVlmOcrClient(settings=GlobalSettings())
    assert client.name == "paddle-mlx-vlm"
    assert await client.recognize("image", "OCR:") == "text"
    await client.shutdown()
    http.recognize.assert_awaited_once_with("image", "OCR:")
    http.shutdown.assert_awaited_once()
    server.shutdown.assert_called_once()


def test_model_only_client_constructor_uses_one_model_for_server_and_http(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    server = MagicMock(base_url="http://localhost:8775", loaded=True)
    server_factory = MagicMock(return_value=server)
    http_factory = MagicMock()
    monkeypatch.setattr(mod, "MlxVlmOcrServer", server_factory)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", http_factory)

    mod.PaddleMlxVlmOcrClient(model="custom/PaddleOCR-VL", settings=GlobalSettings())

    assert server_factory.call_args.kwargs["model"] == "custom/PaddleOCR-VL"
    assert http_factory.call_args.kwargs["model"] == "custom/PaddleOCR-VL"


def test_requested_model_path_beats_candidate_model(monkeypatch):
    """An explicit `--ocr-model` request wins over the candidate default.

    The factory passes the raw requested model as `model_path` and the
    winning candidate's model as `model`; the request must be launched, as
    on main — the candidate is only the default when nothing was requested.
    """
    from bibr.config import GlobalSettings
    from bibr.local import mlx_vlm_ocr as mod

    server = MagicMock(base_url="http://localhost:8775", loaded=True)
    server_factory = MagicMock(return_value=server)
    http_factory = MagicMock()
    monkeypatch.setattr(mod, "MlxVlmOcrServer", server_factory)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", http_factory)

    mod.PaddleMlxVlmOcrClient(
        model="candidate/PaddleOCR-VL",
        model_path="requested/PaddleOCR-VL",
        settings=GlobalSettings(),
    )

    assert server_factory.call_args.kwargs["model"] == "requested/PaddleOCR-VL"
    assert http_factory.call_args.kwargs["model"] == "requested/PaddleOCR-VL"


def test_uv_launch_tries_offline_first_so_expired_pypi_cache_works_without_internet(monkeypatch):
    """uv's PyPI metadata expires after 10 minutes; launching with UV_OFFLINE=1 first keeps
    warm cached environments working offline without touching PyPI."""
    from bibr.utils import hf_cache

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: False)
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: False)
    mod, _server = _mk_server(monkeypatch)

    env = mod.subprocess.Popen.call_args.kwargs["env"]
    assert env["UV_OFFLINE"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"


def test_uv_launch_falls_back_online_once_on_cold_cache(monkeypatch):
    """If uv's local cache does not yet hold mlx-vlm, retry once without UV_OFFLINE."""
    from bibr.local import mlx_vlm_ocr as mod
    from bibr.utils import hf_cache

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: False)
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: True)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod.os, "killpg", MagicMock(), raising=False)

    seen_envs: list[dict[str, str]] = []

    def fake_popen(_cmd, **kwargs):
        seen_envs.append(dict(kwargs["env"]))
        return MagicMock()

    attempts = 0

    def fake_wait(self):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(
                "PaddleOCR-VL MLX-VLM process exited during startup (code 2): "
                "Packages were unavailable because the network was disabled"
            )

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod.MlxVlmOcrServer, "_wait_until_ready", fake_wait)

    mod.MlxVlmOcrServer()

    assert len(seen_envs) == 2
    assert seen_envs[0].get("UV_OFFLINE") == "1"
    assert "UV_OFFLINE" not in seen_envs[1]


def test_uv_launch_does_not_retry_online_when_hf_hub_offline_is_set(monkeypatch):
    from bibr.local import mlx_vlm_ocr as mod
    from bibr.utils import hf_cache

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: True)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod.os, "killpg", MagicMock(), raising=False)
    popen = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(
        mod.MlxVlmOcrServer,
        "_wait_until_ready",
        lambda self: (_ for _ in ()).throw(
            RuntimeError("Packages were unavailable because the network was disabled")
        ),
    )

    with pytest.raises(RuntimeError, match="UV_OFFLINE=0"):
        mod.MlxVlmOcrServer()

    assert popen.call_count == 1


def test_uv_launch_retries_online_after_interrupted_first_install_uv_013_message(monkeypatch):
    """When uv has cached metadata but a wheel was interrupted, retry online once."""
    from bibr.local import mlx_vlm_ocr as mod
    from bibr.utils import hf_cache

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(hf_cache, "hub_offline", lambda: False)
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: True)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod.os, "killpg", MagicMock(), raising=False)

    seen_offline: list[str | None] = []

    def fake_popen(_cmd, **kwargs):
        seen_offline.append(kwargs["env"].get("UV_OFFLINE"))
        return MagicMock()

    def fake_wait(_self):
        if seen_offline[-1] == "1":
            raise RuntimeError(
                "PaddleOCR-VL MLX-VLM process exited during startup (code 1): error: Failed to "
                "download `numpy==2.3.5`\n  cause: Network connectivity is disabled, but the "
                "requested data wasn't found in the cache: https://files.pythonhosted.org/x.whl"
            )

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod.MlxVlmOcrServer, "_wait_until_ready", fake_wait)

    mod.MlxVlmOcrServer()

    assert seen_offline == ["1", None]


def test_vllm_server_env_does_not_force_uv_offline_when_only_hf_hub_offline_is_set(monkeypatch):
    """HF_HUB_OFFLINE keeps Hugging Face offline without locking out uv upgrades on vLLM."""
    from huggingface_hub import constants

    from bibr.local.http_runtime import vllm_server_env
    from bibr.utils import hf_cache

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    env = vllm_server_env("key")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "UV_OFFLINE" not in env

    # When the Hub genuinely does not answer (truly offline), both HF and uv go offline.
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(hf_cache, "hub_answers", lambda: False)
    offline_env = vllm_server_env("key")
    assert offline_env["HF_HUB_OFFLINE"] == "1"
    assert offline_env["UV_OFFLINE"] == "1"


def test_vllm_uv_launch_tries_offline_first_and_retries_online_even_with_hf_hub_offline(
    monkeypatch,
):
    """vLLM via uv works offline under HF_HUB_OFFLINE=1 AND still upgrades via PyPI when online."""
    from huggingface_hub import constants

    from bibr.local import vllm_llm as mod

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(mod, "reuses_running_server", lambda *_a, **_k: False)
    monkeypatch.setattr(mod, "register_server_key", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "kill_process_group", lambda *_a, **_k: None)
    monkeypatch.setattr(mod.os, "killpg", MagicMock(), raising=False)
    monkeypatch.setattr(
        mod.VllmLlmServer,
        "_resolve_launch_cmd",
        staticmethod(lambda _m: ["uv", "tool", "run", "vllm"]),
    )

    seen_envs: list[dict[str, str]] = []

    def fake_popen(_cmd, **kwargs):
        seen_envs.append(dict(kwargs["env"]))
        return MagicMock()

    def fake_wait(_self):
        if len(seen_envs) == 1:
            raise RuntimeError("vllm was not found in the cache (network connectivity is disabled)")

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod.VllmLlmServer, "_wait_until_healthy", fake_wait)

    srv = mod.VllmLlmServer(model="scienceverse/bibr-extract-qwen35-4b", port=8779)
    srv._process = None

    assert len(seen_envs) == 2
    assert seen_envs[0]["HF_HUB_OFFLINE"] == "1"
    assert seen_envs[0]["UV_OFFLINE"] == "1"
    assert seen_envs[1]["HF_HUB_OFFLINE"] == "1"
    assert "UV_OFFLINE" not in seen_envs[1]


def test_vllm_ocr_uv_retry_preserves_local_media_dir_and_cleans_up_on_shutdown(
    tmp_path, monkeypatch
):
    """VllmOcrServer offline->online uv retry must keep --allowed-local-media-path alive."""
    from pathlib import Path

    from huggingface_hub import constants

    from bibr.local import vllm_ocr as mod

    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_a, **_k: False)
    monkeypatch.setattr(mod, "register_server_key", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "unregister_server_key", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "pause_startup_poll", lambda *_a, **_k: None)
    monkeypatch.setattr(mod.os, "killpg", MagicMock(), raising=False)
    monkeypatch.setattr("bibr.ocr.registry.paddle_vllm_unavailable_reason", lambda: None)
    monkeypatch.setattr("bibr.local.vllm_ocr.paddle_vllm_gpu_memory_utilization", lambda **_k: 0.4)
    monkeypatch.setattr(
        mod.VllmOcrServer,
        "_resolve_launch_cmd",
        staticmethod(lambda _m: ["uv", "tool", "run", "vllm", "serve", "m"]),
    )

    shm_stub = tmp_path / "shm"
    shm_stub.mkdir()
    real_mkdtemp = mod.tempfile.mkdtemp
    monkeypatch.setattr(
        mod.tempfile,
        "mkdtemp",
        lambda prefix="bibr-ocr-", dir=None: real_mkdtemp(prefix=prefix, dir=str(shm_stub)),
    )

    spawns: list[tuple[list[str], dict[str, str], bool]] = []

    def fake_popen(cmd, **kwargs):
        media_idx = cmd.index("--allowed-local-media-path")
        media_path = Path(cmd[media_idx + 1])
        spawns.append((list(cmd), dict(kwargs["env"]), media_path.is_dir()))
        proc = MagicMock()
        if len(spawns) == 1:
            proc.poll.return_value = 1
            proc.returncode = 1
        else:
            proc.poll.return_value = None
            proc.returncode = None
        return proc

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        mod.VllmOcrServer,
        "_read_stderr_tail",
        lambda _self: "vllm was not found in the cache (network connectivity is disabled)",
    )
    monkeypatch.setattr(
        mod,
        "request_bytes",
        lambda _url, **_kw: (200, "OK", b'{"data":[{"id":"paddle-ocr-vl-1.8"}]}'),
    )

    server = mod.VllmOcrServer(port=8789)
    assert len(spawns) == 2
    assert spawns[0][1]["UV_OFFLINE"] == "1" and spawns[0][2] is True
    assert "UV_OFFLINE" not in spawns[1][1] and spawns[1][2] is True
    media_dir = server.local_media_dir
    assert media_dir is not None and media_dir.is_dir()

    server.shutdown()
    assert server.local_media_dir is None
    assert not media_dir.exists()

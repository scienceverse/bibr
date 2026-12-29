"""Managed PaddleOCR-VL SGLang runtime and client."""

from __future__ import annotations

import signal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.config import GlobalSettings, Settings


def _mk_server(sglang_installed=True, cli_present=False, **kwargs):
    from bibr.local import sglang_ocr

    with (
        patch("bibr.ocr.registry._cuda_vram_gb", return_value=24.0),
        patch("importlib.util.find_spec", return_value=object() if sglang_installed else None),
        patch.object(
            sglang_ocr.shutil, "which", return_value="/usr/bin/sglang" if cli_present else None
        ),
        patch.object(sglang_ocr, "guard_managed_server_port", return_value=False),
        patch.object(sglang_ocr.subprocess, "Popen") as popen,
        patch.object(sglang_ocr.SglangOcrServer, "_wait_until_ready"),
    ):
        popen.return_value = MagicMock()
        return sglang_ocr.SglangOcrServer(**kwargs), popen


def test_sglang_launch_command_uses_verified_flags_and_local_media(monkeypatch):
    from bibr.local import sglang_ocr

    monkeypatch.setattr(Settings.ocr, "paddle_sglang_extra_args", "--dtype float16")
    monkeypatch.setattr(sglang_ocr.os, "killpg", MagicMock(), raising=False)
    server, popen = _mk_server(model="PaddlePaddle/PaddleOCR-VL-1.8", port=9124)

    cmd = popen.call_args.args[0]
    assert "-P" in cmd
    assert "sglang.launch_server" in cmd
    expected = {
        "--model-path": "PaddlePaddle/PaddleOCR-VL-1.8",
        "--host": "127.0.0.1",
        "--port": "9124",
        "--revision": "7ce6ff8e4aac449e61f6086641912161b09216ae",
        "--served-model-name": "paddle-ocr-vl-1.8",
        "--dtype": "bfloat16",
        "--mem-fraction-static": "0.21",
        "--context-length": "16384",
        "--max-running-requests": "64",
        "--chunked-prefill-size": "16384",
    }
    for opt, val in expected.items():
        assert cmd[cmd.index(opt) + 1] == val
    assert "--disable-radix-cache" in cmd
    assert "--enable-mixed-chunk" not in cmd
    assert "--trust-remote-code" in cmd
    assert cmd[-2:] == ["--dtype", "float16"]

    media_dir = server.local_media_dir
    if media_dir is not None:
        assert "--allow-local-media-files" in cmd
        assert cmd[cmd.index("--allowed-local-media-paths") + 1] == str(media_dir)
        assert media_dir.exists()
        server.shutdown()
        assert not media_dir.exists()


def test_sglang_fp16_accumulation_hook_and_dtype(monkeypatch):
    from bibr.local import sglang_ocr

    settings = GlobalSettings()
    settings.ocr.paddle_sglang_dtype = "float16"
    settings.ocr.paddle_sglang_allow_fp16_accumulation = True
    monkeypatch.setattr(sglang_ocr.os, "killpg", MagicMock(), raising=False)
    server, popen = _mk_server(
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        port=9125,
        settings=settings,
    )

    cmd = popen.call_args.args[0]
    env = popen.call_args.kwargs["env"]
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    media_dir = server.local_media_dir
    assert media_dir is not None
    hook_dir = media_dir / "_pyhook"
    hook_file = hook_dir / "sitecustomize.py"
    assert hook_file.is_file()
    assert "allow_fp16_accumulation = True" in hook_file.read_text(encoding="utf-8")
    assert env["PYTHONPATH"].startswith(str(hook_dir))

    server.shutdown()
    assert not media_dir.exists()


def test_sglang_dedicated_gpu_grants_larger_share_on_32gb():
    from bibr.local import sglang_ocr

    with (
        patch("bibr.ocr.registry._cuda_vram_gb", return_value=31.84),
        patch("bibr.ocr.registry._managed_gpu_vram_gb", return_value=31.84),
        patch("importlib.util.find_spec", return_value=object()),
        patch.object(sglang_ocr, "guard_managed_server_port", return_value=False),
        patch.object(sglang_ocr.subprocess, "Popen") as popen,
        patch.object(sglang_ocr.SglangOcrServer, "_wait_until_ready"),
    ):
        popen.return_value = MagicMock()
        sglang_ocr.SglangOcrServer(
            model="PaddlePaddle/PaddleOCR-VL-1.8",
            port=9126,
            dedicated_gpu=True,
        )

    cmd = popen.call_args.args[0]
    assert cmd[cmd.index("--mem-fraction-static") + 1] == "0.21"


def test_sglang_cli_fallback_when_module_absent():
    _server, popen = _mk_server(
        sglang_installed=False, cli_present=True, model="PaddlePaddle/PaddleOCR-VL-1.8"
    )
    cmd = popen.call_args.args[0]
    assert cmd[:4] == ["sglang", "serve", "--model-path", "PaddlePaddle/PaddleOCR-VL-1.8"]


def test_sglang_refuses_without_gpu_or_installation():
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import sglang_ocr

    with (
        patch("bibr.ocr.registry._cuda_vram_gb", return_value=None),
        patch.object(sglang_ocr, "guard_managed_server_port", return_value=False),
    ):
        with pytest.raises(UpstreamServiceError, match="no NVIDIA GPU"):
            sglang_ocr.SglangOcrServer(model="PaddlePaddle/PaddleOCR-VL-1.8")

    with (
        patch("bibr.ocr.registry._cuda_vram_gb", return_value=24.0),
        patch("importlib.util.find_spec", return_value=None),
        patch.object(sglang_ocr.shutil, "which", return_value=None),
        patch.object(sglang_ocr, "guard_managed_server_port", return_value=False),
    ):
        with pytest.raises(UpstreamServiceError, match="sglang is not installed"):
            sglang_ocr.SglangOcrServer(model="PaddlePaddle/PaddleOCR-VL-1.8")


def test_sglang_shutdown_terminates_process_group(monkeypatch):
    from bibr.local import sglang_ocr

    process = MagicMock(pid=456)
    server = sglang_ocr.SglangOcrServer.__new__(sglang_ocr.SglangOcrServer)
    server._process = process
    server._stderr_fh = MagicMock()
    server._stderr_log = None
    server._reused = False
    killpg = MagicMock()
    monkeypatch.setattr(sglang_ocr.os, "killpg", killpg, raising=False)

    server.shutdown()

    killpg.assert_called_once_with(456, signal.SIGTERM)
    process.wait.assert_called_once_with(timeout=sglang_ocr._TERM_GRACE_S)
    assert server._process is None


@pytest.mark.asyncio
async def test_sglang_client_delegates_protocol_and_never_sends_user_ocr_api_key(monkeypatch):
    from bibr.local import sglang_ocr

    settings = GlobalSettings()
    settings.ocr.api_key = "external-secret-key"

    server = MagicMock(
        base_url="http://127.0.0.1:8776", api_key="", local_media_dir=None, loaded=True
    )
    monkeypatch.setattr(sglang_ocr, "SglangOcrServer", MagicMock(return_value=server))
    client = sglang_ocr.PaddleSglangOcrClient(settings=settings)
    try:
        assert client.name == "paddle-sglang"
        assert client.loaded is True
        # Loopback managed SGLang server must never receive external OCR_API_KEY.
        assert client._http_client._client.headers.get("authorization") is None
        client._http_client.recognize = AsyncMock(return_value="ok")
        assert await client.recognize("img", "OCR:") == "ok"
    finally:
        await client.shutdown()
    server.shutdown.assert_called_once()


def test_preflight_blocks_paddle_sglang_without_gpu_or_package(monkeypatch):
    from types import SimpleNamespace

    from bibr.local.cli import run_config
    from bibr.ocr import registry

    cfg = SimpleNamespace(
        ocr_backend="paddle-sglang", ocr_url=None, llm_backend="cloud", no_llm=False
    )

    monkeypatch.setattr(registry, "_cuda_vram_gb", lambda: None)
    msg_no_gpu = run_config._preflight_ocr_runtime(cfg)
    assert (
        msg_no_gpu is not None and "paddle-sglang" in msg_no_gpu and "no NVIDIA GPU" in msg_no_gpu
    )

    monkeypatch.setattr(registry, "_cuda_vram_gb", lambda: 24.0)
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    monkeypatch.setattr("shutil.which", lambda _name, *_a, **_k: None)
    msg_no_pkg = run_config._preflight_ocr_runtime(cfg)
    assert msg_no_pkg is not None and "sglang is not installed" in msg_no_pkg

    monkeypatch.setattr(
        "shutil.which", lambda name, *_a, **_k: "/usr/bin/sglang" if name == "sglang" else None
    )
    assert run_config._preflight_ocr_runtime(cfg) is None

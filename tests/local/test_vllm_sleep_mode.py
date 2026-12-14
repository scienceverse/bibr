"""Unit tests for opt-in vLLM Sleep Mode (BIBR_VLLM_SLEEP_MODE=1)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def test_vllm_sleep_mode_env_gating(monkeypatch):
    from bibr.local.http_runtime import vllm_server_env, vllm_sleep_mode_enabled

    monkeypatch.delenv("BIBR_VLLM_SLEEP_MODE", raising=False)
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    assert vllm_sleep_mode_enabled() is False
    env_default = vllm_server_env("secret-key")
    assert "VLLM_SERVER_DEV_MODE" not in env_default

    env_sleep = vllm_server_env("secret-key", enable_sleep_mode=True)
    assert env_sleep["VLLM_SERVER_DEV_MODE"] == "1"
    assert env_sleep["VLLM_API_KEY"] == "secret-key"

    monkeypatch.setenv("BIBR_VLLM_SLEEP_MODE", "1")
    assert vllm_sleep_mode_enabled() is True


def test_vllm_llm_server_sleep_and_wake_lifecycle(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import vllm_llm as mod

    monkeypatch.setenv("BIBR_VLLM_SLEEP_MODE", "1")

    captured: dict[str, object] = {}
    calls: list[tuple[str, str]] = []

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        proc = MagicMock()
        proc.pid = 4242
        proc.poll.return_value = None
        return proc

    def fake_request(url, *, method="GET", **_kwargs):
        calls.append((method, url))
        return 200, "OK", b"{}"

    monkeypatch.setattr(mod, "reuses_running_server", lambda *_a, **_k: False)
    monkeypatch.setattr(
        mod.VllmLlmServer, "_resolve_launch_cmd", staticmethod(lambda m: ["vllm", m])
    )
    monkeypatch.setattr(mod.VllmLlmServer, "_wait_until_healthy", lambda self: None)
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", fake_request)
    monkeypatch.setattr(mod.os, "killpg", lambda *_a, **_k: None, raising=False)

    server = mod.VllmLlmServer(
        model="Qwen/Qwen2.5-3B-Instruct",
        port=18901,
        mem_fraction=0.5,
        settings=GlobalSettings(),
        swaps_with_ocr=True,
    )
    try:
        assert "--enable-sleep-mode" in captured["cmd"]
        assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"
        assert server.sleeping is False

        assert server.sleep(level=1) is True
        assert server.sleeping is True
        assert ("POST", "http://127.0.0.1:18901/sleep?level=1") in calls

        assert server.wake_up() is True
        assert server.sleeping is False
        assert ("POST", "http://127.0.0.1:18901/wake_up") in calls
    finally:
        server.shutdown()


def test_vllm_ocr_server_sleep_handles_http_failure(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import vllm_ocr as mod

    monkeypatch.setenv("BIBR_VLLM_SLEEP_MODE", "1")
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_a, **_k: False)
    monkeypatch.setattr("bibr.ocr.registry.paddle_vllm_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        mod.VllmOcrServer, "_resolve_launch_cmd", staticmethod(lambda m: ["vllm", m])
    )
    monkeypatch.setattr(mod.VllmOcrServer, "_wait_until_ready", lambda self: None)
    monkeypatch.setattr(mod.os, "killpg", lambda *_a, **_k: None, raising=False)

    captured: dict[str, object] = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        proc = MagicMock()
        proc.pid = 4243
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (500, "ERR", b""))

    server = mod.VllmOcrServer(port=18902, settings=GlobalSettings())
    try:
        assert "--enable-sleep-mode" in captured["cmd"]
        assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"
        assert server.sleep() is False
        assert server.sleeping is False
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_resource_manager_swaps_sleeping_vllm_servers_without_respawn(monkeypatch):
    from bibr.pipeline.resources import ResourceManager

    monkeypatch.setenv("BIBR_VLLM_SLEEP_MODE", "1")
    rm = ResourceManager(ocr_backend="paddle-vllm", llm_backend="vllm")
    monkeypatch.setattr(rm, "_vllm_shares_overcommit", lambda: True)

    events: list[str] = []

    class _FakeServer:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.loaded = True
            self.sleeping = False

        def sleep(self, level: int = 1) -> bool:
            events.append(f"{self.tag}:sleep({level})")
            self.sleeping = True
            return True

        def wake_up(self) -> bool:
            events.append(f"{self.tag}:wake")
            self.sleeping = False
            return True

        def configure_llm_client(self) -> None:
            events.append(f"{self.tag}:configure")

        def shutdown(self) -> None:
            events.append(f"{self.tag}:shutdown")
            self.loaded = False
            self.sleeping = False

    ocr = _FakeServer("ocr")
    llm = _FakeServer("llm")
    rm._ocr = ocr
    rm.ocr_backend = "paddle-vllm"
    rm._llm_server = llm
    rm._llm_server_backend = "vllm"
    llm.sleeping = True

    # End of chunk 1 OCR -> sleeps OCR instead of shutting it down.
    await rm.release_ocr_between_chunks()
    assert ocr.sleeping is True

    # Start LLM for chunk 1 extraction -> wakes sleeping LLM without cold restart.
    await rm.start_llm_server("vllm")
    assert llm.sleeping is False

    # Chunk 2 OCR -> sleeps LLM and wakes sleeping OCR without shutting down either.
    await rm.await_ocr()
    assert llm.sleeping is True
    assert ocr.sleeping is False
    assert "ocr:shutdown" not in events
    assert "llm:shutdown" not in events

    # Final pipeline teardown genuinely shuts both down.
    await rm.close_llm_server()
    await rm.shutdown_ocr()
    assert events == [
        "ocr:sleep(1)",
        "llm:wake",
        "llm:configure",
        "llm:sleep(1)",
        "ocr:wake",
        "llm:shutdown",
        "ocr:shutdown",
    ]

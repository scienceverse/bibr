import os
import subprocess
import threading
from pathlib import Path
from unittest.mock import ANY, MagicMock

import pytest


@pytest.fixture(autouse=True)
def _fake_pids_never_reach_killpg(monkeypatch):
    """Keep ``RapidMlxServer.shutdown()`` from signalling a real process group.

    The fake ``Popen`` objects below are plain ``MagicMock``s, so ``proc.pid`` is
    a mock — and ``os.killpg`` coerces it via ``__index__``, which MagicMock
    answers with 1. Unpatched, ``shutdown()`` therefore SIGTERMs process group 1
    and takes down the CI runner mid-suite. See the guard in tests/conftest.py.
    """
    monkeypatch.setattr(os, "killpg", MagicMock(name="os.killpg"), raising=False)


def _capture_server_cmd(monkeypatch, *, model, multimodal, settings):
    """Build a RapidMlxServer with mocked subprocess/health and return the launch cmd."""
    from bibr.local import rapid_mlx as mod

    captured: dict[str, object] = {}

    def fake_popen(cmd, **_kwargs):
        captured["cmd"] = cmd
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)

    server = mod.RapidMlxServer(
        model=model,
        served_model_name=model,
        port=8773,
        multimodal=multimodal,
        settings=settings,
    )
    server.shutdown()
    return captured["cmd"]


def test_rapid_mlx_ocr_default_is_8bit():
    from bibr.config import OcrOptions

    assert OcrOptions(_env_file=None).rapid_mlx_model == "mlx-community/GLM-OCR-8bit"


def test_rapid_mlx_server_command_uses_fast_qwen_flags(monkeypatch):
    from bibr.config import Settings
    from bibr.local import rapid_mlx as mod

    captured: dict[str, object] = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    def fake_request_bytes(url, **kwargs):
        captured.setdefault("requests", []).append((url, kwargs))
        return 200, "OK", b"{}"

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", fake_request_bytes)
    monkeypatch.setattr(Settings.rapid_mlx, "executable", "rapid-mlx")
    monkeypatch.setattr(Settings.rapid_mlx, "startup_timeout", 1)
    monkeypatch.setattr(Settings.rapid_mlx, "warmup_timeout", 1)

    server = mod.RapidMlxServer(
        model="qwen3.5-4b-4bit",
        served_model_name="qwen3.5-4b-4bit",
        port=8773,
        multimodal=False,
        prefill_step_size=8192,
        max_tokens=8192,
    )

    cmd = captured["cmd"]
    assert cmd[:3] == ["/opt/rapid-mlx/bin/rapid-mlx", "serve", "qwen3.5-4b-4bit"]
    assert "--no-thinking" in cmd
    assert "--no-mllm" in cmd
    assert "--no-tool-call-parser" in cmd
    assert "--no-reasoning-parser" in cmd
    assert "--prefill-step-size" in cmd
    assert cmd[cmd.index("--prefill-step-size") + 1] == "8192"
    assert "--max-tokens" in cmd
    assert cmd[cmd.index("--max-tokens") + 1] == "8192"
    assert "--force-disk-check" in cmd
    assert captured["kwargs"]["stdout"] == subprocess.DEVNULL
    # The warmup POST is the only request carrying a body (other requests are
    # the pre-spawn port-guard probe and health polls).
    warmup = next(k["body"] for _url, k in captured["requests"] if "body" in k).decode("utf-8")
    assert "Return JSON only" not in warmup
    assert '"content": "OK"' in warmup

    server.shutdown()


def test_rapid_mlx_server_passes_external_cache_env(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    settings.rapid_mlx.hf_home = "/Volumes/Datasets/huggingface-cache"
    settings.rapid_mlx.hf_hub_cache = "/Volumes/Datasets/huggingface-cache/hub"
    settings.rapid_mlx.home = "/Volumes/Datasets/bibr-runtime-experiments/home"

    captured: dict[str, object] = {}

    def fake_popen(_cmd, **kwargs):
        captured["env"] = kwargs["env"]
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))

    server = mod.RapidMlxServer(
        model="qwen3.5-4b-4bit",
        served_model_name="qwen3.5-4b-4bit",
        port=8773,
        multimodal=False,
        settings=settings,
    )

    env = captured["env"]
    assert env["HF_HOME"] == "/Volumes/Datasets/huggingface-cache"
    assert env["HF_HUB_CACHE"] == "/Volumes/Datasets/huggingface-cache/hub"
    assert env["HOME"] == "/Volumes/Datasets/bibr-runtime-experiments/home"

    server.shutdown()


@pytest.mark.parametrize("multimodal", [False, True], ids=["llm", "ocr"])
def test_rapid_mlx_disables_telemetry_and_version_check_by_default(monkeypatch, multimodal):
    """Managed Rapid-MLX launches disable PostHog telemetry and GitHub version checks."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    monkeypatch.delenv("RAPID_MLX_TELEMETRY", raising=False)
    monkeypatch.delenv("RAPID_MLX_DISABLE_VERSION_CHECK", raising=False)
    captured: dict[str, object] = {}

    def fake_popen(_cmd, **kwargs):
        captured["env"] = kwargs["env"]
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda _exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)

    server = mod.RapidMlxServer(
        model="mlx-community/GLM-OCR-8bit" if multimodal else "qwen3.5-4b-4bit",
        served_model_name="mlx-community/GLM-OCR-8bit" if multimodal else "qwen3.5-4b-4bit",
        port=8773,
        multimodal=multimodal,
        settings=GlobalSettings(),
    )
    server.shutdown()

    env = captured["env"]
    assert env["RAPID_MLX_TELEMETRY"] == "0"
    assert env["RAPID_MLX_DISABLE_VERSION_CHECK"] == "1"


def test_rapid_mlx_respects_explicit_user_telemetry_and_version_check_env(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    monkeypatch.setenv("RAPID_MLX_TELEMETRY", "1")
    monkeypatch.setenv("RAPID_MLX_DISABLE_VERSION_CHECK", "0")
    captured: dict[str, object] = {}

    def fake_popen(_cmd, **kwargs):
        captured["env"] = kwargs["env"]
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda _exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)

    server = mod.RapidMlxServer(
        model="qwen3.5-4b-4bit",
        served_model_name="qwen3.5-4b-4bit",
        port=8773,
        multimodal=False,
        settings=GlobalSettings(),
    )
    server.shutdown()

    env = captured["env"]
    assert env["RAPID_MLX_TELEMETRY"] == "1"
    assert env["RAPID_MLX_DISABLE_VERSION_CHECK"] == "0"


def test_rapid_mlx_ocr_client_uses_glm_ocr_8bit(monkeypatch):
    from bibr.config import Settings
    from bibr.local import rapid_mlx as mod

    captured: dict[str, object] = {}

    class FakeServer:
        base_url = "http://localhost:8772"

        @property
        def loaded(self):
            return True

    class FakeHttpClient:
        def __init__(self, **kwargs):
            captured["http"] = kwargs

        async def shutdown(self):
            return None

    def fake_server(**kwargs):
        captured["server"] = kwargs
        return FakeServer()

    monkeypatch.setattr(Settings.ocr, "rapid_mlx_model", "mlx-community/GLM-OCR-8bit")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_port", 8772)
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_extra_args", "")
    monkeypatch.setattr(mod, "RapidMlxServer", fake_server)
    monkeypatch.setattr(mod, "HttpOcrClient", FakeHttpClient)

    mod.RapidMlxOcrClient()

    assert captured["server"]["model"] == "mlx-community/GLM-OCR-8bit"
    assert captured["server"]["served_model_name"] == "mlx-community/GLM-OCR-8bit"
    assert captured["server"]["port"] == 8772
    assert captured["server"]["multimodal"] is True
    assert captured["server"]["max_tokens"] == 16384
    assert captured["http"]["model"] == "mlx-community/GLM-OCR-8bit"


def test_paddle_rapid_mlx_reads_its_own_extra_args_and_the_shared_port(monkeypatch):
    """OCR_PADDLE_MLX_EXTRA_ARGS is MLX-VLM's; Rapid-MLX has its own key (local-runtimes-17)."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    captured: dict[str, object] = {}

    class FakeServer:
        base_url = "http://localhost:8775"
        loaded = True

    def fake_server(**kwargs):
        captured["server"] = kwargs
        return FakeServer()

    settings = GlobalSettings()
    settings.ocr.paddle_mlx_port = 8791
    settings.ocr.paddle_mlx_extra_args = "--mlx-vlm-only-flag 1"
    settings.ocr.paddle_rapid_mlx_extra_args = "--rapid-mlx-only-flag 2"
    monkeypatch.setattr(mod, "RapidMlxServer", fake_server)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", MagicMock())

    mod.PaddleRapidMlxOcrClient(settings=settings)

    assert captured["server"]["extra_args"] == ["--rapid-mlx-only-flag", "2"]
    assert captured["server"]["port"] == 8791


def test_paddle_rapid_mlx_runs_a_strict_image_smoke(monkeypatch):
    """Paddle Rapid-MLX is eligible only after a real image OCR probe."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    captured: dict[str, object] = {}

    def fake_popen(cmd, **_kwargs):
        captured["cmd"] = cmd
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    def fake_request(url, **kwargs):
        if "body" in kwargs:
            captured["payload"] = __import__("json").loads(kwargs["body"])
            return (
                200,
                "OK",
                b'{"model":"olragon/PaddleOCR-VL-1.6-8bit",'
                b'"choices":[{"message":{"content":"OCR OK"}}]}',
            )
        return 200, "OK", b"{}"

    monkeypatch.setattr(mod.shutil, "which", lambda _exe: "/opt/rapid-mlx/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", fake_request)

    server = mod.RapidMlxServer(
        model="olragon/PaddleOCR-VL-1.6-8bit",
        served_model_name="olragon/PaddleOCR-VL-1.6-8bit",
        port=8775,
        multimodal=True,
        strict_ocr_smoke=True,
        settings=settings,
    )

    assert "--mllm" in captured["cmd"]
    payload = captured["payload"]
    assert payload["model"] == "olragon/PaddleOCR-VL-1.6-8bit"
    assert payload["temperature"] == 0.0
    assert payload["messages"][0]["content"][1]["text"] == "OCR:"
    assert payload["messages"][0]["content"][0]["type"] == "image_url"
    server.shutdown()


def test_paddle_rapid_mlx_reused_listener_must_pass_strict_smoke(monkeypatch):
    """A compatible model alias alone is not evidence that its image path works."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    popen = MagicMock()
    requests: list[object] = []
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(
        mod,
        "request_bytes",
        lambda _url, **kwargs: (
            requests.append(kwargs["body"])
            or (
                200,
                "OK",
                b'{"model":"olragon/PaddleOCR-VL-1.6-8bit",'
                b'"choices":[{"message":{"content":"OCR OK"}}]}',
            )
        ),
    )

    server = mod.RapidMlxServer(
        model="olragon/PaddleOCR-VL-1.6-8bit",
        served_model_name="olragon/PaddleOCR-VL-1.6-8bit",
        port=8775,
        multimodal=True,
        strict_ocr_smoke=True,
        settings=GlobalSettings(),
    )

    assert server.loaded is True
    assert server._process is None
    popen.assert_not_called()
    assert len(requests) == 1


def test_paddle_rapid_mlx_reuse_rejects_failed_smoke_without_shutdown(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    popen = MagicMock()
    killpg = MagicMock()
    monkeypatch.setattr(mod, "guard_managed_server_port", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(
        mod,
        "request_bytes",
        lambda _url, **kwargs: (200, "OK", b"{}") if "body" in kwargs else (200, "OK", b"{}"),
    )

    with pytest.raises(UpstreamServiceError, match="smoke"):
        mod.RapidMlxServer(
            model="olragon/PaddleOCR-VL-1.6-8bit",
            served_model_name="olragon/PaddleOCR-VL-1.6-8bit",
            port=8775,
            multimodal=True,
            strict_ocr_smoke=True,
            settings=GlobalSettings(),
        )

    popen.assert_not_called()
    killpg.assert_not_called()


@pytest.mark.parametrize(
    "status, body",
    [
        (503, b"unavailable"),
        (200, b"{}"),
        (200, b'{"model":"olragon/PaddleOCR-VL-1.6-8bit","choices":[]}'),
        (
            200,
            b'{"model":"wrong-model","choices":[{"message":{"content":"OCR OK"}}]}',
        ),
        (
            200,
            b'{"model":"olragon/PaddleOCR-VL-1.6-8bit",'
            b'"choices":[{"message":{"content":"nothing"}}]}',
        ),
    ],
)
def test_paddle_rapid_mlx_rejects_incompatible_smoke(monkeypatch, status, body):
    from bibr.config import GlobalSettings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(mod.shutil, "which", lambda _exe: "/opt/rapid-mlx/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *_args, **_kw: proc)
    monkeypatch.setattr(
        mod,
        "request_bytes",
        lambda _url, **kwargs: (
            (status, "unavailable", body) if "body" in kwargs else (200, "OK", b"{}")
        ),
    )

    with pytest.raises(UpstreamServiceError, match="smoke"):
        mod.RapidMlxServer(
            model="olragon/PaddleOCR-VL-1.6-8bit",
            served_model_name="olragon/PaddleOCR-VL-1.6-8bit",
            port=8775,
            multimodal=True,
            strict_ocr_smoke=True,
            settings=GlobalSettings(),
        )

    assert proc.terminate.called or proc.wait.called


@pytest.mark.asyncio
async def test_paddle_rapid_mlx_client_recycles_after_configured_threshold(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    settings.ocr.paddle_rapid_mlx_model = "olragon/PaddleOCR-VL-1.6-8bit"
    settings.ocr.rapid_mlx_recycle_after = 80
    spawns: list[object] = []

    class FakeServer:
        base_url = "http://localhost:8775"

        def __init__(self, **kwargs):
            spawns.append(kwargs)

        @property
        def loaded(self):
            return True

        def shutdown(self):
            return None

    class FakeClient:
        def __init__(self, **_kwargs):
            return None

        async def recognize(self, _image, _prompt):
            return "text"

        async def shutdown(self):
            return None

    monkeypatch.setattr(mod, "RapidMlxServer", FakeServer)
    monkeypatch.setattr(mod, "PaddleHttpOcrClient", FakeClient)
    client = mod.PaddleRapidMlxOcrClient(settings=settings)
    client._request_count = 79

    assert await client.recognize(None, "OCR:") == "text"
    assert len(spawns) == 2
    assert spawns[0]["model"] == "olragon/PaddleOCR-VL-1.6-8bit"
    assert spawns[0]["strict_ocr_smoke"] is True


@pytest.mark.asyncio
async def test_paddle_rapid_mlx_preserves_paddle_profile_for_http_requests(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod
    from bibr.ocr.profiles import PADDLE_PROFILE

    server = MagicMock(base_url="http://localhost:8775", loaded=True)
    monkeypatch.setattr(mod, "RapidMlxServer", MagicMock(return_value=server))
    client = mod.PaddleRapidMlxOcrClient(settings=GlobalSettings(), profile=PADDLE_PROFILE)

    payload = client._http_client._build_payload("image-base64", "OCR:")
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 1024
    assert client._http_client._profile is PADDLE_PROFILE
    await client.shutdown()


async def test_rapid_mlx_ocr_client_recycles_server_after_threshold(monkeypatch):
    """Regression test for the vendored rapid-mlx vision-cache leak.

    rapid-mlx's MLLM vision-embedding cache retains every request's pixel
    tensors, evicted by entry count (100) but never by bytes — bibr's
    unique-crop-per-region workload never hits it, so it fills with ~100
    dead entries (~3.4GB) before OCR starts failing silently. The client
    must restart its managed subprocess after `rapid_mlx_recycle_after`
    regions to release it.
    """
    from bibr.config import Settings
    from bibr.local import rapid_mlx as mod

    server_spawns: list[int] = []
    shutdown_calls: list[int] = []
    http_spawns: list[int] = []
    http_shutdowns: list[int] = []

    class FakeServer:
        def __init__(self, **kwargs):
            self.id = len(server_spawns)
            server_spawns.append(self.id)

        base_url = "http://localhost:8772"

        @property
        def loaded(self):
            return True

        def shutdown(self):
            shutdown_calls.append(self.id)

    class FakeHttpClient:
        def __init__(self, **kwargs):
            self.id = len(http_spawns)
            http_spawns.append(self.id)

        async def recognize(self, image, prompt):
            return "text"

        async def shutdown(self):
            http_shutdowns.append(self.id)

    monkeypatch.setattr(Settings.ocr, "rapid_mlx_model", "mlx-community/GLM-OCR-8bit")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_port", 8772)
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_extra_args", "")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_recycle_after", 3)
    monkeypatch.setattr(mod, "RapidMlxServer", FakeServer)
    monkeypatch.setattr(mod, "HttpOcrClient", FakeHttpClient)

    client = mod.RapidMlxOcrClient()

    for _ in range(3):
        await client.recognize(None, "Text Recognition:")

    # Threshold hit at request 3 → old server/http client torn down, new ones spawned.
    assert server_spawns == [0, 1]
    assert shutdown_calls == [0]
    assert http_spawns == [0, 1]
    assert http_shutdowns == [0]
    assert client._request_count == 0

    for _ in range(3):
        await client.recognize(None, "Text Recognition:")

    assert server_spawns == [0, 1, 2]
    assert shutdown_calls == [0, 1]


async def test_rapid_mlx_recycle_failure_recovers_on_next_request(monkeypatch):
    from bibr.config import Settings
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    spawn_count = 0

    class FakeServer:
        base_url = "http://localhost:8772"

        def __init__(self, server_id):
            self.server_id = server_id
            self._loaded = True

        @property
        def loaded(self):
            return self._loaded

        def shutdown(self):
            self._loaded = False

    def fake_server(**kwargs):
        nonlocal spawn_count
        spawn_count += 1
        if spawn_count == 2:
            raise RuntimeError("restart failed")
        return FakeServer(spawn_count)

    class FakeHttpClient:
        def __init__(self, **kwargs):
            self.closed = False

        async def recognize(self, image, prompt):
            assert not self.closed
            return "text"

        async def shutdown(self):
            self.closed = True

    monkeypatch.setattr(Settings.ocr, "rapid_mlx_model", "mlx-community/GLM-OCR-8bit")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_port", 8772)
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_extra_args", "")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_recycle_after", 3)
    monkeypatch.setattr(mod, "RapidMlxServer", fake_server)
    monkeypatch.setattr(mod, "HttpOcrClient", FakeHttpClient)

    client = mod.RapidMlxOcrClient()
    client._request_count = 3

    with pytest.raises(UpstreamServiceError, match="restart failed"):
        await client._recycle()

    assert client.loaded is False
    assert client._server is None
    assert client._http_client is None
    assert await client.recognize(None, "Text Recognition:") == "text"
    assert client.loaded is True
    assert spawn_count == 3


# ---------------------------------------------------------------------------
# local-runtimes sweep: recycle result preservation + parked-waiter error (8)
# ---------------------------------------------------------------------------


def _recycle_test_client(
    monkeypatch, mod, *, fail_restarts=0, recognize_delay=0.0, restart_delay=0.0
):
    """_ManagedRapidMlxOcrClient with a fake server; the first *fail_restarts*
    recycle restarts raise, later ones succeed. *recognize_delay* stalls fake
    OCR so concurrent callers overlap inside a recycle; *restart_delay* stalls
    a failing restart so a late caller parks on the drain while it fails."""
    import asyncio as _asyncio
    import time as _time

    from bibr.config import Settings

    calls = {"n": 0}

    class FakeServer:
        base_url = "http://127.0.0.1:1"

        @property
        def loaded(self):
            return True

        def shutdown(self):
            return None

    class FakeHttp:
        def __init__(self, **kwargs):
            self.gen = calls["n"]

        async def recognize(self, image, prompt):
            if recognize_delay:
                await _asyncio.sleep(recognize_delay)
            return f"text-gen{self.gen}"

        async def shutdown(self):
            return None

    def start_generation(stop_event=None):
        calls["n"] += 1
        if calls["n"] > 1 and calls["n"] - 1 <= fail_restarts:
            if restart_delay:
                _time.sleep(restart_delay)
            raise RuntimeError("Metal OOM")
        return FakeServer(), FakeHttp()

    monkeypatch.setattr(Settings.ocr, "rapid_mlx_model", "mlx-community/GLM-OCR-8bit")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_port", 8772)
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_extra_args", "")
    monkeypatch.setattr(Settings.ocr, "rapid_mlx_recycle_after", 1)
    client = mod.RapidMlxOcrClient.__new__(mod.RapidMlxOcrClient)
    # Bypass __init__ (spawns a real server): install the async state directly.
    import asyncio

    client._settings = Settings
    client._model = "m"
    client._profile = None
    client._server, client._http_client = start_generation()
    client._start_generation = start_generation
    client._recycle_after = 1
    client._request_count = 0
    client._inflight = 0
    client._recycle_lock = asyncio.Lock()
    client._drain_event = asyncio.Event()
    client._drain_event.set()
    client._restart_error = None
    return client, calls


async def test_recycler_returns_result_despite_successful_recycle(monkeypatch):
    """The threshold-triggering caller gets its own result back (8 guard)."""
    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(monkeypatch, mod)
    assert await client.recognize(None, "Text Recognition:") == "text-gen1"
    assert client._request_count == 0  # recycled onto a fresh generation


async def test_recycler_returns_result_when_restart_fails(monkeypatch):
    """A failed restart no longer throws away the completed region result (8).

    The threshold-triggering caller gets its own transcription back; the
    restart failure stays stashed and the next request's _ensure_generation
    retries (and surfaces) it.
    """
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(monkeypatch, mod, fail_restarts=99)
    assert await client.recognize(None, "Text Recognition:") == "text-gen1"
    assert client._restart_error is not None
    with pytest.raises(UpstreamServiceError, match="OCR restart failed"):
        await client.recognize(None, "Text Recognition:")


async def test_parked_waiter_gets_named_error_on_failed_restart(monkeypatch):
    """Callers that already transcribed keep their results; a caller parked on
    the drain while the restart fails gets UpstreamServiceError, not assert (8).

    Worker 0 triggers the recycle and stalls in the in-flight drain while
    worker 1 is still transcribing; both transcribed before the failure, so
    both get their text back. Worker 2 slips in after the drain clears but
    while the slow restart is still failing, so it parks — and must wake to
    a named error rather than the old bare AssertionError.
    """
    import asyncio

    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(
        monkeypatch, mod, fail_restarts=99, recognize_delay=0.6, restart_delay=0.5
    )
    results = {}

    async def worker(i, delay=0):
        await asyncio.sleep(delay)
        try:
            results[i] = ("ok", await client.recognize(None, "Text Recognition:"))
        except Exception as e:  # noqa: BLE001
            results[i] = ("err", f"{type(e).__name__}: {e}")

    await asyncio.gather(worker(0), worker(1, delay=0.05), worker(2, delay=0.61))
    assert results[0][0] == "ok" and results[0][1] == "text-gen1"
    assert results[1][0] == "ok" and results[1][1] == "text-gen1"
    assert results[2][0] == "err" and "UpstreamServiceError" in results[2][1]
    assert "while parked" in results[2][1]


async def test_ensure_generation_shuts_down_dead_generation(monkeypatch):
    """Replacing a dead generation releases its pool/handles first (8)."""
    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(monkeypatch, mod)
    closed = []

    class DeadServer:
        base_url = "http://127.0.0.1:1"

        @property
        def loaded(self):
            return False

        def shutdown(self):
            closed.append("server")

    class DeadHttp:
        async def shutdown(self):
            closed.append("http")

    client._server = DeadServer()
    client._http_client = DeadHttp()
    await client._ensure_generation()

    assert closed == ["http", "server"]
    assert client.loaded is True
    assert client._request_count == 0
    assert client._restart_error is None


async def test_ensure_generation_failure_closes_dead_generation(monkeypatch):
    """A failed restart still releases the dead generation's pool/handles (8).

    Removing the failure-branch close leaves the dead HTTP pool and server
    handles open while the client reports no generation at all.
    """
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(monkeypatch, mod)
    closed = []

    class DeadServer:
        base_url = "http://127.0.0.1:1"

        @property
        def loaded(self):
            return False

        def shutdown(self):
            closed.append("server")

    class DeadHttp:
        async def shutdown(self):
            closed.append("http")

    client._server = DeadServer()
    client._http_client = DeadHttp()

    def boom(stop_event=None):
        raise RuntimeError("Metal OOM")

    client._start_generation = boom

    with pytest.raises(UpstreamServiceError, match="OCR restart failed"):
        await client._ensure_generation()

    assert closed == ["http", "server"]
    assert client._server is None
    assert client._http_client is None
    assert client._restart_error is not None


async def test_parked_waiter_retries_failed_restart(monkeypatch):
    """A caller parked on the drain retries the failed restart once (8).

    The recycle failed while this caller was parked, but the next start
    would succeed — it must get its transcription, not 'OCR restart failed
    while parked' (which is reserved for a retry that fails again).
    """
    from bibr.exceptions import UpstreamServiceError
    from bibr.local import rapid_mlx as mod

    client, _ = _recycle_test_client(monkeypatch, mod)
    real_wait = client._drain_event.wait

    async def sabotage():
        await real_wait()
        # A recycle failed while we were parked: generation gone, failure
        # stashed, drain open again — the retry below must recover.
        client._server = None
        client._http_client = None
        client._restart_error = UpstreamServiceError("rapid-mlx", "OCR restart failed: Metal OOM")

    client._drain_event.wait = sabotage
    assert await client.recognize(None, "Text Recognition:") == "text-gen2"
    assert client._restart_error is None


def test_spawned_http_client_inherits_pipeline_settings(monkeypatch):
    """The recycled HTTP client gets the pipeline settings, not globals (9)."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    captured = {}

    def fake_http(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(mod, "HttpOcrClient", fake_http)
    client = mod.RapidMlxOcrClient.__new__(mod.RapidMlxOcrClient)
    client._settings = settings
    client._model = "candidate/model"

    server = MagicMock(base_url="http://127.0.0.1:8772")
    client._spawn_http_client(server)

    assert captured["settings"] is settings
    assert captured["model"] == "candidate/model"


def test_requested_model_path_beats_candidate_model(monkeypatch):
    """An explicit `--ocr-model` request wins over the candidate default.

    The factory passes the raw requested model as `model_path` and the
    winning candidate's model as `model`; the request must be served, as on
    main — the candidate is only the default when nothing was requested.
    """
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    captured = {}

    def fake_server(**kwargs):
        captured.update(kwargs)
        server = MagicMock(base_url="http://127.0.0.1:8772")
        server.loaded = True
        return server

    monkeypatch.setattr(mod, "RapidMlxServer", fake_server)
    monkeypatch.setattr(mod, "HttpOcrClient", MagicMock())

    client = mod.RapidMlxOcrClient(
        model="candidate/model",
        model_path="requested/model",
        settings=GlobalSettings(),
    )

    assert client._model == "requested/model"
    assert captured["served_model_name"] == "requested/model"


def test_rapid_mlx_llm_server_configures_qwen_no_think_defaults(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    captured: dict[str, object] = {}

    class FakeServer:
        base_url = "http://localhost:8773"

        def shutdown(self):
            return None

    def fake_server(**kwargs):
        captured["server"] = kwargs
        return FakeServer()

    settings = GlobalSettings()
    settings.llm.rapid_mlx_model = "qwen3.5-4b-4bit"
    settings.llm.rapid_mlx_port = 8773
    settings.llm.rapid_mlx_extra_args = ""
    settings.llm.max_tokens = 65536
    settings.llm.timeout_seconds = 30
    settings.llm.max_concurrency = 0
    settings.llm.instructor_mode = "json"
    settings.llm.reasoning_effort = "low"
    settings.llm.reasoning_effort_authors = "low"
    settings.llm.reasoning_effort_citations = "low"
    monkeypatch.setattr(mod, "RapidMlxServer", fake_server)

    for field in ("max_tokens", "timeout_seconds", "max_concurrency"):
        settings.llm.model_fields_set.discard(field)

    server = mod.RapidMlxLlmServer(settings=settings)
    server.configure_llm_client()

    assert captured["server"]["model"] == "qwen3.5-4b-4bit"
    assert captured["server"]["multimodal"] is False
    assert captured["server"]["prefill_step_size"] == 8192
    assert captured["server"]["no_thinking"] is True
    assert settings.llm.provider == "openai"
    assert settings.llm.base_url == "http://localhost:8773/v1"
    assert settings.llm.model == "qwen3.5-4b-4bit"
    assert settings.llm.max_tokens == 8192
    assert settings.llm.timeout_seconds == 300
    assert settings.llm.max_concurrency == 1
    assert settings.llm.instructor_mode == "json"
    assert settings.llm.reasoning_effort is None
    assert settings.llm.reasoning_effort_authors is None
    assert settings.llm.reasoning_effort_citations is None


@pytest.mark.asyncio
async def test_resource_manager_starts_rapid_mlx_llm(monkeypatch):
    import bibr.local.rapid_mlx as rapid_mlx
    from bibr.config import GlobalSettings
    from bibr.pipeline.resources import ResourceManager

    instance = MagicMock()
    factory = MagicMock(return_value=instance)
    monkeypatch.setattr(rapid_mlx, "RapidMlxLlmServer", factory)
    custom = GlobalSettings()
    resources = ResourceManager(settings=custom)

    await resources.start_llm_server(backend="rapid-mlx")

    assert resources._llm_server is instance
    factory.assert_called_once_with(settings=custom, stop_event=ANY)
    assert isinstance(factory.call_args.kwargs["stop_event"], threading.Event)
    instance.configure_llm_client.assert_called_once()


def test_auto_spec_decode_enables_mtp_for_qwen(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmd = _capture_server_cmd(
        monkeypatch, model="qwen3.5-4b-4bit", multimodal=False, settings=settings
    )

    assert "--spec-decode" in cmd
    assert cmd[cmd.index("--spec-decode") + 1] == "mtp"
    assert "--no-spec-decode" not in cmd


def test_auto_spec_decode_disabled_for_non_qwen(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmd = _capture_server_cmd(
        monkeypatch, model="numind/NuExtract3-mlx-8bits", multimodal=False, settings=settings
    )

    assert "--no-spec-decode" in cmd
    assert "--spec-decode" not in cmd


def test_spec_decode_none_overrides_qwen(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "none"

    cmd = _capture_server_cmd(
        monkeypatch, model="qwen3.5-4b-4bit", multimodal=False, settings=settings
    )

    assert "--no-spec-decode" in cmd
    assert "--spec-decode" not in cmd


def test_pin_system_prompt_present_by_default_and_absent_when_disabled(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    cmd = _capture_server_cmd(
        monkeypatch, model="qwen3.5-4b-4bit", multimodal=False, settings=settings
    )
    assert "--pin-system-prompt" in cmd

    settings_off = GlobalSettings()
    settings_off.rapid_mlx.pin_system_prompt = False
    cmd_off = _capture_server_cmd(
        monkeypatch, model="qwen3.5-4b-4bit", multimodal=False, settings=settings_off
    )
    assert "--pin-system-prompt" not in cmd_off


def test_multimodal_server_never_gets_spec_decode(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "mtp"

    cmd = _capture_server_cmd(
        monkeypatch, model="mlx-community/GLM-OCR-8bit", multimodal=True, settings=settings
    )

    assert "--mllm" in cmd
    assert "--spec-decode" not in cmd
    assert "--no-spec-decode" not in cmd


def test_configure_llm_client_respects_explicit_max_concurrency(monkeypatch):
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    class FakeServer:
        base_url = "http://localhost:8773"

        def shutdown(self):
            return None

    monkeypatch.setattr(mod, "RapidMlxServer", lambda **_kw: FakeServer())

    settings = GlobalSettings()
    settings.llm.rapid_mlx_model = "qwen3.5-4b-4bit"
    settings.llm.max_concurrency = 8
    settings.llm.model_fields_set.add("max_concurrency")

    server = mod.RapidMlxLlmServer(settings=settings)
    server.configure_llm_client()

    assert settings.llm.max_concurrency == 8


def test_auto_mtp_falls_back_when_checkpoint_lacks_mtp_layers(monkeypatch):
    """auto mode relaunches without MTP when Rapid-MLX rejects the checkpoint
    (e.g. mlx-community/Qwen3.5-4B-MLX-4bit ships no MTP layers)."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmds: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        cmds.append(list(cmd))
        proc = MagicMock()
        proc.poll.return_value = 2 if len(cmds) == 1 else None
        proc.returncode = 2
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)
    monkeypatch.setattr(
        mod.RapidMlxServer,
        "_read_stderr_tail",
        lambda self, n_bytes=8192: (
            "error: --spec-decode mtp requires a Qwen3.5 / Qwen3.6 checkpoint with "
            "mtp_num_hidden_layers >= 1 in config.json."
        ),
    )

    server = mod.RapidMlxServer(
        model="qwen3.5-4b-4bit",
        served_model_name="qwen3.5-4b-4bit",
        port=8773,
        multimodal=False,
        settings=settings,
    )
    server.shutdown()

    assert len(cmds) == 2
    assert cmds[0][cmds[0].index("--spec-decode") + 1] == "mtp"
    assert "--no-spec-decode" in cmds[1]
    assert "--spec-decode" not in cmds[1]


def test_auto_mtp_falls_back_when_error_is_preceded_by_info_noise(monkeypatch):
    """The mtp rejection marker must be detected even when the server prints
    hundreds of chars of INFO logging before the ``error:`` line (regression:
    the startup RuntimeError embedded only the first 500 chars of the stderr
    tail, slicing the marker off and defeating the auto fallback)."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmds: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        cmds.append(list(cmd))
        proc = MagicMock()
        proc.poll.return_value = 2 if len(cmds) == 1 else None
        proc.returncode = 2
        return proc

    info_noise = "".join(
        f"INFO:rapid_mlx.cli:startup step {i} completed without incident\n" for i in range(12)
    )
    assert len(info_noise) > 500
    stderr_tail = info_noise + (
        "error: --spec-decode mtp requires a Qwen3.5 / Qwen3.6 checkpoint with "
        "mtp_num_hidden_layers >= 1 in config.json."
    )

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)
    monkeypatch.setattr(
        mod.RapidMlxServer, "_read_stderr_tail", lambda self, n_bytes=8192: stderr_tail
    )

    server = mod.RapidMlxServer(
        model="qwen3.5-4b-4bit",
        served_model_name="qwen3.5-4b-4bit",
        port=8773,
        multimodal=False,
        settings=settings,
    )
    server.shutdown()

    assert len(cmds) == 2
    assert cmds[0][cmds[0].index("--spec-decode") + 1] == "mtp"
    assert "--no-spec-decode" in cmds[1]
    assert "--spec-decode" not in cmds[1]


def test_explicit_mtp_does_not_fall_back(monkeypatch):
    """spec_decode="mtp" is an explicit operator choice — fail loudly instead
    of silently downgrading."""
    import pytest

    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "mtp"

    cmds: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        cmds.append(list(cmd))
        proc = MagicMock()
        proc.poll.return_value = 2
        proc.returncode = 2
        return proc

    monkeypatch.setattr(mod.shutil, "which", lambda exe: "/opt/rapid-mlx/bin/rapid-mlx")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "request_bytes", lambda *_a, **_k: (200, "OK", b"{}"))
    monkeypatch.setattr(mod.RapidMlxServer, "_warmup_model", lambda self: None)
    monkeypatch.setattr(
        mod.RapidMlxServer,
        "_read_stderr_tail",
        lambda self, n_bytes=8192: "error: --spec-decode mtp requires mtp_num_hidden_layers",
    )

    with pytest.raises(RuntimeError, match="mtp_num_hidden_layers"):
        mod.RapidMlxServer(
            model="qwen3.5-4b-4bit",
            served_model_name="qwen3.5-4b-4bit",
            port=8773,
            multimodal=False,
            settings=settings,
        )

    assert len(cmds) == 1


def test_spawn_and_wait_shuts_down_on_keyboard_interrupt(monkeypatch):
    """Ctrl-C during the health wait still shuts down the child (4/13)."""
    from bibr.config import Settings
    from bibr.local import rapid_mlx as mod

    proc = MagicMock()
    proc.poll.return_value = None
    proc.pid = 123456789  # no such group: killpg falls through to terminate
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: proc)

    def _interrupt(_url, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(mod, "request_bytes", _interrupt)

    server = mod.RapidMlxServer.__new__(mod.RapidMlxServer)
    server._settings = Settings
    server._model = "test-model"
    server._served_model_name = "test-model"
    server._port = 8871
    server._multimodal = False
    server._strict_ocr_smoke = False
    server._process = None
    server._stderr_log = None
    server._stderr_fh = None
    server._reused = False

    with pytest.raises(KeyboardInterrupt):
        server._spawn_and_wait(["sleep", "30"])
    # shutdown() ran: the module fixture neuters os.killpg, so the child is
    # reaped through the killpg path and _process is cleared.
    assert server._process is None


def _mk_llm_server():
    """RapidMlxLlmServer without spawning: configure_llm_client only."""
    from bibr.config import GlobalSettings
    from bibr.local import rapid_mlx as mod

    server = mod.RapidMlxLlmServer.__new__(mod.RapidMlxLlmServer)
    server._settings = GlobalSettings()
    server._model = "test-model"
    server._server = MagicMock(base_url="http://127.0.0.1:8871")
    return server


def test_llm_server_raises_rate_limit_rpm_when_unset():
    """Local rapid-mlx must not inherit the 60 rpm cloud default (12)."""
    from bibr.local.http_runtime import MANAGED_LOCAL_LLM_RATE_LIMIT_RPM

    server = _mk_llm_server()
    assert "rate_limit_rpm" not in server._settings.llm.model_fields_set

    server.configure_llm_client()

    assert server._settings.llm.rate_limit_rpm == MANAGED_LOCAL_LLM_RATE_LIMIT_RPM


def test_llm_server_respects_explicit_rate_limit_rpm():
    """A user-set LLM_RATE_LIMIT_RPM must not be silently overridden."""
    server = _mk_llm_server()
    server._settings.llm.rate_limit_rpm = 25
    server._settings.llm.model_fields_set.add("rate_limit_rpm")

    server.configure_llm_client()

    assert server._settings.llm.rate_limit_rpm == 25


def test_spawn_and_wait_shuts_down_on_task_cancellation(monkeypatch):
    """Task cancellation during the health wait still shuts down the child (13)."""
    import asyncio

    from bibr.config import Settings
    from bibr.local import rapid_mlx as mod

    proc = MagicMock()
    proc.poll.return_value = None
    proc.pid = 123456789
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: proc)

    def _cancelled(_url, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(mod, "request_bytes", _cancelled)

    server = mod.RapidMlxServer.__new__(mod.RapidMlxServer)
    server._settings = Settings
    server._model = "test-model"
    server._served_model_name = "test-model"
    server._port = 8871
    server._multimodal = False
    server._strict_ocr_smoke = False
    server._process = None
    server._stderr_log = None
    server._stderr_fh = None
    server._reused = False

    with pytest.raises(asyncio.CancelledError):
        server._spawn_and_wait(["sleep", "30"])
    assert server._process is None


# Rapid-MLX downloads a repository's main: the 4B's pinned MLX build is
# downloaded at its commit (bibr.local.hub_pins; stubbed by tests/conftest.py)
# and served from its snapshot directory under the Hub id.
_PINNED_MLX = "scienceverse/bibr-extract-qwen35-4b-mlx-8bit"
_PINNED_MLX_SNAPSHOT = (
    "models--scienceverse--bibr-extract-qwen35-4b-mlx-8bit/snapshots/"
    "6150d22927884d88ec4f18774b34acca41e29694"
)


def test_pinned_mlx_build_is_served_from_its_snapshot_under_the_hub_id(monkeypatch):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmd = _capture_server_cmd(monkeypatch, model=_PINNED_MLX, multimodal=False, settings=settings)

    assert cmd[1] == "serve"
    assert Path(cmd[2]) == Path(f"/nonexistent-hf-cache/{_PINNED_MLX_SNAPSHOT}")
    assert cmd[cmd.index("--served-model-name") + 1] == _PINNED_MLX
    # MTP is still picked from the Hub id.
    assert cmd[cmd.index("--spec-decode") + 1] == "mtp"


@pytest.mark.parametrize(
    ("hf_home", "hf_hub_cache", "expected"),
    [
        ("/Volumes/hf", None, "/Volumes/hf/hub"),
        ("/Volumes/hf", "/Volumes/hub-cache", "/Volumes/hub-cache"),
    ],
)
def test_pinned_mlx_build_is_downloaded_into_rapid_mlx_cache(
    monkeypatch, hf_home, hf_hub_cache, expected
):
    from bibr.config import GlobalSettings

    settings = GlobalSettings()
    settings.rapid_mlx.hf_home = hf_home
    settings.rapid_mlx.hf_hub_cache = hf_hub_cache

    cmd = _capture_server_cmd(monkeypatch, model=_PINNED_MLX, multimodal=False, settings=settings)

    assert Path(cmd[2]) == Path(f"{expected}/{_PINNED_MLX_SNAPSHOT}")


def test_unpinned_mlx_ids_are_passed_to_rapid_mlx_unchanged(monkeypatch):
    from bibr.config import GlobalSettings

    cmd = _capture_server_cmd(
        monkeypatch,
        model="mlx-community/Qwen3.5-4B-MLX-4bit",
        multimodal=False,
        settings=GlobalSettings(),
    )

    assert cmd[2] == "mlx-community/Qwen3.5-4B-MLX-4bit"


def test_auto_mtp_skips_when_local_config_lacks_mtp_layers(monkeypatch, tmp_path):
    """A cached checkpoint whose config.json has no mtp_num_hidden_layers skips
    --spec-decode mtp up front instead of crashing and relaunching."""
    from bibr.config import GlobalSettings

    snap_no_mtp = tmp_path / "qwen3.5-no-mtp"
    snap_no_mtp.mkdir()
    (snap_no_mtp / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")

    snap_with_mtp = tmp_path / "qwen3.5-with-mtp"
    snap_with_mtp.mkdir()
    (snap_with_mtp / "config.json").write_text(
        '{"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}', encoding="utf-8"
    )

    settings = GlobalSettings()
    settings.rapid_mlx.spec_decode = "auto"

    cmd_no = _capture_server_cmd(
        monkeypatch, model=str(snap_no_mtp), multimodal=False, settings=settings
    )
    assert "--no-spec-decode" in cmd_no
    assert "--spec-decode" not in cmd_no

    cmd_yes = _capture_server_cmd(
        monkeypatch, model=str(snap_with_mtp), multimodal=False, settings=settings
    )
    assert "--spec-decode" in cmd_yes
    assert cmd_yes[cmd_yes.index("--spec-decode") + 1] == "mtp"


@pytest.mark.parametrize(
    ("uv", "command"),
    [
        ("/usr/local/bin/uv", "uv tool install 'rapid-mlx[guided]'"),
        (None, "pip install 'rapid-mlx[guided]'"),
    ],
)
def test_the_install_command_fits_what_the_computer_has(monkeypatch, uv, command):
    """macOS has no ``pip`` command, and Homebrew's refuses to install packages."""
    from bibr.local import rapid_mlx
    from bibr.ocr import registry

    monkeypatch.setattr(rapid_mlx.shutil, "which", lambda name: uv if name == "uv" else None)
    assert rapid_mlx.rapid_mlx_install_command() == command
    monkeypatch.setattr(rapid_mlx, "rapid_mlx_unavailable_reason", lambda: "not found")
    assert command in registry.local_runtime_unavailable_reason("paddle-rapid-mlx")

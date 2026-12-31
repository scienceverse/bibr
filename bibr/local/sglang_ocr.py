"""Managed local PaddleOCR-VL server for Linux/CUDA via SGLang."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import ClassVar

from bibr.config import GlobalSettings, snapshot_settings
from bibr.local.http_runtime import (
    LocalHttpError,
    StartupNotes,
    check_startup_stop,
    guard_managed_server_port,
    kill_process_group,
    pause_startup_poll,
    request_bytes,
    use_cached_models_without_hub,
)
from bibr.local.ocr import PaddleHttpOcrClient
from bibr.ocr.registry import paddle_vllm_gpu_memory_utilization, register

logger = logging.getLogger(__name__)

_TERM_GRACE_S = 10


def _sglang_server_env(pythonpath_prepend: Path | None = None) -> dict[str, str]:
    """Environment for a managed SGLang server with venv binaries on PATH."""
    env = os.environ.copy()
    bin_dir = str(Path(sys.executable).parent)
    current_path = env.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    if bin_dir and bin_dir not in parts:
        env["PATH"] = f"{bin_dir}{os.pathsep}{current_path}" if current_path else bin_dir
    if pythonpath_prepend is not None:
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{pythonpath_prepend}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(pythonpath_prepend)
        )
    use_cached_models_without_hub(env)
    return env


class SglangOcrServer:
    """Own a PaddleOCR-VL SGLang process and wait for its exact served alias."""

    _stop_event: threading.Event | None = None
    # Loopback-only server started without an argv-exposed secret; keeping this
    # empty prevents the user's external OCR_API_KEY from being sent to 127.0.0.1.
    api_key = ""

    def __init__(
        self,
        model: str | None = None,
        port: int | None = None,
        settings: GlobalSettings | None = None,
        *,
        stop_event: threading.Event | None = None,
        dedicated_gpu: bool = False,
    ) -> None:
        self._stop_event = stop_event
        self._settings = settings if settings is not None else snapshot_settings()
        self._model = model or self._settings.ocr.paddle_model
        self._served_model = self._settings.ocr.paddle_served_model
        self._port = port if port is not None else self._settings.ocr.paddle_sglang_port
        self._process: subprocess.Popen | None = None
        self._stderr_fh = None
        self._stderr_log: Path | None = None
        self._local_media_dir: Path | None = None
        self._reused = guard_managed_server_port(
            "ocr",
            base_url=self.base_url,
            model=self._served_model,
            server_label="PaddleOCR-VL SGLang",
            request_fn=request_bytes,
        )
        if self._reused:
            return

        from bibr.ocr.registry import paddle_vllm_unavailable_reason

        hardware_blocker = paddle_vllm_unavailable_reason()
        if hardware_blocker is not None:
            from bibr.exceptions import UpstreamServiceError

            raise UpstreamServiceError(
                "ocr",
                "Cannot start the managed PaddleOCR-VL SGLang server: "
                f"{hardware_blocker.replace('paddle-vllm', 'paddle-sglang')}. "
                "Use --ocr glm-llama (llama.cpp), point --ocr-url at an external OCR "
                "server, or choose a cloud vision backend (--ocr gemini|openai|anthropic).",
            )

        extra_args = shlex.split(self._settings.ocr.paddle_sglang_extra_args or "")
        max_reqs = int(getattr(self._settings.ocr, "paddle_sglang_max_running_requests", 64) or 64)
        dtype = str(getattr(self._settings.ocr, "paddle_sglang_dtype", "bfloat16") or "bfloat16")
        cmd = self._resolve_launch_cmd(self._model)
        cmd.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--revision",
                self._settings.ocr.paddle_revision,
                "--served-model-name",
                self._served_model,
                "--dtype",
                dtype,
                "--mem-fraction-static",
                str(paddle_vllm_gpu_memory_utilization(dedicated_gpu=dedicated_gpu)),
                "--context-length",
                "16384",
                "--max-running-requests",
                str(max_reqs),
                "--chunked-prefill-size",
                "16384",
                "--disable-radix-cache",
                "--trust-remote-code",
            ]
        )
        if (
            getattr(self._settings.ocr, "paddle_sglang_enable_mixed_chunk", False) is True
            and "--enable-mixed-chunk" not in extra_args
            and "--disable-mixed-chunk" not in extra_args
        ):
            cmd.append("--enable-mixed-chunk")

        local_transport = getattr(self._settings.ocr, "local_media_transport", "auto")
        shm_root = Path("/dev/shm")  # noqa: S108 — mkdtemp below creates a private 0700 dir
        if (
            local_transport == "auto"
            and not any(
                a == "--allowed-local-media-paths" or a.startswith("--allowed-local-media-paths=")
                for a in extra_args
            )
            and shm_root.is_dir()
            and os.access(shm_root, os.W_OK | os.X_OK)
        ):
            try:
                # mkdtemp creates the directory atomically with mode 0700.
                media_dir = Path(tempfile.mkdtemp(prefix="bibr-ocr-", dir=str(shm_root)))
                self._local_media_dir = media_dir
                cmd.extend(
                    ["--allow-local-media-files", "--allowed-local-media-paths", str(media_dir)]
                )
            except OSError:
                self._local_media_dir = None

        cmd.extend(extra_args)

        hook_dir: Path | None = None
        if getattr(self._settings.ocr, "paddle_sglang_allow_fp16_accumulation", False) is True:
            hook_base = self._local_media_dir
            if hook_base is None:
                # mkdtemp creates the directory atomically with mode 0700.
                hook_base = Path(tempfile.mkdtemp(prefix="bibr-sglang-hook-"))
                self._local_media_dir = hook_base
            hook_dir = hook_base / "_pyhook"
            hook_dir.mkdir(mode=0o700, exist_ok=True)
            (hook_dir / "sitecustomize.py").write_text(
                "import torch\n"
                "if hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'):\n"
                "    torch.backends.cuda.matmul.allow_fp16_accumulation = True\n",
                encoding="utf-8",
            )

        from bibr.utils.secure_temp import open_subprocess_log

        self._stderr_log, self._stderr_fh = open_subprocess_log("sglang-ocr", self._port)
        logger.info("Starting PaddleOCR-VL SGLang server: %s", " ".join(cmd))
        logger.info("PaddleOCR-VL SGLang stderr -> %s", self._stderr_log)
        try:
            self._process = subprocess.Popen(  # noqa: S603
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
                start_new_session=True,
                env=_sglang_server_env(pythonpath_prepend=hook_dir),
            )
            self._wait_until_ready()
        except BaseException:
            self.shutdown()
            raise

    @staticmethod
    def _resolve_launch_cmd(model: str) -> list[str]:
        """Resolve an installed SGLang server launcher."""
        if importlib.util.find_spec("sglang") is not None:
            return [
                sys.executable,
                # -P: never import from the user's working directory.
                "-P",
                "-m",
                "sglang.launch_server",
                "--model-path",
                model,
            ]
        if shutil.which("sglang") is not None:
            return ["sglang", "serve", "--model-path", model]

        from bibr.exceptions import UpstreamServiceError

        raise UpstreamServiceError(
            "ocr",
            "sglang is not installed in this environment. Install SGLang (e.g. `pip install sglang`) "
            "or use --ocr paddle-vllm / --ocr-url for an external SGLang server.",
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def local_media_dir(self) -> Path | None:
        return self._local_media_dir

    @property
    def loaded(self) -> bool:
        return self._reused or (self._process is not None and self._process.poll() is None)

    def _wait_until_ready(self) -> None:
        """Poll the OpenAI model listing until it advertises our served alias."""
        assert self._process is not None  # noqa: S101
        timeout = self._settings.ocr.paddle_sglang_startup_timeout
        deadline = time.monotonic() + timeout
        models_url = f"{self.base_url}/v1/models"

        notes = StartupNotes(logger, "PaddleOCR-VL SGLang", deadline=deadline, timeout=timeout)
        while time.monotonic() < deadline:
            check_startup_stop(self._stop_event, "PaddleOCR-VL SGLang")
            if self._process.poll() is not None:
                rc = self._process.returncode
                tail = self._read_stderr_tail()
                kill_process_group(self._process.pid)
                self._process = None
                self._close_stderr_fh()
                raise RuntimeError(
                    f"PaddleOCR-VL SGLang process exited during startup (code {rc}): {tail[-500:]}"
                )
            try:
                status, _reason, body = request_bytes(models_url, headers={}, timeout=5)
                if status == 200:
                    data = json.loads(body.decode("utf-8"))
                    ids = [
                        str(item["id"])
                        for item in data.get("data", [])
                        if isinstance(item, dict) and "id" in item
                    ]
                    if self._served_model in ids:
                        logger.info(
                            "PaddleOCR-VL SGLang ready (model=%s, alias=%s, port=%d)",
                            self._model,
                            self._served_model,
                            self._port,
                        )
                        return
            except (LocalHttpError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
            notes.tick()
            pause_startup_poll(2.0, self._stop_event, "PaddleOCR-VL SGLang")

        try:
            self.shutdown()
        except Exception as cleanup_err:  # noqa: BLE001
            logger.warning(
                "PaddleOCR-VL SGLang cleanup failed during startup timeout: %s", cleanup_err
            )
        raise TimeoutError(f"PaddleOCR-VL SGLang server did not become ready within {timeout}s")

    def _read_stderr_tail(self, n: int = 2000) -> str:
        if self._stderr_log is None or not self._stderr_log.exists():
            return ""
        try:
            return self._stderr_log.read_bytes()[-n:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _close_stderr_fh(self) -> None:
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def _cleanup_local_media_dir(self) -> None:
        media_dir = getattr(self, "_local_media_dir", None)
        if media_dir is not None:
            self._local_media_dir = None
            shutil.rmtree(media_dir, ignore_errors=True)

    def shutdown(self) -> None:
        """Terminate the owned process group and clean up logs and IPC scratch."""
        if self._process is None:
            self._close_stderr_fh()
            self._cleanup_local_media_dir()
            return
        process, self._process = self._process, None
        try:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (AttributeError, ProcessLookupError, PermissionError, OSError):
                process.terminate()
            try:
                process.wait(timeout=_TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (AttributeError, ProcessLookupError, PermissionError, OSError):
                    process.kill()
                process.wait(timeout=5)
        finally:
            self._close_stderr_fh()
            self._cleanup_local_media_dir()
        logger.info("PaddleOCR-VL SGLang server shut down")


@register
class PaddleSglangOcrClient:
    """Managed PaddleOCR-VL SGLang backend using the common Paddle HTTP client."""

    name: ClassVar[str] = "paddle-sglang"

    def __init__(
        self,
        model_path: str | None = None,
        model: str | None = None,
        profile=None,
        settings: GlobalSettings | None = None,
        stop_event: threading.Event | None = None,
        dedicated_gpu: bool = False,
        **_kw: object,
    ) -> None:
        effective = settings if settings is not None else snapshot_settings()
        self._server = SglangOcrServer(
            model=model_path,
            settings=effective,
            stop_event=stop_event,
            dedicated_gpu=dedicated_gpu,
        )
        try:
            self._http_client = PaddleHttpOcrClient(
                base_url=self._server.base_url,
                model=model or effective.ocr.paddle_served_model,
                profile=profile,
                settings=effective,
                api_key=self._server.api_key,
                local_media_dir=self._server.local_media_dir,
            )
        except BaseException:
            self._server.shutdown()
            raise

    @property
    def loaded(self) -> bool:
        return self._server.loaded

    async def recognize(self, image, prompt: str) -> str:
        return await self._http_client.recognize(image, prompt)

    async def wait_for_server(self) -> None:
        await self._http_client.wait_for_server()

    async def shutdown(self) -> None:
        try:
            await self._http_client.shutdown()
        finally:
            self._server.shutdown()

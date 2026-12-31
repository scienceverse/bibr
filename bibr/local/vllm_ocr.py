"""Managed local PaddleOCR-VL server for Linux/CUDA via vLLM."""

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
from typing import IO, ClassVar

from bibr.config import GlobalSettings, snapshot_settings
from bibr.local.http_runtime import (
    LocalHttpError,
    StartupNotes,
    bearer_headers,
    check_startup_stop,
    guard_managed_server_port,
    is_uv_offline_cache_miss,
    kill_process_group,
    log_server_start,
    new_server_api_key,
    own_server_key,
    pause_startup_poll,
    register_server_key,
    request_bytes,
    unregister_server_key,
    vllm_server_env,
    vllm_sleep_mode_enabled,
)
from bibr.local.ocr import PaddleHttpOcrClient
from bibr.ocr.registry import paddle_vllm_gpu_memory_utilization, register
from bibr.utils.extras import install_hint

logger = logging.getLogger(__name__)

_TERM_GRACE_S = 10


class VllmOcrServer:
    """Own a PaddleOCR-VL vLLM process and wait for its exact served alias."""

    # Set by the owner to stop the startup wait early (see ResourceManager).
    _stop_event: threading.Event | None = None
    # Per-launch key of the server this process started, which a sibling
    # pipeline reusing it shares; another process's listener has none.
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
        self._port = port if port is not None else self._settings.ocr.paddle_vllm_port
        self._process: subprocess.Popen | None = None
        self._stderr_fh: IO[bytes] | None = None
        self._stderr_log: Path | None = None
        self._local_media_dir: Path | None = None
        self._sleep_mode = False
        self._sleeping = False
        self._reused = guard_managed_server_port(
            "ocr",
            base_url=self.base_url,
            model=self._served_model,
            server_label="PaddleOCR-VL vLLM",
            request_fn=request_bytes,
        )
        if self._reused:
            # Another pipeline in this process may have started it.
            self.api_key = own_server_key(self.base_url)
            return

        from bibr.ocr.registry import paddle_vllm_unavailable_reason

        hardware_blocker = paddle_vllm_unavailable_reason()
        if hardware_blocker is not None:
            from bibr.exceptions import UpstreamServiceError

            raise UpstreamServiceError(
                "ocr",
                f"Cannot start the managed PaddleOCR-VL vLLM server: {hardware_blocker}. "
                "Use --ocr glm-llama (llama.cpp), point --ocr-url at an external OCR "
                "server, or choose a cloud vision backend (--ocr gemini|openai|anthropic).",
            )

        extra_args = shlex.split(self._settings.ocr.paddle_vllm_extra_args or "")
        max_num_seqs = int(getattr(self._settings.ocr, "paddle_vllm_max_num_seqs", 64) or 64)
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
                # Sized from what PaddleOCR-VL needs, not most of the card:
                # vLLM will not start unless the whole share is free, and
                # bibr's own ONNX sessions stay on the GPU between chunks.
                "--gpu-memory-utilization",
                str(paddle_vllm_gpu_memory_utilization(dedicated_gpu=dedicated_gpu)),
                "--max-model-len",
                "16384",
                "--max-num-seqs",
                str(max_num_seqs),
                "--max-num-batched-tokens",
                "16384",
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
            ]
        )
        prefill_interval = getattr(self._settings.ocr, "paddle_vllm_prefill_interval", None)
        if (
            isinstance(prefill_interval, int)
            and prefill_interval >= 1
            and not any(
                a == "--prefill-schedule-interval" or a.startswith("--prefill-schedule-interval=")
                for a in extra_args
            )
        ):
            cmd.extend(["--prefill-schedule-interval", str(prefill_interval)])
        local_transport = getattr(self._settings.ocr, "local_media_transport", "auto")
        shm_root = Path("/dev/shm")  # noqa: S108 — mkdtemp below creates a private 0700 dir
        if (
            local_transport == "auto"
            and not any(
                a == "--allowed-local-media-path" or a.startswith("--allowed-local-media-path=")
                for a in extra_args
            )
            and shm_root.is_dir()
            and os.access(shm_root, os.W_OK | os.X_OK)
        ):
            try:
                # mkdtemp creates the directory atomically with mode 0700.
                media_dir = Path(tempfile.mkdtemp(prefix="bibr-ocr-", dir=str(shm_root)))
                self._local_media_dir = media_dir
                cmd.extend(["--allowed-local-media-path", str(media_dir)])
            except OSError:
                self._local_media_dir = None
        self._sleep_mode = vllm_sleep_mode_enabled()
        if self._sleep_mode and "--enable-sleep-mode" not in extra_args:
            cmd.append("--enable-sleep-mode")
        cmd.extend(extra_args)

        from bibr.utils.secure_temp import open_subprocess_log

        self.api_key = new_server_api_key()
        uses_uv = bool(cmd) and Path(cmd[0]).name == "uv"
        user_set_uv_offline = "UV_OFFLINE" in os.environ

        def _spawn_and_wait(*, offline_uv: bool) -> None:
            self._stderr_log, self._stderr_fh = open_subprocess_log("vllm-ocr", self._port)
            log_server_start(logger, "PaddleOCR-VL vLLM", cmd, self._stderr_log)
            env = (
                vllm_server_env(self.api_key, enable_sleep_mode=self._sleep_mode)
                if self._sleep_mode
                else vllm_server_env(self.api_key)
            )
            if offline_uv:
                env.setdefault("UV_OFFLINE", "1")
            elif not user_set_uv_offline:
                env.pop("UV_OFFLINE", None)
            try:
                self._process = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=self._stderr_fh,
                    start_new_session=True,
                    env=env,
                )
                self._wait_until_ready()
            except BaseException:
                # Preserve _local_media_dir across an offline->online uv retry;
                # terminal failure cleans it up in the outer handler below.
                self.shutdown(keep_media_dir=True)
                raise

        try:
            if uses_uv and not user_set_uv_offline:
                try:
                    _spawn_and_wait(offline_uv=True)
                except RuntimeError as exc:
                    if not is_uv_offline_cache_miss(exc):
                        raise
                    logger.info(
                        "vLLM OCR is not yet in uv's local cache; retrying online to fetch it"
                    )
                    _spawn_and_wait(offline_uv=False)
            else:
                _spawn_and_wait(offline_uv=False)
        except BaseException:
            self._cleanup_local_media_dir()
            raise
        register_server_key(self.base_url, self.api_key)

    @staticmethod
    def _resolve_launch_cmd(model: str) -> list[str]:
        """Resolve a vLLM launcher, preferring an installed vLLM module."""
        if importlib.util.find_spec("vllm") is not None:
            return [
                sys.executable,
                # -P: never import from the user's working directory.
                "-P",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                model,
            ]
        if shutil.which("uv") is not None:
            logger.warning(
                "vLLM is not installed in this environment; launching PaddleOCR-VL through an "
                "isolated `uv tool run --from vllm==0.35.0` environment instead. The first run "
                "downloads several GB and can take minutes before OCR starts. "
                "On Python 3.11.5 through 3.13, the vllm extra skips this bootstrap: %s",
                install_hint("vllm"),
            )
            cmd = ["uv", "tool", "run"]
            if sys.version_info >= (3, 14):
                # The `vllm` extra installs nothing on 3.14; the isolated tool
                # environment can run a managed 3.13 interpreter instead.
                cmd.extend(["--python", "3.13"])
            cmd.extend(
                ["--from", "vllm==0.35.0", "--with", "openai>=2.54.0,<3", "vllm", "serve", model]
            )
            return cmd

        from bibr.exceptions import UpstreamServiceError

        raise UpstreamServiceError(
            "ocr",
            "vllm is not installed and uv is unavailable. Install uv (recommended) so bibr "
            "can launch PaddleOCR-VL in an isolated vLLM environment, or install vllm into "
            "this environment.",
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

    @property
    def sleeping(self) -> bool:
        return self._sleeping and self._process is not None and self._process.poll() is None

    def sleep(self, level: int = 1) -> bool:
        """Offload PaddleOCR-VL weights/KV cache to CPU RAM via ``POST /sleep``."""
        if not self._sleep_mode or self._reused or self._process is None:
            return False
        if self._process.poll() is not None:
            self._sleeping = False
            return False
        if self._sleeping:
            return True
        try:
            status, reason, _body = request_bytes(
                f"{self.base_url}/sleep?level={level}",
                method="POST",
                headers=bearer_headers(self.api_key),
                timeout=60.0,
            )
        except LocalHttpError as exc:
            logger.warning("PaddleOCR-VL vLLM /sleep failed (%s); falling back to shutdown", exc)
            return False
        if status != 200:
            logger.warning(
                "PaddleOCR-VL vLLM /sleep returned HTTP %d %s; falling back to shutdown",
                status,
                reason,
            )
            return False
        self._sleeping = True
        logger.info("PaddleOCR-VL vLLM server sleeping (level=%d, port=%d)", level, self._port)
        return True

    def wake_up(self) -> bool:
        """Restore a sleeping PaddleOCR-VL vLLM server onto GPU via ``POST /wake_up``."""
        if not self._sleeping or self._process is None or self._process.poll() is not None:
            self._sleeping = False
            return False
        try:
            status, reason, _body = request_bytes(
                f"{self.base_url}/wake_up",
                method="POST",
                headers=bearer_headers(self.api_key),
                timeout=60.0,
            )
        except LocalHttpError as exc:
            logger.warning("PaddleOCR-VL vLLM /wake_up failed (%s); falling back to restart", exc)
            self._sleeping = False
            return False
        if status != 200:
            logger.warning(
                "PaddleOCR-VL vLLM /wake_up returned HTTP %d %s; falling back to restart",
                status,
                reason,
            )
            self._sleeping = False
            return False
        self._sleeping = False
        logger.info("PaddleOCR-VL vLLM server woke up (port=%d)", self._port)
        return True

    def _wait_until_ready(self) -> None:
        """Poll the vLLM model listing until it advertises our served alias."""
        assert self._process is not None  # noqa: S101
        timeout = self._settings.ocr.paddle_vllm_startup_timeout
        deadline = time.monotonic() + timeout
        models_url = f"{self.base_url}/v1/models"

        notes = StartupNotes(logger, "PaddleOCR-VL vLLM", deadline=deadline, timeout=timeout)
        while time.monotonic() < deadline:
            check_startup_stop(self._stop_event, "PaddleOCR-VL vLLM")
            if self._process.poll() is not None:
                rc = self._process.returncode
                tail = self._read_stderr_tail()
                kill_process_group(self._process.pid)
                self._process = None
                self._close_stderr_fh()
                raise RuntimeError(
                    f"PaddleOCR-VL vLLM process exited during startup (code {rc}): {tail[-500:]}"
                )
            try:
                # vLLM guards /v1 behind the per-launch key.
                status, _reason, body = request_bytes(
                    models_url, headers=bearer_headers(self.api_key), timeout=5
                )
                if status == 200:
                    data = json.loads(body.decode("utf-8"))
                    ids = [
                        str(item["id"])
                        for item in data.get("data", [])
                        if isinstance(item, dict) and "id" in item
                    ]
                    if self._served_model in ids:
                        logger.info(
                            "PaddleOCR-VL vLLM ready (model=%s, alias=%s, port=%d)",
                            self._model,
                            self._served_model,
                            self._port,
                        )
                        return
            except (LocalHttpError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
            notes.tick()
            pause_startup_poll(2.0, self._stop_event, "PaddleOCR-VL vLLM")

        try:
            self.shutdown()
        except Exception as cleanup_err:  # noqa: BLE001
            logger.warning(
                "PaddleOCR-VL vLLM cleanup failed during startup timeout: %s", cleanup_err
            )
        raise TimeoutError(f"PaddleOCR-VL vLLM server did not become ready within {timeout}s")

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

    def shutdown(self, *, keep_media_dir: bool = False) -> None:
        """Terminate the owned process group and close its log handle."""
        self._sleeping = False
        if self._process is None:
            self._close_stderr_fh()
            if not keep_media_dir:
                self._cleanup_local_media_dir()
            return
        process, self._process = self._process, None
        if self.api_key:
            unregister_server_key(self.base_url, self.api_key)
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
            if not keep_media_dir:
                self._cleanup_local_media_dir()
        logger.info("PaddleOCR-VL vLLM server shut down")


@register
class PaddleVllmOcrClient:
    """Managed PaddleOCR-VL vLLM backend using the common Paddle HTTP client."""

    name: ClassVar[str] = "paddle-vllm"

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
        self._server = VllmOcrServer(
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

    @property
    def sleeping(self) -> bool:
        return self._server.sleeping

    def sleep(self, level: int = 1) -> bool:
        return self._server.sleep(level=level)

    def wake_up(self) -> bool:
        return self._server.wake_up()

    async def recognize(self, image, prompt: str) -> str:
        return await self._http_client.recognize(image, prompt)

    async def wait_for_server(self) -> None:
        await self._http_client.wait_for_server()

    async def shutdown(self) -> None:
        try:
            await self._http_client.shutdown()
        finally:
            self._server.shutdown()

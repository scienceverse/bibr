"""Managed local LLM server for Linux/CUDA via vLLM.

The managed CUDA backend for ``--llm local``. Starts ``python -m
vllm.entrypoints.openai.api_server`` as a subprocess (OpenAI-compatible
``/v1``), then points its owning pipeline settings at the local endpoint.
"""

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO

from bibr.config import snapshot_settings
from bibr.local.http_runtime import (
    MANAGED_LOCAL_LLM_RATE_LIMIT_RPM,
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
from bibr.utils.extras import install_hint

logger = logging.getLogger(__name__)

# Papers the extract stage works on at once against a vLLM server bibr started.
# ``PIPELINE_MAX_CONCURRENT_POST_PARSE``'s default of 4 suits a cloud quota or a
# server that answers one request at a time; this one batches up to 64
# sequences, and four papers kept it at about 4.5 requests a second. Measured on
# a 32 GB card over 120 papers: 16 cut the run from 570 s to 476 s, 48 only to
# 466 s while a paper's extraction took up to 93 s, past the 90 s a paper's
# equation pass is given. Setting the variable suppresses this.
MANAGED_VLLM_MAX_CONCURRENT_POST_PARSE = 16


def max_model_len(model: str, extra_args: str | None) -> int | None:
    """The ``--max-model-len`` a vLLM server for *model* is launched with, if any.

    Registry args come first and user extra args after, as on the command
    line, so the last value wins.
    """
    from bibr.local.llm_models import registry_server_args

    args = [*registry_server_args(model), *shlex.split(extra_args or "")]
    value = None
    for i, arg in enumerate(args):
        if arg == "--max-model-len" and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith("--max-model-len="):
            value = arg.split("=", 1)[1]
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _server_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def reuses_running_server(model: str, port: int) -> bool:
    """Whether a managed vLLM LLM server start for *model* reuses the server on *port*.

    The check ``VllmLlmServer`` makes before anything else
    (``guard_managed_server_port``): True when a server for *model* already
    listens on the port, one that another pipeline in this process started
    (its key is shared) or another process's, and the start reuses it without
    sizing a share or launching vLLM; False when the port is free and vLLM is
    launched. Raises ``UpstreamServiceError`` for a listener the start cannot
    use. ``ResourceManager.llm_start_refusal`` asks the same before a chunk's
    OCR, so it never predicts a refusal for a start that would reuse a server.
    """
    return guard_managed_server_port(
        "llm",
        base_url=_server_url(port),
        model=model,
        server_label="vLLM",
        request_fn=request_bytes,
    )


# Grace period between SIGTERM and SIGKILL on shutdown.
_TERM_GRACE_S = 10

# Grace period after a /health 200 before declaring readiness: a 200 from a
# previous occupant of a reused port must not pass while our server is still
# starting (mirrors LlamaCppLlmServer).
_HEALTH_GRACE_S = 1.0


class VllmLlmServer:
    """Managed vLLM subprocess for local LLM inference.

    Created by ``LlmServerStage`` AFTER OCR so a single-GPU box loads the
    two models sequentially. Constructor is **blocking** — run it in a
    thread executor.
    """

    # Set by the owner to stop the startup wait early (see ResourceManager).
    _stop_event: threading.Event | None = None
    # Per-launch key of the server this process started, which a sibling
    # pipeline reusing it shares; another process's listener has none.
    api_key = ""

    def __init__(
        self,
        model: str | None = None,
        port: int | None = None,
        mem_fraction: float | None = None,
        settings=None,
        *,
        stop_event: threading.Event | None = None,
        share_from_free_memory: bool = False,
        swaps_with_ocr: bool = False,
    ):
        """Start (or reuse) the server; blocking.

        ``mem_fraction`` (default ``llm.local_mem_fraction``) is the share
        vLLM is launched with. With ``share_from_free_memory`` it is only the
        cap: the share is worked out from the VRAM free right now (see
        ``bibr.local.vllm_share``), and ``ManagedLlmVramError`` is raised
        before launching when the model's floor does not fit.
        ``swaps_with_ocr`` says a managed PaddleOCR-VL server takes turns with
        this one on the card, so the server restarts every chunk and a start
        may be squeezed to the model's floor; otherwise (LLM-only, an OCR
        server bibr does not manage, or both servers planned side by side) it
        stays up for the run, and a start that cannot leave bibr's sessions
        their whole reserve beside the floor is refused. It also decides the
        automatic speculative decoding choice, which leaves MTP off for a
        server that restarts every chunk (``bibr.local.vllm_speculative``,
        which also needs the start's budget: the launched share of CUDA's
        total).
        """
        self._stop_event = stop_event
        self._settings = settings if settings is not None else snapshot_settings()
        from bibr.local.vllm_share import managed_llm_model

        self._model = managed_llm_model(self._settings, model)
        self._port = port if port is not None else self._settings.llm.vllm_port
        if mem_fraction is None:
            mem_fraction = self._settings.llm.local_mem_fraction
        self._process: subprocess.Popen | None = None
        self._stderr_fh: IO[bytes] | None = None
        self._stderr_log: Path | None = None
        self._sleep_mode = False
        self._sleeping = False
        self._reused = reuses_running_server(self._model, self._port)
        if self._reused:
            # Another pipeline in this process may have started it.
            self.api_key = own_server_key(self.base_url)
            return
        total_gb: float | None = None
        if share_from_free_memory:
            mem_fraction, total_gb = self._share_from_free_memory(
                mem_fraction, swaps_with_ocr=swaps_with_ocr
            )

        cmd = self._resolve_launch_cmd(self._model)
        cmd.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--gpu-memory-utilization",
                str(mem_fraction),
                # vLLM 0.24 defaults structured outputs to the mutable "auto"
                # policy. bibr sends stable repeated JSON schemas, so pin the
                # supported XGrammar backend and let user extra args override
                # it only when explicitly requested.
                "--structured-outputs-config",
                '{"backend":"xgrammar"}',
            ]
        )
        # Registry-supplied args for this model, then its speculative config,
        # before user extra args so user flags win on repeated keys.
        from bibr.local.llm_models import registry_server_args

        user_args = shlex.split(self._settings.llm.vllm_extra_args or "")
        self._sleep_mode = vllm_sleep_mode_enabled() and (
            "--enable-sleep-mode" in user_args or swaps_with_ocr
        )
        if self._sleep_mode and "--enable-sleep-mode" not in user_args:
            cmd.append("--enable-sleep-mode")
        cmd.extend(registry_server_args(self._model))
        cmd.extend(
            self._spec_decode_args(
                mem_fraction, user_args, total_gb=total_gb, swaps_with_ocr=swaps_with_ocr
            )
        )
        cmd.extend(user_args)

        # stderr to a file, never PIPE — an unread pipe deadlocks the server
        # once the OS buffer fills (same failure mode as vllm-mlx/sglang).
        from bibr.utils.secure_temp import open_subprocess_log

        # /health stays public, so the readiness poll needs no key.
        self.api_key = new_server_api_key()
        uses_uv = bool(cmd) and Path(cmd[0]).name == "uv"
        user_set_uv_offline = "UV_OFFLINE" in os.environ

        def _spawn_and_wait(*, offline_uv: bool) -> None:
            self._stderr_log, self._stderr_fh = open_subprocess_log("vllm-llm", self._port)
            log_server_start(logger, "vLLM LLM", cmd, self._stderr_log)
            env = (
                vllm_server_env(self.api_key, enable_sleep_mode=self._sleep_mode)
                if self._sleep_mode
                else vllm_server_env(self.api_key)
            )
            if offline_uv:
                env.setdefault("UV_OFFLINE", "1")
            elif not user_set_uv_offline:
                env.pop("UV_OFFLINE", None)
            # New session so shutdown() can kill the whole process group — vLLM
            # spawns worker children that would otherwise survive the launcher and
            # hold VRAM.
            # start_new_session means the server never sees the terminal's SIGINT,
            # and the readiness wait can block for minutes on a first-run weight
            # download while the wizard invites the user to press Ctrl-C — so
            # BaseException, not Exception, or the server keeps its VRAM after
            # bibr exits. Mirrors VllmOcrServer.
            try:
                self._process = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=self._stderr_fh,
                    start_new_session=True,
                    env=env,
                )
                self._wait_until_healthy()
            except BaseException:
                self.shutdown()
                raise

        if uses_uv and not user_set_uv_offline:
            try:
                _spawn_and_wait(offline_uv=True)
            except RuntimeError as exc:
                if not is_uv_offline_cache_miss(exc):
                    raise
                logger.info("vLLM is not yet in uv's local cache; retrying online to fetch it")
                _spawn_and_wait(offline_uv=False)
        else:
            _spawn_and_wait(offline_uv=False)
        register_server_key(self.base_url, self.api_key)

    def _spec_decode_args(
        self,
        mem_fraction: float,
        user_args: list[str],
        *,
        total_gb: float | None,
        swaps_with_ocr: bool,
    ) -> tuple[str, ...]:
        """The speculative decoding flags for this start (``bibr.local.vllm_speculative``).

        The budget is the launched share (a ``--gpu-memory-utilization`` in
        the user's extra args wins) of CUDA's total: *total_gb* from the
        reading the share was sized from, else read now.
        """
        from bibr.local import vllm_speculative
        from bibr.local.llm_models import registry_server_args
        from bibr.local.vllm_share import _last_flag_value

        share: float | None = mem_fraction
        raw = _last_flag_value(user_args, "--gpu-memory-utilization")
        if raw is not None:
            try:
                share = float(raw)
            except ValueError:
                share = None
        budget_gb = None
        if share is not None and share > 0 and self._settings.llm.vllm_spec_decode == "auto":
            if total_gb is None:
                from bibr.ocr import registry

                reading = registry.managed_gpu_memory()
                total_gb = reading.total_gb if reading is not None else None
            if total_gb is not None and total_gb > 0:
                budget_gb = share * total_gb
        choice = vllm_speculative.choose_spec_decode(
            self._settings,
            self._model,
            swaps_with_ocr=swaps_with_ocr,
            budget_gb=budget_gb,
            sleep_mode=self._sleep_mode,
        )
        logger.info("Managed vLLM LLM speculative decoding: %s", choice.describe())
        served = [*registry_server_args(self._model), *user_args]
        return choice.server_args(_last_flag_value(served, "--revision"))

    def _share_from_free_memory(
        self, cap: float, *, swaps_with_ocr: bool
    ) -> tuple[float, float | None]:
        """The share for this start, sized from the VRAM free now (at most *cap*).

        Returned with CUDA's total from the same reading (None without one).
        """
        from bibr.local import vllm_share
        from bibr.ocr import registry

        reading = vllm_share.settled_gpu_memory(
            registry.managed_gpu_memory,
            wait=lambda seconds: pause_startup_poll(seconds, self._stop_event, "vLLM"),
        )
        share = vllm_share.managed_llm_share(
            reading, self._settings, self._model, cap=cap, swaps_with_ocr=swaps_with_ocr
        )
        if share.reason == "floor" and swaps_with_ocr:
            logger.warning(
                "Managed vLLM LLM share %s; bibr's GPU sessions have little room left, "
                "so expect ONNX batches to split after CUDA out-of-memory",
                share.describe(),
            )
        else:
            logger.info("Managed vLLM LLM share %s", share.describe())
        return share.share, share.total_gb

    @staticmethod
    def _resolve_launch_cmd(model: str) -> list[str]:
        """Resolve the vLLM launcher prefix + model argument.

        bibr only ever launches vLLM as a subprocess, and the ``vllm`` extra is
        heavy and CUDA-specific, so an isolated ``uv tool`` environment is used
        whenever the ``vllm`` module is not importable in-process.
        """
        import importlib.util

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
                "vLLM is not installed in this environment; launching the local LLM through "
                "an isolated `uv tool run --from vllm==0.35.0` environment instead. The first "
                "run downloads several GB and can take minutes before the model loads. "
                "On Python 3.11.5 through 3.13, the vllm extra skips this bootstrap: %s",
                install_hint("vllm"),
            )
            cmd = ["uv", "tool", "run"]
            if sys.version_info >= (3, 14):
                # The `vllm` extra is marked python_version < 3.14, so ask uv
                # for a managed 3.13.
                cmd += ["--python", "3.13"]
            # `vllm serve` takes the model as a positional argument (not --model).
            # Match the audited `vllm` extra exactly. This fallback executes a
            # downloaded tool, so a floating lower bound is inappropriate.
            return [
                *cmd,
                "--from",
                "vllm==0.35.0",
                "--with",
                "openai>=2.54.0,<3",
                "vllm",
                "serve",
                model,
            ]

        from bibr.exceptions import UpstreamServiceError

        raise UpstreamServiceError(
            "llm",
            "vllm is not installed and no launcher is available. Choose one:\n"
            "  1. Install uv (recommended — keeps vLLM isolated from bibr's env):\n"
            "       curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "     Then bibr launches vLLM automatically via `uv tool run`.\n"
            "  2. Install vllm into bibr's env (Python 3.11.5 through 3.13):\n"
            f"       {install_hint('vllm')}",
        )

    @property
    def base_url(self) -> str:
        return _server_url(self._port)

    @property
    def sleeping(self) -> bool:
        return self._sleeping and self._process is not None and self._process.poll() is None

    def sleep(self, level: int = 1) -> bool:
        """Offload weights/KV cache to CPU RAM via ``POST /sleep`` (opt-in sleep mode)."""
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
            logger.warning("vLLM LLM /sleep failed (%s); falling back to full shutdown", exc)
            return False
        if status != 200:
            logger.warning(
                "vLLM LLM /sleep returned HTTP %d %s; falling back to full shutdown",
                status,
                reason,
            )
            return False
        self._sleeping = True
        logger.info("vLLM LLM server sleeping (level=%d, port=%d)", level, self._port)
        return True

    def wake_up(self) -> bool:
        """Restore a sleeping vLLM LLM server onto GPU via ``POST /wake_up``."""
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
            logger.warning("vLLM LLM /wake_up failed (%s); falling back to cold restart", exc)
            self._sleeping = False
            return False
        if status != 200:
            logger.warning(
                "vLLM LLM /wake_up returned HTTP %d %s; falling back to cold restart",
                status,
                reason,
            )
            self._sleeping = False
            return False
        self._sleeping = False
        logger.info("vLLM LLM server woke up (port=%d)", self._port)
        return True

    @property
    def _effective_settings(self):
        settings = getattr(self, "_settings", None)
        return settings if settings is not None else snapshot_settings()

    def _wait_until_healthy(self) -> None:
        """Poll ``/health`` until the engine is up (vLLM binds after load)."""
        assert self._process is not None  # noqa: S101 — set by __init__ before this call
        timeout = self._effective_settings.llm.vllm_startup_timeout
        deadline = time.monotonic() + timeout
        health_url = f"{self.base_url}/health"

        notes = StartupNotes(logger, "vLLM", deadline=deadline, timeout=timeout)
        while time.monotonic() < deadline:
            check_startup_stop(self._stop_event, "vLLM")
            if self._process.poll() is not None:
                rc = self._process.returncode
                tail = self._read_stderr_tail()
                kill_process_group(self._process.pid)
                self._close_stderr_fh()
                self._process = None
                raise RuntimeError(f"vLLM process exited during startup (code {rc}): {tail[-500:]}")
            try:
                status, _reason, _body = request_bytes(health_url, timeout=5)
                if status == 200:
                    # A 200 here may belong to a previous occupant of a reused
                    # port. Only declare readiness if our process is still
                    # alive AND a second probe after a grace period agrees.
                    if self._process.poll() is not None:
                        continue
                    time.sleep(_HEALTH_GRACE_S)
                    if self._process.poll() is not None:
                        continue
                    try:
                        status, _reason, _body = request_bytes(health_url, timeout=5)
                    except (LocalHttpError, json.JSONDecodeError):
                        continue
                    if status == 200:
                        logger.info(
                            "vLLM LLM server ready (model=%s, port=%d)",
                            self._model,
                            self._port,
                        )
                        return
            except (LocalHttpError, json.JSONDecodeError):
                pass
            notes.tick()
            pause_startup_poll(2.0, self._stop_event, "vLLM")

        try:
            self.shutdown()
        except Exception as cleanup_err:  # noqa: BLE001
            logger.warning("vLLM cleanup failed during startup timeout: %s", cleanup_err)
        raise TimeoutError(f"vLLM server did not become ready within {timeout}s")

    def configure_llm_client(self) -> None:
        """Point the owning pipeline's LLM client at the local vLLM server."""
        settings = self._effective_settings
        settings.llm.provider = "openai"
        settings.llm.base_url = self.base_url + "/v1"
        settings.llm.api_key = self.api_key or "not-needed"
        settings.llm.model = self._model
        if "context_tokens" not in settings.llm.model_fields_set:
            # Inputs are cut to fit the window the server was started with
            # (the students' registry args pin --max-model-len 32768).
            settings.llm.context_tokens = max_model_len(
                self._model, self._settings.llm.vllm_extra_args
            )
        if "rate_limit_rpm" not in settings.llm.model_fields_set:
            settings.llm.rate_limit_rpm = MANAGED_LOCAL_LLM_RATE_LIMIT_RPM
            logger.info(
                "Local vLLM backend — raising llm.rate_limit_rpm to %d",
                MANAGED_LOCAL_LLM_RATE_LIMIT_RPM,
            )
        if "max_concurrent_post_parse" not in settings.pipeline.model_fields_set:
            settings.pipeline.max_concurrent_post_parse = MANAGED_VLLM_MAX_CONCURRENT_POST_PARSE
            logger.info(
                "Local vLLM backend — raising pipeline.max_concurrent_post_parse to %d",
                MANAGED_VLLM_MAX_CONCURRENT_POST_PARSE,
            )
        logger.info(
            "LLM configured: provider=openai, model=%s, base_url=%s",
            self._model,
            settings.llm.base_url,
        )

    def _read_stderr_tail(self, n: int = 2000) -> str:
        if self._stderr_log is None or not self._stderr_log.exists():
            return ""
        try:
            data = self._stderr_log.read_bytes()
            return data[-n:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _close_stderr_fh(self) -> None:
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def shutdown(self) -> None:
        """SIGTERM the process group, escalate to SIGKILL after a grace period."""
        self._sleeping = False
        if self._process is None:
            self._close_stderr_fh()
            return
        proc, self._process = self._process, None
        if self.api_key:
            unregister_server_key(self.base_url, self.api_key)
        try:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (AttributeError, OSError):
                proc.terminate()
            try:
                proc.wait(timeout=_TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (AttributeError, OSError):
                    proc.kill()
                proc.wait(timeout=5)
        finally:
            self._close_stderr_fh()
        logger.info("vLLM LLM server shut down")

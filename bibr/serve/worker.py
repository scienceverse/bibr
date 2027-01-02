"""The ``bibr serve`` inference worker: one spawned process running the pipeline API.

The HTTP API process accepts uploads and hands each one to the worker as an
opaque descriptor (``bibr.serve.ingress``); the worker loads the models once
and runs the pipeline for many requests at a time on its own event loop. Only
descriptors and results cross the process boundary, over two one-way pipes:

- API → worker: ``("request", uid, enqueued_at, descriptor)`` and ``("stop",)``;
- worker → API: ``("ready", pid)`` or ``("setup_failed", reason)`` once, then
  ``(uid, reply)`` per request, where ``reply`` is ``("ok", result)``,
  ``("http_error", status, detail)`` or ``("error",)``.

A worker ``HTTPException`` keeps its status and detail; any other exception is
logged in the worker and answered with a generic 500, so its text never reaches
the client. A request the worker's loop picks up more than ``timeout`` seconds
after it was sent is answered 504 without running.

The API process watches the worker: when it exits, every request still waiting
on it is answered with a 503 (``inference_worker_stopped``) at once, and new
extract requests get a 503 until a worker is ready again. 503 because the requests in
flight are mostly bystanders of whatever killed the worker: ``bibr batch
--serve-url`` resubmits a 503 a bounded number of times, as it does a job whose
replica died, and takes a 500 as the paper's own failure. With ``restart`` a new
worker is started, and async jobs still in the queue wait for it; without it
(the default) ``on_fatal`` is called so the server can stop and let its
supervisor restart the service.

A worker also ends itself, with exit status ``GPU_LOST_EXIT_CODE``, at the first
CUDA fault that no later call in the process survives (``bibr.utils.gpu_fault``).
It would otherwise stay up, look ready and fail every paper.

The worker is an API object with ``setup(device)``, ``decode_request``,
``predict`` and ``encode_response`` (sync or async), pickled into the child.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import multiprocessing
import multiprocessing.connection
import os
import signal
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from bibr.utils.gpu_fault import (
    GpuContextLostError,
    gpu_fault,
    raise_if_gpu_lost,
    set_gpu_fault_handler,
)
from bibr.utils.heap import limit_arenas_for_batch, trim_after_chunk

logger = logging.getLogger(__name__)

#: The detail a request gets when the worker exits while running it.
WORKER_STOPPED_DETAIL = {
    "message": "The inference worker stopped while processing this request",
    "error_code": "inference_worker_stopped",
}
#: The detail a request gets when no worker is ready to take it.
WORKER_UNAVAILABLE_DETAIL = "Inference worker is not running"

#: How long async jobs in the queue wait for the worker that replaces a dead one.
#: After that they get the 503, so a model load that hangs does not hold them for ever.
RESTART_WAIT_SECONDS = 600.0

#: How long ``stop`` waits for the worker to exit after asking it to, and again
#: after SIGTERM, before killing it.
_STOP_GRACE_SECONDS = 5.0


#: Exit status of a worker that lost its CUDA context (``bibr.utils.gpu_fault``).
GPU_LOST_EXIT_CODE = 76


class WorkerStartError(RuntimeError):
    """The inference worker exited or failed its setup before it was ready."""


#: Payloads at or above this size are Zstd-compressed before crossing the
#: worker → API IPC pipe (~6× smaller IPC, and reused directly for HTTP
#: ``Content-Encoding: zstd`` and job-store persistence with zero recompression).
_IPC_ZSTD_MIN_BYTES = 1000
_IPC_ZSTD_LEVEL = 3


class PreEncodedJson:
    """Compact UTF-8 JSON bytes and/or Zstd-compressed bytes already prepared in the worker."""

    __slots__ = ("_data", "_raw_size", "_zstd")

    def __init__(
        self,
        data: bytes | None = None,
        *,
        zstd: bytes | None = None,
        raw_size: int | None = None,
    ) -> None:
        if data is None and zstd is None:
            raise ValueError("PreEncodedJson requires data or zstd bytes")
        self._data = data
        self._zstd = zstd
        self._raw_size = len(data) if data is not None else raw_size

    @property
    def data(self) -> bytes:
        if self._data is None:
            assert self._zstd is not None
            from bibr.utils.compression import zstd_decompress

            self._data = zstd_decompress(self._zstd)
            self._raw_size = len(self._data)
        return self._data

    @property
    def zstd(self) -> bytes | None:
        return self._zstd

    @property
    def raw_size(self) -> int | None:
        return self._raw_size

    def zstd_bytes(self, *, level: int = _IPC_ZSTD_LEVEL) -> bytes:
        if self._zstd is None:
            from bibr.utils.compression import zstd_compress

            self._zstd = zstd_compress(self.data, level=level)
        return self._zstd


class InferenceWorker:
    """Own one spawned inference worker and the requests waiting on it."""

    def __init__(
        self,
        api: object,
        *,
        timeout: float | None,
        restart: bool = False,
        device: str | None = None,
    ) -> None:
        self._api = api
        self._timeout = timeout
        self._restart = restart
        self._device = device
        self.on_fatal: Callable[[], None] | None = None
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._pending: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Future, int]] = {}
        self._process: Any = None
        self._requests: Any = None
        self._generation = 0
        self._ready = False
        self._stopping = False
        self._died = False
        self._exited_at: float | None = None  # while a dead worker is being replaced
        self._reader: threading.Thread | None = None
        # Dedicated 1-thread executor so pipe sends never stall behind default
        # thread-pool work (PDFium, Pillow, disk I/O).
        self._ipc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bibr-ipc-send")

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def died(self) -> bool:
        """The worker exited unexpectedly and was not replaced."""
        with self._lock:
            return self._died

    @property
    def restarting(self) -> bool:
        """``restart`` is replacing a dead worker, and queued jobs still wait for it."""
        with self._lock:
            exited_at = self._exited_at
            if exited_at is None or not self._restart or self._stopping or self._died:
                return False
        return time.monotonic() - exited_at < RESTART_WAIT_SECONDS

    @property
    def pid(self) -> int | None:
        process = self._process
        return process.pid if process is not None else None

    @property
    def outstanding(self) -> int:
        with self._lock:
            return len(self._pending)

    def start(self) -> None:
        """Spawn the worker and block until its setup has finished.

        Raises :class:`WorkerStartError` when the setup fails or the process
        exits first; the setup's own traceback is in the worker's log.
        """
        with self._lock:
            if self._stopping:
                return
        ctx = multiprocessing.get_context("spawn")
        request_reader, request_writer = ctx.Pipe(duplex=False)
        response_reader, response_writer = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_worker_main,
            args=(self._api, self._device, request_reader, response_writer, self._timeout),
            name="bibr-inference-worker",
        )
        process.start()
        # The child holds its own copies; closing ours lets each side see EOF
        # when the other exits.
        request_reader.close()
        response_writer.close()
        try:
            first = _await_first_message(response_reader, process)
        except BaseException:
            _end_process(process, request_writer)
            response_reader.close()
            raise
        if first[0] != "ready":
            _end_process(process, request_writer)
            response_reader.close()
            raise WorkerStartError(f"Inference worker setup failed: {first[1]}")
        with self._lock:
            if self._stopping:
                stop_now = True
                generation = self._generation
            else:
                stop_now = False
                self._generation += 1
                generation = self._generation
                self._process = process
                self._requests = request_writer
                self._ready = True
                self._died = False
                self._exited_at = None
        if stop_now:
            _end_process(process, request_writer)
            response_reader.close()
            return
        self._reader = threading.Thread(
            target=self._read_replies,
            args=(response_reader, process, generation),
            name="bibr-inference-replies",
            daemon=True,
        )
        self._reader.start()
        logger.info("Inference worker ready (pid %d)", process.pid)

    async def dispatch(self, descriptor: dict[str, object]) -> Any:
        """Run one descriptor in the worker and return its encoded result.

        Raises ``HTTPException`` with the worker's status and detail, 500 for
        any other worker failure, and 503 when no worker is ready.
        """
        from fastapi import HTTPException

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        uid = uuid.uuid4().hex
        with self._lock:
            if not self._ready or self._stopping:
                raise HTTPException(status_code=503, detail=WORKER_UNAVAILABLE_DETAIL)
            self._pending[uid] = (loop, future, self._generation)
            requests = self._requests
        try:
            payload_desc = dict(descriptor)
            raw_json = bool(payload_desc.pop("_raw_json", False))
            message = ("request", uid, time.monotonic(), payload_desc)
            try:
                await loop.run_in_executor(self._ipc_executor, self._send, requests, message)
            except (OSError, EOFError, ValueError):
                raise HTTPException(status_code=503, detail=WORKER_UNAVAILABLE_DETAIL) from None
            reply = await future
        finally:
            with self._lock:
                self._pending.pop(uid, None)
        kind = reply[0]
        if kind == "ok":
            return reply[1]
        if kind == "ok_zstd":
            zstd_payload, raw_size = reply[1], reply[2]
            if raw_json:
                return PreEncodedJson(zstd=zstd_payload, raw_size=raw_size)
            from bibr.utils.compression import zstd_decompress
            from bibr.utils.json_fast import loads_bytes

            return await asyncio.to_thread(lambda: loads_bytes(zstd_decompress(zstd_payload)))
        if kind == "ok_json":
            if raw_json:
                return PreEncodedJson(reply[1])
            from bibr.utils.json_fast import loads_bytes

            return await asyncio.to_thread(loads_bytes, reply[1])
        if kind == "http_error":
            raise HTTPException(status_code=reply[1], detail=reply[2])
        if kind == "worker_stopped":
            raise HTTPException(status_code=503, detail=WORKER_STOPPED_DETAIL)
        raise HTTPException(status_code=500, detail="Internal server error")

    def stop(self) -> None:
        """Ask the worker to exit, then terminate and kill it if it does not."""
        with self._lock:
            self._stopping = True
            self._ready = False
            self._exited_at = None
            process, requests = self._process, self._requests
        if process is not None:
            _end_process(process, requests, send_lock=self._send_lock)
        if self._reader is not None:
            self._reader.join(timeout=_STOP_GRACE_SECONDS)
        self._fail_pending(None)
        self._ipc_executor.shutdown(wait=False)

    def _send(self, connection, message) -> None:
        with self._send_lock:
            connection.send(message)

    def _read_replies(self, connection, process, generation: int) -> None:
        try:
            while True:
                ready = multiprocessing.connection.wait([connection, process.sentinel])
                if connection not in ready and not connection.poll():
                    break
                try:
                    uid, reply = connection.recv()
                except (EOFError, OSError):
                    break
                self._resolve(uid, reply)
        finally:
            connection.close()
        self._worker_exited(process, generation)

    def _resolve(self, uid: str, reply: tuple) -> None:
        with self._lock:
            entry = self._pending.get(uid)
        if entry is None:
            return  # its waiter is gone
        loop, future, _ = entry
        loop.call_soon_threadsafe(_set_result, future, reply)

    def _fail_pending(self, generation: int | None) -> int:
        with self._lock:
            entries = [
                entry
                for entry in self._pending.values()
                if generation is None or entry[2] == generation
            ]
        for loop, future, _ in entries:
            try:
                loop.call_soon_threadsafe(_set_result, future, ("worker_stopped",))
            except RuntimeError:  # its loop is closed
                continue
        return len(entries)

    def _worker_exited(self, process, generation: int) -> None:
        with self._lock:
            if generation != self._generation:
                return
            stopping = self._stopping
            if not stopping and self._restart:
                self._exited_at = time.monotonic()
            self._ready = False
        failed = self._fail_pending(generation)
        process.join(timeout=_STOP_GRACE_SECONDS)
        with self._lock:
            stopping = self._stopping
        if stopping:
            return
        logger.error(
            "Inference worker (pid %s) exited with code %s; %d in-flight request(s) failed",
            process.pid,
            process.exitcode,
            failed,
        )
        if self._restart:
            try:
                self.start()
                return
            except Exception:
                logger.exception("Inference worker could not be restarted")
        with self._lock:
            self._died = True
            self._exited_at = None
        if self.on_fatal is not None:
            self.on_fatal()


def _set_result(future: asyncio.Future, reply: tuple) -> None:
    if not future.done():
        future.set_result(reply)


def _await_first_message(connection, process) -> tuple:
    while True:
        ready = multiprocessing.connection.wait([connection, process.sentinel])
        if connection in ready or connection.poll():
            try:
                message: tuple = connection.recv()
                return message
            except (EOFError, OSError):
                pass
        process.join()
        raise WorkerStartError(
            f"Inference worker exited during setup (exit code {process.exitcode})"
        )


def _end_process(process, requests, *, send_lock: threading.Lock | None = None) -> None:
    if requests is not None:
        # Under the dispatch threads' lock: two writers interleaved on one pipe
        # would corrupt both messages.
        with send_lock if send_lock is not None else contextlib.nullcontext():
            try:
                requests.send(("stop",))
            except (OSError, EOFError, ValueError):
                pass
    process.join(timeout=_STOP_GRACE_SECONDS)
    if process.is_alive():
        logger.warning("Inference worker (pid %s) did not stop; terminating it", process.pid)
        process.terminate()
        process.join(timeout=_STOP_GRACE_SECONDS)
    if process.is_alive():
        logger.warning("Inference worker (pid %s) did not terminate; killing it", process.pid)
        process.kill()
        process.join()
    if requests is not None:
        try:
            requests.close()
        except OSError:
            pass


# ---------------------------------------------------------------- the worker side


def _worker_main(api, device, requests, replies, timeout) -> None:
    """Entry point of the spawned worker process."""
    # Ctrl+C reaches the whole process group. The API process drains in-flight
    # requests on SIGINT and then stops this worker, so the worker must not die
    # first and fail the requests being drained.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # PIPELINE_MALLOC_ARENAS, before setup starts model and page threads.
    limit_arenas_for_batch(getattr(api, "_settings", None))
    try:
        api.setup(device)
        raise_if_gpu_lost()
    except BaseException as exc:  # noqa: BLE001 - reported to the API process
        logger.exception("Inference worker setup failed")
        lost = gpu_fault() or isinstance(exc, GpuContextLostError)
        reason = GpuContextLostError.__name__ if lost else type(exc).__name__
        _send_quietly(replies, ("setup_failed", reason))
        replies.close()
        if lost:
            os._exit(GPU_LOST_EXIT_CODE)
        raise SystemExit(1) from None
    _send_quietly(replies, ("ready", os.getpid()))
    try:
        import uvloop

        uvloop.run(_serve(api, requests, replies, timeout))
    except ImportError:
        asyncio.run(_serve(api, requests, replies, timeout))


def _send_quietly(connection, message) -> bool:
    try:
        connection.send(message)
        return True
    except (OSError, EOFError, ValueError):
        return False


async def _serve(api, requests, replies, timeout) -> None:
    loop = asyncio.get_running_loop()
    inbox: asyncio.Queue = asyncio.Queue()
    send_lock = threading.Lock()
    ipc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bibr-worker-ipc")
    tasks: set[asyncio.Task] = set()
    settings = getattr(api, "_settings", None)
    running = 0
    completed_since_trim = 0
    sustained_trim_every = 32

    def receive() -> None:
        while True:
            try:
                message = requests.recv()
            except (EOFError, OSError):
                message = ("stop",)
            loop.call_soon_threadsafe(inbox.put_nowait, message)
            if message[0] == "stop":
                return

    def send(message) -> None:
        with send_lock:
            replies.send(message)

    async def reply(uid: str, answer: tuple) -> None:
        try:
            await loop.run_in_executor(ipc_executor, send, (uid, answer))
        except (OSError, EOFError):
            return  # the API process is gone
        except Exception:  # noqa: BLE001 - an unpicklable result
            logger.exception("Inference request %s produced a result that cannot be sent", uid)
            await loop.run_in_executor(ipc_executor, _send_locked_quietly, send, (uid, ("error",)))

    def end_process_without_gpu() -> None:
        # Nothing this process does on the card works any more, so it makes way
        # for a new one. The API process answers every waiter, this request's
        # included, with the 503 that clients retry. No clean-up: releasing CUDA
        # objects on a lost context can hang.
        logger.critical(
            "Inference hit a graphics card fault that only a new process can "
            "clear; ending the inference worker (exit code %d)",
            GPU_LOST_EXIT_CODE,
        )
        for handler in (*logging.getLogger().handlers, *logging.getLogger("bibr").handlers):
            with contextlib.suppress(Exception):
                handler.flush()
        # Not in the middle of another request's reply.
        send_lock.acquire(timeout=_STOP_GRACE_SECONDS)
        os._exit(GPU_LOST_EXIT_CODE)

    async def handle(uid: str, descriptor: dict) -> None:
        from fastapi import HTTPException

        try:
            decoded = await _call(api.decode_request, descriptor)
            if isinstance(decoded, dict):
                decoded["_release_content"] = True
            predicted = await _call(api.predict, decoded)
            del decoded
            encoded = await _call(api.encode_response, predicted)
            pre_zstd = predicted.get("_encoded_zstd") if isinstance(predicted, dict) else None
            pre_size = predicted.get("_encoded_size") if isinstance(predicted, dict) else None
            pre_encoded = predicted.get("_encoded_json") if isinstance(predicted, dict) else None
            if isinstance(encoded, PreEncodedJson):
                if encoded.zstd is not None:
                    answer: tuple = ("ok_zstd", encoded.zstd, encoded.raw_size)
                elif len(encoded.data) >= _IPC_ZSTD_MIN_BYTES:
                    from bibr.utils.compression import zstd_compress

                    raw = encoded.data
                    zbytes = await asyncio.to_thread(zstd_compress, raw, level=_IPC_ZSTD_LEVEL)
                    answer = ("ok_zstd", zbytes, len(raw))
                else:
                    answer = ("ok_json", encoded.data)
            elif isinstance(pre_zstd, bytes) and (isinstance(encoded, dict) or encoded is None):
                answer = ("ok_zstd", pre_zstd, pre_size)
            elif isinstance(pre_encoded, bytes) and isinstance(encoded, dict):
                if len(pre_encoded) >= _IPC_ZSTD_MIN_BYTES:
                    from bibr.utils.compression import zstd_compress

                    zbytes = await asyncio.to_thread(
                        zstd_compress, pre_encoded, level=_IPC_ZSTD_LEVEL
                    )
                    answer = ("ok_zstd", zbytes, len(pre_encoded))
                else:
                    answer = ("ok_json", pre_encoded)
            elif isinstance(encoded, dict):
                from bibr.utils.compression import zstd_compress
                from bibr.utils.json_fast import dumps_bytes

                def _pack_dict() -> tuple:
                    raw_bytes = dumps_bytes(encoded)
                    if len(raw_bytes) >= _IPC_ZSTD_MIN_BYTES:
                        return (
                            "ok_zstd",
                            zstd_compress(raw_bytes, level=_IPC_ZSTD_LEVEL),
                            len(raw_bytes),
                        )
                    return ("ok_json", raw_bytes)

                try:
                    answer = await asyncio.to_thread(_pack_dict)
                except (TypeError, ValueError):
                    answer = ("ok", encoded)
            else:
                answer = ("ok", encoded)
        except HTTPException as exc:
            answer = ("http_error", exc.status_code, exc.detail)
        except GpuContextLostError:
            end_process_without_gpu()
            return
        except Exception:  # noqa: BLE001 - never reaches the client as text
            logger.exception("Inference request %s failed", uid)
            answer = ("error",)
        await reply(uid, answer)

    async def run(uid: str, descriptor: dict) -> None:
        nonlocal running, completed_since_trim
        try:
            await handle(uid, descriptor)
        finally:
            running -= 1
            completed_since_trim += 1
        # The reply is sent and handle's locals are gone. With nothing else
        # running or waiting, hand the freed memory back (bibr.utils.heap).
        # Under sustained load where running never hits zero, trim periodically
        # so freed glibc arena pages cannot grow unboundedly across long batches.
        if (not running and inbox.empty()) or completed_since_trim >= sustained_trim_every:
            completed_since_trim = 0
            await trim_after_chunk(settings)

    def on_gpu_fault() -> None:
        # A model thread can outlive the request that started it.
        loop.call_soon_threadsafe(end_process_without_gpu)

    threading.Thread(target=receive, name="bibr-inference-requests", daemon=True).start()
    set_gpu_fault_handler(on_gpu_fault)
    try:
        while True:
            message = await inbox.get()
            if message[0] == "stop":
                break
            _, uid, enqueued_at, descriptor = message
            if timeout and time.monotonic() - enqueued_at > timeout:
                logger.error(
                    "Request %s waited %.0f s for the worker (timeout %s s); not run",
                    uid,
                    time.monotonic() - enqueued_at,
                    timeout,
                )
                await reply(uid, ("http_error", 504, "Request timed out"))
                continue
            running += 1
            task = asyncio.create_task(run(uid, descriptor), name=f"bibr-inference-{uid}")
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        for task in tuple(tasks):
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        set_gpu_fault_handler(None)
        ipc_executor.shutdown(wait=False)
        replies.close()


def _send_locked_quietly(send, message) -> None:
    try:
        send(message)
    except (OSError, EOFError, ValueError):
        pass


async def _call(fn, value):
    result = fn(value)
    if inspect.isawaitable(result):
        result = await result
    return result

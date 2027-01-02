"""Recognise a CUDA fault that this process cannot recover from.

Some CUDA errors belong to one call. Others break the process's connection to
the card: NVIDIA's ``driver_types.h`` says of them that they leave "the process
in an inconsistent state and any further CUDA work will return the same error.
To continue using CUDA, the process must be terminated and relaunched." After
one of those, every later paper fails the same way while the process looks
alive: on 2026-12-24 a server met ``CUDA failure 700`` and then refused each
paper with ``layout_failed`` for eight days, and ``/ready`` answered 200.

``bibr serve`` therefore ends its inference worker at the first such fault
(``bibr.serve.worker``), which is what makes it start with a working card again.
Out-of-memory failures are not faults: ``bibr.utils.gpu_oom`` retries them.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from bibr.exceptions import BibrError

logger = logging.getLogger(__name__)

#: The ``cudaError`` codes whose description in ``driver_types.h`` (CUDA 12.9)
#: ends with "the process must be terminated and relaunched".
TERMINAL_CUDA_ERRORS = frozenset(
    {
        226,  # contained memory error
        700,  # illegal address
        702,  # launch timeout
        710,  # device-side assert
        714,  # hardware stack error
        715,  # illegal instruction
        716,  # misaligned address
        717,  # invalid address space
        718,  # invalid program counter
        719,  # launch failure
        721,  # tensor memory leak
        810,  # MPS client terminated
        911,  # external device
    }
)

#: ONNX Runtime writes ``CUDA failure <code>: <description>``.
_ORT_CUDA_FAILURE = re.compile(r"\bcuda failure ([0-9]{3})\b", re.IGNORECASE)

#: torch writes ``CUDA error: <description>``, without the code.
_TORCH_CUDA_FAULT = re.compile(
    r"\bcuda error: (?:an illegal memory access was encountered|device-side assert triggered"
    r"|unspecified launch failure|misaligned address|invalid program counter"
    r"|hardware stack error|illegal instruction)",
    re.IGNORECASE,
)


class GpuContextLostError(RuntimeError):
    """This process can do no more CUDA work and has to be replaced."""


_fault: str | None = None
_fault_lock = threading.Lock()
_on_fault: Callable[[], None] | None = None


def is_terminal_gpu_fault(exc: BaseException) -> bool:
    """Inspect a local CUDA failure and its explicit causes.

    An implicit exception context may belong to unrelated work that prompted
    a fallback. Only the local operation can tell us whether the card failed.
    """
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        message = str(link)
        codes = {int(code) for code in _ORT_CUDA_FAILURE.findall(message)}
        if codes & TERMINAL_CUDA_ERRORS or _TORCH_CUDA_FAULT.search(message):
            return True
        link = link.__cause__
    return False


def note_gpu_fault(exc: BaseException) -> bool:
    """Record a terminal fault at the local CUDA call that raised it.

    Callers that go on without a model that failed (the classifiers) hide the
    exception from the request, so the session that raised it notes it here.
    """
    global _fault
    # Application errors may include document text or a remote service's
    # diagnostics. A local runtime records its own failure before wrapping.
    if isinstance(exc, BibrError) or not is_terminal_gpu_fault(exc):
        return False
    with _fault_lock:
        if _fault is not None:
            return True
        _fault = type(exc).__name__
        notify = _on_fault
    logger.error("The graphics card failed in a way this process cannot recover from: %s", exc)
    if notify is not None:
        notify()
    return True


def gpu_fault() -> bool:
    """Whether a terminal CUDA fault was noted in this process."""
    return _fault is not None


def set_gpu_fault_handler(handler: Callable[[], None] | None) -> None:
    """Notify the inference worker even if the request has already timed out."""
    global _on_fault
    with _fault_lock:
        _on_fault = handler
        lost = _fault is not None
    if lost and handler is not None:
        handler()


def raise_if_gpu_lost() -> None:
    if gpu_fault():
        raise GpuContextLostError("the CUDA context of this process is lost")


@contextmanager
def local_cuda(device: str | None = "cuda") -> Iterator[None]:
    """Guard local CUDA calls only, before a caller can retry or hide the error."""
    if str(device).partition(":")[0] != "cuda":
        yield
        return
    raise_if_gpu_lost()
    try:
        yield
    except Exception as exc:
        note_gpu_fault(exc)
        raise

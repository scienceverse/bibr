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
_ORT_CUDA_FAILURE = re.compile(r"\bcuda failure (\d+)\b", re.IGNORECASE)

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


def _chain(exc: BaseException) -> list[BaseException]:
    """*exc* and everything it was raised from or while handling, each once."""
    found: list[BaseException] = []
    todo: list[BaseException | None] = [exc]
    while todo:
        current = todo.pop()
        if current is None or any(current is seen for seen in found):
            continue
        found.append(current)
        todo += [current.__cause__, current.__context__]
    return found


def is_terminal_gpu_fault(exc: BaseException) -> bool:
    """Whether *exc*, or an exception beneath it, is a CUDA fault no retry survives."""
    for link in _chain(exc):
        message = str(link)
        codes = {int(code) for code in _ORT_CUDA_FAILURE.findall(message)}
        if codes & TERMINAL_CUDA_ERRORS or _TORCH_CUDA_FAULT.search(message):
            return True
    return False


def note_gpu_fault(exc: BaseException) -> bool:
    """Remember *exc* for :func:`gpu_fault` if it is a terminal fault; say whether it is.

    Callers that go on without a model that failed (the classifiers) hide the
    exception from the request, so the session that raised it notes it here.
    """
    global _fault
    if not is_terminal_gpu_fault(exc):
        return False
    with _fault_lock:
        first = _fault is None
        if first:
            _fault = type(exc).__name__
    if first:
        logger.error("The graphics card failed in a way this process cannot recover from: %s", exc)
    return True


def gpu_fault() -> bool:
    """Whether a terminal CUDA fault was noted in this process."""
    return _fault is not None

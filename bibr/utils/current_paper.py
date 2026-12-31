"""The paper that the running code works on, so that a message can name it.

A run over several papers reads some of them at the same time. The name is a context
variable: each task, and each thread that ``asyncio.to_thread`` starts from it, keeps its own.
"""

from __future__ import annotations

from contextvars import ContextVar

_paper: ContextVar[str | None] = ContextVar("bibr_current_paper", default=None)
_several = False


def several_papers(several: bool = True) -> None:
    """Say whether this run reads more than one paper. With one, no message has to name it."""
    global _several
    _several = several


def note_paper(name: str | None) -> None:
    """Note the file name of the paper that this task, and what it starts, works on."""
    _paper.set(name)


def named(message: str) -> str:
    """*message* behind the name of its paper, unless it says it or there is only one."""
    name = _paper.get()
    return f"{name}: {message}" if _several and name and name not in message else message

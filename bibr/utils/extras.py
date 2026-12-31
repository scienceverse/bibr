"""How to add one of bibr's extras to the installation that is running.

``uv sync`` needs a source checkout and ``uv add`` a project. The documented install is
``uv tool install``, where both fail, so a message names the command for this installation.
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path


def is_uv_tool_env(prefix: Path | None = None) -> bool:
    """Whether *prefix* (default ``sys.prefix``) is a ``uv tool`` environment."""
    return ((prefix or Path(sys.prefix)) / "uv-receipt.toml").is_file()


def uv_tool_requirement(prefix: Path | None = None) -> tuple[set[str], str] | None:
    """Return ``(existing_extras, version_specifier)`` for a PyPI ``uv tool`` bibr install.

    Returns ``None`` when not running inside a ``uv tool`` environment, when
    the receipt is unreadable, when ``--with`` added extra tool requirements,
    or when bibr came from a local path/git/URL source (in which case
    ``uv pip install --python sys.executable`` avoids clobbering the custom
    tool install).
    """
    if not is_uv_tool_env(prefix):
        return None
    receipt_path = (prefix or Path(sys.prefix)) / "uv-receipt.toml"
    try:
        data = tomllib.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return None
    requirements = tool.get("requirements")
    if not isinstance(requirements, list) or len(requirements) != 1:
        return None
    entry = requirements[0]
    if not isinstance(entry, dict) or entry.get("name") != "bibr":
        return None
    if any(key in entry for key in ("directory", "path", "git", "url", "editable")):
        return None
    raw_extras = entry.get("extras") or []
    if not isinstance(raw_extras, list) or not all(isinstance(e, str) for e in raw_extras):
        return None
    raw_specifier = entry.get("specifier") or ""
    if not isinstance(raw_specifier, str):
        return None
    return set(raw_extras), raw_specifier


def uv_tool_command(extras: Iterable[str], *, uv: str = "uv") -> list[str] | None:
    """``uv tool install`` with *extras* next to those bibr has; ``None`` outside a uv tool."""
    found = uv_tool_requirement()
    if found is None:
        return None
    existing, specifier = found
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    merged = ",".join(sorted(existing | set(extras)))
    return [uv, "tool", "install", "--python", python, f"bibr[{merged}]{specifier}"]


def uv_tool_hint(extra: str) -> str | None:
    """:func:`uv_tool_command` as a line to copy, quoted for every shell."""
    command = uv_tool_command({extra})
    return None if command is None else " ".join([*command[:-1], f'"{command[-1]}"'])


def install_hint(extra: str) -> str:
    """How to add *extra* here: one command for a uv tool, else one for each kind of install."""
    return uv_tool_hint(extra) or (
        f'pip install "bibr[{extra}]" (in a uv project: uv add "bibr[{extra}]"; '
        f"in a bibr source checkout: uv sync --extra {extra})"
    )

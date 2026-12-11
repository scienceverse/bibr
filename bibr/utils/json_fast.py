"""Fast compact UTF-8 JSON helpers backed by ``pydantic_core`` with stdlib fallback.

Preserves stdlib ``json.dumps(..., ensure_ascii=False, allow_nan=False,
separators=(",", ":")).encode("utf-8")`` semantics — including rejecting
``NaN`` / ``Infinity`` with ``ValueError`` and refusing non-JSON types
(``datetime``, ``set``, ``Path``, dataclasses) with ``TypeError`` so callers
like ``render_json_response`` still delegate them to ``jsonable_encoder``.
"""

from __future__ import annotations

import json
import math
from typing import Any

try:
    import pydantic_core as _pydantic_core
except ImportError:  # pragma: no cover - optional fallback when pydantic_core is absent
    _pydantic_core = None  # type: ignore[assignment]

_ISFINITE = math.isfinite


def _can_use_fast_encoder(obj: Any, *, allow_nan: bool) -> bool:
    """Return True if *obj* is a finite, acyclic tree of exact JSON built-in types.

    Raises ``ValueError`` on circular references or non-finite floats (when
    *allow_nan* is False), matching stdlib ``json.dumps``. Returns False for
    non-JSON types (``datetime``, ``set``, ``Path``, dataclasses), subclasses
    (``dict`` subclasses with custom ``.items()``, ``Enum``s), or non-``str``
    dict keys so the stdlib encoder handles or rejects them with identical
    semantics.
    """
    t = type(obj)
    if t is str or t is int or t is bool or obj is None:
        return True
    if t is float:
        if not allow_nan and not _ISFINITE(obj):
            raise ValueError(f"Out of range float values are not JSON compliant: {obj!r}")
        return True
    if t is not dict and t is not list and t is not tuple:
        return False

    active: set[int] = set()
    stack: list[tuple[Any, bool]] = [(obj, True)]
    while stack:
        cur, entering = stack.pop()
        cid = id(cur)
        if not entering:
            active.remove(cid)
            continue
        if cid in active:
            raise ValueError("Circular reference detected")
        active.add(cid)
        stack.append((cur, False))
        ct = type(cur)
        if ct is dict:
            for k, v in cur.items():
                if type(k) is not str:
                    return False
                vt = type(v)
                if vt is str or vt is int or vt is bool or v is None:
                    continue
                if vt is float:
                    if not allow_nan and not _ISFINITE(v):
                        raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
                elif vt is dict or vt is list or vt is tuple:
                    stack.append((v, True))
                else:
                    return False
        else:
            for v in cur:
                vt = type(v)
                if vt is str or vt is int or vt is bool or v is None:
                    continue
                if vt is float:
                    if not allow_nan and not _ISFINITE(v):
                        raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
                elif vt is dict or vt is list or vt is tuple:
                    stack.append((v, True))
                else:
                    return False
    return True


def dumps_bytes(obj: Any, *, allow_nan: bool = False) -> bytes:
    """Serialize *obj* to compact UTF-8 JSON bytes."""
    if _pydantic_core is not None and _can_use_fast_encoder(obj, allow_nan=allow_nan):
        try:
            return _pydantic_core.to_json(obj)
        except ValueError:
            # Fall back to stdlib for edge cases like lone surrogates or deep
            # nesting so exact exception types (e.g. UnicodeEncodeError) match.
            pass
    # Pure-Python iterencode fallback avoids CPython's GIL-holding C encoder
    # on edge-case payloads (e.g. non-str dict keys or dict subclasses). On very
    # deep nesting past Python's generator frame limit, fall back to encode().
    encoder = json.JSONEncoder(
        ensure_ascii=False,
        allow_nan=allow_nan,
        separators=(",", ":"),
    )
    try:
        return "".join(encoder.iterencode(obj)).encode("utf-8")
    except RecursionError:
        return encoder.encode(obj).encode("utf-8")


def loads_bytes(data: bytes | bytearray | memoryview | str) -> Any:
    """Deserialize UTF-8 JSON bytes or str."""
    if _pydantic_core is not None:
        if isinstance(data, memoryview):
            data = bytes(data)
        return _pydantic_core.from_json(data)
    return json.loads(data)

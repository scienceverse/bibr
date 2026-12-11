"""Fast compact UTF-8 JSON helpers backed by ``orjson`` with stdlib fallback.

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
    import orjson as _orjson

    _ORJSON_OPTS = _orjson.OPT_PASSTHROUGH_DATETIME | _orjson.OPT_PASSTHROUGH_DATACLASS
except ImportError:  # pragma: no cover - optional fallback when orjson is absent
    _orjson = None  # type: ignore[assignment]
    _ORJSON_OPTS = 0

_ISFINITE = math.isfinite


def _assert_finite(obj: Any) -> None:
    """Raise ``ValueError`` if *obj* contains any non-finite float (NaN / ±Inf).

    Iterative so deeply nested structures cannot hit ``RecursionError``, and
    fast on scientific paper exports whose bulk is strings (skips ``str``/``int``/
    ``bool``/``None`` in O(1) via exact ``type()`` checks).
    """
    t = type(obj)
    if t is float:
        if not _ISFINITE(obj):
            raise ValueError(f"Out of range float values are not JSON compliant: {obj!r}")
        return
    if (
        t is not dict
        and t is not list
        and t is not tuple
        and not isinstance(obj, (dict, list, tuple))
    ):
        if isinstance(obj, float) and not _ISFINITE(obj):
            raise ValueError(f"Out of range float values are not JSON compliant: {obj!r}")
        return
    stack: list[Any] = [obj]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        ct = type(cur)
        if ct is dict:
            cid = id(cur)
            if cid in seen:
                raise ValueError("Circular reference detected")
            seen.add(cid)
            for v in cur.values():
                vt = type(v)
                if vt is float:
                    if not _ISFINITE(v):
                        raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
                elif vt is dict or vt is list or vt is tuple or isinstance(v, (dict, list, tuple)):
                    stack.append(v)
                elif isinstance(v, float) and not _ISFINITE(v):
                    raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid in seen:
                raise ValueError("Circular reference detected")
            seen.add(cid)
            for _, v in cur.items():
                vt = type(v)
                if vt is float:
                    if not _ISFINITE(v):
                        raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
                elif vt is dict or vt is list or vt is tuple or isinstance(v, (dict, list, tuple)):
                    stack.append(v)
                elif isinstance(v, float) and not _ISFINITE(v):
                    raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
        else:
            cid = id(cur)
            if cid in seen:
                raise ValueError("Circular reference detected")
            seen.add(cid)
            for v in cur:
                vt = type(v)
                if vt is float:
                    if not _ISFINITE(v):
                        raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")
                elif vt is dict or vt is list or vt is tuple or isinstance(v, (dict, list, tuple)):
                    stack.append(v)
                elif isinstance(v, float) and not _ISFINITE(v):
                    raise ValueError(f"Out of range float values are not JSON compliant: {v!r}")


def dumps_bytes(obj: Any, *, allow_nan: bool = False) -> bytes:
    """Serialize *obj* to compact UTF-8 JSON bytes."""
    if not allow_nan:
        _assert_finite(obj)
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_ORJSON_OPTS)
        except TypeError:
            # Fall back for stdlib-accepted edge cases (e.g. >64-bit ints, int keys)
            # while still letting stdlib raise TypeError for unsupported objects.
            pass
    # Pure-Python iterencode fallback avoids CPython's GIL-holding C encoder
    # on edge-case payloads (e.g. non-str dict keys or >64-bit ints). On very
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
    if _orjson is not None:
        return _orjson.loads(data)
    return json.loads(data)

"""Tests for ``bibr.utils.json_fast`` byte-exact stdlib compatibility."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from bibr.utils.json_fast import dumps_bytes, loads_bytes


@dataclass
class _SampleDC:
    x: int = 1


class _OverrideItemsDict(dict):
    def items(self):
        return [("overridden", 42)]


def _stdlib_compact(obj: object, *, allow_nan: bool = False) -> bytes:
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=allow_nan,
        separators=(",", ":"),
    ).encode("utf-8")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        True,
        False,
        0,
        -123,
        10**35,
        0.0,
        -0.0,
        3.14159,
        "plain",
        "naïve café αβγ 日本語 🚀",
        'a/b "quoted" \\n \x00\x08\x0c\n\r\t\x1f \u2028\u2029',
        [],
        (),
        {},
        {"a": [1, (2, 3), {"nested": True, "empty": None}]},
    ],
)
def test_dumps_bytes_matches_stdlib_byte_for_byte(payload: object) -> None:
    raw = dumps_bytes(payload)
    assert raw == _stdlib_compact(payload)
    assert loads_bytes(raw) == json.loads(raw)


def test_shared_non_circular_references_serialize() -> None:
    shared = {"k": "v"}
    payload = [shared, shared]
    assert dumps_bytes(payload) == _stdlib_compact(payload)


def test_circular_reference_raises_value_error() -> None:
    loop: list[object] = []
    loop.append(loop)
    with pytest.raises(ValueError, match="Circular reference"):
        dumps_bytes(loop)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected_by_default_and_allowed_when_opted_in(bad: float) -> None:
    for container in (bad, [1, bad], {"k": bad}, {"nested": [{"v": bad}]}):
        with pytest.raises(ValueError, match="Out of range float"):
            dumps_bytes(container, allow_nan=False)
        assert dumps_bytes(container, allow_nan=True) == _stdlib_compact(container, allow_nan=True)


@pytest.mark.parametrize(
    "unsupported",
    [
        datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        {1, 2},
        Path("/tmp/example.pdf"),
        _SampleDC(),
        {"nested": Path("/tmp/a")},
    ],
)
def test_non_json_types_raise_type_error(unsupported: object) -> None:
    with pytest.raises(TypeError):
        dumps_bytes(unsupported)


def test_dict_subclass_items_and_int_keys_fall_back_to_stdlib() -> None:
    assert dumps_bytes(_OverrideItemsDict(a=1)) == b'{"overridden":42}'
    assert dumps_bytes({1: "one"}) == b'{"1":"one"}'


def test_lone_surrogate_raises_unicode_encode_error() -> None:
    with pytest.raises(UnicodeEncodeError):
        dumps_bytes("\ud800")


def test_loads_bytes_accepts_bytes_bytearray_memoryview_and_str() -> None:
    raw = b'{"title":"caf\xc3\xa9","n":3}'
    expected = {"title": "café", "n": 3}
    assert loads_bytes(raw) == expected
    assert loads_bytes(bytearray(raw)) == expected
    assert loads_bytes(memoryview(raw)) == expected
    assert loads_bytes(raw.decode("utf-8")) == expected


def test_loads_bytes_rejects_malformed_json_with_value_error() -> None:
    with pytest.raises(ValueError):
        loads_bytes(b"{invalid")

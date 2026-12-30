"""Frozen reversible archival codec for bibr export dictionaries.

This module intentionally has **zero imports** from ``bibr.export.models``,
``bibr.utils.inline_markup``, ``pandas`` or pipeline code so that an archive
written today decodes identically in future releases even as extraction logic
evolves.

Design invariants
-----------------
- **Predict, verify, then omit**: Every redundancy elimination runs the exact
  frozen decoder prediction and verifies strict type- and value-equality before
  omitting the original value. Any non-conforming row keeps its literal value.
- **Zero sentinel collisions**: Column derivations and binary figure blob
  references live in typed structural wrappers / side tables, never as magic
  strings inside content fields.
- **Exact canonical JSON fidelity**: ``encode_paper`` decodes its own output
  and verifies ``canonical_json_bytes(decoded) == canonical_json_bytes(source)``
  before returning; on any mismatch it falls back to literal raw storage
  (``{"$v": 1, "$raw": payload}``).
- **Forward compatibility**: Unknown 13.x keys at the root, in ``metadata``, in
  ``extraction`` or on individual content rows (uniform or heterogeneous) are
  preserved without loss, distinguishing absent keys from explicit ``null``.
"""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal

logger = logging.getLogger(__name__)

CODEC_VERSION = 1
CONTENT_HASH_DOMAIN = b"bibr-content-13-v1\0"

# Hard decoding caps against hostile/corrupt columnar payloads.
_MAX_TABLE_ROWS = 2_000_000
_MAX_TABLE_CELLS = 20_000_000
_MAX_RESTORED_FIGURE_BYTES = 256 * 1024 * 1024
# Text that rows repeat takes a few bytes in the archive and its full size when decoded.
_MAX_REPEATED_CHARS = 256 * 1024 * 1024

ArchiveProfile = Literal["full", "core"]

# Exact fields retained on ``extraction`` by the portable CC0 Core Paper Schema
# (``CoreExtractionExport`` in ``docs/schema/bibr-export-v13-core.schema.json``).
CORE_EXTRACTION_KEYS: tuple[str, ...] = (
    "producer",
    "converter",
    "completed_at",
    "fields",
    "validation",
    "warnings",
)

# Root keys excluded from ``content_sha256`` so semantic content identity is
# invariant across filenames, batch IDs, timestamps, timings, model provenance,
# external registry lookups and future unused nullable columns.
_CONTENT_HASH_EXCLUDED_ROOT_KEYS = frozenset(
    {
        "paper_id",
        "schema_version",
        "source",
        "extraction",
        "metadata_match",
        "affiliation_match",
        "funding_match",
        "bib_match",
    }
)

# Frozen inline markup patterns — ONLY the four documented v13 tags and three
# XML/HTML entities. Single-pass entity replacement guarantees ``&amp;lt;``
# decodes to ``&lt;`` rather than ``<``.
_INLINE_TAG_RE = re.compile(r"</?(?:i|b|sub|sup)>")
_INLINE_ENTITY_RE = re.compile(r"&(lt|gt|amp);")
_INLINE_ENTITY_MAP = {"lt": "<", "gt": ">", "amp": "&"}

_DATA_URI_RE = re.compile(r"^data:([a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,(.+)$", re.DOTALL)

_MEDIA_TYPE_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/tiff": ".tif",
    "image/bmp": ".bmp",
    "image/svg+xml": ".svg",
    "image/wmf": ".wmf",
    "image/emf": ".emf",
}

# Tables eligible for columnar transposition (root keys).
_ROOT_TABLE_KEYS: tuple[str, ...] = (
    "author",
    "affiliation",
    "funding",
    "section",
    "text",
    "bib",
    "bib_author",
    "xref",
    "url",
    "figure",
    "table",
    "footnote",
    "equation",
    "stat",
    "supplement",
    "subject",
    "contributor",
    "review",
    "review_text",
    "metadata_match",
    "affiliation_match",
    "funding_match",
    "bib_match",
)

# Nested list-of-dict paths under ``extraction`` that benefit from columnar layout.
_EXTRACTION_TABLE_PATHS: tuple[tuple[str, ...], ...] = (
    ("pages",),
    ("float_parts",),
    ("text_regions",),
    ("regions",),
    ("warnings",),
    ("validation", "issues"),
    ("diagnostics", "section_classification"),
    ("diagnostics", "xref_tier"),
    ("diagnostics", "consolidation"),
    ("diagnostics", "verification"),
    ("settings", "models"),
)

# Columnar marker keys used inside encoded payloads. If an original export ever
# contains a dict with these keys at a root/table position, the codec detects
# the collision and falls back cleanly.
_COL_MARKER = "$c"
_VER_KEY = "$v"
_RAW_KEY = "$raw"
_BLOBS_KEY = "$b"
_META_DERIV_KEY = "$m"
_TABLES_KEY = "$t"
_EXT_TABLES_KEY = "$et"


def canonical_json_bytes(value: object) -> bytes:
    """Frozen canonical UTF-8 JSON bytes (sorted keys, compact, finite numbers)."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _compact_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_export_sha256(payload: Mapping[str, Any]) -> str:
    """SHA-256 of the exact canonical JSON export (matches ``chew``'s ``core_sha256``)."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _normalize_for_content_hash(value: Any) -> Any:
    """Strip ``None`` entries and empty lists inside dicts for forward-stable hashing."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if v is None or v == []:
                continue
            out[k] = _normalize_for_content_hash(v)
        return out
    if isinstance(value, list):
        return [_normalize_for_content_hash(item) for item in value]
    return value


def compute_content_sha256(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 of the paper's extracted semantic content.

    Covers ``metadata``, all content tables, and any unknown 13.x content
    extensions while excluding run/file/registry identity (``paper_id``,
    ``schema_version``, ``source``, ``extraction``, ``*_match``) and raw
    ``figure[].image`` payloads. Empty lists and ``None`` values are stripped so
    future additive null columns do not churn the hash.
    """
    semantic: dict[str, Any] = {}
    for k, v in payload.items():
        if k in _CONTENT_HASH_EXCLUDED_ROOT_KEYS:
            continue
        if k == "figure" and isinstance(v, list):
            cleaned_figs = []
            for fig in v:
                if isinstance(fig, Mapping):
                    cleaned_figs.append({fk: fv for fk, fv in fig.items() if fk != "image"})
                else:
                    cleaned_figs.append(fig)
            semantic[k] = cleaned_figs
        else:
            semantic[k] = v
    normalized = _normalize_for_content_hash(semantic)
    return hashlib.sha256(CONTENT_HASH_DOMAIN + canonical_json_bytes(normalized)).hexdigest()


def strip_inline_markup(formatted: str) -> str:
    """Frozen inverse of v13 ``formatted`` inline markup (4 tags + 3 entities)."""
    stripped = _INLINE_TAG_RE.sub("", formatted)
    return _INLINE_ENTITY_RE.sub(lambda m: _INLINE_ENTITY_MAP[m.group(1)], stripped)


def _escape_html_cell(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_canonical_table_html(contents: list[list[str]], variant: int) -> str:
    """Frozen deterministic HTML table renderers for exact-match deduplication.

    - ``variant == 0``: ``<table><thead><tr><th>...</th></tr></thead><tbody>...</tbody></table>``
    - ``variant == 1``: ``<table><tr><th>...</th></tr><tr><td>...</td></tr>...</table>``
    - ``variant == 2``: ``<table><tr><td>...</td></tr>...</table>``
    """
    if not contents:
        return "<table></table>"
    if variant == 0:
        head = "<tr>" + "".join(f"<th>{_escape_html_cell(c)}</th>" for c in contents[0]) + "</tr>"
        body = "".join(
            "<tr>" + "".join(f"<td>{_escape_html_cell(c)}</td>" for c in row) + "</tr>"
            for row in contents[1:]
        )
        return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"
    if variant == 1:
        head = "<tr>" + "".join(f"<th>{_escape_html_cell(c)}</th>" for c in contents[0]) + "</tr>"
        body = "".join(
            "<tr>" + "".join(f"<td>{_escape_html_cell(c)}</td>" for c in row) + "</tr>"
            for row in contents[1:]
        )
        return f"<table>{head}{body}</table>"
    if variant == 2:
        body = "".join(
            "<tr>" + "".join(f"<td>{_escape_html_cell(c)}</td>" for c in row) + "</tr>"
            for row in contents
        )
        return f"<table>{body}</table>"
    raise ValueError(f"Unsupported canonical table HTML variant: {variant!r}")


def _match_canonical_table_html(html_str: Any, contents: Any) -> int | None:
    """Return variant code if *html_str* matches a canonical render of *contents* byte-for-byte."""
    if not isinstance(html_str, str) or not isinstance(contents, list) or not contents:
        return None
    if not all(isinstance(r, list) and all(isinstance(c, str) for c in r) for r in contents):
        return None
    for variant in (0, 1, 2):
        if render_canonical_table_html(contents, variant) == html_str:
            return variant
    return None


def _exact_eq(a: Any, b: Any) -> bool:
    """Strict JSON-type-preserving equality (``1 != 1.0 != True``; ``-0.0 != 0.0``)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return False
        if a == 0.0 and b == 0.0:
            return math.copysign(1.0, a) == math.copysign(1.0, b)
        return bool(a == b)
    if isinstance(a, list):
        return len(a) == len(b) and all(_exact_eq(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_exact_eq(a[k], b[k]) for k in a)
    return bool(a == b)


def _scalar_key(value: Any) -> tuple[type, Any] | None:
    """Hashable type-preserving key for JSON scalars, or None for containers/NaN."""
    if value is None or isinstance(value, (bool, int, str)):
        return (type(value), value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value == 0.0:
            return (float, math.copysign(1.0, value), 0.0)  # type: ignore[return-value]
        return (float, value)
    return None


def _encode_value_list(vals: list[Any]) -> list[Any]:
    """Encode a dense list of values into the smallest reversible column form."""
    n = len(vals)
    if n == 0:
        return ["v", []]
    first = vals[0]
    if all(_exact_eq(v, first) for v in vals[1:]):
        return ["c", first]
    if (
        n >= 2
        and all(type(v) is int for v in vals)
        and all(vals[i] == first + i for i in range(1, n))
    ):
        return ["seq", first]
    if n >= 4:
        keys = [_scalar_key(v) for v in vals]
        if all(k is not None for k in keys):
            counts = Counter(keys)
            mode_key, mode_count = counts.most_common(1)[0]
            if mode_count >= n * 0.75:
                first_mode_idx = keys.index(mode_key)
                default_val = vals[first_mode_idx]
                indices = [i for i, k in enumerate(keys) if k != mode_key]
                overrides = [vals[i] for i in indices]
                sparse = ["sp", default_val, indices, overrides]
                if len(_compact_json_bytes(sparse)) < len(_compact_json_bytes(["v", vals])):
                    return sparse
    return ["v", vals]


def _validate_indices(
    indices: Any,
    n: int,
    label: str,
    *,
    require_unique: bool = True,
) -> list[int]:
    """Strictly validate a 0-based JSON integer index array against ``0 <= idx < n``."""
    if not isinstance(indices, list):
        raise ValueError(f"Invalid {label}: expected a list of integer indices")
    if require_unique and len(indices) > n:
        raise ValueError(f"Invalid {label}: index count ({len(indices)}) exceeds row count ({n})")
    out: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if type(idx) is not int or idx < 0 or idx >= n:
            raise ValueError(f"Invalid {label}: index {idx!r} out of range 0..{n - 1}")
        if require_unique:
            if idx in seen:
                raise ValueError(f"Duplicate index {idx} in {label}")
            seen.add(idx)
        out.append(idx)
    return out


class _Budget:
    """What one paper may still decode to."""

    def __init__(self, max_cells: int) -> None:
        self._max_cells = self._cells = max_cells
        self._chars = _MAX_REPEATED_CHARS

    def take_cells(self, count: int) -> None:
        self._cells -= count
        if self._cells < 0:
            raise ValueError(f"Archive paper exceeds decoded cell budget ({self._max_cells})")

    def take_text(self, chars: int) -> None:
        self._chars -= chars
        if self._chars < 0:
            raise ValueError(f"Archive paper repeats more than {_MAX_REPEATED_CHARS} characters")

    def take_repeated(self, value: Any, count: int) -> None:
        """Count *value* for *count* rows, before anything of that size exists."""
        if isinstance(value, str):
            self.take_text(len(value) * count)
        elif isinstance(value, (dict, list)):
            self.take_text(len(_compact_json_bytes(value)) * count)


def _decode_value_list(spec: Any, n: int, budget: _Budget) -> list[Any]:
    if not isinstance(spec, list) or len(spec) < 2:
        raise ValueError("Malformed column encoding specification")
    tag = spec[0]
    if tag == "v":
        vals = spec[1]
        if not isinstance(vals, list) or len(vals) != n:
            raise ValueError(f"Column length mismatch: expected {n}, got {type(vals).__name__}")
        return list(vals)
    if tag == "c":
        val = spec[1]
        budget.take_repeated(val, n)
        if isinstance(val, (dict, list)):
            return [copy.deepcopy(val) for _ in range(n)]
        return [val] * n
    if tag == "seq":
        start = spec[1]
        if type(start) is not int:
            raise ValueError(f"Invalid seq start: {start!r}")
        return list(range(start, start + n))
    if tag == "sp":
        if len(spec) < 4:
            raise ValueError("Malformed sparse column encoding")
        default_val, raw_indices, overrides = spec[1], spec[2], spec[3]
        indices = _validate_indices(raw_indices, n, "sparse column indices", require_unique=True)
        if not isinstance(overrides, list) or len(indices) != len(overrides):
            raise ValueError("Sparse column index/value length mismatch")
        budget.take_repeated(default_val, n)
        if isinstance(default_val, (dict, list)):
            out = [copy.deepcopy(default_val) for _ in range(n)]
        else:
            out = [default_val] * n
        for idx, ov in zip(indices, overrides, strict=True):
            out[idx] = ov
        return out
    raise ValueError(f"Unknown column encoding tag: {tag!r}")


def _encode_column(rows: list[dict[str, Any]], key: str) -> list[Any]:
    """Encode one column across *rows*, preserving absent keys distinctly from ``null``."""
    present_idx = [i for i, row in enumerate(rows) if key in row]
    if len(present_idx) == len(rows):
        return _encode_value_list([row[key] for row in rows])
    present_vals = [rows[i][key] for i in present_idx]
    return ["opt", present_idx, _encode_value_list(present_vals)]


def _try_derive_column(
    rows: list[dict[str, Any]],
    table_name: str,
    col_name: str,
    text_by_id: Mapping[int, str],
) -> list[Any] | None:
    """Attempt a verified lossless derivation for *(table_name, col_name)*."""
    n = len(rows)
    if not all(col_name in r for r in rows):
        return None

    # 1. text[].text derived from text[].formatted
    if table_name == "text" and col_name == "text" and all("formatted" in r for r in rows):
        matched: list[int] = []
        remaining: list[Any] = []
        for i, row in enumerate(rows):
            fmt = row["formatted"]
            txt = row["text"]
            if type(fmt) is str and type(txt) is str and strip_inline_markup(fmt) == txt:
                matched.append(i)
            else:
                remaining.append(txt)
        if matched:
            idx_enc: Any = True if len(matched) == n else matched
            return ["dfmt", "formatted", idx_enc, remaining]
        return None

    # 2. figure/table/supplement.caption derived from text[text_id]
    if (
        table_name in ("figure", "table", "supplement")
        and col_name == "caption"
        and all("text_id" in r for r in rows)
    ):
        matched = []
        remaining = []
        for i, row in enumerate(rows):
            tid = row["text_id"]
            cap = row["caption"]
            if (
                type(tid) is int
                and tid in text_by_id
                and type(cap) is str
                and text_by_id[tid] == cap
            ):
                matched.append(i)
            else:
                remaining.append(cap)
        if matched:
            idx_enc = True if len(matched) == n else matched
            return ["dref", "text_id", idx_enc, remaining]
        return None

    # 3. xref.contents / stat.verbatim / url.link_text derived from text[text_id][start:end]
    if (
        (table_name == "xref" and col_name == "contents")
        or (table_name == "stat" and col_name == "verbatim")
        or (table_name == "url" and col_name == "link_text")
    ) and all("text_id" in r and "start" in r and "end" in r for r in rows):
        matched = []
        remaining = []
        for i, row in enumerate(rows):
            tid, start, end = row["text_id"], row["start"], row["end"]
            val = row[col_name]
            if (
                type(tid) is int
                and tid in text_by_id
                and type(start) is int
                and type(end) is int
                and 0 <= start <= end <= len(text_by_id[tid])
                and type(val) is str
                and text_by_id[tid][start:end] == val
            ):
                matched.append(i)
            else:
                remaining.append(val)
        if matched:
            idx_enc = True if len(matched) == n else matched
            return ["dslice", "text_id", "start", "end", idx_enc, remaining]
        return None

    # 4. table.html derived from canonical render of table.contents
    if table_name == "table" and col_name == "html" and all("contents" in r for r in rows):
        matched = []
        variants: list[int] = []
        remaining = []
        for i, row in enumerate(rows):
            variant = _match_canonical_table_html(row["html"], row["contents"])
            if variant is not None:
                matched.append(i)
                variants.append(variant)
            else:
                remaining.append(row["html"])
        if matched:
            idx_enc = True if len(matched) == n else matched
            return ["dhtml", "contents", idx_enc, _encode_value_list(variants), remaining]
        return None

    return None


def _encode_table(
    rows: list[Any],
    table_name: str,
    text_by_id: Mapping[int, str],
) -> dict[str, Any] | None:
    """Try columnar + derived encoding of *rows*; return ``None`` if row-oriented is smaller."""
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None

    # Union of keys in first-seen order.
    keys: list[str] = []
    seen_keys: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen_keys:
                seen_keys.add(k)
                keys.append(k)

    # Guard against heterogeneous row key ordering only if we care about exact
    # canonical equality (canonical JSON sorts keys, so key order is irrelevant).
    encoded_cols: dict[str, list[Any]] = {}
    for k in keys:
        base_col = _encode_column(rows, k)
        derived = _try_derive_column(rows, table_name, k, text_by_id)
        if derived is not None and len(_compact_json_bytes(derived)) < len(
            _compact_json_bytes(base_col)
        ):
            encoded_cols[k] = derived
        else:
            encoded_cols[k] = base_col

    candidate = {_COL_MARKER: 1, "n": len(rows), "k": keys, "d": encoded_cols}
    if len(_compact_json_bytes(candidate)) < len(_compact_json_bytes(rows)):
        return candidate
    return None


def _decode_table(
    spec: Any,
    text_by_id: Mapping[int, str],
    budget: _Budget,
) -> list[dict[str, Any]]:
    """Decode a columnar table back into a list of dicts with strict bounds."""
    if not isinstance(spec, Mapping):
        raise ValueError("Malformed columnar table specification")
    marker = spec.get(_COL_MARKER)
    if type(marker) is not int or marker != 1:
        raise ValueError(f"Invalid columnar marker: {marker!r}")
    n = spec.get("n")
    if type(n) is not int or n < 0 or n > _MAX_TABLE_ROWS:
        raise ValueError(f"Invalid columnar row count: {n!r}")
    raw_keys = spec.get("k")
    if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
        raise ValueError("Invalid columnar key list")
    if len(set(raw_keys)) != len(raw_keys):
        raise ValueError("Duplicate column key in columnar table")
    keys: list[str] = raw_keys
    cols = spec.get("d")
    if not isinstance(cols, Mapping):
        raise ValueError("Invalid columnar data object")

    cells = n * max(1, len(keys))
    if cells > _MAX_TABLE_CELLS:
        raise ValueError(f"Columnar table exceeds decoded cell limit ({_MAX_TABLE_CELLS})")
    budget.take_cells(cells)

    if n == 0:
        return []
    if not keys:
        return [{} for _ in range(n)]

    # Pass 1: decode non-derived columns first so derived columns can reference them.
    decoded_cols: dict[str, list[Any]] = {}
    present_masks: dict[str, set[int]] = {}
    deferred: list[tuple[str, list[Any]]] = []

    for k in keys:
        if k not in cols:
            raise ValueError(f"Columnar table is missing column {k!r}")
        col_spec = cols[k]
        if not isinstance(col_spec, list) or not col_spec:
            raise ValueError(f"Malformed column spec for {k!r}")
        tag = col_spec[0]
        if tag in ("dfmt", "dref", "dslice", "dhtml"):
            deferred.append((k, col_spec))
        elif tag == "opt":
            if len(col_spec) < 3:
                raise ValueError(f"Malformed opt column {k!r}")
            p_idx = _validate_indices(col_spec[1], n, f"opt indices for {k}", require_unique=True)
            p_vals = _decode_value_list(col_spec[2], len(p_idx), budget)
            col_arr = [None] * n
            for idx, val in zip(p_idx, p_vals, strict=True):
                col_arr[idx] = val
            decoded_cols[k] = col_arr
            present_masks[k] = set(p_idx)
        else:
            decoded_cols[k] = _decode_value_list(col_spec, n, budget)

    # Pass 2: resolve derived columns.
    for k, col_spec in deferred:
        tag = col_spec[0]
        if tag == "dfmt":
            if len(col_spec) < 4:
                raise ValueError(f"Malformed dfmt column {k!r}")
            src_col, idx_enc, remaining = col_spec[1], col_spec[2], col_spec[3]
            if not isinstance(src_col, str) or src_col not in decoded_cols:
                raise ValueError(f"Missing dfmt source column {src_col!r}")
            src_vals = decoded_cols[src_col]
            matched_set = (
                set(range(n))
                if idx_enc is True
                else set(_validate_indices(idx_enc, n, "dfmt indices", require_unique=True))
            )
            if not isinstance(remaining, list) or len(remaining) != n - len(matched_set):
                raise ValueError("dfmt remaining value count mismatch")
            rem_it = iter(remaining)
            out_col: list[Any] = []
            for i in range(n):
                if i in matched_set:
                    sv = src_vals[i]
                    if type(sv) is not str:
                        raise ValueError("dfmt source value must be a string")
                    budget.take_text(len(sv))
                    out_col.append(strip_inline_markup(sv))
                else:
                    out_col.append(next(rem_it))
            decoded_cols[k] = out_col
        elif tag == "dref":
            if len(col_spec) < 4:
                raise ValueError(f"Malformed dref column {k!r}")
            id_col, idx_enc, remaining = col_spec[1], col_spec[2], col_spec[3]
            if not isinstance(id_col, str) or id_col not in decoded_cols:
                raise ValueError(f"Missing dref id column {id_col!r}")
            id_vals = decoded_cols[id_col]
            matched_set = (
                set(range(n))
                if idx_enc is True
                else set(_validate_indices(idx_enc, n, "dref indices", require_unique=True))
            )
            if not isinstance(remaining, list) or len(remaining) != n - len(matched_set):
                raise ValueError("dref remaining value count mismatch")
            rem_it = iter(remaining)
            out_col = []
            for i in range(n):
                if i in matched_set:
                    tid = id_vals[i]
                    if type(tid) is not int or tid not in text_by_id:
                        raise ValueError(f"dref references missing text_id {tid!r}")
                    budget.take_text(len(text_by_id[tid]))
                    out_col.append(text_by_id[tid])
                else:
                    out_col.append(next(rem_it))
            decoded_cols[k] = out_col
        elif tag == "dslice":
            if len(col_spec) < 6:
                raise ValueError(f"Malformed dslice column {k!r}")
            id_col, start_col, end_col, idx_enc, remaining = (
                col_spec[1],
                col_spec[2],
                col_spec[3],
                col_spec[4],
                col_spec[5],
            )
            if not (
                isinstance(id_col, str)
                and isinstance(start_col, str)
                and isinstance(end_col, str)
                and id_col in decoded_cols
                and start_col in decoded_cols
                and end_col in decoded_cols
            ):
                raise ValueError("Missing dslice source column")
            id_vals = decoded_cols[id_col]
            starts = decoded_cols[start_col]
            ends = decoded_cols[end_col]
            matched_set = (
                set(range(n))
                if idx_enc is True
                else set(_validate_indices(idx_enc, n, "dslice indices", require_unique=True))
            )
            if not isinstance(remaining, list) or len(remaining) != n - len(matched_set):
                raise ValueError("dslice remaining value count mismatch")
            rem_it = iter(remaining)
            out_col = []
            for i in range(n):
                if i in matched_set:
                    tid = id_vals[i]
                    st, en = starts[i], ends[i]
                    if type(tid) is not int or tid not in text_by_id:
                        raise ValueError(f"dslice references missing text_id {tid!r}")
                    txt = text_by_id[tid]
                    if (
                        type(st) is not int
                        or type(en) is not int
                        or not (0 <= st <= en <= len(txt))
                    ):
                        raise ValueError(f"Invalid dslice bounds ({st!r}, {en!r})")
                    budget.take_text(en - st)
                    out_col.append(txt[st:en])
                else:
                    out_col.append(next(rem_it))
            decoded_cols[k] = out_col
        elif tag == "dhtml":
            if len(col_spec) < 5:
                raise ValueError(f"Malformed dhtml column {k!r}")
            contents_col, idx_enc, var_spec, remaining = (
                col_spec[1],
                col_spec[2],
                col_spec[3],
                col_spec[4],
            )
            if not isinstance(contents_col, str) or contents_col not in decoded_cols:
                raise ValueError(f"Missing dhtml contents column {contents_col!r}")
            contents_vals = decoded_cols[contents_col]
            matched_list = (
                list(range(n))
                if idx_enc is True
                else _validate_indices(idx_enc, n, "dhtml indices", require_unique=True)
            )
            variants = _decode_value_list(var_spec, len(matched_list), budget)
            if not isinstance(remaining, list) or len(remaining) != n - len(matched_list):
                raise ValueError("dhtml remaining value count mismatch")
            var_by_idx: dict[int, int] = {}
            for idx, v in zip(matched_list, variants, strict=True):
                if type(v) is not int or v not in (0, 1, 2):
                    raise ValueError(f"Invalid dhtml variant: {v!r}")
                var_by_idx[idx] = v
            rem_it = iter(remaining)
            out_col = []
            for i in range(n):
                if i in var_by_idx:
                    html = render_canonical_table_html(contents_vals[i], var_by_idx[i])
                    budget.take_text(len(html))
                    out_col.append(html)
                else:
                    out_col.append(next(rem_it))
            decoded_cols[k] = out_col
        else:
            raise ValueError(f"Unknown derived column tag: {tag!r}")

    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {}
        for k in keys:
            mask = present_masks.get(k)
            if mask is not None and i not in mask:
                continue
            row[k] = decoded_cols[k][i]
        rows.append(row)
    return rows


def _build_unambiguous_text_map(text_rows: Any) -> dict[int, str]:
    """Map unambiguous integer ``text_id`` -> plain ``text`` string."""
    if not isinstance(text_rows, list):
        return {}
    mapping: dict[int, str] = {}
    duplicates: set[int] = set()
    for row in text_rows:
        if not isinstance(row, Mapping):
            continue
        tid = row.get("text_id")
        txt = row.get("text")
        if type(tid) is int and type(txt) is str:
            if tid in mapping or tid in duplicates:
                mapping.pop(tid, None)
                duplicates.add(tid)
            else:
                mapping[tid] = txt
    return mapping


def _extract_reversible_figure_blobs(
    figures: Any,
    blobs: dict[str, bytes],
) -> tuple[list[Any], list[list[Any]]]:
    """Move strictly reversible base64 data-URI images into content-addressed *blobs*.

    Returns ``(updated_figures, blob_refs)`` where each entry of ``blob_refs`` is
    ``[row_index, blob_name, media_type]``. Non-canonical or undecodable URIs
    stay untouched in ``figure[].image``.
    """
    if not isinstance(figures, list):
        return figures, []
    updated: list[Any] = []
    refs: list[list[Any]] = []
    for idx, row in enumerate(figures):
        if not isinstance(row, dict):
            updated.append(row)
            continue
        uri = row.get("image")
        if type(uri) is str:
            match = _DATA_URI_RE.match(uri)
            if match:
                media_type, b64_part = match.group(1), match.group(2)
                try:
                    raw = base64.b64decode(b64_part, validate=True)
                except (binascii.Error, ValueError):
                    raw = None
                if raw is not None:
                    reencoded = base64.b64encode(raw).decode("ascii")
                    if f"data:{media_type};base64,{reencoded}" == uri:
                        digest = hashlib.sha256(raw).hexdigest()
                        ext = _MEDIA_TYPE_EXT.get(media_type.lower(), ".bin")
                        blob_name = f"figures/{digest}{ext}"
                        blobs.setdefault(blob_name, raw)
                        refs.append([idx, blob_name, media_type])
                        cloned = dict(row)
                        cloned["image"] = None
                        updated.append(cloned)
                        continue
        updated.append(row)
    return updated, refs


def _get_nested(root: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = root
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _set_nested(root: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node: Any = root
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value


def project_paper(
    payload: Mapping[str, Any],
    *,
    profile: ArchiveProfile = "full",
    drop_table_html: bool = False,
) -> dict[str, Any]:
    """Return a copy of *payload* projected to *profile* and explicit derivative options.

    - ``profile="full"`` keeps the entire export untouched (100% lossless).
    - ``profile="core"`` strips bibr-internal ``extraction`` receipts, settings,
      timings, diagnostics, regions and traces, retaining only the portable CC0
      ``CoreExtractionExport`` keys (``producer``, ``converter``, ``completed_at``,
      ``fields``, ``validation``, ``warnings``).
    - ``drop_table_html=True`` explicitly sets ``table[].html = None`` (lossy;
      recorded in archive manifest).
    """
    if profile not in ("full", "core"):
        raise ValueError(f"Unsupported archive profile {profile!r}; choose 'full' or 'core'")
    if profile == "full" and not drop_table_html:
        return dict(payload)

    projected = copy.deepcopy(dict(payload))
    if profile == "core":
        extraction = projected.get("extraction")
        if isinstance(extraction, dict):
            projected["extraction"] = {
                k: extraction[k] for k in CORE_EXTRACTION_KEYS if k in extraction
            }
    if drop_table_html and isinstance(projected.get("table"), list):
        for row in projected["table"]:
            if isinstance(row, dict) and "html" in row:
                row["html"] = None
    return projected


def encode_paper(
    payload: Mapping[str, Any],
    blobs: dict[str, bytes] | None = None,
    *,
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    """Encode one bibr export dict into its reversible Codec v1 representation.

    Binary figure images with strictly canonical base64 data URIs are moved
    into *blobs* (mapping ``"figures/<sha256>.<ext>" -> raw_bytes``) when
    *blobs* is supplied.

    When *verify_roundtrip* is True (default), decodes the encoded record and
    verifies exact ``canonical_json_bytes`` equality; on any discrepancy, falls
    back cleanly to literal ``{"$v": 1, "$raw": dict(payload)}``.
    """
    # Avoid colliding with reserved wrapper keys on exotic future exports.
    if any(
        k in payload
        for k in (_VER_KEY, _RAW_KEY, _BLOBS_KEY, _META_DERIV_KEY, _TABLES_KEY, _EXT_TABLES_KEY)
    ):
        return {_VER_KEY: CODEC_VERSION, _RAW_KEY: dict(payload)}

    staged_blobs: dict[str, bytes] = {}
    doc = copy.deepcopy(dict(payload))

    # 1. Extract reversible binary figure images first.
    blob_refs: list[list[Any]] = []
    if blobs is not None and isinstance(doc.get("figure"), list):
        doc["figure"], blob_refs = _extract_reversible_figure_blobs(doc["figure"], staged_blobs)

    # 2. Build unambiguous text_id -> text lookup BEFORE encoding text[].
    text_by_id = _build_unambiguous_text_map(doc.get("text"))

    # 3. Verified metadata scalar derivations.
    meta_derivs: list[str] = []
    metadata = doc.get("metadata")
    if isinstance(metadata, dict):
        for plain_key, fmt_key in (
            ("title", "title_formatted"),
            ("abstract", "abstract_formatted"),
        ):
            plain_val = metadata.get(plain_key)
            fmt_val = metadata.get(fmt_key)
            if (
                plain_key in metadata
                and type(plain_val) is str
                and type(fmt_val) is str
                and strip_inline_markup(fmt_val) == plain_val
            ):
                del metadata[plain_key]
                meta_derivs.append(f"{plain_key}:fmt")

        # If abstract was not derived from abstract_formatted, check exact join of abstract text rows.
        if "abstract" in metadata and type(metadata["abstract"]) is str:
            text_rows = doc.get("text")
            if isinstance(text_rows, list):
                abs_parts = [
                    r["text"]
                    for r in text_rows
                    if isinstance(r, Mapping)
                    and r.get("kind") == "abstract"
                    and type(r.get("text")) is str
                ]
                if abs_parts and " ".join(abs_parts) == metadata["abstract"]:
                    del metadata["abstract"]
                    meta_derivs.append("abstract:join")

    # 4. Columnar + derived encoding of root tables.
    encoded_root_tables: list[str] = []
    for tname in _ROOT_TABLE_KEYS:
        rows = doc.get(tname)
        if isinstance(rows, list):
            col_enc = _encode_table(rows, tname, text_by_id)
            if col_enc is not None:
                doc[tname] = col_enc
                encoded_root_tables.append(tname)

    # 5. Columnar encoding of nested extraction list tables.
    encoded_ext_tables: list[list[str]] = []
    extraction = doc.get("extraction")
    if isinstance(extraction, dict):
        for path in _EXTRACTION_TABLE_PATHS:
            rows = _get_nested(extraction, path)
            if isinstance(rows, list):
                col_enc = _encode_table(rows, ".".join(path), text_by_id)
                if col_enc is not None:
                    _set_nested(extraction, path, col_enc)
                    encoded_ext_tables.append(list(path))

    record: dict[str, Any] = {_VER_KEY: CODEC_VERSION, "p": doc}
    if encoded_root_tables:
        record[_TABLES_KEY] = encoded_root_tables
    if encoded_ext_tables:
        record[_EXT_TABLES_KEY] = encoded_ext_tables
    if meta_derivs:
        record[_META_DERIV_KEY] = meta_derivs
    if blob_refs:
        record[_BLOBS_KEY] = blob_refs

    if verify_roundtrip:
        try:
            decoded = decode_paper(record, blobs=staged_blobs)
            if canonical_json_bytes(decoded) != canonical_json_bytes(payload):
                logger.warning(
                    "Archive codec round-trip mismatch for %r; falling back to literal storage",
                    payload.get("paper_id"),
                )
                return {_VER_KEY: CODEC_VERSION, _RAW_KEY: dict(payload)}
        except Exception:  # noqa: BLE001 - guarantee lossless fallback
            logger.warning(
                "Archive codec verification raised for %r; falling back to literal storage",
                payload.get("paper_id"),
                exc_info=True,
            )
            return {_VER_KEY: CODEC_VERSION, _RAW_KEY: dict(payload)}

    if blobs is not None and staged_blobs:
        blobs.update(staged_blobs)
    return record


def decode_paper(
    record: Mapping[str, Any],
    blobs: Mapping[str, bytes] | None = None,
    *,
    max_cells: int = _MAX_TABLE_CELLS,
) -> dict[str, Any]:
    """Decode one Codec v1 archive record back into the exact bibr export dict."""
    version = record.get(_VER_KEY)
    if type(version) is not int or version != CODEC_VERSION:
        raise ValueError(f"Unsupported archive codec version: {version!r}")

    if _RAW_KEY in record:
        raw = record[_RAW_KEY]
        if not isinstance(raw, dict):
            raise ValueError("Archive raw payload must be a JSON object")
        return copy.deepcopy(raw)

    raw_doc = record.get("p")
    if not isinstance(raw_doc, dict):
        raise ValueError("Archive payload 'p' must be a JSON object")
    doc = copy.deepcopy(raw_doc)

    raw_root_tables = record.get(_TABLES_KEY)
    raw_ext_tables = record.get(_EXT_TABLES_KEY)
    raw_meta_derivs = record.get(_META_DERIV_KEY)
    raw_blob_refs = record.get(_BLOBS_KEY)

    encoded_root_tables: list[str] = list(raw_root_tables or ())
    if not all(isinstance(t, str) and t for t in encoded_root_tables):
        raise ValueError("Invalid $t table list")
    encoded_ext_tables: list[list[str]] = list(raw_ext_tables or ())
    meta_derivs: list[str] = list(raw_meta_derivs or ())
    blob_refs: list[Any] = list(raw_blob_refs or ())

    budget = _Budget(max_cells)

    # 1. Decode ``text`` first so cross-table derivations (dref, dslice) can reference it.
    if "text" in encoded_root_tables:
        doc["text"] = _decode_table(doc.get("text"), {}, budget)
    text_by_id = _build_unambiguous_text_map(doc.get("text"))

    # 2. Decode remaining root tables.
    for tname in encoded_root_tables:
        if tname == "text":
            continue
        doc[tname] = _decode_table(doc.get(tname), text_by_id, budget)

    # 3. Decode nested extraction tables.
    extraction = doc.get("extraction")
    if isinstance(extraction, dict):
        for path_list in encoded_ext_tables:
            if (
                not isinstance(path_list, list)
                or not path_list
                or not all(isinstance(p, str) and p for p in path_list)
            ):
                raise ValueError("Malformed $et path entry")
            path = tuple(path_list)
            spec = _get_nested(extraction, path)
            _set_nested(extraction, path, _decode_table(spec, text_by_id, budget))

    # 4. Restore derived metadata scalars.
    metadata = doc.get("metadata")
    if isinstance(metadata, dict):
        for rule in meta_derivs:
            if rule == "title:fmt":
                tf = metadata.get("title_formatted")
                if type(tf) is not str:
                    raise ValueError("title:fmt requires string title_formatted")
                metadata["title"] = strip_inline_markup(tf)
            elif rule == "abstract:fmt":
                af = metadata.get("abstract_formatted")
                if type(af) is not str:
                    raise ValueError("abstract:fmt requires string abstract_formatted")
                metadata["abstract"] = strip_inline_markup(af)
            elif rule == "abstract:join":
                text_rows = doc.get("text") or []
                metadata["abstract"] = " ".join(
                    r["text"]
                    for r in text_rows
                    if isinstance(r, Mapping)
                    and r.get("kind") == "abstract"
                    and type(r.get("text")) is str
                )
            else:
                raise ValueError(f"Unknown metadata derivation rule: {rule!r}")

    # 5. Restore binary figure blobs back to exact data URIs.
    if blob_refs:
        if blobs is None:
            raise ValueError("Archive record references figure blobs, but no blob store was given")
        figures = doc.get("figure")
        if not isinstance(figures, list):
            raise ValueError("Archive record references figure blobs, but 'figure' is not a list")
        seen_fig_rows: set[int] = set()
        restored_bytes = 0
        for ref in blob_refs:
            if not isinstance(ref, list) or len(ref) != 3:
                raise ValueError("Malformed $b blob reference")
            row_idx, blob_name, media_type = ref
            if type(row_idx) is not int or not (0 <= row_idx < len(figures)):
                raise ValueError(f"Invalid $b figure row index: {row_idx!r}")
            if row_idx in seen_fig_rows:
                raise ValueError(f"Duplicate $b figure row index: {row_idx}")
            seen_fig_rows.add(row_idx)
            if not isinstance(blob_name, str) or not isinstance(media_type, str):
                raise ValueError("Malformed $b blob reference types")
            if not isinstance(figures[row_idx], dict):
                raise ValueError(f"Figure row {row_idx} is not a JSON object")
            if blob_name not in blobs:
                raise KeyError(f"Missing figure blob in archive: {blob_name!r}")
            raw_bytes = blobs[blob_name]
            est_b64 = ((len(raw_bytes) + 2) // 3) * 4 + len(media_type) + 16
            restored_bytes += est_b64
            if restored_bytes > _MAX_RESTORED_FIGURE_BYTES:
                raise ValueError(
                    f"Restored figure data URIs exceed limit ({_MAX_RESTORED_FIGURE_BYTES} bytes)"
                )
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            figures[row_idx]["image"] = f"data:{media_type};base64,{b64}"

    return doc

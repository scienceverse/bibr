"""Batch tokenisation for the ONNX text models with the ``tokenizers`` library.

The ONNX classifiers and the NER parser ship the exact ``tokenizer.json`` the
torch path loads through ``transformers.AutoTokenizer``; ``tokenizers`` is the
Rust library underneath that wrapper, so ids, masks and offsets are identical
without importing transformers (or torch).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bibr.utils.json_fast import dumps_bytes, loads_bytes
from bibr.utils.text import strip_lone_surrogates

# Bounded process-wide cache of parsed ``tokenizers.Tokenizer`` objects keyed by
# canonicalized content digest. All six mmBERT ONNX models in bibr (front
# tagger, section classifier, paper classifier, NER parser, reference text
# segmenter, statement tagger) share the same 256k-vocab BPE tokenizer (~170-250 MB
# in RAM and ~0.65 s to parse per copy). Canonicalizing JSON formatting, merges
# representation, legacy Metaspace aliases, and overlaying single-token
# additions (e.g. ``[SEP]`` id 256000 in the section classifier) lets all six
# models share one parsed Rust tokenizer (~1.3 GB RAM & ~3 s startup saved)
# with bit-identical token IDs and character offsets.
_TOKENIZER_CACHE_MAX = 8
_TOKENIZER_CACHE_LOCK = threading.Lock()
# Single-flight locks keyed by canonical cache_key so concurrent classifier
# loads never parse two 200 MB Rust Tokenizer copies in parallel.
_PARSE_LOCKS: dict[str, threading.Lock] = {}
# (resolved_path_str, size, mtime_ns) -> _TokenizerSpec
_PATH_SPEC_CACHE: dict[tuple[str, int, int], _TokenizerSpec] = {}
# canonical_key -> (Tokenizer, threading.Lock)
_PARSED_TOKENIZER_CACHE: OrderedDict[str, tuple[Any, threading.Lock]] = OrderedDict()
_SPEC_CACHE_VERSION = "tokspec-v1"

# Normalizes legacy ``tokenizers`` Metaspace config to the current equivalent.
_LEGACY_METASPACE = {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True}
_MODERN_METASPACE = {
    "type": "Metaspace",
    "replacement": "\u2581",
    "prepend_scheme": "always",
    "split": True,
}
# Legacy front-tagger export marks ``<mask>`` (id=4) with lstrip=False/special=False
# whereas the newer mmBERT exports mark it lstrip=True/special=True.
_FRONT_LEGACY_MASK = {
    "id": 4,
    "content": "<mask>",
    "single_word": False,
    "lstrip": False,
    "rstrip": False,
    "normalized": False,
    "special": False,
}
_CANON_MASK = {
    "id": 4,
    "content": "<mask>",
    "single_word": False,
    "lstrip": True,
    "rstrip": False,
    "normalized": False,
    "special": True,
}


@dataclass(frozen=True)
class _TokenizerSpec:
    """Canonical cache key plus optional exact overlay metadata for a ``tokenizer.json``."""

    cache_key: str
    overlay_tokens: tuple[tuple[str, int], ...] = ()
    extra_vocab_count: int = 0
    bos_id: int | None = None
    eos_id: int | None = None
    needs_canonical_base_json: bool = False


@dataclass(frozen=True)
class _OverlayEncoding:
    """Lightweight ``tokenizers.Encoding``-compatible result produced by ``_AddedTokensOverlay``."""

    ids: list[int]
    attention_mask: list[int]
    offsets: list[tuple[int, int]]


def _normalize_padding_cfg(cfg: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if cfg is None:
        return None
    return (
        cfg.get("direction", "right"),
        cfg.get("pad_id", 0),
        cfg.get("pad_type_id", 0),
        cfg.get("pad_token", "[PAD]"),
        cfg.get("length"),
        cfg.get("pad_to_multiple_of"),
    )


def _normalize_truncation_cfg(cfg: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if cfg is None:
        return None
    return (
        cfg.get("max_length"),
        cfg.get("stride", 0),
        cfg.get("strategy", "longest_first"),
        cfg.get("direction", "right"),
    )


class _SharedTokenizer:
    """Thread-safe per-model view over a shared Rust ``tokenizers.Tokenizer``.

    Each model keeps its own padding and truncation settings (for example, the
    v2 paper classifier truncates at 512 while the NER parser truncates at 256,
    and the front-matter tagger disables both). The underlying Rust tokenizer is
    reconciled under its lock only when settings actually differ between calls.
    """

    __slots__ = ("_base", "_lock", "_padding", "_truncation")

    def __init__(self, base: Any, lock: threading.Lock) -> None:
        self._base = base
        self._lock = lock
        self._padding: dict[str, Any] | None = None
        self._truncation: dict[str, Any] | None = None

    @property
    def truncation(self) -> dict[str, Any] | None:
        return dict(self._truncation) if self._truncation is not None else None

    @property
    def padding(self) -> dict[str, Any] | None:
        return dict(self._padding) if self._padding is not None else None

    def enable_padding(self, **kwargs: Any) -> None:
        self._padding = dict(kwargs)

    def no_padding(self) -> None:
        self._padding = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        self._truncation = {"max_length": int(max_length), **kwargs}

    def no_truncation(self) -> None:
        self._truncation = None

    def _apply_config_locked(
        self,
        *,
        padding: dict[str, Any] | None = None,
        truncation: dict[str, Any] | None = None,
        use_overrides: bool = False,
    ) -> None:
        want_pad = padding if use_overrides else self._padding
        want_trunc = truncation if use_overrides else self._truncation

        if want_pad is None:
            if self._base.padding is not None:
                self._base.no_padding()
        else:
            cur_pad = self._base.padding
            if _normalize_padding_cfg(cur_pad) != _normalize_padding_cfg(want_pad):
                self._base.enable_padding(**want_pad)

        if want_trunc is None:
            if self._base.truncation is not None:
                self._base.no_truncation()
        else:
            cur_trunc = self._base.truncation
            if _normalize_truncation_cfg(cur_trunc) != _normalize_truncation_cfg(want_trunc):
                self._base.enable_truncation(**want_trunc)

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        enc_cfg = getattr(self._base, "encode_configured", None)
        if enc_cfg is not None:
            return enc_cfg(
                *args,
                **kwargs,
                padding=self._padding,
                truncation=self._truncation,
            )
        with self._lock:
            self._apply_config_locked()
            return self._base.encode(*args, **kwargs)

    def encode_batch(self, *args: Any, **kwargs: Any) -> Any:
        enc_cfg = getattr(self._base, "encode_batch_configured", None)
        if enc_cfg is not None:
            return enc_cfg(
                *args,
                **kwargs,
                padding=self._padding,
                truncation=self._truncation,
            )
        with self._lock:
            self._apply_config_locked()
            return self._base.encode_batch(*args, **kwargs)

    def encode_batch_with_max_length(
        self,
        inputs: list[Any],
        *,
        max_length: int | None,
        add_special_tokens: bool = True,
    ) -> Any:
        """Thread-safe ``encode_batch`` with a call-scoped ``max_length`` override."""
        if max_length is None:
            return self.encode_batch(inputs, add_special_tokens=add_special_tokens)
        trunc = dict(self._truncation) if self._truncation is not None else {}
        trunc["max_length"] = int(max_length)
        enc_cfg = getattr(self._base, "encode_batch_configured", None)
        if enc_cfg is not None:
            return enc_cfg(
                inputs,
                add_special_tokens=add_special_tokens,
                padding=self._padding,
                truncation=trunc,
            )
        with self._lock:
            self._apply_config_locked(padding=self._padding, truncation=trunc, use_overrides=True)
            return self._base.encode_batch(inputs, add_special_tokens=add_special_tokens)

    _FORBIDDEN_MUTATORS = frozenset({"add_tokens", "add_special_tokens"})

    def __getattr__(self, name: str) -> Any:
        if name in self._FORBIDDEN_MUTATORS:
            raise TypeError(
                f"Cannot call {name}() on a shared tokenizer view; mutating the underlying "
                "Rust vocabulary would affect all models sharing this tokenizer."
            )
        return getattr(self._base, name)


class _AddedTokensOverlay(_SharedTokenizer):
    """Exact overlay over a shared base tokenizer for extra literal added tokens.

    Avoids parsing a second ~250 MB 256k-vocab Rust tokenizer when a model's
    ``tokenizer.json`` differs from the base tokenizer only by non-normalizing,
    non-stripping literal added tokens (e.g. ``[SEP]`` at id 256000 in the
    section classifier, or ``<mask>`` with ``lstrip=False`` in the front tagger).

    When an input contains none of the overlay tokens, encoding fast-paths
    straight to the underlying Rust ``Tokenizer``. When an input contains one or
    more overlay tokens, non-empty pieces between them are batch-encoded in one
    Rust call and stitched with exact ids, offsets, ``<bos>``/``<eos>``,
    truncation, and padding.
    """

    __slots__ = (
        "_bos_id",
        "_eos_id",
        "_extra_vocab_count",
        "_id_to_overlay",
        "_overlay_re",
        "_overlay_tokens",
    )

    def __init__(
        self,
        base: Any,
        lock: threading.Lock,
        *,
        overlay_tokens: dict[str, int],
        extra_vocab_count: int,
        bos_id: int | None,
        eos_id: int | None,
    ) -> None:
        super().__init__(base, lock)
        self._overlay_tokens = dict(overlay_tokens)
        self._id_to_overlay = {tid: tok for tok, tid in overlay_tokens.items()}
        self._extra_vocab_count = int(extra_vocab_count)
        self._bos_id = bos_id
        self._eos_id = eos_id
        ordered = sorted(overlay_tokens.keys(), key=len, reverse=True)
        self._overlay_re = re.compile("|".join(re.escape(tok) for tok in ordered))

    def token_to_id(self, token: str) -> int | None:
        hit = self._overlay_tokens.get(token)
        if hit is not None:
            return hit
        val = self._base.token_to_id(token)
        return int(val) if val is not None else None

    def id_to_token(self, token_id: int) -> str | None:
        hit = self._id_to_overlay.get(token_id)
        if hit is not None:
            return hit
        val = self._base.id_to_token(token_id)
        return str(val) if val is not None else None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        base_size = int(self._base.get_vocab_size(with_added_tokens=with_added_tokens))
        if with_added_tokens:
            return base_size + self._extra_vocab_count
        return base_size

    def _has_overlay(self, text: str) -> bool:
        return any(tok in text for tok in self._overlay_tokens)

    def _encode_strings_overlay(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool,
        truncation: dict[str, Any] | None,
        padding: dict[str, Any] | None,
    ) -> list[_OverlayEncoding]:
        # Split each text into literal overlay hits and base-tokenizer spans.
        plans: list[list[tuple[bool, int, int, int]]] = []
        pieces: list[str] = []
        for text in texts:
            plan: list[tuple[bool, int, int, int]] = []
            pos = 0
            for match in self._overlay_re.finditer(text):
                start, end = match.span()
                if start > pos:
                    plan.append((False, len(pieces), pos, start))
                    pieces.append(text[pos:start])
                plan.append((True, self._overlay_tokens[match.group(0)], start, end))
                pos = end
            if pos < len(text):
                plan.append((False, len(pieces), pos, len(text)))
                pieces.append(text[pos:])
            plans.append(plan)

        piece_encs: list[Any] = []
        if pieces:
            enc_cfg = getattr(self._base, "encode_batch_configured", None)
            if enc_cfg is not None:
                piece_encs = enc_cfg(
                    pieces,
                    add_special_tokens=False,
                    padding=None,
                    truncation=None,
                )
            else:
                with self._lock:
                    self._apply_config_locked(padding=None, truncation=None, use_overrides=True)
                    piece_encs = self._base.encode_batch(pieces, add_special_tokens=False)

        max_len = (
            int(truncation["max_length"]) if truncation and truncation.get("max_length") else None
        )
        raw_ids: list[list[int]] = []
        raw_offs: list[list[tuple[int, int]]] = []
        for plan in plans:
            ids: list[int] = []
            offs: list[tuple[int, int]] = []
            if add_special_tokens and self._bos_id is not None:
                ids.append(self._bos_id)
                offs.append((0, 0))
            for is_overlay, ref, start, end in plan:
                if is_overlay:
                    ids.append(ref)
                    offs.append((start, end))
                else:
                    enc = piece_encs[ref]
                    ids.extend(enc.ids)
                    if start == 0:
                        offs.extend(enc.offsets)
                    else:
                        offs.extend((s + start, e + start) for s, e in enc.offsets)
            if add_special_tokens and self._eos_id is not None:
                if max_len is not None and len(ids) >= max_len:
                    keep = max(0, max_len - 1)
                    ids = ids[:keep]
                    offs = offs[:keep]
                if max_len is None or len(ids) < max_len:
                    ids.append(self._eos_id)
                    offs.append((0, 0))
            elif max_len is not None and len(ids) > max_len:
                ids = ids[:max_len]
                offs = offs[:max_len]
            raw_ids.append(ids)
            raw_offs.append(offs)

        # Apply padding if configured.
        pad_len = 0
        pad_id = 0
        pad_left = False
        if padding is not None and raw_ids:
            pad_id = int(padding.get("pad_id", 0))
            pad_left = padding.get("direction", "right") == "left"
            fixed = padding.get("length")
            pad_len = int(fixed) if fixed is not None else max(len(x) for x in raw_ids)
            mult = padding.get("pad_to_multiple_of")
            if mult:
                rem = pad_len % int(mult)
                if rem:
                    pad_len += int(mult) - rem

        results: list[_OverlayEncoding] = []
        for ids, offs in zip(raw_ids, raw_offs, strict=True):
            n = len(ids)
            mask = [1] * n
            if padding is not None and pad_len > n:
                pad_n = pad_len - n
                if pad_left:
                    ids = [pad_id] * pad_n + ids
                    mask = [0] * pad_n + mask
                    offs = [(0, 0)] * pad_n + offs
                else:
                    ids = ids + [pad_id] * pad_n
                    mask = mask + [0] * pad_n
                    offs = offs + [(0, 0)] * pad_n
            results.append(_OverlayEncoding(ids=ids, attention_mask=mask, offsets=offs))
        return results

    def encode(
        self,
        sequence: Any,
        pair: Any = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> Any:
        if pair is not None or is_pretokenized or not isinstance(sequence, str):
            raise ValueError(
                "_AddedTokensOverlay only supports single string inputs; pairs and "
                "pretokenized inputs cannot safely bypass overlay tokens."
            )
        if self._has_overlay(sequence):
            return self._encode_strings_overlay(
                [sequence],
                add_special_tokens=add_special_tokens,
                truncation=self._truncation,
                padding=self._padding,
            )[0]
        return super().encode(
            sequence,
            pair=None,
            is_pretokenized=False,
            add_special_tokens=add_special_tokens,
        )

    def encode_batch(
        self,
        inputs: list[Any],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> Any:
        if is_pretokenized or any(not isinstance(x, str) for x in inputs):
            raise ValueError(
                "_AddedTokensOverlay only supports string batches; pairs and "
                "pretokenized inputs cannot safely bypass overlay tokens."
            )
        if inputs and any(self._has_overlay(x) for x in inputs):
            return self._encode_strings_overlay(
                inputs,
                add_special_tokens=add_special_tokens,
                truncation=self._truncation,
                padding=self._padding,
            )
        return super().encode_batch(
            inputs, is_pretokenized=False, add_special_tokens=add_special_tokens
        )

    def encode_batch_with_max_length(
        self,
        inputs: list[Any],
        *,
        max_length: int | None,
        add_special_tokens: bool = True,
    ) -> Any:
        if any(not isinstance(x, str) for x in inputs):
            raise ValueError(
                "_AddedTokensOverlay only supports string batches; pairs and "
                "pretokenized inputs cannot safely bypass overlay tokens."
            )
        if inputs and any(self._has_overlay(x) for x in inputs):
            if max_length is None:
                trunc = self._truncation
            else:
                trunc = dict(self._truncation) if self._truncation is not None else {}
                trunc["max_length"] = int(max_length)
            return self._encode_strings_overlay(
                inputs,
                add_special_tokens=add_special_tokens,
                truncation=trunc,
                padding=self._padding,
            )
        return super().encode_batch_with_max_length(
            inputs, max_length=max_length, add_special_tokens=add_special_tokens
        )


def _extract_bos_eos(post_processor: Any) -> tuple[int | None, int | None] | None:
    """Return ``(bos_id, eos_id)`` when ``post_processor`` is a simple ``[BOS] A [EOS]`` template."""
    if not isinstance(post_processor, dict) or post_processor.get("type") != "TemplateProcessing":
        return None
    single = post_processor.get("single")
    specials = post_processor.get("special_tokens") or {}
    if not isinstance(single, list) or len(single) != 3:
        return None
    first, mid, last = single
    if (
        not isinstance(first, dict)
        or "SpecialToken" not in first
        or not isinstance(mid, dict)
        or "Sequence" not in mid
        or not isinstance(last, dict)
        or "SpecialToken" not in last
    ):
        return None
    bos_key = first["SpecialToken"].get("id")
    eos_key = last["SpecialToken"].get("id")
    bos_ids = (specials.get(bos_key) or {}).get("ids") or []
    eos_ids = (specials.get(eos_key) or {}).get("ids") or []
    if len(bos_ids) != 1 or len(eos_ids) != 1:
        return None
    return int(bos_ids[0]), int(eos_ids[0])


def _hash_canonical_structure(canon: dict[str, Any]) -> str:
    """Stream-hash a canonicalized tokenizer dict without a giant sorted JSON string.

    Avoids allocating a ~33 MB temporary string and sorting 256k-entry vocab
    dicts inside ``json.dumps(sort_keys=True)`` (saving ~1.5-2.0 s CPU and
    ~200 MB temporary Python heap on cold tokenizer loads).
    """
    h = hashlib.blake2b(digest_size=16)
    model = canon.get("model")
    if isinstance(model, dict) and model.get("type") == "BPE":
        # Hash top-level fields other than model's bulky vocab/merges as compact JSON.
        model_meta = {k: v for k, v in model.items() if k not in ("vocab", "merges")}
        top_meta = {k: v for k, v in canon.items() if k != "model"}
        top_meta["model"] = model_meta
        h.update(b"META:")
        h.update(
            json.dumps(top_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        )
        vocab = model.get("vocab")
        if isinstance(vocab, dict):
            h.update(b"|VOCAB:")
            # Order by integer token id (fast O(V) list fill when dense 0..V-1, else sort by id).
            n_vocab = len(vocab)
            by_id: list[str | None] = [None] * n_vocab
            dense = True
            for tok, tid in vocab.items():
                if isinstance(tid, int) and 0 <= tid < n_vocab and by_id[tid] is None:
                    by_id[tid] = tok
                else:
                    dense = False
                    break
            if dense:
                for tid, tok in enumerate(by_id):
                    assert tok is not None
                    h.update(f"{tid}\0{tok}\n".encode())
            else:
                for tok, tid in sorted(vocab.items()):
                    h.update(f"{tid}\0{tok}\n".encode())
        merges = model.get("merges")
        if isinstance(merges, list):
            h.update(b"|MERGES:")
            if merges and isinstance(merges[0], list):
                for pair in merges:
                    if isinstance(pair, list):
                        h.update((" ".join(pair) + "\n").encode("utf-8"))
                    else:
                        h.update((str(pair) + "\n").encode("utf-8"))
            else:
                for entry in merges:
                    h.update((str(entry) + "\n").encode("utf-8"))
        return h.hexdigest()

    h.update(
        json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    return h.hexdigest()


def _canonicalize_tokenizer_json(raw_bytes: bytes) -> tuple[_TokenizerSpec, dict[str, Any] | None]:
    """Build a canonical cache key (and optional base JSON dict) from ``tokenizer.json`` bytes."""
    try:
        data = loads_bytes(raw_bytes)
    except Exception:  # noqa: BLE001 — fall back to raw byte digest for non-JSON files
        digest = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()
        return _TokenizerSpec(cache_key=f"raw:{len(raw_bytes)}:{digest}"), None

    if not isinstance(data, dict):
        digest = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()
        return _TokenizerSpec(cache_key=f"raw:{len(raw_bytes)}:{digest}"), None

    # Copy top-level without per-view padding/truncation settings.
    canon = {k: v for k, v in data.items() if k not in ("padding", "truncation")}
    needs_base_json = False

    if canon.get("pre_tokenizer") == _LEGACY_METASPACE:
        canon["pre_tokenizer"] = dict(_MODERN_METASPACE)
        needs_base_json = True

    model = canon.get("model")
    overlay_tokens: dict[str, int] = {}
    extra_vocab_count = 0
    bos_eos = _extract_bos_eos(canon.get("post_processor"))

    if isinstance(model, dict) and model.get("type") == "BPE":
        vocab = model.get("vocab")
        added = canon.get("added_tokens")
        if isinstance(vocab, dict) and isinstance(added, list) and bos_eos is not None:
            vocab_size = len(vocab)
            kept_added: list[dict[str, Any]] = []
            for entry in added:
                if not isinstance(entry, dict):
                    kept_added.append(entry)
                    continue
                tid = entry.get("id")
                content = entry.get("content")
                if (
                    isinstance(tid, int)
                    and isinstance(content, str)
                    and tid >= vocab_size
                    and not entry.get("normalized")
                    and not entry.get("single_word")
                    and not entry.get("lstrip")
                    and not entry.get("rstrip")
                ):
                    overlay_tokens[content] = tid
                    extra_vocab_count += 1
                    needs_base_json = True
                elif entry == _FRONT_LEGACY_MASK:
                    kept_added.append(dict(_CANON_MASK))
                    overlay_tokens["<mask>"] = 4
                    needs_base_json = True
                else:
                    kept_added.append(entry)
            if needs_base_json:
                canon["added_tokens"] = kept_added

    digest = _hash_canonical_structure(canon)
    spec = _TokenizerSpec(
        cache_key=f"canon:v2:{digest}",
        overlay_tokens=tuple(sorted(overlay_tokens.items())),
        extra_vocab_count=extra_vocab_count,
        bos_id=bos_eos[0] if bos_eos is not None else None,
        eos_id=bos_eos[1] if bos_eos is not None else None,
        needs_canonical_base_json=needs_base_json,
    )
    base_data = canon if needs_base_json else None
    return spec, base_data


def _spec_cache_dir() -> Path | None:
    """Directory for tiny cached ``_TokenizerSpec`` JSON metadata, or ``None`` if disabled."""
    raw = os.environ.get("BIBR_ORT_GRAPH_CACHE", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return None
    override = os.environ.get("BIBR_ORT_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        base = Path(xdg)
    else:
        try:
            base = Path.home() / ".cache"
        except RuntimeError:
            return None
    return base / "bibr" / "ort_opt"


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _tokenizer_file_digest(resolved: Path, size: int) -> str:
    """Fast content digest for ``tokenizer.json`` (0-I/O for HF content-addressed blobs)."""
    name = resolved.name
    if len(name) in (40, 64) and all(ch in _HEX_CHARS for ch in name):
        return f"blob_{name.lower()}_{size}"
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    with resolved.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


_MIN_SPEC_CACHE_BYTES = 1_048_576


def _spec_cache_path(resolved: Path, size: int) -> Path | None:
    cache_dir = _spec_cache_dir()
    if cache_dir is None or size < _MIN_SPEC_CACHE_BYTES:
        # Only cache multi-MB tokenizer specs on disk; tiny test tokenizers parse in <1 ms.
        return None
    try:
        digest = _tokenizer_file_digest(resolved, size)
    except OSError:
        return None
    key = hashlib.sha256(f"{_SPEC_CACHE_VERSION}|{digest}".encode()).hexdigest()[:24]
    return cache_dir / f"tokspec_{key}.json"


def _load_disk_spec(spec_path: Path) -> _TokenizerSpec | None:
    try:
        if not spec_path.is_file():
            return None
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != _SPEC_CACHE_VERSION:
            return None
        overlay = tuple((str(k), int(v)) for k, v in payload.get("overlay_tokens", ()))
        return _TokenizerSpec(
            cache_key=str(payload["cache_key"]),
            overlay_tokens=overlay,
            extra_vocab_count=int(payload.get("extra_vocab_count", 0)),
            bos_id=int(payload["bos_id"]) if payload.get("bos_id") is not None else None,
            eos_id=int(payload["eos_id"]) if payload.get("eos_id") is not None else None,
            needs_canonical_base_json=bool(payload.get("needs_canonical_base_json", False)),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_disk_spec(spec_path: Path, spec: _TokenizerSpec) -> None:
    payload = {
        "version": _SPEC_CACHE_VERSION,
        "cache_key": spec.cache_key,
        "overlay_tokens": [[k, v] for k, v in spec.overlay_tokens],
        "extra_vocab_count": spec.extra_vocab_count,
        "bos_id": spec.bos_id,
        "eos_id": spec.eos_id,
        "needs_canonical_base_json": spec.needs_canonical_base_json,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    tmp = spec_path.parent / f".{spec_path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    with contextlib.suppress(OSError):
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, spec_path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise


def _parse_lock_for(cache_key: str) -> threading.Lock:
    with _TOKENIZER_CACHE_LOCK:
        lock = _PARSE_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _PARSE_LOCKS[cache_key] = lock
        return lock


def clear_tokenizer_cache() -> int:
    """Release all cached parsed tokenizers; returns count cleared."""
    with _TOKENIZER_CACHE_LOCK:
        n = len(_PARSED_TOKENIZER_CACHE)
        _PARSED_TOKENIZER_CACHE.clear()
        _PATH_SPEC_CACHE.clear()
        _PARSE_LOCKS.clear()
    with contextlib.suppress(Exception):
        import sys

        seg_mod = sys.modules.get("bibr.segmenter_base")
        clear_sat = getattr(seg_mod, "clear_sat_tokenizer_cache", None)
        if callable(clear_sat):
            clear_sat()
    return n


def _get_or_parse_tokenizer(path: Path) -> tuple[Any, threading.Lock, _TokenizerSpec]:
    from bibr.utils.compact_tokenizer import open_or_build_compact_bpe

    resolved = path.resolve()
    st = resolved.stat()
    path_key = (str(resolved), st.st_size, st.st_mtime_ns)

    base_data: dict[str, Any] | None = None
    with _TOKENIZER_CACHE_LOCK:
        spec = _PATH_SPEC_CACHE.get(path_key)
        if spec is not None:
            hit = _PARSED_TOKENIZER_CACHE.get(spec.cache_key)
            if hit is not None:
                _PARSED_TOKENIZER_CACHE.move_to_end(spec.cache_key)
                return hit[0], hit[1], spec

    if spec is None:
        disk_path = _spec_cache_path(resolved, st.st_size)
        if disk_path is not None:
            spec = _load_disk_spec(disk_path)
        if spec is None:
            raw_bytes = resolved.read_bytes()
            spec, base_data = _canonicalize_tokenizer_json(raw_bytes)
            del raw_bytes
            if disk_path is not None:
                _save_disk_spec(disk_path, spec)
        with _TOKENIZER_CACHE_LOCK:
            _PATH_SPEC_CACHE[path_key] = spec

    with _TOKENIZER_CACHE_LOCK:
        hit = _PARSED_TOKENIZER_CACHE.get(spec.cache_key)
        if hit is not None:
            _PARSED_TOKENIZER_CACHE.move_to_end(spec.cache_key)
            return hit[0], hit[1], spec

    # Single-flight per canonical key so concurrent model loads (e.g. paper and
    # section classifiers in asyncio.gather) never build two copies in parallel.
    with _parse_lock_for(spec.cache_key):
        with _TOKENIZER_CACHE_LOCK:
            hit = _PARSED_TOKENIZER_CACHE.get(spec.cache_key)
            if hit is not None:
                _PARSED_TOKENIZER_CACHE.move_to_end(spec.cache_key)
                return hit[0], hit[1], spec

        def _load_canonical_base() -> dict[str, Any] | None:
            nonlocal base_data
            if base_data is not None:
                data = base_data
                base_data = None
                return data
            raw = resolved.read_bytes()
            if spec.needs_canonical_base_json:
                _, canon_data = _canonicalize_tokenizer_json(raw)
                return canon_data
            try:
                loaded = loads_bytes(raw)
            except Exception:  # noqa: BLE001
                return None
            return loaded if isinstance(loaded, dict) else None

        parsed: Any = open_or_build_compact_bpe(
            cache_key=spec.cache_key,
            cache_dir=_spec_cache_dir(),
            load_base_dict=_load_canonical_base,
            use_disk_cache=st.st_size >= _MIN_SPEC_CACHE_BYTES,
        )
        if parsed is None:
            from tokenizers import Tokenizer

            if spec.needs_canonical_base_json:
                if base_data is None:
                    _, base_data = _canonicalize_tokenizer_json(resolved.read_bytes())
                assert base_data is not None
                # Serialize canonical base (without overlay tokens) so every model with
                # the same base vocab shares this single Rust Tokenizer instance.
                parsed = Tokenizer.from_str(dumps_bytes(base_data).decode("utf-8"))
                base_data = None
            else:
                parsed = Tokenizer.from_file(str(resolved))
        else:
            base_data = None

        entry = (parsed, threading.Lock())
        with _TOKENIZER_CACHE_LOCK:
            existing = _PARSED_TOKENIZER_CACHE.get(spec.cache_key)
            if existing is not None:
                _PARSED_TOKENIZER_CACHE.move_to_end(spec.cache_key)
                return existing[0], existing[1], spec
            _PARSED_TOKENIZER_CACHE[spec.cache_key] = entry
            while len(_PARSED_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAX:
                _PARSED_TOKENIZER_CACHE.popitem(last=False)
        return parsed, entry[1], spec


def load_shared_tokenizer(path: str | Path) -> _SharedTokenizer:
    """Load a ``tokenizer.json`` file as a process-wide deduplicated view.

    Used directly by bundles whose manifest format differs from ``onnx_manifest``
    (e.g. reference text segmenter, statement tagger) so they share the same
    parsed Rust tokenizer as the classifiers and NER parser.
    """
    tok_path = Path(path)
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    base, lock, spec = _get_or_parse_tokenizer(tok_path)
    if spec.overlay_tokens:
        return _AddedTokensOverlay(
            base,
            lock,
            overlay_tokens=dict(spec.overlay_tokens),
            extra_vocab_count=spec.extra_vocab_count,
            bos_id=spec.bos_id,
            eos_id=spec.eos_id,
        )
    return _SharedTokenizer(base, lock)


@dataclass
class TokenizedBatch:
    input_ids: np.ndarray  # (B, L) int64, right-padded
    attention_mask: np.ndarray  # (B, L) int64
    offsets: list[list[tuple[int, int]]]  # per row, unpadded token offsets


def load_tokenizer(bundle_dir: str | Path, manifest: dict[str, Any]):
    """Open the bundle's ``tokenizer.json`` with truncation and padding armed."""
    path = Path(bundle_dir) / manifest.get("tokenizer_file", "tokenizer.json")
    if not path.is_file():
        raise FileNotFoundError(f"ONNX bundle {bundle_dir} has no tokenizer file {path.name}")
    tokenizer = load_shared_tokenizer(path)
    pad_id = manifest.get("pad_token_id")
    pad_token = manifest.get("pad_token", "[PAD]")
    if pad_id is None:
        pad_id = tokenizer.token_to_id(pad_token)
    if pad_id is None:
        raise ValueError(f"ONNX bundle {bundle_dir}: cannot resolve the pad token id")
    tokenizer.enable_padding(pad_id=int(pad_id), pad_token=pad_token)
    max_length = manifest.get("max_length")
    if max_length:
        tokenizer.enable_truncation(int(max_length))
    return tokenizer


def require_added_token(tokenizer, token: str, *, label: str) -> None:
    """Fail loudly when a bundle's tokenizer does not know a template marker.

    Both classifier templates put a literal ``[SEP]`` *inside* the input string.
    A ``tokenizer.json`` that carries the special tokens only in its vocabulary,
    and not in ``added_tokens``, lets the lowercasing normalizer reach the
    marker and splits it into ``UNK`` fragments — every prediction then shifts,
    with nothing raised. ``transformers`` hides the difference because its
    wrapper re-registers the specials, so the ONNX path checks it at load.
    """
    from bibr.exceptions import ConfigurationError

    ids = tokenizer.encode(token, add_special_tokens=False).ids
    if len(ids) != 1:
        raise ConfigurationError(
            f"ONNX bundle for the {label} ships a tokenizer that splits {token!r} into "
            f"{len(ids)} tokens; it has to be registered as an added special token, or "
            f"the input template's separators are read as text."
        )


def encode_batch(
    tokenizer,
    texts: list[str],
    *,
    max_length: int | None = None,
    add_special_tokens: bool = True,
    need_offsets: bool = True,
    already_sanitized: bool = False,
) -> TokenizedBatch:
    """Tokenize ``texts`` into right-padded int64 arrays (plus per-row offsets).

    ``max_length`` re-arms truncation for this call when it differs from the
    bundle default; lone surrogates from OCR garbage are stripped up front (the
    Rust tokenizer rejects them) unless ``already_sanitized=True``. Callers that
    do not consume token offsets (classifiers) can pass ``need_offsets=False``
    to skip building per-token Python offset tuples.
    """
    if already_sanitized:
        clean = texts
    else:
        clean = [strip_lone_surrogates(t) if isinstance(t, str) else str(t) for t in texts]
    if max_length is not None and isinstance(tokenizer, _SharedTokenizer):
        encodings = tokenizer.encode_batch_with_max_length(
            clean, max_length=int(max_length), add_special_tokens=add_special_tokens
        )
    else:
        if max_length is not None:
            current = tokenizer.truncation
            if current is None or current.get("max_length") != max_length:
                tokenizer.enable_truncation(int(max_length))
        encodings = tokenizer.encode_batch(clean, add_special_tokens=add_special_tokens)
    ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
    mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
    if need_offsets:
        offsets = [
            [tuple(o) for o, m in zip(e.offsets, e.attention_mask, strict=True) if m]
            for e in encodings
        ]
    else:
        offsets = []
    return TokenizedBatch(input_ids=ids, attention_mask=mask, offsets=offsets)

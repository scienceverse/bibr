"""Batch tokenisation for the ONNX text models with the ``tokenizers`` library.

The ONNX classifiers and the NER parser ship the exact ``tokenizer.json`` the
torch path loads through ``transformers.AutoTokenizer``; ``tokenizers`` is the
Rust library underneath that wrapper, so ids, masks and offsets are identical
without importing transformers (or torch).
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bibr.utils.text import strip_lone_surrogates

# Bounded process-wide cache of parsed ``tokenizers.Tokenizer`` objects keyed by
# content digest. Both the v2 paper classifier and the v7 mmBERT NER parser ship
# the exact same 34.4 MB ``tokenizer.json`` (~1.3-1.6 s to parse and ~150-250 MB
# in RAM): deduplicating them saves >1.3 s per single-paper run and avoids a
# second resident copy in ``bibr serve`` and ``bibr batch``.
_TOKENIZER_CACHE_MAX = 8
_TOKENIZER_CACHE_LOCK = threading.Lock()
# (resolved_path_str, size, mtime_ns) -> content_key
_PATH_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}
# content_key -> (Tokenizer, threading.Lock)
_PARSED_TOKENIZER_CACHE: OrderedDict[str, tuple[Any, threading.Lock]] = OrderedDict()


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

    def _apply_config_locked(self) -> None:
        if self._padding is None:
            if self._base.padding is not None:
                self._base.no_padding()
        else:
            cur_pad = self._base.padding
            if (
                cur_pad is None
                or cur_pad.get("pad_id") != self._padding.get("pad_id")
                or cur_pad.get("pad_token") != self._padding.get("pad_token")
            ):
                self._base.enable_padding(**self._padding)
        if self._truncation is None:
            if self._base.truncation is not None:
                self._base.no_truncation()
        else:
            cur_trunc = self._base.truncation
            if cur_trunc is None or cur_trunc.get("max_length") != self._truncation.get(
                "max_length"
            ):
                self._base.enable_truncation(**self._truncation)

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            self._apply_config_locked()
            return self._base.encode(*args, **kwargs)

    def encode_batch(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            self._apply_config_locked()
            return self._base.encode_batch(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _tokenizer_content_key(path: Path) -> str:
    resolved = path.resolve()
    st = resolved.stat()
    path_key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _TOKENIZER_CACHE_LOCK:
        cached = _PATH_DIGEST_CACHE.get(path_key)
        if cached is not None:
            return cached
    digest = hashlib.blake2b(resolved.read_bytes(), digest_size=16).hexdigest()
    key = f"{st.st_size}:{digest}"
    with _TOKENIZER_CACHE_LOCK:
        _PATH_DIGEST_CACHE[path_key] = key
    return key


def _get_or_parse_tokenizer(path: Path) -> tuple[Any, threading.Lock]:
    from tokenizers import Tokenizer

    key = _tokenizer_content_key(path)
    with _TOKENIZER_CACHE_LOCK:
        hit = _PARSED_TOKENIZER_CACHE.get(key)
        if hit is not None:
            _PARSED_TOKENIZER_CACHE.move_to_end(key)
            return hit
    parsed = Tokenizer.from_file(str(path))
    entry = (parsed, threading.Lock())
    with _TOKENIZER_CACHE_LOCK:
        existing = _PARSED_TOKENIZER_CACHE.get(key)
        if existing is not None:
            _PARSED_TOKENIZER_CACHE.move_to_end(key)
            return existing
        _PARSED_TOKENIZER_CACHE[key] = entry
        while len(_PARSED_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAX:
            _PARSED_TOKENIZER_CACHE.popitem(last=False)
    return entry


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
    base, lock = _get_or_parse_tokenizer(path)
    tokenizer = _SharedTokenizer(base, lock)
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
    if max_length is not None:
        current = tokenizer.truncation
        if current is None or current.get("max_length") != max_length:
            tokenizer.enable_truncation(int(max_length))
    if already_sanitized:
        clean = texts
    else:
        clean = [strip_lone_surrogates(t) if isinstance(t, str) else str(t) for t in texts]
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

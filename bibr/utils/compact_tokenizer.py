"""Compact mmap-backed Unigram (XLM-R) and BPE (mmBERT) tokenizers.

Replaces the ~533 MB ``RssAnon`` and ~3.1 s cold startup of Rust
``tokenizers.Tokenizer`` on bibr's two large vocabularies (XLM-R's 250k Unigram
model used by ``wtpsplit-lite`` and mmBERT's 256k / 580k-merge BPE model shared
across all six mmBERT ONNX models) with compact file-backed ``mmap`` tables
(~12 MB on disk each, ~0 MB ``RssAnon``, <5 ms warm load) while producing
bit-exact token IDs, attention masks, and character offsets.

Unsupported tokenizer schemas (e.g. WordPiece, GPT-2 ByteLevel, exotic
normalizers or added-token flags) fail closed and return ``None`` so callers
fall back transparently to ``tokenizers.Tokenizer``. Set
``BIBR_COMPACT_TOKENIZER=0`` to force the Rust fallback for debugging or A/B
verification.
"""

from __future__ import annotations

import base64
import bisect
import contextlib
import gc
import hashlib
import heapq
import json
import logging
import math
import mmap
import os
import re
import struct
import threading
import unicodedata
import uuid
from array import array
from pathlib import Path
from typing import Any, Literal, cast

from bibr.utils.heap import release_free_heap
from bibr.utils.native import load as _load_native

logger = logging.getLogger(__name__)

_native_tok = _load_native("_bibr_tokenizer", api=1)

_UNI_MAGIC = b"BUNI0001"
_UNI_HEADER_FMT = "<8sIIIIIIIIIIIIff"  # 8 + 12*4 + 2*4 = 64 bytes
_UNI_HEADER_SIZE = struct.calcsize(_UNI_HEADER_FMT)

_BPE_MAGIC = b"BBPE0001"
_BPE_HEADER_FMT = "<8sIIIIIIIIIIIIII"  # 8 + 14*4 = 64 bytes
_BPE_HEADER_SIZE = struct.calcsize(_BPE_HEADER_FMT)

_UNK_PENALTY = 10.0

# Printable ASCII (0x20..0x7E): none of these are mapped by XLM-R Precompiled.
_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]")
_SAFE_ASCII_RUN_RE = re.compile(r"[\x20-\x7e]+")
# Exact match for Rust char::is_whitespace() across all 1,112,064 Unicode codepoints.
_RUST_NON_WS_RE = re.compile(
    r"[^\t\n\x0b\x0c\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+"
)

# Single-flight build locks per destination cache path.
_BUILD_LOCKS_GUARD = threading.Lock()
_BUILD_LOCKS: dict[str, threading.Lock] = {}


def compact_tokenizer_enabled() -> bool:
    """True unless ``BIBR_COMPACT_TOKENIZER`` explicitly disables compact tokenizers."""
    raw = os.environ.get("BIBR_COMPACT_TOKENIZER", "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _build_lock_for(key: str) -> threading.Lock:
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[key] = lock
        return lock


def _is_rust_whitespace(ch: str) -> bool:
    """Exact match for Rust ``char::is_whitespace()`` (Unicode ``White_Space``)."""
    o = ord(ch)
    if o <= 0x20:
        return o in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20)
    if o < 0x85:
        return False
    return o in (
        0x0085,
        0x00A0,
        0x1680,
        0x2000,
        0x2001,
        0x2002,
        0x2003,
        0x2004,
        0x2005,
        0x2006,
        0x2007,
        0x2008,
        0x2009,
        0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
    )


def _is_gcb_control(ch: str) -> bool:
    """True for UAX #29 GCB CR / LF / Control (GB4 breaks right after these)."""
    o = ord(ch)
    if o < 0x20 or (0x7F <= o <= 0x9F):
        return True
    if o in (0x200C, 0x200D):
        return False
    return unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp")


def _is_gcb_extend_or_spacing(ch: str) -> bool:
    """True for UAX #29 GCB Extend / SpacingMark / ZWJ (attaches to preceding base)."""
    o = ord(ch)
    if o < 0x0300:
        return False
    if o in (0x200C, 0x200D, 0xFE0E, 0xFE0F):
        return True
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _pad4(data: bytes) -> bytes:
    rem = len(data) & 3
    return data if rem == 0 else data + b"\x00" * (4 - rem)


def _atomic_write_bytes(dest: Path, chunks: list[bytes]) -> None:
    """Write *chunks* atomically to *dest* with fsync and rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("wb") as fh:
            for chunk in chunks:
                if chunk:
                    fh.write(chunk)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


class CompactEncoding:
    """Lightweight ``tokenizers.Encoding``-compatible result."""

    __slots__ = ("ids", "attention_mask", "offsets")

    def __init__(
        self,
        ids: list[int],
        attention_mask: list[int],
        offsets: list[tuple[int, int]],
    ) -> None:
        self.ids = ids
        self.attention_mask = attention_mask
        self.offsets = offsets


def _parse_template_post_processor(
    pp: Any,
) -> tuple[bool, int | None, int | None, int]:
    """Validate and parse a ``TemplateProcessing`` post-processor.

    Returns ``(supported, bos_id, eos_id, pair_mid_eos_count)``.
    Supported forms:
      - ``None`` -> ``(True, None, None, 0)``
      - single = ``[BOS] A [EOS]`` and pair = ``None`` or
        ``[BOS] A [EOS] B [EOS]`` (mid=1) or
        ``[BOS] A [EOS] [EOS] B [EOS]`` (mid=2).
    """
    if pp is None:
        return True, None, None, 0
    if not isinstance(pp, dict) or pp.get("type") != "TemplateProcessing":
        return False, None, None, 0
    single = pp.get("single")
    specials = pp.get("special_tokens") or {}
    if not isinstance(single, list) or len(single) != 3:
        return False, None, None, 0
    s0, s1, s2 = single
    if (
        not isinstance(s0, dict)
        or "SpecialToken" not in s0
        or not isinstance(s1, dict)
        or "Sequence" not in s1
        or not isinstance(s2, dict)
        or "SpecialToken" not in s2
    ):
        return False, None, None, 0
    bos_key = s0["SpecialToken"].get("id")
    eos_key = s2["SpecialToken"].get("id")
    bos_ids = (specials.get(bos_key) or {}).get("ids") or []
    eos_ids = (specials.get(eos_key) or {}).get("ids") or []
    if len(bos_ids) != 1 or len(eos_ids) != 1:
        return False, None, None, 0
    bos_id = int(bos_ids[0])
    eos_id = int(eos_ids[0])

    pair = pp.get("pair")
    if pair is None:
        return True, bos_id, eos_id, 1
    if not isinstance(pair, list) or len(pair) not in (5, 6):
        return False, None, None, 0
    # [BOS] A [EOS] B [EOS]  or  [BOS] A [EOS] [EOS] B [EOS]
    if (
        not isinstance(pair[0], dict)
        or pair[0].get("SpecialToken", {}).get("id") != bos_key
        or not isinstance(pair[1], dict)
        or "Sequence" not in pair[1]
        or not isinstance(pair[-1], dict)
        or pair[-1].get("SpecialToken", {}).get("id") != eos_key
        or not isinstance(pair[-2], dict)
        or "Sequence" not in pair[-2]
    ):
        return False, None, None, 0
    mid = pair[2:-2]
    if not all(isinstance(m, dict) and m.get("SpecialToken", {}).get("id") == eos_key for m in mid):
        return False, None, None, 0
    return True, bos_id, eos_id, len(mid)


def _apply_truncation_single(
    ids: list[int],
    offs: list[tuple[int, int]],
    *,
    max_length: int,
    n_special: int,
    direction: str,
) -> tuple[list[int], list[tuple[int, int]]]:
    budget = max(0, max_length - n_special)
    if len(ids) <= budget:
        return ids, offs
    if direction == "left":
        return ids[-budget:] if budget else [], offs[-budget:] if budget else []
    return ids[:budget], offs[:budget]


def _apply_truncation_pair(
    ids_a: list[int],
    offs_a: list[tuple[int, int]],
    ids_b: list[int],
    offs_b: list[tuple[int, int]],
    *,
    max_length: int,
    n_special: int,
    strategy: str,
    direction: str,
) -> tuple[list[int], list[tuple[int, int]], list[int], list[tuple[int, int]]]:
    budget = max(0, max_length - n_special)
    la, lb = len(ids_a), len(ids_b)
    excess = la + lb - budget
    if excess <= 0:
        return ids_a, offs_a, ids_b, offs_b

    if strategy == "only_first":
        if lb > budget:
            raise ValueError(
                "Truncation error: Sequence to truncate too short to respect the provided max_length"
            )
        keep_a = budget - lb
        keep_b = lb
    elif strategy == "only_second":
        if la > budget:
            raise ValueError(
                "Truncation error: Sequence to truncate too short to respect the provided max_length"
            )
        keep_a = la
        keep_b = budget - la
    else:
        # Exact HuggingFace tokenizers LongestFirst tie-breaking:
        # strictly `la > lb` picks A as the longer sequence; equal lengths pick B
        # so the extra odd token comes from A.
        if la > lb:
            diff = la - lb
            if excess <= diff:
                keep_a, keep_b = la - excess, lb
            else:
                rem = excess - diff
                keep_a = max(0, lb - rem // 2)
                keep_b = max(0, lb - (rem + 1) // 2)
        else:
            diff = lb - la
            if excess <= diff:
                keep_a, keep_b = la, lb - excess
            else:
                rem = excess - diff
                keep_b = max(0, la - rem // 2)
                keep_a = max(0, la - (rem + 1) // 2)

    if direction == "left":
        ids_a = ids_a[-keep_a:] if keep_a else []
        offs_a = offs_a[-keep_a:] if keep_a else []
        ids_b = ids_b[-keep_b:] if keep_b else []
        offs_b = offs_b[-keep_b:] if keep_b else []
    else:
        ids_a = ids_a[:keep_a]
        offs_a = offs_a[:keep_a]
        ids_b = ids_b[:keep_b]
        offs_b = offs_b[:keep_b]
    return ids_a, offs_a, ids_b, offs_b


def _finish_batch(
    raw_ids: list[list[int]],
    raw_offs: list[list[tuple[int, int]]],
    padding: dict[str, Any] | None,
) -> list[CompactEncoding]:
    if padding is None or not raw_ids:
        return [
            CompactEncoding(ids=ids, attention_mask=[1] * len(ids), offsets=offs)
            for ids, offs in zip(raw_ids, raw_offs, strict=True)
        ]
    pad_id = int(padding.get("pad_id", 0))
    pad_left = padding.get("direction", "right") == "left"
    fixed = padding.get("length")
    pad_len = int(fixed) if fixed is not None else max(len(x) for x in raw_ids)
    mult = padding.get("pad_to_multiple_of")
    if mult:
        m = int(mult)
        rem = pad_len % m
        if rem:
            pad_len += m - rem
    results: list[CompactEncoding] = []
    for ids, offs in zip(raw_ids, raw_offs, strict=True):
        n = len(ids)
        mask = [1] * n
        if pad_len > n:
            pad_n = pad_len - n
            if pad_left:
                ids = [pad_id] * pad_n + ids
                mask = [0] * pad_n + mask
                offs = [(0, 0)] * pad_n + offs
            else:
                ids = ids + [pad_id] * pad_n
                mask = mask + [0] * pad_n
                offs = offs + [(0, 0)] * pad_n
        results.append(CompactEncoding(ids=ids, attention_mask=mask, offsets=offs))
    return results


# ---------------------------------------------------------------------------
# Schema validators (fail-closed -> callers fall back to Rust tokenizers)
# ---------------------------------------------------------------------------


def _parse_metaspace_cfg(pt: Any) -> tuple[bool, str, str, bool]:
    """Return ``(ok, replacement, prepend_scheme, split)`` for a Metaspace dict."""
    if not isinstance(pt, dict) or pt.get("type") != "Metaspace":
        return False, "", "", False
    rep = pt.get("replacement", "\u2581")
    if not isinstance(rep, str) or len(rep) != 1:
        return False, "", "", False
    if "prepend_scheme" in pt:
        scheme = str(pt["prepend_scheme"])
        if scheme not in ("always", "never", "first"):
            return False, "", "", False
    else:
        scheme = "always" if pt.get("add_prefix_space", True) else "never"
    split = bool(pt.get("split", True))
    return True, rep, scheme, split


def is_supported_unigram_dict(data: dict[str, Any]) -> bool:
    """True when *data* matches the exact XLM-R Unigram schema supported natively."""
    model = data.get("model")
    if not isinstance(model, dict):
        return False
    mtype = model.get("type")
    if mtype not in (None, "Unigram"):
        return False
    vocab = model.get("vocab")
    unk_id = model.get("unk_id")
    if (
        not isinstance(vocab, list)
        or not vocab
        or not isinstance(unk_id, int)
        or not (0 <= unk_id < len(vocab))
        or bool(model.get("byte_fallback", False))
    ):
        return False

    norm = data.get("normalizer")
    if norm is not None and (
        not isinstance(norm, dict)
        or norm.get("type") != "Precompiled"
        or not isinstance(norm.get("precompiled_charsmap"), str)
    ):
        return False

    pt = data.get("pre_tokenizer")
    if not isinstance(pt, dict) or pt.get("type") != "Sequence":
        return False
    pts = pt.get("pretokenizers")
    if not isinstance(pts, list) or len(pts) != 2:
        return False
    if not isinstance(pts[0], dict) or pts[0].get("type") != "WhitespaceSplit":
        return False
    ok_ms, rep, scheme, split = _parse_metaspace_cfg(pts[1])
    if not ok_ms or rep != "\u2581" or scheme != "always" or not split:
        return False

    for entry in data.get("added_tokens") or ():
        if not isinstance(entry, dict):
            return False
        if (
            entry.get("single_word")
            or entry.get("lstrip")
            or entry.get("rstrip")
            or entry.get("normalized")
            or not isinstance(entry.get("id"), int)
            or not isinstance(entry.get("content"), str)
            or not entry["content"]
        ):
            return False

    pp_ok, _, _, _ = _parse_template_post_processor(data.get("post_processor"))
    return pp_ok


def is_supported_bpe_dict(data: dict[str, Any]) -> bool:
    """True when *data* matches the exact mmBERT BPE schema supported natively."""
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return False
    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not vocab or not isinstance(merges, list):
        return False
    if (
        model.get("dropout") is not None
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or bool(model.get("ignore_merges", False))
    ):
        return False

    ok_ms, rep, _scheme, _split = _parse_metaspace_cfg(data.get("pre_tokenizer"))
    if not ok_ms:
        return False

    norm = data.get("normalizer")
    if norm is not None and (
        not isinstance(norm, dict)
        or norm.get("type") != "Replace"
        or norm.get("pattern") != {"String": " "}
        or norm.get("content") != rep
    ):
        return False

    for entry in data.get("added_tokens") or ():
        if not isinstance(entry, dict):
            return False
        if (
            entry.get("single_word")
            or entry.get("rstrip")
            or entry.get("normalized")
            or not isinstance(entry.get("id"), int)
            or not isinstance(entry.get("content"), str)
            or not entry["content"]
        ):
            return False

    pp_ok, _, _, _ = _parse_template_post_processor(data.get("post_processor"))
    return pp_ok


# ---------------------------------------------------------------------------
# Binary builders (write once, mmap forever)
# ---------------------------------------------------------------------------


def _serialize_unigram_tokbin(data: dict[str, Any]) -> list[bytes]:
    """Serialize validated Unigram ``tokenizer.json`` dict into compact binary chunks."""
    model = data["model"]
    vocab = model["vocab"]
    unk_id = int(model["unk_id"])
    n_vocab = len(vocab)

    scores_arr = array("f", [0.0]) * n_vocab
    min_score = math.inf
    max_score = -math.inf
    pieces: list[tuple[str, int]] = []
    vocab_chunks: list[bytes] = []
    vocab_offsets = array("I", [0]) * (n_vocab + 1)
    cur_off = 0

    for tid, pair in enumerate(vocab):
        piece = str(pair[0])
        sc = float(pair[1])
        scores_arr[tid] = sc
        if sc < min_score:
            min_score = sc
        if sc > max_score:
            max_score = sc
        pieces.append((piece, tid))
        pb = piece.encode("utf-8")
        vocab_chunks.append(pb)
        cur_off += len(pb)
        vocab_offsets[tid + 1] = cur_off
    vocab_arena = b"".join(vocab_chunks)
    del vocab_chunks

    # Sort lexicographically by codepoints so the trie builds in one linear stack pass.
    pieces.sort(key=lambda x: x[0])

    node_tid: list[int] = [-1]
    node_ch: list[list[int]] = [[]]
    node_to: list[list[int]] = [[]]
    stack_ch: list[int] = []
    stack_nd: list[int] = [0]

    for piece, tid in pieces:
        plen = len(piece)
        common = 0
        slen = len(stack_ch)
        limit = plen if plen < slen else slen
        while common < limit and stack_ch[common] == ord(piece[common]):
            common += 1
        del stack_ch[common:]
        del stack_nd[common + 1 :]
        cur = stack_nd[-1]
        for idx in range(common, plen):
            o = ord(piece[idx])
            nxt = len(node_tid)
            node_tid.append(-1)
            node_ch.append([])
            node_to.append([])
            node_ch[cur].append(o)
            node_to[cur].append(nxt)
            stack_ch.append(o)
            stack_nd.append(nxt)
            cur = nxt
        # Keep the highest-scored piece if duplicate piece strings ever exist.
        if node_tid[cur] < 0 or scores_arr[tid] > scores_arr[node_tid[cur]]:
            node_tid[cur] = tid
    del pieces, stack_ch, stack_nd

    n_nodes = len(node_tid)
    n_internal = sum(1 for chs in node_ch if chs)
    remap = [0] * n_nodes
    int_idx = 0
    leaf_idx = n_internal
    for old in range(n_nodes):
        if node_ch[old]:
            remap[old] = int_idx
            int_idx += 1
        else:
            remap[old] = leaf_idx
            leaf_idx += 1

    csr_tid = array("i", [-1]) * n_nodes
    csr_row_ptr = array("I", [0]) * (n_internal + 1)
    n_edges = n_nodes - 1
    csr_edge_ch = array("I", [0]) * n_edges
    csr_edge_to = array("I", [0]) * n_edges

    int_old = [0] * n_internal
    for old in range(n_nodes):
        new = remap[old]
        csr_tid[new] = node_tid[old]
        if new < n_internal:
            int_old[new] = old

    edge_pos = 0
    for new in range(n_internal):
        old = int_old[new]
        csr_row_ptr[new] = edge_pos
        chs = node_ch[old]
        tos = node_to[old]
        for c, t in zip(chs, tos, strict=True):
            csr_edge_ch[edge_pos] = c
            csr_edge_to[edge_pos] = remap[t]
            edge_pos += 1
    csr_row_ptr[n_internal] = edge_pos
    del node_tid, node_ch, node_to, remap, int_old

    root_bmp = array("i", [-1]) * 65536
    if n_internal > 0:
        r0, r1 = csr_row_ptr[0], csr_row_ptr[1]
        for e in range(r0, r1):
            c = csr_edge_ch[e]
            if c < 65536:
                root_bmp[c] = csr_edge_to[e]

    pcm_raw = b""
    ascii_identity = 1
    norm = data.get("normalizer")
    if isinstance(norm, dict) and norm.get("type") == "Precompiled":
        pcm_raw = base64.b64decode(norm["precompiled_charsmap"])
        if len(pcm_raw) >= 4:
            trie_sz = struct.unpack_from("<I", pcm_raw, 0)[0]
            if (trie_sz & 3) == 0 and 4 + trie_sz <= len(pcm_raw):
                pcm_trie = struct.unpack_from(f"<{trie_sz // 4}I", pcm_raw, 4)
                tlen = len(pcm_trie)
                if tlen > 0:
                    u0 = pcm_trie[0]
                    root_off = (u0 >> 10) << ((u0 & (1 << 9)) >> 6)
                    for b in range(0x20, 0x7F):
                        np0 = root_off ^ b
                        if np0 < tlen and (pcm_trie[np0] & 0xFF) == b:
                            u1 = pcm_trie[np0]
                            if (u1 >> 8) & 1:
                                ascii_identity = 0
                                break

    meta = {
        "added_tokens": data.get("added_tokens") or [],
        "post_processor": data.get("post_processor"),
        "pre_tokenizer": data.get("pre_tokenizer"),
        "unk_id": unk_id,
        "n_vocab": n_vocab,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    b_varena = _pad4(vocab_arena)
    b_pcm = _pad4(pcm_raw)
    b_meta = _pad4(meta_bytes)

    header = struct.pack(
        _UNI_HEADER_FMT,
        _UNI_MAGIC,
        n_vocab,
        unk_id,
        n_nodes,
        n_internal,
        n_edges,
        len(vocab_arena),
        len(b_varena),
        len(pcm_raw),
        len(b_pcm),
        len(meta_bytes),
        len(b_meta),
        ascii_identity,
        float(min_score),
        float(max_score),
    )
    return [
        header,
        csr_row_ptr.tobytes(),
        csr_edge_ch.tobytes(),
        csr_edge_to.tobytes(),
        csr_tid.tobytes(),
        scores_arr.tobytes(),
        root_bmp.tobytes(),
        vocab_offsets.tobytes(),
        b_varena,
        b_pcm,
        b_meta,
    ]


def _serialize_bpe_tokbin(data: dict[str, Any]) -> list[bytes]:
    """Serialize validated BPE ``tokenizer.json`` dict into compact binary chunks."""
    model = data["model"]
    vocab: dict[str, int] = model["vocab"]
    merges = model["merges"]
    n_vocab = len(vocab)
    unk_token = model.get("unk_token")
    unk_id = int(vocab[unk_token]) if unk_token is not None and unk_token in vocab else -1
    byte_fallback = bool(model.get("byte_fallback", False))
    fuse_unk = bool(model.get("fuse_unk", False))

    id_to_str: list[str] = [""] * n_vocab
    bmp_char_to_id = array("i", [-1]) * 65536
    astral_pairs: list[tuple[int, int]] = []
    byte_fb = array("i", [-1]) * 256

    for tok, tid in vocab.items():
        if not (0 <= tid < n_vocab):
            raise ValueError(f"Non-contiguous BPE vocab id {tid} for vocab size {n_vocab}")
        id_to_str[tid] = tok
        if len(tok) == 1:
            o = ord(tok)
            if o < 65536:
                bmp_char_to_id[o] = tid
            else:
                astral_pairs.append((o, tid))
        elif byte_fallback and len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
            try:
                bv = int(tok[3:5], 16)
                if 0 <= bv < 256 and tok == f"<0x{bv:02X}>":
                    byte_fb[bv] = tid
            except ValueError:
                pass

    astral_pairs.sort(key=lambda x: x[0])
    astral_cp = array("I", (p[0] for p in astral_pairs))
    astral_id = array("i", (p[1] for p in astral_pairs))
    n_astral = len(astral_pairs)
    del astral_pairs

    vocab_chunks: list[bytes] = []
    vocab_offsets = array("I", [0]) * (n_vocab + 1)
    cur = 0
    for tid, tok in enumerate(id_to_str):
        b = tok.encode("utf-8")
        vocab_chunks.append(b)
        cur += len(b)
        vocab_offsets[tid + 1] = cur
    vocab_arena = b"".join(vocab_chunks)
    sorted_tids = sorted(range(n_vocab), key=vocab_chunks.__getitem__)
    vocab_sorted_ids = array("I", sorted_tids)
    del id_to_str, vocab_chunks, sorted_tids

    # Build CSR merges table grouped by left_id, sorted by right_id within each row.
    # Match Rust tokenizers HashMap::insert semantics: later duplicate merges overwrite earlier ones.
    seen_pairs: dict[int, tuple[int, int]] = {}
    for rank, entry in enumerate(merges):
        if isinstance(entry, list):
            a, b = entry[0], entry[1]
        else:
            a, b = entry.split(" ", 1)
        la = vocab.get(a)
        rb = vocab.get(b)
        mid = vocab.get(a + b)
        if la is None or rb is None or mid is None:
            continue
        pair_key = (la << 32) | rb
        seen_pairs[pair_key] = (rank, mid)

    sorted_keys = sorted(seen_pairs.keys())
    n_valid = len(sorted_keys)
    merge_row_ptr = array("I", [0]) * (n_vocab + 1)
    merge_right = array("I", [0]) * n_valid
    merge_rank = array("I", [0]) * n_valid
    merge_out = array("I", [0]) * n_valid

    row_counts = array("I", [0]) * n_vocab
    for idx, pk in enumerate(sorted_keys):
        la = pk >> 32
        rb = pk & 0xFFFFFFFF
        rk, mid = seen_pairs[pk]
        row_counts[la] += 1
        merge_right[idx] = rb
        merge_rank[idx] = rk
        merge_out[idx] = mid
    del seen_pairs, sorted_keys

    acc = 0
    for lid in range(n_vocab):
        merge_row_ptr[lid] = acc
        acc += row_counts[lid]
    merge_row_ptr[n_vocab] = acc
    del row_counts

    meta = {
        "added_tokens": data.get("added_tokens") or [],
        "normalizer": data.get("normalizer"),
        "pre_tokenizer": data.get("pre_tokenizer"),
        "post_processor": data.get("post_processor"),
        "unk_id": unk_id,
        "byte_fallback": byte_fallback,
        "fuse_unk": fuse_unk,
        "n_vocab": n_vocab,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    b_varena = _pad4(vocab_arena)
    b_meta = _pad4(meta_bytes)

    header = struct.pack(
        _BPE_HEADER_FMT,
        _BPE_MAGIC,
        n_vocab,
        n_valid,
        n_astral,
        len(vocab_arena),
        len(b_varena),
        len(meta_bytes),
        len(b_meta),
        unk_id & 0xFFFFFFFF,
        1 if byte_fallback else 0,
        1 if fuse_unk else 0,
        0,
        0,
        0,
        0,
    )
    return [
        header,
        bmp_char_to_id.tobytes(),
        astral_cp.tobytes(),
        astral_id.tobytes(),
        byte_fb.tobytes(),
        merge_row_ptr.tobytes(),
        merge_right.tobytes(),
        merge_rank.tobytes(),
        merge_out.tobytes(),
        vocab_offsets.tobytes(),
        vocab_sorted_ids.tobytes(),
        b_varena,
        b_meta,
    ]


# ---------------------------------------------------------------------------
# Compact Unigram Tokenizer (XLM-R)
# ---------------------------------------------------------------------------


class CompactUnigramTokenizer:
    """Bit-exact mmap-backed SentencePiece Unigram tokenizer (XLM-R)."""

    def __init__(self, source: Path | bytes) -> None:
        self._fh: Any = None
        self._mm: mmap.mmap | None = None
        self._views: list[memoryview] = []
        self._closed = False
        self._word_cache: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self._da_cache: dict[str, str | None] = {}

        if isinstance(source, Path):
            fh = source.open("rb")
            try:
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            except BaseException:
                fh.close()
                raise
            self._fh = fh
            self._mm = mm
            mv = memoryview(mm)
        else:
            mv = memoryview(source)
        self._views.append(mv)

        if len(mv) < _UNI_HEADER_SIZE:
            self.close()
            raise ValueError("Truncated Unigram tokbin header")

        (
            magic,
            n_vocab,
            unk_id,
            n_nodes,
            n_internal,
            n_edges,
            varena_len,
            varena_padded,
            pcm_len,
            pcm_padded,
            meta_len,
            meta_padded,
            flags,
            min_score,
            _max_score,
        ) = struct.unpack_from(_UNI_HEADER_FMT, mv, 0)

        if magic != _UNI_MAGIC:
            self.close()
            raise ValueError(f"Invalid Unigram tokbin magic: {magic!r}")

        expected = (
            _UNI_HEADER_SIZE
            + (n_internal + 1) * 4
            + n_edges * 8
            + n_nodes * 4
            + n_vocab * 4
            + 65536 * 4
            + (n_vocab + 1) * 4
            + varena_padded
            + pcm_padded
            + meta_padded
        )
        if len(mv) != expected:
            self.close()
            raise ValueError(f"Corrupt Unigram tokbin size {len(mv)} != {expected}")

        def _slice(
            start: int,
            nbytes: int,
            fmt: Literal["I", "i", "f"] | None = None,
        ) -> Any:
            view: Any = mv[start : start + nbytes]
            if fmt is not None:
                cview = view.cast(fmt)
                view.release()
                view = cview
            self._views.append(view)
            return view

        self.n_vocab = int(n_vocab)
        self.unk_id = int(unk_id)
        self.n_nodes = int(n_nodes)
        self.n_internal = int(n_internal)
        self.unk_score = float(min_score) - _UNK_PENALTY
        self._ascii_printable_identity = bool(flags & 1)

        off = _UNI_HEADER_SIZE
        sz = (n_internal + 1) * 4
        self._row_ptr = _slice(off, sz, "I")
        off += sz

        sz = n_edges * 4
        self._edge_ch = _slice(off, sz, "I")
        off += sz
        self._edge_to = _slice(off, sz, "I")
        off += sz

        sz = n_nodes * 4
        self._node_tid = _slice(off, sz, "i")
        off += sz

        sz = n_vocab * 4
        self._scores = _slice(off, sz, "f")
        off += sz

        sz = 65536 * 4
        self._root_bmp = _slice(off, sz, "i")
        off += sz

        sz = (n_vocab + 1) * 4
        self._vocab_off = _slice(off, sz, "I")
        off += sz

        self._vocab_arena = _slice(off, varena_len)
        off += varena_padded

        if pcm_len >= 4:
            trie_size = struct.unpack_from("<I", mv, off)[0]
            if (trie_size & 3) != 0 or 4 + trie_size > pcm_len:
                self.close()
                raise ValueError(f"Corrupt Precompiled trie_size {trie_size} for pcm_len {pcm_len}")
            self._pcm_trie: Any = _slice(off + 4, trie_size, "I")
            self._pcm_pool = bytes(mv[off + 4 + trie_size : off + pcm_len])
            self._pcm_tlen = len(self._pcm_trie)
        else:
            self._pcm_trie = None
            self._pcm_pool = b""
            self._pcm_tlen = 0
        off += pcm_padded

        self._meta: dict[str, Any] = json.loads(bytes(mv[off : off + meta_len]).decode("utf-8"))

        self._padding: dict[str, Any] | None = None
        self._truncation: dict[str, Any] | None = None

        added = self._meta.get("added_tokens") or []
        self._added_map: dict[str, int] = {}
        self._added_id_to_tok: dict[int, str] = {}
        self._extra_vocab_count = 0
        for a in added:
            content = str(a["content"])
            tid = int(a["id"])
            self._added_map[content] = tid
            self._added_id_to_tok[tid] = content
            if tid >= self.n_vocab:
                self._extra_vocab_count += 1
        if self._added_map:
            ordered = sorted(self._added_map.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile(
                "|".join(re.escape(k) for k in ordered)
            )
            first_chars = sorted({k[0] for k in ordered})
            self._added_trigger_re: re.Pattern[str] | None = re.compile(
                "[" + "".join(re.escape(c) for c in first_chars) + "]"
            )
        else:
            self._added_re = None
            self._added_trigger_re = None

        _ok, bos_id, eos_id, pair_mid = _parse_template_post_processor(
            self._meta.get("post_processor")
        )
        self._bos_id = bos_id
        self._eos_id = eos_id
        self._pair_mid_eos = pair_mid

        self._cache_lock = threading.Lock()
        self._word_cache_max = 16384
        self._da_cache_max = 4096

    @property
    def padding(self) -> dict[str, Any] | None:
        return dict(self._padding) if self._padding is not None else None

    @property
    def truncation(self) -> dict[str, Any] | None:
        return dict(self._truncation) if self._truncation is not None else None

    def enable_padding(self, **kwargs: Any) -> None:
        self._padding = dict(kwargs)

    def no_padding(self) -> None:
        self._padding = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        self._truncation = {"max_length": int(max_length), **kwargs}

    def no_truncation(self) -> None:
        self._truncation = None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self.n_vocab + self._extra_vocab_count if with_added_tokens else self.n_vocab

    def id_to_token(self, token_id: int) -> str | None:
        if 0 <= token_id < self.n_vocab:
            s = self._vocab_off[token_id]
            e = self._vocab_off[token_id + 1]
            return bytes(self._vocab_arena[s:e]).decode("utf-8")
        return self._added_id_to_tok.get(token_id)

    def token_to_id(self, token: str) -> int | None:
        hit = self._added_map.get(token)
        if hit is not None:
            return hit
        if not token or self.n_internal == 0:
            return None
        o0 = ord(token[0])
        if o0 < 65536:
            node = self._root_bmp[o0]
        else:
            r0, r1 = self._row_ptr[0], self._row_ptr[1]
            idx = bisect.bisect_left(self._edge_ch, o0, r0, r1)
            node = self._edge_to[idx] if (idx < r1 and self._edge_ch[idx] == o0) else -1
        if node < 0:
            return None
        for ch in token[1:]:
            if node >= self.n_internal:
                return None
            lo = self._row_ptr[node]
            hi = self._row_ptr[node + 1]
            o = ord(ch)
            idx = bisect.bisect_left(self._edge_ch, o, lo, hi)
            if idx < hi and self._edge_ch[idx] == o:
                node = self._edge_to[idx]
            else:
                return None
        tid = int(self._node_tid[node])
        return tid if tid >= 0 else None

    def _da_search(self, data: bytes) -> str | None:
        trie = self._pcm_trie
        if trie is None or self._pcm_tlen == 0:
            return None
        tlen = self._pcm_tlen
        node_pos = 0
        u = trie[0]
        offset = (u >> 10) << ((u & (1 << 9)) >> 6)
        node_pos ^= offset
        for b in data:
            if b == 0:
                break
            node_pos ^= b
            if node_pos >= tlen:
                break
            u = trie[node_pos]
            if (u & 0xFF) != b:
                break
            offset = (u >> 10) << ((u & (1 << 9)) >> 6)
            node_pos ^= offset
            if node_pos >= tlen:
                break
            # Exact Rust spm_precompiled::transform semantics: first (shortest) match wins!
            if (u >> 8) & 1:
                val = trie[node_pos] & 0x7FFFFFFF
                pool = self._pcm_pool
                end = pool.index(0, val)
                return pool[val:end].decode("utf-8")
        return None

    def _da_search_str(self, s: str) -> str | None:
        hit = self._da_cache.get(s, False)
        if hit is not False:
            return hit  # type: ignore[return-value]
        try:
            encoded = s.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise TypeError(
                "TextEncodeInput must be valid UTF-8 str (lone surrogates unsupported)"
            ) from exc
        res = self._da_search(encoded)
        if len(self._da_cache) < self._da_cache_max:
            with self._cache_lock:
                if len(self._da_cache) < self._da_cache_max:
                    self._da_cache[s] = res
        return res

    def _normalize_with_align(self, text: str) -> tuple[str, list[int] | None, list[int] | None]:
        """Exact replica of HF ``Precompiled`` normalizer + char alignments."""
        if self._pcm_trie is None:
            return text, None, None
        if self._ascii_printable_identity and _NON_PRINTABLE_ASCII_RE.search(text) is None:
            return text, None, None

        out_parts: list[str] = []
        chunks: list[tuple[str, int, bool]] = []
        all_1to1 = True
        n = len(text)
        i = 0
        da = self._da_search_str
        ascii_fast = self._ascii_printable_identity

        while i < n:
            if ascii_fast:
                m_asc = _SAFE_ASCII_RUN_RE.match(text, i)
                if m_asc is not None:
                    end = m_asc.end()
                    if end < n and _is_gcb_extend_or_spacing(text[end]):
                        end -= 1
                    if end > i:
                        piece = text[i:end]
                        out_parts.append(piece)
                        chunks.append((piece, end - i, True))
                        i = end
                        continue

            ch = text[i]
            j = i + 1
            if ch == "\r":
                if j < n and text[j] == "\n":
                    j += 1
            elif not _is_gcb_control(ch):
                while j < n and _is_gcb_extend_or_spacing(text[j]):
                    j += 1

            g = text[i:j]
            orig_len = j - i
            try:
                g_utf8_len = len(g.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise TypeError(
                    "TextEncodeInput must be valid UTF-8 str (lone surrogates unsupported)"
                ) from exc
            rep = da(g) if g_utf8_len < 6 else None
            if rep is not None:
                out_parts.append(rep)
                is_1 = orig_len == 1 and len(rep) == 1
                if not is_1:
                    all_1to1 = False
                chunks.append((rep, orig_len, is_1))
            elif orig_len == 1:
                out_parts.append(ch)
                chunks.append((ch, 1, True))
            else:
                for k in range(i, j):
                    c1 = text[k]
                    r1 = da(c1)
                    if r1 is None:
                        out_parts.append(c1)
                        chunks.append((c1, 1, True))
                    else:
                        out_parts.append(r1)
                        is_1 = len(r1) == 1
                        if not is_1:
                            all_1to1 = False
                        chunks.append((r1, 1, is_1))
            i = j

        norm = "".join(out_parts)
        if all_1to1:
            return norm, None, None

        changes: list[int] = []
        for rep, orig_len, is_1 in chunks:
            rl = len(rep)
            if is_1:
                changes.extend([0] * rl)
            elif rl == 0:
                if changes:
                    changes[-1] -= orig_len
            else:
                n_zero = orig_len if orig_len < rl else rl
                changes.extend([0] * n_zero)
                if rl > orig_len:
                    changes.extend([1] * (rl - orig_len))
                elif orig_len > rl:
                    changes[-1] -= orig_len - rl

        a_starts: list[int] = []
        a_ends: list[int] = []
        pos = 0
        prev_s = 0
        prev_e = 0
        for chg in changes:
            if chg == 1:
                a_starts.append(prev_s)
                a_ends.append(prev_e)
            elif chg == 0:
                prev_s = pos
                pos += 1
                prev_e = pos
                a_starts.append(prev_s)
                a_ends.append(prev_e)
            else:
                prev_s = pos
                prev_e = pos + 1
                pos += 1 - chg
                a_starts.append(prev_s)
                a_ends.append(prev_e)
        return norm, a_starts, a_ends

    def _viterbi_word(self, word: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached

        if _native_tok is not None:
            res = cast(
                tuple[tuple[int, ...], tuple[int, ...]],
                _native_tok.unigram_viterbi_word(
                    word,
                    self._row_ptr,
                    self._edge_ch,
                    self._edge_to,
                    self._node_tid,
                    self._scores,
                    self._root_bmp,
                    self.n_internal,
                    self.unk_id,
                    self.unk_score,
                ),
            )
            if len(self._word_cache) < self._word_cache_max and len(word) <= 64:
                with self._cache_lock:
                    if len(self._word_cache) < self._word_cache_max:
                        self._word_cache[word] = res
            return res

        n = len(word)
        best_score = [-math.inf] * (n + 1)
        best_prev = [0] * (n + 1)
        best_tid = [0] * (n + 1)
        best_score[0] = 0.0

        row_ptr = self._row_ptr
        edge_ch = self._edge_ch
        edge_to = self._edge_to
        node_tid = self._node_tid
        scores = self._scores
        root_bmp = self._root_bmp
        n_internal = self.n_internal
        unk_id = self.unk_id
        unk_score = self.unk_score
        r0 = row_ptr[0] if n_internal > 0 else 0
        r1 = row_ptr[1] if n_internal > 0 else 0
        bisect_left = bisect.bisect_left
        ords = [ord(c) for c in word]

        for i in range(n):
            base_sc = best_score[i]
            if base_sc == -math.inf:
                continue
            o0 = ords[i]
            if o0 < 65536:
                node = root_bmp[o0]
            else:
                idx = bisect_left(edge_ch, o0, r0, r1)
                node = edge_to[idx] if (idx < r1 and edge_ch[idx] == o0) else -1

            has_single = False
            if node >= 0:
                j = i + 1
                while True:
                    tid = node_tid[node]
                    if tid >= 0:
                        if j == i + 1:
                            has_single = True
                        sc = base_sc + scores[tid]
                        if sc > best_score[j]:
                            best_score[j] = sc
                            best_prev[j] = i
                            best_tid[j] = tid
                    if j >= n or node >= n_internal:
                        break
                    lo = row_ptr[node]
                    hi = row_ptr[node + 1]
                    oj = ords[j]
                    deg = hi - lo
                    if deg == 1:
                        if edge_ch[lo] == oj:
                            node = edge_to[lo]
                        else:
                            break
                    elif deg <= 8:
                        found = -1
                        for k in range(lo, hi):
                            ec = edge_ch[k]
                            if ec == oj:
                                found = edge_to[k]
                                break
                            if ec > oj:
                                break
                        if found < 0:
                            break
                        node = found
                    else:
                        idx = bisect_left(edge_ch, oj, lo, hi)
                        if idx < hi and edge_ch[idx] == oj:
                            node = edge_to[idx]
                        else:
                            break
                    j += 1

            if not has_single:
                sc = base_sc + unk_score
                if sc > best_score[i + 1]:
                    best_score[i + 1] = sc
                    best_prev[i + 1] = i
                    best_tid[i + 1] = unk_id

        rev_ids: list[int] = []
        rev_lens: list[int] = []
        cur = n
        while cur > 0:
            prev = best_prev[cur]
            tid = best_tid[cur]
            if tid == unk_id and rev_ids and rev_ids[-1] == unk_id:
                rev_lens[-1] += cur - prev
            else:
                rev_ids.append(tid)
                rev_lens.append(cur - prev)
            cur = prev
        rev_ids.reverse()
        rev_lens.reverse()
        res = (tuple(rev_ids), tuple(rev_lens))
        if len(self._word_cache) < self._word_cache_max and len(word) <= 64:
            with self._cache_lock:
                if len(self._word_cache) < self._word_cache_max:
                    self._word_cache[word] = res
        return res

    def _encode_segment(
        self,
        seg: str,
        base_off: int,
        out_ids: list[int],
        out_offs: list[tuple[int, int]],
    ) -> None:
        if not seg:
            return
        norm, a_starts, a_ends = self._normalize_with_align(seg)
        if not norm:
            return
        viterbi = self._viterbi_word
        if a_starts is None:
            for m in _RUST_NON_WS_RE.finditer(norm):
                ws = m.start()
                raw_w = m.group(0)
                if "\u2581" not in raw_w:
                    tids, tlens = viterbi("\u2581" + raw_w)
                    out_ids.extend(tids)
                    bws = base_off + ws
                    tlen0 = tlens[0]
                    if tlen0 == 1:
                        out_offs.append((bws, bws + 1))
                    else:
                        out_offs.append((bws, bws + tlen0 - 1))
                    cpos = tlen0
                    for idx in range(1, len(tlens)):
                        tl = tlens[idx]
                        out_offs.append((bws + cpos - 1, bws + cpos + tl - 1))
                        cpos += tl
                else:
                    # Metaspace(split=True, prepend_scheme='always') when literal '▁' survives normalization.
                    parts = raw_w.split("\u2581")
                    bws = base_off + ws
                    p0 = parts[0]
                    if p0:
                        tids, tlens = viterbi("\u2581" + p0)
                        out_ids.extend(tids)
                        tlen0 = tlens[0]
                        out_offs.append((bws, bws + (1 if tlen0 == 1 else tlen0 - 1)))
                        cpos = tlen0
                        for idx in range(1, len(tlens)):
                            tl = tlens[idx]
                            out_offs.append((bws + cpos - 1, bws + cpos + tl - 1))
                            cpos += tl
                        bws += len(p0)
                    for pidx in range(1, len(parts)):
                        part = parts[pidx]
                        tids, tlens = viterbi("\u2581" + part)
                        out_ids.extend(tids)
                        cpos = 0
                        for tl in tlens:
                            out_offs.append((bws + cpos, bws + cpos + tl))
                            cpos += tl
                        bws += 1 + len(part)
        else:
            assert a_ends is not None
            for m in _RUST_NON_WS_RE.finditer(norm):
                ws = m.start()
                raw_w = m.group(0)
                if "\u2581" not in raw_w:
                    tids, tlens = viterbi("\u2581" + raw_w)
                    out_ids.extend(tids)
                    tlen0 = tlens[0]
                    s0 = a_starts[ws]
                    e0 = a_ends[ws] if tlen0 == 1 else a_ends[ws + tlen0 - 2]
                    out_offs.append((base_off + s0, base_off + e0))
                    cpos = tlen0
                    for idx in range(1, len(tlens)):
                        tl = tlens[idx]
                        out_offs.append(
                            (
                                base_off + a_starts[ws + cpos - 1],
                                base_off + a_ends[ws + cpos + tl - 2],
                            )
                        )
                        cpos += tl
                else:
                    parts = raw_w.split("\u2581")
                    pos = ws
                    p0 = parts[0]
                    if p0:
                        tids, tlens = viterbi("\u2581" + p0)
                        out_ids.extend(tids)
                        tlen0 = tlens[0]
                        s0 = a_starts[pos]
                        e0 = a_ends[pos] if tlen0 == 1 else a_ends[pos + tlen0 - 2]
                        out_offs.append((base_off + s0, base_off + e0))
                        cpos = tlen0
                        for idx in range(1, len(tlens)):
                            tl = tlens[idx]
                            out_offs.append(
                                (
                                    base_off + a_starts[pos + cpos - 1],
                                    base_off + a_ends[pos + cpos + tl - 2],
                                )
                            )
                            cpos += tl
                        pos += len(p0)
                    for pidx in range(1, len(parts)):
                        part = parts[pidx]
                        tids, tlens = viterbi("\u2581" + part)
                        out_ids.extend(tids)
                        cpos = 0
                        for tl in tlens:
                            out_offs.append(
                                (
                                    base_off + a_starts[pos + cpos],
                                    base_off + a_ends[pos + cpos + tl - 1],
                                )
                            )
                            cpos += tl
                        pos += 1 + len(part)

    def _encode_raw(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        out_ids: list[int] = []
        out_offs: list[tuple[int, int]] = []
        if not text:
            return out_ids, out_offs
        if (
            self._added_re is not None
            and self._added_trigger_re is not None
            and self._added_trigger_re.search(text) is not None
        ):
            pos = 0
            amap = self._added_map
            for m in self._added_re.finditer(text):
                s, e = m.span()
                if s > pos:
                    self._encode_segment(text[pos:s], pos, out_ids, out_offs)
                out_ids.append(amap[m.group(0)])
                out_offs.append((s, e))
                pos = e
            if pos < len(text):
                self._encode_segment(text[pos:], pos, out_ids, out_offs)
        else:
            self._encode_segment(text, 0, out_ids, out_offs)
        return out_ids, out_offs

    def _encode_one(
        self,
        text: str,
        pair: str | None,
        *,
        add_special_tokens: bool,
        truncation: dict[str, Any] | None,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        max_len = (
            int(truncation["max_length"])
            if truncation is not None and truncation.get("max_length") is not None
            else None
        )
        strategy = (
            str(truncation.get("strategy", "longest_first")) if truncation else "longest_first"
        )
        direction = str(truncation.get("direction", "right")) if truncation else "right"

        ids_a, offs_a = self._encode_raw(text)
        has_sp = add_special_tokens and self._bos_id is not None and self._eos_id is not None
        if pair is None:
            if max_len is not None:
                ids_a, offs_a = _apply_truncation_single(
                    ids_a,
                    offs_a,
                    max_length=max_len,
                    n_special=2 if has_sp else 0,
                    direction=direction,
                )
            if has_sp:
                assert self._bos_id is not None and self._eos_id is not None
                ids = [self._bos_id, *ids_a, self._eos_id]
                offs = [(0, 0), *offs_a, (0, 0)]
                if max_len is not None and len(ids) > max_len:
                    ids = ids[:max_len]
                    offs = offs[:max_len]
                return ids, offs
            return ids_a, offs_a

        ids_b, offs_b = self._encode_raw(pair)
        n_sp = (2 + self._pair_mid_eos) if has_sp else 0
        if max_len is not None:
            ids_a, offs_a, ids_b, offs_b = _apply_truncation_pair(
                ids_a,
                offs_a,
                ids_b,
                offs_b,
                max_length=max_len,
                n_special=n_sp,
                strategy=strategy,
                direction=direction,
            )
        if has_sp:
            assert self._bos_id is not None and self._eos_id is not None
            mid_ids = [self._eos_id] * self._pair_mid_eos
            mid_offs = [(0, 0)] * self._pair_mid_eos
            ids = [self._bos_id, *ids_a, *mid_ids, *ids_b, self._eos_id]
            offs = [(0, 0), *offs_a, *mid_offs, *offs_b, (0, 0)]
            if max_len is not None and len(ids) > max_len:
                ids = ids[:max_len]
                offs = offs[:max_len]
            return ids, offs
        return ids_a + ids_b, offs_a + offs_b

    def encode_configured(
        self,
        sequence: Any,
        pair: Any = None,
        *,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        padding: dict[str, Any] | None = None,
        truncation: dict[str, Any] | None = None,
    ) -> CompactEncoding:
        if (
            is_pretokenized
            or not isinstance(sequence, str)
            or (pair is not None and not isinstance(pair, str))
        ):
            raise TypeError(
                "TextEncodeInput must be str (or tuple[str, str]); pretokenized inputs are unsupported"
            )
        ids, offs = self._encode_one(
            sequence, pair, add_special_tokens=add_special_tokens, truncation=truncation
        )
        return _finish_batch([ids], [offs], padding)[0]

    def encode_batch_configured(
        self,
        inputs: list[Any],
        *,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        padding: dict[str, Any] | None = None,
        truncation: dict[str, Any] | None = None,
    ) -> list[CompactEncoding]:
        if is_pretokenized:
            raise TypeError("TextEncodeInput: is_pretokenized=True is unsupported")
        raw_ids: list[list[int]] = []
        raw_offs: list[list[tuple[int, int]]] = []
        for item in inputs:
            if isinstance(item, str):
                ids, offs = self._encode_one(
                    item, None, add_special_tokens=add_special_tokens, truncation=truncation
                )
            elif (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], str)
            ):
                ids, offs = self._encode_one(
                    item[0], item[1], add_special_tokens=add_special_tokens, truncation=truncation
                )
            else:
                raise TypeError(
                    f"TextEncodeInput must be str or tuple[str, str], got {type(item).__name__}"
                )
            raw_ids.append(ids)
            raw_offs.append(offs)
        return _finish_batch(raw_ids, raw_offs, padding)

    def encode(
        self,
        sequence: Any,
        pair: Any = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> CompactEncoding:
        return self.encode_configured(
            sequence,
            pair,
            is_pretokenized=is_pretokenized,
            add_special_tokens=add_special_tokens,
            padding=self._padding,
            truncation=self._truncation,
        )

    def encode_batch(
        self,
        inputs: list[Any],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> list[CompactEncoding]:
        return self.encode_batch_configured(
            inputs,
            is_pretokenized=is_pretokenized,
            add_special_tokens=add_special_tokens,
            padding=self._padding,
            truncation=self._truncation,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._word_cache.clear()
        self._da_cache.clear()
        for attr in (
            "_row_ptr",
            "_edge_ch",
            "_edge_to",
            "_node_tid",
            "_scores",
            "_root_bmp",
            "_vocab_off",
            "_vocab_arena",
            "_pcm_trie",
        ):
            setattr(self, attr, None)
        while self._views:
            mv = self._views.pop()
            with contextlib.suppress(Exception):
                mv.release()
        if self._mm is not None:
            with contextlib.suppress(Exception):
                self._mm.close()
            self._mm = None
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        # Not contextlib.suppress: at exit the module's names are gone before the object.
        try:  # noqa: SIM105
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass


# ---------------------------------------------------------------------------
# Compact BPE Tokenizer (mmBERT)
# ---------------------------------------------------------------------------


class CompactBPETokenizer:
    """Bit-exact mmap-backed BPE tokenizer (mmBERT 256k vocab / 580k merges)."""

    def __init__(self, source: Path | bytes) -> None:
        self._fh: Any = None
        self._mm: mmap.mmap | None = None
        self._views: list[memoryview] = []
        self._closed = False
        self._word_cache: dict[str, tuple[tuple[int, ...], tuple[tuple[int, int], ...]]] = {}

        if isinstance(source, Path):
            fh = source.open("rb")
            try:
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            except BaseException:
                fh.close()
                raise
            self._fh = fh
            self._mm = mm
            mv = memoryview(mm)
        else:
            mv = memoryview(source)
        self._views.append(mv)

        if len(mv) < _BPE_HEADER_SIZE:
            self.close()
            raise ValueError("Truncated BPE tokbin header")

        (
            magic,
            n_vocab,
            n_merges,
            n_astral,
            varena_len,
            varena_padded,
            meta_len,
            meta_padded,
            unk_u32,
            bf_flag,
            fu_flag,
            _r0,
            _r1,
            _r2,
            _r3,
        ) = struct.unpack_from(_BPE_HEADER_FMT, mv, 0)

        if magic != _BPE_MAGIC:
            self.close()
            raise ValueError(f"Invalid BPE tokbin magic: {magic!r}")

        expected = (
            _BPE_HEADER_SIZE
            + 65536 * 4
            + n_astral * 8
            + 256 * 4
            + (n_vocab + 1) * 4
            + n_merges * 12
            + (n_vocab + 1) * 4
            + n_vocab * 4
            + varena_padded
            + meta_padded
        )
        if len(mv) != expected:
            self.close()
            raise ValueError(f"Corrupt BPE tokbin size {len(mv)} != {expected}")

        def _slice(
            start: int,
            nbytes: int,
            fmt: Literal["I", "i", "f"] | None = None,
        ) -> Any:
            view: Any = mv[start : start + nbytes]
            if fmt is not None:
                cview = view.cast(fmt)
                view.release()
                view = cview
            self._views.append(view)
            return view

        self.n_vocab = int(n_vocab)
        self.n_merges = int(n_merges)
        self.n_astral = int(n_astral)
        self.unk_id = int(unk_u32) if unk_u32 != 0xFFFFFFFF else -1
        self.byte_fallback = bool(bf_flag)
        self.fuse_unk = bool(fu_flag)

        off = _BPE_HEADER_SIZE
        sz = 65536 * 4
        self._bmp = _slice(off, sz, "i")
        off += sz

        sz = n_astral * 4
        self._astral_cp = _slice(off, sz, "I")
        off += sz
        self._astral_id = _slice(off, sz, "i")
        off += sz

        sz = 256 * 4
        self._byte_fb = _slice(off, sz, "i")
        off += sz

        sz = (n_vocab + 1) * 4
        self._merge_row_ptr = _slice(off, sz, "I")
        off += sz

        sz = n_merges * 4
        self._merge_right = _slice(off, sz, "I")
        off += sz
        self._merge_rank = _slice(off, sz, "I")
        off += sz
        self._merge_out = _slice(off, sz, "I")
        off += sz

        sz = (n_vocab + 1) * 4
        self._vocab_off = _slice(off, sz, "I")
        off += sz

        sz = n_vocab * 4
        self._vocab_sorted_ids = _slice(off, sz, "I")
        off += sz

        self._vocab_arena = _slice(off, varena_len)
        off += varena_padded

        self._meta: dict[str, Any] = json.loads(bytes(mv[off : off + meta_len]).decode("utf-8"))

        self._padding: dict[str, Any] | None = None
        self._truncation: dict[str, Any] | None = None

        _ok_ms, rep, scheme, split = _parse_metaspace_cfg(self._meta.get("pre_tokenizer"))
        self._rep_char = rep
        self._prepend_scheme = scheme
        self._split_meta = split

        added = self._meta.get("added_tokens") or []
        self._added_map: dict[str, tuple[int, bool]] = {}
        self._added_id_to_tok: dict[int, str] = {}
        self._extra_vocab_count = 0
        for a in added:
            content = str(a["content"])
            tid = int(a["id"])
            lstrip = bool(a.get("lstrip", False))
            self._added_map[content] = (tid, lstrip)
            self._added_id_to_tok[tid] = content
            if tid >= self.n_vocab:
                self._extra_vocab_count += 1

        if self._added_map:
            ordered = sorted(self._added_map.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile(
                "|".join(re.escape(k) for k in ordered)
            )
            first_chars = sorted({k[0] for k in ordered})
            self._added_trigger_re: re.Pattern[str] | None = re.compile(
                "[" + "".join(re.escape(c) for c in first_chars) + "]"
            )
        else:
            self._added_re = None
            self._added_trigger_re = None

        _ok_pp, bos_id, eos_id, pair_mid = _parse_template_post_processor(
            self._meta.get("post_processor")
        )
        self._bos_id = bos_id
        self._eos_id = eos_id
        self._pair_mid_eos = pair_mid

        self._cache_lock = threading.Lock()
        self._word_cache_max = 32768

    @property
    def padding(self) -> dict[str, Any] | None:
        return dict(self._padding) if self._padding is not None else None

    @property
    def truncation(self) -> dict[str, Any] | None:
        return dict(self._truncation) if self._truncation is not None else None

    def enable_padding(self, **kwargs: Any) -> None:
        self._padding = dict(kwargs)

    def no_padding(self) -> None:
        self._padding = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        self._truncation = {"max_length": int(max_length), **kwargs}

    def no_truncation(self) -> None:
        self._truncation = None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self.n_vocab + self._extra_vocab_count if with_added_tokens else self.n_vocab

    def id_to_token(self, token_id: int) -> str | None:
        if 0 <= token_id < self.n_vocab:
            s = self._vocab_off[token_id]
            e = self._vocab_off[token_id + 1]
            return bytes(self._vocab_arena[s:e]).decode("utf-8")
        return self._added_id_to_tok.get(token_id)

    def token_to_id(self, token: str) -> int | None:
        hit = self._added_map.get(token)
        if hit is not None:
            return hit[0]
        if len(token) == 1:
            o = ord(token)
            if o < 65536:
                v = int(self._bmp[o])
                return v if v >= 0 else None
        target = token.encode("utf-8")
        arena = self._vocab_arena
        voff = self._vocab_off
        sids = self._vocab_sorted_ids
        lo, hi = 0, self.n_vocab
        while lo < hi:
            mid = (lo + hi) >> 1
            tid = sids[mid]
            cur = bytes(arena[voff[tid] : voff[tid + 1]])
            if cur < target:
                lo = mid + 1
            elif cur > target:
                hi = mid
            else:
                return int(tid)
        return None

    def _lookup_merge(self, left_id: int, right_id: int) -> tuple[int, int] | None:
        lo = self._merge_row_ptr[left_id]
        hi = self._merge_row_ptr[left_id + 1]
        if lo == hi:
            return None
        mr = self._merge_right
        deg = hi - lo
        if deg == 1:
            if mr[lo] == right_id:
                return self._merge_rank[lo], self._merge_out[lo]
            return None
        if deg <= 8:
            for k in range(lo, hi):
                v = mr[k]
                if v == right_id:
                    return self._merge_rank[k], self._merge_out[k]
                if v > right_id:
                    return None
            return None
        idx = bisect.bisect_left(mr, right_id, lo, hi)
        if idx < hi and mr[idx] == right_id:
            return self._merge_rank[idx], self._merge_out[idx]
        return None

    def _bpe_word(self, piece: str) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        cached = self._word_cache.get(piece)
        if cached is not None:
            return cached

        syms: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        bmp = self._bmp
        acp = self._astral_cp
        aid = self._astral_id
        n_astral = self.n_astral
        bfb = self._byte_fb
        bf_on = self.byte_fallback
        fu_on = self.fuse_unk
        unk_id = self.unk_id
        bisect_left = bisect.bisect_left

        for idx, ch in enumerate(piece):
            o = ord(ch)
            if o < 65536:
                tid = bmp[o]
            else:
                ai = bisect_left(acp, o, 0, n_astral)
                tid = aid[ai] if (ai < n_astral and acp[ai] == o) else -1
            if tid >= 0:
                syms.append(tid)
                starts.append(idx)
                ends.append(idx + 1)
            elif bf_on:
                try:
                    raw_b = ch.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise TypeError(
                        "TextEncodeInput must be valid UTF-8 str (lone surrogates unsupported)"
                    ) from exc
                # Match Rust tokenizers byte_fallback: all-or-nothing per character!
                btids = [bfb[b] for b in raw_b]
                if all(t >= 0 for t in btids):
                    for btid in btids:
                        syms.append(btid)
                        starts.append(idx)
                        ends.append(idx + 1)
                elif unk_id >= 0:
                    if fu_on and syms and syms[-1] == unk_id:
                        ends[-1] = idx + 1
                    else:
                        syms.append(unk_id)
                        starts.append(idx)
                        ends.append(idx + 1)
            elif unk_id >= 0:
                if fu_on and syms and syms[-1] == unk_id:
                    ends[-1] = idx + 1
                else:
                    syms.append(unk_id)
                    starts.append(idx)
                    ends.append(idx + 1)

        m = len(syms)
        if m <= 1:
            res = (tuple(syms), tuple(zip(starts, ends, strict=True)))
            if len(self._word_cache) < self._word_cache_max and len(piece) <= 64:
                with self._cache_lock:
                    if len(self._word_cache) < self._word_cache_max:
                        self._word_cache[piece] = res
            return res

        if _native_tok is not None:
            res = cast(
                tuple[tuple[int, ...], tuple[tuple[int, int], ...]],
                _native_tok.bpe_merge_word(
                    syms,
                    starts,
                    ends,
                    self._merge_row_ptr,
                    self._merge_right,
                    self._merge_rank,
                    self._merge_out,
                ),
            )
            if len(self._word_cache) < self._word_cache_max and len(piece) <= 64:
                with self._cache_lock:
                    if len(self._word_cache) < self._word_cache_max:
                        self._word_cache[piece] = res
            return res

        mrp = self._merge_row_ptr
        mr = self._merge_right
        mrk = self._merge_rank
        mo = self._merge_out
        inf_rank = 0x7FFFFFFF

        if m <= 48:
            p_rank = [inf_rank] * (m - 1)
            p_out = [0] * (m - 1)
            for i in range(m - 1):
                lid = syms[i]
                rid = syms[i + 1]
                lo = mrp[lid]
                hi = mrp[lid + 1]
                if lo < hi:
                    deg = hi - lo
                    if deg == 1:
                        if mr[lo] == rid:
                            p_rank[i] = mrk[lo]
                            p_out[i] = mo[lo]
                    elif deg <= 8:
                        for k in range(lo, hi):
                            v = mr[k]
                            if v == rid:
                                p_rank[i] = mrk[k]
                                p_out[i] = mo[k]
                                break
                            if v > rid:
                                break
                    else:
                        j = bisect_left(mr, rid, lo, hi)
                        if j < hi and mr[j] == rid:
                            p_rank[i] = mrk[j]
                            p_out[i] = mo[j]

            while len(syms) > 1:
                best_r = inf_rank
                best_i = -1
                for i, r in enumerate(p_rank):
                    if r < best_r:
                        best_r = r
                        best_i = i
                if best_i < 0:
                    break
                syms[best_i] = p_out[best_i]
                ends[best_i] = ends[best_i + 1]
                del syms[best_i + 1]
                del starts[best_i + 1]
                del ends[best_i + 1]
                del p_rank[best_i]
                del p_out[best_i]
                cur_n = len(syms)
                for nb in (best_i - 1, best_i):
                    if 0 <= nb < cur_n - 1:
                        lid = syms[nb]
                        rid = syms[nb + 1]
                        lo = mrp[lid]
                        hi = mrp[lid + 1]
                        found_r = inf_rank
                        found_o = 0
                        if lo < hi:
                            deg = hi - lo
                            if deg == 1:
                                if mr[lo] == rid:
                                    found_r = mrk[lo]
                                    found_o = mo[lo]
                            elif deg <= 8:
                                for k in range(lo, hi):
                                    v = mr[k]
                                    if v == rid:
                                        found_r = mrk[k]
                                        found_o = mo[k]
                                        break
                                    if v > rid:
                                        break
                            else:
                                j = bisect_left(mr, rid, lo, hi)
                                if j < hi and mr[j] == rid:
                                    found_r = mrk[j]
                                    found_o = mo[j]
                        p_rank[nb] = found_r
                        p_out[nb] = found_o
            res = (tuple(syms), tuple(zip(starts, ends, strict=True)))
        else:
            prev = list(range(-1, m - 1))
            nxt = list(range(1, m)) + [-1]
            alive = [True] * m
            heap: list[tuple[int, int, int, int]] = []
            lookup = self._lookup_merge
            for i in range(m - 1):
                hit = lookup(syms[i], syms[i + 1])
                if hit is not None:
                    heap.append((hit[0], i, i + 1, hit[1]))
            heapq.heapify(heap)
            while heap:
                rk, li, ri, mid = heapq.heappop(heap)
                if not alive[li] or not alive[ri] or nxt[li] != ri:
                    continue
                hit_check = lookup(syms[li], syms[ri])
                if hit_check is None or hit_check[0] != rk:
                    continue
                syms[li] = mid
                ends[li] = ends[ri]
                alive[ri] = False
                nri = nxt[ri]
                nxt[li] = nri
                if nri != -1:
                    prev[nri] = li
                    h2 = lookup(syms[li], syms[nri])
                    if h2 is not None:
                        heapq.heappush(heap, (h2[0], li, nri, h2[1]))
                pli = prev[li]
                if pli != -1:
                    h1 = lookup(syms[pli], syms[li])
                    if h1 is not None:
                        heapq.heappush(heap, (h1[0], pli, li, h1[1]))
            out_s: list[int] = []
            out_sp: list[tuple[int, int]] = []
            idx = 0
            while idx != -1:
                out_s.append(syms[idx])
                out_sp.append((starts[idx], ends[idx]))
                idx = nxt[idx]
            res = (tuple(out_s), tuple(out_sp))

        if len(self._word_cache) < self._word_cache_max and len(piece) <= 64:
            with self._cache_lock:
                if len(self._word_cache) < self._word_cache_max:
                    self._word_cache[piece] = res
        return res

    def _encode_segment(
        self,
        seg: str,
        base_off: int,
        out_ids: list[int],
        out_offs: list[tuple[int, int]],
    ) -> None:
        if not seg:
            return
        rep = self._rep_char
        # Metaspace always replaces ASCII space with replacement (idempotent if
        # Replace(" " -> rep) normalizer already ran).
        norm = seg.replace(" ", rep)
        bpe = self._bpe_word
        should_prepend = self._prepend_scheme == "always" or (
            self._prepend_scheme == "first" and base_off == 0
        )

        if not self._split_meta:
            synth = should_prepend and not norm.startswith(rep)
            piece = (rep + norm) if synth else norm
            tids, spans = bpe(piece)
            out_ids.extend(tids)
            if synth:
                for s, e in spans:
                    out_offs.append(
                        (base_off + (s - 1 if s > 0 else 0), base_off + (e - 1 if e > 1 else 1))
                    )
            else:
                for s, e in spans:
                    out_offs.append((base_off + s, base_off + e))
            return

        parts = norm.split(rep)
        pos = base_off
        p0 = parts[0]
        if p0:
            piece = (rep + p0) if should_prepend else p0
            tids, spans = bpe(piece)
            out_ids.extend(tids)
            if should_prepend:
                for s, e in spans:
                    out_offs.append((pos + (s - 1 if s > 0 else 0), pos + (e - 1 if e > 1 else 1)))
            else:
                for s, e in spans:
                    out_offs.append((pos + s, pos + e))
            pos += len(p0)

        for idx in range(1, len(parts)):
            part = parts[idx]
            tids, spans = bpe(rep + part)
            out_ids.extend(tids)
            for s, e in spans:
                out_offs.append((pos + s, pos + e))
            pos += 1 + len(part)

    def _encode_raw(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        out_ids: list[int] = []
        out_offs: list[tuple[int, int]] = []
        if not text:
            return out_ids, out_offs
        if (
            self._added_re is not None
            and self._added_trigger_re is not None
            and self._added_trigger_re.search(text) is not None
        ):
            raw_matches: list[tuple[int, int, int, bool]] = []
            amap = self._added_map
            for m in self._added_re.finditer(text):
                s, e = m.span()
                tid, lstrip = amap[m.group(0)]
                raw_matches.append((s, e, tid, lstrip))
            if not raw_matches:
                self._encode_segment(text, 0, out_ids, out_offs)
                return out_ids, out_offs
            pos = 0
            for s, e, tid, lstrip in raw_matches:
                if lstrip:
                    while s > pos and _is_rust_whitespace(text[s - 1]):
                        s -= 1
                if s > pos:
                    self._encode_segment(text[pos:s], pos, out_ids, out_offs)
                out_ids.append(tid)
                out_offs.append((s, e))
                pos = e
            if pos < len(text):
                self._encode_segment(text[pos:], pos, out_ids, out_offs)
        else:
            self._encode_segment(text, 0, out_ids, out_offs)
        return out_ids, out_offs

    def _encode_one(
        self,
        text: str,
        pair: str | None,
        *,
        add_special_tokens: bool,
        truncation: dict[str, Any] | None,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        max_len = (
            int(truncation["max_length"])
            if truncation is not None and truncation.get("max_length") is not None
            else None
        )
        strategy = (
            str(truncation.get("strategy", "longest_first")) if truncation else "longest_first"
        )
        direction = str(truncation.get("direction", "right")) if truncation else "right"

        ids_a, offs_a = self._encode_raw(text)
        has_sp = add_special_tokens and self._bos_id is not None and self._eos_id is not None
        if pair is None:
            if max_len is not None:
                ids_a, offs_a = _apply_truncation_single(
                    ids_a,
                    offs_a,
                    max_length=max_len,
                    n_special=2 if has_sp else 0,
                    direction=direction,
                )
            if has_sp:
                assert self._bos_id is not None and self._eos_id is not None
                ids = [self._bos_id, *ids_a, self._eos_id]
                offs = [(0, 0), *offs_a, (0, 0)]
                if max_len is not None and len(ids) > max_len:
                    ids = ids[:max_len]
                    offs = offs[:max_len]
                return ids, offs
            return ids_a, offs_a

        ids_b, offs_b = self._encode_raw(pair)
        n_sp = (2 + self._pair_mid_eos) if has_sp else 0
        if max_len is not None:
            ids_a, offs_a, ids_b, offs_b = _apply_truncation_pair(
                ids_a,
                offs_a,
                ids_b,
                offs_b,
                max_length=max_len,
                n_special=n_sp,
                strategy=strategy,
                direction=direction,
            )
        if has_sp:
            assert self._bos_id is not None and self._eos_id is not None
            mid_ids = [self._eos_id] * self._pair_mid_eos
            mid_offs = [(0, 0)] * self._pair_mid_eos
            ids = [self._bos_id, *ids_a, *mid_ids, *ids_b, self._eos_id]
            offs = [(0, 0), *offs_a, *mid_offs, *offs_b, (0, 0)]
            if max_len is not None and len(ids) > max_len:
                ids = ids[:max_len]
                offs = offs[:max_len]
            return ids, offs
        return ids_a + ids_b, offs_a + offs_b

    def encode_configured(
        self,
        sequence: Any,
        pair: Any = None,
        *,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        padding: dict[str, Any] | None = None,
        truncation: dict[str, Any] | None = None,
    ) -> CompactEncoding:
        if (
            is_pretokenized
            or not isinstance(sequence, str)
            or (pair is not None and not isinstance(pair, str))
        ):
            raise TypeError(
                "TextEncodeInput must be str (or tuple[str, str]); pretokenized inputs are unsupported"
            )
        ids, offs = self._encode_one(
            sequence, pair, add_special_tokens=add_special_tokens, truncation=truncation
        )
        return _finish_batch([ids], [offs], padding)[0]

    def encode_batch_configured(
        self,
        inputs: list[Any],
        *,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        padding: dict[str, Any] | None = None,
        truncation: dict[str, Any] | None = None,
    ) -> list[CompactEncoding]:
        if is_pretokenized:
            raise TypeError("TextEncodeInput: is_pretokenized=True is unsupported")
        raw_ids: list[list[int]] = []
        raw_offs: list[list[tuple[int, int]]] = []
        for item in inputs:
            if isinstance(item, str):
                ids, offs = self._encode_one(
                    item, None, add_special_tokens=add_special_tokens, truncation=truncation
                )
            elif (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], str)
            ):
                ids, offs = self._encode_one(
                    item[0], item[1], add_special_tokens=add_special_tokens, truncation=truncation
                )
            else:
                raise TypeError(
                    f"TextEncodeInput must be str or tuple[str, str], got {type(item).__name__}"
                )
            raw_ids.append(ids)
            raw_offs.append(offs)
        return _finish_batch(raw_ids, raw_offs, padding)

    def encode(
        self,
        sequence: Any,
        pair: Any = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> CompactEncoding:
        return self.encode_configured(
            sequence,
            pair,
            is_pretokenized=is_pretokenized,
            add_special_tokens=add_special_tokens,
            padding=self._padding,
            truncation=self._truncation,
        )

    def encode_batch(
        self,
        inputs: list[Any],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> list[CompactEncoding]:
        return self.encode_batch_configured(
            inputs,
            is_pretokenized=is_pretokenized,
            add_special_tokens=add_special_tokens,
            padding=self._padding,
            truncation=self._truncation,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._word_cache.clear()
        for attr in (
            "_bmp",
            "_astral_cp",
            "_astral_id",
            "_byte_fb",
            "_merge_row_ptr",
            "_merge_right",
            "_merge_rank",
            "_merge_out",
            "_vocab_off",
            "_vocab_sorted_ids",
            "_vocab_arena",
        ):
            setattr(self, attr, None)
        while self._views:
            mv = self._views.pop()
            with contextlib.suppress(Exception):
                mv.release()
        if self._mm is not None:
            with contextlib.suppress(Exception):
                self._mm.close()
            self._mm = None
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        # Not contextlib.suppress: at exit the module's names are gone before the object.
        try:  # noqa: SIM105
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass


# ---------------------------------------------------------------------------
# High-level cached loaders
# ---------------------------------------------------------------------------


def _tokbin_cache_path(cache_dir: Path | None, kind: str, cache_key: str) -> Path | None:
    if cache_dir is None:
        return None
    magic = _UNI_MAGIC.decode("ascii") if kind == "uni" else _BPE_MAGIC.decode("ascii")
    digest = hashlib.sha256(f"{magic}|{cache_key}".encode()).hexdigest()[:24]
    return cache_dir / f"tokbin_{kind}_{digest}.bin"


def open_or_build_compact_bpe(
    *,
    cache_key: str,
    cache_dir: Path | None,
    load_base_dict: Any,
    use_disk_cache: bool = True,
) -> CompactBPETokenizer | None:
    """Open an mmap'd ``CompactBPETokenizer``, building its ``.tokbin`` on first use.

    ``load_base_dict`` is a zero-arg callable returning the canonical parsed
    ``tokenizer.json`` dict; it is only invoked on a cold ``.tokbin`` miss!
    Returns ``None`` when compact tokenizers are disabled or the schema is
    unsupported (callers fall back to Rust ``tokenizers``).
    """
    if not compact_tokenizer_enabled():
        return None

    dest = _tokbin_cache_path(cache_dir, "bpe", cache_key) if use_disk_cache else None
    if dest is not None and dest.is_file():
        try:
            return CompactBPETokenizer(dest)
        except (OSError, ValueError):
            logger.debug("Rebuilding invalid compact BPE cache %s", dest, exc_info=True)
            with contextlib.suppress(OSError):
                dest.unlink()

    lock_key = str(dest) if dest is not None else f"mem:bpe:{cache_key}"
    with _build_lock_for(lock_key):
        if dest is not None and dest.is_file():
            try:
                return CompactBPETokenizer(dest)
            except (OSError, ValueError):
                with contextlib.suppress(OSError):
                    dest.unlink()

        base_data = load_base_dict()
        if not isinstance(base_data, dict) or not is_supported_bpe_dict(base_data):
            return None

        try:
            chunks = _serialize_bpe_tokbin(base_data)
        except Exception:  # noqa: BLE001 — fail closed to Rust tokenizers
            logger.debug("Compact BPE build failed; falling back to Rust tokenizers", exc_info=True)
            return None
        finally:
            base_data = None

        if dest is not None:
            try:
                _atomic_write_bytes(dest, chunks)
                tok = CompactBPETokenizer(dest)
            except OSError:
                logger.debug("Disk write/mmap failed for %s; using in-memory compact BPE", dest)
                raw = b"".join(chunks)
                chunks.clear()
                gc.collect()
                release_free_heap(min_interval=0.0)
                return CompactBPETokenizer(raw)
            chunks.clear()
            gc.collect()
            release_free_heap(min_interval=0.0)
            return tok
        raw = b"".join(chunks)
        chunks.clear()
        gc.collect()
        release_free_heap(min_interval=0.0)
        return CompactBPETokenizer(raw)


def open_or_build_compact_unigram(
    tok_json_path: Path,
    *,
    cache_dir: Path | None,
    use_disk_cache: bool = True,
) -> CompactUnigramTokenizer | None:
    """Open an mmap'd ``CompactUnigramTokenizer`` for *tok_json_path*, or ``None``."""
    if not compact_tokenizer_enabled() or not tok_json_path.is_file():
        return None

    resolved = tok_json_path.resolve()
    try:
        st = resolved.stat()
    except OSError:
        return None

    # Content key: fast 0-I/O for HF content-addressed blobs, else blake2b of file.
    name = resolved.name
    hex_chars = frozenset("0123456789abcdefABCDEF")
    if len(name) in (40, 64) and all(ch in hex_chars for ch in name):
        cache_key = f"blob:{name.lower()}:{st.st_size}"
    else:
        h = hashlib.blake2b(digest_size=16)
        h.update(str(st.st_size).encode())
        with resolved.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(block)
        cache_key = f"file:{st.st_size}:{h.hexdigest()}"

    dest = _tokbin_cache_path(cache_dir, "uni", cache_key) if use_disk_cache else None
    if dest is not None and dest.is_file():
        try:
            return CompactUnigramTokenizer(dest)
        except (OSError, ValueError):
            logger.debug("Rebuilding invalid compact Unigram cache %s", dest, exc_info=True)
            with contextlib.suppress(OSError):
                dest.unlink()

    lock_key = str(dest) if dest is not None else f"mem:uni:{cache_key}"
    with _build_lock_for(lock_key):
        if dest is not None and dest.is_file():
            try:
                return CompactUnigramTokenizer(dest)
            except (OSError, ValueError):
                with contextlib.suppress(OSError):
                    dest.unlink()

        try:
            from bibr.utils.json_fast import loads_bytes

            data = loads_bytes(resolved.read_bytes())
        except Exception:  # noqa: BLE001
            return None

        if not isinstance(data, dict) or not is_supported_unigram_dict(data):
            return None

        try:
            chunks = _serialize_unigram_tokbin(data)
        except Exception:  # noqa: BLE001 — fail closed to Rust tokenizers
            logger.debug(
                "Compact Unigram build failed; falling back to Rust tokenizers", exc_info=True
            )
            return None
        finally:
            data = None

        if dest is not None:
            try:
                _atomic_write_bytes(dest, chunks)
                tok = CompactUnigramTokenizer(dest)
            except OSError:
                logger.debug("Disk write/mmap failed for %s; using in-memory compact Unigram", dest)
                raw = b"".join(chunks)
                chunks.clear()
                gc.collect()
                release_free_heap(min_interval=0.0)
                return CompactUnigramTokenizer(raw)
            chunks.clear()
            gc.collect()
            release_free_heap(min_interval=0.0)
            return tok
        raw = b"".join(chunks)
        chunks.clear()
        gc.collect()
        release_free_heap(min_interval=0.0)
        return CompactUnigramTokenizer(raw)

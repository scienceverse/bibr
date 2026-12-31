"""Tests for bibr.utils.compact_tokenizer — bit-exact Unigram & BPE parity, cache hygiene, fallback."""

from __future__ import annotations

import base64
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, Unigram, WordPiece
from tokenizers.normalizers import Precompiled, Replace
from tokenizers.pre_tokenizers import Metaspace, Sequence, Whitespace, WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from bibr.utils import compact_tokenizer as ct
from bibr.utils import onnx_tokenizer as ot


def _make_bpe_json(
    path: Path,
    *,
    with_replace_norm: bool = True,
    byte_fallback: bool = True,
    fuse_unk: bool = True,
    prepend_scheme: str = "always",
    split: bool = True,
    extra_sep: bool = False,
) -> Path:
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<mask>": 4,
        "\u2581": 5,
        "a": 6,
        "b": 7,
        "c": 8,
        "h": 9,
        "e": 10,
        "l": 11,
        "o": 12,
        "w": 13,
        "r": 14,
        "d": 15,
        "\t": 16,
        "\n": 17,
        "\u2581a": 18,
        "\u2581b": 19,
        "he": 20,
        "ll": 21,
        "aa": 22,
        "ab": 23,
        "ba": 24,
        "aaa": 25,
        "\u2581he": 26,
        "lo": 27,
        "\u2581hello": 28,
        "\n\n": 29,
        "<table>": 30,
    }
    if byte_fallback:
        nxt = len(vocab)
        for b in range(256):
            if b == 9:
                continue  # mirrors mmBERT's missing <0x09>
            vocab[f"<0x{b:02X}>"] = nxt
            nxt += 1

    merges = [
        ("\u2581", "a"),
        ("\u2581", "b"),
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("aa", "a"),
        ("h", "e"),
        ("l", "l"),
        ("\u2581", "he"),
        ("l", "o"),
    ]
    tok = Tokenizer(
        BPE(
            vocab=vocab,
            merges=merges,
            unk_token="<unk>",  # noqa: S106
            byte_fallback=byte_fallback,
            fuse_unk=fuse_unk,
        )
    )
    if with_replace_norm:
        tok.normalizer = Replace(" ", "\u2581")
    tok.pre_tokenizer = Metaspace(replacement="\u2581", prepend_scheme=prepend_scheme, split=split)
    tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> $B <eos>",
        special_tokens=[("<bos>", 2), ("<eos>", 1)],
    )
    tok.add_special_tokens(["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"])
    data = json.loads(tok.to_str())
    for entry in data["added_tokens"]:
        if entry["content"] == "<mask>":
            entry["lstrip"] = True
    data["added_tokens"].extend(
        [
            {
                "id": vocab["\n"],
                "content": "\n",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": vocab["\n\n"],
                "content": "\n\n",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": vocab["<table>"],
                "content": "<table>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
        ]
    )
    if extra_sep:
        data["added_tokens"].append(
            {
                "id": len(vocab),
                "content": "[SEP]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _make_unigram_json(path: Path, *, precompiled_b64: str | None = None) -> Path:
    vocab = [
        ("<s>", 0.0),
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        ("\u2581", -2.0),
        ("a", -3.0),
        ("b", -3.1),
        ("c", -3.2),
        ("h", -3.5),
        ("e", -2.5),
        ("l", -2.8),
        ("o", -2.6),
        ("\u2581a", -1.5),
        ("\u2581b", -1.6),
        ("\u2581hell", -1.2),
        ("hello", -1.1),
        ("lo", -2.1),
        ("ab", -2.2),
        ("\u2581ab", -1.0),
        ("f", -3.4),
        ("i", -2.9),
        ("\u2581fi", -1.3),
        ("fi", -2.0),
        ("é", -2.7),
        ("\u2581é", -1.4),
        ("<mask>", 0.0),
    ]
    tok = Tokenizer(Unigram(vocab=vocab, unk_id=3))
    if precompiled_b64 is not None:
        tok.normalizer = Precompiled(base64.b64decode(precompiled_b64))
    tok.pre_tokenizer = Sequence([WhitespaceSplit(), Metaspace(replacement="\u2581")])
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tok.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    data = json.loads(tok.to_str())
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("with_replace_norm", [True, False])
@pytest.mark.parametrize("prepend_scheme", ["always", "never", "first"])
@pytest.mark.parametrize("split", [True, False])
def test_compact_bpe_matches_rust_all_modes(
    tmp_path: Path, with_replace_norm: bool, prepend_scheme: str, split: bool
) -> None:
    """CompactBPETokenizer is bit-exact against Rust tokenizers across modes."""
    p = _make_bpe_json(
        tmp_path / "bpe.json",
        with_replace_norm=with_replace_norm,
        prepend_scheme=prepend_scheme,
        split=split,
        extra_sep=True,
    )
    ref = Tokenizer.from_file(str(p))
    data = json.loads(p.read_text(encoding="utf-8"))
    tok = ct.open_or_build_compact_bpe(
        cache_key=f"test-{with_replace_norm}-{prepend_scheme}-{split}",
        cache_dir=tmp_path / "cache",
        load_base_dict=lambda: data,
        use_disk_cache=True,
    )
    assert tok is not None

    try:
        assert tok.get_vocab_size(True) == ref.get_vocab_size(True)
        assert tok.get_vocab_size(False) == ref.get_vocab_size(False)
        for probe_tok in (
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<mask>",
            "[SEP]",
            "\u2581a",
            "missing",
        ):
            assert tok.token_to_id(probe_tok) == ref.token_to_id(probe_tok)
        for probe_id in (0, 1, 2, 3, 4, 5, 18, 30, ref.get_vocab_size(True) - 1, 999999):
            assert tok.id_to_token(probe_id) == ref.id_to_token(probe_id)

        samples = [
            "",
            " ",
            "   ",
            "hello",
            " hello",
            "hello ",
            "a  b",
            "a\nb",
            "a\n\nb",
            "a \n b",
            "a\tb",
            "a [SEP] b",
            "[SEP]hello",
            "a <mask> b",
            "a   <mask> b",
            "a\n<mask>b",
            "a\u00a0<mask>b",
            "<table>hello</table>",
            "hello 😀 world",
            "𐌀𐌁",
            "\x00a",
            "a" * 70,
            "ab" * 40,
            "aaabbb" * 15,
        ]
        for pad_dir in ("right", "left"):
            for trunc_dir in ("right", "left"):
                ref.enable_padding(
                    pad_id=0,
                    pad_token="<pad>",  # noqa: S106
                    direction=pad_dir,
                    pad_to_multiple_of=4,
                )
                tok.enable_padding(
                    pad_id=0,
                    pad_token="<pad>",  # noqa: S106
                    direction=pad_dir,
                    pad_to_multiple_of=4,
                )
                ref.enable_truncation(max_length=12, direction=trunc_dir)
                tok.enable_truncation(max_length=12, direction=trunc_dir)
                for add_sp in (False, True):
                    got = tok.encode_batch(samples, add_special_tokens=add_sp)
                    want = ref.encode_batch(samples, add_special_tokens=add_sp)
                    for s, a, b in zip(samples, got, want, strict=True):
                        assert a.ids == b.ids, f"ids mismatch on {s!r}"
                        assert a.attention_mask == b.attention_mask, f"mask mismatch on {s!r}"
                        assert a.offsets == b.offsets, f"offsets mismatch on {s!r}"

        # Pair encoding across all 3 truncation strategies!
        pairs_lf = [
            ("", "hello"),
            ("hello", ""),
            ("", ""),
            ("a b c hello", "a b"),
            ("a b", "a b c hello"),
            ("a b c", "a b c"),
            ("a" * 20, "b" * 20),
            ("a [SEP] b", "hello <mask> world"),
        ]
        pairs_of = [
            ("", "hello"),
            ("hello", ""),
            ("", ""),
            ("a b c hello", "a b"),
            ("a b c", "a b c"),
        ]
        pairs_os = [
            ("", "hello"),
            ("hello", ""),
            ("", ""),
            ("a b", "a b c hello"),
            ("a b c", "a b c"),
        ]
        for strat, active_pairs in (
            ("longest_first", pairs_lf),
            ("only_first", pairs_of),
            ("only_second", pairs_os),
        ):
            ref.no_padding()
            tok.no_padding()
            ref.enable_truncation(max_length=9, strategy=strat)
            tok.enable_truncation(max_length=9, strategy=strat)
            got_p = tok.encode_batch(active_pairs, add_special_tokens=True)
            want_p = ref.encode_batch(active_pairs, add_special_tokens=True)
            for pair, a, b in zip(active_pairs, got_p, want_p, strict=True):
                assert a.ids == b.ids, f"pair ids mismatch ({strat}) on {pair!r}"
                assert a.attention_mask == b.attention_mask
                assert a.offsets == b.offsets, f"pair offsets mismatch ({strat}) on {pair!r}"
    finally:
        tok.close()


def test_compact_unigram_matches_rust_synthetic(tmp_path: Path) -> None:
    """CompactUnigramTokenizer matches Rust on synthetic Unigram + unk fusion + pairs."""
    p = _make_unigram_json(tmp_path / "uni.json")
    ref = Tokenizer.from_file(str(p))
    tok = ct.open_or_build_compact_unigram(p, cache_dir=tmp_path / "cache", use_disk_cache=True)
    assert tok is not None
    try:
        assert tok.get_vocab_size(True) == ref.get_vocab_size(True)
        for s_tok in ("<s>", "<pad>", "</s>", "<unk>", "<mask>", "\u2581hell", "missing"):
            assert tok.token_to_id(s_tok) == ref.token_to_id(s_tok)
        for tid in (0, 1, 2, 3, 4, 14, 25, 99999):
            assert tok.id_to_token(tid) == ref.id_to_token(tid)

        samples = [
            "",
            " ",
            "hello",
            " hello  ab ",
            "a\tb\nc",
            "xyz",
            "a xyz b",
            "hello <s> ab <mask> c",
            "hello<s>ab",
            "fi é ab",
            "\u2581a",
            "a\u2581b",
        ]
        for add_sp in (False, True):
            got = tok.encode_batch(samples, add_special_tokens=add_sp)
            want = ref.encode_batch(samples, add_special_tokens=add_sp)
            for s, a, b in zip(samples, got, want, strict=True):
                assert a.ids == b.ids, f"uni ids mismatch on {s!r}"
                assert a.attention_mask == b.attention_mask
                assert a.offsets == b.offsets, f"uni offsets mismatch on {s!r}"

        ref.enable_truncation(max_length=8, strategy="longest_first")
        tok.enable_truncation(max_length=8, strategy="longest_first")
        pairs = [("hello ab c", "a b c"), ("a", "hello hello ab"), ("", "hello")]
        got_p = tok.encode_batch(pairs, add_special_tokens=True)
        want_p = ref.encode_batch(pairs, add_special_tokens=True)
        for pair, a, b in zip(pairs, got_p, want_p, strict=True):
            assert a.ids == b.ids, f"uni pair ids mismatch on {pair!r}"
            assert a.offsets == b.offsets
    finally:
        tok.close()


def test_compact_fail_closed_unsupported_and_kill_switch(tmp_path: Path, monkeypatch) -> None:
    """Unsupported schemas and BIBR_COMPACT_TOKENIZER=0 fail closed to Rust tokenizers."""
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    # 1. WordPiece is unsupported -> falls back cleanly to Rust Tokenizer.
    wp = Tokenizer(WordPiece(vocab={"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))  # noqa: S106
    wp.pre_tokenizer = Whitespace()
    wp_path = tmp_path / "wp.json"
    wp_path.write_text(wp.to_str(), encoding="utf-8")
    shared_wp = ot.load_shared_tokenizer(wp_path)
    assert isinstance(shared_wp._base, Tokenizer)
    assert shared_wp.encode("hello").ids == [1]

    # 2. Kill switch forces Rust even for supported BPE.
    bpe_path = _make_bpe_json(tmp_path / "bpe.json")
    monkeypatch.setenv("BIBR_COMPACT_TOKENIZER", "0")
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})
    shared_rust = ot.load_shared_tokenizer(bpe_path)
    assert isinstance(shared_rust._base, Tokenizer)

    # 3. Enabled (default) uses CompactBPETokenizer.
    monkeypatch.delenv("BIBR_COMPACT_TOKENIZER", raising=False)
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})
    shared_compact = ot.load_shared_tokenizer(bpe_path)
    assert isinstance(shared_compact._base, ct.CompactBPETokenizer)
    assert shared_compact.encode("hello a b").ids == shared_rust.encode("hello a b").ids


def test_compact_corrupt_disk_cache_rebuilds_cleanly(tmp_path: Path) -> None:
    """Corrupt or truncated .tokbin files are replaced automatically on next load."""
    bpe_path = _make_bpe_json(tmp_path / "bpe.json")
    data = json.loads(bpe_path.read_text(encoding="utf-8"))
    cache_dir = tmp_path / "cache"

    t1 = ct.open_or_build_compact_bpe(
        cache_key="corrupt-test", cache_dir=cache_dir, load_base_dict=lambda: data
    )
    assert t1 is not None
    want = t1.encode("hello a b").ids
    t1.close()

    (bin_file,) = list(cache_dir.glob("tokbin_bpe_*.bin"))
    bin_file.write_bytes(b"BADMAGIC1234")

    t2 = ct.open_or_build_compact_bpe(
        cache_key="corrupt-test", cache_dir=cache_dir, load_base_dict=lambda: data
    )
    assert t2 is not None
    assert t2.encode("hello a b").ids == want
    t2.close()


def test_compact_mmap_failure_falls_back_to_in_memory(tmp_path: Path, monkeypatch) -> None:
    """If mmap fails after writing .tokbin, chunks remain intact for in-memory fallback."""
    import mmap as _mmap

    bpe_path = _make_bpe_json(tmp_path / "bpe.json")
    data = json.loads(bpe_path.read_text(encoding="utf-8"))
    ref = Tokenizer.from_file(str(bpe_path))

    def _fail_mmap(*_args, **_kwargs):
        raise OSError("mmap unsupported")

    monkeypatch.setattr(_mmap, "mmap", _fail_mmap)
    tok = ct.open_or_build_compact_bpe(
        cache_key="mmap-fail", cache_dir=tmp_path / "cache", load_base_dict=lambda: data
    )
    assert tok is not None
    try:
        assert tok.encode("hello a b").ids == ref.encode("hello a b").ids
    finally:
        tok.close()


def test_compact_bpe_partial_byte_fallback_and_duplicate_merge_parity(tmp_path: Path) -> None:
    """Partial byte_fallback is all-or-nothing per char and last duplicate merge wins."""
    # 1. Partial byte_fallback (missing <0x80> for 4-byte char U+10300 -> single <unk>).
    vocab_bf = {"<unk>": 0, "\u2581": 1, "<0xF0>": 2, "<0x90>": 3, "<0x8C>": 4}
    ref_bf = Tokenizer(
        BPE(vocab=vocab_bf, merges=[], unk_token="<unk>", byte_fallback=True, fuse_unk=True)  # noqa: S106
    )
    ref_bf.pre_tokenizer = Metaspace(replacement="\u2581")
    data_bf = json.loads(ref_bf.to_str())
    tok_bf = ct.open_or_build_compact_bpe(
        cache_key="partial-bf",
        cache_dir=tmp_path / "cache",
        load_base_dict=lambda: data_bf,
        use_disk_cache=False,
    )
    assert tok_bf is not None
    try:
        assert (
            tok_bf.encode("\U00010300", add_special_tokens=False).ids
            == ref_bf.encode("\U00010300", add_special_tokens=False).ids
        )
    finally:
        tok_bf.close()

    # 2. Duplicate merge: later merge rank overwrites earlier rank (Rust HashMap::insert).
    vocab_dup = {"<unk>": 0, "\u2581": 1, "a": 2, "b": 3, "c": 4, "ab": 5, "bc": 6, "abc": 7}
    ref_dup = Tokenizer(
        BPE(
            vocab=vocab_dup,
            merges=[("a", "b"), ("b", "c"), ("a", "b")],
            unk_token="<unk>",  # noqa: S106
        )
    )
    ref_dup.pre_tokenizer = Metaspace(replacement="\u2581")
    data_dup = json.loads(ref_dup.to_str())
    tok_dup = ct.open_or_build_compact_bpe(
        cache_key="dup-merge",
        cache_dir=tmp_path / "cache",
        load_base_dict=lambda: data_dup,
        use_disk_cache=False,
    )
    assert tok_dup is not None
    try:
        assert (
            tok_dup.encode("abc", add_special_tokens=False).ids
            == ref_dup.encode("abc", add_special_tokens=False).ids
        )
    finally:
        tok_dup.close()


@pytest.mark.parametrize("kind", ["CompactBPETokenizer", "CompactUnigramTokenizer"])
def test_a_tokenizer_left_over_at_exit_is_closed_without_a_message(kind, monkeypatch) -> None:
    """Python clears a module's names at exit, before it deletes the last objects."""
    from bibr.utils import compact_tokenizer

    closed = []
    tokenizer = object.__new__(getattr(compact_tokenizer, kind))
    monkeypatch.setattr(type(tokenizer), "close", lambda self: closed.append(True))
    monkeypatch.setattr(compact_tokenizer, "contextlib", None)
    tokenizer.__del__()
    assert closed == [True]


def test_compact_shared_tokenizer_thread_safety(tmp_path: Path, monkeypatch) -> None:
    """Concurrent threads sharing one CompactBPETokenizer with distinct views never race."""
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    bpe_path = _make_bpe_json(tmp_path / "bpe.json")
    v_short = ot.load_shared_tokenizer(bpe_path)
    v_long = ot.load_shared_tokenizer(bpe_path)
    v_short.enable_truncation(6)
    v_short.enable_padding(pad_id=0, pad_token="<pad>")  # noqa: S106
    v_long.no_truncation()
    v_long.no_padding()

    ref_s = Tokenizer.from_file(str(bpe_path))
    ref_s.enable_truncation(6)
    ref_s.enable_padding(pad_id=0, pad_token="<pad>")  # noqa: S106
    ref_l = Tokenizer.from_file(str(bpe_path))

    texts = ["hello a b c hello", "a b", "hello <table> a <mask> b"]
    want_s = [(e.ids, e.attention_mask, e.offsets) for e in ref_s.encode_batch(texts)]
    want_l = [(e.ids, e.attention_mask, e.offsets) for e in ref_l.encode_batch(texts)]

    def _worker(i: int) -> bool:
        if i % 2 == 0:
            got = [(e.ids, e.attention_mask, e.offsets) for e in v_short.encode_batch(texts)]
            return got == want_s
        got = [(e.ids, e.attention_mask, e.offsets) for e in v_long.encode_batch(texts)]
        return got == want_l

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(64)))
    assert all(results)


def test_real_cached_xlmr_and_mmbert_fuzz_parity(tmp_path: Path) -> None:
    """When HF cache contains XLM-R / mmBERT, verify 100% bit-exact parity on 400 fuzz strings."""
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    xlmr_candidates = list(hf_hub.glob("models--*xlm-roberta-base/snapshots/*/tokenizer.json"))
    mm_candidates = list(
        hf_hub.glob(
            "models--scienceverse--bibr-section-classifier*/snapshots/*/onnx/tokenizer.json"
        )
    )
    if not xlmr_candidates and not mm_candidates:
        pytest.skip("Real HF tokenizer caches not present")

    rng = random.Random(2026)  # noqa: S311
    pool = list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?()-+=/ \t\n\r"
    ) + [
        "ﬁ",
        "ﬃ",
        "ﬄ",
        "ﬀ",
        "℃",
        "½",
        "²",
        "⁻",
        "⁴",
        "α",
        "β",
        "▁",
        "\u00a0",
        "\u200b",
        "\u3000",
        "\u0301",
        "\u0308",
        "\x07",
        "\x00",
        "Ĕ",
        "😀",
        "𐌀",
        "𝛼",
        "中",
        "é",
        "ß",
        "<s>",
        "<mask>",
        "[SEP]",
        "<table>",
        "\n\n",
        "\t\t",
        "▁▁",
    ]
    fuzz = ["".join(rng.choices(pool, k=rng.randint(0, 60))) for _ in range(400)]

    if xlmr_candidates:
        xp = xlmr_candidates[0]
        ref_x = Tokenizer.from_file(str(xp))
        cx = ct.open_or_build_compact_unigram(xp, cache_dir=tmp_path / "cache")
        assert cx is not None
        try:
            # Decomposed Vietnamese / pinyin (two combining marks -> shortest Precompiled match!)
            viet_cases = [
                "a\u0302\u0301",
                "u\u0308\u0301",
                "o\u031b\u0323",
                "A\u0302\u0300",
                "e\u0302\u0309",
                "a\u0306\u0301",
                "Tiếng Việt: a\u0302\u0301 u\u0308\u0301 o\u031b\u0323.",
            ]
            for s in [*viet_cases, *fuzz]:
                r = ref_x.encode(s, add_special_tokens=False)
                g = cx.encode(s, add_special_tokens=False)
                assert g.ids == r.ids, f"XLM-R ids mismatch on {s!r}"
                assert g.offsets == r.offsets, f"XLM-R offsets mismatch on {s!r}"
            # Lone surrogate must raise TypeError containing TextEncodeInput (matching Rust).
            with pytest.raises(TypeError, match="TextEncodeInput"):
                cx.encode("bad \ud800 text", add_special_tokens=False)
        finally:
            cx.close()

    if mm_candidates:
        mp = mm_candidates[0]
        ref_m = Tokenizer.from_file(str(mp))
        ref_m.no_truncation()
        ref_m.no_padding()
        data_m = json.loads(mp.read_bytes())
        cm = ct.open_or_build_compact_bpe(
            cache_key="real-mmbert-test",
            cache_dir=tmp_path / "cache",
            load_base_dict=lambda: data_m,
        )
        assert cm is not None
        try:
            for s in fuzz:
                r = ref_m.encode(s, add_special_tokens=True)
                g = cm.encode(s, add_special_tokens=True)
                assert g.ids == r.ids, f"mmBERT ids mismatch on {s!r}"
                assert g.offsets == r.offsets, f"mmBERT offsets mismatch on {s!r}"
            # Pair + longest_first truncation check
            ref_m.enable_truncation(max_length=16, strategy="longest_first")
            cm.enable_truncation(max_length=16, strategy="longest_first")
            for i in range(0, 100, 2):
                r = ref_m.encode(fuzz[i], fuzz[i + 1], add_special_tokens=True)
                g = cm.encode(fuzz[i], fuzz[i + 1], add_special_tokens=True)
                assert g.ids == r.ids
                assert g.offsets == r.offsets
        finally:
            cm.close()

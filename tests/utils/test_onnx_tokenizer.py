"""Tests for bibr.utils.onnx_tokenizer — canonical dedup, overlay tokens, thread safety."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing

from bibr.utils import onnx_tokenizer as ot


def _make_bpe_tokenizer_json(
    path: Path,
    *,
    minify: bool = False,
    legacy_metaspace: bool = False,
    merges_as_pairs: bool = False,
    extra_sep: bool = False,
    legacy_mask: bool = False,
) -> Path:
    """Build a tiny valid BPE tokenizer.json matching mmBERT's structural layout."""
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<mask>": 4,
        "\u2581": 5,
        "a": 6,
        "b": 7,
        "h": 8,
        "e": 9,
        "l": 10,
        "o": 11,
        "w": 12,
        "r": 13,
        "d": 14,
        "\u2581a": 15,
        "\u2581b": 16,
        "he": 17,
        "ll": 18,
    }
    merges = [("\u2581", "a"), ("\u2581", "b"), ("h", "e"), ("l", "l")]
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>"))  # noqa: S106
    tok.pre_tokenizer = Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
    tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> $B <eos>",
        special_tokens=[("<bos>", 2), ("<eos>", 1)],
    )
    tok.add_special_tokens(["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"])
    data = json.loads(tok.to_str())
    # Align <mask> entry to canonical vs legacy front-tagger form.
    for entry in data["added_tokens"]:
        if entry["content"] == "<mask>":
            entry["lstrip"] = not legacy_mask
            entry["special"] = not legacy_mask
    if legacy_metaspace:
        data["pre_tokenizer"] = {
            "type": "Metaspace",
            "replacement": "\u2581",
            "add_prefix_space": True,
        }
    if merges_as_pairs:
        data["model"]["merges"] = [
            m.split(" ") if isinstance(m, str) else m for m in data["model"]["merges"]
        ]
    else:
        data["model"]["merges"] = [
            " ".join(m) if isinstance(m, list) else m for m in data["model"]["merges"]
        ]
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
    text = json.dumps(data, separators=(",", ":")) if minify else json.dumps(data, indent=2)
    path.write_text(text, encoding="utf-8")
    return path


def test_canonical_dedup_unifies_minified_overlay_and_legacy_variants(tmp_path, monkeypatch):
    """Minified JSON, legacy Metaspace/mask, and extra [SEP] overlay share 1 parsed Tokenizer."""
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    p_base = _make_bpe_tokenizer_json(tmp_path / "base.json", merges_as_pairs=True)
    p_min = _make_bpe_tokenizer_json(tmp_path / "minified.json", minify=True, merges_as_pairs=True)
    p_front = _make_bpe_tokenizer_json(
        tmp_path / "front.json", legacy_metaspace=True, merges_as_pairs=False, legacy_mask=True
    )
    p_sec = _make_bpe_tokenizer_json(tmp_path / "sec.json", extra_sep=True, merges_as_pairs=True)

    t_front = ot.load_shared_tokenizer(p_front)
    t_sec = ot.load_shared_tokenizer(p_sec)
    t_base = ot.load_shared_tokenizer(p_base)
    t_min = ot.load_shared_tokenizer(p_min)

    assert len(ot._PARSED_TOKENIZER_CACHE) == 1
    assert isinstance(t_front, ot._AddedTokensOverlay)
    assert isinstance(t_sec, ot._AddedTokensOverlay)
    assert type(t_base) is ot._SharedTokenizer
    assert type(t_min) is ot._SharedTokenizer

    # Bit-exact parity against fresh Tokenizer.from_file on all variants.
    samples = ["hello world", "a[SEP]b", "a [SEP] b", "hello <mask> world", "a b hello world"]
    for path, shared in ((p_base, t_base), (p_min, t_min), (p_front, t_front), (p_sec, t_sec)):
        ref = Tokenizer.from_file(str(path))
        shared.enable_padding(pad_id=0, pad_token="<pad>")  # noqa: S106
        ref.enable_padding(pad_id=0, pad_token="<pad>")  # noqa: S106
        shared.enable_truncation(8)
        ref.enable_truncation(8)
        for add_sp in (True, False):
            got = shared.encode_batch(samples, add_special_tokens=add_sp)
            want = ref.encode_batch(samples, add_special_tokens=add_sp)
            for a, b in zip(got, want, strict=True):
                assert list(a.ids) == list(b.ids)
                assert list(a.attention_mask) == list(b.attention_mask)
                assert [tuple(o) for o in a.offsets] == [tuple(o) for o in b.offsets]
        assert shared.get_vocab_size(True) == ref.get_vocab_size(True)
        assert shared.get_vocab_size(False) == ref.get_vocab_size(False)


def test_encode_batch_max_length_does_not_mutate_shared_view(tmp_path, monkeypatch):
    """Per-call max_length override in encode_batch leaves the view's default truncation intact."""
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    p = _make_bpe_tokenizer_json(tmp_path / "tok.json")
    tok = ot.load_shared_tokenizer(p)
    tok.enable_padding(pad_id=0, pad_token="<pad>")  # noqa: S106
    tok.enable_truncation(16, strategy="longest_first")

    short = ot.encode_batch(tok, ["hello world hello world"], max_length=5)
    assert short.input_ids.shape[1] == 5
    # View's own truncation setting must not have been overwritten by the per-call override.
    assert tok.truncation is not None
    assert tok.truncation["max_length"] == 16
    assert tok.truncation["strategy"] == "longest_first"


def test_shared_tokenizer_blocks_vocab_mutations_and_overlay_rejects_pairs(tmp_path, monkeypatch):
    """Shared views reject vocab-mutating calls, and overlays fail closed on pairs/pretokenized."""
    import pytest

    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    p_base = _make_bpe_tokenizer_json(tmp_path / "base.json")
    p_sec = _make_bpe_tokenizer_json(tmp_path / "sec.json", extra_sep=True)
    t_base = ot.load_shared_tokenizer(p_base)
    t_sec = ot.load_shared_tokenizer(p_sec)

    with pytest.raises(TypeError, match="shared tokenizer"):
        t_base.add_tokens(["<new>"])
    with pytest.raises(TypeError, match="shared tokenizer"):
        t_base.add_special_tokens(["<new>"])
    with pytest.raises(ValueError, match="_AddedTokensOverlay"):
        t_sec.encode("a", pair="b")
    with pytest.raises(ValueError, match="_AddedTokensOverlay"):
        t_sec.encode_batch([("a", "b")])
    with pytest.raises(ValueError, match="_AddedTokensOverlay"):
        t_sec.encode_batch([["a", "b"]], is_pretokenized=True)


def test_tokenizer_spec_disk_cache_and_clear_cache(tmp_path, monkeypatch):
    """Canonical tokenizer spec is cached on disk and clear_tokenizer_cache drops in-RAM state."""
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ot, "_MIN_SPEC_CACHE_BYTES", 0)
    monkeypatch.setattr(ot, "_PARSED_TOKENIZER_CACHE", ot.OrderedDict())
    monkeypatch.setattr(ot, "_PATH_SPEC_CACHE", {})

    p = _make_bpe_tokenizer_json(tmp_path / "tok.json")
    t1 = ot.load_shared_tokenizer(p)
    assert t1.encode("hello world").ids

    # Disk spec cache file was written; clearing in-memory caches reloads without re-canonicalizing.
    spec_files = list((tmp_path / "cache").glob("tokspec_*.json"))
    assert len(spec_files) == 1

    ot.clear_tokenizer_cache()
    assert len(ot._PARSED_TOKENIZER_CACHE) == 0
    assert len(ot._PATH_SPEC_CACHE) == 0

    called = {"canon": 0}
    real_canon = ot._canonicalize_tokenizer_json

    def _spy(*args, **kwargs):
        called["canon"] += 1
        return real_canon(*args, **kwargs)

    monkeypatch.setattr(ot, "_canonicalize_tokenizer_json", _spy)
    t2 = ot.load_shared_tokenizer(p)
    assert called["canon"] == 0
    assert t2.encode("hello world").ids == t1.encode("hello world").ids

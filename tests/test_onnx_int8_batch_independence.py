"""CPU INT8 dynamic quantization batch-independence tests.

ONNX Runtime's ``DynamicQuantizeLinear`` computes a single tensor-wide
activation scale across the whole ``(batch, seq, hidden)`` tensor, so running
multiple items per forward pass on CPU INT8 couples every heading's, paper's,
and reference's logits and predicted labels to its neighbours' lengths and
content.

These tests verify that :class:`OnnxSectionClassifierModel`,
:class:`OnnxPaperClassifierModel`, and :class:`OnnxRefParser`:
1. Enforce effective batch size 1 on ORT CPU when dynamic INT8 is active
   (both runtime ``BIBR_CPU_INT8`` rewrites and pre-quantized ONNX files).
2. Produce bit-identical logits, confidence scores, labels, and parsed fields
   across single-item, long-neighbor, reversed-order, and chunk-boundary
   permutations — on lightweight simulated-DQL mock sessions AND on live
   cached production ONNX bundles when available locally.
3. Keep CUDA GPU, Apple Silicon MLX, OpenVINO, and CoreML batching intact.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bibr.ner.parser_onnx import OnnxRefParser
from bibr.structure.paper_classifier_common import (
    INPUT_TEMPLATE_V1,
    INPUT_TEMPLATE_V2,
    PaperClassificationInput,
    PaperClassifierItem,
)
from bibr.structure.paper_classifier_onnx import OnnxPaperClassifierModel
from bibr.structure.section_classifier_common import HeaderContext
from bibr.structure.section_classifier_onnx import OnnxSectionClassifierModel
from tests import test_onnx_runtime_core as core

_HF_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"

_LIVE_SECTION_V7 = (
    _HF_HUB
    / "models--scienceverse--bibr-section-classifier-v7-mmbert-small"
    / "snapshots"
    / "2be80ea3cef22e8d8c01421235b4906e20ac0920"
    / "onnx"
)
_LIVE_NER_V8 = (
    _HF_HUB
    / "models--scienceverse--bibr-parser-v8-mmbert-small"
    / "snapshots"
    / "5723be8a47f07dee397afac7d26107310a324234"
    / "onnx"
)
_LIVE_PAPER_V3 = (
    _HF_HUB
    / "models--scienceverse--bibr-paper-classifier"
    / "snapshots"
    / "4b137b2203d1f5d7d84fcf3bb2f8b50dbfae3596"
    / "onnx"
)


# ---------------------------------------------------------------------------
# Helpers: simulated DynamicQuantizeLinear mock sessions & real-session spy
# ---------------------------------------------------------------------------


class _FakeNode:
    def __init__(self, name: str) -> None:
        self.name = name


class _SpySession:
    """Thread-safe proxy recording batch sizes and raw outputs of ``session.run``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.batch_sizes: list[int] = []
        self.calls: list[tuple[np.ndarray, list[np.ndarray]]] = []

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray], run_options: Any = None):
        bs = int(input_feed["input_ids"].shape[0])
        out = (
            self._inner.run(output_names, input_feed, run_options)
            if run_options is not None
            else self._inner.run(output_names, input_feed)
        )
        with self._lock:
            self.batch_sizes.append(bs)
            self.calls.append(
                (
                    np.asarray(input_feed["input_ids"], dtype=np.int64).copy(),
                    [np.asarray(arr, dtype=np.float32).copy() for arr in out],
                )
            )
        return out

    def reset(self) -> None:
        with self._lock:
            self.batch_sizes.clear()
            self.calls.clear()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _BatchCoupledMockSession:
    """Mock session whose outputs intentionally drift whenever ``batch_size > 1``.

    Mimics ORT's tensor-wide ``DynamicQuantizeLinear`` coupling: when run with
    ``batch_size == 1`` each item produces deterministic logits from its own
    unpadded token ids; when ``batch_size > 1``, every row's logits are
    perturbed by the batch-wide sequence length and batch size, enough to flip
    argmax labels and shift confidence scores.
    """

    def __init__(self, kind: str, *, providers: list[str] | None = None) -> None:
        self._kind = kind
        self._providers = providers if providers is not None else ["CPUExecutionProvider"]
        self._lock = threading.Lock()
        self.batch_sizes: list[int] = []
        self.raw_outputs: list[tuple[tuple[int, ...], list[np.ndarray]]] = []

    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode("input_ids"), _FakeNode("attention_mask")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def reset(self) -> None:
        with self._lock:
            self.batch_sizes.clear()
            self.raw_outputs.clear()

    def run(
        self,
        output_names: list[str],
        input_feed: dict[str, np.ndarray],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del output_names, run_options
        ids = np.asarray(input_feed["input_ids"], dtype=np.int64)
        mask = np.asarray(input_feed["attention_mask"], dtype=np.int64)
        bs, seq = ids.shape
        # Deliberate batch-wide quantization drift when bs > 1.
        batch_drift = 0.0 if bs == 1 else (0.45 * (bs - 1) + 0.03 * seq)

        if self._kind == "section":
            type_logits = np.zeros((bs, len(core.SECTION_LABELS)), dtype=np.float32)
            top_logits = np.zeros((bs,), dtype=np.float32)
            for i in range(bs):
                valid = ids[i][mask[i] > 0]
                key = float(valid.sum() % 97) / 97.0 if valid.size else 0.0
                base_cls = int(valid.sum() % len(core.SECTION_LABELS)) if valid.size else 0
                type_logits[i] = np.array(
                    [0.2 * k + key for k in range(len(core.SECTION_LABELS))], dtype=np.float32
                )
                type_logits[i, base_cls] += 0.35
                if bs > 1:
                    # Perturbation strong enough to flip borderline classes & scores.
                    type_logits[i, (base_cls + 1) % len(core.SECTION_LABELS)] += batch_drift
                top_logits[i] = float(0.4 - 0.8 * (base_cls % 2) + batch_drift)
            outputs = [type_logits, top_logits]
        elif self._kind == "paper":
            l1 = np.zeros((bs, len(core.L1)), dtype=np.float32)
            l2 = np.zeros((bs, len(core.L2)), dtype=np.float32)
            pt = np.zeros((bs, len(core.PAPER_TYPES)), dtype=np.float32)
            for i in range(bs):
                valid = ids[i][mask[i] > 0]
                s = int(valid.sum()) if valid.size else 0
                l1[i, s % len(core.L1)] = 0.45
                l2[i, s % len(core.L2)] = 0.45
                pt[i, s % len(core.PAPER_TYPES)] = 0.45
                if bs > 1:
                    l1[i, (s + 1) % len(core.L1)] += batch_drift
                    l2[i, (s + 1) % len(core.L2)] += batch_drift
                    pt[i, (s + 1) % len(core.PAPER_TYPES)] += batch_drift
            outputs = [l1, l2, pt]
        elif self._kind == "ner":
            from bibr.ner.tags import BIO_TAGS

            n_tags = len(BIO_TAGS)
            emissions = np.zeros((bs, seq, n_tags), dtype=np.float32)
            for i in range(bs):
                for t in range(seq):
                    if mask[i, t] == 0:
                        continue
                    tok = int(ids[i, t])
                    tag_idx = (tok + t) % n_tags
                    emissions[i, t, tag_idx] = 2.0
                    if bs > 1:
                        emissions[i, t, (tag_idx + 1) % n_tags] += batch_drift * 3.0
            outputs = [emissions]
        else:
            raise ValueError(self._kind)

        with self._lock:
            self.batch_sizes.append(bs)
            for i in range(bs):
                valid_ids = tuple(int(x) for x in ids[i][mask[i] > 0])
                self.raw_outputs.append((valid_ids, [arr[i : i + 1].copy() for arr in outputs]))
        return outputs


def _mock_section_model(
    *, device: str = "cpu", providers: list[str] | None = None
) -> tuple[OnnxSectionClassifierModel, _BatchCoupledMockSession]:
    from bibr.utils.onnx_tokenizer import load_tokenizer

    bundle = core._bundle("section")
    manifest = json.loads((bundle / "bibr_onnx.json").read_text(encoding="utf-8"))
    model = OnnxSectionClassifierModel.__new__(OnnxSectionClassifierModel)
    model.label_classes = list(core.SECTION_LABELS)
    model.template_version = int(manifest.get("template_version", 3))
    model.max_length = 64
    model.tokenizer = load_tokenizer(bundle, manifest)
    session = _BatchCoupledMockSession("section", providers=providers)
    model.session = session
    model.device = device
    model._input_names = ["input_ids", "attention_mask"]
    model._cpu_session = None
    model._cpu_session_lock = threading.Lock()
    return model, session


def _mock_paper_model(
    *, device: str = "cpu", providers: list[str] | None = None
) -> tuple[OnnxPaperClassifierModel, _BatchCoupledMockSession]:
    from bibr.utils.onnx_tokenizer import load_tokenizer

    bundle = core._bundle("paper")
    manifest = json.loads((bundle / "bibr_onnx.json").read_text(encoding="utf-8"))
    model = OnnxPaperClassifierModel.__new__(OnnxPaperClassifierModel)
    model.l1_classes = list(core.L1)
    model.l2_classes = list(core.L2)
    model.paper_type_classes = list(core.PAPER_TYPES)
    model.max_length = 64
    model.input_template = INPUT_TEMPLATE_V1
    model.constrain_l2 = False
    model.oecd_l1_temperature = 1.0
    model.oecd_l2_temperature = 1.0
    model.paper_type_temperature = 1.5
    model.tokenizer = load_tokenizer(bundle, manifest)
    session = _BatchCoupledMockSession("paper", providers=providers)
    model.session = session
    model.device = device
    model._input_names = ["input_ids", "attention_mask"]
    model._cpu_session = None
    model._cpu_session_lock = threading.Lock()
    return model, session


def _mock_ner_parser(
    *, device: str = "cpu", providers: list[str] | None = None
) -> tuple[OnnxRefParser, _BatchCoupledMockSession]:
    from bibr.ner.tags import BIO_TAGS
    from bibr.utils.onnx_tokenizer import load_tokenizer

    bundle = core._bundle("ner")
    manifest = json.loads((bundle / "bibr_onnx.json").read_text(encoding="utf-8"))
    parser = OnnxRefParser.__new__(OnnxRefParser)
    parser.tags = list(BIO_TAGS)
    parser.max_seq_len = 64
    crf = manifest["crf"]
    parser.start_transitions = np.asarray(crf["start_transitions"], dtype=np.float32)
    parser.end_transitions = np.asarray(crf["end_transitions"], dtype=np.float32)
    parser.transitions = np.asarray(crf["transitions"], dtype=np.float32)
    parser.tokenizer = load_tokenizer(bundle, manifest)
    session = _BatchCoupledMockSession("ner", providers=providers)
    parser.session = session
    parser.device = device
    parser._input_names = ["input_ids", "attention_mask"]
    parser._cpu_session = None
    parser._cpu_session_lock = threading.Lock()
    return parser, session


def _build_tiny_dql_bundle(src_bundle: Path, dst_dir: Path) -> Path:
    """Copy a committed ONNX bundle and append a benign ``doc_string`` carrying ``DynamicQuantizeLinear``.

    Keeps the ONNX protobuf 100% valid for ORT while containing the
    ``DynamicQuantizeLinear`` marker on disk (matching pre-quantized ONNX files
    without requiring ``torch`` or ``onnx``).
    """
    out = dst_dir / "onnx"
    shutil.copytree(src_bundle, out)
    model_path = out / "model.onnx"
    marker = b"prequantized:DynamicQuantizeLinear"
    # ModelProto field 6 (doc_string), wire type 2 (length-delimited): tag = (6 << 3) | 2 = 0x32.
    model_path.write_bytes(model_path.read_bytes() + bytes([0x32, len(marker)]) + marker)
    return out


# ---------------------------------------------------------------------------
# 1. Lightweight mock-session batch-independence tests (always run)
# ---------------------------------------------------------------------------


def test_section_classifier_cpu_int8_mock_batch_size_one_and_invariance(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    model, session = _mock_section_model(device="cpu")
    assert model._uses_cpu_dynamic_int8() is True

    long_neighbor = HeaderContext(
        "2. Methods",
        "Participants were recruited and tested on memory and sleep. " * 12,
        0.3,
        "1. Introduction",
        "3. Results",
    )
    items: list[HeaderContext] = [
        HeaderContext("Funding", "NSF grant.", 0.9, "Ack", "Refs"),
        long_neighbor,
        HeaderContext("Abstract", "Memory and consciousness.", 0.02, "", "Intro"),
        HeaderContext("Results", "Sleep science results and discussion.", 0.55, "Methods", "Disc"),
        HeaderContext("Ethics", "IRB approved.", 0.95, "Discussion", ""),
        HeaderContext("References", "Smith 2020 Journal of science.", 0.99, "Ethics", ""),
        HeaderContext("Introduction", "memory and sleep"),
        HeaderContext("Discussion", "Participants sleep memory results. " * 6, 0.72, "Results", ""),
        HeaderContext("Conclusion", "Sleep consolidates memory.", 0.85, "Discussion", "Ack"),
        HeaderContext("Acknowledgments", "We thank colleagues.", 0.88, "Conclusion", "Funding"),
    ]

    # Single-item reference + raw logits.
    singles = []
    single_logits: dict[tuple[int, ...], list[np.ndarray]] = {}
    for item in items:
        session.reset()
        (pred,) = model.classify_batch([item])
        singles.append(pred)
        assert session.batch_sizes == [1]
        tok_key, outs = session.raw_outputs[0]
        single_logits[tok_key] = outs

    # Short item paired beside a very long neighbor.
    session.reset()
    paired = model.classify_batch([items[0], long_neighbor])
    assert session.batch_sizes == [1, 1]
    assert paired[0] == singles[0]
    assert paired[1] == singles[1]

    # Full mixed-length batch, reversed batch, and chunk-boundary shifted batch.
    session.reset()
    batched = model.classify_batch(items)
    assert session.batch_sizes == [1] * len(items)
    for tok_key, outs in session.raw_outputs:
        np.testing.assert_array_equal(outs[0], single_logits[tok_key][0])
        np.testing.assert_array_equal(outs[1], single_logits[tok_key][1])

    session.reset()
    reversed_out = list(reversed(model.classify_batch(list(reversed(items)))))
    assert session.batch_sizes == [1] * len(items)

    session.reset()
    shifted_out = model.classify_batch([long_neighbor, *items])[1:]
    assert session.batch_sizes == [1] * (len(items) + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles


def test_paper_classifier_cpu_int8_mock_batch_size_one_and_invariance(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    model, session = _mock_paper_model(device="cpu")
    assert model._uses_cpu_dynamic_int8() is True

    long_neighbor = (
        "Long memory and consciousness study " * 4,
        "Participants were recruited for sleep science and discussion. " * 14,
    )
    items: list[PaperClassifierItem] = [
        ("Erratum", ""),
        long_neighbor,
        ("Sleep science", "Memory and consciousness."),
        ("Methods", "Participants were recruited. Results and discussion."),
        ("Journal of science", "Smith 2020 sleep study."),
        ("Review", "Sleep science results discussion memory. " * 5),
        ("Commentary", "Brief note on memory."),
        ("Data report", "Journal 2020 participants sleep."),
        ("Replication", "Memory consolidation during sleep."),
        ("Short note", "Sleep."),
    ]

    singles = []
    single_logits: dict[tuple[int, ...], list[np.ndarray]] = {}
    for item in items:
        session.reset()
        (pred,) = model.classify_batch([item])
        singles.append(pred)
        assert session.batch_sizes == [1]
        tok_key, outs = session.raw_outputs[0]
        single_logits[tok_key] = outs

    session.reset()
    paired = model.classify_batch([items[0], long_neighbor])
    assert session.batch_sizes == [1, 1]
    assert paired[0] == singles[0]
    assert paired[1] == singles[1]

    session.reset()
    batched = model.classify_batch(items)
    assert session.batch_sizes == [1] * len(items)
    for tok_key, outs in session.raw_outputs:
        for head_idx in range(3):
            np.testing.assert_array_equal(outs[head_idx], single_logits[tok_key][head_idx])

    session.reset()
    reversed_out = list(reversed(model.classify_batch(list(reversed(items)))))
    assert session.batch_sizes == [1] * len(items)

    session.reset()
    shifted_out = model.classify_batch([long_neighbor, *items])[1:]
    assert session.batch_sizes == [1] * (len(items) + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles


def test_ner_parser_cpu_int8_mock_batch_size_one_and_invariance(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    parser, session = _mock_ner_parser(device="cpu")
    assert parser._uses_cpu_dynamic_int8() is True

    long_neighbor = (
        "Smith J, Doe A (2020). Memory and consciousness in sleep science methods "
        "results discussion journal of science. " * 5
    )
    refs = [
        "Doe A. 2021. Sleep. Journal 12: 1.",
        long_neighbor,
        "Smith J (2020). Memory and consciousness. Journal of science, 26(1), 1-12.",
        "",
        "Doe A, Smith J (2020) methods results discussion",
        "   ",
        "Smith J (2021). Sleep science. Journal 10: 5-9.",
        "Doe A (2019). Consciousness and memory. Science, 14(2), 20-31.",
        "Smith J, Doe A (2018). Methods of sleep. Journal of science, 8, 1-4.",
        "Doe A (2022). Results and discussion. Journal 22: 11-18.",
    ]

    singles = [parser.parse(r) for r in refs]
    single_emissions: dict[tuple[int, ...], np.ndarray] = {}
    for r in refs:
        if not r.strip():
            continue
        session.reset()
        parser.parse_batch([r], batch_size=32)
        assert session.batch_sizes == [1]
        tok_key, outs = session.raw_outputs[0]
        single_emissions[tok_key] = outs[0]

    non_empty = sum(1 for r in refs if r.strip())

    # Short ref paired with long neighbor, even with batch_size=32.
    session.reset()
    paired = parser.parse_batch([refs[0], long_neighbor], batch_size=32)
    assert session.batch_sizes == [1, 1]
    assert paired == [singles[0], singles[1]]

    # Full batch, reversed batch, and chunk-boundary shifted batch.
    session.reset()
    batched = parser.parse_batch(refs, batch_size=32)
    assert session.batch_sizes == [1] * non_empty
    for tok_key, outs in session.raw_outputs:
        np.testing.assert_array_equal(outs[0], single_emissions[tok_key])

    session.reset()
    reversed_out = list(reversed(parser.parse_batch(list(reversed(refs)), batch_size=32)))
    assert session.batch_sizes == [1] * non_empty

    session.reset()
    shifted_out = parser.parse_batch([long_neighbor, *refs], batch_size=32)[1:]
    assert session.batch_sizes == [1] * (non_empty + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles


# ---------------------------------------------------------------------------
# 2. Provider / env / pre-quantized detection & CUDA preservation
# ---------------------------------------------------------------------------


def _core_section_contexts() -> list[HeaderContext]:
    out: list[HeaderContext] = []
    for item in core.CONTEXTS:
        if isinstance(item, HeaderContext):
            out.append(item)
        elif isinstance(item, tuple):
            out.append(HeaderContext(str(item[0]), str(item[1])))
        else:
            raise TypeError(f"Unexpected section context: {item!r}")
    return out


def test_cuda_and_non_ort_cpu_providers_preserve_batching(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    sec_contexts = _core_section_contexts()
    paper_items: list[PaperClassifierItem] = list(core.ITEMS)

    for device, providers in (
        ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        ("cpu", ["MLXExecutionProvider"]),
        ("cpu", ["OpenVINOExecutionProvider"]),
        ("cpu", ["CoreMLExecutionProvider", "CPUExecutionProvider"]),
    ):
        sec, sec_sess = _mock_section_model(device=device, providers=providers)
        assert sec._uses_cpu_dynamic_int8() is False
        sec.classify_batch(sec_contexts)
        assert sec_sess.batch_sizes == [len(sec_contexts)]

        pap, pap_sess = _mock_paper_model(device=device, providers=providers)
        assert pap._uses_cpu_dynamic_int8() is False
        pap.classify_batch(paper_items)
        assert pap_sess.batch_sizes == [len(paper_items)]

        ner, ner_sess = _mock_ner_parser(device=device, providers=providers)
        assert ner._uses_cpu_dynamic_int8() is False
        ner.parse_batch(list(core.REFS), batch_size=8)
        assert ner_sess.batch_sizes == [len(core.REFS)]


def test_cpu_int8_env_off_allows_batching_for_unquantized_mocks(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "0")
    sec_contexts = _core_section_contexts()
    paper_items: list[PaperClassifierItem] = list(core.ITEMS)

    sec, sec_sess = _mock_section_model(device="cpu")
    assert sec._uses_cpu_dynamic_int8() is False
    sec.classify_batch(sec_contexts)
    assert sec_sess.batch_sizes == [len(sec_contexts)]

    pap, pap_sess = _mock_paper_model(device="cpu")
    assert pap._uses_cpu_dynamic_int8() is False
    pap.classify_batch(paper_items)
    assert pap_sess.batch_sizes == [len(paper_items)]

    ner, ner_sess = _mock_ner_parser(device="cpu")
    assert ner._uses_cpu_dynamic_int8() is False
    ner.parse_batch(list(core.REFS), batch_size=8)
    assert ner_sess.batch_sizes == [len(core.REFS)]


def test_prequantized_on_disk_dql_model_enforces_batch_size_one_even_with_env_off(
    tmp_path: Path, monkeypatch
) -> None:
    """A pre-quantized ONNX file containing DynamicQuantizeLinear always runs bs=1 on CPU."""
    monkeypatch.setenv("BIBR_CPU_INT8", "0")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "0")
    sec_contexts = _core_section_contexts()
    paper_items: list[PaperClassifierItem] = list(core.ITEMS)

    sec_bundle = _build_tiny_dql_bundle(core._bundle("section"), tmp_path / "sec")
    sec_model = OnnxSectionClassifierModel(sec_bundle, device="cpu")
    assert sec_model._uses_cpu_dynamic_int8() is True
    sec_spy = _SpySession(sec_model.session)
    sec_model.session = sec_spy
    sec_out = sec_model.classify_batch(sec_contexts, max_length=32)
    assert sec_spy.batch_sizes == [1] * len(sec_contexts)
    assert [(p.canonical_type.value, p.is_top_level, round(p.score, 4)) for p in sec_out] == (
        core.SECTION_GOLDEN
    )

    pap_bundle = _build_tiny_dql_bundle(core._bundle("paper"), tmp_path / "pap")
    pap_model = OnnxPaperClassifierModel(pap_bundle, device="cpu")
    assert pap_model._uses_cpu_dynamic_int8() is True
    pap_spy = _SpySession(pap_model.session)
    pap_model.session = pap_spy
    pap_out = pap_model.classify_batch(paper_items)
    assert pap_spy.batch_sizes == [1] * len(paper_items)
    assert [
        (
            p.oecd_l1,
            round(p.oecd_l1_score, 4),
            p.oecd_l2,
            round(p.oecd_l2_score, 4),
            p.paper_type,
            round(p.paper_type_score, 4),
        )
        for p in pap_out
    ] == core.PAPER_GOLDEN

    ner_bundle = _build_tiny_dql_bundle(core._bundle("ner"), tmp_path / "ner")
    ner_parser = OnnxRefParser(ner_bundle, device="cpu")
    assert ner_parser._uses_cpu_dynamic_int8() is True
    ner_spy = _SpySession(ner_parser.session)
    ner_parser.session = ner_spy
    ner_out = ner_parser.parse_batch(list(core.REFS), batch_size=32)
    assert ner_spy.batch_sizes == [1] * len(core.REFS)
    assert ner_out == core.NER_GOLDEN


def test_force_small_graph_opt_enables_cpu_dynamic_int8_on_tiny_fixtures(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")

    sec = OnnxSectionClassifierModel(core._bundle("section"), device="cpu")
    pap = OnnxPaperClassifierModel(core._bundle("paper"), device="cpu")
    ner = OnnxRefParser(core._bundle("ner"), device="cpu")
    assert sec._uses_cpu_dynamic_int8() is True
    assert pap._uses_cpu_dynamic_int8() is True
    assert ner._uses_cpu_dynamic_int8() is True


def test_paper_classifier_cpu_dp_matches_serial_with_and_without_arena_shrink(
    tmp_path: Path, monkeypatch
) -> None:
    """Paper classifier LPT CPU DP at bs=1 matches serial both with and without arena shrink."""
    monkeypatch.setenv("BIBR_CPU_INT8", "0")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "0")
    pap_bundle = _build_tiny_dql_bundle(core._bundle("paper"), tmp_path / "pap_dp")

    items: list[PaperClassifierItem] = [
        (
            f"Paper {i} " + ("memory " * ((i % 4) + 1)),
            "Participants sleep science results discussion. " * ((i % 3) + 1),
        )
        for i in range(12)
    ]

    for arena in ("false", "true"):
        monkeypatch.setenv("ML_ONNX_CPU_ARENA", arena)
        monkeypatch.setenv("ML_ONNX_CPU_ARENA_SHRINK", "true")
        model = OnnxPaperClassifierModel(pap_bundle, device="cpu")
        assert model._uses_cpu_dynamic_int8() is True
        spy = _SpySession(model.session)
        model.session = spy

        with monkeypatch.context() as m:
            m.setattr(
                "bibr.utils.onnx_providers.cpu_data_parallel_workers",
                lambda *_a, **_kw: 1,
            )
            serial = model.classify_batch(items)
        assert spy.batch_sizes == [1] * len(items)

        spy.reset()
        with ThreadPoolExecutor(max_workers=3) as pool, monkeypatch.context() as m:
            m.setattr("bibr.utils.onnx_providers.get_cpu_inference_pool", lambda: pool)
            m.setattr(
                "bibr.utils.onnx_providers.cpu_data_parallel_workers",
                lambda *_a, **_kw: 3,
            )
            parallel = model.classify_batch(items)
        assert spy.batch_sizes == [1] * len(items)
        assert parallel == serial


# ---------------------------------------------------------------------------
# 3. Live cached production ONNX model tests (run when cached locally)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_LIVE_SECTION_V7 / "bibr_onnx.json").is_file(),
    reason="live cached section_classifier v7 ONNX bundle not present locally",
)
def test_live_section_classifier_v7_cpu_int8_batch_independence(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    model = OnnxSectionClassifierModel(_LIVE_SECTION_V7, device="cpu")
    assert model._uses_cpu_dynamic_int8() is True
    spy = _SpySession(model.session)
    model.session = spy

    long_body = (
        "Participants (N = 248) were recruited and randomly assigned to experimental "
        "conditions while 64-channel scalp EEG was recorded continuously at 1000 Hz. "
    ) * 6
    short_heading = HeaderContext(
        "Funding", "Supported by NSF grant BCS-2041234.", 0.87, "Ack", "Refs"
    )
    long_heading = HeaderContext("2. Methods", long_body, 0.22, "1. Introduction", "3. Results")
    items = [
        HeaderContext(
            "Abstract", "We investigate memory consolidation during sleep.", 0.02, "", "Intro"
        ),
        long_heading,
        HeaderContext(
            "3. Results", "Accuracy was 84.2% vs 76.1%, p = 0.0015.", 0.56, "Methods", "Disc"
        ),
        HeaderContext("4. Discussion", long_body[:600], 0.72, "Results", "Funding"),
        short_heading,
        HeaderContext(
            "Ethics Statement", "Approved by IRB protocol #2023-0412.", 0.94, "Funding", "Refs"
        ),
        HeaderContext("References", "[1] Rasch & Born (2013). Physiol Rev.", 0.99, "Ethics", ""),
    ]

    # Single-item predictions & exact raw logits.
    singles = []
    single_logits: dict[bytes, list[np.ndarray]] = {}
    for item in items:
        spy.reset()
        (pred,) = model.classify_batch([item])
        singles.append(pred)
        assert spy.batch_sizes == [1]
        ids_arr, outs = spy.calls[0]
        single_logits[ids_arr.tobytes()] = outs

    # Short heading beside very long neighbor.
    spy.reset()
    paired = model.classify_batch([short_heading, long_heading])
    assert spy.batch_sizes == [1, 1]
    assert paired[0] == singles[4]
    assert paired[1] == singles[1]

    # Full batch, reversed order, and chunk-boundary shifted batch.
    spy.reset()
    batched = model.classify_batch(items)
    assert spy.batch_sizes == [1] * len(items)
    for ids_arr, outs in spy.calls:
        expected = single_logits[ids_arr.tobytes()]
        np.testing.assert_array_equal(outs[0], expected[0])
        np.testing.assert_array_equal(outs[1], expected[1])

    spy.reset()
    reversed_out = list(reversed(model.classify_batch(list(reversed(items)))))
    assert spy.batch_sizes == [1] * len(items)

    spy.reset()
    shifted_out = model.classify_batch([long_heading, *items])[1:]
    assert spy.batch_sizes == [1] * (len(items) + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles


@pytest.mark.skipif(
    not (_LIVE_NER_V8 / "bibr_onnx.json").is_file(),
    reason="live cached ner/parser v8 ONNX bundle not present locally",
)
def test_live_ner_parser_v8_cpu_int8_batch_independence(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    parser = OnnxRefParser(_LIVE_NER_V8, device="cpu")
    assert parser._uses_cpu_dynamic_int8() is True
    spy = _SpySession(parser.session)
    parser.session = spy

    short_ref = "Doe, A. (2021). Short note. Nature, 12, 1-2."
    long_ref = (
        "Van Der Berg, K. L., Kowalski, M. P., Al-Mansoor, H., Nakamura, T., O'Connor, S. E., "
        "Fernandez-Ruiz, A., Johansson, E. M., Lindqvist, P., Chen, Y.-W., Patel, R. K., "
        "Subramanian, V., & Rossi, G. (2023). Multi-center longitudinal neuroimaging and "
        "transcriptomic characterization of frontoparietal functional connectivity changes across "
        "sleep deprivation and recovery sleep. Nature Neuroscience, 26(11), 1842-1869. "
        "https://doi.org/10.1038/s41593-023-01482-7 PMID: 37891234"
    )
    refs = [
        short_ref,
        long_ref,
        "Rasch, B., & Born, J. (2013). About sleep's role in memory. Physiological Reviews, 93(2), 681-766.",
        "Diekelmann, S., & Born, J. (2010). The memory function of sleep. Nature Reviews Neuroscience, 11(2), 114-126.",
        "Smith, J. (2018). Erratum. Science, 360, 12.",
        "Tononi, G., & Cirelli, C. (2014). Sleep and the price of plasticity. Neuron, 81(1), 12-34.",
        "Walker, M. P. (2009). The role of sleep in cognition and emotion. Ann N Y Acad Sci, 1156, 168-197.",
        "Klinzing, J. G., Niethard, N., & Born, J. (2019). Mechanisms of systems memory consolidation during sleep. Nature Neuroscience, 22(10), 1598-1610.",
        "Stickgold, R. (2005). Sleep-dependent memory consolidation. Nature, 437(7063), 1272-1278.",
        "Buzsaki, G. (2015). Hippocampal sharp wave-ripple: A cognitive biomarker. Hippocampus, 25(10), 1073-1188.",
    ]

    singles = []
    single_emissions: dict[bytes, np.ndarray] = {}
    for ref in refs:
        spy.reset()
        (parsed,) = parser.parse_batch([ref], batch_size=32)
        singles.append(parsed)
        assert spy.batch_sizes == [1]
        ids_arr, outs = spy.calls[0]
        single_emissions[ids_arr.tobytes()] = outs[0]

    # Short ref beside long neighbor.
    spy.reset()
    paired = parser.parse_batch([short_ref, long_ref], batch_size=32)
    assert spy.batch_sizes == [1, 1]
    assert paired == [singles[0], singles[1]]

    # Full batch, reversed order, and chunk-boundary shifted batch.
    spy.reset()
    batched = parser.parse_batch(refs, batch_size=32)
    assert spy.batch_sizes == [1] * len(refs)
    for ids_arr, outs in spy.calls:
        np.testing.assert_array_equal(outs[0], single_emissions[ids_arr.tobytes()])

    spy.reset()
    reversed_out = list(reversed(parser.parse_batch(list(reversed(refs)), batch_size=32)))
    assert spy.batch_sizes == [1] * len(refs)

    spy.reset()
    shifted_out = parser.parse_batch([long_ref, *refs], batch_size=32)[1:]
    assert spy.batch_sizes == [1] * (len(refs) + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles


@pytest.mark.skipif(
    not (_LIVE_PAPER_V3 / "bibr_onnx.json").is_file(),
    reason="live cached paper_classifier v3 ONNX bundle not present locally",
)
def test_live_paper_classifier_v3_cpu_int8_batch_independence(monkeypatch) -> None:
    monkeypatch.setenv("BIBR_CPU_INT8", "1")
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT", "1")
    model = OnnxPaperClassifierModel(_LIVE_PAPER_V3, device="cpu")
    assert model.input_template == INPUT_TEMPLATE_V2
    assert model._uses_cpu_dynamic_int8() is True
    spy = _SpySession(model.session)
    model.session = spy

    short_paper = PaperClassificationInput(
        title="Correction: Sleep and memory",
        banner="Corrigendum",
        journal="Nature",
        abstract="In the originally published article, Table 2 contained a typographical error.",
    )
    long_paper = PaperClassificationInput(
        title="Thalamocortical-hippocampal coupling causally drives spatial memory consolidation during non-REM sleep",
        banner="Original Research Article",
        journal="Nature Neuroscience",
        keywords="sleep; memory consolidation; spindles; ripples; two-photon imaging",
        stats="pages=14; words=7800; refs=68; visuals=7; abstract=yes",
        headings="Abstract | 1. Introduction | 2. Results | 3. Discussion | 4. Methods | References",
        abstract=(
            "We combined two-photon calcium imaging with high-density Neuropixels recordings in "
            "freely behaving mice across 48 hours of sleep-wake cycles following spatial navigation "
            "learning and found that coupled ripple-spindle reactivation predicts recall. "
        )
        * 5,
        excerpt="Figure 1 shows the experimental timeline across CA1 and mPFC. " * 10,
    )
    items: list[PaperClassifierItem] = [
        short_paper,
        long_paper,
        PaperClassificationInput(
            title="A systematic review of transformer architectures for clinical NLP",
            banner="Review Article",
            journal="Journal of Biomedical Informatics",
            abstract="We systematically reviewed 118 studies evaluating language models on clinical text.",
        ),
        PaperClassificationInput(
            title="Fiscal policy multipliers under zero lower bound constraints",
            banner="Research Article",
            journal="Journal of Monetary Economics",
            abstract="Using a New Keynesian DSGE model, we quantify government spending multipliers.",
        ),
        PaperClassificationInput(
            title="Comment on 'Climate sensitivity estimates from paleoclimate archives'",
            banner="Commentary",
            journal="Science",
            abstract="We argue that recent Bayesian reconstructions underestimate cloud feedback uncertainty.",
        ),
        PaperClassificationInput(
            title="CRISPR-Cas9 base editing corrects pathogenic mutations in primary human hepatocytes",
            banner="Article",
            journal="Nature Biotechnology",
            abstract="Adenine base editors delivered via lipid nanoparticles achieved 72% on-target editing.",
        ),
    ]

    singles = []
    single_logits: dict[bytes, list[np.ndarray]] = {}
    for item in items:
        spy.reset()
        (pred,) = model.classify_batch([item])
        singles.append(pred)
        assert spy.batch_sizes == [1]
        ids_arr, outs = spy.calls[0]
        single_logits[ids_arr.tobytes()] = outs

    # Short paper beside very long paper.
    spy.reset()
    paired = model.classify_batch([short_paper, long_paper])
    assert spy.batch_sizes == [1, 1]
    assert paired[0] == singles[0]
    assert paired[1] == singles[1]

    # Full batch, reversed order, and chunk-boundary shifted batch.
    spy.reset()
    batched = model.classify_batch(items)
    assert spy.batch_sizes == [1] * len(items)
    for ids_arr, outs in spy.calls:
        expected = single_logits[ids_arr.tobytes()]
        for head_idx in range(3):
            np.testing.assert_array_equal(outs[head_idx], expected[head_idx])

    spy.reset()
    reversed_out = list(reversed(model.classify_batch(list(reversed(items)))))
    assert spy.batch_sizes == [1] * len(items)

    spy.reset()
    shifted_out = model.classify_batch([long_paper, *items])[1:]
    assert spy.batch_sizes == [1] * (len(items) + 1)

    assert batched == singles
    assert reversed_out == singles
    assert shifted_out == singles

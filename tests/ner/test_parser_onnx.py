"""ONNX reference parser parity against ``RefParser`` on a tiny random model."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchcrf")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from bibr.ner.parser_onnx import OnnxRefParser  # noqa: E402
from tests import onnx_fixtures as fx  # noqa: E402

REFS = [
    "Smith J (2020). Memory and consciousness. Journal of science, 26(1), 1-12.",
    "Doe A. 2021. Sleep. Journal 12: 1.",
    "",
    "smith doe smith doe smith doe smith doe smith doe smith doe smith doe smith doe smith",  # > max_seq_len
    "   ",
    "Doe A, Smith J (2020) methods results discussion",
]


@pytest.fixture
def pair(monkeypatch, tmp_path):
    model = fx.tiny_ner_model(monkeypatch)
    tok = fx.tiny_tokenizer()
    bundle = fx.export_ner_bundle(model, tok, tmp_path)
    return fx.torch_ref_parser(model, tok), OnnxRefParser(bundle, device="cpu"), tmp_path


def test_emissions_match_torch_on_padded_batch(pair):
    torch_parser, onnx_parser, _ = pair
    texts = [r for r in REFS if r.strip()]
    enc = torch_parser.tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=16,
        return_tensors="pt",
        add_special_tokens=False,
    )
    model = torch_parser.model
    with torch.no_grad():
        hidden = model.encoder(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).last_hidden_state
        zeros = torch.zeros((hidden.shape[0], hidden.shape[1], model.feature_dim))
        hidden = hidden + model.feature_proj(zeros * torch.sigmoid(model.feature_gate))
        expected = model.linear(hidden).numpy()
    got = onnx_parser._emissions(enc["input_ids"].numpy(), enc["attention_mask"].numpy())
    mask = enc["attention_mask"].numpy().astype(bool)
    assert np.abs(expected - got)[mask].max() < 1e-4


def test_parse_and_parse_batch_match_torch(pair):
    torch_parser, onnx_parser, _ = pair
    assert onnx_parser.parse_batch(REFS, batch_size=2) == torch_parser.parse_batch(
        REFS, batch_size=2
    )
    assert [onnx_parser.parse(r) for r in REFS] == [torch_parser.parse(r) for r in REFS]
    assert onnx_parser.parse("") == {} and onnx_parser.parse("   ") == {}


def test_parse_batch_preserves_order_and_empties(pair):
    _torch_parser, onnx_parser, _ = pair
    out = onnx_parser.parse_batch(["", REFS[0], "   ", REFS[1]], batch_size=1)
    assert out[0] == {} and out[2] == {}
    assert out[1] == onnx_parser.parse(REFS[0])
    assert out[3] == onnx_parser.parse(REFS[1])


def test_loader_selects_onnx_for_local_bundle(pair, monkeypatch):
    _torch_parser, _onnx_parser, root = pair
    from bibr.config import GlobalSettings
    from bibr.ner.runtime import load_ref_parser

    monkeypatch.setenv("ML_RUNTIME", "auto")
    parser = load_ref_parser(str(root), device="cpu", revision=None, settings=GlobalSettings())
    assert isinstance(parser, OnnxRefParser)
    # A checkpoint *file* next to the bundle resolves too (NER_PARSER_CKPT style).
    ckpt = root / "best.pt"
    ckpt.write_bytes(b"")
    parser = load_ref_parser(str(ckpt), device="cpu", revision=None, settings=GlobalSettings())
    assert isinstance(parser, OnnxRefParser)


def test_the_torch_runtime_runs_a_parser_that_has_no_torch_checkpoint_on_onnx(pair, monkeypatch):
    _torch_parser, _onnx_parser, root = pair
    from bibr.config import GlobalSettings
    from bibr.ner.runtime import load_ref_parser

    monkeypatch.setenv("ML_RUNTIME", "torch")
    # The directory holds the ONNX bundle (onnx/) and no torch checkpoint file.
    parser = load_ref_parser(str(root), device="cpu", revision=None, settings=GlobalSettings())
    assert isinstance(parser, OnnxRefParser)


def test_parse_batch_records_per_ref_diagnostics_in_input_order(pair):
    _torch_parser, onnx_parser, _ = pair
    out = onnx_parser.parse_batch(REFS, batch_size=2)
    assert len(out) == len(REFS)
    diags = onnx_parser.last_diagnostics
    assert len(diags) == len(REFS)
    # Empty/whitespace entries get neutral diagnostics without consuming slots.
    assert diags[2] == {"truncated": False, "min_marginal": None, "mean_marginal": None}
    assert diags[4] == {"truncated": False, "min_marginal": None, "mean_marginal": None}
    # REFS[3] exceeds max_seq_len=16; others do not.
    assert [d["truncated"] for d in diags] == [False, False, False, True, False, False]
    assert onnx_parser.last_truncated_count == 1
    for idx in (0, 1, 3, 5):
        min_m = diags[idx]["min_marginal"]
        mean_m = diags[idx]["mean_marginal"]
        assert min_m is not None and mean_m is not None
        assert 0.0 <= min_m <= mean_m <= 1.0


def test_parse_batch_diagnostics_match_crf_marginals_directly(pair):
    from bibr.ner.crf_numpy import marginals, viterbi_decode
    from bibr.utils.onnx_tokenizer import encode_batch

    _torch_parser, onnx_parser, _ = pair
    text = REFS[0]
    onnx_parser.parse_batch([text], batch_size=1)
    diag = onnx_parser.last_diagnostics[0]

    batch = encode_batch(
        onnx_parser.tokenizer,
        [text],
        max_length=onnx_parser.max_seq_len,
        add_special_tokens=False,
    )
    emissions = onnx_parser._emissions(batch.input_ids, batch.attention_mask)
    path = viterbi_decode(
        emissions,
        batch.attention_mask,
        start_transitions=onnx_parser.start_transitions,
        end_transitions=onnx_parser.end_transitions,
        transitions=onnx_parser.transitions,
    )[0]
    seq_len = int(batch.attention_mask[0].sum())
    post = marginals(
        emissions[0, :seq_len],
        start_transitions=onnx_parser.start_transitions,
        end_transitions=onnx_parser.end_transitions,
        transitions=onnx_parser.transitions,
    )
    probs = post[np.arange(seq_len), path]
    assert diag["min_marginal"] == pytest.approx(float(probs.min()))
    assert diag["mean_marginal"] == pytest.approx(float(probs.mean()))


def test_parse_batch_diagnostics_survive_gpu_oom_splits(pair):
    from tests.test_gpu_oom_retries import ARENA_OOM, _on_failing_gpu

    _torch_parser, onnx_parser, _ = pair
    expected_out = onnx_parser.parse_batch(REFS, batch_size=4)
    expected_diags = list(onnx_parser.last_diagnostics)
    expected_trunc = onnx_parser.last_truncated_count

    _on_failing_gpu(onnx_parser, ARENA_OOM, fits=1)
    got_out = onnx_parser.parse_batch(REFS, batch_size=4)
    assert got_out == expected_out
    assert onnx_parser.last_diagnostics == expected_diags
    assert onnx_parser.last_truncated_count == expected_trunc

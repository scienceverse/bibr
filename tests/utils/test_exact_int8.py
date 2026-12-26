"""INT8 matrix products add up exactly on every processor.

Without VNNI, ONNX Runtime's fast x86 kernels clip sums of two products at 16
bits. The first two tests run a real session: on such a processor (GitHub's
runners often have one) they check the switch to exact kernels, elsewhere that
the default kernels are exact.
"""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

import numpy as np
import pytest

from bibr.statement_tagger import runtime
from bibr.utils import onnx_providers
from bibr.utils.onnx_graph_opt import (
    _DT_FLOAT,
    _DT_INT32,
    _DT_UINT8,
    _OPT_SCHEMA_VERSION,
    _load_onnx,
    _make_tensor_value_info,
    _OnnxGraph,
    _OnnxInit,
    _OnnxModel,
    _OnnxNode,
    get_optimized_model_path,
)

ort = pytest.importorskip("onnxruntime")

_NAME = "NER reference parser (ONNX)"
_CPU = ["CPUExecutionProvider"]


@pytest.fixture
def cache(monkeypatch, tmp_path) -> Path:
    """An empty graph cache, with bibr's rewrites on for small models too."""
    for name in ("BIBR_ORT_GRAPH_CACHE", "BIBR_ONNX_GRAPH_OPT", "BIBR_CPU_INT8"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
    monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _two_products(path: Path) -> tuple[Path, np.ndarray, list[np.ndarray]]:
    """A float model ``y1 = a @ w1, y2 = a @ w2``, an input and the weights.

    All are whole numbers that INT8 quantization keeps as they are (scale 1,
    zero point 0), and every pair of products is beyond 16 bits.
    """
    rng = np.random.default_rng(0)
    a = rng.integers(200, 256, (3, 128))
    a[0, 0] = 255
    weights = []
    for _ in range(2):
        w = rng.integers(100, 128, (128, 128))
        w[0] = 127
        w[:, ::2] *= -1
        weights.append(w)
    graph = _OnnxGraph(
        name="two_products",
        nodes=[
            _OnnxNode("MatMul", ["a", "w1"], ["y1"], name="/first/MatMul"),
            _OnnxNode("MatMul", ["a", "w2"], ["y2"], name="/second/MatMul"),
        ],
        initializers=[
            _OnnxInit.from_array(f"w{i}", w.astype(np.float32)) for i, w in enumerate(weights, 1)
        ],
        inputs=[_make_tensor_value_info("a", _DT_FLOAT, ["n", 128])],
        outputs=[_make_tensor_value_info(y, _DT_FLOAT, ["n", 128]) for y in ("y1", "y2")],
    )
    path.write_bytes(_OnnxModel(opsets=[("", 17)], graph=graph).encode())
    return path, a, weights


def _is_exact_mode(options) -> bool:
    try:
        return options.get_session_config_entry("session.x64quantprecision") == "1"
    except RuntimeError:  # no such entry
        return False


@pytest.mark.parametrize("clips", [None, True], ids=["this processor", "exact mode"])
def test_an_int8_model_gives_the_integer_products(monkeypatch, cache, tmp_path, clips):
    if clips is not None:
        monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: clips)
    path, a, weights = _two_products(tmp_path / "model.onnx")

    for _ in ("written to the cache", "read from the cache"):
        session, _ = onnx_providers.create_session(
            path, device="cpu", model_name=_NAME, allow_mlx=False, allow_openvino=False
        )
        for got, w in zip(session.run(None, {"a": a.astype(np.float32)}), weights, strict=True):
            np.testing.assert_array_equal(got, a @ w)

    nodes = _load_onnx(get_optimized_model_path(path, target_device="cpu", model_name=_NAME))
    assert [n.op_type for n in nodes.graph.nodes].count("MatMulInteger") == 2


def test_the_probe_tells_whether_sums_are_clipped(monkeypatch):
    onnx = pytest.importorskip("onnx")
    helper, types = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("MatMulInteger", ["a", "w"], ["y"])],
        "sum",
        [helper.make_tensor_value_info("a", types.UINT8, [1, 128])],
        [helper.make_tensor_value_info("y", types.INT32, [1, 1])],
        [onnx.numpy_helper.from_array(np.full((128, 1), 127, np.int8), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    session = ort.InferenceSession(model.SerializeToString(), providers=_CPU)
    total = session.run(None, {"a": np.full((1, 128), 255, np.uint8)})[0].item()
    assert runtime.clips_int8_sums(ort) is (total != 128 * 255 * 127)

    def no_session(*args, **kwargs):
        raise RuntimeError("no kernel for MatMulInteger")

    monkeypatch.setattr(ort, "InferenceSession", no_session)
    assert runtime.clips_int8_sums(ort) is False


@pytest.mark.parametrize("clips", [False, True])
def test_only_a_processor_that_clips_gets_exact_mode(monkeypatch, cache, tmp_path, clips):
    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: clips)
    monkeypatch.setattr(runtime, "clips_int8_sums", lambda ort: clips)
    path, _, _ = _two_products(tmp_path / "model.onnx")

    session, _ = onnx_providers.create_session(path, device="cpu", allow_mlx=False)
    assert _is_exact_mode(session.get_session_options()) is clips
    assert _is_exact_mode(onnx_providers.cpu_ort_session_options()) is clips

    pytest.importorskip("onnx")
    from tests.statement_tagger.bundle import write_bundle

    tagger = runtime.StatementTagger(write_bundle(tmp_path / "tagger"))
    assert _is_exact_mode(tagger._session.get_session_options()) is clips

    # Exact mode needs a zero point of its own for each product.
    rewritten = get_optimized_model_path(path, target_device="cpu", model_name=_NAME)
    nodes = _load_onnx(rewritten).graph.nodes
    zero_points = {n.inputs[3] for n in nodes if n.op_type == "MatMulInteger"}
    assert len(zero_points) == (2 if clips else 1)


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="x86 only")
def test_a_model_that_exact_mode_refuses_opens_without_it(monkeypatch, cache, tmp_path, caplog):
    """A custom INT8 model whose two products share a weight: ORT cannot convert it twice."""
    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: True)
    outputs = ("y1", "y2")
    tensors = {"w": np.full((2, 1), 100, np.int8), "za": np.uint8(0), "zw": np.int8(0)}
    graph = _OnnxGraph(
        name="shared",
        nodes=[_OnnxNode("MatMulInteger", ["a", "w", "za", "zw"], [y], name=y) for y in outputs],
        initializers=[_OnnxInit.from_array(name, tensor) for name, tensor in tensors.items()],
        inputs=[_make_tensor_value_info("a", _DT_UINT8, [1, 2])],
        outputs=[_make_tensor_value_info(y, _DT_INT32, [1, 1]) for y in outputs],
    )
    path = tmp_path / "model.onnx"
    path.write_bytes(_OnnxModel(opsets=[("", 17)], graph=graph).encode())

    session, _ = onnx_providers.create_session(path, device="cpu", allow_mlx=False)

    assert [y.item() for y in session.run(None, {"a": np.array([[1, 2]], np.uint8)})] == [300, 300]
    assert "does not open with exact INT8 sums" in caplog.text


def test_cache_files_of_the_two_kinds_of_processor_are_kept_apart(monkeypatch, cache, tmp_path):
    path, _, _ = _two_products(tmp_path / "model.onnx")
    size = path.stat().st_size
    fingerprint = onnx_providers._model_content_fingerprint(path, path, size)

    def names() -> tuple[str, str]:
        rewritten = get_optimized_model_path(path, target_device="cpu", model_name=_NAME)
        return rewritten.name, onnx_providers._graph_cache_path(path, _CPU, ort).name

    def digest(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()[:24]

    monkeypatch.setattr(onnx_providers, "_cpu_has_avx512", lambda: False)
    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: False)
    exact = names()
    # Where nothing is clipped, the names carry no flag.
    cache_ver = (
        onnx_providers._GRAPH_CACHE_VERSION
        if onnx_providers._ort_prepack_cache_enabled(ort)
        else "v3"
    )
    isa_extra = onnx_providers._cpu_extra_isa_flags()
    assert exact == (
        digest(f"{_OPT_SCHEMA_VERSION}|{fingerprint}|{size}|cpu|fp16=0|int8=1|{_NAME.lower()}")
        + "_opt.onnx",
        digest(
            f"{cache_ver}|{fingerprint}|{size}|{ort.__version__}|cpu|{platform.machine()}{isa_extra}"
        ),
    )

    monkeypatch.setattr(onnx_providers, "cpu_clips_int8_sums", lambda ort: True)
    assert not set(names()) & set(exact)

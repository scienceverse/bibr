"""Tests for Target #4 runtime & memory optimizations.

Covers:
- AE3-TL CUDA mixed-FP16 + BN folding + chain propagation + output pruning (and CPU FP32 preservation)
- TableRecognizer LUT preprocess parity, CUDA batching / tail padding / OOM fallback, single-queue MLX path
- MLX layout compiler & session generalization for AE3-TL (images input, Abs, ReduceMean, Gemm, output pruning)
- OpenVINO table_tsr profile & architecture gating (x86 ORT vs ARM64 OpenVINO)
- MFR 1.5 CPU chunk parallelism (5-8 formulas), corrupt split-decoder cache unlink, step arena shrink
- CUDA session CPU thread capping + no-spinning + stale cache regex cleanup
- NativeTextStage page-image release for inline_formula-only pages & disabled specialists
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from bibr.ocr.table_tsr import _TSR_NORM_LUT, TableRecognizer
from bibr.pipeline.stages.native_text import _release_unneeded_page_images
from bibr.utils import onnx_providers
from bibr.utils.mlx_layout import MlxLayoutSession, _extract_layout_bundle, should_try_mlx_layout
from bibr.utils.onnx_graph_opt import (
    _load_onnx,
    cpu_opt_cache_tag,
    get_optimized_model_path,
    prune_table_unused_outputs,
)
from bibr.utils.openvino_runtime import _resolve_model_profile, should_use_openvino_cpu


def _make_synthetic_ae3tl_onnx(path: Path) -> Path:
    """Build a synthetic AE3-TL-shaped D-FINE graph with BN, AIFI, decoder, Abs, Gemm, ReduceMean."""
    rng = np.random.default_rng(7)
    w_bb = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.2
    s_bb = rng.uniform(0.5, 1.5, size=(1, 8, 1, 1)).astype(np.float32)
    b_bb = rng.standard_normal((1, 8, 1, 1)).astype(np.float32) * 0.1
    w_enc = rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.2
    b_enc = rng.standard_normal((8,)).astype(np.float32) * 0.1
    w_aifi = rng.standard_normal((8, 8)).astype(np.float32) * 0.2
    w_gemm = rng.standard_normal((16, 8)).astype(np.float32) * 0.2
    b_gemm = rng.standard_normal((16,)).astype(np.float32) * 0.1
    w_box = rng.standard_normal((4, 8)).astype(np.float32) * 0.2
    b_box = rng.standard_normal((4,)).astype(np.float32) * 0.1
    w_dec_conv = rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.2
    ln_w = np.ones((8,), dtype=np.float32)
    ln_b = np.zeros((8,), dtype=np.float32)
    inits = [
        numpy_helper.from_array(w_bb, "bb.w"),
        numpy_helper.from_array(s_bb, "bb.s"),
        numpy_helper.from_array(b_bb, "bb.b"),
        numpy_helper.from_array(w_enc, "enc.w"),
        numpy_helper.from_array(b_enc, "enc.b"),
        numpy_helper.from_array(w_aifi, "aifi.w"),
        numpy_helper.from_array(w_gemm, "gemm.w"),
        numpy_helper.from_array(b_gemm, "gemm.b"),
        numpy_helper.from_array(w_box, "box.w"),
        numpy_helper.from_array(b_box, "box.b"),
        numpy_helper.from_array(w_dec_conv, "dec.w"),
        numpy_helper.from_array(ln_w, "ln.w"),
        numpy_helper.from_array(ln_b, "ln.b"),
        numpy_helper.from_array(np.array([-1.5, 2.0], dtype=np.float32), "static_neg"),
        numpy_helper.from_array(np.array([-1, 4, 8], dtype=np.int64), "sh_148"),
        numpy_helper.from_array(np.array([-1, 8], dtype=np.int64), "sh_48"),
        numpy_helper.from_array(np.array([-1, 4, 16], dtype=np.int64), "sh_1416"),
        numpy_helper.from_array(np.array([-1, 4, 4], dtype=np.int64), "sh_144"),
        numpy_helper.from_array(np.array([1, 4], dtype=np.int64), "sh_14"),
    ]
    nodes = [
        helper.make_node("Abs", ["static_neg"], ["static_abs"], name="/static/Abs"),
        helper.make_node(
            "Conv",
            ["images", "bb.w"],
            ["bb_c"],
            name="/backbone/stages.0/blocks/blocks.0/conv/Conv",
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node("Mul", ["bb_c", "bb.s"], ["bb_m"], name="/backbone/stages.0/bn/Mul"),
        helper.make_node("Add", ["bb_m", "bb.b"], ["bb_a"], name="/backbone/stages.0/bn/Add"),
        helper.make_node("Relu", ["bb_a"], ["bb_r"], name="/backbone/stages.0/act/Relu"),
        helper.make_node(
            "Conv",
            ["bb_r", "enc.w", "enc.b"],
            ["enc_c"],
            name="/encoder/fpn_blocks.0/cv1/Conv",
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node("Relu", ["enc_c"], ["enc_r"], name="/encoder/fpn_blocks.0/act/Relu"),
        # A decoder Conv must stay FP32 under CUDA FP16 exclusions.
        helper.make_node(
            "Conv",
            ["enc_r", "dec.w"],
            ["dec_c"],
            name="/decoder/layers.0/conv/Conv",
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
        ),
        helper.make_node("Transpose", ["dec_c"], ["dec_t"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["dec_t", "sh_148"], ["dec_seq"]),
        helper.make_node(
            "MatMul",
            ["dec_seq", "aifi.w"],
            ["aifi_out"],
            name="/encoder/encoder.0/layers.0/self_attn/MatMul",
        ),
        helper.make_node(
            "LayerNormalization",
            ["aifi_out", "ln.w", "ln.b"],
            ["query_embeddings"],
            name="/decoder/norm/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node(
            "ReduceMean",
            ["query_embeddings"],
            ["rm_mean"],
            name="/decoder/lqe_layers.5/ReduceMean",
            axes=[-1],
            keepdims=1,
        ),
        helper.make_node("Abs", ["rm_mean"], ["rm_abs"], name="/decoder/lqe_layers.5/Abs"),
        helper.make_node("Add", ["query_embeddings", "rm_abs"], ["q_adj"]),
        helper.make_node("Reshape", ["q_adj", "sh_48"], ["q_2d"]),
        helper.make_node(
            "Gemm",
            ["q_2d", "gemm.w", "gemm.b"],
            ["logits_2d"],
            name="/decoder/dec_score_head.5/Gemm",
            alpha=1.0,
            beta=1.0,
            transB=1,
        ),
        helper.make_node("Reshape", ["logits_2d", "sh_1416"], ["logits"]),
        helper.make_node(
            "Gemm",
            ["q_2d", "box.w", "box.b"],
            ["boxes_2d"],
            name="/decoder/dec_bbox_head.5/Gemm",
            alpha=1.0,
            beta=1.0,
            transB=1,
        ),
        helper.make_node("Reshape", ["boxes_2d", "sh_144"], ["boxes"]),
        helper.make_node(
            "ConstantOfShape",
            ["sh_14"],
            ["encoder_indices"],
            value=numpy_helper.from_array(np.array([0], dtype=np.int64)),
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_ae3tl",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 8, 8])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4, 16]),
            helper.make_tensor_value_info("boxes", TensorProto.FLOAT, ["batch", 4, 4]),
            helper.make_tensor_value_info("query_embeddings", TensorProto.FLOAT, ["batch", 4, 8]),
            helper.make_tensor_value_info("encoder_indices", TensorProto.INT64, ["batch", 4]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return path


class TestAe3TlGraphOpt:
    def test_cuda_optimizes_backbone_encoder_convs_fp16_and_preserves_decoder_fp32(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "ae3tl.onnx")
        monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
        monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))

        # CPU path must stay strictly untouched FP32.
        assert cpu_opt_cache_tag(src, model_name="table_tsr") is None
        assert get_optimized_model_path(src, target_device="cpu", model_name="table_tsr") == src

        # CUDA path prunes unused outputs, folds BN, converts backbone/encoder Convs to FP16,
        # propagates Relu to FP16, and keeps decoder Conv / AIFI / LayerNorm / Gemm FP32.
        opt_p = get_optimized_model_path(src, target_device="cuda", model_name="table_tsr")
        assert opt_p != src and opt_p.is_file()

        opt_m = _load_onnx(opt_p)
        out_names = [o.name for o in opt_m.graph.outputs]
        assert out_names == ["logits", "boxes"]
        # Backbone Mul/Add BN nodes folded away.
        assert not any(n.name.endswith("/bn/Mul") for n in opt_m.graph.nodes)
        assert not any(n.name.endswith("/bn/Add") for n in opt_m.graph.nodes)

        inits = {i.name: i for i in opt_m.graph.initializers}
        conv_dtypes = {
            n.name: inits[n.inputs[1]].data_type for n in opt_m.graph.nodes if n.op_type == "Conv"
        }
        bb_convs = [dt for nm, dt in conv_dtypes.items() if nm.startswith("/backbone/stages.0/")]
        enc_convs = [
            dt for nm, dt in conv_dtypes.items() if nm.startswith("/encoder/fpn_blocks.0/")
        ]
        dec_convs = [dt for nm, dt in conv_dtypes.items() if nm.startswith("/decoder/layers.0/")]
        assert bb_convs == [TensorProto.FLOAT16]
        assert enc_convs == [TensorProto.FLOAT16]
        assert dec_convs == [TensorProto.FLOAT]

        # Verify numerical parity on ORT CPU (ORT CPU executes FP16 Conv + Cast graph).
        x = np.random.default_rng(1).random((2, 3, 8, 8), dtype=np.float32)
        ref_sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
        opt_sess = ort.InferenceSession(str(opt_p), providers=["CPUExecutionProvider"])
        ref_l, ref_b = ref_sess.run(["logits", "boxes"], {"images": x})
        opt_l, opt_b = opt_sess.run(["logits", "boxes"], {"images": x})
        np.testing.assert_allclose(opt_l, ref_l, atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(opt_b, ref_b, atol=2e-3, rtol=2e-3)

    def test_prune_table_unused_outputs_noop_when_already_pruned(self, tmp_path: Path) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "ae3tl.onnx")
        m = _load_onnx(src)
        assert prune_table_unused_outputs(m.graph) is True
        assert [o.name for o in m.graph.outputs] == ["logits", "boxes"]
        assert prune_table_unused_outputs(m.graph) is False

    def test_tatr_always_skipped_even_on_cuda(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "tatr.onnx")
        monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
        monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
        assert get_optimized_model_path(src, target_device="cuda", model_name="tatr") == src

    def test_fp16_underflow_guard_keeps_subnormal_conv_in_fp32(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "ae3tl_sub.onnx")
        # Make encoder Conv weights mostly FP16 subnormals (< 6.1e-5) like input_proj.2.
        m = onnx.load(str(src))
        for init in m.graph.initializer:
            if init.name == "enc.w":
                tiny = np.full((8, 8, 1, 1), 1e-5, dtype=np.float32)
                init.CopyFrom(numpy_helper.from_array(tiny, "enc.w"))
        onnx.save(m, str(src))

        monkeypatch.setenv("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "1")
        monkeypatch.setenv("BIBR_ORT_CACHE_DIR", str(tmp_path / "cache"))
        opt_p = get_optimized_model_path(src, target_device="cuda", model_name="table_tsr")
        opt_m = _load_onnx(opt_p)
        inits = {i.name: i for i in opt_m.graph.initializers}
        conv_dtypes = {
            n.name: inits[n.inputs[1]].data_type for n in opt_m.graph.nodes if n.op_type == "Conv"
        }
        assert [dt for nm, dt in conv_dtypes.items() if nm.startswith("/backbone/")] == [
            TensorProto.FLOAT16
        ]
        assert [dt for nm, dt in conv_dtypes.items() if nm.startswith("/encoder/")] == [
            TensorProto.FLOAT
        ]


class TestTableRecognizerRuntime:
    def test_preprocess_lut_is_bit_identical_for_all_256_levels(self) -> None:
        vals = np.arange(256, dtype=np.uint8)
        ref = vals.astype(np.float32) / np.float32(255.0)
        np.testing.assert_array_equal(_TSR_NORM_LUT, ref)

        img = Image.fromarray(
            np.random.default_rng(3).integers(0, 256, size=(120, 90, 3), dtype=np.uint8)
        )
        got = TableRecognizer.preprocess(img, turn=1)
        im = img.resize((768, 768), Image.Resampling.BILINEAR).rotate(-90)
        expected = np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1)[None]).astype(
            np.float32
        ) / np.float32(255.0)
        np.testing.assert_array_equal(got, expected)

    def test_cuda_recognize_batch_batches_pads_tail_and_falls_back_on_oom(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"stub")
        monkeypatch.setenv("BIBR_TABLE_CUDA_BATCH", "2")
        seen_batches: list[int] = []
        oom_once = [False]

        def fake_run(names, feed):
            b = int(feed["images"].shape[0])
            seen_batches.append(b)
            if oom_once[0] and b > 1:
                oom_once[0] = False
                raise RuntimeError("CUDA out of memory: BFCArena Failed to allocate memory")
            logits = np.full((b, 4, 16), -8.0, dtype=np.float32)
            boxes = np.zeros((b, 4, 4), dtype=np.float32)
            for i in range(b):
                # Encode mean pixel intensity into box cx so we verify per-page alignment.
                val = float(feed["images"][i].mean())
                logits[i, 0, 2] = 4.0
                boxes[i, 0] = [val, 0.5, 0.2, 0.1]
            return [logits, boxes]

        session = SimpleNamespace(
            get_outputs=lambda: [
                SimpleNamespace(name="logits", shape=["batch", 4, 16]),
                SimpleNamespace(name="boxes", shape=["batch", 4, 4]),
            ],
            get_inputs=lambda: [SimpleNamespace(name="images")],
            run=fake_run,
        )
        monkeypatch.setattr(
            "bibr.utils.onnx_providers.create_session", lambda *a, **kw: (session, "cuda")
        )
        rec = TableRecognizer(model_id=str(model), revision=None, device="cuda")

        pages = [(Image.new("RGB", (64, 64), (v, v, v)), 0) for v in (51, 102, 153)]
        res = rec.recognize_batch(pages)
        # 3 pages with bs=2 -> chunks [2, 1] with tail padded to 2 -> [2, 2]!
        assert seen_batches == [2, 2]
        assert len(res) == 3
        for idx, v in enumerate((51, 102, 153)):
            cx = (res[idx][0].x0 + res[idx][0].x1) / 2.0
            assert cx == pytest.approx(v / 255.0, abs=1e-3)

        # Now trigger GPU OOM on chunk 0 -> gracefully retries page-by-page and lowers cap to 1.
        seen_batches.clear()
        oom_once[0] = True
        res2 = rec.recognize_batch(pages[:2])
        assert seen_batches == [2, 1, 1]
        assert len(res2) == 2
        assert rec._cuda_batch_cap == 1

        # Reset cap and trigger GPU OOM specifically on a PADDED 1-page tail (actual_b=1, feed_b=2)!
        rec._cuda_batch_cap = None
        seen_batches.clear()
        calls = [0]

        def fake_run_tail_oom(names, feed):
            calls[0] += 1
            b = int(feed["images"].shape[0])
            seen_batches.append(b)
            if calls[0] == 2 and b > 1:
                raise RuntimeError("CUDA out of memory: BFCArena Failed to allocate memory")
            logits = np.full((b, 4, 16), -8.0, dtype=np.float32)
            boxes = np.zeros((b, 4, 4), dtype=np.float32)
            return [logits, boxes]

        session.run = fake_run_tail_oom
        res3 = rec.recognize_batch(
            pages
        )  # 3 pages -> chunk0(2), chunk1(1 padded to 2 -> OOM -> 1!)
        assert seen_batches == [2, 2, 1]
        assert len(res3) == 3
        assert rec._cuda_batch_cap == 1

    def test_cpu_recognize_batch_runs_sequentially_for_single_queue_session(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"stub")
        pool_called = False

        def fail_pool(*a, **kw):
            nonlocal pool_called
            pool_called = True
            raise AssertionError("Should not dispatch single-queue MLX session onto CPU DP pool")

        monkeypatch.setattr("bibr.utils.onnx_providers.run_cpu_dp_bounded", fail_pool)
        session = SimpleNamespace(
            _optimal_requests=1,
            get_outputs=lambda: [
                SimpleNamespace(name="logits", shape=["batch", 4, 16]),
                SimpleNamespace(name="boxes", shape=["batch", 4, 4]),
            ],
            get_inputs=lambda: [SimpleNamespace(name="images")],
            run=lambda names, feed: [
                np.full((1, 4, 16), -8.0, dtype=np.float32),
                np.zeros((1, 4, 4), dtype=np.float32),
            ],
        )
        monkeypatch.setattr(
            "bibr.utils.onnx_providers.create_session", lambda *a, **kw: (session, "cpu")
        )
        rec = TableRecognizer(model_id=str(model), revision=None)
        pages = [(Image.new("RGB", (32, 32), "white"), 0) for _ in range(3)]
        assert len(rec.recognize_batch(pages)) == 3
        assert not pool_called


class _NumpyMlxShim:
    """Minimal pure-NumPy stand-in for ``mlx.core`` to verify MlxLayoutSession IR parity on Linux."""

    float32 = np.float32
    float16 = np.float16
    int32 = np.int32
    int64 = np.int64
    uint8 = np.uint8
    int8 = np.int8
    bool_ = np.bool_

    class _Fast:
        @staticmethod
        def layer_norm(x, w, b, eps):
            mean = np.mean(x, axis=-1, keepdims=True)
            var = np.var(x, axis=-1, keepdims=True)
            y = (x - mean) / np.sqrt(var + eps)
            if w is not None:
                y = y * w
            if b is not None:
                y = y + b
            return y.astype(np.float32)

    fast = _Fast()

    @staticmethod
    def array(x):
        return np.asarray(x)

    @staticmethod
    def eval(*args):
        return None

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b)

    @staticmethod
    def abs(x):
        return np.abs(x)

    @staticmethod
    def sigmoid(x):
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)

    @staticmethod
    def mean(x, axis=None, keepdims=False):
        return np.mean(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def sum(x, axis=None, keepdims=False):
        return np.sum(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def conv2d(x, w, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1):
        # x: (N, H, W, C_in), w: (C_out, kH, kW, C_in//groups)
        n, h, w_in, c_in = x.shape
        c_out, kh, kw, c_g = w.shape
        sh, sw = stride
        ph, pw = padding
        dh, dw = dilation
        xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
        oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        out = np.zeros((n, oh, ow, c_out), dtype=np.float32)
        c_out_g = c_out // groups
        for g in range(groups):
            for oy in range(oh):
                for ox in range(ow):
                    patch = xp[
                        :,
                        oy * sh : oy * sh + kh * dh : dh,
                        ox * sw : ox * sw + kw * dw : dw,
                        g * c_g : (g + 1) * c_g,
                    ]
                    wg = w[g * c_out_g : (g + 1) * c_out_g]
                    out[:, oy, ox, g * c_out_g : (g + 1) * c_out_g] = np.tensordot(
                        patch, wg, axes=([1, 2, 3], [1, 2, 3])
                    )
        return out


class TestMlxAndOpenVinoAe3Tl:
    def test_mlx_extract_and_exec_ae3tl_matches_ort_fp32(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "ae3tl.onnx")
        extracted = _extract_layout_bundle(src)
        assert extracted is not None
        spec, tensors = extracted
        assert spec["input_name"] == "images"
        assert [o["name"] for o in spec["outputs"]] == ["logits", "boxes"]
        ops = [n["op"] for n in spec["nodes"]]
        assert "Gemm" in ops and "ReduceMean" in ops and "Abs" in ops
        assert "ConvNhwc" in ops

        # Execute compiled IR via pure-NumPy MLX shim and compare against ORT CPU!
        sess = object.__new__(MlxLayoutSession)
        sess._mx = _NumpyMlxShim
        sess._spec = spec
        sess._input_name = spec["input_name"]
        sess._model_name = "table_tsr"
        sess._closed = False
        sess._consts = dict(tensors)
        sess._nodes = spec["nodes"]
        sess._free_after = spec["free_after"]
        sess._const_outputs = spec["const_outputs"]
        sess._out_names = [m["name"] for m in spec["outputs"]]
        sess._compiled_fn = None

        x = np.random.default_rng(19).random((2, 3, 8, 8), dtype=np.float32)
        mlx_l, mlx_b = sess.run(["logits", "boxes"], {"images": x})
        ref_sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
        ref_l, ref_b = ref_sess.run(["logits", "boxes"], {"images": x})
        np.testing.assert_allclose(mlx_l, ref_l, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(mlx_b, ref_b, atol=1e-5, rtol=1e-5)

        # should_try_mlx_layout accepts table_tsr (when size threshold & mlx_available pass).
        big = tmp_path / "big_ae3tl.onnx"
        big.write_bytes(b"\0" * 16)
        monkeypatch.setenv("BIBR_MLX_LAYOUT", "1")
        monkeypatch.setattr("bibr.utils.mlx_layout.mlx_available", lambda: True)
        big_resolved = big.resolve()
        orig_stat = Path.stat

        def fake_stat(self, *a, **kw):
            st = orig_stat(self, *a, **kw)
            if self == big_resolved:
                return SimpleNamespace(st_size=20_000_000, st_mode=st.st_mode)
            return st

        monkeypatch.setattr(Path, "stat", fake_stat)
        assert should_try_mlx_layout(big, model_name="table_tsr") is True

        # Verify create_session routes table_tsr to MLX layout (not shadowed by mlx_mmbert!).
        from bibr.utils.mlx_modernbert import should_try_mlx_mmbert

        monkeypatch.setenv("BIBR_MLX_MMBERT", "1")
        monkeypatch.setattr("bibr.utils.mlx_modernbert.mlx_available", lambda: True)
        assert should_try_mlx_mmbert(big, model_name="table_tsr") is False
        sentinel = SimpleNamespace(get_providers=lambda: ["MLXExecutionProvider"])
        monkeypatch.setattr(
            "bibr.utils.mlx_layout.create_mlx_layout_session", lambda *a, **kw: sentinel
        )
        got_sess, got_dev = onnx_providers.create_session(
            big, device="cpu", model_name="table_tsr", allow_mlx=True, allow_openvino=False
        )
        assert got_sess is sentinel and got_dev == "cpu"

    def test_mlx_extract_resolves_symbolic_output_shapes_and_guards_empty_batch(
        self, tmp_path: Path
    ) -> None:
        src = _make_synthetic_ae3tl_onnx(tmp_path / "ae3tl_sym.onnx")
        # Make logits/boxes trailing dims symbolic in ONNX metadata.
        m = onnx.load(str(src))
        for o in m.graph.output:
            if o.name == "logits":
                o.type.tensor_type.shape.dim[1].dim_param = "dyn_q"
                o.type.tensor_type.shape.dim[2].dim_param = "dyn_c"
        onnx.save(m, str(src))
        extracted = _extract_layout_bundle(src)
        assert extracted is not None
        spec, _ = extracted
        out_shapes = {o["name"]: o["shape"] for o in spec["outputs"]}
        assert out_shapes["logits"] == ["batch", 4, 16]
        assert out_shapes["boxes"] == ["batch", 4, 4]

        sess = object.__new__(MlxLayoutSession)
        sess._mx = _NumpyMlxShim
        sess._input_name = "images"
        sess._closed = False
        sess._out_names = ["logits", "boxes"]
        with pytest.raises(ValueError, match="empty batch"):
            sess.run(["logits"], {"images": np.zeros((0, 3, 8, 8), dtype=np.float32)})
        with pytest.raises(ValueError, match="does not expose output"):
            sess.run(["query_embeddings"], {"images": np.zeros((1, 3, 8, 8), dtype=np.float32)})

    def test_openvino_table_tsr_profile_blocks_nncf_and_gates_arch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bibr.utils import openvino_runtime

        prof = _resolve_model_profile("table_tsr")
        assert prof.kind == "table_tsr"
        assert prof.dp is False and prof.max_streams == 1
        assert prof.force_f32 is True and prof.allow_int8_ir is False
        assert prof.allow_weight_compress is False

        model = tmp_path / "ae3tl.onnx"
        model.write_bytes(b"\0" * 2_000_000)
        monkeypatch.setenv("BIBR_ONNX_BACKEND", "auto")
        monkeypatch.setattr("bibr.utils.openvino_runtime.openvino_available", lambda: True)

        monkeypatch.setattr("platform.machine", lambda: "x86_64")
        assert should_use_openvino_cpu(model, model_name="table_tsr") is False

        monkeypatch.setattr("platform.machine", lambda: "arm64")
        assert should_use_openvino_cpu(model, model_name="table_tsr") is True

        # Even with BIBR_OPENVINO_INT8=1 and weight_compress=True, table_tsr MUST NOT call NNCF!
        monkeypatch.setenv("BIBR_OPENVINO_INT8", "1")
        monkeypatch.setattr(openvino_runtime, "nncf_available", lambda: True)
        monkeypatch.setattr(
            openvino_runtime,
            "_ensure_compressed_ir",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("NNCF called for table_tsr")),
        )
        fake_compiled = SimpleNamespace(
            inputs=[], outputs=[], get_property=lambda k: 1 if "REQUESTS" in k else "f32"
        )
        fake_core = SimpleNamespace(compile_model=lambda p, dev, cfg: fake_compiled)
        monkeypatch.setattr(openvino_runtime, "_get_ov_core", lambda: fake_core)
        with patch.dict("sys.modules", {"openvino": SimpleNamespace(__version__="2026.5")}):
            ov_sess = openvino_runtime.create_openvino_session(
                model, model_name="table_tsr", weight_compress=True
            )
        assert ov_sess._optimal_requests == 1


class TestMfrAndProviderFixes:
    def test_mfr_cpu_two_chunks_run_in_parallel_not_serially(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bibr.ocr.formula_mfr import MfrPrediction, Pix2TextMfrRecognizer

        rec = object.__new__(Pix2TextMfrRecognizer)
        rec._loaded = True
        rec._enc = object()
        rec._dec = object()
        rec._tok = object()
        rec._device = "cpu"
        rec._max_tokens = 64

        seen_workers: list[int] = []
        seen_defers: list[bool] = []

        def fake_dp(items, fn, *, workers):
            seen_workers.append(workers)
            return [fn(it) for it in items]

        def fake_decode(crops, cap, *, defer_enc_shrink=False):
            seen_defers.append(defer_enc_shrink)
            return [
                MfrPrediction(latex=f"x_{i}", raw_latex=f"x_{i}", n_tokens=2, hit_eos=True)
                for i in range(len(crops))
            ]

        rec._decode_chunk = fake_decode  # type: ignore[method-assign]
        monkeypatch.setattr("bibr.utils.onnx_providers.cpu_data_parallel_workers", lambda cap=6: 4)
        monkeypatch.setattr("bibr.utils.onnx_providers.run_cpu_dp_bounded", fake_dp)

        # 6 crops -> 2 chunks (4 + 2) -> must run with workers=2 (previously workers=min(1, 4)=1!).
        crops = [Image.new("RGB", (40 + i, 20), "white") for i in range(6)]
        preds = rec.recognize_batch(crops)
        assert len(preds) == 6
        assert seen_workers == [2]
        assert seen_defers == [False, False]

    def test_mfr_corrupt_split_decoder_cache_is_unlinked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer

        enc_p = tmp_path / "encoder_model.onnx"
        dec_p = tmp_path / "decoder_model_merged.onnx"
        tok_p = tmp_path / "tokenizer.json"
        pre_p = tmp_path / "bad_prefill.onnx"
        stp_p = tmp_path / "bad_step.onnx"
        for p in (enc_p, dec_p, tok_p, pre_p, stp_p):
            p.write_bytes(b"stub")

        fake_sess = SimpleNamespace(
            get_inputs=lambda: [],
            get_outputs=lambda: [SimpleNamespace(name="logits")],
            get_provider_options=lambda: {},
        )

        def fake_create(path, **kw):
            if Path(path) == stp_p:
                raise RuntimeError("INVALID_PROTOBUF: corrupt protobuf")
            return fake_sess, "cpu"

        monkeypatch.setattr(
            "bibr.ocr.formula_mfr.resolve_mfr_model_files", lambda *a, **kw: (enc_p, dec_p, tok_p)
        )
        monkeypatch.setattr(
            "bibr.utils.onnx_graph_opt.prepare_mfr_split_decoders", lambda *a, **kw: (pre_p, stp_p)
        )
        monkeypatch.setattr("bibr.utils.onnx_providers.create_session", fake_create)
        monkeypatch.setattr("tokenizers.Tokenizer.from_file", lambda p: MagicMock())

        rec = Pix2TextMfrRecognizer(model_id="local", revision=None, device="cpu")
        assert rec.loaded is True
        assert rec._split_mode is False
        # Only the failing corrupt step file is unlinked; healthy prefill file is preserved.
        assert pre_p.exists() and not stp_p.exists()

        # Transient MemoryError must NOT unlink either cached split file.
        stp_p.write_bytes(b"stub")

        def fake_oom(path, **kw):
            if Path(path) == stp_p:
                raise MemoryError("transient ram shortage")
            return fake_sess, "cpu"

        monkeypatch.setattr("bibr.utils.onnx_providers.create_session", fake_oom)
        rec2 = Pix2TextMfrRecognizer(model_id="local", revision=None, device="cpu")
        assert rec2.loaded is True and rec2._split_mode is False
        assert pre_p.exists() and stp_p.exists()

    def test_cuda_session_caps_host_cpu_threads_and_disables_spinning(self) -> None:
        mock_ort = MagicMock()
        mock_ort.get_available_providers.return_value = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        recorded: dict[str, object] = {}

        class _RecOpts:
            def __setattr__(self, name, value):
                recorded[name] = value

            def add_session_config_entry(self, key, value):
                recorded[f"config:{key}"] = value

        mock_ort.SessionOptions = _RecOpts
        mock_ort.InferenceSession.return_value.get_providers.return_value = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            _, dev = onnx_providers.create_session(
                "model.onnx", device="cuda", model_name="table_tsr", allow_graph_opt=False
            )
        assert dev == "cuda"
        assert 1 <= int(recorded["intra_op_num_threads"]) <= 2  # type: ignore[arg-type]
        assert recorded["inter_op_num_threads"] == 1
        assert recorded["config:session.intra_op.allow_spinning"] == "0"
        assert "enable_cpu_mem_arena" not in recorded

    def test_graph_cache_cleanup_regex_matches_split_decoders(self) -> None:
        h = "a" * 24
        for name in (
            f"{h}_opt.onnx",
            f"{h}_prefill.onnx",
            f"{h}_step.onnx",
            f"{h}.abcdef012345.onnx",
            f"{h}.abcdef012345.weights",
            f".{h}_opt.1234.abcd.tmp",
        ):
            assert onnx_providers._GRAPH_FILES.fullmatch(name), f"Did not match {name}"
        assert not onnx_providers._GRAPH_FILES.fullmatch(f"{h}_noop")
        assert not onnx_providers._GRAPH_FILES.fullmatch("unrelated.onnx")


class TestPageImageRelease:
    def test_releases_inline_formula_only_pages_and_respects_specialist_flags(self) -> None:
        def _fs(regions_per_page):
            return SimpleNamespace(
                page_images=[object() for _ in regions_per_page],
                layout_results=regions_per_page,
            )

        # Page 0: native-read inline_formula only -> release!
        # Page 1: native-read display_formula -> keep when formula specialist on, release when off.
        # Page 2: unread inline_formula (non-text-layer OCR mode) -> ALWAYS keep!
        # Page 3: native-read table -> keep when table specialist on, release when off.
        pages = [
            [{"label": "inline_formula", "task_type": "formula", "_native_text_used": True}],
            [{"label": "display_formula", "task_type": "formula", "_native_text_used": True}],
            [{"label": "inline_formula", "task_type": "formula", "_native_text_used": False}],
            [{"label": "table", "task_type": "table", "_native_text_used": True}],
        ]
        fs1 = _fs(pages)
        released = _release_unneeded_page_images(fs1, emit_figures=False, consensus_enabled=False)
        assert released == 1
        assert fs1.page_images[0] is None
        assert fs1.page_images[1] is not None
        assert fs1.page_images[2] is not None
        assert fs1.page_images[3] is not None

        fs2 = _fs(pages)
        released2 = _release_unneeded_page_images(
            fs2,
            emit_figures=False,
            consensus_enabled=False,
            formula_specialist_enabled=False,
            table_specialist_enabled=False,
        )
        assert released2 == 3
        assert fs2.page_images[0] is None
        assert fs2.page_images[1] is None
        assert fs2.page_images[2] is not None  # unread OCR region still needs image!
        assert fs2.page_images[3] is None

"""Calibrated activation bounds for pinned PP-DocLayoutV4 selective CPU INT8 QDQ.

Used only when ``BIBR_LAYOUT_CPU_INT8=1`` asks for it; the default is FP32.

Keyed strictly by the exact file size and content fingerprints (HuggingFace blob
SHA and sampled blake2b digest) of the pinned PP-DocLayoutV4 ``model.onnx``. Any
other checkpoint automatically skips QDQ and stays on lossless FP32.

Quantized scope (62 standard group=1 Convs):
  - Backbone HGNetV2 stages 0, 1, and stage 2 1x1 Convs (``stages.0``,
    ``stages.1``, ``stages.2`` group=1)
  - HybridEncoder ``encoder_input_proj.{0,1,2}``, ``lateral_convs.{0,1}``,
    ``downsample_convs.{0,1}``, ``fpn_blocks.{0,1}``, and ``pan_blocks.1``

Kept strictly FP32 for near-100% box/label/reading-order fidelity:
  - ``embedder`` (stem1..4), all ``stages.3`` Convs (25x25 semantic classification
    stage), all depthwise 5x5/3x3 Convs (``group > 1``), ``pan_blocks.0``,
    ``encoder/aifi.0``, ``decoder``, and all bbox/score/order heads.

Ranges were calibrated on 28 diverse rendered synthetic pages (serif/sans fonts,
1/2-column layouts, tables, plots, dark banners, color heatmaps, noisy scans,
landscape tables, and dense references; zero overlap with any evaluation PDF).
"""

from __future__ import annotations

#: Exact file size in bytes of the pinned PP-DocLayoutV4 ``model.onnx``.
PINNED_LAYOUT_V4_BYTES: int = 136_727_994

#: Exact content fingerprints accepted for the pinned PP-DocLayoutV4 ``model.onnx``
#: (both HuggingFace cache blob SHA and non-blob sampled blake2b digest). They name
#: the same file, so INT8 must not depend on how an installation stores the model:
#: the blob SHA is the file's SHA-256, and both change with every new model pin.
PINNED_LAYOUT_V4_FINGERPRINTS: frozenset[str] = frozenset(
    {
        "blob:420f12ecff506603e122a6da4de52fd408031babd6e4a5874b9beda64fa37da7",
        "12eeefd923f3cd8298e14e47d4f3913e",
    }
)

#: Shared tensor name prefix stripped from :data:`PINNED_LAYOUT_V4_QDQ_RANGES`.
LAYOUT_V4_TENSOR_PREFIX: str = "/inner/model/"

#: Min/max float32 activation bounds for the 104 boundary tensors of the 62
#: quantized Convs (post-Relu lower bounds are clamped to 0.0 when fused).
PINNED_LAYOUT_V4_QDQ_RANGES: dict[str, tuple[float, float]] = {
    "backbone/model/embedder/stem4/activation/Relu_output_0": (0.0, 9.7216),
    "backbone/model/encoder/stages.0/blocks.0/Concat_output_0": (0.0, 24.1012),
    "backbone/model/encoder/stages.0/blocks.0/aggregation/aggregation.0/activation/Relu_output_0": (
        0.0,
        32.3183,
    ),
    "backbone/model/encoder/stages.0/blocks.0/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        32.0628,
    ),
    "backbone/model/encoder/stages.0/blocks.0/layers.0/activation/Relu_output_0": (0.0, 9.2477),
    "backbone/model/encoder/stages.0/blocks.0/layers.1/activation/Relu_output_0": (0.0, 13.0786),
    "backbone/model/encoder/stages.0/blocks.0/layers.2/activation/Relu_output_0": (0.0, 10.4774),
    "backbone/model/encoder/stages.0/blocks.0/layers.3/activation/Relu_output_0": (0.0, 9.4485),
    "backbone/model/encoder/stages.0/blocks.0/layers.4/activation/Relu_output_0": (0.0, 12.8607),
    "backbone/model/encoder/stages.0/blocks.0/layers.5/activation/Relu_output_0": (0.0, 24.1012),
    "backbone/model/encoder/stages.1/blocks.0/Concat_output_0": (-36.9578, 26.9822),
    "backbone/model/encoder/stages.1/blocks.0/aggregation/aggregation.0/activation/Relu_output_0": (
        0.0,
        17.3211,
    ),
    "backbone/model/encoder/stages.1/blocks.0/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        10.6560,
    ),
    "backbone/model/encoder/stages.1/blocks.0/layers.0/activation/Relu_output_0": (0.0, 20.1067),
    "backbone/model/encoder/stages.1/blocks.0/layers.1/activation/Relu_output_0": (0.0, 16.5088),
    "backbone/model/encoder/stages.1/blocks.0/layers.2/activation/Relu_output_0": (0.0, 14.3453),
    "backbone/model/encoder/stages.1/blocks.0/layers.3/activation/Relu_output_0": (0.0, 12.8096),
    "backbone/model/encoder/stages.1/blocks.0/layers.4/activation/Relu_output_0": (0.0, 15.3462),
    "backbone/model/encoder/stages.1/blocks.0/layers.5/activation/Relu_output_0": (0.0, 20.9561),
    "backbone/model/encoder/stages.1/downsample/normalization/Add_output_0": (-36.9578, 26.9822),
    "backbone/model/encoder/stages.2/blocks.0/Concat_output_0": (-31.8916, 45.7175),
    "backbone/model/encoder/stages.2/blocks.0/aggregation/aggregation.0/activation/Relu_output_0": (
        0.0,
        23.1774,
    ),
    "backbone/model/encoder/stages.2/blocks.0/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        10.7668,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.0/conv1/normalization/Add_output_0": (
        -10.4437,
        13.3012,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.0/conv2/activation/Relu_output_0": (
        0.0,
        19.8607,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.1/conv1/normalization/Add_output_0": (
        -8.6336,
        9.8278,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.1/conv2/activation/Relu_output_0": (
        0.0,
        16.1984,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.2/conv1/normalization/Add_output_0": (
        -7.7156,
        6.5093,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.2/conv2/activation/Relu_output_0": (
        0.0,
        12.0943,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.3/conv1/normalization/Add_output_0": (
        -11.0249,
        8.1341,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.3/conv2/activation/Relu_output_0": (
        0.0,
        14.0681,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.4/conv1/normalization/Add_output_0": (
        -9.0289,
        12.7591,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.4/conv2/activation/Relu_output_0": (
        0.0,
        15.7851,
    ),
    "backbone/model/encoder/stages.2/blocks.0/layers.5/conv1/normalization/Add_output_0": (
        -13.1919,
        12.1064,
    ),
    "backbone/model/encoder/stages.2/blocks.1/Add_output_0": (0.0, 14.6016),
    "backbone/model/encoder/stages.2/blocks.1/Concat_output_0": (0.0, 20.3536),
    "backbone/model/encoder/stages.2/blocks.1/aggregation/aggregation.0/activation/Relu_output_0": (
        0.0,
        17.0500,
    ),
    "backbone/model/encoder/stages.2/blocks.1/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        14.6016,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.0/conv1/normalization/Add_output_0": (
        -15.1232,
        9.6301,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.0/conv2/activation/Relu_output_0": (
        0.0,
        20.3536,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.1/conv1/normalization/Add_output_0": (
        -20.0785,
        11.7809,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.1/conv2/activation/Relu_output_0": (
        0.0,
        9.3382,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.2/conv1/normalization/Add_output_0": (
        -8.5374,
        11.0361,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.2/conv2/activation/Relu_output_0": (
        0.0,
        8.0821,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.3/conv1/normalization/Add_output_0": (
        -9.7459,
        8.7367,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.3/conv2/activation/Relu_output_0": (
        0.0,
        10.8650,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.4/conv1/normalization/Add_output_0": (
        -10.7620,
        10.1936,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.4/conv2/activation/Relu_output_0": (
        0.0,
        13.1902,
    ),
    "backbone/model/encoder/stages.2/blocks.1/layers.5/conv1/normalization/Add_output_0": (
        -13.3780,
        14.2686,
    ),
    "backbone/model/encoder/stages.2/blocks.2/Add_output_0": (0.0, 44.9026),
    "backbone/model/encoder/stages.2/blocks.2/Concat_output_0": (0.0, 24.7015),
    "backbone/model/encoder/stages.2/blocks.2/aggregation/aggregation.0/activation/Relu_output_0": (
        0.0,
        20.5981,
    ),
    "backbone/model/encoder/stages.2/blocks.2/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        43.2397,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.0/conv1/normalization/Add_output_0": (
        -9.1926,
        19.0824,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.0/conv2/activation/Relu_output_0": (
        0.0,
        15.0925,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.1/conv1/normalization/Add_output_0": (
        -12.2208,
        10.7818,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.1/conv2/activation/Relu_output_0": (
        0.0,
        11.4214,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.2/conv1/normalization/Add_output_0": (
        -11.1301,
        10.3147,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.2/conv2/activation/Relu_output_0": (
        0.0,
        7.2602,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.3/conv1/normalization/Add_output_0": (
        -11.1471,
        8.2923,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.3/conv2/activation/Relu_output_0": (
        0.0,
        15.9723,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.4/conv1/normalization/Add_output_0": (
        -11.1832,
        14.8315,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.4/conv2/activation/Relu_output_0": (
        0.0,
        17.4095,
    ),
    "backbone/model/encoder/stages.2/blocks.2/layers.5/conv1/normalization/Add_output_0": (
        -15.1229,
        17.7438,
    ),
    "backbone/model/encoder/stages.2/downsample/normalization/Add_output_0": (-31.8916, 33.1159),
    "backbone/model/encoder/stages.3/blocks.0/aggregation/aggregation.1/activation/Relu_output_0": (
        0.0,
        32.3864,
    ),
    "encoder/Concat_1_output_0": (-4.8535, 12.8976),
    "encoder/Concat_3_output_0": (-0.2785, 11.5514),
    "encoder/Concat_output_0": (-10.9055, 13.3571),
    "encoder/aifi.0/Reshape_1_output_0": (-10.7117, 7.3613),
    "encoder/downsample_convs.0/conv/Conv_output_0": (-15.8803, 13.5571),
    "encoder/downsample_convs.1/conv/Conv_output_0": (-12.6507, 9.9821),
    "encoder/fpn_blocks.0/Add_output_0": (-0.5569, 15.3801),
    "encoder/fpn_blocks.0/bottlenecks/bottlenecks.0/Add_output_0": (-19.8474, 13.5483),
    "encoder/fpn_blocks.0/bottlenecks/bottlenecks.0/activation/Mul_output_0": (-0.2785, 13.5483),
    "encoder/fpn_blocks.0/bottlenecks/bottlenecks.1/Add_output_0": (-15.6877, 13.5733),
    "encoder/fpn_blocks.0/bottlenecks/bottlenecks.1/activation/Mul_output_0": (-0.2785, 13.5732),
    "encoder/fpn_blocks.0/bottlenecks/bottlenecks.2/Add_output_0": (-14.8567, 10.6414),
    "encoder/fpn_blocks.0/conv1/activation/Mul_output_0": (-0.2785, 14.3416),
    "encoder/fpn_blocks.0/conv1/conv/Conv_output_0": (-13.5576, 14.3416),
    "encoder/fpn_blocks.0/conv2/conv/Conv_output_0": (-13.7683, 15.4058),
    "encoder/fpn_blocks.1/Add_output_0": (-0.5569, 20.9393),
    "encoder/fpn_blocks.1/bottlenecks/bottlenecks.0/Add_output_0": (-20.8114, 10.5241),
    "encoder/fpn_blocks.1/bottlenecks/bottlenecks.0/activation/Mul_output_0": (-0.2785, 10.5238),
    "encoder/fpn_blocks.1/bottlenecks/bottlenecks.1/Add_output_0": (-17.6734, 10.6476),
    "encoder/fpn_blocks.1/bottlenecks/bottlenecks.1/activation/Mul_output_0": (-0.2785, 10.6473),
    "encoder/fpn_blocks.1/bottlenecks/bottlenecks.2/Add_output_0": (-20.2106, 20.8822),
    "encoder/fpn_blocks.1/conv1/activation/Mul_output_0": (-0.2785, 10.4262),
    "encoder/fpn_blocks.1/conv1/conv/Conv_output_0": (-12.0240, 10.4265),
    "encoder/fpn_blocks.1/conv2/conv/Conv_output_0": (-7.3460, 10.4714),
    "encoder/lateral_convs.0/conv/Conv_output_0": (-11.1965, 11.5515),
    "encoder/lateral_convs.1/conv/Conv_output_0": (-12.6305, 12.8976),
    "encoder/pan_blocks.0/Add_output_0": (-0.5569, 39.3727),
    "encoder/pan_blocks.1/bottlenecks/bottlenecks.0/Add_output_0": (-12.6711, 11.8836),
    "encoder/pan_blocks.1/bottlenecks/bottlenecks.0/activation/Mul_output_0": (-0.2785, 11.8835),
    "encoder/pan_blocks.1/bottlenecks/bottlenecks.1/Add_output_0": (-34.9889, 21.4319),
    "encoder/pan_blocks.1/bottlenecks/bottlenecks.1/activation/Mul_output_0": (-0.2785, 21.4319),
    "encoder/pan_blocks.1/bottlenecks/bottlenecks.2/Add_output_0": (-29.3450, 29.0829),
    "encoder/pan_blocks.1/conv1/activation/Mul_output_0": (-0.2785, 9.8107),
    "encoder/pan_blocks.1/conv1/conv/Conv_output_0": (-8.5913, 9.8113),
    "encoder/pan_blocks.1/conv2/conv/Conv_output_0": (-12.5838, 5.6014),
    "encoder_input_proj.0/encoder_input_proj.0.0/Conv_output_0": (-4.8535, 5.2907),
    "encoder_input_proj.1/encoder_input_proj.1.0/Conv_output_0": (-10.9055, 13.3571),
    "encoder_input_proj.2/encoder_input_proj.2.0/Conv_output_0": (-5.1204, 4.7909),
}


def get_pinned_layout_v4_qdq_ranges(
    fingerprint: str, size_bytes: int
) -> dict[str, tuple[float, float]] | None:
    """Return full-name activation ranges when ``(fingerprint, size_bytes)`` matches
    the pinned PP-DocLayoutV4 checkpoint, else ``None``."""
    if size_bytes != PINNED_LAYOUT_V4_BYTES or fingerprint not in PINNED_LAYOUT_V4_FINGERPRINTS:
        return None
    prefix = LAYOUT_V4_TENSOR_PREFIX
    return {prefix + k: v for k, v in PINNED_LAYOUT_V4_QDQ_RANGES.items()}

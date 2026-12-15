"""ONNX Runtime backend for the PP-DocLayout layout detector (torch-free).

Two architectures share the backend; the bundle manifest's ``architecture``
picks one (bundles without the key predate PP-DocLayoutV4 and are V3).

**PP-DocLayoutV3** — replicates the parts of transformers'
``PPDocLayoutV3ImageProcessor`` that bibr's detector uses, in numpy:

- **preprocessing** — bicubic resize to the model's fixed input size with
  ``antialias=False`` (PyTorch's ``upsample_bicubic2d``: A = -0.75, half-pixel
  source index, 4-tap window clamped at the border), rounded back to uint8 as
  torchvision does for integer tensors, then rescaled by 1/255 (the model's
  mean is 0 and std is 1);
- **postprocessing** — sigmoid scores, flat top-*k* over queries × classes,
  ``cxcywh`` → ``xyxy`` in original pixels, the reading-order sequence from the
  order head, thresholding and sorting by order.

The mask head is not exported (bibr never reads the polygons; the HF polygon
path is what needs OpenCV), so the graph outputs are ``logits``,
``pred_boxes`` and ``order_logits``.

**PP-DocLayoutV4** — replicates ``PPDocLayoutV4ImageProcessor`` as of
huggingface/transformers#48387 (head ``c831093b``, the revision this port was
checked against):

- **preprocessing** — rescale to ``[0, 1]`` *first*, resize in float with the
  same bicubic kernel (no rounding between the passes), and clip the bicubic
  overshoot back to ``[0, 1]``;
- **postprocessing** — the box head regresses a quadrilateral
  (``[cx, cy, dx1, dy1, …, dx4, dy4]``, offsets shifted by +0.5) whose enclosing
  rectangle becomes ``boxes``; the reading order is decoded from two pairwise
  heads, ``relative_order_logits`` ("is *i* read before *j*?") and
  ``successor_order_logits`` ("does *j* directly follow *i*?"), by
  :func:`decode_reading_order`, over the boxes that pass the threshold.

The graph outputs are ``logits``, ``pred_boxes``, ``relative_order_logits``
and ``successor_order_logits``. Either way the result dicts feed
:meth:`bibr.layout_base.BaseLayoutDetector._postprocess` unchanged.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import logging
import threading
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bibr.exceptions import ConfigurationError
from bibr.utils.ml_runtime import ONNX_MODEL, read_onnx_manifest
from bibr.utils.onnx_providers import available_cpu_count

try:
    from _bibr_resize import resize as _native_resize  # type: ignore[import-not-found]
except ImportError:
    _native_resize = None

logger = logging.getLogger(__name__)

PP_DOCLAYOUT_V3 = "PPDocLayoutV3ForObjectDetection"
PP_DOCLAYOUT_V4 = "PPDocLayoutV4ForObjectDetection"

_GRAPH_OUTPUTS: dict[str, tuple[str, ...]] = {
    PP_DOCLAYOUT_V3: ("logits", "pred_boxes", "order_logits"),
    PP_DOCLAYOUT_V4: ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits"),
}

# PyTorch's bicubic coefficient (torch/csrc/api/... UpSampleBicubic2d: A = -0.75).
_CUBIC_A = -0.75

# Column scaling is the slow pass (strided gathers): split it into row blocks
# across at most this many threads. Each block runs the exact per-tap loop,
# so threaded output is bit-identical to the serial one.
_RESIZE_THREADS = min(8, available_cpu_count())
_RESIZE_ROWS_PER_THREAD = 256
_RESIZE_POOL_LOCK = threading.Lock()
_RESIZE_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _get_resize_pool() -> concurrent.futures.ThreadPoolExecutor:
    """Process-wide worker pool shared across layout resize calls (avoids per-page pool churn)."""
    global _RESIZE_POOL
    pool = _RESIZE_POOL
    if pool is None:
        with _RESIZE_POOL_LOCK:
            pool = _RESIZE_POOL
            if pool is None:
                pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(1, _RESIZE_THREADS),
                    thread_name_prefix="bibr-resize",
                )
                _RESIZE_POOL = pool
    return pool


def _cubic_coefficients(t: np.ndarray) -> np.ndarray:
    """Four bicubic tap weights for fractional offsets ``t`` in [0, 1).

    Mirrors ``get_cubic_upsample_coefficients`` in PyTorch's upsample kernels.
    """
    a = _CUBIC_A

    def conv1(x):  # |x| <= 1
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def conv2(x):  # 1 < |x| < 2
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    return np.stack([conv2(t + 1.0), conv1(t), conv1(1.0 - t), conv2(2.0 - t)], axis=-1)


@functools.lru_cache(maxsize=64)
def _resize_plan(
    in_size: int, out_size: int, *, float_kernel: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Clamped tap indices ``(out, 4)`` and float32 weights ``(out, 4)`` for one axis.

    ``float_kernel`` follows ATen's float kernel, which computes the scale, the
    source index and the tap weights in float32, the index as one fused
    multiply-add. At 2,339 source pixels (A4 at 200 dpi) one float32 step of
    the index is 2.4e-4, so float64 arithmetic, or a separate multiply and
    subtract, drifts by ~2e-4; this plan stays within ~1e-6 of torch. The
    uint8 plan keeps the float64 arithmetic its V3 parity was measured with.
    """
    if float_kernel:
        scale = np.float32(in_size) / np.float32(out_size)
        dst = np.arange(out_size, dtype=np.float32) + np.float32(0.5)
        # fma(scale, dst, -0.5): the float64 product of two float32 values is
        # exact, so subtracting there and rounding once reproduces it.
        src = (np.float64(scale) * dst.astype(np.float64) - 0.5).astype(np.float32)
        base = np.floor(src)
        t = src - base
        rest = np.float32(1.0) - t  # ATen evaluates the far taps at (1 - t) and (1 - t) + 1
        a = np.float32(_CUBIC_A)
        weights = np.stack(
            [
                _cubic_far(t + np.float32(1.0), a),
                _cubic_near(t, a),
                _cubic_near(rest, a),
                _cubic_far(rest + np.float32(1.0), a),
            ],
            axis=-1,
        )
    else:
        scale = in_size / out_size
        dst = np.arange(out_size, dtype=np.float64)
        src = (dst + 0.5) * scale - 0.5  # align_corners=False, cubic: no clamp at 0
        base = np.floor(src)
        t = src - base
        weights = _cubic_coefficients(t)
    idx = base[:, None].astype(np.int64) + np.array([-1, 0, 1, 2], dtype=np.int64)[None, :]
    idx = np.clip(idx, 0, in_size - 1)
    weights_f32 = weights.astype(np.float32)
    idx.setflags(write=False)
    weights_f32.setflags(write=False)
    return idx, weights_f32


def _cubic_near(x: np.ndarray, a: np.float32) -> np.ndarray:
    """``cubic_convolution1`` (``|x| <= 1``) in the dtype of ``x``."""
    return ((a + np.float32(2)) * x - (a + np.float32(3))) * x * x + np.float32(1)


def _cubic_far(x: np.ndarray, a: np.float32) -> np.ndarray:
    """``cubic_convolution2`` (``1 < |x| < 2``) in the dtype of ``x``."""
    return ((a * x - np.float32(5) * a) * x + np.float32(8) * a) * x - np.float32(4) * a


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255)


def _bicubic_passes(src: np.ndarray, out_h: int, out_w: int, *, round_between: bool) -> np.ndarray:
    """Separable bicubic over a float32 ``(C, H, W)`` array, x pass then y pass.

    ``round_between`` is the uint8 kernel (saturate after each pass, float64
    plan); without it this is the float kernel (float32 plan, no rounding).
    """
    c, h, w = src.shape
    ix, wx = _resize_plan(w, out_w, float_kernel=not round_between)
    iy, wy = _resize_plan(h, out_h, float_kernel=not round_between)
    tmp = _x_pass(src, out_w, ix, wx)
    if round_between:
        tmp = _to_uint8(tmp)
    out = np.zeros((c, out_h, out_w), dtype=np.float32)
    for k in range(4):
        out += tmp[:, iy[:, k], :] * wy[None, :, k, None]
    return out


def _x_pass(src: np.ndarray, out_w: int, ix: np.ndarray, wx: np.ndarray) -> np.ndarray:
    """Column scaling, row blocks across threads when the image is tall.

    Blocks write disjoint row slices and each runs the same per-tap loop the
    serial code ran, so the result is bit-identical — threads only overlap
    the strided gathers, which is where the time goes.
    """
    c, h, _w = src.shape
    workers = min(_RESIZE_THREADS, max(1, h // _RESIZE_ROWS_PER_THREAD))
    tmp = np.empty((c, h, out_w), dtype=np.float32)
    bounds = [round(h * i / workers) for i in range(workers + 1)]

    def block(b: int) -> None:
        lo, hi = bounds[b], bounds[b + 1]
        part = src[:, lo:hi, :]
        acc = np.zeros((c, hi - lo, out_w), dtype=np.float32)
        for k in range(4):
            acc += part[:, :, ix[:, k]] * wx[None, None, :, k]
        tmp[:, lo:hi, :] = acc

    if workers == 1:
        block(0)
    else:
        pool = _get_resize_pool()
        futures = [pool.submit(block, b) for b in range(workers)]
        for fut in futures:
            fut.result()
    return tmp


def resize_bicubic_no_antialias(chw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize a ``(C, H, W)`` uint8 array like ``torchvision.resize(antialias=False)``.

    Interpolates along x then y, in the order of PyTorch's CPU kernel.

    The pass boundary matters. `transformers`' fast image processor resizes the
    *uint8* tensor, and for bicubic on CPU torchvision hands uint8 straight to
    ``interpolate``, which runs ATen's separable fixed-point kernel: each pass
    saturates back to uint8 before the next one begins. Bicubic overshoots at a
    sharp edge — and a scanned page is nothing but sharp edges — so carrying the
    overshoot through to the second pass in float, as a naive float32
    implementation does, moves pixels by up to 20 levels and changes which
    regions the detector finds. Rounding and clamping between the passes brings
    it back to within one level of the torch path.

    A uint8 input takes :func:`_resize_u8_planar`, which computes the same
    float32 products and sums in the same order, so its output is bit for bit
    that of the float32 passes (:func:`_bicubic_passes`, kept for other dtypes).
    """
    if chw.dtype == np.uint8:
        if chw.shape[1:] == (out_h, out_w):
            return chw.copy()
        return _resize_u8_planar(chw, out_h, out_w)
    src = chw.astype(np.float32)
    if chw.shape[1:] != (out_h, out_w):
        src = _bicubic_passes(src, out_h, out_w, round_between=True)
    return _to_uint8(src).astype(np.uint8)


# Rows of the planar uint8 resize handled at a time: small enough that the float32
# temporaries of a block stay in cache, which is most of the speed.
_U8_RESIZE_BLOCK = 32


def _u8_pass(src: np.ndarray, axis: int, idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """One bicubic pass of ``resize_bicubic_no_antialias`` over a ``(C, H, W)`` uint8 array.

    ``axis`` is 2 for the x pass and 1 for the y pass; ``idx`` and ``weights`` are the
    ``(out, 4)`` tap plan of :func:`_resize_plan`. Per element this does what
    :func:`_bicubic_passes` does: float32 tap times float32 weight, summed over taps
    0 to 3 in order, rounded half to even and clipped to [0, 255]. The gathers move
    uint8, the sums run block by block, and the result is uint8 again.
    """
    channels, height, width = src.shape
    n_out = idx.shape[0]
    if axis == 2:
        out = np.empty((channels, height, n_out), dtype=np.uint8)
        extent = height
    else:
        out = np.empty((channels, n_out, width), dtype=np.uint8)
        extent = n_out
    for lo in range(0, extent, _U8_RESIZE_BLOCK):
        hi = min(lo + _U8_RESIZE_BLOCK, extent)
        block = src[:, lo:hi, :] if axis == 2 else src
        acc = np.empty((channels, hi - lo, n_out if axis == 2 else width), dtype=np.float32)
        term = np.empty_like(acc)
        for k in range(4):
            if axis == 2:
                taps = np.take(block, idx[:, k], axis=2)
                weight = weights[:, k]
            else:
                taps = np.take(block, idx[lo:hi, k], axis=1)
                weight = weights[lo:hi, k, None]
            if k == 0:
                np.multiply(taps, weight, out=acc)
            else:
                np.multiply(taps, weight, out=term)
                acc += term
        np.rint(acc, out=acc)
        np.clip(acc, 0, 255, out=acc)
        out[:, lo:hi, :] = acc
    return out


def _resize_u8_planar(chw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bicubic ``(C, H, W)`` uint8 resize, x pass then y pass, rounding between the passes."""
    _, in_h, in_w = chw.shape
    ix, wx = _resize_plan(in_w, out_w)
    iy, wy = _resize_plan(in_h, out_h)
    planes = np.ascontiguousarray(chw)
    return _u8_pass(_u8_pass(planes, 2, ix, wx), 1, iy, wy)


def resize_bicubic_float(chw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize a float ``(C, H, W)`` array like ``torchvision.resize(antialias=False)``.

    The float counterpart of :func:`resize_bicubic_no_antialias`: a float
    tensor runs ATen's float kernel, which neither rounds nor clamps, so the
    overshoot survives both passes. PP-DocLayoutV4's processor resizes the
    rescaled float image and clips afterwards.
    """
    src = chw.astype(np.float32, copy=False)
    if chw.shape[1:] == (out_h, out_w):
        return src.copy()
    return _bicubic_passes(src, out_h, out_w, round_between=False)


def _resize_u8_hwc(
    hwc: np.ndarray, out_h: int, out_w: int, *, parallel: bool = False
) -> np.ndarray:
    """Cache-blocked bicubic resize directly in ``(H, W, C)`` uint8 (bit-identical to planar V3).

    Exploits two bit-exact properties of rendered PDF pages:
    - Grayscale row blocks (``R == G == B``) compute one channel and broadcast across 3;
    - Solid-white rows (every pixel 255) skip the 4-tap gather/multiply because the
      bicubic weights sum to 1 and ``rint(255 * sum(w)) == 255``.
    """
    in_h, in_w, c = hwc.shape
    if (in_h, in_w) == (out_h, out_w):
        return hwc.copy()
    src = np.ascontiguousarray(hwc)
    ix, wx = _resize_plan(in_w, out_w)
    iy, wy = _resize_plan(in_h, out_h)
    ix0, ix1, ix2, ix3 = ix[:, 0], ix[:, 1], ix[:, 2], ix[:, 3]
    wx_taps = (wx[:, 0], wx[:, 1], wx[:, 2], wx[:, 3])
    wx_taps_3 = (wx[:, 0, None], wx[:, 1, None], wx[:, 2, None], wx[:, 3, None])
    ix_taps = (ix0, ix1, ix2, ix3)

    mid = np.empty((in_h, out_w, c), dtype=np.uint8)
    white_rows = np.zeros(in_h, dtype=bool)
    gray_rows = np.zeros(in_h, dtype=bool)

    def _x_range(row_lo: int, row_hi: int) -> None:
        buf_h = min(_U8_RESIZE_BLOCK, row_hi - row_lo)
        if buf_h <= 0:
            return
        acc3_buf: np.ndarray | None = None
        term3_buf: np.ndarray | None = None
        taps3_buf: np.ndarray | None = None
        acc1_buf: np.ndarray | None = None
        term1_buf: np.ndarray | None = None
        taps1_buf: np.ndarray | None = None

        for lo in range(row_lo, row_hi, _U8_RESIZE_BLOCK):
            hi = min(lo + _U8_RESIZE_BLOCK, row_hi)
            bh = hi - lo
            block = src[lo:hi]
            if (
                c == 3
                and np.array_equal(block[:, :, 0], block[:, :, 1])
                and np.array_equal(block[:, :, 0], block[:, :, 2])
            ):
                gray_rows[lo:hi] = True
                b1 = np.ascontiguousarray(block[:, :, 0])
                row_white = b1.min(axis=1) == 255
                white_rows[lo:hi] = row_white
                if row_white.all():
                    mid[lo:hi] = 255
                    continue
                if acc1_buf is None:
                    acc1_buf = np.empty((buf_h, out_w), dtype=np.float32)
                    term1_buf = np.empty_like(acc1_buf)
                    taps1_buf = np.empty((buf_h, out_w), dtype=np.uint8)
                if row_white.any():
                    mid[lo:hi] = 255
                    nw = np.flatnonzero(~row_white)
                    sub = b1[nw]
                    nb = int(nw.size)
                else:
                    nw = None
                    sub = b1
                    nb = bh
                acc1 = acc1_buf[:nb]
                term1 = term1_buf[:nb]
                taps1 = taps1_buf[:nb]
                for k in range(4):
                    np.take(sub, ix_taps[k], axis=1, out=taps1)
                    if k == 0:
                        np.multiply(taps1, wx_taps[k], out=acc1)
                    else:
                        np.multiply(taps1, wx_taps[k], out=term1)
                        acc1 += term1
                np.rint(acc1, out=acc1)
                np.clip(acc1, 0, 255, out=acc1)
                taps1[:] = acc1
                if nw is None:
                    mid[lo:hi] = taps1[:, :, None]
                else:
                    mid[lo + nw] = taps1[:, :, None]
                continue

            row_white = block.min(axis=(1, 2)) == 255
            white_rows[lo:hi] = row_white
            if row_white.all():
                mid[lo:hi] = 255
                continue
            if acc3_buf is None:
                acc3_buf = np.empty((buf_h, out_w, c), dtype=np.float32)
                term3_buf = np.empty_like(acc3_buf)
                taps3_buf = np.empty((buf_h, out_w, c), dtype=np.uint8)
            if row_white.any():
                mid[lo:hi] = 255
                nw = np.flatnonzero(~row_white)
                sub3 = block[nw]
                nb = int(nw.size)
            else:
                nw = None
                sub3 = block
                nb = bh
            acc = acc3_buf[:nb]
            term = term3_buf[:nb]
            taps = taps3_buf[:nb]
            for k in range(4):
                np.take(sub3, ix_taps[k], axis=1, out=taps)
                if k == 0:
                    np.multiply(taps, wx_taps_3[k], out=acc)
                else:
                    np.multiply(taps, wx_taps_3[k], out=term)
                    acc += term
            np.rint(acc, out=acc)
            np.clip(acc, 0, 255, out=acc)
            if nw is None:
                mid[lo:hi] = acc
            else:
                mid[lo + nw] = acc

    workers = min(_RESIZE_THREADS, max(1, in_h // _RESIZE_ROWS_PER_THREAD)) if parallel else 1
    if workers == 1:
        _x_range(0, in_h)
    else:
        bounds = [round(in_h * i / workers) for i in range(workers + 1)]
        pool = _get_resize_pool()
        futures = [pool.submit(_x_range, bounds[b], bounds[b + 1]) for b in range(workers)]
        for fut in futures:
            fut.result()

    out = np.empty((out_h, out_w, c), dtype=np.uint8)
    all_gray = c == 3 and bool(gray_rows.all())
    mid1 = np.ascontiguousarray(mid[:, :, 0]) if all_gray else None

    def _y_range(row_lo: int, row_hi: int) -> None:
        buf_h = min(_U8_RESIZE_BLOCK, row_hi - row_lo)
        if buf_h <= 0:
            return
        y_acc3_buf: np.ndarray | None = None
        y_term3_buf: np.ndarray | None = None
        y_taps3_buf: np.ndarray | None = None
        y_acc1_buf: np.ndarray | None = None
        y_term1_buf: np.ndarray | None = None
        y_taps1_buf: np.ndarray | None = None

        for lo in range(row_lo, row_hi, _U8_RESIZE_BLOCK):
            hi = min(lo + _U8_RESIZE_BLOCK, row_hi)
            bh = hi - lo
            iy_blk = iy[lo:hi]
            y_white = white_rows[iy_blk].all(axis=1)
            if y_white.all():
                out[lo:hi] = 255
                continue
            use_gray = all_gray or (c == 3 and bool(gray_rows[iy_blk].all()))
            if use_gray:
                if y_acc1_buf is None:
                    y_acc1_buf = np.empty((buf_h, out_w), dtype=np.float32)
                    y_term1_buf = np.empty_like(y_acc1_buf)
                    y_taps1_buf = np.empty((buf_h, out_w), dtype=np.uint8)
                src_y1 = mid1 if mid1 is not None else mid[:, :, 0]
                if y_white.any():
                    out[lo:hi] = 255
                    nw = np.flatnonzero(~y_white)
                    iy_use = iy_blk[nw]
                    wy_use = wy[lo + nw]
                    nb = int(nw.size)
                else:
                    nw = None
                    iy_use = iy_blk
                    wy_use = wy[lo:hi]
                    nb = bh
                acc1 = y_acc1_buf[:nb]
                term1 = y_term1_buf[:nb]
                taps1 = y_taps1_buf[:nb]
                for k in range(4):
                    np.take(src_y1, iy_use[:, k], axis=0, out=taps1)
                    if k == 0:
                        np.multiply(taps1, wy_use[:, k, None], out=acc1)
                    else:
                        np.multiply(taps1, wy_use[:, k, None], out=term1)
                        acc1 += term1
                np.rint(acc1, out=acc1)
                np.clip(acc1, 0, 255, out=acc1)
                taps1[:] = acc1
                if nw is None:
                    out[lo:hi] = taps1[:, :, None]
                else:
                    out[lo + nw] = taps1[:, :, None]
                continue

            if y_acc3_buf is None:
                y_acc3_buf = np.empty((buf_h, out_w, c), dtype=np.float32)
                y_term3_buf = np.empty_like(y_acc3_buf)
                y_taps3_buf = np.empty((buf_h, out_w, c), dtype=np.uint8)
            if y_white.any():
                out[lo:hi] = 255
                nw = np.flatnonzero(~y_white)
                iy_use = iy_blk[nw]
                wy_use = wy[lo + nw]
                nb = int(nw.size)
            else:
                nw = None
                iy_use = iy_blk
                wy_use = wy[lo:hi]
                nb = bh
            acc = y_acc3_buf[:nb]
            term = y_term3_buf[:nb]
            taps = y_taps3_buf[:nb]
            for k in range(4):
                np.take(mid, iy_use[:, k], axis=0, out=taps)
                if k == 0:
                    np.multiply(taps, wy_use[:, k, None, None], out=acc)
                else:
                    np.multiply(taps, wy_use[:, k, None, None], out=term)
                    acc += term
            np.rint(acc, out=acc)
            np.clip(acc, 0, 255, out=acc)
            if nw is None:
                out[lo:hi] = acc
            else:
                out[lo + nw] = acc

    y_workers = min(_RESIZE_THREADS, max(1, out_h // _RESIZE_ROWS_PER_THREAD)) if parallel else 1
    if y_workers == 1:
        _y_range(0, out_h)
    else:
        y_bounds = [round(out_h * i / y_workers) for i in range(y_workers + 1)]
        pool = _get_resize_pool()
        futures = [pool.submit(_y_range, y_bounds[b], y_bounds[b + 1]) for b in range(y_workers)]
        for fut in futures:
            fut.result()
    return out


def _resize_float_from_u8_hwc(
    hwc: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    parallel: bool = False,
) -> np.ndarray:
    """Cache-blocked V4 float bicubic directly from ``(H, W, C)`` uint8 to uint8.

    Matches shipped ``PPDocLayoutV4ImageProcessor`` (``transformers>=5.25``):
    converts uint8 to float32, runs ATen's float bicubic kernel without
    rounding between the x and y passes, then rounds and saturates once back
    to uint8 before rescaling (reproducing ``cv2.resize`` on uint8).

    Includes bit-exact fast paths for solid-white rows (``255``) and grayscale
    blocks/pages (``R == G == B``), which dominate academic PDF pages.
    """
    in_h, in_w, c = hwc.shape
    src = np.ascontiguousarray(hwc)
    if (in_h, in_w) == (out_h, out_w):
        return src
    u8_to_f32 = np.arange(256, dtype=np.float32)
    ix, wx = _resize_plan(in_w, out_w, float_kernel=True)
    iy, wy = _resize_plan(in_h, out_h, float_kernel=True)
    wx0, wx1, wx2, wx3 = wx[:, 0], wx[:, 1], wx[:, 2], wx[:, 3]
    ix0, ix1, ix2, ix3 = ix[:, 0], ix[:, 1], ix[:, 2], ix[:, 3]

    # Whole-page monochrome shortcut: if all 3 channels are identical (most
    # born-digital PDF pages without color figures), resize 1 channel and
    # broadcast back to 3 channels — 3x less memory traffic and compute.
    if (
        c == 3
        and np.array_equal(src[:, :, 0], src[:, :, 1])
        and np.array_equal(src[:, :, 0], src[:, :, 2])
    ):
        gray = _resize_float_from_u8_hwc(src[:, :, :1], out_h, out_w, parallel=parallel)
        out = np.empty((out_h, out_w, 3), dtype=np.uint8)
        out[:, :, 0] = gray[:, :, 0]
        out[:, :, 1] = gray[:, :, 0]
        out[:, :, 2] = gray[:, :, 0]
        return out

    # Bit-exact constant-255 fill value for the x-pass: sum(wx_k) in float32 can
    # differ from 1.0 by <= 1 ULP, so use the exact same f32 sum per output x.
    white_row_f32 = (
        np.float32(255.0) * wx0
        + np.float32(255.0) * wx1
        + np.float32(255.0) * wx2
        + np.float32(255.0) * wx3
    ).astype(np.float32)

    mid = np.empty((in_h, out_w, c), dtype=np.float32)
    row_is_white = np.zeros(in_h, dtype=np.bool_)

    def _x_range(row_lo: int, row_hi: int) -> None:
        buf_h = min(_U8_RESIZE_BLOCK, row_hi - row_lo)
        if buf_h <= 0:
            return
        acc_buf = np.empty((buf_h, out_w, c), dtype=np.float32)
        term_buf = np.empty_like(acc_buf)
        taps_buf = np.empty_like(acc_buf)
        gray_acc_buf = np.empty((buf_h, out_w), dtype=np.float32) if c == 3 else None
        gray_term_buf = np.empty_like(gray_acc_buf) if gray_acc_buf is not None else None
        gray_taps_buf = np.empty_like(gray_acc_buf) if gray_acc_buf is not None else None

        for lo in range(row_lo, row_hi, _U8_RESIZE_BLOCK):
            hi = min(lo + _U8_RESIZE_BLOCK, row_hi)
            block_u8 = src[lo:hi]
            # Per-row solid-white detection (all pixels == 255)
            non_white = (block_u8 != 255).any(axis=(1, 2))
            if not non_white.any():
                mid[lo:hi] = white_row_f32[None, :, None]
                row_is_white[lo:hi] = True
                continue

            if not non_white.all():
                w_idx = np.flatnonzero(~non_white)
                mid[lo + w_idx] = white_row_f32[None, :, None]
                row_is_white[lo + w_idx] = True
                active_rel = np.flatnonzero(non_white)
                active_u8 = block_u8[active_rel]
                dst_rows = lo + active_rel
            else:
                active_u8 = block_u8
                dst_rows = None

            bh = active_u8.shape[0]
            if (
                c == 3
                and gray_acc_buf is not None
                and gray_term_buf is not None
                and gray_taps_buf is not None
                and np.array_equal(active_u8[:, :, 0], active_u8[:, :, 1])
                and np.array_equal(active_u8[:, :, 0], active_u8[:, :, 2])
            ):
                src_g = u8_to_f32[active_u8[:, :, 0]]
                g_acc = gray_acc_buf[:bh]
                g_term = gray_term_buf[:bh]
                g_taps = gray_taps_buf[:bh]
                np.take(src_g, ix0, axis=1, out=g_taps)
                np.multiply(g_taps, wx0, out=g_acc)
                for idx_k, w_k in ((ix1, wx1), (ix2, wx2), (ix3, wx3)):
                    np.take(src_g, idx_k, axis=1, out=g_taps)
                    np.multiply(g_taps, w_k, out=g_term)
                    g_acc += g_term
                if dst_rows is None:
                    mid[lo:hi, :, 0] = g_acc
                    mid[lo:hi, :, 1] = g_acc
                    mid[lo:hi, :, 2] = g_acc
                else:
                    mid[dst_rows, :, 0] = g_acc
                    mid[dst_rows, :, 1] = g_acc
                    mid[dst_rows, :, 2] = g_acc
                continue

            src_block = u8_to_f32[active_u8]
            acc = acc_buf[:bh]
            term = term_buf[:bh]
            taps = taps_buf[:bh]
            np.take(src_block, ix0, axis=1, out=taps)
            np.multiply(taps, wx0[:, None], out=acc)
            for idx_k, w_k in ((ix1, wx1), (ix2, wx2), (ix3, wx3)):
                np.take(src_block, idx_k, axis=1, out=taps)
                np.multiply(taps, w_k[:, None], out=term)
                acc += term
            if dst_rows is None:
                mid[lo:hi] = acc
            else:
                mid[dst_rows] = acc

    workers = min(_RESIZE_THREADS, max(1, in_h // _RESIZE_ROWS_PER_THREAD)) if parallel else 1
    if workers == 1:
        _x_range(0, in_h)
    else:
        bounds = [round(in_h * i / workers) for i in range(workers + 1)]
        pool = _get_resize_pool()
        futures = [pool.submit(_x_range, bounds[b], bounds[b + 1]) for b in range(workers)]
        for fut in futures:
            fut.result()

    out = np.empty((out_h, out_w, c), dtype=np.uint8)
    out_row_all_white = (
        row_is_white[iy[:, 0]]
        & row_is_white[iy[:, 1]]
        & row_is_white[iy[:, 2]]
        & row_is_white[iy[:, 3]]
    )

    def _y_range(row_lo: int, row_hi: int) -> None:
        buf_h = min(_U8_RESIZE_BLOCK, row_hi - row_lo)
        if buf_h <= 0:
            return
        y_acc_buf = np.empty((buf_h, out_w, c), dtype=np.float32)
        y_term_buf = np.empty_like(y_acc_buf)
        y_taps_buf = np.empty_like(y_acc_buf)
        for lo in range(row_lo, row_hi, _U8_RESIZE_BLOCK):
            hi = min(lo + _U8_RESIZE_BLOCK, row_hi)
            w_mask = out_row_all_white[lo:hi]
            if w_mask.all():
                out[lo:hi] = 255
                continue
            if w_mask.any():
                w_idx = np.flatnonzero(w_mask)
                out[lo + w_idx] = 255
                active = lo + np.flatnonzero(~w_mask)
            else:
                active = None

            bh = (hi - lo) if active is None else active.shape[0]
            acc = y_acc_buf[:bh]
            term = y_term_buf[:bh]
            taps = y_taps_buf[:bh]
            iy_slice = iy[lo:hi] if active is None else iy[active]
            wy_slice = wy[lo:hi] if active is None else wy[active]

            np.take(mid, iy_slice[:, 0], axis=0, out=taps)
            np.multiply(taps, wy_slice[:, 0, None, None], out=acc)
            for k in (1, 2, 3):
                np.take(mid, iy_slice[:, k], axis=0, out=taps)
                np.multiply(taps, wy_slice[:, k, None, None], out=term)
                acc += term
            np.rint(acc, out=acc)
            np.clip(acc, np.float32(0.0), np.float32(255.0), out=acc)
            if active is None:
                out[lo:hi] = acc
            else:
                out[active] = acc

    y_workers = min(_RESIZE_THREADS, max(1, out_h // _RESIZE_ROWS_PER_THREAD)) if parallel else 1
    if y_workers == 1:
        _y_range(0, out_h)
    else:
        y_bounds = [round(out_h * i / y_workers) for i in range(y_workers + 1)]
        pool = _get_resize_pool()
        futures = [pool.submit(_y_range, y_bounds[b], y_bounds[b + 1]) for b in range(y_workers)]
        for fut in futures:
            fut.result()
    return out


def preprocess_images(
    images: list[Image.Image],
    *,
    size: tuple[int, int],
    rescale_factor: float,
    image_mean: list[float],
    image_std: list[float],
    rescale_before_resize: bool = False,
    allow_inner_parallel: bool = True,
) -> np.ndarray:
    """PIL images → ``(B, 3, H, W)`` float32 ``pixel_values``.

    ``rescale_before_resize`` selects PP-DocLayoutV4's single-round float
    bicubic path (cast uint8 to float32, resize across x and y without
    intermediate saturation, round and clip once to uint8, then rescale) over
    V3's uint8 resize (which rounds between passes). V4's reference resizes
    uint8 with ``cv2.resize``, which rounds once; resizing an integer tensor
    rounds twice, and the drift is enough to permute the predicted reading
    order.
    """
    out_h, out_w = size
    n = len(images)
    batch = np.empty((n, 3, out_h, out_w), dtype=np.float32)
    if n == 0:
        return batch
    mean = np.asarray(image_mean, dtype=np.float32)[:, None, None]
    std = np.asarray(image_std, dtype=np.float32)[:, None, None]
    factor = np.float32(rescale_factor)
    luts = [
        (np.arange(256, dtype=np.float32) * factor - mean[c, 0, 0]) / std[c, 0, 0] for c in range(3)
    ]
    native_lut = np.stack(luts) if rescale_before_resize and _native_resize is not None else None
    # Parallelize across pages for multi-page batches, or across row blocks for a single page.
    batch_parallel = n > 1 and _RESIZE_THREADS > 1
    inner_parallel = allow_inner_parallel and not batch_parallel and _RESIZE_THREADS > 1

    # Ensure lazy PIL images are decoded before concurrent worker threads touch them.
    rgb_images = [img if img.mode == "RGB" else img.convert("RGB") for img in images]
    if batch_parallel:
        for img in rgb_images:
            img.load()

    def _process_one(i: int) -> None:
        hwc = np.asarray(rgb_images[i], dtype=np.uint8)
        if native_lut is not None and hwc.shape[:2] != size:
            _native_resize(
                hwc,
                *_resize_plan(hwc.shape[1], out_w, float_kernel=True),
                *_resize_plan(hwc.shape[0], out_h, float_kernel=True),
                native_lut,
                batch[i],
            )
            return
        if rescale_before_resize:
            resized = _resize_float_from_u8_hwc(hwc, out_h, out_w, parallel=inner_parallel)
        else:
            resized = _resize_u8_hwc(hwc, out_h, out_w, parallel=inner_parallel)
        for c in range(3):
            batch[i, c] = luts[c][resized[:, :, c]]

    if batch_parallel:
        pool = _get_resize_pool()
        futures = [pool.submit(_process_one, i) for i in range(n)]
        for fut in futures:
            fut.result()
    else:
        for i in range(n):
            _process_one(i)
    return batch


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-free logistic — the order head emits ±1e4 mask values."""
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def order_sequences(order_logits: np.ndarray) -> np.ndarray:
    """Reading-order rank per query from the order head, ``(B, Q)``.

    Mirrors ``PPDocLayoutV3ImageProcessor._get_order_seqs``: each query
    collects votes from the pairwise "before" scores, and its rank is its
    position in the ascending vote order.
    """
    scores = _sigmoid(order_logits.astype(np.float32))
    batch, n, _ = scores.shape
    votes = np.triu(scores, 1).sum(axis=1) + np.tril(1.0 - scores.transpose(0, 2, 1), -1).sum(
        axis=1
    )
    pointers = np.argsort(votes, axis=1, kind="stable")
    seq = np.empty_like(pointers)
    ranks = np.arange(n, dtype=pointers.dtype)
    for b in range(batch):
        seq[b, pointers[b]] = ranks
    return seq


def _top_detections(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat top-*k* (k = queries) over queries × classes: ``(scores, labels, queries)``."""
    batch, num_queries, num_classes = logits.shape
    scores_all = _sigmoid(logits.astype(np.float32)).reshape(batch, -1)
    k = num_queries
    # torch.topk(sorted=True): the k best, descending. argpartition + stable
    # sort of the selected block reproduces it up to exact score ties (torch
    # orders those by its own kernel) and NaN scores (torch ranks NaN first,
    # this ranks it last), neither of which a trained head's float logits
    # produce in practice.
    part = np.argpartition(-scores_all, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores_all, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    index = np.take_along_axis(part, order, axis=1)
    scores = np.take_along_axis(scores_all, index, axis=1)
    return scores, index % num_classes, index // num_classes


def decode_detections(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    order_logits: np.ndarray,
    orig_sizes: list[tuple[int, int]],
    threshold: float,
) -> list[dict[str, np.ndarray]]:
    """PP-DocLayoutV3 graph outputs → per-image ``{scores, labels, boxes, order_seq}``.

    Mirrors ``post_process_object_detection`` minus the polygon masks: boxes
    are ``xyxy`` in original pixels, rows are thresholded and sorted by the
    model's reading order.
    """
    scores, labels, queries = _top_detections(logits)
    centers = pred_boxes[..., :2]
    dims = pred_boxes[..., 2:]
    boxes = np.concatenate([centers - 0.5 * dims, centers + 0.5 * dims], axis=-1)
    seq = order_sequences(order_logits)

    results: list[dict[str, np.ndarray]] = []
    for b in range(len(orig_sizes)):
        height, width = orig_sizes[b]
        scale = np.asarray([width, height, width, height], dtype=np.float32)
        b_boxes = boxes[b][queries[b]] * scale
        b_seq = seq[b][queries[b]]
        keep = scores[b] >= threshold
        kept_seq = b_seq[keep]
        sort_idx = np.argsort(kept_seq, kind="stable")
        results.append(
            {
                "scores": scores[b][keep][sort_idx],
                "labels": labels[b][keep][sort_idx],
                "boxes": b_boxes[keep][sort_idx],
                "order_seq": kept_seq[sort_idx],
            }
        )
    return results


# -- PP-DocLayoutV4 ------------------------------------------------------------
#
# The graph helpers below replace the ``scipy.sparse.csgraph`` calls of the
# reference processor with plain Python: pages keep tens of boxes, and scipy is
# not a core dependency. Only the *partition* into components matters to the
# decode (cycle removal compares component labels for equality; the undirected
# components are numbered by their smallest node, as scipy numbers them), so the
# results are identical.


def _find_cycle(num_nodes: int, edges: dict[tuple[int, int], float]) -> list[int] | None:
    """First DFS cycle, visiting nodes by index and neighbours in edge insertion order.

    Matches ``PPDocLayoutV4ImageProcessor._find_cycle`` (and PaddleX's reading
    order decoder): iterative DFS avoids recursion limits on dense graphs while
    preserving the exact traversal order.
    """
    graph: list[list[int]] = [[] for _ in range(num_nodes)]
    for source, target in edges:
        graph[source].append(target)
    visited = [False] * num_nodes
    on_path = [False] * num_nodes
    for start in range(num_nodes):
        if visited[start]:
            continue
        visited[start] = True
        on_path[start] = True
        path = [start]
        work = [(start, 0)]
        while work:
            node, idx = work[-1]
            if idx < len(graph[node]):
                work[-1] = (node, idx + 1)
                neighbour = graph[node][idx]
                if not visited[neighbour]:
                    visited[neighbour] = True
                    on_path[neighbour] = True
                    path.append(neighbour)
                    work.append((neighbour, 0))
                elif on_path[neighbour]:
                    return path[path.index(neighbour) :]
            else:
                work.pop()
                on_path[path.pop()] = False
    return None


def _remove_cycles(num_nodes: int, edges: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Drop the weakest edge of the first DFS cycle repeatedly until the graph is a DAG.

    Mirrors ``PPDocLayoutV4ImageProcessor._remove_cycles`` (``transformers>=5.25``):
    dropping the weakest edge across an entire SCC can remove additional
    successor relations when cycles overlap. Confidence ties keep the first
    edge in the cycle's traversal order.
    """
    edges = dict(edges)
    while True:
        cycle = _find_cycle(num_nodes, edges)
        if cycle is None:
            return list(edges)
        cycle_edges = zip(cycle, cycle[1:] + cycle[:1], strict=True)
        weakest = min(cycle_edges, key=edges.__getitem__)
        del edges[weakest]


def _weak_components(num_nodes: int, edges) -> list[list[int]]:
    """Connected components of the undirected view, numbered by their smallest node."""
    neighbours: list[list[int]] = [[] for _ in range(num_nodes)]
    for i, j in edges:
        neighbours[i].append(j)
        neighbours[j].append(i)
    labels = [-1] * num_nodes
    count = 0
    for start in range(num_nodes):
        if labels[start] != -1:
            continue
        labels[start] = count
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for other in neighbours[node]:
                if labels[other] == -1:
                    labels[other] = count
                    frontier.append(other)
        count += 1
    components: list[list[int]] = [[] for _ in range(count)]
    for node, label in enumerate(labels):
        components[label].append(node)
    return components


def _topological_sort(
    num_nodes: int, edges: list[tuple[int, int]], relative_scores: np.ndarray
) -> list[int]:
    """Topological order of a DAG, ties broken by a Borda count of the relative scores.

    ``relative_scores[i, j]`` high means *i* is likely read before *j*; equal
    counts go to the smaller index.
    """
    in_degree = [0] * num_nodes
    graph: defaultdict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        graph[i].append(j)
        in_degree[j] += 1

    candidates = [node for node in range(num_nodes) if in_degree[node] == 0]
    order: list[int] = []
    while candidates:
        if len(candidates) == 1:
            best = candidates[0]
        else:
            best, best_score = None, -1.0
            for candidate in candidates:
                score = sum(
                    relative_scores[candidate][other] for other in candidates if other != candidate
                )
                if score > best_score or (
                    score == best_score and (best is None or candidate < best)
                ):
                    best_score = score
                    best = candidate
            if best is None:
                # Every count is NaN (fp16 overflow in the order head). The
                # reference raises here; take the smallest index instead of
                # failing the whole layout batch. Finite scores never get here.
                best = min(candidates)
        candidates.remove(best)
        order.append(best)
        for neighbour in graph[best]:
            in_degree[neighbour] -= 1
            if in_degree[neighbour] == 0:
                candidates.append(neighbour)

    # A cycle that survived cycle removal would strand nodes; append them.
    if len(order) < num_nodes:
        placed = set(order)
        order.extend(node for node in range(num_nodes) if node not in placed)
    return order


def decode_reading_order(relative_logits: np.ndarray, successor_logits: np.ndarray) -> np.ndarray:
    """0-based reading-order rank per box from PP-DocLayoutV4's two order heads.

    Mirrors ``PPDocLayoutV4ImageProcessor._decode_reading_order``: positive
    successor logits form a "directly precedes" graph, which is made acyclic,
    split into connected components and sorted topologically; the relative
    order scores break ties inside a component and order the components by
    their mean vote. Both matrices are restricted to the kept boxes.
    """
    num_boxes = successor_logits.shape[0]
    if num_boxes <= 1:
        return np.zeros(num_boxes, dtype=np.int64)

    rows, cols = np.nonzero(successor_logits > 0)  # row-major, as the reference's nested loops
    edges = {
        (int(i), int(j)): float(successor_logits[i, j])
        for i, j in zip(rows, cols, strict=True)
        if i != j
    }
    dag_edges = _remove_cycles(num_boxes, edges)
    components = _weak_components(num_boxes, dag_edges)

    # The successor head masks its diagonal with -1e4; exp(-|x|) never overflows.
    magnitude = np.exp(-np.abs(relative_logits))
    relative_scores = np.where(
        relative_logits >= 0, 1.0 / (1.0 + magnitude), magnitude / (1.0 + magnitude)
    )
    np.fill_diagonal(relative_scores, 0.0)
    node_votes = relative_scores.sum(axis=0)

    component_orders: list[list[int]] = []
    for component in components:
        if len(component) == 1:
            component_orders.append(list(component))
            continue
        nodes = sorted(component)
        local_index = {node: local for local, node in enumerate(nodes)}
        local_edges = [
            (local_index[i], local_index[j])
            for i, j in dag_edges
            if i in local_index and j in local_index
        ]
        local_scores = relative_scores[np.ix_(nodes, nodes)]
        local_order = _topological_sort(len(nodes), local_edges, local_scores)
        component_orders.append([nodes[local] for local in local_order])

    # Earliest-reading component first, by mean relative-order vote.
    component_orders.sort(key=lambda component: float(np.mean(node_votes[component])))

    ranks = np.zeros(num_boxes, dtype=np.int64)
    for rank, node in enumerate(node for component in component_orders for node in component):
        ranks[node] = rank
    return ranks


def quad_corners(pred_boxes: np.ndarray) -> np.ndarray:
    """``(..., 10)`` quad parameters → ``(..., 4, 2)`` normalized corners (TL, TR, BR, BL)."""
    if pred_boxes.shape[-1] != 10:
        raise ValueError(f"PP-DocLayoutV4 boxes have 10 coordinates, got {pred_boxes.shape[-1]}")
    centers = pred_boxes[..., None, :2]
    offsets = pred_boxes[..., 2:].reshape(*pred_boxes.shape[:-1], 4, 2) - np.float32(0.5)
    return centers + offsets


#: Labels a low-scoring PP-DocLayoutV4 detection may be rescued under: text a
#: reader needs. Figures, tables, formulas and page furniture are not.
RESCUE_LABELS: frozenset[str] = frozenset(
    {"abstract", "text", "paragraph_title", "reference_content"}
)

#: Overlap with any kept box, as a share of either box's area, above which a
#: low-scoring detection is a duplicate of it and is not rescued.
RESCUE_MAX_OVERLAP = 0.2


def _overlap_shares(box: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intersection of ``box`` with each of ``others`` as a share of each area."""
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    own = max(float((box[2] - box[0]) * (box[3] - box[1])), 1e-9)
    theirs = np.maximum((others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]), 1e-9)
    return inter / own, inter / theirs


def rescue_uncovered_text(
    scores: np.ndarray,
    labels: np.ndarray,
    queries: np.ndarray,
    boxes: np.ndarray,
    keep: np.ndarray,
    *,
    rescue_threshold: float,
    id2label: dict[int, str],
) -> np.ndarray:
    """Rows of one page to keep although they score below the threshold.

    PP-DocLayoutV4 sometimes scores a block of plain text far below the
    threshold although nothing else covers it: the opening paragraph of a
    structured abstract ("Background ...") came out at 0.13 to 0.25 as both
    ``text`` and ``abstract`` on papers where V3 kept it, and the paragraph
    was lost. A row is rescued when it scores at least ``rescue_threshold``,
    has a label in :data:`RESCUE_LABELS`, and overlaps no kept box (nor a
    box rescued before it) by more than :data:`RESCUE_MAX_OVERLAP` of either
    box's area. One row per query: its ``abstract`` row when that scores at
    least ``rescue_threshold`` (abstract assembly reads the label), else its
    best text-like row.

    ``scores``, ``labels`` and ``queries`` are one page's top-*k* rows,
    ``boxes`` their ``xyxy`` boxes and ``keep`` the rows the threshold kept.
    Returns a mask over the rows.
    """
    rescued = np.zeros(len(scores), dtype=bool)
    candidates = np.flatnonzero(~keep & (scores >= rescue_threshold))
    if len(candidates) == 0:
        return rescued
    kept_queries = set(queries[keep].tolist())
    best: dict[int, int] = {}
    for row in candidates.tolist():
        label = id2label.get(int(labels[row]))
        query = int(queries[row])
        if label not in RESCUE_LABELS or query in kept_queries:
            continue
        current = best.get(query)
        if (
            current is None
            or (label == "abstract") > (id2label.get(int(labels[current])) == "abstract")
            or (
                (label == "abstract") == (id2label.get(int(labels[current])) == "abstract")
                and scores[row] > scores[current]
            )
        ):
            best[query] = row
    taken = [boxes[keep]] if keep.any() else []
    for row in sorted(best.values(), key=lambda r: -float(scores[r])):
        box = boxes[row]
        if taken:
            others = np.concatenate(taken)
            own_share, their_share = _overlap_shares(box, others)
            if (own_share > RESCUE_MAX_OVERLAP).any() or (their_share > RESCUE_MAX_OVERLAP).any():
                continue
        rescued[row] = True
        taken.append(box[None, :])
    return rescued


def decode_detections_v4(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    relative_order_logits: np.ndarray,
    successor_order_logits: np.ndarray,
    orig_sizes: list[tuple[int, int]],
    threshold: float,
    *,
    rescue_threshold: float | None = None,
    id2label: dict[int, str] | None = None,
) -> list[dict[str, np.ndarray]]:
    """PP-DocLayoutV4 graph outputs → per-image ``{scores, labels, boxes, polygon_points, order_seq}``.

    Mirrors ``PPDocLayoutV4ImageProcessor.post_process_object_detection``:
    ``boxes`` is the ``xyxy`` rectangle enclosing each quad in original
    pixels, and rows are thresholded and sorted by the decoded reading order.
    A query kept under several labels shares one rank.

    With ``rescue_threshold`` below ``threshold`` (and ``id2label``), the rows
    :func:`rescue_uncovered_text` picks are kept too and ordered with the
    rest; the result's ``rescued`` mask marks them.
    """
    scores, labels, queries = _top_detections(logits)
    corners = quad_corners(pred_boxes.astype(np.float32))
    rescue = (
        (float(rescue_threshold), id2label)
        if rescue_threshold is not None and id2label is not None and rescue_threshold < threshold
        else None
    )

    results: list[dict[str, np.ndarray]] = []
    for b in range(len(orig_sizes)):
        height, width = orig_sizes[b]
        scale = np.asarray([width, height], dtype=np.float32)
        keep = scores[b] >= threshold
        rescued = np.zeros_like(keep)
        if rescue is not None and np.any(~keep & (scores[b] >= rescue[0])):
            rescue_at, rescue_labels = rescue
            page_corners = corners[b][queries[b]] * scale
            page_boxes = np.concatenate(
                [page_corners.min(axis=-2), page_corners.max(axis=-2)], axis=-1
            )
            rescued = rescue_uncovered_text(
                scores[b],
                labels[b],
                queries[b],
                page_boxes,
                keep,
                rescue_threshold=rescue_at,
                id2label=rescue_labels,
            )
            keep = keep | rescued
        b_queries = queries[b][keep]
        b_corners = corners[b][b_queries] * scale
        unique_queries, inverse = np.unique(b_queries, return_inverse=True)
        submatrix = np.ix_(unique_queries, unique_queries)
        ranks = decode_reading_order(
            relative_order_logits[b][submatrix].astype(np.float32, copy=False),
            successor_order_logits[b][submatrix].astype(np.float32, copy=False),
        )
        order_seq = ranks[inverse.reshape(-1)]
        sort_idx = np.argsort(order_seq, kind="stable")
        sorted_corners = b_corners[sort_idx]
        results.append(
            {
                "scores": scores[b][keep][sort_idx],
                "labels": labels[b][keep][sort_idx],
                "boxes": np.concatenate(
                    [sorted_corners.min(axis=-2), sorted_corners.max(axis=-2)], axis=-1
                ),
                "polygon_points": sorted_corners,
                "order_seq": order_seq[sort_idx],
                "rescued": rescued[keep][sort_idx],
            }
        )
    return results


def architecture_label(architecture: str) -> str:
    """``PPDocLayoutV4ForObjectDetection`` → ``PP-DocLayoutV4`` (for logs and errors)."""
    for version in ("V4", "V3"):
        if f"PPDocLayout{version}" in architecture:
            return f"PP-DocLayout{version}"
    return architecture


def _gpu_layout_preprocess_enabled() -> bool:
    """Whether CUDA PP-DocLayoutV4 runs bicubic resize/normalize on GPU via ONNX."""
    import os

    raw = os.environ.get("BIBR_GPU_LAYOUT_PREPROCESS", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _build_v4_gpu_preprocessor_bytes(out_h: int, out_w: int, rescale_factor: float) -> bytes:
    """Build a minimal 8-node ONNX graph: ``uint8 (B, H, W, 3) -> float32 (B, 3, out_h, out_w)``."""
    from bibr.utils.onnx_graph_opt import (
        _enc_attr_float,
        _enc_attr_int,
        _enc_attr_ints,
        _enc_ld,
        _enc_str,
        _enc_tag,
        _enc_tensor,
        _enc_varint,
    )

    def _attr_str(name: str, val: str) -> bytes:
        return (
            _enc_str(1, name) + _enc_ld(4, val.encode("utf-8")) + _enc_tag(20, 0) + _enc_varint(3)
        )

    def _node(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs=()) -> bytes:
        parts = [_enc_str(1, x) for x in inputs] + [_enc_str(2, x) for x in outputs]
        parts += [_enc_str(3, name), _enc_str(4, op_type)]
        parts += [_enc_ld(5, a) for a in attrs]
        return b"".join(parts)

    def _vi(name: str, elem_type: int, dims: list[int | str]) -> bytes:
        dim_bytes = [
            _enc_ld(1, _enc_tag(1, 0) + _enc_varint(d))
            if isinstance(d, int)
            else _enc_ld(1, _enc_str(2, d))
            for d in dims
        ]
        tensor_t = _enc_tag(1, 0) + _enc_varint(elem_type) + _enc_ld(2, b"".join(dim_bytes))
        return _enc_str(1, name) + _enc_ld(2, _enc_ld(1, tensor_t))

    inits = [
        _enc_tensor("scale_f", np.array(rescale_factor, dtype=np.float32)),
        _enc_tensor("roi_empty", np.array([], dtype=np.float32)),
        _enc_tensor("scales_empty", np.array([], dtype=np.float32)),
        _enc_tensor("zero_f", np.array(0.0, dtype=np.float32)),
        _enc_tensor("one_f", np.array(1.0, dtype=np.float32)),
        _enc_tensor("idx_0", np.array([0], dtype=np.int64)),
        _enc_tensor("chw_target", np.array([3, int(out_h), int(out_w)], dtype=np.int64)),
    ]
    nodes = [
        _node("Cast", ["img_u8"], ["img_f32"], "pre_cast", [_enc_attr_int("to", 1)]),
        _node("Mul", ["img_f32", "scale_f"], ["img_01"], "pre_mul"),
        _node(
            "Transpose", ["img_01"], ["img_nchw"], "pre_tr", [_enc_attr_ints("perm", [0, 3, 1, 2])]
        ),
        _node("Shape", ["img_nchw"], ["sh"], "pre_sh"),
        _node("Gather", ["sh", "idx_0"], ["b_dim"], "pre_b", [_enc_attr_int("axis", 0)]),
        _node(
            "Concat",
            ["b_dim", "chw_target"],
            ["target_sizes"],
            "pre_cat",
            [_enc_attr_int("axis", 0)],
        ),
        _node(
            "Resize",
            ["img_nchw", "roi_empty", "scales_empty", "target_sizes"],
            ["resized"],
            "pre_resize",
            [
                _attr_str("mode", "cubic"),
                _attr_str("coordinate_transformation_mode", "half_pixel"),
                _enc_attr_float("cubic_coeff_a", -0.75),
            ],
        ),
        _node("Clip", ["resized", "zero_f", "one_f"], ["pixel_values"], "pre_clip"),
    ]
    graph = b"".join(
        [_enc_ld(1, n) for n in nodes]
        + [_enc_str(2, "pre_v4")]
        + [_enc_ld(5, init) for init in inits]
        + [_enc_ld(11, _vi("img_u8", 2, ["B", "H", "W", 3]))]
        + [_enc_ld(12, _vi("pixel_values", 1, ["B", 3, int(out_h), int(out_w)]))]
    )
    opset = _enc_str(1, "") + _enc_tag(2, 0) + _enc_varint(17)
    return _enc_tag(1, 0) + _enc_varint(9) + _enc_ld(7, graph) + _enc_ld(8, opset)


class OnnxLayoutBackend:
    """ORT session + numpy pre/post-processing behind ``BaseLayoutDetector``."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        device: str | None = None,
        threshold: float,
        rescue_threshold: float | None = None,
    ) -> None:
        from bibr.utils.onnx_providers import create_session

        self.bundle_dir = Path(bundle_dir)
        self.manifest = read_onnx_manifest(self.bundle_dir)
        self.architecture = self.manifest.get("architecture", PP_DOCLAYOUT_V3)
        if self.architecture not in _GRAPH_OUTPUTS:
            raise ConfigurationError(
                f"ONNX layout bundle {self.bundle_dir} declares architecture "
                f"{self.architecture!r}; bibr supports {sorted(_GRAPH_OUTPUTS)}"
            )
        self.output_names = _GRAPH_OUTPUTS[self.architecture]
        pre = self.manifest.get("preprocessing", {})
        size = pre.get("size", {"height": 800, "width": 800})
        self.size = (int(size["height"]), int(size["width"]))
        self.rescale_factor = float(pre.get("rescale_factor", 1.0 / 255.0))
        self.image_mean = [float(v) for v in pre.get("image_mean", [0.0, 0.0, 0.0])]
        self.image_std = [float(v) for v in pre.get("image_std", [1.0, 1.0, 1.0])]
        self.rescale_before_resize = bool(
            pre.get("rescale_before_resize", self.architecture == PP_DOCLAYOUT_V4)
        )
        self.threshold = threshold
        # PP-DocLayoutV4 only: see rescue_uncovered_text.
        self.rescue_threshold = rescue_threshold
        model_path = self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL)
        self._model_path = model_path
        self._cpu_session = None
        self._cpu_session_lock = threading.Lock()
        self._gpu_pre_session = None
        self._gpu_pre_lock = threading.Lock()
        self._gpu_device_id = 0
        self.session, self.device = create_session(
            model_path,
            device=device,
            model_name=f"layout ({architecture_label(self.architecture)} ONNX)",
            # CPU-only layout sessions skip ORT's CPU arena (audit-measured
            # ~5 GB at batch 8); a no-op when the chain includes CUDA.
            disable_cpu_arena=True,
            # Every CoreML configuration fails on this graph at run time: the
            # default format errors on any input and MLProgram aborts the process.
            allow_coreml=False,
        )
        self._input_name = self.session.get_inputs()[0].name
        if self.device == "cuda":
            try:
                cuda_opts = self.session.get_provider_options().get("CUDAExecutionProvider", {})
                self._gpu_device_id = int(cuda_opts.get("device_id", 0))
            except Exception:  # noqa: BLE001
                self._gpu_device_id = 0
        outputs = {o.name for o in self.session.get_outputs()}
        for required in self.output_names:
            if required not in outputs:
                raise ValueError(
                    f"ONNX layout bundle {self.bundle_dir} lacks output {required!r} "
                    f"(has {sorted(outputs)})"
                )
        logger.info(
            "ONNX layout session ready (bundle=%s, model=%s, device=%s, input=%dx%d)",
            self.bundle_dir,
            architecture_label(self.architecture),
            self.device,
            self.size[0],
            self.size[1],
        )

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def close(self) -> None:
        for sess in (self.session, self._cpu_session, self._gpu_pre_session):
            if sess is not None and hasattr(sess, "close"):
                with contextlib.suppress(Exception):
                    sess.close()
        self.session = None
        self._cpu_session = None
        self._gpu_pre_session = None

    @property
    def supports_gpu_preprocess(self) -> bool:
        """True when CUDA GPU ONNX bicubic preprocessing is active for this layout model."""
        return (
            self.device == "cuda"
            and self.architecture == PP_DOCLAYOUT_V4
            and self.rescale_before_resize
            and self.image_mean == [0.0, 0.0, 0.0]
            and self.image_std == [1.0, 1.0, 1.0]
            and hasattr(self.session, "io_binding")
            and _gpu_layout_preprocess_enabled()
        )

    def _get_gpu_preprocessor(self):
        sess = self._gpu_pre_session
        if sess is not None:
            return sess
        with self._gpu_pre_lock:
            if self._gpu_pre_session is not None:
                return self._gpu_pre_session
            try:
                from bibr.utils.onnx_providers import (
                    _REGISTERED_CUDA_ARENAS,
                    get_ort_providers,
                    import_onnxruntime,
                    shrink_arena_after_runs,
                )

                ort = import_onnxruntime("GPU layout preprocessor")
                model_bytes = _build_v4_gpu_preprocessor_bytes(
                    self.size[0], self.size[1], self.rescale_factor
                )
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                use_shared = self._gpu_device_id in _REGISTERED_CUDA_ARENAS
                if use_shared:
                    with contextlib.suppress(Exception):
                        opts.add_session_config_entry("session.use_env_allocators", "1")
                provs = get_ort_providers(
                    enable_cuda=True,
                    enable_coreml=False,
                    model_name="layout_preprocess",
                    cuda_device_id=self._gpu_device_id,
                )
                raw_pre_sess = ort.InferenceSession(model_bytes, sess_options=opts, providers=provs)
                self._gpu_pre_session = shrink_arena_after_runs(
                    raw_pre_sess, shared_cuda_arena=use_shared
                )
            except Exception:  # noqa: BLE001 — fail closed to CPU preprocess
                logger.debug("GPU layout preprocessor init failed; using CPU resize", exc_info=True)
                self._gpu_pre_session = False
            return self._gpu_pre_session

    def _forward_gpu_u8(
        self,
        u8_batch: np.ndarray,
        *,
        session=None,
        fixed_batch: int = 0,
    ) -> tuple[np.ndarray, ...] | None:
        """Run GPU uint8 resize + V4 forward with zero-copy GPU OrtValue handoff.

        When ``fixed_batch > 1`` and ``u8_batch.shape[0] < fixed_batch``, pads
        the tail batch to ``fixed_batch`` (repeating the last frame) and slices
        outputs back to ``actual_b`` so ORT's single-entry cuDNN Conv plan cache
        never sees a batch-size transition (avoiding multi-second cuDNN v9
        re-planning stalls on partial tail batches).
        """
        if session is not None and session is not self.session:
            return None
        pre_sess = self._get_gpu_preprocessor()
        if not pre_sess:
            return None
        actual_b = int(u8_batch.shape[0])
        padded = False
        feed_u8 = np.ascontiguousarray(u8_batch)
        if fixed_batch > 1 and 0 < actual_b < fixed_batch:
            pad_n = fixed_batch - actual_b
            tail = np.repeat(feed_u8[-1:], pad_n, axis=0)
            feed_u8 = np.ascontiguousarray(np.concatenate((feed_u8, tail), axis=0))
            padded = True
        gpu_id = self._gpu_device_id
        pre_io = pre_sess.io_binding()
        pre_io.bind_cpu_input("img_u8", feed_u8)
        pre_io.bind_output("pixel_values", device_type="cuda", device_id=gpu_id)
        pre_sess.run_with_iobinding(pre_io)
        pv_gpu = pre_io.get_outputs()[0]

        return self._detect_gpu_pixels(pv_gpu, actual_b, fixed_batch if padded else 0)

    def _detect_gpu_pixels(
        self, pv_gpu: Any, actual_b: int, fixed_batch: int
    ) -> tuple[np.ndarray, ...]:
        det_io = self.session.io_binding()
        det_io.bind_ortvalue_input(self._input_name, pv_gpu)
        for out_name in self.output_names:
            det_io.bind_output(out_name, device_type="cpu")
        self.session.run_with_iobinding(det_io)
        outs = tuple(ov.numpy() for ov in det_io.get_outputs())
        if actual_b < fixed_batch:
            outs = tuple(
                arr[:actual_b] if arr.ndim > 0 and arr.shape[0] == fixed_batch else arr
                for arr in outs
            )
        return outs

    def run_u8_pages(
        self, pages: list[np.ndarray], *, fixed_batch: int = 0
    ) -> list[dict[str, Any]]:
        """Resize separate RGB pages directly into one CUDA detector batch.

        Bind each page's output at its own offset, even when the sizes match.
        This avoids stacking full-resolution pages in host memory. Padding
        repeats the last page to keep the detector's cuDNN plan stable.
        """
        if not pages:
            return []
        pre = self._get_gpu_preprocessor()
        if not pre:
            return self.run([Image.fromarray(page) for page in pages], session=self.session)

        import onnxruntime as ort

        from bibr.utils.onnx_providers import defer_arena_shrink

        sizes = [(page.shape[0], page.shape[1]) for page in pages]
        count = max(len(pages), fixed_batch)
        height, width = self.size
        shape = (count, 3, height, width)
        device = self._gpu_device_id
        pixels = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", device)
        stride = 3 * height * width * np.dtype(np.float32).itemsize
        # Each synchronous resize writes disjoint, whole pages. Keep the
        # owning OrtValue alive until the detector has finished reading it.
        for i in range(count):
            page = pages[min(i, len(pages) - 1)]
            feed = np.ascontiguousarray(page[None])
            io = pre.io_binding()
            io.bind_cpu_input("img_u8", feed)
            io.bind_output(
                "pixel_values",
                "cuda",
                device,
                np.float32,
                (1, 3, height, width),
                pixels.data_ptr() + i * stride,
            )
            # Reuse the same resize workspace until the size changes. Release
            # unused blocks on the last page, including any repeated padding.
            reuse = i + 1 < count and page.shape == pages[min(i + 1, len(pages) - 1)].shape
            with defer_arena_shrink(pre) if reuse else contextlib.nullcontext():
                pre.run_with_iobinding(io)
        outputs = self._detect_gpu_pixels(pixels, len(pages), fixed_batch)
        return self._decode_v4(outputs, sizes)

    def run_u8_batch(
        self,
        u8_batch: np.ndarray,
        orig_sizes: list[tuple[int, int]],
        *,
        session=None,
        fixed_batch: int = 0,
    ) -> list[dict[str, Any]]:
        """Execute zero-copy GPU resize + forward + decode on a ``(B, H, W, 3)`` uint8 batch."""
        outputs = self._forward_gpu_u8(u8_batch, session=session, fixed_batch=fixed_batch)
        if outputs is None:
            from PIL import Image as PilImage

            imgs = [PilImage.fromarray(u8_batch[i], mode="RGB") for i in range(u8_batch.shape[0])]
            return self.run_preprocessed(self.preprocess(imgs), orig_sizes, session=session)
        if self.architecture == PP_DOCLAYOUT_V4:
            return self._decode_v4(outputs, orig_sizes)
        return decode_detections(*outputs, orig_sizes, self.threshold)

    def _session_on_cpu(self):
        """A CPU session on the same graph, opened on first use (GPU OOM last resort)."""
        if self.device == "cpu":
            return self.session
        with self._cpu_session_lock:
            if self._cpu_session is None:
                from bibr.utils.onnx_providers import create_session

                self._cpu_session, _device = create_session(
                    self._model_path,
                    device="cpu",
                    model_name=f"layout ({architecture_label(self.architecture)} ONNX, CPU)",
                    disable_cpu_arena=True,
                    allow_openvino=False,
                    allow_mlx=False,
                )
            return self._cpu_session

    def forward(
        self, pixel_values: np.ndarray, *, session=None, fixed_batch: int = 0
    ) -> tuple[np.ndarray, ...]:
        """Raw graph outputs, in :attr:`output_names` order."""
        session = self.session if session is None else session
        actual_b = int(pixel_values.shape[0])
        padded = False
        feed_pv = pixel_values
        if (
            fixed_batch > 1
            and 0 < actual_b < fixed_batch
            and self.device == "cuda"
            and session is self.session
        ):
            pad_n = fixed_batch - actual_b
            tail = np.repeat(feed_pv[-1:], pad_n, axis=0)
            feed_pv = np.ascontiguousarray(np.concatenate((feed_pv, tail), axis=0))
            padded = True
        outs = tuple(session.run(list(self.output_names), {self._input_name: feed_pv}))
        if padded:
            outs = tuple(
                arr[:actual_b] if arr.ndim > 0 and arr.shape[0] == fixed_batch else arr
                for arr in outs
            )
        return outs

    def run_on_cpu(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        """``run`` on a CPU session: for a page the GPU has no memory left for."""
        return self.run(images, session=self._session_on_cpu())

    def preprocess(
        self,
        images: list[Image.Image],
        *,
        allow_inner_parallel: bool = True,
    ) -> np.ndarray:
        """Convert PIL page images to ``(B, 3, H, W)`` float32 ``pixel_values``."""
        return preprocess_images(
            images,
            size=self.size,
            rescale_factor=self.rescale_factor,
            image_mean=self.image_mean,
            image_std=self.image_std,
            rescale_before_resize=self.rescale_before_resize,
            allow_inner_parallel=allow_inner_parallel,
        )

    def _decode_v4(
        self, outputs: Sequence[np.ndarray], orig_sizes: list[tuple[int, int]]
    ) -> list[dict[str, Any]]:
        id2label = self.manifest.get("id2label")
        logits, pred_boxes, relative_order, successor_order = outputs[:4]
        results = decode_detections_v4(
            logits,
            pred_boxes,
            relative_order,
            successor_order,
            orig_sizes,
            self.threshold,
            rescue_threshold=self.rescue_threshold,
            id2label=(
                {int(k): str(v) for k, v in id2label.items()} if id2label is not None else None
            ),
        )
        if len(outputs) > 4:
            for result, page_geometry in zip(results, outputs[4], strict=True):
                result["warp_params"] = page_geometry
        return results

    def run_preprocessed(
        self,
        pixel_values: np.ndarray,
        orig_sizes: list[tuple[int, int]],
        *,
        session=None,
        fixed_batch: int = 0,
    ) -> list[dict[str, Any]]:
        """Execute forward + decode on pre-resized ``pixel_values``."""
        outputs = self.forward(pixel_values, session=session, fixed_batch=fixed_batch)
        if self.architecture == PP_DOCLAYOUT_V4:
            return self._decode_v4(outputs, orig_sizes)
        return decode_detections(*outputs, orig_sizes, self.threshold)

    def run(
        self,
        images: list[Image.Image],
        *,
        session=None,
        allow_inner_parallel: bool = True,
        fixed_batch: int = 0,
    ) -> list[dict[str, Any]]:
        """Detect on PIL page images; one HF-shaped result dict per image."""
        if not images:
            return []
        orig_sizes = [(img.height, img.width) for img in images]
        if session is None and self.supports_gpu_preprocess:
            first_size = orig_sizes[0]
            if all(sz == first_size for sz in orig_sizes):
                arrays = [
                    np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
                    for img in images
                ]
                u8_batch = arrays[0][None, ...] if len(arrays) == 1 else np.stack(arrays, axis=0)
                outputs = self._forward_gpu_u8(u8_batch, fixed_batch=fixed_batch)
                if outputs is not None:
                    return self._decode_v4(outputs, orig_sizes)
        pixel_values = self.preprocess(images, allow_inner_parallel=allow_inner_parallel)
        return self.run_preprocessed(
            pixel_values, orig_sizes, session=session, fixed_batch=fixed_batch
        )

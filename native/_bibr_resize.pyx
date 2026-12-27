"""Two separable float32 bicubic passes followed by a uint8 lookup.

The Python caller supplies the same tap plans and normalization tables as
the NumPy implementation. Disable FP contraction in the build so each
product rounds individually, including on Apple Silicon.
"""

import cython
import numpy as np
from libc.math cimport rintf
from libc.stdint cimport int64_t, uint8_t

API_VERSION = 1


@cython.boundscheck(False)
@cython.wraparound(False)
def resize(const uint8_t[:, :, ::1] rgb,
           const int64_t[:, ::1] ix, const float[:, ::1] wx,
           const int64_t[:, ::1] iy, const float[:, ::1] wy,
           const float[:, ::1] lut, float[:, :, ::1] out):
    cdef Py_ssize_t h = rgb.shape[0], w = rgb.shape[1]
    cdef Py_ssize_t oh = iy.shape[0], ow = ix.shape[0]
    cdef Py_ssize_t y, x, c, tap
    cdef float value
    cdef int pixel = 0
    if (rgb.shape[2] != 3 or lut.shape[0] != 3 or lut.shape[1] != 256
            or out.shape[0] != 3 or out.shape[1] != oh or out.shape[2] != ow
            or ix.shape[1] != 4 or wx.shape[1] != 4 or wx.shape[0] != ow
            or iy.shape[1] != 4 or wy.shape[1] != 4 or wy.shape[0] != oh):
        raise ValueError("Invalid resize dimensions")
    for x in range(ow):
        for tap in range(4):
            if ix[x, tap] < 0 or ix[x, tap] >= w:
                raise ValueError("Invalid horizontal tap")
    for y in range(oh):
        for tap in range(4):
            if iy[y, tap] < 0 or iy[y, tap] >= h:
                raise ValueError("Invalid vertical tap")
            if not (iy[y, 0] <= iy[y, tap] <= iy[y, 0] + 3):
                raise ValueError("Nonconsecutive vertical taps")
    # At most four consecutive source rows contribute to each output row.
    # Their indices modulo four never collide (including clamped edges).
    # Retain them across rows and skip unused source rows when downsampling.
    cdef float[:, :, ::1] mid = np.empty((4, ow, 3), dtype=np.float32)
    cdef Py_ssize_t cached[4]
    cdef Py_ssize_t slots[4]
    cdef Py_ssize_t src, slot, k, channels
    cdef bint mono[4]
    with nogil:
        for slot in range(4):
            cached[slot] = -1
        for y in range(oh):
            for tap in range(4):
                src = iy[y, tap]
                slot = src & 3
                slots[tap] = slot
                if cached[slot] == src:
                    continue
                cached[slot] = src
                # Many text rows are grayscale, including rows on color pages.
                mono[slot] = True
                for x in range(w):
                    if rgb[src, x, 0] != rgb[src, x, 1] or rgb[src, x, 0] != rgb[src, x, 2]:
                        mono[slot] = False
                        break
                channels = 1 if mono[slot] else 3
                for x in range(ow):
                    for c in range(channels):
                        value = rgb[src, ix[x, 0], c] * wx[x, 0]
                        for k in range(1, 4):
                            value += rgb[src, ix[x, k], c] * wx[x, k]
                        mid[slot, x, c] = value
                    if channels == 1:
                        mid[slot, x, 1] = mid[slot, x, 0]
                        mid[slot, x, 2] = mid[slot, x, 0]
            # A color tap needs all three channels from its grayscale neighbors.
            channels = 1 if (
                mono[slots[0]] and mono[slots[1]] and mono[slots[2]] and mono[slots[3]]
            ) else 3
            for x in range(ow):
                for c in range(channels):
                    value = mid[slots[0], x, c] * wy[y, 0]
                    for tap in range(1, 4):
                        value += mid[slots[tap], x, c] * wy[y, tap]
                    # Guard NaN as well as overshoots before indexing.
                    pixel = 0 if not (value > 0) else (255 if value >= 255 else <int>rintf(value))
                    out[c, y, x] = lut[c, pixel]
                if channels == 1:
                    # Normalization may differ per channel even for gray pixels.
                    out[1, y, x] = lut[1, pixel]
                    out[2, y, x] = lut[2, pixel]

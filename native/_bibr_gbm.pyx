"""Bit-exact float64 gradient-boosted tree walker (nogil).

Walks ``bibr-gbm/1`` compact tree arrays in exact training order so raw
predictions and probabilities are bit-identical to scikit-learn's
``HistGradientBoostingClassifier`` while using ~15 MB RAM (vs ~275 MB for
ORT's ``TreeEnsemble`` + NumPy tables) and zero background compilation.
"""

import cython
import numpy as np
from libc.math cimport isnan

API_VERSION = 1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def raw_predict(
    const double[:, ::1] x,
    const int[::1] feature,
    const int[::1] children,
    const int[::1] roots,
    const double[::1] threshold,
    const unsigned char[::1] missing_left,
    const unsigned char[::1] is_leaf,
    const double[::1] value,
    const double[::1] baseline,
    int n_classes,
    int max_steps,
):
    cdef Py_ssize_t n_samples = x.shape[0]
    cdef Py_ssize_t n_features = x.shape[1]
    cdef Py_ssize_t n_trees = roots.shape[0]
    cdef Py_ssize_t n_nodes = is_leaf.shape[0]
    cdef Py_ssize_t row, t, c, node, step, feat
    cdef double val
    cdef int go_left

    if (
        n_classes <= 0
        or baseline.shape[0] != n_classes
        or feature.shape[0] != n_nodes
        or children.shape[0] != 2 * n_nodes
        or threshold.shape[0] != n_nodes
        or missing_left.shape[0] != n_nodes
        or value.shape[0] != n_nodes
    ):
        raise ValueError("Invalid GBM tree array dimensions")

    out_arr = np.empty((n_samples, n_classes), dtype=np.float64, order="F")
    cdef double[::1, :] out = out_arr
    cdef int walked_ok = 1

    with nogil:
        for c in range(n_classes):
            val = baseline[c]
            for row in range(n_samples):
                out[row, c] = val

        for row in range(n_samples):
            c = 0
            for t in range(n_trees):
                node = roots[t]
                if node < 0 or node >= n_nodes:
                    walked_ok = 0
                    break
                step = 0
                while not is_leaf[node]:
                    if step >= max_steps:
                        walked_ok = 0
                        break
                    feat = feature[node]
                    if feat < 0 or feat >= n_features:
                        walked_ok = 0
                        break
                    val = x[row, feat]
                    if isnan(val):
                        go_left = 1 if missing_left[node] else 0
                    else:
                        go_left = 1 if val <= threshold[node] else 0
                    node = children[(node << 1) + go_left]
                    if node < 0 or node >= n_nodes:
                        walked_ok = 0
                        break
                    step += 1
                if not walked_ok:
                    break
                out[row, c] += value[node]
                c += 1
                if c == n_classes:
                    c = 0
            if not walked_ok:
                break

    if not walked_ok:
        raise ValueError("a tree walk did not reach a leaf")
    return out_arr

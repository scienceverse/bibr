"""Pickle-free gradient-boosted tree bundles (``bibr-gbm/1``), read without scikit-learn.

The geometry reference segmenter and the front-role classifier are scikit-learn
``HistGradientBoostingClassifier`` models over ``DictVectorizer`` features. They
used to ship as joblib pickles, which only a gadget-restricted unpickler (now
``scripts/_safe_joblib.py``, for the converter) and scikit-learn could read. A
``bibr-gbm/1`` bundle holds the same model as data:

- ``<stem>.json``, the manifest: the format name, the vectorizer's feature
  names and separator, the class labels, the loss, the bundle's own metadata
  (``feature_keys``, ``model_kind``, ``roles``, ...) and the name and SHA-256 of
  the arrays file;
- ``<stem>.npz``, the trees: every tree's nodes concatenated (feature index,
  float64 threshold, missing-value direction, children, leaf flag, leaf value),
  each tree's first node and class, and the baseline. It is read with
  ``allow_pickle=False``.

:class:`DictFeatures` and :class:`TreeEnsemble` stand in for the vectorizer and
the model with the methods the callers use (``transform``, ``predict_proba``,
``classes_``) and reproduce scikit-learn's arithmetic step for step, so the
probabilities are the same floats: a row is vectorized as ``DictVectorizer``
does it (a string value one-hot, ``None`` missing, an absent key zero), a tree
is walked as ``_predictor.pyx`` walks it (missing values follow the node's
missing direction, otherwise ``x <= threshold`` goes left), the leaf values are
added to the baseline tree by tree in training order, and the logit or softmax
link is applied as ``sklearn._loss`` applies it. Categorical splits are not
supported; ``scripts/export_gbm_bundle.py`` refuses a model that has them.

:func:`load_gbm_bundle` resolves a model setting to the ``bibr-gbm/1``
manifest of a Hub repo (at the pinned revision) or a local path. A joblib
pickle is refused with how to convert it: bibr reads no pickles at run time,
and needs neither scikit-learn nor joblib.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from bibr.utils.native import load as _load_native

_native_gbm_mod = _load_native("_bibr_gbm", api=1)
_native_raw_predict = _native_gbm_mod.raw_predict if _native_gbm_mod is not None else None

logger = logging.getLogger(__name__)
_ORT_TREE_MIN_TREES = 500


class _WalkTables(NamedTuple):
    threshold: npt.NDArray[np.float64]
    missing_left: npt.NDArray[np.bool_]
    is_leaf: npt.NDArray[np.bool_]
    value: npt.NDArray[np.float64]
    tree_class: npt.NDArray[np.int64]


FORMAT = "bibr-gbm/1"
_ARRAYS_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.npz")
_NODE_ARRAYS = (
    "feature_idx",
    "threshold",
    "missing_go_to_left",
    "left",
    "right",
    "is_leaf",
    "value",
)


class GbmBundleError(ValueError):
    """A ``bibr-gbm/1`` bundle that cannot be read or is inconsistent."""


class DictFeatures:
    """``DictVectorizer.transform`` for a fitted, dense float64 vectorizer."""

    def __init__(self, feature_names: Sequence[str], separator: str = "=") -> None:
        self.feature_names_ = [str(n) for n in feature_names]
        self.vocabulary_ = {name: i for i, name in enumerate(self.feature_names_)}
        if len(self.vocabulary_) != len(self.feature_names_):
            raise GbmBundleError("vectorizer feature names repeat")
        self.separator = str(separator)

    def transform(self, rows: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> np.ndarray:
        rows = [rows] if isinstance(rows, Mapping) else list(rows)
        if not rows:
            raise ValueError("Sample sequence X is empty.")
        vocab = self.vocabulary_
        sep = self.separator
        out = np.zeros((len(rows), len(self.feature_names_)), dtype=np.float64)
        for i, row in enumerate(rows):
            for f, v in row.items():
                # The value rules of DictVectorizer._transform; a duplicate entry
                # adds up, as the sparse matrix it builds does on densifying.
                if isinstance(v, str):
                    j = vocab.get(f"{f}{sep}{v}")
                    if j is not None:
                        out[i, j] += np.float64(1)
                elif isinstance(v, (int, float, np.number)) or v is None:
                    j = vocab.get(f)
                    if j is not None:
                        out[i, j] += np.float64(cast(Any, v))  # None is NaN, a missing value
                elif not isinstance(v, Mapping) and isinstance(v, Iterable):
                    for vv in v:
                        if not isinstance(vv, str):
                            raise TypeError(
                                f"Unsupported type {type(vv)} in iterable value. "
                                "Only iterables of string are supported."
                            )
                        j = vocab.get(f"{f}{sep}{vv}")
                        if j is not None:
                            out[i, j] += np.float64(1)
                else:
                    raise TypeError(
                        f"Unsupported value Type {type(v)} for {f}: {v}.\n"
                        f"{type(v)} objects are not supported."
                    )
        return out


class TreeEnsemble:
    """``HistGradientBoostingClassifier.predict_proba`` over numeric splits."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        classes: Sequence[int],
        loss: str,
        n_features: int,
        cache_key: str | None = None,
    ) -> None:
        self.classes_ = np.asarray(classes, dtype=np.int64)
        if self.classes_.ndim != 1:
            raise GbmBundleError("classes must be one-dimensional")
        self.n_features_in_ = int(n_features)
        self.loss = str(loss)
        baseline = np.asarray(arrays["baseline"], dtype=np.float64).ravel()
        k = baseline.shape[0]
        if self.loss == "binomial":
            if k != 1 or len(self.classes_) != 2:
                raise GbmBundleError("a binomial bundle has one baseline and two classes")
        elif self.loss == "multinomial":
            if k != len(self.classes_) or k < 3:
                raise GbmBundleError("a multinomial bundle has one baseline per class")
        else:
            raise GbmBundleError(f"unknown loss {self.loss!r}")
        self._baseline = baseline
        self._k = k

        feature = np.asarray(arrays["feature_idx"], dtype=np.int64)
        threshold = np.asarray(arrays["threshold"], dtype=np.float64)
        missing_left = np.asarray(arrays["missing_go_to_left"]).astype(bool)
        left = np.asarray(arrays["left"], dtype=np.int64)
        right = np.asarray(arrays["right"], dtype=np.int64)
        is_leaf = np.asarray(arrays["is_leaf"]).astype(bool)
        value = np.asarray(arrays["value"], dtype=np.float64)
        offsets = np.asarray(arrays["tree_offsets"], dtype=np.int64)
        tree_class = np.asarray(arrays["tree_class"], dtype=np.int64)
        if feature.ndim != 1 or tree_class.ndim != 1:
            raise GbmBundleError("feature_idx and tree_class must be one-dimensional")
        n_nodes = feature.shape[0]
        if any(
            a.shape != (n_nodes,) for a in (threshold, missing_left, left, right, is_leaf, value)
        ):
            raise GbmBundleError("node arrays differ in length")
        n_trees = tree_class.shape[0]
        if offsets.shape != (n_trees + 1,) or offsets[0] != 0 or offsets[-1] != n_nodes:
            raise GbmBundleError("tree offsets do not cover the node arrays")
        sizes = np.diff(offsets)
        if n_trees == 0 or np.any(sizes < 1):
            raise GbmBundleError("a tree has no nodes")
        if n_trees % k or np.any(tree_class != np.arange(n_trees) % k):
            raise GbmBundleError("trees are not in iteration order, one per class")
        # Children are local to their tree; make them global, and require every
        # child to come after its parent so a walk always ends.
        owner = np.repeat(np.arange(n_trees), sizes)
        local = np.arange(n_nodes) - offsets[owner]
        split = ~is_leaf
        size_of = sizes[owner]
        for child in (left, right):
            bad = split & ((child <= local) | (child >= size_of))
            if np.any(bad):
                raise GbmBundleError("a split node's child is outside its tree or before it")
        if np.any(split & ((feature < 0) | (feature >= self.n_features_in_))):
            raise GbmBundleError("a split names a feature the vectorizer does not have")
        base = offsets[owner]
        feat_full = np.where(split, feature, 0)
        # children[2 * node + went_left]: the right child, then the left one.
        children_full = np.stack(
            [np.where(split, right + base, 0), np.where(split, left + base, 0)], axis=1
        ).ravel()
        roots_i64 = offsets[:-1]
        self._n_trees = int(n_trees)
        self._max_steps = int(sizes.max())
        # Pre-build branchless self-looping leaf tables once (in int32 when all
        # indices fit, avoiding 3x int64/int32 array duplication).
        leaf_ids = np.flatnonzero(is_leaf)
        feat_full[leaf_ids] = 0
        children_full[leaf_ids << 1] = leaf_ids
        children_full[(leaf_ids << 1) + 1] = leaf_ids
        self._walk_tables: _WalkTables | None = _WalkTables(
            threshold=threshold,
            missing_left=missing_left,
            is_leaf=is_leaf,
            value=value,
            tree_class=tree_class,
        )
        if n_nodes < (1 << 30) and n_features < (1 << 30):
            walk32 = (
                feat_full.astype(np.int32),
                children_full.astype(np.int32),
                roots_i64.astype(np.int32),
            )
            self._walk_i32: tuple[np.ndarray, np.ndarray, np.ndarray] | None = walk32
            self._walk_i64: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            # Zero-copy reference to the compact topology so tests or huge-batch
            # fallbacks that bypass _walk_i32 can promote to int64 on demand.
            self._walk_src: tuple[np.ndarray, np.ndarray, np.ndarray] | None = walk32
        else:
            walk64 = (feat_full, children_full, roots_i64)
            self._walk_i32 = None
            self._walk_i64 = walk64
            self._walk_src = walk64
        # Optional ORT C++ ai.onnx.ml::TreeEnsemble (opset 5, exact float64)
        # accelerator. Opt-in via BIBR_GBM_ORT=1 when _bibr_gbm is absent: ORT's
        # TreeEnsemble costs ~195 MB Anon + ~3.6s load on 11k-tree bundles,
        # whereas compacted NumPy runs 20-40 rows in ~50-110 ms at ~20 MB RAM
        # (and _bibr_gbm runs in ~2-4 ms at ~15 MB RAM, bit-exact).
        self._ort_session: Any = None
        self._ort_bias: npt.NDArray[np.float64] | None = None
        self._ort_all_const: bool = False
        self._ort_ready = threading.Event()
        if (
            _native_raw_predict is None
            and self._n_trees >= _ORT_TREE_MIN_TREES
            and os.environ.get("BIBR_GBM_ORT", "0").strip().lower() in {"1", "true", "yes", "on"}
        ):
            t = threading.Thread(
                target=self._init_ort_tree_session,
                args=(cache_key,),
                daemon=True,
                name="bibr-gbm-ort-init",
            )
            t.start()
        else:
            self._ort_ready.set()

    def _build_ort_tree_bytes(self) -> tuple[bytes | None, np.ndarray]:
        """Serialize this ensemble as an ``ai.onnx.ml`` opset-5 ``TreeEnsemble`` (double)."""
        from bibr.utils.onnx_graph_opt import (
            _enc_attr_int,
            _enc_attr_ints,
            _enc_attr_tensor,
            _enc_ld,
            _enc_str,
            _enc_tag,
            _enc_varint,
            _make_tensor_value_info,
        )

        wt = self._walk_tables
        src = self._walk_src
        assert wt is not None and src is not None
        feature_arr, children_arr, roots_arr = src
        is_leaf = wt.is_leaf
        n_nodes = len(is_leaf)
        n_trees = self._n_trees
        roots = roots_arr.astype(np.int64, copy=False)
        root_is_leaf = is_leaf[roots]
        bias = self._baseline.astype(np.float64, copy=True)
        if bool(root_is_leaf.any()):
            for t_idx in np.flatnonzero(root_is_leaf):
                bias[int(wt.tree_class[t_idx])] += float(wt.value[int(roots[t_idx])])
        active_trees = np.flatnonzero(~root_is_leaf)
        if active_trees.size == 0:
            return None, bias

        internal_orig = np.flatnonzero(~is_leaf)
        leaf_orig = np.flatnonzero(is_leaf)
        orig_to_local = np.empty(n_nodes, dtype=np.int64)
        orig_to_local[internal_orig] = np.arange(len(internal_orig), dtype=np.int64)
        orig_to_local[leaf_orig] = np.arange(len(leaf_orig), dtype=np.int64)

        left_child = children_arr[(internal_orig << 1) + 1].astype(np.int64, copy=False)
        right_child = children_arr[internal_orig << 1].astype(np.int64, copy=False)
        offsets = np.append(roots, n_nodes)
        owner = np.repeat(np.arange(n_trees, dtype=np.int64), np.diff(offsets))

        attrs = [
            _enc_attr_int("aggregate_function", 1),  # SUM
            _enc_attr_int("n_targets", self._k),
            _enc_attr_int("post_transform", 0),  # NONE
            _enc_attr_ints("tree_roots", orig_to_local[roots[active_trees]].tolist()),
            _enc_attr_ints(
                "nodes_featureids", feature_arr[internal_orig].astype(np.int64, copy=False).tolist()
            ),
            _enc_attr_tensor("nodes_splits", wt.threshold[internal_orig].astype(np.float64)),
            _enc_attr_tensor("nodes_modes", np.zeros(len(internal_orig), dtype=np.uint8)),
            _enc_attr_ints("nodes_truenodeids", orig_to_local[left_child].tolist()),
            _enc_attr_ints("nodes_trueleafs", is_leaf[left_child].astype(np.int64).tolist()),
            _enc_attr_ints("nodes_falsenodeids", orig_to_local[right_child].tolist()),
            _enc_attr_ints("nodes_falseleafs", is_leaf[right_child].astype(np.int64).tolist()),
            _enc_attr_ints(
                "nodes_missing_value_tracks_true",
                wt.missing_left[internal_orig].astype(np.int64).tolist(),
            ),
            _enc_attr_ints("leaf_targetids", wt.tree_class[owner[leaf_orig]].tolist()),
            _enc_attr_tensor("leaf_weights", wt.value[leaf_orig].astype(np.float64)),
        ]
        node_bytes = b"".join(
            [
                _enc_str(1, "X"),
                _enc_str(2, "Y"),
                _enc_str(3, "te"),
                _enc_str(4, "TreeEnsemble"),
                *[_enc_ld(5, a) for a in attrs],
                _enc_str(7, "ai.onnx.ml"),
            ]
        )
        graph = b"".join(
            [
                _enc_ld(1, node_bytes),
                _enc_str(2, "gbm"),
                _enc_ld(11, _make_tensor_value_info("X", 11, ["N", self.n_features_in_]).raw_bytes),
                _enc_ld(12, _make_tensor_value_info("Y", 11, ["N", self._k]).raw_bytes),
            ]
        )
        opset_ml = _enc_str(1, "ai.onnx.ml") + _enc_tag(2, 0) + _enc_varint(5)
        opset_main = _enc_str(1, "") + _enc_tag(2, 0) + _enc_varint(18)
        model_bytes = (
            _enc_tag(1, 0)
            + _enc_varint(10)
            + _enc_ld(7, graph)
            + _enc_ld(8, opset_ml)
            + _enc_ld(8, opset_main)
        )
        return model_bytes, bias

    def _release_numpy_walk_tables(self) -> None:
        """Drop NumPy tree tables after ORT takes over (reclaims ~20-50 MB on large bundles)."""
        self._walk_tables = None
        self._walk_i32 = None
        self._walk_i64 = None
        self._walk_src = None

    def _init_ort_tree_session(self, cache_key: str | None) -> None:
        try:
            from bibr.utils.onnx_graph_opt import _atomic_write, _opt_cache_dir
            from bibr.utils.onnx_providers import available_cpu_count, import_onnxruntime

            ort = import_onnxruntime()

            wt = self._walk_tables
            src = self._walk_src
            if wt is None or src is None:
                return
            roots = src[2]
            bias = self._baseline.astype(np.float64, copy=True)
            root_is_leaf = wt.is_leaf[roots]
            if bool(root_is_leaf.any()):
                for t_idx in np.flatnonzero(root_is_leaf):
                    bias[int(wt.tree_class[t_idx])] += float(wt.value[int(roots[t_idx])])
            if bool(root_is_leaf.all()):
                self._ort_bias = bias
                self._ort_all_const = True
                self._release_numpy_walk_tables()
                return

            cache_path: Path | None = None
            if cache_key:
                cache_path = _opt_cache_dir() / f"gbm_te5_{cache_key[:24]}.onnx"

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            opts.enable_cpu_mem_arena = False
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(4, available_cpu_count())
            with contextlib.suppress(Exception):
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

            if cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
                with contextlib.suppress(Exception):
                    sess = ort.InferenceSession(
                        str(cache_path), sess_options=opts, providers=["CPUExecutionProvider"]
                    )
                    self._ort_bias = bias
                    self._ort_session = sess
                    self._release_numpy_walk_tables()
                    return

            model_bytes, bias = self._build_ort_tree_bytes()
            if model_bytes is None:
                self._ort_bias = bias
                self._ort_all_const = True
                self._release_numpy_walk_tables()
                return
            if cache_path is not None:
                try:
                    _atomic_write(cache_path, model_bytes)
                    sess = ort.InferenceSession(
                        str(cache_path), sess_options=opts, providers=["CPUExecutionProvider"]
                    )
                except Exception:  # noqa: BLE001 — fallback to in-memory bytes
                    sess = ort.InferenceSession(
                        model_bytes, sess_options=opts, providers=["CPUExecutionProvider"]
                    )
            else:
                sess = ort.InferenceSession(
                    model_bytes, sess_options=opts, providers=["CPUExecutionProvider"]
                )
            self._ort_bias = bias
            self._ort_session = sess
            self._release_numpy_walk_tables()
        except Exception as exc:  # noqa: BLE001 — fail closed to NumPy
            logger.debug("ORT TreeEnsemble acceleration unavailable (%s); using NumPy", exc)
        finally:
            self._ort_ready.set()

    @property
    def n_trees(self) -> int:
        return self._n_trees

    def _get_walk_arrays(
        self, chunk_rows: int, n_features: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        walk32 = self._walk_i32
        if walk32 is not None and (chunk_rows * n_features) < (1 << 30):
            return walk32
        walk64 = self._walk_i64
        if walk64 is not None:
            return walk64
        src = self._walk_src
        assert src is not None
        return (
            src[0].astype(np.int64, copy=False),
            src[1].astype(np.int64, copy=False),
            src[2].astype(np.int64, copy=False),
        )

    def _leaf_values(self, x: np.ndarray, *, walk_tables: _WalkTables | None = None) -> np.ndarray:
        """``(n_samples, n_trees)`` leaf value each sample reaches in each tree."""
        n, n_features = x.shape
        n_trees = self._n_trees
        if n == 0:
            return np.empty((0, n_trees), dtype=np.float64)
        wt = walk_tables if walk_tables is not None else self._walk_tables
        assert wt is not None
        x_contig = np.ascontiguousarray(x)
        has_nan = bool(np.isnan(x_contig).any())
        threshold = wt.threshold
        missing_left = wt.missing_left
        is_leaf = wt.is_leaf
        value = wt.value
        max_steps = self._max_steps

        # Chunk rows so per-step arrays stay cache-friendly while amortizing
        # Python loop overhead, and compact active walks once leaves finish.
        chunk_rows = max(1, min(n, 131072 // max(1, n_trees)))
        feature, children, roots = self._get_walk_arrays(chunk_rows, n_features)
        children_2d = children.reshape(-1, 2)

        out = np.empty((n, n_trees), dtype=np.float64)
        for lo in range(0, n, chunk_rows):
            hi = min(lo + chunk_rows, n)
            m = hi - lo
            flat_x = x_contig[lo:hi].ravel()
            cur = np.broadcast_to(roots, (m, n_trees)).ravel().copy()
            row_start = np.repeat(np.arange(m, dtype=roots.dtype) * n_features, n_trees)
            active_pos: np.ndarray | None = None
            active_cur = cur
            active_rs = row_start
            for step in range(max_steps):
                if step == 0 or step >= 4:
                    not_leaf = ~is_leaf[active_cur]
                    if not not_leaf.any():
                        break
                    if not not_leaf.all() and int(not_leaf.sum()) * 10 <= len(active_cur) * 7:
                        active_pos = (
                            np.flatnonzero(not_leaf) if active_pos is None else active_pos[not_leaf]
                        )
                        active_cur = active_cur[not_leaf]
                        active_rs = active_rs[not_leaf]
                data = flat_x[active_rs + feature[active_cur]]
                go_left = data <= threshold[active_cur]
                if has_nan:
                    # NaN <= threshold is False; the node's missing direction decides.
                    missing = np.isnan(data)
                    if missing.any():
                        go_left[missing] = missing_left[active_cur[missing]]
                active_cur = children_2d[active_cur, go_left.view(np.int8)]
                if active_pos is not None:
                    cur[active_pos] = active_cur
                else:
                    cur = active_cur
            if not is_leaf[cur].all():
                raise GbmBundleError("a tree walk did not reach a leaf")
            out[lo:hi] = value[cur].reshape(m, n_trees)
        return out

    def raw_predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {x.shape[-1] if x.ndim else 0} features, but the model "
                f"expects {self.n_features_in_}"
            )
        if x.shape[0] == 0:
            raw = np.zeros((0, self._k), dtype=np.float64, order="F")
            raw += self._baseline
            return raw
        if self._ort_all_const and self._ort_bias is not None:
            return np.broadcast_to(self._ort_bias, (x.shape[0], self._k)).copy()
        ort_sess = self._ort_session
        if ort_sess is not None and self._ort_bias is not None:
            out = ort_sess.run(None, {"X": np.ascontiguousarray(x, dtype=np.float64)})[0]
            return np.asarray(out, dtype=np.float64) + self._ort_bias
        wt = self._walk_tables
        if wt is None:
            # ORT finished and released NumPy tables concurrently with our check.
            if self._ort_all_const and self._ort_bias is not None:
                return np.broadcast_to(self._ort_bias, (x.shape[0], self._k)).copy()
            ort_sess = self._ort_session
            assert ort_sess is not None and self._ort_bias is not None
            out = ort_sess.run(None, {"X": np.ascontiguousarray(x, dtype=np.float64)})[0]
            return np.asarray(out, dtype=np.float64) + self._ort_bias
        walk32 = self._walk_i32
        if _native_raw_predict is not None and walk32 is not None:
            return cast(
                np.ndarray,
                _native_raw_predict(
                    np.ascontiguousarray(x, dtype=np.float64),
                    walk32[0],
                    walk32[1],
                    walk32[2],
                    wt.threshold,
                    wt.missing_left.view(np.uint8),
                    wt.is_leaf.view(np.uint8),
                    wt.value,
                    self._baseline,
                    self._k,
                    self._max_steps,
                ),
            )
        # The layout and order of HistGradientBoosting._raw_predict: a
        # Fortran-ordered array holding the baseline, each tree's leaf values
        # added in training order. Trees are validated to cycle 0..k-1 per
        # iteration, so summing iteration blocks preserves exact addition order
        # with k× fewer Python iterations.
        raw = np.zeros((x.shape[0], self._k), dtype=np.float64, order="F")
        raw += self._baseline
        leaves = self._leaf_values(x, walk_tables=wt)
        n_iters = self._n_trees // self._k
        leaves_3d = leaves.reshape(x.shape[0], n_iters, self._k)
        for it in range(n_iters):
            raw += leaves_3d[:, it, :]
        return raw

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raw = self.raw_predict(x)
        if self.loss == "binomial":
            # HalfBinomialLoss.predict_proba: expit(raw), then 1 - p for class 0.
            # scipy's expit is 1 / (1 + exp(-x)) with the C library's exp, which
            # math.exp calls too; numpy's vectorised exp can differ from it by an
            # ulp (on AVX-512 machines), so it is not used here.
            r = raw[:, 0]
            proba = np.empty((r.shape[0], 2), dtype=np.float64)
            proba[:, 1] = [_expit(float(v)) for v in r]
            proba[:, 0] = 1 - proba[:, 1]
            return proba
        # HalfMultinomialLoss.predict_proba: sklearn.utils.extmath.softmax.
        out = np.array(raw, copy=True)
        max_prob = np.reshape(np.max(out, axis=1), (-1, 1))
        out -= max_prob
        np.exp(out, out=out)
        sum_prob = np.reshape(np.sum(out, axis=1), (-1, 1))
        out /= sum_prob
        return out


def _expit(v: float) -> float:
    """scipy.special.expit for one double, through the C library's exp (math.exp)."""
    try:
        return 1.0 / (1.0 + math.exp(-v))
    except OverflowError:  # exp(-v) is inf in C: expit is 0
        return 0.0


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: str | Path) -> dict[str, Any]:
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GbmBundleError(f"GBM bundle manifest {path} is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise GbmBundleError(f"{path} is not a {FORMAT} manifest")
    arrays = manifest.get("arrays")
    if not isinstance(arrays, dict) or not _ARRAYS_NAME.fullmatch(str(arrays.get("file", ""))):
        raise GbmBundleError(f"{path}: 'arrays.file' must name an .npz file beside it")
    return manifest


def bundle_from_files(manifest_path: str | Path, arrays_path: str | Path) -> dict[str, Any]:
    """The bundle a manifest and its arrays file hold, shaped like the joblib bundle.

    The keys are the manifest's ``bundle`` metadata plus ``model`` (a
    :class:`TreeEnsemble`) and ``vectorizer`` (a :class:`DictFeatures`).
    """
    manifest = read_manifest(manifest_path)
    expected = str(manifest["arrays"].get("sha256", ""))
    actual = sha256_file(arrays_path)
    if actual != expected:
        raise GbmBundleError(
            f"{arrays_path} does not match its manifest (sha256 {actual[:12]}, "
            f"manifest {expected[:12] or 'none'})"
        )
    try:
        with np.load(arrays_path, allow_pickle=False) as npz:
            arrays = {name: npz[name] for name in npz.files}
    except (OSError, ValueError) as exc:
        raise GbmBundleError(f"{arrays_path} is unreadable: {exc}") from exc
    missing = [
        n for n in (*_NODE_ARRAYS, "tree_offsets", "tree_class", "baseline") if n not in arrays
    ]
    if missing:
        raise GbmBundleError(f"{arrays_path} lacks {', '.join(missing)}")
    vec = manifest.get("vectorizer") or {}
    vectorizer = DictFeatures(vec.get("feature_names") or [], vec.get("separator", "="))
    model = TreeEnsemble(
        arrays,
        classes=manifest.get("classes") or [],
        loss=str(manifest.get("loss", "")),
        n_features=len(vectorizer.feature_names_),
        cache_key=actual,
    )
    meta = manifest.get("bundle")
    if not isinstance(meta, dict):
        raise GbmBundleError(f"{manifest_path}: 'bundle' metadata missing")
    return {**meta, "model": model, "vectorizer": vectorizer}


def _from_hub_manifest(
    repo_id: str, manifest_file: str, revision: str | None
) -> tuple[str, dict[str, Any]]:
    from bibr.ner.checkpoint import resolve_checkpoint

    manifest_path = resolve_checkpoint(f"{repo_id}:{manifest_file}", revision=revision)
    arrays_file = read_manifest(manifest_path)["arrays"]["file"]
    arrays_path = resolve_checkpoint(f"{repo_id}:{arrays_file}", revision=revision)
    return manifest_path, bundle_from_files(manifest_path, arrays_path)


def _from_local_manifest(manifest_path: Path) -> tuple[str, dict[str, Any]]:
    arrays_path = manifest_path.with_name(read_manifest(manifest_path)["arrays"]["file"])
    return str(manifest_path), bundle_from_files(manifest_path, arrays_path)


def _not_a_manifest(spec: str) -> GbmBundleError:
    return GbmBundleError(
        f"{spec!r} is not a {FORMAT} manifest. bibr reads its gradient-boosted models "
        "only in that form, without pickles: convert a .joblib bundle with "
        "scripts/export_gbm_bundle.py (it needs scikit-learn and joblib, from the dev group)."
    )


def load_gbm_bundle(
    model_spec: str, revision: str | None, *, stem: str
) -> tuple[str, dict[str, Any]]:
    """``(path, bundle)`` for a GBM model setting; ``stem`` is the bundle's file stem.

    - A Hub repo id (``org/name``) reads ``<stem>.json`` and its arrays at
      ``revision``.
    - ``org/name:file.json`` reads that manifest.
    - A local directory reads ``<stem>.json`` in it.
    - A local ``.json`` file is the manifest.

    Anything else (a ``.joblib`` pickle, say) is refused with how to convert it.
    The path returned is the manifest read.
    """
    from bibr.utils.ml_runtime import is_hub_repo_id

    spec = str(model_spec)
    if ":" in spec:
        repo_id, _, filename = spec.partition(":")
        if is_hub_repo_id(repo_id, filename=filename, warn=False):
            if not filename.endswith(".json"):
                raise _not_a_manifest(spec)
            return _from_hub_manifest(repo_id, filename, revision)
    elif is_hub_repo_id(spec, warn=False):
        return _from_hub_manifest(spec, f"{stem}.json", revision)
    local = Path(spec).expanduser()
    if local.is_dir():
        local = local / f"{stem}.json"
    if local.suffix != ".json":
        raise _not_a_manifest(spec)
    if not local.is_file():
        raise ValueError(f"GBM bundle manifest {str(local)!r} is not a file")
    return _from_local_manifest(local)


__all__ = [
    "FORMAT",
    "DictFeatures",
    "GbmBundleError",
    "TreeEnsemble",
    "bundle_from_files",
    "load_gbm_bundle",
    "read_manifest",
    "sha256_file",
]

"""Optional OpenVINO CPU backend for bibr's ONNX models.

When ``openvino`` (and optionally ``nncf``) is installed (``pip install
'bibr[openvino]'``), CPU-bound ONNX models can run through OpenVINO's oneDNN /
KleidiAI CPU plugin instead of ONNX Runtime CPU:

- **Float transformer / SaT models** (``section_classifier``,
  ``paper_classifier``, ``ner_parser``, ``front_tagger``,
  ``ref_text_segmenter``, ``wtpsplit-sat``): one-time zero-calibration
  per-channel symmetric INT8 weight compression (``nncf.compress_weights``
  with ``INT8_SYM``), cached on disk as OpenVINO IR + weightless compiled blob.
  Activations stay FP32 (unlike ORT dynamic INT8), delivering 1.8x-2.74x
  speedups, ~50% lower RAM, ~200 ms warm load, and 99.5%-100.0% parity.
- **PP-DocLayoutV4 layout detector**: can use a static single-page graph
  with bounded CPU streams. The existing dynamic backend also accepts a
  pre-quantized hybrid INT8 IR when ``model_ov_int8.xml`` sits beside
  ``model.onnx`` or ``BIBR_LAYOUT_OV_INT8_IR`` points to one. Even float32
  detections near a threshold can differ between runtimes.
- **Already ORT-quantized models** (``statement_tagger-v2`` containing
  ``DynamicQuantizeLinear`` / ``MatMulInteger``): stay on ONNX Runtime, where
  native ORT INT8 kernels are ~2x faster and exact.

Controlled by environment variables:

- ``BIBR_ONNX_BACKEND``: ``"ort"`` (default CPU backend),
  ``"auto"`` (opt-in — use OpenVINO on CPU when installed and profitable for
  the architecture), or ``"openvino"`` (require OpenVINO on CPU).
- ``BIBR_OPENVINO_INT8``: ``"0"`` (default) or ``"1"``/``"true"`` (opt-in zero-calibration NNCF
  ``WC-INT8_SYM`` on float transformer/SaT models for ~2x CPU speedup & ~50%
  lower model RAM).
- ``BIBR_OPENVINO_CACHE_DIR``: cache root for compressed IRs and compiled blobs
  (default ``$XDG_CACHE_HOME/bibr/ov_cache`` or ``~/.cache/bibr/ov_cache``).
- ``BIBR_LAYOUT_OV_INT8_IR``: optional path to a pre-quantized PP-DocLayoutV4
  OpenVINO hybrid INT8 ``.xml`` IR file.
- ``BIBR_OPENVINO_LAYOUT``: explicitly compile the original layout graph for
  single pages in ``fp32`` or experimental ``bf16``. Leaves NLP routing alone.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import logging
import os
import platform
import queue
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bibr.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

_MIN_AUTO_OV_BYTES = 1_048_576  # Skip tiny synthetic test graphs (< 1 MB) in auto mode.
_ORT_QUANT_MARKERS = (b"DynamicQuantizeLinear", b"MatMulInteger", b"QLinearMatMul", b"QLinearConv")
_OV_CORE_LOCK = threading.Lock()
_OV_CORE: Any = None
_QUANT_SCAN_CACHE: dict[tuple[str, int, int], bool] = {}
_QUANT_SCAN_LOCK = threading.Lock()


def openvino_backend_mode() -> str:
    """Return normalized ``BIBR_ONNX_BACKEND`` setting: ``"ort"``, ``"auto"``, or ``"openvino"``.

    Defaults to ``"ort"`` so merely having ``openvino`` installed never
    silently inflates FP32 peak RAM on x86_64 or alters outputs; opt in with
    ``BIBR_ONNX_BACKEND=auto`` (FP32 exact on Apple Silicon, or pair with
    ``BIBR_OPENVINO_INT8=1`` for ~1.6-2x faster CPU inference & ~1-2 GB lower RAM).
    """
    raw = os.environ.get("BIBR_ONNX_BACKEND", "ort").strip().lower()
    if raw in {"auto"}:
        return "auto"
    if raw in {"openvino", "ov", "force"}:
        return "openvino"
    return "ort"


def openvino_int8_enabled() -> bool:
    """Whether opt-in zero-calibration NNCF ``WC-INT8_SYM`` compression is enabled (default False).

    Defaults to False so installing ``bibr[openvino]`` stays FP32-exact with ORT
    until an INT8 configuration is explicitly opted into via ``BIBR_OPENVINO_INT8=1``.
    """
    raw = os.environ.get("BIBR_OPENVINO_INT8", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def openvino_available() -> bool:
    """Cheap check (no heavy import) that the ``openvino`` package is installed."""
    return importlib.util.find_spec("openvino") is not None


def openvino_layout_precision(model_name: str) -> str | None:
    """Explicit, layout-only override for CPU jobs, independent of the NLP backend."""
    if not _is_layout_model(model_name):
        return None
    raw = os.environ.get("BIBR_OPENVINO_LAYOUT", "").strip().lower()
    if raw in {"", "0", "off", "false"}:
        return None
    if raw not in {"fp32", "bf16"}:
        raise ConfigurationError("BIBR_OPENVINO_LAYOUT must be fp32, bf16 or off")
    return "f32" if raw == "fp32" else raw


def nncf_available() -> bool:
    """Cheap check (no heavy import) that the ``nncf`` package is installed."""
    return importlib.util.find_spec("nncf") is not None


def _ov_cache_root() -> Path:
    override = os.environ.get("BIBR_OPENVINO_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "bibr" / "ov_cache"


def _get_ov_core():
    global _OV_CORE
    with _OV_CORE_LOCK:
        if _OV_CORE is None:
            import openvino as ov

            _OV_CORE = ov.Core()
        return _OV_CORE


def is_ort_quantized_onnx(model_path: Path) -> bool:
    """True when ``model_path`` contains ORT dynamic/integer quantization ops.

    ORT's ``DynamicQuantizeLinear`` / ``MatMulInteger`` graphs (such as
    ``statement_tagger-v2``) execute ~2x faster and more accurately on ORT CPU
    than through OpenVINO's ONNX frontend, so we detect them cheaply (~3 ms,
    stdlib-only) and keep them on ORT.
    """
    try:
        resolved = model_path.resolve()
        st = resolved.stat()
    except OSError:
        return False
    key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _QUANT_SCAN_LOCK:
        cached = _QUANT_SCAN_CACHE.get(key)
        if cached is not None:
            return cached

    found = False
    chunk_size = 4 * 1024 * 1024
    overlap = 64
    try:
        with open(resolved, "rb") as fh:
            tail = b""
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                buf = tail + chunk
                if any(marker in buf for marker in _ORT_QUANT_MARKERS):
                    found = True
                    break
                tail = buf[-overlap:]
    except OSError:
        found = False

    with _QUANT_SCAN_LOCK:
        _QUANT_SCAN_CACHE[key] = found
    return found


@dataclass(frozen=True)
class _ModelProfile:
    """Explicit per-model OpenVINO runtime profile (replaces substring routing)."""

    kind: str
    dp: bool
    max_streams: int
    force_f32: bool
    allow_int8_ir: bool = False
    allow_weight_compress: bool = True


_PROFILES: dict[str, _ModelProfile] = {
    # Pin FP32 precision for layout too: on ARM64 OpenVINO defaults to FP16,
    # which drops IoU@0.97 to 44.9% and breaks reading order on 25% of pages,
    # while explicit f32 hits 100% IoU@0.97 and 8/8 exact reading order at 1.44x
    # faster than ORT. On x86_64, OpenVINO FP32 layout is slower than ORT FP32
    # (472 vs 305 ms/p), so auto mode routes x86 layout to OpenVINO only when a
    # prebuilt hybrid INT8 IR is provided.
    "layout": _ModelProfile(
        kind="layout",
        dp=True,
        max_streams=3,
        force_f32=True,
        allow_int8_ir=True,
        allow_weight_compress=False,
    ),
    # AE3-TL table structure detector (D-FINE / HGNetV2): keep strictly FP32
    # (never NNCF weight-compressed) and single-stream until multi-stream
    # cold-start parity is measured on ARM64.
    "table_tsr": _ModelProfile(
        kind="table_tsr",
        dp=False,
        max_streams=1,
        force_f32=True,
        allow_int8_ir=False,
        allow_weight_compress=False,
    ),
    # Keep FP16 wtpsplit-sat on LATENCY (OpenVINO 2026.5 corrupts FP16 + WC8 + THROUGHPUT).
    "sat": _ModelProfile(kind="sat", dp=False, max_streams=1, force_f32=False),
    # Reference text segmenter runs sequential window batches; 1 LATENCY stream avoids
    # idling a second stream. Pin FP32 activation precision across all arches (protects
    # ARM64 FP16 and x86 AVX512-BF16/AMX from mmBERT activation overflow).
    "text_segmenter": _ModelProfile(kind="text_segmenter", dp=False, max_streams=1, force_f32=True),
    # NER reference parser runs multi-chunk CPU DP; cap at 2 streams to bound dynamic RAM.
    "ner_parser": _ModelProfile(kind="ner_parser", dp=True, max_streams=2, force_f32=True),
    # Single-batch mmBERT classifiers/taggers.
    "mmbert_seq": _ModelProfile(kind="mmbert_seq", dp=False, max_streams=1, force_f32=True),
}


def _resolve_model_profile(model_name: str) -> _ModelProfile:
    """Map a session's ``model_name`` to its explicit OpenVINO profile."""
    lower = (model_name or "").lower()
    if "layout" in lower:
        return _PROFILES["layout"]
    if "table_tsr" in lower or "ae3" in lower:
        return _PROFILES["table_tsr"]
    if "wtpsplit" in lower or "sat" in lower:
        return _PROFILES["sat"]
    if "text segmenter" in lower or "text_segmenter" in lower or "ref_text_seg" in lower:
        return _PROFILES["text_segmenter"]
    if "ner" in lower or "parser" in lower or "reference parser" in lower:
        return _PROFILES["ner_parser"]
    return _PROFILES["mmbert_seq"]


def _is_layout_model(model_name: str) -> bool:
    return _resolve_model_profile(model_name).kind == "layout"


def _is_dp_model(model_name: str) -> bool:
    return _resolve_model_profile(model_name).dp


def _find_prequantized_layout_ir(model_path: Path) -> Path | None:
    """Locate a pre-quantized OpenVINO hybrid INT8 IR for a layout model, if present."""
    env_ir = os.environ.get("BIBR_LAYOUT_OV_INT8_IR", "").strip()
    if env_ir:
        p = Path(env_ir)
        if p.is_file() and p.with_suffix(".bin").is_file():
            return p
    for base_dir in (model_path.parent, model_path.resolve().parent):
        candidate = base_dir / "model_ov_int8.xml"
        if candidate.is_file() and candidate.with_suffix(".bin").is_file():
            return candidate
    return None


def should_use_openvino_cpu(model_path: Path, *, model_name: str = "") -> bool:
    """Whether a CPU-bound ONNX session should open through OpenVINO instead of ORT."""
    mode = openvino_backend_mode()
    if mode == "ort":
        return False
    if not openvino_available():
        if mode == "openvino":
            raise ImportError(
                "BIBR_ONNX_BACKEND=openvino was requested, but openvino is not installed. "
                "Install it with: pip install 'bibr[openvino]'"
            )
        return False
    try:
        if not model_path.is_file():
            return False
        st = model_path.resolve().stat()
    except OSError:
        return False
    if mode == "auto" and st.st_size < _MIN_AUTO_OV_BYTES:
        return False
    if is_ort_quantized_onnx(model_path):
        logger.debug(
            "Keeping %s on ONNX Runtime (already ORT-quantized graph)",
            model_name or model_path.name,
        )
        return False
    # On x86_64, OpenVINO FP32 PP-DocLayout / AE3-TL is slower than ORT FP32
    # (472 vs 305 ms/page on i7-13700H). In auto mode, route x86 layout through
    # OpenVINO only when a pre-quantized hybrid INT8 IR is available, and keep
    # x86 table_tsr on ORT; ARM64 OpenVINO FP32 beats ORT cleanly.
    profile = _resolve_model_profile(model_name)
    if (
        mode == "auto"
        and profile.kind in ("layout", "table_tsr")
        and platform.machine().lower() not in {"arm64", "aarch64"}
        and (not profile.allow_int8_ir or _find_prequantized_layout_ir(model_path) is None)
    ):
        logger.debug(
            "Keeping %s on ONNX Runtime (x86_64 FP32 vision detector is faster on ORT without INT8 IR)",
            model_name or model_path.name,
        )
        return False
    return True


def _ov_type_to_ort_str(ov_type: Any) -> str:
    name = str(ov_type).lower()
    if "i64" in name or "int64" in name:
        return "tensor(int64)"
    if "i32" in name or "int32" in name:
        return "tensor(int32)"
    if "bf16" in name or "bfloat16" in name:
        return "tensor(bfloat16)"
    if "f16" in name or "float16" in name:
        return "tensor(float16)"
    if "f64" in name or "float64" in name:
        return "tensor(double)"
    if "bool" in name:
        return "tensor(bool)"
    if "u8" in name or "uint8" in name:
        return "tensor(uint8)"
    return "tensor(float)"


def _ov_type_to_numpy(ov_type: Any) -> np.dtype:
    name = str(ov_type).lower()
    if "i64" in name or "int64" in name:
        return np.dtype(np.int64)
    if "i32" in name or "int32" in name:
        return np.dtype(np.int32)
    if "f16" in name or "float16" in name:
        return np.dtype(np.float16)
    if "f64" in name or "float64" in name:
        return np.dtype(np.float64)
    if "bool" in name:
        return np.dtype(np.bool_)
    if "u8" in name or "uint8" in name:
        return np.dtype(np.uint8)
    return np.dtype(np.float32)


def _ov_partial_shape(pshape: Any) -> list[int | str]:
    dims: list[int | str] = []
    try:
        for d in pshape:
            if d.is_static:
                dims.append(int(d.get_length()))
            else:
                dims.append("dim")
    except Exception:  # noqa: BLE001 — dynamic rank
        return []
    return dims


@dataclass(frozen=True)
class _NodeArg:
    """ORT ``NodeArg``-compatible input/output metadata descriptor."""

    name: str
    shape: list[int | str]
    type: str


class OpenVinoSession:
    """Thread-safe drop-in replacement for ``onnxruntime.InferenceSession`` on CPU.

    Uses a bounded pool of OpenVINO ``InferRequest``s so
    concurrent worker threads (layout CPU DP, NER DP, SaT DP, concurrent serve
    requests) execute safely in parallel across OpenVINO's TBB streams.
    """

    def __init__(self, compiled_model: Any, *, optimal_requests: int = 1) -> None:
        self._compiled = compiled_model
        self._optimal_requests = max(1, int(optimal_requests))
        # Bound live InferRequests to optimal_requests so dynamic-shape models
        # never accumulate redundant per-thread activation buffers in RAM, and
        # use LifoQueue to keep the most recently used request hot in cache.
        self._pool: queue.LifoQueue = queue.LifoQueue()
        self._sem = threading.Semaphore(self._optimal_requests)
        self._inputs: list[_NodeArg] = []
        self._input_dtypes: dict[str, np.dtype] = {}
        for port in compiled_model.inputs:
            name = port.get_any_name()
            etype = port.get_element_type()
            self._inputs.append(
                _NodeArg(
                    name=name,
                    shape=_ov_partial_shape(port.get_partial_shape()),
                    type=_ov_type_to_ort_str(etype),
                )
            )
            self._input_dtypes[name] = _ov_type_to_numpy(etype)

        self._outputs: list[_NodeArg] = []
        self._output_index: dict[str, int] = {}
        for idx, port in enumerate(compiled_model.outputs):
            try:
                name = port.get_any_name()
            except RuntimeError:
                name = f"output_{idx}"
            self._outputs.append(
                _NodeArg(
                    name=name,
                    shape=_ov_partial_shape(port.get_partial_shape()),
                    type=_ov_type_to_ort_str(port.get_element_type()),
                )
            )
            self._output_index[name] = idx
            # Also register any secondary tensor names exposed by the port.
            with contextlib.suppress(Exception):
                for alias in port.get_names():
                    self._output_index.setdefault(alias, idx)

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return ["OpenVINOExecutionProvider"]

    def get_provider_options(self) -> dict[str, dict[str, Any]]:
        return {"OpenVINOExecutionProvider": {"device_type": "CPU"}}

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del run_options  # ORT-specific run options (arena shrinkage) are not needed on OV
        coerced: dict[str, np.ndarray] = {}
        for k, v in input_feed.items():
            want = self._input_dtypes.get(k)
            arr = np.asarray(v)
            if want is not None and arr.dtype != want:
                arr = arr.astype(want, copy=False)
            coerced[k] = arr

        self._sem.acquire()
        req = None
        try:
            try:
                req = self._pool.get_nowait()
            except queue.Empty:
                req = self._compiled.create_infer_request()
            res = req.infer(coerced)
            if output_names is None:
                return [res[i].copy() for i in range(len(self._outputs))]
            out: list[np.ndarray] = []
            for name in output_names:
                idx = self._output_index.get(name)
                if idx is not None:
                    out.append(res[idx].copy())
                else:
                    out.append(res[name].copy())
            return out
        finally:
            if req is not None:
                self._pool.put(req)
            self._sem.release()

    def close(self) -> None:
        """Release cached inference requests and compiled model references."""
        while True:
            try:
                self._pool.get_nowait()
            except queue.Empty:
                break
        self._compiled = None


class _StaticLayoutSession(OpenVinoSession):
    """The detector has a single image input and a leading page axis on every output."""

    def __init__(self, compiled_model: Any, *additional_models: Any) -> None:
        super().__init__(compiled_model, optimal_requests=1 + len(additional_models))
        # Keep each compiled model alive for the lifetime of its request.
        self._additional_models = additional_models

    def close(self) -> None:
        super().close()
        self._additional_models = ()

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        name = self._inputs[0].name
        pages = input_feed[name]
        run = super().run
        if len(pages) <= 1:
            return run(output_names, input_feed, run_options)
        # An explicit LAYOUT_BATCH_SIZE or a direct backend call can supply
        # several pages. Keep the public batch contract and the compiled shape.
        outputs = [run(output_names, {name: page[None]}, run_options) for page in pages]
        return [np.concatenate(parts, axis=0) for parts in zip(*outputs, strict=True)]


def create_static_layout_session(model_path: str | Path, precision: str) -> OpenVinoSession:
    """Specialize only the layout detector's batch axis and use bounded CPU streams."""
    from bibr.utils.onnx_providers import (
        _onnx_thread_settings,
        available_cpu_count,
        cpu_session_threads,
    )

    if not openvino_available():
        raise ConfigurationError("BIBR_OPENVINO_LAYOUT requires OpenVINO. Install bibr[openvino].")
    core = _get_ov_core()
    if precision == "bf16" and "BF16" not in core.get_property("CPU", "OPTIMIZATION_CAPABILITIES"):
        raise ConfigurationError("OpenVINO CPU has no BF16 support. Use BIBR_OPENVINO_LAYOUT=fp32.")
    from bibr.utils.onnx_graph_opt import get_lossless_layout_model_path

    eff_path = get_lossless_layout_model_path(model_path)
    model = core.read_model(str(eff_path))
    shape = model.input().get_partial_shape()
    shape[0] = 1
    model.reshape(shape)

    # Keep two independent pages in flight when the CPU budget permits.
    # Parallel requests on the same compiled V4 graph produced inconsistent
    # detections on cold starts, even after warming a single request.
    cores = available_cpu_count()
    requested, _ = _onnx_thread_settings()
    threads = min(cores, cpu_session_threads(requested))
    streams = min(2, cores // threads)
    cache_dir = _ov_cache_root() / "blobs" / "layout_static"
    with contextlib.suppress(OSError):
        cache_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "INFERENCE_PRECISION_HINT": precision,
        "NUM_STREAMS": "1",
        "INFERENCE_NUM_THREADS": str(threads),
        "ENABLE_CPU_PINNING": False,
        "CACHE_DIR": str(cache_dir),
    }
    graphs = [core.compile_model(model, "CPU", config) for _ in range(streams)]
    session = _StaticLayoutSession(*graphs)
    port = session.get_inputs()[0]
    warmup = None
    if streams > 1 and all(isinstance(d, int) for d in port.shape):
        warmup = np.zeros(tuple(map(int, port.shape)), dtype=session._input_dtypes[port.name])
    for graph in graphs:
        request = graph.create_infer_request()
        if warmup is not None:
            request.infer({port.name: warmup})
        session._pool.put(request)
    logger.info(
        "Opened single-page OpenVINO layout on CPU (%s, %d streams, %d threads per stream)",
        precision,
        streams,
        threads,
    )
    return session


def _nncf_version_str() -> str:
    """Cheaply read installed ``nncf`` version without importing ``nncf``."""
    import importlib.metadata

    try:
        return importlib.metadata.version("nncf")
    except Exception:  # noqa: BLE001 — optional package / editable stub
        return "unknown"


def _compressed_ir_path(model_path: Path, ov_version: str, nncf_version: str | None = None) -> Path:
    from bibr.utils.onnx_providers import _model_content_fingerprint

    resolved = model_path.resolve()
    st = resolved.stat()
    fingerprint = _model_content_fingerprint(model_path, resolved, st.st_size)
    nv = _nncf_version_str() if nncf_version is None else nncf_version
    digest = hashlib.sha256(
        f"wc_int8_sym_fp32_v3|{fingerprint}|{st.st_size}|{ov_version}|{nv}|{platform.machine()}".encode()
    ).hexdigest()[:24]
    return _ov_cache_root() / "ir" / digest / "model.xml"


def _ensure_compressed_ir(core: Any, model_path: Path, ov_version: str) -> Path:
    """Return path to cached ``WC-INT8_SYM`` OpenVINO IR, building atomically on miss."""
    nncf_ver = _nncf_version_str()
    ir_xml = _compressed_ir_path(model_path, ov_version, nncf_ver)
    ir_bin = ir_xml.with_suffix(".bin")
    if ir_xml.is_file() and ir_bin.is_file() and ir_bin.stat().st_size > 0:
        return ir_xml

    import nncf
    import openvino as ov

    with contextlib.suppress(Exception):
        nncf.set_log_level(logging.WARNING)
    ov_model = core.read_model(str(model_path))
    compressed = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
    ir_xml.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ir_xml.parent.parent / f".{ir_xml.parent.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml = tmp_dir / "model.xml"
    try:
        # Preserve non-compressed float weights (norms, biases, heads) in FP32;
        # ov.save_model defaults to compress_to_fp16=True.
        ov.save_model(compressed, str(tmp_xml), compress_to_fp16=False)
        os.replace(tmp_xml.with_suffix(".bin"), ir_bin)
        os.replace(tmp_xml, ir_xml)
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp_dir)
    return ir_xml


def create_openvino_session(
    model_path: str | Path,
    *,
    model_name: str = "",
    weight_compress: bool | None = None,
    requested_threads: int | None = None,
) -> OpenVinoSession:
    """Open an :class:`OpenVinoSession` for *model_path* on CPU.

    Automatically uses:
    - pre-quantized hybrid INT8 IR for layout when available, else FP32
      multi-stream (3 streams on >=12-core CPUs, 2 on >=8-core);
    - zero-calibration ``nncf.compress_weights(INT8_SYM)`` cached IR for float
      NLP / SaT models when ``nncf`` is installed and ``BIBR_OPENVINO_INT8``
      is enabled;
    - OpenVINO weightless disk blob caching (``CACHE_DIR`` +
      ``ENABLE_WEIGHTLESS=YES``) for ~200 ms warm starts.
    """
    import openvino as ov

    from bibr.utils.onnx_providers import (
        _onnx_thread_settings,
        available_cpu_count,
        cpu_session_threads,
    )

    path = Path(model_path)
    core = _get_ov_core()
    ov_version = getattr(ov, "__version__", "unknown")
    profile = _resolve_model_profile(model_name)

    load_path: Path = path
    quant_tag = "fp32"
    if profile.allow_int8_ir:
        prequant = _find_prequantized_layout_ir(path)
        if prequant is not None:
            load_path = prequant
            quant_tag = "hybrid-int8"
        else:
            from bibr.utils.onnx_graph_opt import get_lossless_layout_model_path

            load_path = get_lossless_layout_model_path(path)
    elif profile.allow_weight_compress:
        want_wc = openvino_int8_enabled() if weight_compress is None else weight_compress
        if want_wc and nncf_available():
            try:
                load_path = _ensure_compressed_ir(core, path, ov_version)
                quant_tag = "wc-int8"
            except Exception as exc:  # noqa: BLE001 — fall back to uncompressed OV
                logger.warning(
                    "OpenVINO NNCF INT8 weight compression failed for %s (%s); using FP32",
                    model_name or path.name,
                    exc,
                )

    cache_dir = _ov_cache_root() / "blobs"
    cfg: dict[str, str] = {}
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cfg["CACHE_DIR"] = str(cache_dir)
        cfg["ENABLE_WEIGHTLESS"] = "YES"
    except OSError:
        pass

    cores = available_cpu_count()
    req_threads = _onnx_thread_settings()[0] if requested_threads is None else requested_threads
    if profile.force_f32:
        # Pin FP32 activation precision for mmBERT models across all CPU arches:
        # ARM64 defaults to FP16 (drops NER agreement to ~82.7%) and x86 servers
        # with AVX512-BF16/AMX may default to BF16.
        cfg["INFERENCE_PRECISION_HINT"] = "f32"

    dq_gs = os.environ.get("BIBR_OPENVINO_DYNAMIC_QUANT_GROUP_SIZE", "").strip()
    if dq_gs:
        cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = dq_gs

    if profile.dp:
        streams = min(profile.max_streams, 3 if cores >= 12 else (2 if cores >= 8 else 1))
        if req_threads > 0:
            streams = min(streams, max(1, cores // req_threads))
        if streams > 1:
            cfg["PERFORMANCE_HINT"] = "THROUGHPUT"
            cfg["NUM_STREAMS"] = str(streams)
            cfg["INFERENCE_NUM_THREADS"] = str(
                min(cores, req_threads * streams) if req_threads > 0 else cores
            )
        else:
            cfg["PERFORMANCE_HINT"] = "LATENCY"
            cfg["INFERENCE_NUM_THREADS"] = str(cpu_session_threads(req_threads))
    else:
        cfg["PERFORMANCE_HINT"] = "LATENCY"
        if req_threads > 0:
            cfg["INFERENCE_NUM_THREADS"] = str(min(cores, req_threads))
        else:
            cfg["INFERENCE_NUM_THREADS"] = str(min(cores, max(6, cpu_session_threads())))

    compiled = core.compile_model(str(load_path), "CPU", cfg)
    try:
        opt_nireq = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
    except Exception:  # noqa: BLE001
        opt_nireq = 1
    try:
        eff_prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
    except Exception:  # noqa: BLE001
        eff_prec = cfg.get("INFERENCE_PRECISION_HINT", "default")
    logger.info(
        "Opened %s on OpenVINO CPU (%s, profile=%s, hint=%s, streams=%s, threads=%s, prec=%s, nireq=%d)",
        model_name or path.name,
        quant_tag,
        profile.kind,
        cfg.get("PERFORMANCE_HINT", "default"),
        cfg.get("NUM_STREAMS", "1"),
        cfg.get("INFERENCE_NUM_THREADS", "auto"),
        eff_prec,
        opt_nireq,
    )
    return OpenVinoSession(compiled, optimal_requests=opt_nireq)

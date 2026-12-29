"""ONNX Runtime inference for the trained MiniLM-L6 section classifier.

Same ``classify_batch`` surface as
:class:`bibr.structure.section_classifier_model.SectionClassifierModel`, but
fed by a ``tokenizers`` tokenizer and an ``onnxruntime`` session, so the core
install (no torch/transformers) classifies section headers locally.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from functools import partial
from numbers import Integral
from pathlib import Path

import numpy as np

from bibr.paper_contents import CanonicalSection
from bibr.structure.section_classifier_common import (
    _MAX_INFERENCE_BATCH,
    TEMPLATE_SEPARATOR,
    HeaderContext,
    SectionPrediction,
    _build_input_text,
    _coerce_header_context,
)
from bibr.utils.gpu_oom import split_on_gpu_oom
from bibr.utils.ml_runtime import ONNX_MODEL, read_onnx_manifest
from bibr.utils.onnx_tokenizer import encode_batch, load_tokenizer, require_added_token

logger = logging.getLogger(__name__)

#: Fallback token length when the bundle manifest omits ``max_length``.
RUNTIME_MAX_LENGTH = 256

_NON_ORT_CPU_PROVIDERS = frozenset(
    {
        "CUDAExecutionProvider",
        "MLXExecutionProvider",
        "OpenVINOExecutionProvider",
        "CoreMLExecutionProvider",
    }
)


def _session_uses_cpu_dynamic_int8(
    session: object,
    device: str | None,
    model_path: Path | None,
) -> bool:
    """True when *session* runs on ORT CPU with dynamic INT8 activation scaling.

    ORT's ``DynamicQuantizeLinear`` computes a single tensor-wide quantization
    scale across the entire ``(batch, seq, hidden)`` tensor, so batch size > 1
    couples every heading's logits to its neighbours' lengths and content.
    """
    if device == "cuda":
        return False
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        providers = get_providers() or ()
        if any(p in _NON_ORT_CPU_PROVIDERS for p in providers):
            return False

    from bibr.utils.onnx_graph_opt import cpu_int8_enabled, graph_opt_enabled

    if model_path is None:
        return graph_opt_enabled() and cpu_int8_enabled()

    from bibr.utils.openvino_runtime import is_ort_quantized_onnx

    if is_ort_quantized_onnx(model_path):
        return True
    if not (graph_opt_enabled() and cpu_int8_enabled()):
        return False

    from bibr.utils.onnx_providers import _has_external_data

    try:
        if not model_path.is_file():
            return False
        resolved = model_path.resolve()
        size = resolved.stat().st_size
    except OSError:
        return False
    if size < 5_000_000 and os.environ.get("BIBR_ONNX_GRAPH_OPT_FORCE_SMALL", "") != "1":
        return False
    return not (
        _has_external_data(model_path) or (resolved != model_path and _has_external_data(resolved))
    )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return np.asarray(e / e.sum(axis=axis, keepdims=True))


class OnnxSectionClassifierModel:
    """Wraps the exported two-head section classifier for ONNX Runtime inference."""

    runtime = "onnx"
    _cpu_dynamic_int8: bool | None = None

    def __init__(self, bundle_dir: str | Path, device: str | None = None) -> None:
        from bibr.utils.onnx_providers import create_session

        self.bundle_dir = Path(bundle_dir)
        self.manifest = read_onnx_manifest(self.bundle_dir)
        self.label_classes: list[str] = [str(x) for x in self.manifest["label_classes"]]
        self.template_version = int(self.manifest.get("template_version", 2))
        raw_max_length = self.manifest.get("max_length", RUNTIME_MAX_LENGTH)
        if raw_max_length is None:
            raw_max_length = RUNTIME_MAX_LENGTH
        try:
            if isinstance(raw_max_length, (bool, float)):
                raise TypeError("non-integer max_length")
            max_length = int(raw_max_length)
        except (TypeError, ValueError) as exc:
            from bibr.exceptions import ConfigurationError

            raise ConfigurationError(
                f"{self.bundle_dir}: manifest max_length must be a positive integer, "
                f"got {raw_max_length!r}"
            ) from exc
        if max_length <= 0:
            from bibr.exceptions import ConfigurationError

            raise ConfigurationError(
                f"{self.bundle_dir}: manifest max_length must be > 0, got {max_length!r}"
            )
        self.max_length = max_length
        self.tokenizer = load_tokenizer(self.bundle_dir, self.manifest)
        require_added_token(self.tokenizer, TEMPLATE_SEPARATOR, label="section classifier")
        self._model_path = self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL)
        self.session, self.device = create_session(
            self._model_path,
            device=device,
            model_name="section classifier (ONNX)",
            disable_cpu_arena=True,
        )
        self._cpu_dynamic_int8 = _session_uses_cpu_dynamic_int8(
            self.session, self.device, self._model_path
        )
        self._input_names = [i.name for i in self.session.get_inputs()]
        self._cpu_session = None
        self._cpu_session_lock = threading.Lock()

    def _uses_cpu_dynamic_int8(self) -> bool:
        """True when this instance executes ORT CPU dynamic INT8 graphs."""
        if getattr(self, "device", None) == "cuda":
            return False
        flag = getattr(self, "_cpu_dynamic_int8", None)
        if flag is not None:
            return bool(flag)
        return _session_uses_cpu_dynamic_int8(
            getattr(self, "session", None),
            getattr(self, "device", None),
            getattr(self, "_model_path", None),
        )

    def check_graph(self) -> None:
        """Run the graph on headings in context, in two shapes ``classify_batch`` sends.

        The load probe of an overridden classifier (:mod:`bibr.utils.onnx_probe`):
        headings with their neighbours, position and a body through the bundle's
        template and tokenizer at the manifest's ``max_length`` (``self.max_length``)
        tokens, as a batch of three padded to the longest, which fills the length
        and holds the tokenizer's last id, and as one heading alone, cut short
        (:func:`~bibr.utils.onnx_probe.cut_short`): a paper's headings
        come in batches of any size, padded to their longest. On both the graph
        must give finite type logits, one per class of the manifest's
        ``label_classes``, and one top-level logit per heading; every class must
        be a section type bibr knows. Raises :class:`~bibr.exceptions.ConfigurationError`.
        """
        from bibr.exceptions import ConfigurationError
        from bibr.utils.onnx_probe import (
            PROBE_BODY,
            check_output,
            cut_short,
            run_probe,
            with_last_token,
        )

        known = {section.value for section in CanonicalSection}
        unknown = [label for label in self.label_classes if label not in known]
        if unknown:
            raise ConfigurationError(
                f"{self.bundle_dir}: the manifest's label_classes name section types bibr does "
                f"not know: {unknown[:5]}"
            )
        full = [
            HeaderContext(
                heading="2. Methods",
                body=PROBE_BODY * 8,
                relative_position=0.3,
                prev_heading="1. Introduction",
                next_heading="3. Results",
            ),
            HeaderContext(heading="Abstract", body=PROBE_BODY[:200], relative_position=0.0),
            HeaderContext(
                heading="References", body="[1] Smith, J. (2019).", relative_position=1.0
            ),
        ]
        short = [HeaderContext(heading="Funding", body="None.", relative_position=0.9)]
        for contexts in (full, short):
            texts = [_build_input_text(ctx, self.template_version) for ctx in contexts]
            batch = encode_batch(
                self.tokenizer, texts, max_length=self.max_length, need_offsets=False
            )
            ids = with_last_token(batch.input_ids, batch.attention_mask, self.tokenizer)
            mask = batch.attention_mask
            if contexts is short:
                ids, mask = cut_short(ids, mask, self.max_length)
            feeds = {"input_ids": ids, "attention_mask": mask}
            feeds = {k: v for k, v in feeds.items() if k in self._input_names}
            shape = f"a {ids.shape} batch of headings in context"
            type_logits, top_logits = run_probe(
                self._model_path,
                shape,
                partial(self.session.run, ["type_logits", "top_level_logits"], feeds),
            )
            n = len(contexts)
            check_output(
                self._model_path,
                "type_logits",
                type_logits,
                (n, len(self.label_classes)),
                shape,
                f"one per class of the manifest's {len(self.label_classes)} label_classes",
            )
            top = np.asarray(top_logits)
            check_output(
                self._model_path,
                "top_level_logits",
                top.reshape(-1) if top.size == n else top,
                (n,),
                shape,
                "one per heading",
            )

    def classify_batch(
        self,
        items: list[HeaderContext] | list[tuple[str, str]],
        max_length: int | None = None,
    ) -> list[SectionPrediction]:
        if max_length is None:
            effective_max_length = self.max_length
        elif isinstance(max_length, bool) or not isinstance(max_length, Integral):
            raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
        else:
            effective_max_length = int(max_length)
        if effective_max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {effective_max_length!r}")
        contexts = [_coerce_header_context(item) for item in items]
        n = len(contexts)
        on_gpu = getattr(self, "device", None) == "cuda"
        # On CPU with ORT dynamic INT8 (DynamicQuantizeLinear), activations use
        # one tensor-wide quantization scale per batch, so batch > 1 makes each
        # heading's logits drift with its neighbours. Running batch size 1 there
        # guarantees exact batch- and order-independence while avoiding padding
        # waste across CPU data-parallel workers.
        if on_gpu:
            batch_step = _MAX_INFERENCE_BATCH
        elif self._uses_cpu_dynamic_int8():
            batch_step = 1
        else:
            batch_step = min(_MAX_INFERENCE_BATCH, 4)
        if n <= batch_step:
            order: list[int] | None = None
            ordered = contexts
        else:
            # Length-sorted chunks keep short headings from padding out to the
            # longest heading in another chunk; results are restored to input order.
            order = sorted(
                range(n),
                key=lambda i: len(contexts[i].heading) + min(len(contexts[i].body), 1500),
            )
            ordered = [contexts[i] for i in order]
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import (
            cpu_data_parallel_workers,
            defer_arena_shrink,
            run_cpu_dp_bounded,
        )

        chunks = [ordered[start : start + batch_step] for start in range(0, n, batch_step)]
        results: list[SectionPrediction] = []
        # On CPU with multiple micro-batches, run chunks concurrently via the
        # shared bounded pool (LPT sliding window, bit-exact). Skip DP for
        # single-stream MLX / OpenVINO LATENCY sessions.
        ov_requests = getattr(self.session, "_optimal_requests", None)
        if not on_gpu and ov_requests != 1 and len(chunks) > 1:
            has_shrink = callable(getattr(self.session, "defer_shrink", None))
            parallel_chunks = list(reversed(chunks[1:])) if has_shrink else list(reversed(chunks))
            workers = min(len(parallel_chunks), cpu_data_parallel_workers(cap=6))
            if workers > 1:

                def _run_cpu_chunk(part: list[HeaderContext]) -> list[SectionPrediction]:
                    if has_shrink:
                        with defer_arena_shrink(self.session):
                            return self._forward_chunk(part, effective_max_length)
                    return self._forward_chunk(part, effective_max_length)

                lpt_outputs = run_cpu_dp_bounded(parallel_chunks, _run_cpu_chunk, workers=workers)
                if has_shrink:
                    results.extend(self._forward_chunk(chunks[0], effective_max_length))
                for part_out in reversed(lpt_outputs):
                    results.extend(part_out)
                if order is None:
                    return results
                ordered_out: list[SectionPrediction] = [results[0]] * n
                for pos, pred in zip(order, results, strict=True):
                    ordered_out[pos] = pred
                return ordered_out

        for idx, chunk in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            # Defer ORT arena shrinkage until the final chunk so multi-chunk
            # inference does not tear down and reallocate the CPU/GPU arena on
            # every micro-batch.
            shrink_ctx = nullcontext() if is_last else defer_arena_shrink(self.session)
            with shrink_ctx:
                # A GPU out-of-memory failure halves the chunk and finally runs a
                # single header on the CPU, instead of failing the whole paper's
                # headers over to the alias/LLM tier. A CPU session's failure is
                # raised as before.
                results.extend(
                    split_on_gpu_oom(
                        chunk,
                        lambda part: self._forward_chunk(part, effective_max_length),
                        label="Section classifier",
                        run_on_cpu=(
                            (
                                lambda one: self._forward_chunk(
                                    one, effective_max_length, session=self._session_on_cpu()
                                )
                            )
                            if on_gpu
                            else None
                        ),
                        on_gpu=on_gpu,
                    )
                )
        if order is None:
            return results
        restored: list[SectionPrediction] = [results[0]] * n
        for pos, pred in zip(order, results, strict=True):
            restored[pos] = pred
        return restored

    def _session_on_cpu(self):
        """A CPU session on the same graph, opened on first use (GPU OOM last resort).

        Without ORT's CPU arena, as layout's: it runs one heading at a time,
        and an arena would keep its peak allocation for the rest of the run.
        """
        with self._cpu_session_lock:
            if self._cpu_session is None:
                from bibr.utils.onnx_providers import create_session

                self._cpu_session, _device = create_session(
                    self._model_path,
                    device="cpu",
                    model_name="section classifier (ONNX, CPU)",
                    disable_cpu_arena=True,
                    allow_openvino=False,
                    allow_mlx=False,
                )
            return self._cpu_session

    def _forward_chunk(
        self, contexts: Sequence[HeaderContext], max_length: int, *, session=None
    ) -> list[SectionPrediction]:
        if not contexts:
            return []
        texts = [_build_input_text(ctx, self.template_version) for ctx in contexts]
        batch = encode_batch(self.tokenizer, texts, max_length=max_length, need_offsets=False)
        feeds = {"input_ids": batch.input_ids, "attention_mask": batch.attention_mask}
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        from bibr.utils.locks import inference_lock_for

        active = session or self.session
        with inference_lock_for(active):
            type_logits, top_logits = active.run(["type_logits", "top_level_logits"], feeds)
        type_probs = _softmax(np.asarray(type_logits, dtype=np.float32))
        top_probs = 1.0 / (1.0 + np.exp(-np.asarray(top_logits, dtype=np.float32).reshape(-1)))
        results: list[SectionPrediction] = []
        for i in range(len(contexts)):
            idx = int(type_probs[i].argmax())
            results.append(
                SectionPrediction(
                    canonical_type=CanonicalSection(self.label_classes[idx]),
                    is_top_level=bool(top_probs[i] > 0.5),
                    score=float(type_probs[i, idx]),
                )
            )
        return results

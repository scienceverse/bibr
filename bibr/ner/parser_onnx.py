"""ONNX Runtime reference parser (encoder emissions + numpy CRF decode).

Behaviourally identical to :class:`bibr.ner.parser.RefParser`: the same
tokenizer settings (``add_special_tokens=False``, truncation to
``max_seq_len``), the same all-zeros ``token_features`` residual (folded into
the exported graph, so the learned ``feature_proj.bias`` is applied to every
token as in training), and Viterbi decoding with the checkpoint's CRF
parameters taken from the bundle manifest.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np

from bibr.utils.gpu_oom import split_on_gpu_oom
from bibr.utils.ml_runtime import ONNX_MODEL, read_onnx_manifest
from bibr.utils.onnx_providers import OnnxCpuSettings
from bibr.utils.onnx_tokenizer import encode_batch, load_tokenizer
from bibr.utils.text import strip_lone_surrogates

from .crf_numpy import viterbi_decode
from .decode import decode_bio_spans, map_fields_to_paper_ref
from .tags import BIO_TAGS

logger = logging.getLogger(__name__)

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
    couples every reference's emissions and decoded fields to its neighbours.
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


def count_truncated(texts: list[str], offsets: list, max_seq_len: int) -> int:
    """How many of ``texts`` the tokenizer cut off at ``max_seq_len`` tokens.

    ``offsets`` holds each text's unpadded token offsets. The parser tags only
    the first ``max_seq_len`` tokens, so a reference with a long author list
    loses its trailing fields (pages, DOI, URL); callers report the count.
    """
    truncated = 0
    for text, row in zip(texts, offsets, strict=True):
        if len(row) >= max_seq_len and text[row[-1][1] :].strip():
            truncated += 1
            logger.debug(
                "NER parser input cut at %d tokens; %d of %d characters not parsed",
                max_seq_len,
                len(text) - row[-1][1],
                len(text),
            )
    return truncated


class OnnxRefParser:
    runtime = "onnx"
    #: References the last ``parse_batch`` cut off at ``max_seq_len`` tokens.
    last_truncated_count = 0
    _intra_threads: int | None = None
    _cpu_dynamic_int8: bool | None = None

    def __init__(
        self,
        bundle_dir: str | Path,
        device: str | None = None,
        max_seq_len: int | None = None,
        *,
        cpu_settings: OnnxCpuSettings | None = None,
    ) -> None:
        from bibr.utils.onnx_providers import (
            _read_onnx_ml_settings,
            cpu_session_threads,
            create_session,
        )

        self.bundle_dir = Path(bundle_dir)
        self.manifest = read_onnx_manifest(self.bundle_dir)
        self.tags: list[str] = [str(t) for t in self.manifest.get("bio_tags", BIO_TAGS)]
        self.max_seq_len = int(max_seq_len or self.manifest.get("max_length", 256))
        crf = self.manifest["crf"]
        self.start_transitions = np.asarray(crf["start_transitions"], dtype=np.float32)
        self.end_transitions = np.asarray(crf["end_transitions"], dtype=np.float32)
        self.transitions = np.asarray(crf["transitions"], dtype=np.float32)
        if self.transitions.shape != (len(self.tags), len(self.tags)):
            raise ValueError(
                f"ONNX parser bundle {self.bundle_dir}: transitions shape "
                f"{self.transitions.shape} does not match {len(self.tags)} tags"
            )
        self.tokenizer = load_tokenizer(self.bundle_dir, self.manifest)
        self._model_path = self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL)
        self._cpu_settings = cpu_settings if cpu_settings is not None else _read_onnx_ml_settings()
        self._intra_threads = cpu_session_threads(self._cpu_settings.threads)
        self.session, self.device = create_session(
            self._model_path,
            device=device,
            model_name="NER reference parser (ONNX)",
            cpu_settings=self._cpu_settings,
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
        """Run the graph on references, in two shapes ``parse_batch`` sends.

        The load probe of an overridden parser (:mod:`bibr.utils.onnx_probe`):
        reference strings through the bundle's tokenizer at ``max_seq_len``, as a
        batch of four padded to the longest, which fills the length and holds
        the tokenizer's last id, and as one reference alone, cut short
        (:func:`~bibr.utils.onnx_probe.cut_short`): a paper's
        references come in batches of any size up to ``batch_size``, padded to
        their longest. On both the graph must give finite emissions, one per tag
        of the manifest for every token, and the CRF's scores must match the tag
        count; the paths are decoded as a paper's are. Raises
        :class:`~bibr.exceptions.ConfigurationError`.
        """
        from bibr.utils.onnx_probe import (
            PROBE_REFERENCES,
            check_crf,
            check_output,
            cut_short,
            run_probe,
            with_last_token,
        )

        check_crf(
            self.bundle_dir,
            self.tags,
            self.start_transitions,
            self.end_transitions,
            self.transitions,
        )
        long_ref = " ".join(PROBE_REFERENCES) * (1 + self.max_seq_len // 16)
        full, short = [*PROBE_REFERENCES, long_ref], [PROBE_REFERENCES[1]]
        for texts in (full, short):
            batch = encode_batch(
                self.tokenizer, texts, max_length=self.max_seq_len, add_special_tokens=False
            )
            ids = with_last_token(batch.input_ids, batch.attention_mask, self.tokenizer)
            mask = batch.attention_mask
            if texts is short:
                ids, mask = cut_short(ids, mask, self.max_seq_len)
            shape = f"a {ids.shape} batch of tokenised references"
            emissions = check_output(
                self._model_path,
                "emissions",
                run_probe(self._model_path, shape, partial(self._emissions, ids, mask)),
                (len(texts), ids.shape[1], len(self.tags)),
                shape,
                f"one score per tag of the manifest's {len(self.tags)} bio_tags",
            )
            paths = viterbi_decode(
                emissions,
                mask,
                start_transitions=self.start_transitions,
                end_transitions=self.end_transitions,
                transitions=self.transitions,
            )
            for path, offsets, text in zip(paths, batch.offsets, texts, strict=True):
                self._decode(path, offsets[: len(path)], text)

    def parse(self, ref_text: str) -> dict[str, str | int]:
        """Parse one reference. Returns a dict with PaperReference field names."""
        if not ref_text or not ref_text.strip():
            return {}
        return self.parse_batch([ref_text], batch_size=1)[0]

    def parse_batch(self, ref_texts: list[str], batch_size: int = 32) -> list[dict[str, str | int]]:
        """Parse many references in padded forward passes of ``batch_size``.

        Empty/whitespace entries map to ``{}`` without consuming a model slot;
        similar-length refs are grouped so each chunk pads to a shorter common
        length. Output order matches the input.
        """
        results: list[dict[str, str | int]] = [{} for _ in ref_texts]
        slots = [i for i, t in enumerate(ref_texts) if t and t.strip()]
        slots.sort(key=lambda i: len(ref_texts[i]))
        on_gpu = getattr(self, "device", None) == "cuda"
        # On CPU with ORT dynamic INT8 (DynamicQuantizeLinear), activations use
        # one tensor-wide quantization scale per batch, so batch > 1 makes each
        # reference's emissions and decoded fields drift with its neighbours.
        if on_gpu:
            step = max(1, batch_size)
        elif self._uses_cpu_dynamic_int8():
            step = 1
        else:
            step = max(1, min(batch_size, 8))
        from contextlib import nullcontext

        from bibr.utils.onnx_providers import (
            cpu_data_parallel_workers,
            defer_arena_shrink,
            run_cpu_dp_bounded,
        )

        truncated = 0
        chunks = [slots[start : start + step] for start in range(0, len(slots), step)]
        ov_requests = getattr(self.session, "_optimal_requests", None)
        if not on_gpu and ov_requests != 1 and len(chunks) > 1:
            has_shrink = callable(getattr(self.session, "defer_shrink", None))
            # Longest-first (LPT) sliding window: when arena shrinkage is active,
            # save the shortest chunk (chunks[0]) for the final single-threaded
            # call so ORT shrinks cleanly; without shrinkage, every chunk joins.
            parallel_chunks = list(reversed(chunks[1:])) if has_shrink else list(reversed(chunks))
            workers = min(
                len(parallel_chunks), cpu_data_parallel_workers(self._intra_threads, cap=6)
            )
            if workers > 1:

                def _run_chunk_deferred(
                    chunk_slots: list[int],
                ) -> tuple[list[int], list[tuple[dict[str, str | int], int]]]:
                    texts = [strip_lone_surrogates(ref_texts[i]) for i in chunk_slots]
                    if has_shrink:
                        with defer_arena_shrink(self.session):
                            return chunk_slots, self._parse_chunk(texts)
                    return chunk_slots, self._parse_chunk(texts)

                for chunk_slots, parsed in run_cpu_dp_bounded(
                    parallel_chunks, _run_chunk_deferred, workers=workers
                ):
                    for slot, (result, cut) in zip(chunk_slots, parsed, strict=True):
                        results[slot] = result
                        truncated += cut
                if has_shrink:
                    last_slots = chunks[0]
                    last_texts = [strip_lone_surrogates(ref_texts[i]) for i in last_slots]
                    for slot, (result, cut) in zip(
                        last_slots, self._parse_chunk(last_texts), strict=True
                    ):
                        results[slot] = result
                        truncated += cut
                self.last_truncated_count = truncated
                if truncated:
                    logger.debug("NER parser truncated %d of %d references", truncated, len(slots))
                return results

        for idx, chunk_slots in enumerate(chunks):
            texts = [strip_lone_surrogates(ref_texts[i]) for i in chunk_slots]
            is_last = idx == len(chunks) - 1
            shrink_ctx = nullcontext() if is_last else defer_arena_shrink(self.session)
            with shrink_ctx:
                # A GPU out-of-memory failure halves the chunk and finally parses
                # a single reference on the CPU: it used to fail the whole
                # paper's reference extraction, which then shipped without its
                # references (or, when it raised further up, failed the paper).
                # A CPU session's failure is raised as before.
                parsed = split_on_gpu_oom(
                    texts,
                    self._parse_chunk,
                    label="NER reference parser",
                    run_on_cpu=(
                        (lambda one: self._parse_chunk(one, session=self._session_on_cpu()))
                        if on_gpu
                        else None
                    ),
                    on_gpu=on_gpu,
                )
            for slot, (result, cut) in zip(chunk_slots, parsed, strict=True):
                results[slot] = result
                truncated += cut
        self.last_truncated_count = truncated
        if truncated:
            logger.debug("NER parser truncated %d of %d references", truncated, len(slots))
        return results

    def _parse_chunk(
        self, texts: Sequence[str], *, session=None
    ) -> list[tuple[dict[str, str | int], int]]:
        """Each text's parsed fields and whether it was truncated (1/0), in order."""
        # parse_batch has already stripped lone surrogates from every text.
        batch = encode_batch(
            self.tokenizer,
            list(texts),
            max_length=self.max_seq_len,
            add_special_tokens=False,
            already_sanitized=True,
        )
        if batch.input_ids.shape[1] == 0:
            return [({}, 0) for _ in texts]
        emissions = self._emissions(batch.input_ids, batch.attention_mask, session=session)
        paths = viterbi_decode(
            emissions,
            batch.attention_mask,
            start_transitions=self.start_transitions,
            end_transitions=self.end_transitions,
            transitions=self.transitions,
        )
        return [
            (
                self._decode(path, offsets[: len(path)], text),
                count_truncated([text], [offsets], self.max_seq_len),
            )
            for path, offsets, text in zip(paths, batch.offsets, texts, strict=True)
        ]

    def _session_on_cpu(self):
        """A CPU session on the same graph, opened on first use (GPU OOM last resort).

        Without ORT's CPU arena, as layout's: it runs one reference at a time,
        and an arena would keep its peak allocation for the rest of the run.
        """
        with self._cpu_session_lock:
            if self._cpu_session is None:
                from bibr.utils.onnx_providers import create_session

                self._cpu_session, _device = create_session(
                    self._model_path,
                    device="cpu",
                    model_name="NER reference parser (ONNX, CPU)",
                    cpu_settings=self._cpu_settings,
                    disable_cpu_arena=True,
                    allow_openvino=False,
                    allow_mlx=False,
                )
            return self._cpu_session

    def _emissions(
        self, input_ids: np.ndarray, attention_mask: np.ndarray, *, session=None
    ) -> np.ndarray:
        from bibr.utils.locks import inference_lock_for

        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        active = session or self.session
        with inference_lock_for(active):
            (emissions,) = active.run(["emissions"], feeds)
        return np.asarray(emissions, dtype=np.float32)

    def _decode(self, preds: list[int], offsets: list, text: str) -> dict[str, str | int]:
        tags = [self.tags[p] for p in preds]
        return map_fields_to_paper_ref(decode_bio_spans(tags, offsets, text))

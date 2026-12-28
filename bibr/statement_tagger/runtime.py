"""Statement tagger runtime: ordered text blocks in, typed statements out.

A small encoder with one sigmoid output per statement type reads each block of
a paper with the block before it, decides which types the block belongs to,
and adjacent blocks of one type are joined into one statement. This module is
self-contained on purpose: it needs numpy, onnxruntime and tokenizers, nothing
else from bibr, so any caller with a paper's blocks in reading order (bibr's
post-parse rows, another tool's paragraphs) gets the same answer from the same
bundle::

    from bibr.statement_tagger.runtime import StatementTagger

    tagger = StatementTagger("path/to/bundle")   # the directory, or its onnx/
    for st in tagger.tag(["Funding", "This work was supported by ...", ...]):
        print(st.type, st.start, st.end, st.score)

**Blocks.** A block is one paragraph-like unit of text in reading order: a
heading line is a block of its own, a paragraph is a block. The model was
trained on layout regions and text-layer line groups of that size; much
longer units (a whole section) or much shorter ones (single lines) make it
less accurate.

**Bundle.** A directory ``onnx/`` (or that directory itself) holding
``bibr_onnx.json``, ``model.onnx`` and ``tokenizer.json``. The manifest
(:data:`MANIFEST`) names the model (``"model": "statement_tagger"``), its
version, the types in output order with one threshold each, the token budget
and the input rule. The graph takes ``input_ids`` and ``attention_mask``
(int64, batch x tokens) and returns ``probs`` (batch x types, sigmoid applied).
Loading runs it on blocks in two shapes (a batch of three that fills
``max_length``, with the tokenizer's last id, and one short block) and checks
the output shape.

**Input rule** (``manifest["input"]``): each block is encoded as the tokenizer
pair (context, text), where the context is the first ``context_chars``
characters of the previous block's text (empty for the first block), truncated
longest-first to ``max_length`` tokens. Both texts are normalised as in
training: NFKC, soft hyphens and zero-width characters removed, whitespace
collapsed (:func:`normalize_block_text`).

**Output rule.** A block has type *t* when its probability reaches the
threshold of *t* (a block may have several types: a funding sentence inside
acknowledgments). Each run of consecutive blocks of one type is one
:class:`TaggedStatement`; its score is the highest block probability of the
type in the run.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MODEL = "statement_tagger"
MANIFEST = "bibr_onnx.json"
MANIFEST_SCHEMA_VERSION = 1
INPUT_RULE = "pair:previous_block"
INPUT_NAMES = ("input_ids", "attention_mask")
OUTPUT_NAME = "probs"
DEFAULT_BATCH = 32

#: Sentences of a paper's back matter, repeated where the load probe needs a full block.
_PROBE_SENTENCES = (
    "This work was supported by the National Science Foundation (grant 1234567) and by "
    "the Example Research Council.",
    "The authors declare no competing interests.",
    "The study was approved by the local ethics committee (protocol 2019-12).",
    "Data and analysis code are available at https://osf.io/abcde/.",
)
#: The most tokens of the short block the load probe sends besides the full-length batch.
_SHORT_PROBE_TOKENS = 24
#: An ONNX model of one ``MatMulInteger``: a UINT8 row of two times the INT8 column (127, 127).
_INT8_SUM_MODEL = bytes.fromhex(
    "0808420210113a560a180a01610a0177120179220d4d61744d756c496e7465676572"
    "1201702a0d0802080110034201774a027f7f5a130a0161120e0a0c080212080a0208"
    "010a02080262130a0179120e0a0c080612080a0208010a020801"
)

_WS = re.compile(r"\s+")
_LONE_SURROGATES = re.compile(r"[\ud800-\udfff]")
_INVISIBLE = str.maketrans("", "", "­​﻿")


class StatementTaggerError(ValueError):
    """The bundle is missing, unreadable, or not a statement tagger this code can run."""


@dataclass(frozen=True)
class TaggedStatement:
    """One statement: a run of consecutive blocks of one type.

    ``start`` and ``end`` are block positions in the input list, ``end``
    inclusive; ``score`` is the highest probability of ``type`` in the run.
    """

    type: str
    start: int
    end: int
    score: float


def normalize_block_text(text: str | None) -> str:
    """A block's text as the model saw it in training (NFKC, invisible marks out, one space)."""
    cleaned = _LONE_SURROGATES.sub("", text or "")
    text = unicodedata.normalize("NFKC", cleaned).translate(_INVISIBLE)
    return _WS.sub(" ", text).strip()


def bundle_dir(path: str | Path) -> Path:
    """The directory holding the manifest: ``path/onnx`` if it has one, else ``path``."""
    path = Path(path).expanduser()
    for candidate in (path / "onnx", path):
        if (candidate / MANIFEST).is_file():
            return candidate
    raise StatementTaggerError(
        f"statement tagger bundle {str(path)!r} not found: want {MANIFEST}, model.onnx and "
        "tokenizer.json in the directory or in its onnx/ subdirectory"
    )


def clips_int8_sums(ort: Any) -> bool:
    """Whether ONNX Runtime clips sums of INT8 products at 16 bits on this processor.

    An x86 processor without VNNI adds two UINT8 x INT8 products in 16 bits:
    twice 255 x 127 comes out as 32,767 instead of 64,770, and an INT8 graph
    gives different probabilities there than on other machines. NumPy's CPU
    flags leave out AVX-VNNI, so a model of one node is run to see (about 1 ms).
    """
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(_INT8_SUM_MODEL, options, providers=["CPUExecutionProvider"])
        total = session.run(None, {"a": np.full((1, 2), 255, dtype=np.uint8)})[0]
        return int(total.item()) == 32_767
    except Exception:  # noqa: BLE001 — a failed probe must not stop a model from opening
        return False


def _open_session(
    ort: Any, model_path: Path, options: Any, providers: list[Any], exact: bool
) -> Any:
    """A session on the graph; with ``exact``, its INT8 sums come from slower exact kernels.

    ONNX Runtime refuses those for a weight or zero point that several INT8
    products share. Such a graph opens without them.
    """
    if exact:
        options.add_session_config_entry("session.x64quantprecision", "1")
        try:
            return ort.InferenceSession(str(model_path), options, providers=providers)
        except Exception as exc:  # noqa: BLE001 — a broken graph fails again below
            logger.warning(
                "%s does not open with exact INT8 sums (%s); opening it without", model_path, exc
            )
            options.add_session_config_entry("session.x64quantprecision", "0")
    return ort.InferenceSession(str(model_path), options, providers=providers)


def _member(directory: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name:
        raise StatementTaggerError(f"{directory}: manifest file name {name!r} is not a file name")
    pure = PurePosixPath(name.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts:
        raise StatementTaggerError(f"{directory}: manifest file name {name!r} leaves the bundle")
    return directory / Path(*pure.parts)


def read_manifest(directory: str | Path) -> dict[str, Any]:
    """Read and check a statement tagger manifest; raises :class:`StatementTaggerError`."""
    directory = Path(directory)
    path = directory / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StatementTaggerError(
            f"statement tagger manifest {path} is unreadable: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise StatementTaggerError(f"{path} must hold a JSON object")
    problems = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        problems.append(
            f"schema_version {manifest.get('schema_version')!r} (this code reads "
            f"{MANIFEST_SCHEMA_VERSION})"
        )
    if manifest.get("model") != MODEL:
        problems.append(f"model {manifest.get('model')!r} (want {MODEL!r})")
    labels = manifest.get("labels")
    thresholds = manifest.get("thresholds")
    if not (isinstance(labels, list) and labels and all(isinstance(x, str) for x in labels)):
        problems.append("labels must be a non-empty list of type names")
    elif len(set(labels)) != len(labels):
        problems.append("labels repeat a type")
    elif not isinstance(thresholds, dict) or set(thresholds) != set(labels):
        problems.append("thresholds must give one number per label")
    else:
        for label in labels:
            value = thresholds[label]
            if not (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and 0.0 < float(value) <= 1.0
            ):
                problems.append(f"threshold of {label} is {value!r} (want a number in (0, 1])")
    rule = manifest.get("input") or {}
    if not isinstance(rule, dict) or rule.get("rule") != INPUT_RULE:
        problems.append(f"input rule {rule!r} (this code runs {INPUT_RULE!r})")
    else:
        for key in ("max_length", "context_chars"):
            value = rule.get(key)
            if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
                problems.append(f"input.{key} is {value!r} (want a positive integer)")
    if problems:
        raise StatementTaggerError(f"{path}: not a usable statement tagger: {'; '.join(problems)}")
    return manifest


def bundle_files(path: str | Path) -> list[Path]:
    """The manifest and the model and tokenizer files it names (they may not exist)."""
    directory = bundle_dir(path)
    manifest = read_manifest(directory)
    return [
        directory / MANIFEST,
        _member(directory, manifest.get("model_file", "model.onnx")),
        _member(directory, manifest.get("tokenizer_file", "tokenizer.json")),
    ]


def join_runs(
    block_types: Sequence[frozenset[str] | set[str]],
    probs: np.ndarray,
    labels: Sequence[str],
) -> list[TaggedStatement]:
    """Runs of consecutive blocks sharing a type, one statement per run and type.

    Ordered by first block, then by the type's position in ``labels``.
    """
    out: list[TaggedStatement] = []
    for column, label in enumerate(labels):
        start = None
        for index in range(len(block_types) + 1):
            inside = index < len(block_types) and label in block_types[index]
            if inside and start is None:
                start = index
            elif not inside and start is not None:
                score = float(np.max(probs[start:index, column])) if len(probs) else 1.0
                out.append(TaggedStatement(label, start, index - 1, score))
                start = None
    order = {label: i for i, label in enumerate(labels)}
    out.sort(key=lambda s: (s.start, order[s.type]))
    return out


class StatementTagger:
    """A loaded statement tagger bundle; safe to share across threads on CPU.

    ``session_options`` is an ``onnxruntime.SessionOptions`` to open the graph
    with (a caller's thread policy); without it ``threads`` sets the intra-op
    thread count (``None``: onnxruntime's default). ``providers`` selects the
    ORT execution providers (defaults to ``["CPUExecutionProvider"]``); a
    caller may also supply a pre-opened ``session`` (e.g. from bibr's shared
    provider helper) and an optional ``run_batch`` wrapper (e.g. for GPU OOM
    batch splitting).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        threads: int | None = None,
        session_options: Any = None,
        providers: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
        session: Any = None,
        tokenizer: Any = None,
        run_batch: Callable[
            [Sequence[tuple[str, str]], Callable[[Sequence[tuple[str, str]]], np.ndarray]],
            np.ndarray,
        ]
        | None = None,
        run_batches: Callable[
            [
                Sequence[Sequence[tuple[str, str]]],
                Callable[[Sequence[tuple[str, str]]], np.ndarray],
            ],
            list[np.ndarray],
        ]
        | None = None,
        batch_size: int = DEFAULT_BATCH,
        map_chunks: Callable[[Callable[[Any], Any], list[Any]], list[Any]] | None = None,
        inference_lock_fn: Callable[[Any], Any] | None = None,
        probe: bool = True,
    ) -> None:
        self.directory = bundle_dir(path)
        manifest = read_manifest(self.directory)
        self.manifest = manifest
        self.labels: tuple[str, ...] = tuple(manifest["labels"])
        self.thresholds = np.asarray(
            [float(manifest["thresholds"][label]) for label in self.labels], dtype=np.float32
        )
        rule = manifest["input"]
        self.max_length = int(rule["max_length"])
        self.context_chars = int(rule["context_chars"])
        self.version = str(manifest.get("model_version") or "")
        self.batch_size = max(1, int(batch_size))
        self._map_chunks = map_chunks
        self._inference_lock_fn = inference_lock_fn
        model_path = _member(self.directory, manifest.get("model_file", "model.onnx"))
        tokenizer_path = _member(self.directory, manifest.get("tokenizer_file", "tokenizer.json"))
        missing = [p.name for p in (model_path, tokenizer_path) if not p.is_file()]
        if missing:
            raise StatementTaggerError(f"statement tagger bundle {self.directory} lacks {missing}")
        self.model_path = model_path
        self.files: tuple[Path, ...] = (self.directory / MANIFEST, model_path, tokenizer_path)
        self._run_batch = run_batch
        self._run_batches = run_batches

        if tokenizer is None:
            from tokenizers import Tokenizer

            try:
                tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception as exc:
                raise StatementTaggerError(f"{tokenizer_path} is not a tokenizer: {exc}") from exc
        pad_id = int(manifest.get("pad_token_id", 0))
        tokenizer.enable_truncation(max_length=self.max_length, strategy="longest_first")
        tokenizer.enable_padding(pad_id=pad_id, pad_token=str(manifest.get("pad_token", "[PAD]")))
        self._tokenizer = tokenizer

        if session is not None:
            self._session = session
        else:
            import onnxruntime as ort

            exact = False
            if session_options is None:
                session_options = ort.SessionOptions()
                if threads is not None:
                    session_options.intra_op_num_threads = max(1, int(threads))
                    session_options.inter_op_num_threads = 1
                exact = clips_int8_sums(ort)
            ep_list = list(providers) if providers is not None else ["CPUExecutionProvider"]
            try:
                self._session = _open_session(ort, model_path, session_options, ep_list, exact)
            except Exception as exc:
                raise StatementTaggerError(
                    f"{model_path} does not open as an ONNX graph: {exc}"
                ) from exc
        inputs = [i.name for i in self._session.get_inputs()]
        outputs = [o.name for o in self._session.get_outputs()]
        if set(inputs) != set(INPUT_NAMES) or OUTPUT_NAME not in outputs:
            raise StatementTaggerError(
                f"{model_path}: graph inputs {inputs} / outputs {outputs}; want inputs "
                f"{list(INPUT_NAMES)} and output {OUTPUT_NAME!r}"
            )
        active_providers = self._session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active_providers else "cpu"
        # CPU ORT InferenceSession.run and immutable Rust tokenizers are thread-safe.
        if probe:
            self._check_graph()

    def _check_graph(self) -> None:
        """Run the graph on blocks in the shapes :meth:`probabilities` sends.

        A batch of three blocks padded to the longest, which fills the
        manifest's ``max_length`` and holds the tokenizer's last id, and one
        short block alone: a paper's blocks come in batches of any size up to
        :attr:`batch_size`, padded to their longest. On both the graph must give
        one finite probability per type. A graph with fewer positions than
        ``max_length``, an embedding table smaller than the tokenizer's
        vocabulary, or an input fixed to one batch size or one length fails here
        as it would on a paper.
        """
        long_text = " ".join(_PROBE_SENTENCES) * (1 + self.max_length // 8)
        full = self.pairs(["Funding", "This work was supported by a grant.", long_text])
        short = self.pairs(["Ethics approval was not required."])
        last = int(self._tokenizer.get_vocab_size(with_added_tokens=False)) - 1
        for pairs in (full, short):
            encoded = self._tokenizer.encode_batch(pairs)
            ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
            if pairs is full:
                lengths = mask.sum(axis=1)
                row = int(lengths.argmax())
                if last >= 0 and lengths[row] > 0:
                    ids[row, int(lengths[row]) - 1] = last
            else:
                n = min(ids.shape[1], max(1, min(_SHORT_PROBE_TOKENS, self.max_length // 2)))
                ids, mask = ids[:, :n], mask[:, :n]
            shape = f"a {ids.shape} batch of blocks"
            try:
                probs = self._session.run(
                    [OUTPUT_NAME], {"input_ids": ids, "attention_mask": mask}
                )[0]
            except Exception as exc:
                raise StatementTaggerError(
                    f"{self.directory}: the graph does not run on {shape} "
                    f"({type(exc).__name__}: {exc})"
                ) from exc
            probs = np.asarray(probs)
            want = (len(pairs), len(self.labels))
            if probs.shape != want or not np.all(np.isfinite(probs)):
                raise StatementTaggerError(
                    f"{self.directory}: the graph returns {OUTPUT_NAME} of shape {probs.shape} "
                    f"for {shape}; want {want} finite values, one per type of the manifest's "
                    f"{len(self.labels)} labels"
                )

    def pairs(self, texts: Sequence[str]) -> list[tuple[str, str]]:
        """The (context, text) pair each block is encoded as."""
        clean = [normalize_block_text(t) for t in texts]
        return [
            (clean[i - 1][: self.context_chars] if i else "", text) for i, text in enumerate(clean)
        ]

    def _forward(self, pairs: Sequence[tuple[str, str]], *, session: Any = None) -> np.ndarray:
        """Tokenize *pairs* and run one forward pass, returning float32 probabilities."""
        encoded = self._tokenizer.encode_batch(list(pairs))
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        active = self._session if session is None else session
        lock_fn = getattr(self, "_inference_lock_fn", None)
        if lock_fn is not None:
            with lock_fn(active):
                probs = active.run([OUTPUT_NAME], {"input_ids": ids, "attention_mask": mask})[0]
        else:
            probs = active.run([OUTPUT_NAME], {"input_ids": ids, "attention_mask": mask})[0]
        return np.asarray(probs, dtype=np.float32)

    def probabilities(self, texts: Sequence[str]) -> np.ndarray:
        """Per block, the probability of each type in :attr:`labels` order (blocks x types)."""
        pairs = self.pairs(texts)
        out = np.zeros((len(pairs), len(self.labels)), dtype=np.float32)
        if not pairs:
            return out
        # On a graphics card, length-sorted batches pad less. A processor runs one block at a
        # time: its INT8 graph scales the numbers of a whole batch at once, and a statement
        # could come or go with the paragraphs beside it. It takes no longer without padding.
        order = np.argsort([len(c) + len(t) for c, t in pairs], kind="stable")
        on_gpu = getattr(self, "device", None) == "cuda"
        step = self.batch_size if on_gpu else 1
        defer = getattr(self._session, "defer_shrink", None)
        chunks = [
            (order[begin : begin + step], [pairs[j] for j in order[begin : begin + step]])
            for begin in range(0, len(order), step)
        ]
        run_batches = getattr(self, "_run_batches", None)
        map_chunks = getattr(self, "_map_chunks", None)
        if not on_gpu and self._run_batch is None and len(chunks) > 1:
            if run_batches is not None:
                has_shrink = callable(defer)
                parallel_chunks = (
                    list(reversed(chunks[1:])) if has_shrink else list(reversed(chunks))
                )
                if len(parallel_chunks) > 1:

                    def _forward_chunk(batch_pairs: Sequence[tuple[str, str]]) -> np.ndarray:
                        if callable(defer):
                            with defer():
                                return self._forward(batch_pairs)
                        return self._forward(batch_pairs)

                    batch_outputs = run_batches([bp for _, bp in parallel_chunks], _forward_chunk)
                    for (idx, _), probs in zip(parallel_chunks, batch_outputs, strict=True):
                        out[idx] = np.asarray(probs, dtype=np.float32)
                    if has_shrink:
                        last_idx, last_pairs = chunks[0]
                        out[last_idx] = np.asarray(self._forward(last_pairs), dtype=np.float32)
                    return out
            elif map_chunks is not None:
                has_shrink = callable(defer)
                parallel_chunks = (
                    list(reversed(chunks[1:])) if has_shrink else list(reversed(chunks))
                )

                def _run_deferred(
                    item: tuple[np.ndarray, list[tuple[str, str]]],
                ) -> tuple[np.ndarray, np.ndarray]:
                    idx_arr, batch_pairs = item
                    if callable(defer):
                        with defer():
                            return idx_arr, self._forward(batch_pairs)
                    return idx_arr, self._forward(batch_pairs)

                for idx_arr, probs in map_chunks(_run_deferred, parallel_chunks):
                    out[idx_arr] = np.asarray(probs, dtype=np.float32)
                if has_shrink:
                    last_idx, last_pairs = chunks[0]
                    out[last_idx] = np.asarray(self._forward(last_pairs), dtype=np.float32)
                return out

        for i, (idx, batch_pairs) in enumerate(chunks):
            is_last = i == len(chunks) - 1
            if not is_last and callable(defer):
                with defer():
                    if self._run_batch is not None:
                        probs = self._run_batch(batch_pairs, self._forward)
                    else:
                        probs = self._forward(batch_pairs)
            elif self._run_batch is not None:
                probs = self._run_batch(batch_pairs, self._forward)
            else:
                probs = self._forward(batch_pairs)
            out[idx] = np.asarray(probs, dtype=np.float32)
        return out

    def block_types(self, probs: np.ndarray) -> list[frozenset[str]]:
        """The types each block has: the ones whose probability reaches their threshold."""
        hits = np.asarray(probs) >= self.thresholds[None, :]
        return [frozenset(self.labels[j] for j in np.flatnonzero(row)) for row in hits]

    def tag(self, texts: Sequence[str]) -> list[TaggedStatement]:
        """The statements in a paper's ordered blocks."""
        probs = self.probabilities(texts)
        return join_runs(self.block_types(probs), probs, self.labels)


__all__ = [
    "MANIFEST",
    "MODEL",
    "StatementTagger",
    "StatementTaggerError",
    "TaggedStatement",
    "bundle_dir",
    "bundle_files",
    "join_runs",
    "normalize_block_text",
    "read_manifest",
]

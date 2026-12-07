"""ONNX Runtime inference for the trained multitask paper classifier.

Same ``classify_batch`` surface as
:class:`bibr.structure.paper_classifier_model.PaperClassifierModel`; the label
maps, input length and paper_type temperature come from the bundle manifest.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from bibr.structure.paper_classifier_common import (
    _MAX_INFERENCE_BATCH,
    INPUT_TEMPLATE_V1,
    INPUT_TEMPLATE_V2,
    TEMPLATE_SEPARATOR,
    PaperClassificationInput,
    PaperClassificationPrediction,
    PaperClassifierItem,
    decode_paper_logits,
    format_classifier_item,
)
from bibr.utils.ml_runtime import ONNX_MODEL, read_onnx_manifest
from bibr.utils.onnx_tokenizer import encode_batch, load_tokenizer, require_added_token

logger = logging.getLogger(__name__)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def _item_sort_len(item: PaperClassifierItem) -> int:
    if isinstance(item, PaperClassificationInput):
        return (
            len(item.title)
            + len(item.banner)
            + len(item.journal)
            + len(item.keywords)
            + len(item.headings)
            + len(item.abstract)
            + len(item.excerpt)
        )
    return len(item[0] or "") + len(item[1] or "")


class OnnxPaperClassifierModel:
    """Wraps the exported OECD L1/L2 + paper_type classifier for ONNX Runtime."""

    runtime = "onnx"
    # Class-level defaults keep __new__-constructed test stubs working for v1 bundles.
    input_template: str = INPUT_TEMPLATE_V1
    constrain_l2: bool = False
    oecd_l1_temperature: float = 1.0
    oecd_l2_temperature: float = 1.0
    paper_type_temperature: float = 1.0

    def __init__(self, bundle_dir: str | Path, device: str | None = None) -> None:
        from bibr.utils.onnx_providers import create_session

        self.bundle_dir = Path(bundle_dir)
        self.manifest = read_onnx_manifest(self.bundle_dir)
        self.l1_classes: list[str] = [str(x) for x in self.manifest["l1_classes"]]
        self.l2_classes: list[str] = [str(x) for x in self.manifest.get("l2_classes", [])]
        self.paper_type_classes: list[str] = [
            str(x) for x in self.manifest.get("paper_type_classes", [])
        ]
        self.max_length = int(self.manifest.get("max_length", 256))
        self.input_template = str(self.manifest.get("input_template", INPUT_TEMPLATE_V1))
        self.constrain_l2 = bool(self.manifest.get("constrain_l2", False))
        # Per-head temperature scaling (Guo et al. 2017); 1.0 is a no-op.
        self.oecd_l1_temperature = float(self.manifest.get("oecd_l1_temperature", 1.0))
        self.oecd_l2_temperature = float(self.manifest.get("oecd_l2_temperature", 1.0))
        self.paper_type_temperature = float(self.manifest.get("paper_type_temperature", 1.0))
        self.tokenizer = load_tokenizer(self.bundle_dir, self.manifest)
        if self.input_template == INPUT_TEMPLATE_V1:
            require_added_token(self.tokenizer, TEMPLATE_SEPARATOR, label="paper classifier")
        self.session, self.device = create_session(
            self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL),
            device=device,
            model_name="paper classifier (ONNX)",
        )
        self._input_names = [i.name for i in self.session.get_inputs()]

    def check_graph(self) -> None:
        """Run the graph on titles and abstracts, in two shapes ``classify_batch`` sends.

        The load probe of an overridden classifier (:mod:`bibr.utils.onnx_probe`):
        titles and abstracts through the bundle's template and tokenizer at the
        manifest's ``max_length``, as a batch of two padded to the longest, which
        fills the length and holds the tokenizer's last id, and as one paper
        alone, cut short (:func:`~bibr.utils.onnx_probe.cut_short`): a run
        classifies its papers in batches of any size, padded to their longest.
        On both the graph must give finite logits for each head, one per class
        the manifest lists for it, and the paper-type temperature must be a
        positive number. Raises :class:`~bibr.exceptions.ConfigurationError`.
        """
        import math

        from bibr.exceptions import ConfigurationError
        from bibr.utils.onnx_probe import (
            PROBE_BODY,
            check_output,
            cut_short,
            run_probe,
            with_last_token,
        )

        for field_name, temp_value in (
            ("oecd_l1_temperature", self.oecd_l1_temperature),
            ("oecd_l2_temperature", self.oecd_l2_temperature),
            ("paper_type_temperature", self.paper_type_temperature),
        ):
            if not (math.isfinite(temp_value) and temp_value > 0):
                raise ConfigurationError(
                    f"{self.bundle_dir}: the manifest's {field_name} "
                    f"{temp_value!r} is not a positive number"
                )
        if self.input_template == INPUT_TEMPLATE_V2:
            full: list[PaperClassifierItem] = [
                PaperClassificationInput(
                    title="Memory consolidation during sleep: a preregistered replication",
                    banner="Original Research Article",
                    journal="Journal of Experimental Psychology",
                    keywords="memory; sleep; replication",
                    stats="pages=8-15; words=4000-8000; refs=41+; visuals=3-6; abstract=yes",
                    headings="1. Introduction | 2. Methods | 3. Results | 4. Discussion",
                    abstract=PROBE_BODY * 8,
                ),
                PaperClassificationInput(
                    title="A short note",
                    abstract="We comment on a recent meta-analysis.",
                ),
            ]
            short: list[PaperClassifierItem] = [
                PaperClassificationInput(title="Erratum", abstract="")
            ]
        else:
            full = [
                ("Memory consolidation during sleep: a preregistered replication", PROBE_BODY * 8),
                ("A short note", "We comment on a recent meta-analysis."),
            ]
            short = [("Erratum", "")]
        model_path = self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL)
        for items in (full, short):
            texts = [format_classifier_item(item, self.input_template) for item in items]
            batch = encode_batch(
                self.tokenizer, texts, max_length=self.max_length, need_offsets=False
            )
            ids = with_last_token(batch.input_ids, batch.attention_mask, self.tokenizer)
            mask = batch.attention_mask
            if items is short:
                ids, mask = cut_short(ids, mask, self.max_length)
            feeds = {"input_ids": ids, "attention_mask": mask}
            feeds = {k: v for k, v in feeds.items() if k in self._input_names}
            shape = f"a {ids.shape} batch of titles and abstracts"
            outputs = run_probe(
                model_path,
                shape,
                lambda feeds=feeds: self.session.run(
                    ["l1_logits", "l2_logits", "paper_type_logits"], feeds
                ),
            )
            for name, value, classes, key in zip(
                ("l1_logits", "l2_logits", "paper_type_logits"),
                outputs,
                (self.l1_classes, self.l2_classes, self.paper_type_classes),
                ("l1_classes", "l2_classes", "paper_type_classes"),
                strict=True,
            ):
                # A head without a class space is read as no answer, whatever its width.
                check_output(
                    model_path,
                    name,
                    value,
                    (len(items), len(classes) if classes else None),
                    shape,
                    f"one per class of the manifest's {len(classes)} {key}",
                )

    def classify_batch(
        self, items: list[PaperClassifierItem]
    ) -> list[PaperClassificationPrediction]:
        n = len(items)
        if n <= _MAX_INFERENCE_BATCH:
            order: list[int] | None = None
            ordered = items
        else:
            order = sorted(range(n), key=lambda i: _item_sort_len(items[i]))
            ordered = [items[i] for i in order]
        results: list[PaperClassificationPrediction] = []
        for start in range(0, n, _MAX_INFERENCE_BATCH):
            chunk = ordered[start : start + _MAX_INFERENCE_BATCH]
            results.extend(self._forward_chunk(chunk))
        if order is None:
            return results
        restored: list[PaperClassificationPrediction] = [results[0]] * n
        for pos, pred in zip(order, results, strict=True):
            restored[pos] = pred
        return restored

    def _forward_chunk(
        self, items: list[PaperClassifierItem]
    ) -> list[PaperClassificationPrediction]:
        if not items:
            return []
        texts = [format_classifier_item(item, self.input_template) for item in items]
        batch = encode_batch(self.tokenizer, texts, max_length=self.max_length, need_offsets=False)
        feeds = {"input_ids": batch.input_ids, "attention_mask": batch.attention_mask}
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        l1_logits, l2_logits, pt_logits = self.session.run(
            ["l1_logits", "l2_logits", "paper_type_logits"], feeds
        )
        return decode_paper_logits(
            l1_logits,
            l2_logits,
            pt_logits,
            l1_classes=self.l1_classes,
            l2_classes=self.l2_classes,
            paper_type_classes=self.paper_type_classes,
            constrain_l2=self.constrain_l2,
            oecd_l1_temperature=self.oecd_l1_temperature,
            oecd_l2_temperature=self.oecd_l2_temperature,
            paper_type_temperature=self.paper_type_temperature,
        )

    @staticmethod
    def _label(classes: list[str], probs: np.ndarray) -> str:
        """Argmax label, or "" when the head has no class space."""
        if not classes:
            return ""
        return classes[int(probs.argmax())]

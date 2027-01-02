"""HF Hub loader + inference for the trained multitask paper classifier (torch).

Mirrors ``section_classifier_model.py``: snapshot_download → safetensors +
tokenizer + label_maps.json + inference_config.json, then a synchronous
``classify_batch`` that predicts OECD L1, OECD L2, and paper_type (each with a
per-head softmax confidence) from title+abstract pairs.

The torch-free pieces (the ``title_abstract_v1`` template, the prediction
dataclass, the runtime loader) live in
:mod:`bibr.structure.paper_classifier_common` and are re-exported here; the
ONNX Runtime twin is :mod:`bibr.structure.paper_classifier_onnx`.
"""

from __future__ import annotations

import json
from pathlib import Path

from bibr.utils.gpu_fault import local_cuda
from bibr.utils.ml_extra import ml_import_error

try:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
except ImportError as e:  # pragma: no cover
    raise ml_import_error("ML paper classification") from e

from huggingface_hub import snapshot_download

from bibr.structure._paper_classifier_arch import (
    ENCODER,
    PaperClassifierMultitaskModel,
    PaperClassifierV2Model,
)
from bibr.structure.paper_classifier_common import (
    _MAX_INFERENCE_BATCH,
    _TEXT_SEPARATOR,
    _WS_RE,
    INPUT_TEMPLATE_V1,
    PaperClassificationPrediction,
    PaperClassifierItem,
    _build_input_text,
    _clean_str,
    decode_paper_logits,
    format_classifier_item,
)
from bibr.utils.hf_cache import (
    disable_hf_cache_symlinks_on_windows,
    is_windows_symlink_privilege_error,
)
from bibr.utils.tokenizer_safety import safe_tokenize

__all__ = [
    "PaperClassificationPrediction",
    "PaperClassifierModel",
    "_MAX_INFERENCE_BATCH",
    "_TEXT_SEPARATOR",
    "_WS_RE",
    "_build_input_text",
    "_clean_str",
    "_download_snapshot",
    "_pick_device",
]


def _pick_device() -> str:
    """CUDA → CPU (skipping CUDA the installed torch wheel can't drive)."""
    from bibr.utils.device import cuda_incompatibility

    if torch.cuda.is_available() and cuda_incompatibility() is None:
        return "cuda"
    return "cpu"


def _download_snapshot(repo_id: str, revision: str) -> Path:
    local = Path(repo_id).expanduser()
    if local.is_dir():
        return local
    disable_hf_cache_symlinks_on_windows()
    try:
        return Path(snapshot_download(repo_id, revision=revision))
    except OSError as e:
        if not is_windows_symlink_privilege_error(e):
            raise
        disable_hf_cache_symlinks_on_windows()
        return Path(snapshot_download(repo_id, revision=revision, max_workers=1))


class PaperClassifierModel:
    """Wraps the trained multitask (L1/L2/paper_type) classifier for inference."""

    runtime = "torch"
    # Class-level defaults keep __new__-constructed test stubs working for v1 bundles.
    input_template: str = INPUT_TEMPLATE_V1
    constrain_l2: bool = False
    oecd_l1_temperature: float = 1.0
    oecd_l2_temperature: float = 1.0
    paper_type_temperature: float = 1.0

    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        self.device = device or _pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        with (model_dir / "label_maps.json").open() as fh:
            label_maps = json.load(fh)
        self.l1_classes: list[str] = [str(x) for x in label_maps["l1_classes"]]
        self.l2_classes: list[str] = [str(x) for x in label_maps.get("l2_classes", [])]
        self.paper_type_classes: list[str] = [
            str(x) for x in label_maps.get("paper_type_classes", [])
        ]

        encoder_name = ENCODER
        architecture = "PaperClassifierMultitaskModel"
        num_mix_layers = 4
        l2_parent_ids: list[int] | None = None
        self.max_length = 256
        self.input_template = INPUT_TEMPLATE_V1
        self.constrain_l2 = False
        # Per-head temperature scaling (Guo et al. 2017); 1.0 is a no-op, so an
        # uncalibrated v1 bundle behaves identically to before.
        self.oecd_l1_temperature = 1.0
        self.oecd_l2_temperature = 1.0
        self.paper_type_temperature = 1.0
        inference_config_path = model_dir / "inference_config.json"
        if inference_config_path.exists():
            with inference_config_path.open() as fh:
                inference_config = json.load(fh)
            encoder_name = inference_config.get("encoder_name", ENCODER)
            architecture = str(
                inference_config.get("architecture", "PaperClassifierMultitaskModel")
            )
            num_mix_layers = int(inference_config.get("num_mix_layers", 4))
            if "l2_parent_ids" in inference_config:
                l2_parent_ids = [int(x) for x in inference_config["l2_parent_ids"]]
            self.max_length = int(inference_config.get("max_length", 256))
            self.input_template = str(inference_config.get("input_template", INPUT_TEMPLATE_V1))
            self.constrain_l2 = bool(inference_config.get("constrain_l2", False))
            self.oecd_l1_temperature = float(inference_config.get("oecd_l1_temperature", 1.0))
            self.oecd_l2_temperature = float(inference_config.get("oecd_l2_temperature", 1.0))
            self.paper_type_temperature = float(inference_config.get("paper_type_temperature", 1.0))

        # Prefer a locally bundled encoder config when present so offline /
        # air-gapped Torch deployments do not need Hub access for the base config.
        resolved_encoder_name = encoder_name
        for local_cfg_name in ("encoder_config.json", "config.json"):
            local_cfg = model_dir / local_cfg_name
            if local_cfg.is_file():
                resolved_encoder_name = str(local_cfg)
                break

        if architecture == "PaperClassifierV2Model":
            if l2_parent_ids is None and self.l2_classes and self.l1_classes:
                from bibr.structure.paper_classifier import OECD_L2_TO_L1

                l1_to_idx = {lbl: idx for idx, lbl in enumerate(self.l1_classes)}
                l2_parent_ids = [
                    l1_to_idx.get(OECD_L2_TO_L1.get(lbl, ""), 0) for lbl in self.l2_classes
                ]
            self.model: torch.nn.Module = PaperClassifierV2Model(
                num_l1=len(self.l1_classes),
                num_l2=max(1, len(self.l2_classes)),
                num_paper_type=max(1, len(self.paper_type_classes)),
                l2_parent_ids=l2_parent_ids,
                encoder_name=resolved_encoder_name,
                num_mix_layers=num_mix_layers,
            )
        else:
            self.model = PaperClassifierMultitaskModel(
                num_l1=len(self.l1_classes),
                num_l2=max(1, len(self.l2_classes)),
                num_paper_type=max(1, len(self.paper_type_classes)),
                encoder_name=resolved_encoder_name,
            )
        state = load_file(str(model_dir / "model.safetensors"))
        self.model.load_state_dict(state)
        with local_cuda(self.device):
            self.model.to(self.device).eval()

    @classmethod
    def from_pretrained(
        cls, repo_id: str, revision: str = "main", device: str | None = None
    ) -> PaperClassifierModel:
        path = _download_snapshot(repo_id, revision=revision)
        return cls(path, device=device)

    def classify_batch(
        self, items: list[PaperClassifierItem]
    ) -> list[PaperClassificationPrediction]:
        results: list[PaperClassificationPrediction] = []
        for start in range(0, len(items), _MAX_INFERENCE_BATCH):
            chunk = items[start : start + _MAX_INFERENCE_BATCH]
            results.extend(self._forward_chunk(chunk))
        return results

    def _forward_chunk(
        self, items: list[PaperClassifierItem]
    ) -> list[PaperClassificationPrediction]:
        if not items:
            return []
        texts = [format_classifier_item(item, self.input_template) for item in items]
        enc = safe_tokenize(
            self.tokenizer,
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with local_cuda(self.device), torch.no_grad():
            enc = enc.to(self.device)
            model_inputs = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
            out = self.model(**model_inputs)
            l1 = out["l1_logits"].detach().cpu().numpy()
            l2 = out["l2_logits"].detach().cpu().numpy()
            paper_type = out["paper_type_logits"].detach().cpu().numpy()

        return decode_paper_logits(
            l1,
            l2,
            paper_type,
            l1_classes=self.l1_classes,
            l2_classes=self.l2_classes,
            paper_type_classes=self.paper_type_classes,
            constrain_l2=self.constrain_l2,
            oecd_l1_temperature=self.oecd_l1_temperature,
            oecd_l2_temperature=self.oecd_l2_temperature,
            paper_type_temperature=self.paper_type_temperature,
        )

    @staticmethod
    def _label(classes: list[str], probs) -> str:
        """Argmax label, or "" when the head has no class space."""
        if not classes:
            return ""
        return classes[int(probs.argmax())]

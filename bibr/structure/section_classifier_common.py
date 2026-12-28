"""Torch-free pieces shared by the section classifier's runtimes.

The input template, position buckets, prediction/context dataclasses and
bundle resolution are identical for the torch class
(:mod:`bibr.structure.section_classifier_model`) and the ONNX class
(:mod:`bibr.structure.section_classifier_onnx`); keeping them here means the
core install can build classifier inputs and select a runtime without
importing torch or transformers.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from huggingface_hub import snapshot_download

from bibr.paper_contents import CanonicalSection
from bibr.utils.hf_cache import (
    disable_hf_cache_symlinks_on_windows,
    is_windows_symlink_privilege_error,
)
from bibr.utils.text import CONTROL_CHAR_RE

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.structure.section_classifier_model import SectionClassifierModel
    from bibr.structure.section_classifier_onnx import OnnxSectionClassifierModel

    SectionClassifier: TypeAlias = SectionClassifierModel | OnnxSectionClassifierModel

logger = logging.getLogger(__name__)


@dataclass
class SectionPrediction:
    canonical_type: CanonicalSection
    is_top_level: bool
    score: float


@dataclass
class HeaderContext:
    """Section-header context fed into the classifier's input template.

    ``relative_position``/``prev_heading``/``next_heading`` are only used by
    the v3 template; v2 ignores them entirely.
    """

    heading: str
    body: str
    relative_position: float = 0.5
    prev_heading: str = ""
    next_heading: str = ""


# Position buckets — byte-identical to bibr_training.data.section_template.
_POSITION_BUCKETS = [(0.10, "start"), (0.35, "early"), (0.65, "middle"), (0.85, "late")]


def _position_bucket(rel_pos: float) -> str:
    for threshold, name in _POSITION_BUCKETS:
        if rel_pos < threshold:
            return name
    return "end"


# The templates below embed this marker in the input *text*; the tokenizer has
# to give it back as a single id (see utils.onnx_tokenizer.require_added_token).
TEMPLATE_SEPARATOR = "[SEP]"


def _build_input_text(ctx: HeaderContext, template_version: int) -> str:
    """Build the model input text — byte-identical to the training template.

    v2: ``f"{heading} [SEP] {body[:1500]}"`` (unchanged legacy behavior).
    v3: ``f"{heading} [SEP] pos={bucket} | prev={prev} | next={next} [SEP] {body[:1500]}"``.
    """
    heading = ctx.heading
    body = ctx.body[:1500]
    sep = TEMPLATE_SEPARATOR
    if template_version == 2:
        return f"{heading} {sep} {body}"
    prev = ctx.prev_heading or "-"
    nxt = ctx.next_heading or "-"
    bucket = _position_bucket(ctx.relative_position)
    return f"{heading} {sep} pos={bucket} | prev={prev} | next={nxt} {sep} {body}"


# Cap forward-pass batch size. Required for MPS correctness — diagnosed
# 2026-05-13 in ``scripts/mps_section_diagnostic.py``: on the 1217-row held-out
# test split, MPS at batch_size=1217 collapses (macro F1 0.83 → 0.25,
# non-deterministic at 53 % self-agreement, logit L1 max ≈ 1.4). At
# batch_size=64 MPS matches CPU to float32 noise. The failure is in MPS
# attention/softmax with very large batches, not the model. CUDA/CPU are
# unaffected and the per-chunk overhead is negligible, so we cap unconditionally.
_MAX_INFERENCE_BATCH = 64


def _coerce_header_context(item: HeaderContext | tuple[str, str]) -> HeaderContext:
    if isinstance(item, HeaderContext):
        return item
    heading = getattr(item, "heading", None)
    body = getattr(item, "body", None)
    if heading is not None and body is not None:
        return HeaderContext(
            heading=heading,
            body=body,
            relative_position=getattr(item, "relative_position", 0.5),
            prev_heading=getattr(item, "prev_heading", "") or "",
            next_heading=getattr(item, "next_heading", "") or "",
        )
    return HeaderContext(heading=item[0], body=item[1])


def _download_snapshot(repo_id: str, revision: str) -> Path:
    """Materialise a Hub repo snapshot (or pass an existing local directory through)."""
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


HeadingForm: TypeAlias = Literal["raw", "normalized"]

DEFAULT_HEADING_FORM: HeadingForm = "normalized"
_VALID_HEADING_FORMS: frozenset[str] = frozenset({"raw", "normalized"})
_RAW_HEADING_MODEL_ID_RE = re.compile(
    r"(?:^|[/\-_])(?:section[-_]?classifier[-_]?v7|section[-_]?v7)(?:$|[/\-_])",
    re.IGNORECASE,
)
_LEGACY_VERSION_MODEL_ID_RE = re.compile(r"[-_]v[1-6](?:$|[-_/])", re.IGNORECASE)


def _default_raw_heading_revisions() -> frozenset[str]:
    """Return pinned revision(s) whose default section classifier repo is v7+ raw."""
    from bibr.config import MlOptions

    default_id = MlOptions.model_fields["section_classifier_model_id"].default
    default_rev = MlOptions.model_fields["section_classifier_revision"].default
    if (
        isinstance(default_id, str)
        and isinstance(default_rev, str)
        and default_rev
        and _RAW_HEADING_MODEL_ID_RE.search(default_id)
    ):
        return frozenset({default_rev})
    return frozenset()


def clean_raw_heading(text: str) -> str:
    """Whitespace-cleaned raw heading preserving case, digits, and punctuation.

    Removes C0/DEL control characters, collapses whitespace runs to single
    spaces, and collapses tracked/kerned single-letter headings such as
    ``"A B S T R A C T"`` -> ``"ABSTRACT"`` while preserving case, digits,
    and periods for raw-heading models (v7) and LLM prompts.
    """
    if not text:
        return ""
    clean = CONTROL_CHAR_RE.sub("", text)
    tokens = clean.split()
    if not tokens:
        return ""
    if len(tokens) > 1 and all(len(t) == 1 and t.isalpha() for t in tokens):
        return "".join(tokens)
    return " ".join(tokens)


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _parse_heading_form(raw: object, *, source: str) -> HeadingForm:
    from bibr.exceptions import ConfigurationError

    if isinstance(raw, str):
        value = raw.strip().lower()
        if value == "raw":
            return "raw"
        if value == "normalized":
            return "normalized"
    raise ConfigurationError(
        f"{source}: unsupported section classifier heading_form {raw!r}; "
        "expected 'raw' or 'normalized'"
    )


def resolve_heading_form(
    *,
    manifest: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    model_dir: Path | None = None,
    model_id: str | None = None,
    revision: str | None = None,
) -> HeadingForm:
    """Determine whether a section classifier expects ``'raw'`` or ``'normalized'`` headings.

    Explicit ``heading_form`` metadata in ``bibr_onnx.json`` or model config
    always wins. When omitted (existing Hub checkpoints), v5/v6 and older
    bundles default to ``'normalized'`` while v7 (``section-classifier-v7`` /
    mmBERT-small v7) overrides to ``'raw'``.
    """
    effective_dir = model_dir
    if effective_dir is None and model_id:
        from bibr.utils.ml_runtime import is_hub_repo_id

        if not is_hub_repo_id(model_id, warn=False):
            candidate = Path(model_id).expanduser()
            if candidate.is_dir():
                effective_dir = candidate

    metadata_sources: list[tuple[str, Mapping[str, Any]]] = []
    if manifest is not None:
        metadata_sources.append(("manifest", manifest))
    if config is not None:
        metadata_sources.append(("config", config))
    if effective_dir is not None:
        for rel in (
            Path("bibr_onnx.json"),
            Path("onnx") / "bibr_onnx.json",
            Path("inference_config.json"),
            Path("bibr_model.json"),
        ):
            path = effective_dir / rel
            loaded = _read_json_mapping(path)
            if loaded is not None:
                metadata_sources.append((str(path), loaded))

    for source, meta in metadata_sources:
        if "heading_form" in meta and meta["heading_form"] is not None:
            return _parse_heading_form(meta["heading_form"], source=source)

    if model_id and _RAW_HEADING_MODEL_ID_RE.search(model_id):
        return "raw"
    if effective_dir is not None and _RAW_HEADING_MODEL_ID_RE.search(str(effective_dir)):
        return "raw"
    if (
        model_id
        and revision in _default_raw_heading_revisions()
        and "section-classifier" in model_id.lower()
        and _LEGACY_VERSION_MODEL_ID_RE.search(model_id) is None
    ):
        return "raw"
    for _source, meta in metadata_sources:
        encoder = meta.get("encoder") or meta.get("encoder_name")
        if (
            isinstance(encoder, str)
            and "mmbert-small" in encoder.lower()
            and meta.get("model", "section_classifier") == "section_classifier"
        ):
            return "raw"

    return DEFAULT_HEADING_FORM


def model_heading_form(
    model: object | None,
    *,
    model_id: str | None = None,
    revision: str | None = None,
) -> HeadingForm:
    """Resolve ``heading_form`` for a loaded (or mocked) section classifier instance.

    Heading form belongs to the model:
    - If *model* declares an explicit ``heading_form``, honor it.
    - If *model* is a real runtime model (exposes ``manifest``, ``bundle_dir``,
      or ``runtime`` in ``{"onnx", "torch"}``), resolve from its metadata with
      the v7 override via :func:`resolve_heading_form`.
    - A plain non-runtime stand-in (e.g. a unit-test double injected without
      model metadata) defaults to ``"normalized"``.
    - When *model* is ``None``, fall back to :func:`resolve_heading_form` from
      *model_id* / *revision*.
    """
    if model is not None:
        explicit = getattr(model, "heading_form", None)
        if explicit is not None:
            return _parse_heading_form(explicit, source=type(model).__name__)
        manifest = getattr(model, "manifest", None)
        bundle_dir = getattr(model, "bundle_dir", None)
        runtime = getattr(model, "runtime", None)
        if isinstance(manifest, Mapping) or bundle_dir is not None or runtime in ("onnx", "torch"):
            return resolve_heading_form(
                manifest=manifest if isinstance(manifest, Mapping) else None,
                model_dir=Path(bundle_dir) if bundle_dir is not None else None,
                model_id=model_id,
                revision=revision,
            )
        return DEFAULT_HEADING_FORM
    return resolve_heading_form(model_id=model_id, revision=revision)


def _missing_torch_bundle_error(
    model_dir: Path,
    missing_files: list[str],
    *,
    model_id: str | None = None,
    revision: str | None = None,
) -> Exception:
    from bibr.exceptions import ConfigurationError
    from bibr.utils.ml_runtime import ONNX_MANIFEST, local_onnx_bundle

    missing = ", ".join(missing_files)
    has_onnx = (
        local_onnx_bundle(model_dir) is not None
        or (model_dir / "onnx" / ONNX_MANIFEST).is_file()
        or (model_dir / ONNX_MANIFEST).is_file()
    )
    where = f" for {model_id}@{revision}" if model_id else ""
    if has_onnx:
        return ConfigurationError(
            f"section classifier: ML_RUNTIME=torch requested{where}, but the snapshot at "
            f"{model_dir} holds only an ONNX bundle (missing torch files: {missing}). "
            "Set ML_RUNTIME=auto or ML_RUNTIME=onnx to use the ONNX bundle, or run online "
            "to download the full torch checkpoint."
        )
    return ConfigurationError(
        f"section classifier: torch bundle at {model_dir} is missing {missing}."
    )


def _require_torch_bundle(model_dir: Path, *, model_id: str, revision: str) -> None:
    missing = [
        name
        for name in ("label_classes.json", "model.safetensors")
        if not (model_dir / name).is_file()
    ]
    if missing:
        raise _missing_torch_bundle_error(model_dir, missing, model_id=model_id, revision=revision)


def load_bundle_labels(model_dir: Path) -> tuple[list[str], int]:
    """``(label_classes, template_version)`` from a torch bundle directory."""
    labels_path = model_dir / "label_classes.json"
    if not labels_path.is_file():
        raise _missing_torch_bundle_error(model_dir, ["label_classes.json"])
    with labels_path.open(encoding="utf-8") as fh:
        label_classes: list[str] = json.load(fh)
    template_version = 2
    inference_config_path = model_dir / "inference_config.json"
    if inference_config_path.exists():
        with inference_config_path.open(encoding="utf-8") as fh:
            template_version = json.load(fh).get("template_version", 2)
    return label_classes, template_version


def load_section_classifier(
    model_id: str,
    revision: str = "main",
    device: str | None = None,
    settings: GlobalSettings | None = None,
) -> SectionClassifier:
    """Load the section classifier on the runtime ``ML_RUNTIME`` selects.

    Returns an object exposing ``classify_batch(items, max_length=256)`` —
    :class:`~bibr.structure.section_classifier_onnx.OnnxSectionClassifierModel`
    or :class:`~bibr.structure.section_classifier_model.SectionClassifierModel`.
    Raises :class:`~bibr.exceptions.ConfigurationError` when neither runtime
    is available or when ``ML_RUNTIME=torch`` points at an ONNX-only snapshot.
    """
    from bibr.utils.ml_runtime import find_onnx_bundle, hub_bundle_hint, resolve_runtime
    from bibr.utils.model_overrides import is_model_override

    if settings is None:
        from bibr.config import snapshot_settings

        settings = snapshot_settings()
    resolved = resolve_runtime(
        "section classifier",
        settings=settings,
        # An override tells a network failure from a missing bundle (bibr.utils.model_overrides).
        bundle=lambda: find_onnx_bundle(
            model_id,
            revision,
            label="section classifier",
            raise_transient=is_model_override(settings, "ML_SECTION_CLASSIFIER_MODEL_ID"),
        ),
        bundle_hint=hub_bundle_hint("ML_SECTION_CLASSIFIER_MODEL_ID", model_id, revision),
    )
    if resolved[0] == "onnx":
        from bibr.structure.section_classifier_onnx import OnnxSectionClassifierModel

        bundle = resolved[1]
        logger.info("Section classifier runtime: onnx")
        logger.debug("Section classifier bundle: %s", bundle)
        model = OnnxSectionClassifierModel(bundle, device=device)
        object.__setattr__(
            model,
            "heading_form",
            resolve_heading_form(
                manifest=getattr(model, "manifest", None),
                model_dir=bundle,
                model_id=model_id,
                revision=revision,
            ),
        )
        if is_model_override(settings, "ML_SECTION_CLASSIFIER_MODEL_ID"):
            model.check_graph()  # a candidate's graph is probed at load; the default is not
        return model

    logger.info("Section classifier runtime: torch (%s@%s)", model_id, revision)
    model_dir = _download_snapshot(model_id, revision)
    _require_torch_bundle(model_dir, model_id=model_id, revision=revision)

    from bibr.structure.section_classifier_model import SectionClassifierModel

    torch_model = SectionClassifierModel(model_dir, device=device)
    object.__setattr__(
        torch_model,
        "heading_form",
        resolve_heading_form(model_dir=model_dir, model_id=model_id, revision=revision),
    )
    return torch_model

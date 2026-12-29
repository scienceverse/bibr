#!/usr/bin/env python3
"""Verify pinned Hub model contracts, docs/dry-run parity, and offline model bundles.

Catches packaging/export regressions before a model pin reaches ``main`` — such as a
re-exported front-matter tagger whose ``max_length`` shrank below 4096 (truncating
two-page front matter mid-abstract), mismatched ``contract_version`` / ``bio_tags`` /
``feature_keys``, corrupted weight/tokenizer checksums, drifted label vocabularies or
input templates, non-deterministic offline inference, or a Hub pin missing its docs
table row or dry-run size estimate.

Covers all 12 shipped ONNX/GBM models referenced by :class:`bibr.config.GlobalSettings`
plus the pinned ONNX sentence segmenter (``WTPSPLIT_MODEL``).

Usage::

    uv run python scripts/check_model_contracts.py
    uv run python scripts/check_model_contracts.py --verify-manifests --offline
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bibr.config import GlobalSettings  # noqa: E402
from bibr.extract.front_role_features import (
    PROD_FEATURE_KEYS as FRONT_ROLE_FEATURE_KEYS,  # noqa: E402
)
from bibr.extract.geom_segmenter import (
    _expected_feature_keys as geom_seg_expected_keys,  # noqa: E402
)
from bibr.extract.geom_tagger import FEATURE_KEYS as GEOM_TAGGER_FEATURE_KEYS  # noqa: E402
from bibr.extract.text_segmenter import TAGS as TEXT_SEG_TAGS  # noqa: E402
from bibr.front_tagger.contract import BIO_TAGS, CONTRACT_VERSION, FEATURE_KEYS  # noqa: E402
from bibr.layout_onnx import _GRAPH_OUTPUTS, PP_DOCLAYOUT_V3, PP_DOCLAYOUT_V4  # noqa: E402
from bibr.local.cli.dry_run import _APPROX_MODEL_SIZES  # noqa: E402
from bibr.ner.tags import BIO_TAGS as NER_BIO_TAGS  # noqa: E402
from bibr.ocr.formula_mfr import MFR_MODEL_FILES  # noqa: E402
from bibr.ocr.table_tsr import _N_CLASSES as TSR_N_CLASSES
from bibr.ocr.table_tsr import TSR_MODEL_FILE  # noqa: E402
from bibr.paper_contents import CanonicalSection  # noqa: E402
from bibr.segmenter_base import _WTPSPLIT_PINNED_REVISIONS  # noqa: E402
from bibr.structure.paper_classifier import (  # noqa: E402
    ALL_OECD_L2_LABELS,
    OECD_L1_LABELS,
    PAPER_TYPE_LABELS,
)
from bibr.structure.paper_classifier_common import (  # noqa: E402
    INPUT_TEMPLATE_V1,
    INPUT_TEMPLATE_V2,
)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK = 1 << 20

#: Minimum acceptable sequence window for the 2-page front-matter tagger.
#: A shorter window (e.g. 1024) forces dense two-page headers and abstracts
#: across sliding windows without global title/author/abstract context.
MIN_FRONT_TAGGER_MAX_LENGTH = 4096


@dataclass(frozen=True)
class ShippedModelSpec:
    """One pinned ONNX or GBM model shipped with ``bibr``."""

    name: str
    kind: str
    repo_id: str
    revision: str


@contextlib.contextmanager
def _offline_env(offline: bool) -> Iterator[None]:
    """Force Hugging Face Hub offline mode during offline verification."""
    if not offline:
        yield
        return
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard ``<64-hex>  <relative-path>`` SHA256SUMS lines."""
    entries: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2 and _SHA256_RE.fullmatch(parts[0].lower()):
            rel = parts[1].lstrip("*").strip()
            entries[rel] = parts[0].lower()
    return entries


def verify_checksum_map(
    root: Path,
    checksums: Mapping[str, str],
    *,
    label: str,
    sizes: Mapping[str, int] | None = None,
) -> list[str]:
    """Verify every ``relpath -> sha256`` (and optional byte size) under *root*."""
    errors: list[str] = []
    for rel, expected_sha in checksums.items():
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha.lower()):
            errors.append(f"{label}: invalid sha256 entry for {rel!r}: {expected_sha!r}")
            continue
        target = root / rel
        if not target.is_file():
            errors.append(f"{label}: checksummed file missing: {rel}")
            continue
        if sizes is not None and rel in sizes:
            actual_size = target.stat().st_size
            if actual_size != sizes[rel]:
                errors.append(
                    f"{label}: size mismatch for {rel}: got {actual_size}, expected {sizes[rel]}"
                )
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha.lower():
            errors.append(
                f"{label}: sha256 mismatch for {rel}: got {actual_sha[:12]}, "
                f"expected {expected_sha[:12]}"
            )
    return errors


def _check_positive_int(value: Any, *, field: str, label: str) -> list[str]:
    if type(value) is not int or value <= 0:
        return [f"{label}: {field}={value!r} must be a positive integer"]
    return []


def _check_crf_dims(manifest: Mapping[str, Any], n_tags: int, *, label: str) -> list[str]:
    crf = manifest.get("crf")
    if not isinstance(crf, Mapping):
        return [f"{label}: manifest missing crf transitions block"]
    errors: list[str] = []
    for key in ("start_transitions", "end_transitions"):
        vec = crf.get(key)
        if not isinstance(vec, list) or len(vec) != n_tags:
            errors.append(
                f"{label}: crf.{key} length mismatch (got {len(vec) if isinstance(vec, list) else None}, "
                f"expected {n_tags})"
            )
    mat = crf.get("transitions")
    if (
        not isinstance(mat, list)
        or len(mat) != n_tags
        or any(not isinstance(row, list) or len(row) != n_tags for row in mat)
    ):
        errors.append(f"{label}: crf.transitions must be a {n_tags}x{n_tags} matrix")
    return errors


def _check_output_dim(
    manifest: Mapping[str, Any], output_name: str, expected_last_dim: int, *, label: str
) -> list[str]:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        return []
    entry = next(
        (o for o in outputs if isinstance(o, Mapping) and o.get("name") == output_name),
        None,
    )
    if entry is None:
        return [f"{label}: manifest outputs missing {output_name!r}"]
    shape = entry.get("shape")
    if not isinstance(shape, list) or not shape or shape[-1] != expected_last_dim:
        return [
            f"{label}: output {output_name!r} shape {shape!r} does not end with {expected_last_dim}"
        ]
    return []


def validate_front_tagger_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a front-matter tagger ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("contract_version") != CONTRACT_VERSION:
        errors.append(
            f"front_tagger contract_version={manifest.get('contract_version')!r}, "
            f"expected {CONTRACT_VERSION}"
        )
    max_length = manifest.get("max_length")
    if type(max_length) is not int or max_length < MIN_FRONT_TAGGER_MAX_LENGTH:
        errors.append(
            f"front_tagger max_length={max_length!r} is below minimum "
            f"{MIN_FRONT_TAGGER_MAX_LENGTH} (truncates 2-page front matter)"
        )
    keys = tuple(manifest.get("feature_keys") or ())
    if keys != FEATURE_KEYS:
        errors.append(
            f"front_tagger feature_keys mismatch (got {len(keys)}, expected {len(FEATURE_KEYS)})"
        )
    tags = list(manifest.get("bio_tags") or ())
    if tags != BIO_TAGS:
        errors.append(f"front_tagger bio_tags mismatch (got {len(tags)}, expected {len(BIO_TAGS)})")
    for meta_key in ("model_version", "license"):
        if not str(manifest.get(meta_key) or "").strip():
            errors.append(f"front_tagger manifest missing required metadata field {meta_key!r}")
    if "crf" in manifest and tags:
        errors.extend(_check_crf_dims(manifest, len(tags), label="front_tagger"))
    return errors


def validate_layout_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a layout ONNX ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append(f"layout: schema_version={manifest.get('schema_version')!r}, expected 1")
    if manifest.get("model") != "layout":
        errors.append(f"layout: model={manifest.get('model')!r}, expected 'layout'")
    arch = manifest.get("architecture")
    if arch not in (PP_DOCLAYOUT_V3, PP_DOCLAYOUT_V4):
        errors.append(f"layout: unsupported architecture {arch!r}")
    id2label = manifest.get("id2label")
    num_labels = manifest.get("num_labels")
    if not isinstance(id2label, Mapping) or not id2label:
        errors.append("layout: manifest missing non-empty id2label map")
    elif type(num_labels) is not int or num_labels != len(id2label):
        errors.append(
            f"layout: num_labels={num_labels!r} does not match len(id2label)={len(id2label)}"
        )
    errors.extend(
        _check_positive_int(manifest.get("num_queries"), field="num_queries", label="layout")
    )
    pre = manifest.get("preprocessing")
    size = pre.get("size") if isinstance(pre, Mapping) else None
    if not isinstance(size, Mapping):
        errors.append("layout: manifest missing preprocessing.size")
    else:
        errors.extend(
            _check_positive_int(
                size.get("height"), field="preprocessing.size.height", label="layout"
            )
        )
        errors.extend(
            _check_positive_int(size.get("width"), field="preprocessing.size.width", label="layout")
        )
    if arch in _GRAPH_OUTPUTS:
        outputs = manifest.get("outputs")
        out_names = {
            o.get("name")
            for o in (outputs if isinstance(outputs, list) else ())
            if isinstance(o, Mapping)
        }
        missing = sorted(set(_GRAPH_OUTPUTS[arch]) - out_names)
        if missing:
            errors.append(f"layout: manifest outputs missing required heads {missing}")
        if isinstance(num_labels, int) and num_labels > 0:
            errors.extend(_check_output_dim(manifest, "logits", num_labels, label="layout"))
    return errors


def validate_section_classifier_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a section classifier ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append(
            f"section_classifier: schema_version={manifest.get('schema_version')!r}, expected 1"
        )
    if manifest.get("model") != "section_classifier":
        errors.append(
            f"section_classifier: model={manifest.get('model')!r}, expected 'section_classifier'"
        )
    errors.extend(
        _check_positive_int(
            manifest.get("max_length"), field="max_length", label="section_classifier"
        )
    )
    tv = manifest.get("template_version")
    if tv not in (1, 2, 3):
        errors.append(f"section_classifier: unsupported template_version={tv!r}")
    labels = manifest.get("label_classes")
    known = {s.value for s in CanonicalSection}
    if not isinstance(labels, list) or not labels:
        errors.append("section_classifier: label_classes must be a non-empty list")
    else:
        unknown = [lbl for lbl in labels if str(lbl) not in known]
        if unknown:
            errors.append(f"section_classifier: unknown CanonicalSection labels {unknown[:5]}")
        errors.extend(
            _check_output_dim(manifest, "type_logits", len(labels), label="section_classifier")
        )
    return errors


def validate_paper_classifier_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a paper classifier ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append(
            f"paper_classifier: schema_version={manifest.get('schema_version')!r}, expected 1"
        )
    if manifest.get("model") != "paper_classifier":
        errors.append(
            f"paper_classifier: model={manifest.get('model')!r}, expected 'paper_classifier'"
        )
    errors.extend(
        _check_positive_int(
            manifest.get("max_length"), field="max_length", label="paper_classifier"
        )
    )
    template = manifest.get("input_template", INPUT_TEMPLATE_V1)
    if template not in (INPUT_TEMPLATE_V1, INPUT_TEMPLATE_V2):
        errors.append(f"paper_classifier: unsupported input_template={template!r}")
    for key, vocab, out_name in (
        ("l1_classes", set(OECD_L1_LABELS), "l1_logits"),
        ("l2_classes", set(ALL_OECD_L2_LABELS), "l2_logits"),
        ("paper_type_classes", set(PAPER_TYPE_LABELS), "paper_type_logits"),
    ):
        vals = manifest.get(key)
        if not isinstance(vals, list) or not vals:
            errors.append(f"paper_classifier: {key} must be a non-empty list")
            continue
        unknown = [v for v in vals if str(v) not in vocab]
        if unknown:
            errors.append(f"paper_classifier: unknown {key} entries {unknown[:5]}")
        errors.extend(_check_output_dim(manifest, out_name, len(vals), label="paper_classifier"))
    for temp_key in ("oecd_l1_temperature", "oecd_l2_temperature", "paper_type_temperature"):
        if temp_key in manifest:
            raw_t = manifest[temp_key]
            if (
                not isinstance(raw_t, (int, float))
                or isinstance(raw_t, bool)
                or not (math.isfinite(float(raw_t)) and float(raw_t) > 0.0)
            ):
                errors.append(f"paper_classifier: invalid {temp_key}={raw_t!r}")
    return errors


def validate_statement_tagger_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a statement tagger ``bibr_onnx.json`` manifest."""
    from bibr.statement_tagger.runtime import INPUT_RULE, MANIFEST_SCHEMA_VERSION, MODEL

    errors: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"statement_tagger: schema_version={manifest.get('schema_version')!r}, "
            f"expected {MANIFEST_SCHEMA_VERSION}"
        )
    if manifest.get("model") != MODEL:
        errors.append(f"statement_tagger: model={manifest.get('model')!r}, expected {MODEL!r}")
    labels = manifest.get("labels")
    thresholds = manifest.get("thresholds")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        errors.append("statement_tagger: labels must be a non-empty list of strings")
    else:
        if len(set(labels)) != len(labels):
            errors.append("statement_tagger: duplicate entries in labels")
        if not isinstance(thresholds, Mapping):
            errors.append("statement_tagger: thresholds must be a mapping")
        else:
            for lbl in labels:
                val = thresholds.get(lbl)
                if (
                    not isinstance(val, (int, float))
                    or isinstance(val, bool)
                    or not (0.0 < float(val) < 1.0)
                ):
                    errors.append(f"statement_tagger: invalid threshold for {lbl!r}: {val!r}")
        errors.extend(_check_output_dim(manifest, "probs", len(labels), label="statement_tagger"))
    inp = manifest.get("input")
    if not isinstance(inp, Mapping):
        errors.append("statement_tagger: manifest missing input block")
    else:
        if inp.get("rule") != INPUT_RULE:
            errors.append(
                f"statement_tagger: input.rule={inp.get('rule')!r}, expected {INPUT_RULE!r}"
            )
        errors.extend(
            _check_positive_int(
                inp.get("max_length"), field="input.max_length", label="statement_tagger"
            )
        )
    return errors


def validate_ner_parser_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a reference NER parser ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append(f"ner_parser: schema_version={manifest.get('schema_version')!r}, expected 1")
    if manifest.get("model") != "ner_parser":
        errors.append(f"ner_parser: model={manifest.get('model')!r}, expected 'ner_parser'")
    errors.extend(
        _check_positive_int(manifest.get("max_length"), field="max_length", label="ner_parser")
    )
    tags = manifest.get("bio_tags")
    if not isinstance(tags, list) or tags != list(NER_BIO_TAGS):
        errors.append(
            f"ner_parser: bio_tags mismatch (got {len(tags) if isinstance(tags, list) else None}, "
            f"expected {len(NER_BIO_TAGS)})"
        )
    else:
        errors.extend(_check_crf_dims(manifest, len(tags), label="ner_parser"))
        errors.extend(_check_output_dim(manifest, "emissions", len(tags), label="ner_parser"))
    return errors


def validate_gbm_manifest(
    manifest: Mapping[str, Any],
    *,
    label: str,
    expected_feature_keys: set[str],
    expected_classes: Sequence[int] | None = None,
) -> list[str]:
    """Return contract violations for a ``bibr-gbm/1`` JSON manifest."""
    errors: list[str] = []
    if manifest.get("format") != "bibr-gbm/1":
        errors.append(f"{label}: format={manifest.get('format')!r}, expected 'bibr-gbm/1'")
    errors.extend(
        _check_positive_int(manifest.get("n_iterations"), field="n_iterations", label=label)
    )
    classes = manifest.get("classes")
    if not isinstance(classes, list) or not classes:
        errors.append(f"{label}: classes must be a non-empty list")
    elif expected_classes is not None and list(classes) != list(expected_classes):
        errors.append(f"{label}: classes={classes!r}, expected {list(expected_classes)!r}")
    arrays = manifest.get("arrays")
    if not isinstance(arrays, Mapping):
        errors.append(f"{label}: manifest missing arrays block")
    else:
        if not str(arrays.get("file") or "").strip():
            errors.append(f"{label}: arrays.file missing")
        sha = arrays.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha.lower()):
            errors.append(f"{label}: arrays.sha256 is not a 64-char hex digest")
    bundle = manifest.get("bundle")
    if not isinstance(bundle, Mapping):
        errors.append(f"{label}: manifest missing bundle block")
    else:
        keys = bundle.get("feature_keys")
        if not isinstance(keys, list) or set(keys) != expected_feature_keys:
            errors.append(
                f"{label}: bundle.feature_keys mismatch (got {len(keys) if isinstance(keys, list) else None}, "
                f"expected {len(expected_feature_keys)})"
            )
    return errors


def validate_geom_tagger_manifest(
    tagger_manifest: Mapping[str, Any], gate_manifest: Mapping[str, Any]
) -> list[str]:
    """Return contract violations for the geometry line tagger ONNX + gate manifests."""
    errors: list[str] = []
    if tagger_manifest.get("input") != "features":
        errors.append(
            f"ref_geom_tagger: input={tagger_manifest.get('input')!r}, expected 'features'"
        )
    keys = tuple(tagger_manifest.get("feature_keys") or ())
    if keys != GEOM_TAGGER_FEATURE_KEYS:
        errors.append(
            f"ref_geom_tagger: feature_keys mismatch (got {len(keys)}, "
            f"expected {len(GEOM_TAGGER_FEATURE_KEYS)})"
        )
    shape = tagger_manifest.get("input_shape")
    if not isinstance(shape, list) or not shape or shape[-1] != len(GEOM_TAGGER_FEATURE_KEYS):
        errors.append(
            f"ref_geom_tagger: input_shape={shape!r} does not end with "
            f"{len(GEOM_TAGGER_FEATURE_KEYS)}"
        )
    temp = gate_manifest.get("temperature")
    if (
        not isinstance(temp, (int, float))
        or isinstance(temp, bool)
        or not (math.isfinite(float(temp)) and float(temp) > 0.0)
    ):
        errors.append(f"ref_geom_tagger: invalid gate temperature={temp!r}")
    thresh = gate_manifest.get("threshold")
    if (
        not isinstance(thresh, (int, float))
        or isinstance(thresh, bool)
        or not (0.0 <= float(thresh) <= 1.0)
    ):
        errors.append(f"ref_geom_tagger: invalid gate threshold={thresh!r}")
    return errors


def validate_text_segmenter_manifest(
    seg_manifest: Mapping[str, Any], model_manifest: Mapping[str, Any] | None = None
) -> list[str]:
    """Return contract violations for the text reference segmenter manifests."""
    errors: list[str] = []
    tags = seg_manifest.get("tags")
    if not isinstance(tags, list) or tuple(tags) != TEXT_SEG_TAGS:
        errors.append(f"ref_text_seg: tags={tags!r}, expected {list(TEXT_SEG_TAGS)!r}")
    window = seg_manifest.get("window")
    stride = seg_manifest.get("stride")
    errors.extend(_check_positive_int(window, field="window", label="ref_text_seg"))
    errors.extend(_check_positive_int(stride, field="stride", label="ref_text_seg"))
    if type(window) is int and type(stride) is int and stride > window:
        errors.append(f"ref_text_seg: stride={stride} exceeds window={window}")
    if model_manifest is not None:
        labels_block = model_manifest.get("labels")
        m_tags = labels_block.get("tags") if isinstance(labels_block, Mapping) else None
        if not isinstance(m_tags, list) or tuple(m_tags) != TEXT_SEG_TAGS:
            errors.append(
                f"ref_text_seg: bibr_model.json labels.tags={m_tags!r}, "
                f"expected {list(TEXT_SEG_TAGS)!r}"
            )
    return errors


def validate_sat_segmenter_config(config: Mapping[str, Any]) -> list[str]:
    """Return contract violations for the pinned SaT ONNX sentence segmenter ``config.json``."""
    errors: list[str] = []
    archs = config.get("architectures")
    if not isinstance(archs, list) or not archs:
        errors.append("sat_segmenter: config.json missing architectures")
    errors.extend(
        _check_positive_int(config.get("hidden_size"), field="hidden_size", label="sat_segmenter")
    )
    id2label = config.get("id2label")
    if not isinstance(id2label, Mapping) or not id2label:
        errors.append("sat_segmenter: config.json missing non-empty id2label")
    return errors


def _default_settings() -> GlobalSettings:
    """Construct GlobalSettings cleanly without ambient model env overrides."""
    return GlobalSettings(_env_file=None)


def pinned_onnx_table_entries(settings: GlobalSettings) -> list[tuple[str, str, str]]:
    """Return ``(doc_label, repo_id, revision)`` for every ONNX model listed in configuration.md."""
    return [
        ("Layout", settings.layout.onnx_model_id or "", settings.layout.onnx_revision),
        (
            "Section classifier",
            settings.ml.section_classifier_model_id or "",
            settings.ml.section_classifier_revision,
        ),
        (
            "Paper classifier",
            settings.ml.paper_classifier_model_id or "",
            settings.ml.paper_classifier_revision,
        ),
        ("Reference parser", settings.NER_PARSER_CKPT, settings.NER_PARSER_REVISION),
        (
            "Geometry line tagger",
            settings.REF_GEOM_TAGGER_MODEL_ID or "",
            settings.REF_GEOM_TAGGER_REVISION or "",
        ),
        (
            "Text reference segmenter",
            settings.REF_TEXT_SEG_MODEL_ID or "",
            settings.REF_TEXT_SEG_REVISION or "",
        ),
        (
            "Statement tagger",
            settings.ml.statement_tagger_model_id or "",
            settings.ml.statement_tagger_revision or "",
        ),
        (
            "Front-matter tagger",
            settings.ml.front_tagger_model_id or "",
            settings.ml.front_tagger_revision or "",
        ),
        (
            "Formula specialist",
            settings.ocr.formula_specialist_model_id or "",
            settings.ocr.formula_specialist_revision or "",
        ),
        (
            "Table structure specialist",
            settings.ocr.table_specialist_model_id or "",
            settings.ocr.table_specialist_revision or "",
        ),
    ]


def shipped_model_specs(settings: GlobalSettings) -> tuple[ShippedModelSpec, ...]:
    """Return every shipped ONNX/GBM model referenced by ``bibr`` (all 12 + SaT segmenter)."""
    sat_repo = settings.WTPSPLIT_MODEL
    sat_rev = _WTPSPLIT_PINNED_REVISIONS.get(sat_repo, "")
    return (
        ShippedModelSpec(
            "layout",
            "layout_onnx",
            settings.layout.onnx_model_id or "",
            settings.layout.onnx_revision,
        ),
        ShippedModelSpec(
            "section_classifier",
            "section_classifier",
            settings.ml.section_classifier_model_id or "",
            settings.ml.section_classifier_revision,
        ),
        ShippedModelSpec(
            "paper_classifier",
            "paper_classifier",
            settings.ml.paper_classifier_model_id or "",
            settings.ml.paper_classifier_revision,
        ),
        ShippedModelSpec(
            "front_role",
            "front_role_gbm",
            settings.ml.front_role_model_id or "",
            settings.ml.front_role_revision,
        ),
        ShippedModelSpec(
            "front_tagger",
            "front_tagger",
            settings.ml.front_tagger_model_id or "",
            settings.ml.front_tagger_revision or "",
        ),
        ShippedModelSpec(
            "statement_tagger",
            "statement_tagger",
            settings.ml.statement_tagger_model_id or "",
            settings.ml.statement_tagger_revision or "",
        ),
        ShippedModelSpec(
            "ref_geom_seg",
            "ref_geom_seg_gbm",
            settings.REF_GEOM_SEG_MODEL_ID,
            settings.REF_GEOM_SEG_REVISION,
        ),
        ShippedModelSpec(
            "ref_geom_tagger",
            "ref_geom_tagger",
            settings.REF_GEOM_TAGGER_MODEL_ID or "",
            settings.REF_GEOM_TAGGER_REVISION or "",
        ),
        ShippedModelSpec(
            "ref_text_seg",
            "ref_text_seg",
            settings.REF_TEXT_SEG_MODEL_ID or "",
            settings.REF_TEXT_SEG_REVISION or "",
        ),
        ShippedModelSpec(
            "ner_parser",
            "ner_parser",
            settings.NER_PARSER_CKPT,
            settings.NER_PARSER_REVISION,
        ),
        ShippedModelSpec(
            "formula_specialist",
            "formula_specialist",
            settings.ocr.formula_specialist_model_id or "",
            settings.ocr.formula_specialist_revision or "",
        ),
        ShippedModelSpec(
            "table_specialist",
            "table_specialist",
            settings.ocr.table_specialist_model_id or "",
            settings.ocr.table_specialist_revision or "",
        ),
        ShippedModelSpec("sat_segmenter", "sat_segmenter", sat_repo, sat_rev),
    )


def validate_static_pins(
    settings: GlobalSettings | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Validate immutable 40-char SHAs, docs rows, and dry-run size entries."""
    s = settings if settings is not None else _default_settings()
    errors: list[str] = []

    all_revisions: dict[str, str | None] = {
        "layout.model_revision": s.layout.model_revision,
        "layout.onnx_revision": s.layout.onnx_revision,
        "ocr.paddle_revision": s.ocr.paddle_revision,
        "ocr.formula_specialist_revision": s.ocr.formula_specialist_revision,
        "ocr.table_specialist_revision": s.ocr.table_specialist_revision,
        "ml.section_classifier_revision": s.ml.section_classifier_revision,
        "ml.paper_classifier_revision": s.ml.paper_classifier_revision,
        "ml.front_role_revision": s.ml.front_role_revision,
        "ml.front_tagger_revision": s.ml.front_tagger_revision,
        "ml.statement_tagger_revision": s.ml.statement_tagger_revision,
        "REF_GEOM_SEG_REVISION": s.REF_GEOM_SEG_REVISION,
        "REF_GEOM_TAGGER_REVISION": s.REF_GEOM_TAGGER_REVISION,
        "REF_TEXT_SEG_REVISION": s.REF_TEXT_SEG_REVISION,
        "NER_SEG_REVISION": s.NER_SEG_REVISION,
        "NER_PARSER_REVISION": s.NER_PARSER_REVISION,
        "WTPSPLIT_MODEL_PIN": _WTPSPLIT_PINNED_REVISIONS.get(s.WTPSPLIT_MODEL),
    }
    for name, rev in all_revisions.items():
        if not isinstance(rev, str) or not _SHA_RE.fullmatch(rev):
            errors.append(f"{name}={rev!r} is not an immutable 40-char commit SHA")

    docs_path = repo_root / "docs" / "guides" / "configuration.md"
    docs_text = docs_path.read_text(encoding="utf-8") if docs_path.is_file() else ""
    for label, repo_id, rev in pinned_onnx_table_entries(s):
        if not repo_id:
            errors.append(f"{label}: missing default repo_id")
            continue
        if repo_id not in _APPROX_MODEL_SIZES:
            errors.append(f"{label}: {repo_id!r} missing from dry_run._APPROX_MODEL_SIZES")
        row = f"| {label} | `{repo_id}` | `{rev[:8]}` |"
        if docs_text and row not in docs_text:
            errors.append(f"docs/guides/configuration.md missing expected row: {row}")

    for spec in shipped_model_specs(s):
        if not spec.repo_id:
            errors.append(f"{spec.name}: missing repo_id")
            continue
        if spec.repo_id not in _APPROX_MODEL_SIZES:
            errors.append(f"{spec.name}: {spec.repo_id!r} missing from dry_run._APPROX_MODEL_SIZES")

    return errors


def _verify_tokenizer_loadable(path: Path, *, label: str) -> list[str]:
    from tokenizers import Tokenizer

    if not path.is_file() or path.stat().st_size <= 0:
        return [f"{label}: tokenizer file missing or empty: {path.name}"]
    try:
        tok = Tokenizer.from_file(str(path))
        if tok.get_vocab_size() <= 0:
            return [f"{label}: tokenizer {path.name} has empty vocabulary"]
    except Exception as exc:  # noqa: BLE001
        return [f"{label}: tokenizer {path.name} unreadable: {exc}"]
    return []


def _verify_declared_bundle_files(
    bundle_dir: Path, manifest: Mapping[str, Any], *, label: str
) -> list[str]:
    errors: list[str] = []
    files = manifest.get("files")
    if isinstance(files, list):
        for name in files:
            if not isinstance(name, str) or not name:
                errors.append(f"{label}: invalid entry in manifest.files: {name!r}")
                continue
            target = bundle_dir / name
            if not target.is_file() or target.stat().st_size <= 0:
                errors.append(f"{label}: manifest file missing or empty: {name}")
    sha_map = manifest.get("sha256")
    if isinstance(sha_map, Mapping):
        errors.extend(verify_checksum_map(bundle_dir, sha_map, label=label))
    return errors


def _snapshot_for(spec: ShippedModelSpec, *, offline: bool) -> tuple[Path | None, str | None]:
    from huggingface_hub import snapshot_download

    if not spec.repo_id or not spec.revision:
        return None, f"{spec.name}: repo_id or revision is unset"
    try:
        snap = Path(
            snapshot_download(
                repo_id=spec.repo_id,
                revision=spec.revision,
                local_files_only=offline,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"{spec.name}: could not resolve {spec.repo_id}@{spec.revision[:8]}: {exc}"
    return snap, None


def _verify_one_model(spec: ShippedModelSpec, *, offline: bool, run_smoke: bool) -> list[str]:
    import numpy as np

    snap, err = _snapshot_for(spec, offline=offline)
    if err is not None or snap is None:
        return [err or f"{spec.name}: snapshot missing"]

    errors: list[str] = []
    # Check repo-level SHA256SUMS / checksums.json whenever present.
    sums_path = snap / "SHA256SUMS"
    if sums_path.is_file():
        errors.extend(
            verify_checksum_map(
                snap,
                parse_sha256sums(sums_path.read_text(encoding="utf-8")),
                label=spec.name,
            )
        )
    checksums_json = snap / "checksums.json"
    if checksums_json.is_file():
        cj = json.loads(checksums_json.read_text(encoding="utf-8"))
        entries = cj.get("files") if isinstance(cj, Mapping) else None
        if isinstance(entries, list):
            cmap = {
                str(e["name"]): str(e["sha256"])
                for e in entries
                if isinstance(e, Mapping) and "name" in e and "sha256" in e
            }
            smap = {
                str(e["name"]): int(e["size"])
                for e in entries
                if isinstance(e, Mapping) and "name" in e and isinstance(e.get("size"), int)
            }
            errors.extend(verify_checksum_map(snap, cmap, label=spec.name, sizes=smap))

    if spec.kind == "layout_onnx":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_layout_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        if run_smoke and not errors:
            from PIL import Image

            from bibr.layout_onnx import OnnxLayoutBackend

            backend = OnnxLayoutBackend(onnx_dir, device="cpu", threshold=0.5)
            try:
                img = Image.new("RGB", (64, 64), (255, 255, 255))
                out1 = backend.run([img])[0]
                out2 = backend.run([img])[0]
                for key in ("scores", "labels", "boxes"):
                    a, b = np.asarray(out1[key]), np.asarray(out2[key])
                    if not (a.shape == b.shape and np.allclose(a, b, atol=0.0, rtol=0.0)):
                        errors.append(f"{spec.name}: non-deterministic smoke output for {key}")
                    if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
                        errors.append(f"{spec.name}: non-finite values in smoke output {key}")
            finally:
                backend.close()

    elif spec.kind == "section_classifier":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_section_classifier_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(manifest.get("tokenizer_file", "tokenizer.json")), label=spec.name
            )
        )
        if run_smoke and not errors:
            from bibr.structure.section_classifier_common import HeaderContext
            from bibr.structure.section_classifier_onnx import OnnxSectionClassifierModel

            sec_model = OnnxSectionClassifierModel(onnx_dir, device="cpu")
            sec_model.check_graph()
            sec_probe = [
                HeaderContext(
                    heading="1. Introduction",
                    body="Previous studies examined memory consolidation during sleep.",
                    relative_position=0.1,
                    next_heading="2. Methods",
                )
            ]
            sec_p1 = sec_model.classify_batch(sec_probe)[0]
            sec_p2 = sec_model.classify_batch(sec_probe)[0]
            if (sec_p1.canonical_type, sec_p1.is_top_level) != (
                sec_p2.canonical_type,
                sec_p2.is_top_level,
            ) or not (math.isfinite(sec_p1.score) and abs(sec_p1.score - sec_p2.score) <= 1e-6):
                errors.append(
                    f"{spec.name}: non-deterministic smoke prediction ({sec_p1} vs {sec_p2})"
                )

    elif spec.kind == "paper_classifier":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_paper_classifier_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(manifest.get("tokenizer_file", "tokenizer.json")), label=spec.name
            )
        )
        if run_smoke and not errors:
            from bibr.structure.paper_classifier_common import (
                PaperClassificationInput,
                PaperClassifierItem,
            )
            from bibr.structure.paper_classifier_onnx import OnnxPaperClassifierModel

            paper_model = OnnxPaperClassifierModel(onnx_dir, device="cpu")
            paper_model.check_graph()
            paper_probe: list[PaperClassifierItem] = [
                PaperClassificationInput(
                    title="Memory consolidation during sleep: a randomized controlled trial",
                    banner="Original Research Article",
                    abstract="We tested 120 adults across two nights of sleep.",
                )
            ]
            paper_p1 = paper_model.classify_batch(paper_probe)[0]
            paper_p2 = paper_model.classify_batch(paper_probe)[0]
            if (paper_p1.oecd_l1, paper_p1.oecd_l2, paper_p1.paper_type) != (
                paper_p2.oecd_l1,
                paper_p2.oecd_l2,
                paper_p2.paper_type,
            ) or not all(
                math.isfinite(v) and 0.0 <= v <= 1.0
                for v in (
                    paper_p1.oecd_l1_score,
                    paper_p1.oecd_l2_score,
                    paper_p1.paper_type_score,
                )
            ):
                errors.append(f"{spec.name}: invalid or non-deterministic smoke prediction")

    elif spec.kind == "front_role_gbm":
        manifest_path = snap / "front_role.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        errors.extend(
            validate_gbm_manifest(
                manifest,
                label=spec.name,
                expected_feature_keys=set(FRONT_ROLE_FEATURE_KEYS),
            )
        )
        arrays = manifest.get("arrays")
        if isinstance(arrays, Mapping) and "file" in arrays and "sha256" in arrays:
            errors.extend(
                verify_checksum_map(
                    snap, {str(arrays["file"]): str(arrays["sha256"])}, label=spec.name
                )
            )
        if run_smoke and not errors:
            from bibr.extract.front_role import FrontRoleClassifier
            from bibr.front_tagger.runtime import _probe_regions

            clf = FrontRoleClassifier(str(manifest_path))
            regions = _probe_regions()
            fr1 = clf.predict_pages([], regions=regions)
            fr2 = clf.predict_pages([], regions=regions)
            if len(fr1) != len(fr2) or len(fr1) == 0:
                errors.append(f"{spec.name}: empty or mismatched smoke predictions")
            else:
                for key, fr_s1 in fr1:
                    fr_s2 = fr2.get(*key)
                    if (
                        fr_s2 is None
                        or fr_s1.top != fr_s2.top
                        or abs(fr_s1.confidence - fr_s2.confidence) > 1e-6
                    ):
                        errors.append(f"{spec.name}: non-deterministic smoke prediction at {key}")
                        break

    elif spec.kind == "front_tagger":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_front_tagger_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(manifest.get("tokenizer_file", "tokenizer.json")), label=spec.name
            )
        )
        if run_smoke and not errors:
            from bibr.front_tagger.contract import build_tagger_input
            from bibr.front_tagger.runtime import OnnxFrontTagger, _probe_regions

            front_tagger = OnnxFrontTagger(onnx_dir, device="cpu")
            front_tagger.check_graph()
            inp = build_tagger_input(_probe_regions()[:4])
            t1, c1 = front_tagger.tag(inp)
            t2, c2 = front_tagger.tag(inp)
            if t1 != t2 or not np.allclose(c1, c2, atol=1e-6):
                errors.append(f"{spec.name}: non-deterministic smoke prediction")

    elif spec.kind == "statement_tagger":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_statement_tagger_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(manifest.get("tokenizer_file", "tokenizer.json")), label=spec.name
            )
        )
        if run_smoke and not errors:
            from bibr.statement_tagger.runtime import StatementTagger

            stmt_tagger = StatementTagger(onnx_dir, providers=["CPUExecutionProvider"])
            blocks = [
                "Funding",
                "This work was supported by the National Science Foundation (grant 1234567).",
                "The authors declare no competing interests.",
            ]
            stmt_s1 = stmt_tagger.tag(blocks)
            stmt_s2 = stmt_tagger.tag(blocks)
            if stmt_s1 != stmt_s2:
                errors.append(
                    f"{spec.name}: non-deterministic smoke prediction ({stmt_s1} vs {stmt_s2})"
                )

    elif spec.kind == "ref_geom_seg_gbm":
        manifest_path = snap / "geom_segmenter.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_kind = str((manifest.get("bundle") or {}).get("model_kind", "line_start_v1"))
        errors.extend(
            validate_gbm_manifest(
                manifest,
                label=spec.name,
                expected_feature_keys=geom_seg_expected_keys(model_kind),
                expected_classes=[0, 1],
            )
        )
        arrays = manifest.get("arrays")
        if isinstance(arrays, Mapping) and "file" in arrays and "sha256" in arrays:
            errors.extend(
                verify_checksum_map(
                    snap, {str(arrays["file"]): str(arrays["sha256"])}, label=spec.name
                )
            )
        if run_smoke and not errors:
            from bibr.extract.geom_segmenter import GeomSegmenter
            from bibr.extract.geom_tagger import _PROBE_LINES

            geom_seg = GeomSegmenter(str(manifest_path))
            ref_text = "\n".join(str(line["text"]) for line in _PROBE_LINES)
            gs1 = geom_seg.segment_spans(ref_text, _PROBE_LINES)
            gs2 = geom_seg.segment_spans(ref_text, _PROBE_LINES)
            if gs1 != gs2 or not gs1[0] or not (0.0 <= gs1[1] <= 1.0):
                errors.append(f"{spec.name}: invalid or non-deterministic smoke prediction")

    elif spec.kind == "ref_geom_tagger":
        tagger_manifest = json.loads((snap / "onnx" / "tagger.json").read_text(encoding="utf-8"))
        gate_manifest = json.loads((snap / "gate.json").read_text(encoding="utf-8"))
        errors.extend(validate_geom_tagger_manifest(tagger_manifest, gate_manifest))
        if not (snap / "onnx" / "tagger.onnx").is_file():
            errors.append(f"{spec.name}: onnx/tagger.onnx missing")
        if run_smoke and not errors:
            from bibr.extract.geom_tagger import _PROBE_LINES, GeomLineTagger

            geom_tagger = GeomLineTagger(snap, probe=True)
            ref_text = "\n".join(str(line["text"]) for line in _PROBE_LINES)
            gt1 = geom_tagger.segment_spans(ref_text, _PROBE_LINES)
            gt2 = geom_tagger.segment_spans(ref_text, _PROBE_LINES)
            if gt1 != gt2 or not gt1[0] or not (0.0 <= gt1[1] <= 1.0):
                errors.append(f"{spec.name}: invalid or non-deterministic smoke prediction")

    elif spec.kind == "ref_text_seg":
        onnx_dir = snap / "onnx"
        seg_manifest = json.loads((onnx_dir / "segmenter.json").read_text(encoding="utf-8"))
        model_manifest_path = snap / "bibr_model.json"
        model_manifest = (
            json.loads(model_manifest_path.read_text(encoding="utf-8"))
            if model_manifest_path.is_file()
            else None
        )
        errors.extend(validate_text_segmenter_manifest(seg_manifest, model_manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, seg_manifest, label=spec.name))
        if isinstance(model_manifest, Mapping) and isinstance(model_manifest.get("files"), list):
            cmap = {
                str(f["path"]): str(f["sha256"])
                for f in model_manifest["files"]
                if isinstance(f, Mapping) and "path" in f and "sha256" in f
            }
            smap = {
                str(f["path"]): int(f["bytes"])
                for f in model_manifest["files"]
                if isinstance(f, Mapping) and "path" in f and isinstance(f.get("bytes"), int)
            }
            errors.extend(verify_checksum_map(snap, cmap, label=spec.name, sizes=smap))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(seg_manifest.get("tokenizer_file", "tokenizer.json")),
                label=spec.name,
            )
        )
        if run_smoke and not errors:
            from bibr.extract.text_segmenter import _PROBE_TEXT, OnnxTextSegmenter

            text_seg = OnnxTextSegmenter(snap, probe=True)
            ts1 = text_seg.segment_text(_PROBE_TEXT)
            ts2 = text_seg.segment_text(_PROBE_TEXT)
            if ts1.starts != ts2.starts or ts1.segments != ts2.segments or len(ts1.segments) < 2:
                errors.append(
                    f"{spec.name}: invalid or non-deterministic smoke segments "
                    f"({ts1.starts} vs {ts2.starts})"
                )

    elif spec.kind == "ner_parser":
        onnx_dir = snap / "onnx"
        manifest = json.loads((onnx_dir / "bibr_onnx.json").read_text(encoding="utf-8"))
        errors.extend(validate_ner_parser_manifest(manifest))
        errors.extend(_verify_declared_bundle_files(onnx_dir, manifest, label=spec.name))
        errors.extend(
            _verify_tokenizer_loadable(
                onnx_dir / str(manifest.get("tokenizer_file", "tokenizer.json")), label=spec.name
            )
        )
        if run_smoke and not errors:
            from bibr.ner.parser_onnx import OnnxRefParser

            parser = OnnxRefParser(onnx_dir, device="cpu")
            parser.check_graph()
            ner_probe = ["Smith, J. A. (2020). Example study. Journal of Testing, 12(1), 1-10."]
            ner_p1 = parser.parse_batch(ner_probe)
            ner_p2 = parser.parse_batch(ner_probe)
            if ner_p1 != ner_p2 or not ner_p1 or not ner_p1[0].get("title"):
                errors.append(f"{spec.name}: invalid or non-deterministic smoke prediction")

    elif spec.kind == "formula_specialist":
        for fname in MFR_MODEL_FILES:
            fpath = snap / fname
            if not fpath.is_file() or fpath.stat().st_size <= 0:
                errors.append(f"{spec.name}: missing or empty file {fname}")
        errors.extend(_verify_tokenizer_loadable(snap / "tokenizer.json", label=spec.name))
        if run_smoke and not errors:
            from PIL import Image

            from bibr.ocr.formula_mfr import Pix2TextMfrRecognizer

            mfr = Pix2TextMfrRecognizer(
                model_id=str(snap), revision=None, device="cpu", max_tokens=24
            )
            try:
                if not mfr.loaded:
                    errors.append(f"{spec.name}: failed to load offline recognizer from {snap}")
                else:
                    mfr_img = Image.new("RGB", (128, 48), (255, 255, 255))
                    mfr_r1 = mfr.recognize(mfr_img, max_tokens=16)
                    mfr_r2 = mfr.recognize(mfr_img, max_tokens=16)
                    if mfr_r1 != mfr_r2:
                        errors.append(f"{spec.name}: non-deterministic smoke prediction")
            finally:
                mfr.unload()

    elif spec.kind == "table_specialist":
        model_path = snap / TSR_MODEL_FILE
        if not model_path.is_file() or model_path.stat().st_size <= 0:
            errors.append(f"{spec.name}: missing or empty weight file {TSR_MODEL_FILE}")
        if not sums_path.is_file():
            errors.append(f"{spec.name}: missing SHA256SUMS manifest")
        if run_smoke and not errors:
            from PIL import Image

            from bibr.ocr.table_tsr import TableRecognizer

            tsr = TableRecognizer(model_id=str(snap), revision=None, device="cpu")
            try:
                if not tsr.loaded:
                    errors.append(f"{spec.name}: failed to load offline TableRecognizer")
                else:
                    outputs = {o.name: o.shape for o in tsr._session.get_outputs()}
                    if outputs.get("logits", [None])[-1] != TSR_N_CLASSES:
                        errors.append(
                            f"{spec.name}: logits dim {outputs.get('logits')!r}, expected {TSR_N_CLASSES}"
                        )
                    tsr_img = Image.new("RGB", (128, 128), (255, 255, 255))
                    tsr_r1 = tsr.recognize(tsr_img)
                    tsr_r2 = tsr.recognize(tsr_img)
                    if tsr_r1 != tsr_r2:
                        errors.append(f"{spec.name}: non-deterministic smoke prediction")
            finally:
                tsr.unload()

    elif spec.kind == "sat_segmenter":
        cfg_path = snap / "config.json"
        onnx_path = snap / "model_optimized.onnx"
        if not cfg_path.is_file():
            errors.append(f"{spec.name}: config.json missing")
        if not onnx_path.is_file() or onnx_path.stat().st_size <= 0:
            errors.append(f"{spec.name}: model_optimized.onnx missing or empty")
        if not errors:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            errors.extend(validate_sat_segmenter_config(cfg))
            if run_smoke and not errors:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(onnx_path), opts, providers=["CPUExecutionProvider"]
                )
                id2label = cfg.get("id2label", {})
                feed = {
                    "input_ids": np.array([[0, 10, 20, 30, 2]], dtype=np.int64),
                    "attention_mask": np.ones((1, 5), dtype=np.float16),
                }
                (l1,) = sess.run(["logits"], feed)
                (l2,) = sess.run(["logits"], feed)
                a1, a2 = np.asarray(l1, dtype=np.float32), np.asarray(l2, dtype=np.float32)
                if a1.shape != (1, 5, len(id2label)):
                    errors.append(
                        f"{spec.name}: logits shape {a1.shape}, expected (1, 5, {len(id2label)})"
                    )
                elif not np.isfinite(a1).all() or not np.allclose(a1, a2, atol=0.0, rtol=0.0):
                    errors.append(f"{spec.name}: non-finite or non-deterministic smoke logits")
    else:
        errors.append(f"{spec.name}: unknown model kind {spec.kind!r}")

    gc.collect()
    return errors


def verify_front_tagger_bundle(
    settings: GlobalSettings | None = None,
    *,
    offline: bool = False,
) -> list[str]:
    """Fetch (or read from local HF cache) the pinned front-matter tagger manifest and validate."""
    from huggingface_hub import hf_hub_download

    s = settings if settings is not None else _default_settings()
    repo_id = s.ml.front_tagger_model_id
    rev = s.ml.front_tagger_revision
    if not repo_id or not rev:
        return ["front_tagger model_id or revision is unset"]
    try:
        manifest_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="onnx/bibr_onnx.json",
                revision=rev,
                local_files_only=offline,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return [f"could not load {repo_id}@{rev[:8]}/onnx/bibr_onnx.json: {exc}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return validate_front_tagger_manifest(manifest)


def verify_all_shipped_models(
    settings: GlobalSettings | None = None,
    *,
    offline: bool = False,
    run_smoke: bool = True,
    models: Sequence[str] | None = None,
) -> list[str]:
    """Verify manifests, checksums, labels, dims, templates, and smoke predictions across all shipped models."""
    s = settings if settings is not None else _default_settings()
    specs = shipped_model_specs(s)
    if models is not None:
        wanted = set(models)
        specs = tuple(spec for spec in specs if spec.name in wanted)
    errors: list[str] = []
    with _offline_env(offline):
        for spec in specs:
            try:
                errors.extend(_verify_one_model(spec, offline=offline, run_smoke=run_smoke))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{spec.name}: verification raised {type(exc).__name__}: {exc}")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--verify-manifests",
        action="store_true",
        help="Verify manifests, checksums, labels, dims, templates, and smoke predictions across all shipped models.",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Read model bundles only from the local Hugging Face cache (no network).",
    )
    ap.add_argument(
        "--no-smoke",
        action="store_true",
        help="Skip ONNX/GBM smoke inference (validate manifests, files, and checksums only).",
    )
    ap.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Optional model name(s) to restrict --verify-manifests checks.",
    )
    args = ap.parse_args(argv)

    errors = validate_static_pins()
    if args.verify_manifests:
        errors.extend(
            verify_all_shipped_models(
                offline=args.offline,
                run_smoke=not args.no_smoke,
                models=args.models,
            )
        )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.verify_manifests:
        n_checked = (
            len(args.models) if args.models else len(shipped_model_specs(_default_settings()))
        )
        print(f"model contracts OK ({n_checked} shipped models verified)")
    else:
        print("model contracts OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

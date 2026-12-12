#!/usr/bin/env python3
"""Verify pinned Hub model contracts, docs/dry-run parity, and ONNX bundle manifests.

Catches packaging/export regressions before a model pin reaches ``main`` — such as a
re-exported front-matter tagger whose ``max_length`` shrank below 4096 (truncating
two-page front matter mid-abstract), mismatched ``contract_version`` / ``bio_tags`` /
``feature_keys``, or a Hub pin missing its docs table row or dry-run size estimate.

Usage::

    uv run python scripts/check_model_contracts.py
    uv run python scripts/check_model_contracts.py --verify-manifests --offline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bibr.config import GlobalSettings  # noqa: E402
from bibr.front_tagger.contract import BIO_TAGS, CONTRACT_VERSION, FEATURE_KEYS  # noqa: E402
from bibr.local.cli.dry_run import _APPROX_MODEL_SIZES  # noqa: E402

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

#: Minimum acceptable sequence window for the 2-page front-matter tagger.
#: A shorter window (e.g. 1024) forces dense two-page headers and abstracts
#: across sliding windows without global title/author/abstract context.
MIN_FRONT_TAGGER_MAX_LENGTH = 4096


def validate_front_tagger_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return contract violations for a front-matter tagger ``bibr_onnx.json`` manifest."""
    errors: list[str] = []
    if manifest.get("contract_version") != CONTRACT_VERSION:
        errors.append(
            f"front_tagger contract_version={manifest.get('contract_version')!r}, "
            f"expected {CONTRACT_VERSION}"
        )
    max_length = manifest.get("max_length")
    if not isinstance(max_length, int) or max_length < MIN_FRONT_TAGGER_MAX_LENGTH:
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
    return errors


def _default_settings() -> GlobalSettings:
    """Construct GlobalSettings cleanly without ambient model env overrides."""
    return GlobalSettings(_env_file=None)


def pinned_onnx_table_entries(settings: GlobalSettings) -> list[tuple[str, str, str]]:
    """Return ``(doc_label, repo_id, revision)`` for every ONNX model listed in configuration.md."""
    return [
        ("Layout", settings.layout.onnx_model_id, settings.layout.onnx_revision),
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--verify-manifests",
        action="store_true",
        help="Also fetch/read pinned ONNX manifests from the HF Hub (or local cache with --offline).",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Read manifests only from the local Hugging Face cache (no network).",
    )
    args = ap.parse_args(argv)

    errors = validate_static_pins()
    if args.verify_manifests:
        errors.extend(verify_front_tagger_bundle(offline=args.offline))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("model contracts OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

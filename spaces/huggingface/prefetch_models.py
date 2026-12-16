"""Bake every pinned Standard-mode ONNX/GBM model into the Hugging Face cache.

Runs during Docker image build so the Hugging Face Space wakes up without
downloading ~1.5 GB of models and can run with ``HF_HUB_OFFLINE=1``.
"""

from __future__ import annotations

from huggingface_hub import snapshot_download

from bibr.config import GlobalSettings
from bibr.segmenter_base import materialize_hub_snapshot, resolve_wtpsplit_model


def prefetch_standard_models() -> None:
    """Download every model repository required by ``bibr --standard``."""
    settings = GlobalSettings()

    # Core ONNX/GBM models resolved from bibr's own pinned settings so this
    # build script never drifts from the installed bibr release.
    repos: list[tuple[str, str | None, list[str] | None]] = [
        (settings.layout.onnx_model_id, settings.layout.onnx_revision, None),
        (settings.ml.paper_classifier_model_id, settings.ml.paper_classifier_revision, None),
        (settings.ml.section_classifier_model_id, settings.ml.section_classifier_revision, None),
        (settings.NER_PARSER_CKPT, settings.NER_PARSER_REVISION, None),
        (settings.REF_GEOM_SEG_MODEL_ID, settings.REF_GEOM_SEG_REVISION, None),
        (settings.REF_GEOM_TAGGER_MODEL_ID, settings.REF_GEOM_TAGGER_REVISION, None),
        (settings.REF_TEXT_SEG_MODEL_ID, settings.REF_TEXT_SEG_REVISION, None),
        (settings.ml.front_role_model_id, settings.ml.front_role_revision, None),
        (settings.ml.statement_tagger_model_id, settings.ml.statement_tagger_revision, None),
        (settings.ml.front_tagger_model_id, settings.ml.front_tagger_revision, ["onnx/*"]),
        (
            settings.ocr.formula_specialist_model_id,
            settings.ocr.formula_specialist_revision,
            None,
        ),
        (
            settings.ocr.table_specialist_model_id,
            settings.ocr.table_specialist_revision,
            None,
        ),
    ]

    for repo_id, revision, allow_patterns in repos:
        if not repo_id:
            continue
        kwargs: dict[str, object] = {}
        if revision:
            kwargs["revision"] = revision
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        snapshot_download(repo_id, **kwargs)
        print(f"Cached {repo_id} ({revision or 'default'})", flush=True)

    resolved = resolve_wtpsplit_model(settings.WTPSPLIT_MODEL)
    if not resolved.is_local:
        materialize_hub_snapshot(resolved.repo_id, resolved.revision)
        print(f"Cached wtpsplit {resolved.repo_id} ({resolved.revision or 'default'})", flush=True)


if __name__ == "__main__":
    prefetch_standard_models()

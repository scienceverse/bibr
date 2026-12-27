"""Lazy reference model loading, reuse and release across pipelines."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import ModelOverrideError
from bibr.utils.locks import LOCAL_INFERENCE_LOCK
from bibr.utils.model_overrides import (
    is_model_override,
    override_load_error,
    record_model_load,
    setting_value,
    text_segmenter_conflict,
)
from bibr.utils.onnx_providers import OnnxCpuSettings
from bibr.utils.transient import is_transient_network_error

logger = logging.getLogger(__name__)

# One successful model per setting. Publish the key and model together so a
# reader can keep that pair across a concurrent switch or parser unload.
_LOADED: dict[str, tuple[tuple, Any]] = {}
_LOAD_LOCK = threading.Lock()
_GEOM_LOAD_FAILED_KEY: tuple | None = None


def _get_or_load(
    settings: GlobalSettings,
    env: str,
    key: tuple,
    load: Callable[[], Any],
    *,
    optional: bool = False,
) -> Any:
    """Return only the requested model. Failed switches leave the old entry usable."""
    global _GEOM_LOAD_FAILED_KEY
    cached = _LOADED.get(env)
    if cached is not None and cached[0] == key:
        return cached[1]

    # Parser construction shares the inference lock, always taken before the
    # loader lock. Hits (including concurrent CPU parsing) need neither.
    lock = LOCAL_INFERENCE_LOCK if env == "NER_PARSER_CKPT" else contextlib.nullcontext()
    with lock, _LOAD_LOCK:
        cached = _LOADED.get(env)
        if cached is not None and cached[0] == key:
            return cached[1]
        if env == "REF_GEOM_SEG_MODEL_ID" and key == _GEOM_LOAD_FAILED_KEY:
            return None
        try:
            model = load()
        except Exception as exc:
            # An explicit candidate never falls back to another model.
            if (strict := override_load_error(settings, env, exc)) is not None:
                raise strict from exc
            if not optional:
                raise
            # A missing default GBM or dependency fails on every paper. A
            # network error can recover, so let the next request retry it.
            if env == "REF_GEOM_SEG_MODEL_ID" and not is_transient_network_error(exc):
                _GEOM_LOAD_FAILED_KEY = key
            logger.warning("%s %s unavailable (%r); this paper runs without it", env, key[0], exc)
            return None
        _LOADED[env] = (key, model)
        return model


def _get_ner_segmenter(settings: GlobalSettings | None = None):
    """Lazy-load the CRF segmenter on the configured NER device."""
    settings = settings if settings is not None else snapshot_settings()
    path, device, revision = settings.NER_SEG_CKPT, settings.NER_DEVICE, settings.NER_SEG_REVISION

    def load():
        from bibr.ner.segmenter import RefSegmenter

        logger.info("loading NER segmenter: %s", path)
        return RefSegmenter(path, device=device, revision=revision)

    segmenter = _get_or_load(settings, "NER_SEG_CKPT", (path, device, revision), load)
    if is_model_override(settings, "NER_SEG_CKPT"):
        from bibr.ner.checkpoint import resolve_checkpoint

        record_model_load(
            settings, "NER_SEG_CKPT", lambda: [resolve_checkpoint(path, revision=revision)]
        )
    return segmenter


def _get_geom_segmenter(settings: GlobalSettings | None = None):
    """Cascade past an unavailable default, retrying transient failures."""
    settings = settings if settings is not None else snapshot_settings()
    key = (settings.REF_GEOM_SEG_MODEL_ID, settings.REF_GEOM_SEG_REVISION)
    path, revision = key

    def load():
        from bibr.extract.geom_segmenter import GeomSegmenter

        logger.info("loading geom segmenter: %s", path)
        return GeomSegmenter(path, revision=revision)

    segmenter = _get_or_load(settings, "REF_GEOM_SEG_MODEL_ID", key, load, optional=True)
    if segmenter is not None and is_model_override(settings, "REF_GEOM_SEG_MODEL_ID"):
        record_model_load(settings, "REF_GEOM_SEG_MODEL_ID", [segmenter.path])
    return segmenter


def _optional_segmenter(settings: GlobalSettings, env: str, factory: Callable):
    """Load an optional ONNX segmenter, probing only explicit candidates."""
    path, revision = setting_value(settings, env)
    if path is None:
        return None
    if env == "REF_TEXT_SEG_MODEL_ID" and (conflict := text_segmenter_conflict(settings)):
        raise ModelOverrideError(conflict)

    def load():
        logger.info("loading %s: %s", env, path)
        return factory(path, revision, probe=is_model_override(settings, env))

    segmenter = _get_or_load(settings, env, (path, revision), load, optional=True)
    if segmenter is not None:
        record_model_load(settings, env, segmenter.files)
    return segmenter


def _get_geom_tagger(settings: GlobalSettings | None = None):
    """The geometry line tagger, or None when disabled or unavailable."""
    from bibr.extract.geom_tagger import GeomLineTagger

    return _optional_segmenter(
        settings if settings is not None else snapshot_settings(),
        "REF_GEOM_TAGGER_MODEL_ID",
        GeomLineTagger,
    )


def _get_text_segmenter(settings: GlobalSettings | None = None):
    """The text segmenter, or None when disabled or unavailable."""
    from bibr.extract.text_segmenter import OnnxTextSegmenter

    return _optional_segmenter(
        settings if settings is not None else snapshot_settings(),
        "REF_TEXT_SEG_MODEL_ID",
        OnnxTextSegmenter,
    )


def _get_ner_parser(settings: GlobalSettings | None = None, memory_mode: str | None = None):
    """Reuse a parser only for the same checkpoint, device and runtime options."""
    from bibr.ner.runtime import load_ref_parser

    settings = settings if settings is not None else snapshot_settings()
    device = resolve_ner_device(settings, memory_mode)
    path, revision = settings.NER_PARSER_CKPT, settings.NER_PARSER_REVISION
    cpu_settings = OnnxCpuSettings.from_ml(settings.ml)
    # Cache by requested runtime. A switch must run the full availability
    # checks, even for an ONNX-only bundle under an explicit torch request.
    key = (
        path,
        revision,
        device,
        settings.NER_PARSER_ENCODER,
        settings.NER_PARSER_ENCODER_REVISION,
        settings.ml.runtime,
        cpu_settings,
    )

    def load():
        logger.info("loading NER parser: %s", path)
        return load_ref_parser(
            path, device=device, revision=revision, settings=settings, cpu_settings=cpu_settings
        )

    parser = _get_or_load(settings, "NER_PARSER_CKPT", key, load)
    if is_model_override(settings, "NER_PARSER_CKPT"):
        record_model_load(settings, "NER_PARSER_CKPT", lambda: _parser_files(parser, settings))
    return parser


def _parser_files(parser, settings: GlobalSettings) -> list:
    """The files a loaded reference parser was read from (its ONNX bundle, or the checkpoint)."""
    bundle_dir = getattr(parser, "bundle_dir", None)
    if bundle_dir is not None:
        from bibr.utils.model_overrides import onnx_bundle_files

        return onnx_bundle_files(bundle_dir)
    from bibr.ner.checkpoint import resolve_checkpoint

    return [resolve_checkpoint(settings.NER_PARSER_CKPT, revision=settings.NER_PARSER_REVISION)]


def resolve_ner_device(settings: GlobalSettings, memory_mode: str | None = None) -> str | None:
    """Device for the NER reference parser.

    An explicit ``NER_DEVICE`` always wins. Otherwise aggressive memory mode
    forces ``"cpu"``, mirroring the classifier device policy in
    ``choose_classifier_device``: the ~1 GB parser must not pin VRAM (or an
    unbounded CUDA arena) that aggressive mode reserved for the OCR/LLM
    handoff. ``None`` keeps the previous auto behavior (CUDA when available).
    """
    if "NER_DEVICE" in settings.model_fields_set:
        return settings.NER_DEVICE
    mode = memory_mode if memory_mode is not None else settings.pipeline.memory_mode
    if mode == "aggressive":
        return "cpu"
    return settings.NER_DEVICE


def ner_parser_loaded() -> bool:
    """Whether a reference parser is cached."""
    return "NER_PARSER_CKPT" in _LOADED


def unload_ner_parser() -> None:
    """Release the pipeline's parser reference without closing in-flight sessions.

    Aggressive mode calls this after post-parse so the ~1 GB parser need
    not stay resident during OCR and LLM work on the next chunk.
    """
    with _LOAD_LOCK:
        _LOADED.pop("NER_PARSER_CKPT", None)
    logger.info("NER parser unloaded")


def unload_all_ref_models() -> None:
    """Release all cached reference models (parser, text/geom segmenters, line tagger).

    Called during aggressive-mode teardown so optional reference models such as
    ``REF_TEXT_SEG_MODEL_ID`` and ``REF_GEOM_TAGGER_MODEL_ID`` do not stay
    pinned in ``_LOADED`` after ``close_models()``.
    """
    with _LOAD_LOCK:
        _LOADED.clear()
    logger.info("All cached reference models unloaded")

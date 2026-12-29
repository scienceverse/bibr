"""Opt-in disk cache for OCR stage output (``bibr.pipeline.stages.ocr``).

Keyed on the content SHA-256 + page range + OCR backend/model + every setting that
shapes the cached artifacts + the bibr version + a format-version constant.
The key cannot see code changes between releases: when comparing source
revisions that touch rendering, layout, native text or OCR, use a fresh
``CACHE_OCR_DIR`` per revision. A complete entry
contains OCR regions plus the native-PDF artifacts needed by parsing, so the
local pipeline can skip render, layout, native analysis, OCR model load, and
inference entirely. Off by default (``CACHE_OCR``). Corrupt/unreadable entries
are treated as a miss and deleted, never an error.

Values are JSON — ``OcrRegionResult`` is a flat dataclass whose only
image-derived field (``image_b64``) is already a base64 string, so the region
list round-trips through ``to_dict``/``from_dict`` with no binary payload.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from bibr.ocr.profiles import (
    PADDLE_TABLE_RECOVERY_MAX_TOKENS,
    OcrRuntimeIdentity,
    resolve_ocr_profile,
)
from bibr.ocr.types import OcrRegionResult
from bibr.processing_warnings import ProcessingWarning

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.pipeline.context import RunConfig
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)

# Version 9 preserves OCR completion evidence and warnings. Earlier bundles
# cannot distinguish failed pages from empty pages, so invalidate them.
# Version 10 stores the warnings as ``{code, message}`` objects.
# Version 11 adds the page text lines and URI links the reference line stream
# reads; an older bundle would silently run the stream without them.
# Version 12: native-text spacing + page box. Bundles store the regions after
# the native-text fill, which now places spaces against the glyph before them
# and maps regions through the page box pdfium renders.
# Version 13: diagonal watermark text is removed before the native-text fill
# (the regions change), and the page inspection records the removed strings.
# Version 14: the native-text fill repairs missing word spaces and generated
# mid-line breaks from the glyph positions.
# Version 15: manuscript line numbers are removed before the native-text fill.
# Version 16: the native-text fill composes spacing accents with their letters.
# Version 17: line numbers are removed only from documents numbered on at least
# two pages, and not when text lies further out than the numbers.
# Version 18: no spaces inside links, more spacing accents, and line numbers
# only from documents numbered on 40% of their pages with text.
# Version 19: link runs end before a bracket after punctuation, and a line break
# keeps its space after a dot or hyphen outside links.
# Version 20: the link check vetoes a space only inside the link itself.
# Version 21: a link broken inside keeps no space, and CJK punctuation takes none.
# Version 22: a line-end hyphen next to a digit is kept, Cyrillic wraps consult
# the Ukrainian lexicon, a short line may carry a few unmapped glyphs, and a page
# whose generated spaces lie out of place has them put after their glyph.
# Version 24 keeps inline styles on composed accents and fills the
# remaining regions on pages where those styles previously raised.
# Version 25 stores visible labels and nearby text on PDF URI annotations.
# Version 26 preserves both regions' styles and geometry across dehyphenation.
# Version 27 reads the signs of math fonts that number their glyphs, and no longer
# drops a glyph with no character at code 2 as a hyphen.
# Version 28 keeps a caption's label line that its layout box cuts off.
# Version 29 reads the letters of math fonts as plain letters, false ones corrected.
# Version 30 keeps the two ones of "11" together in table cells, and the points of a last row.
# Version 31 settles line-end hyphens by the words of the whole document, reads the
# signs of more publishers' math fonts, and reads the lines of a page turned by /Rotate
# as the page is shown.
# Version 32 keeps the type each heading is set in.
# Version 33 also removes line numbers that are drawn one digit at a time.
# Version 34 keeps the title of a table caption that is printed up the page.
# Version 35 reads the ligatures of Calibri in files of Microsoft's PDF printer.
# Version 36 reads a printed line once where two text boxes overlap (35 is that of #402).
# Version 37 reads printed lines that no text box holds (35 is that of #402, 36 of #412).
# Versions 38..40 are reserved for concurrent WIP branches (lost-headings, words-in-pieces,
# printed-contacts). Version 41 invalidates caches written before the audit-2 integrated build.
# Version 42 invalidates caches written before the final audit-2 OCR/TSR fidelity, rotation,
# and reference-geometry fixes.
# Version 43 invalidates caches written before the scientific-notation text-layer fixes
# (zero-ink U+00AD soft hyphens, raised U+2010/U+2011 exponent dashes, and generated spaces
# inside raised negative exponents).
# Version 44 invalidates caches written before encoding geometry-verified raised signed
# powers of ten as Unicode superscripts in native plain text (e.g. "10⁻⁶").
# Version 45 invalidates caches written before restricting SUP-tag stripping to 10-exponents
# and routing all native regions with U+00AD through inked soft-hyphen preservation.
# Version 46 reconciles words-in-pieces (#419), captions-from-text-layer (#420), and
# post-audit-2 OCR/text-layer PRs into dev.
# Version 47 keeps the text of pages that were taken for scans because only the boxes beside
# a table or inside a figure had none, and the order of the letters in tables on wide pages.
_CACHE_FORMAT_VERSION = 48

# Owner-only, as the LLM response cache: entries hold the text of papers that
# may be unpublished. The umask can only narrow these.
_DIR_MODE = 0o700
_FILE_MODE = 0o600


def _effective_settings(settings: GlobalSettings | None) -> GlobalSettings:
    if settings is not None:
        return settings
    from bibr.config import snapshot_settings

    return snapshot_settings()


def is_enabled(settings: GlobalSettings | None = None) -> bool:
    """Whether the OCR disk cache is turned on (``CACHE_OCR``)."""
    return _effective_settings(settings).cache.ocr


def cache_dir(settings: GlobalSettings | None = None) -> Path:
    """Resolve the cache directory: ``CACHE_OCR_DIR`` else ``$XDG_CACHE_HOME``/~."""
    configured = _effective_settings(settings).cache.ocr_dir
    if configured:
        return Path(configured).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "bibr" / "ocr"


def _include_figures(cfg: RunConfig, settings: GlobalSettings) -> bool:
    return cfg.include_figures if cfg.include_figures is not None else settings.FIGURE_IMAGES


def _effective_ref_seg(cfg: RunConfig, settings: GlobalSettings) -> str:
    from bibr.extract.ref_extractor import _resolve_ref_strategies

    return _resolve_ref_strategies(cfg.ref_seg_strategy, settings=settings)[0]


def _key(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    settings: GlobalSettings | None = None,
) -> str:
    effective = _effective_settings(settings)
    layout = effective.layout
    if identity.profile is None:
        # The text-layer backend runs no model: its normalizer version names
        # its reading rules, and a fixed profile keeps the other parts stable.
        from bibr.ocr.profiles import GLM_PROFILE

        profile = GLM_PROFILE
    else:
        profile = resolve_ocr_profile(
            explicit=identity.profile,
            backend=identity.backend,
            model=identity.model,
            max_tokens=effective.ocr.generation_max_tokens,
            temperature=effective.ocr.generation_temperature,
        )
    request = profile.request
    # The incomplete-table retry re-runs truncated Paddle tables at this
    # higher budget, but only on the transports that run it (the paddle-*
    # local clients and serve-http share one recovery helper). A Paddle
    # profile behind any other backend (glm-http, cloud vision) never
    # retries, so its key must not claim the recovery shaped its artifacts.
    runs_table_recovery = identity.profile == "paddle" and (
        identity.backend == "serve-http" or identity.backend.startswith("paddle")
    )
    table_recovery_limit = PADDLE_TABLE_RECOVERY_MAX_TOKENS if runs_table_recovery else 0
    from bibr import __version__
    from bibr.config import OcrOptions
    from bibr.document.model import HIDDEN_TEXT_RULE
    from bibr.ocr.native_text import FURNITURE_ROUTE_RULE
    from bibr.ocr.registry import TEXT_LAYER_BACKEND

    default_min_success_rate = OcrOptions.model_fields["min_success_rate"].default

    include_figures = _include_figures(cfg, effective)
    effective_dpi = layout.dpi
    if (
        identity.backend == TEXT_LAYER_BACKEND
        and not include_figures
        and layout.text_layer_dpi is not None
        and not getattr(effective.ocr, "consensus_backend", None)
    ):
        effective_dpi = min(layout.dpi, layout.text_layer_dpi)

    parts = [
        str(_CACHE_FORMAT_VERSION),
        # A release can change how the cached artifacts are produced without
        # anyone bumping _CACHE_FORMAT_VERSION; never reuse another release's.
        f"bibr={__version__}",
        # The full content hash: a serve deployment can share this cache
        # between callers, and the 64-bit file_hash can be collided on purpose.
        fs.content_sha256 or fs.file_hash or "",
        "" if cfg.start_page is None else str(cfg.start_page),
        "" if cfg.end_page is None else str(cfg.end_page),
        identity.backend,
        cfg.ocr_url or "",
        identity.model,
        identity.profile or "",
        identity.normalizer_version,
        f"generation_max_tokens_text={request.max_tokens_for('text')}",
        f"generation_max_tokens_table={request.max_tokens_for('table')}",
        f"generation_max_tokens_formula={request.max_tokens_for('formula')}",
        f"paddle_table_recovery_max_tokens={table_recovery_limit}",
        f"generation_temperature={request.temperature}",
        # Region-crop resize budget. Sits beside the layout render knobs below
        # for the same reason: it decides which pixels reach the model, so a
        # change to it invalidates every cached OCR result.
        f"image_geometry={profile.image.cache_fingerprint()}",
        "figures=1" if include_figures else "figures=0",
        f"dpi={effective_dpi}",
        f"max_render_pixels={layout.max_render_pixels}",
        f"max_render_dimension={layout.max_render_dimension}",
        f"detection_threshold={layout.detection_threshold}",
        f"v4_text_rescue_threshold={layout.v4_text_rescue_threshold}",
        f"nms_iou_same={layout.nms_iou_same}",
        f"nms_iou_diff={layout.nms_iou_diff}",
        f"large_image_area_landscape={layout.large_image_area_landscape}",
        f"large_image_area_portrait={layout.large_image_area_portrait}",
        f"section_classification_score={layout.section_classification_score}",
        f"containment_threshold={layout.containment_threshold}",
        f"overlap_resolver={layout.overlap_resolver}",
        f"read_order_fallback={layout.read_order_fallback}",
        f"max_pages={effective.pipeline.max_pages}",
        f"native_text={int(effective.ocr.native_text_enabled)}",
        f"native_text_min_chars={effective.ocr.native_text_min_chars}",
        f"native_text_min_printable_ratio={effective.ocr.native_text_min_printable_ratio}",
        # With headers and footers on, their routing (right-to-left text, the
        # first-page masthead, scanned and mostly invisible pages, edge cuts)
        # decides which of them the cached regions hold as text-layer text.
        "native_text_header_footer="
        + (f"1:{FURNITURE_ROUTE_RULE}" if effective.ocr.native_text_header_footer else "0"),
        # The hidden-text strip decides which text-layer glyphs exist at all.
        f"native_text_hidden={HIDDEN_TEXT_RULE}",
        "native_text_reject_invisible_layer="
        f"{int(effective.ocr.native_text_reject_invisible_layer)}",
        # Unset adds nothing (off adds its own part below).
        *(
            ["text_layer_read_ocr_layer=1"]
            if effective.ocr.text_layer_read_ocr_layer is True
            else []
        ),
        # With the option unset, the text-layer route reads a scan's OCR layer
        # only when the refusal threshold would refuse the file, so the
        # threshold decides what the regions hold. The default adds nothing.
        *(
            [f"text_layer_ocr_layer_fallback_rate={effective.ocr.min_success_rate}"]
            if identity.backend == TEXT_LAYER_BACKEND
            and effective.ocr.text_layer_read_ocr_layer is None
            and effective.ocr.min_success_rate != default_min_success_rate
            else []
        ),
        # Off, that scan is refused: it must not be served the layer read an
        # unset run stored.
        *(
            ["text_layer_read_ocr_layer=0"]
            if identity.backend == TEXT_LAYER_BACKEND
            and effective.ocr.text_layer_read_ocr_layer is False
            else []
        ),
        f"outline_headings={int(effective.pipeline.outline_headings)}",
        f"ref_seg={_effective_ref_seg(cfg, effective)}",
        # Which *weights* produced the cached artifacts. A complete entry lets
        # the pipeline skip layout detection and OCR inference outright, so the
        # pins that select those models decide its contents as surely as the
        # tuning knobs above do — and unlike the knobs, a model swap changes
        # every region in the bundle.
        #
        # ``identity.model`` does not cover this. For every served backend it
        # is the *alias* ("paddle-ocr-vl-1.8"), which is what the vLLM server
        # is launched with under `--served-model-name` while `--revision` takes
        # the pin below; the alias is unchanged by a re-pin.
        f"layout_model_id={layout.model_id}",
        f"layout_model_revision={layout.model_revision}",
        # The ONNX bundle is a separate artifact: a V3 -> V4 switch can move
        # only this pair while the torch pin stays put. ML_RUNTIME picks which
        # of the two pairs runs, so the two runtimes never share an entry.
        f"layout_onnx_model_id={layout.onnx_model_id}",
        f"layout_onnx_revision={layout.onnx_revision}",
        f"ml_runtime={effective.ml.runtime}",
        f"ocr_paddle_model={effective.ocr.paddle_model}",
        f"ocr_paddle_revision={effective.ocr.paddle_revision}",
    ]
    # Appended only when on, so existing cache entries (flag off) keep their keys.
    if effective.ocr.native_text_formula_number:
        parts.append("native_text_formula_number=1")
    # Display-formula specialist in text-layer mode rewrites standalone display
    # formula regions from plain text into LaTeX.
    if (
        identity.backend == TEXT_LAYER_BACKEND
        and getattr(effective.ocr, "formula_specialist", "off") == "auto"
    ):
        from bibr.ocr.formula_mfr import (
            MFR_DEFAULT_MODEL_ID,
            MFR_DEFAULT_REVISION,
            MFR_NORMALIZER_VERSION,
        )

        mfr_id = getattr(effective.ocr, "formula_specialist_model_id", MFR_DEFAULT_MODEL_ID)
        mfr_rev = getattr(effective.ocr, "formula_specialist_revision", MFR_DEFAULT_REVISION)
        mfr_max = getattr(effective.ocr, "formula_specialist_max_tokens", 512)
        parts.append(
            f"formula_specialist={effective.ocr.formula_specialist}:"
            f"{mfr_id}@{mfr_rev}:{mfr_max}:{MFR_NORMALIZER_VERSION}"
        )
    # Table-structure specialist in text-layer mode refines rebuilt table regions.
    if (
        identity.backend == TEXT_LAYER_BACKEND
        and getattr(effective.ocr, "table_specialist", "off") == "auto"
    ):
        from bibr.ocr.table_tsr import (
            TSR_DEFAULT_MODEL_ID,
            TSR_DEFAULT_REVISION,
            TSR_NORMALIZER_VERSION,
        )

        tsr_id = getattr(effective.ocr, "table_specialist_model_id", TSR_DEFAULT_MODEL_ID)
        tsr_rev = getattr(effective.ocr, "table_specialist_revision", TSR_DEFAULT_REVISION)
        parts.append(
            f"table_specialist={effective.ocr.table_specialist}:"
            f"{tsr_id}@{tsr_rev}:{TSR_NORMALIZER_VERSION}"
        )
    # Scan-path consensus rewrites scanned regions. Appended only when it is
    # on, so turning it on does not invalidate the entries of runs without it.
    if effective.ocr.consensus_backend:
        from bibr.scan.consensus import identity as consensus_identity

        parts.append(f"ocr_consensus={consensus_identity(effective)}")
    # Non-default OCR image/crop knobs affect the pixels sent to the model or
    # the layout render resolution; append only when active/non-default so
    # untouched backends keep stable keys.
    if identity.backend != TEXT_LAYER_BACKEND:
        from bibr.ocr.crop_render import LAZY_CROP_BACKENDS

        image_fmt = getattr(effective.ocr, "image_format", "png")
        if image_fmt != "png":
            parts.append(f"ocr_image_format={image_fmt}")
        if getattr(effective.ocr, "font_scaled_table_dpi", False) is True:
            parts.append("ocr_font_scaled_table_dpi=1")
        if getattr(effective.ocr, "project_pdf_text_on_tables", False) is True:
            parts.append("ocr_project_pdf_text_on_tables=1")
        if getattr(effective.ocr, "ground_formulas", False) is True:
            parts.append("ocr_ground_formulas=1")
        if getattr(effective.ocr, "hybrid_text_layer", False) is True:
            parts.append("ocr_hybrid_text_layer=1")
            if getattr(effective.ocr, "table_specialist", "off") == "auto":
                from bibr.ocr.table_tsr import (
                    TSR_DEFAULT_MODEL_ID,
                    TSR_DEFAULT_REVISION,
                    TSR_NORMALIZER_VERSION,
                )

                tsr_id = getattr(effective.ocr, "table_specialist_model_id", TSR_DEFAULT_MODEL_ID)
                tsr_rev = getattr(effective.ocr, "table_specialist_revision", TSR_DEFAULT_REVISION)
                parts.append(
                    f"hybrid_table_specialist={effective.ocr.table_specialist}:"
                    f"{tsr_id}@{tsr_rev}:{TSR_NORMALIZER_VERSION}"
                )
        tl_dpi = layout.text_layer_dpi
        if (
            getattr(effective.ocr, "lazy_crop_render", False) is True
            and effective.ocr.native_text_enabled is True
            and not include_figures
            and not effective.ocr.consensus_backend
            and isinstance(tl_dpi, int)
            and not isinstance(tl_dpi, bool)
            and 0 < tl_dpi < layout.dpi
            and (identity.backend in LAZY_CROP_BACKENDS or bool(cfg.ocr_url))
        ):
            parts.append(f"lazy_crop_layout_dpi={tl_dpi}")
    raw = "\x1f".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _path(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    settings: GlobalSettings | None = None,
) -> Path:
    effective = _effective_settings(settings)
    return cache_dir(effective) / f"{_key(fs, cfg, identity, effective)}.json"


def _read_payload(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    settings: GlobalSettings | None = None,
) -> dict | None:
    if not fs.file_hash:
        return None
    path = _path(fs, cfg, identity, settings)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != _CACHE_FORMAT_VERSION:
            raise ValueError("cache format version mismatch")
        return payload
    except Exception as e:  # noqa: BLE001 — any bad entry is a miss, not an error
        logger.info("OCR cache entry unreadable (%s); treating as miss", e)
        path.unlink(missing_ok=True)
        return None


def _decode_regions(payload: dict) -> list[list[OcrRegionResult]]:
    return [[OcrRegionResult.from_dict(d) for d in page] for page in payload["regions"]]


def _decode_quality(payload: dict) -> tuple[int, int, list[ProcessingWarning]]:
    evidence = payload["ocr_quality"]
    attempted, failed = evidence["pages_attempted"], evidence["pages_failed"]
    warnings = evidence["warnings"]
    if type(attempted) is not int or type(failed) is not int or not 0 <= failed <= attempted:
        raise ValueError("invalid OCR page completion evidence")
    if not isinstance(warnings, list):
        raise ValueError("invalid OCR warnings")
    return attempted, failed, [ProcessingWarning.from_dict(w) for w in warnings]


def _restore_quality(fs: FileState, quality: tuple[int, int, list[ProcessingWarning]]) -> None:
    fs.ocr_pages_attempted, fs.ocr_pages_failed, warnings = quality
    fs.warnings = list(dict.fromkeys([*fs.warnings, *warnings]))


def load(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    settings: GlobalSettings | None = None,
) -> list[list[OcrRegionResult]] | None:
    """Return cached regions and restore completion evidence, or miss with None."""
    effective = _effective_settings(settings)
    payload = _read_payload(fs, cfg, identity, effective)
    if payload is None:
        return None
    try:
        regions = _decode_regions(payload)
        quality = _decode_quality(payload)
    except Exception as e:  # noqa: BLE001 — any bad entry is a miss, not an error
        logger.info("OCR cache entry unreadable (%s); treating as miss", e)
        _path(fs, cfg, identity, effective).unlink(missing_ok=True)
        return None
    _restore_quality(fs, quality)
    return regions


def load_bundle(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    settings: GlobalSettings | None = None,
) -> bool:
    """Restore every pre-parse artifact into *fs* on a complete cache hit."""
    effective = _effective_settings(settings)
    payload = _read_payload(fs, cfg, identity, effective)
    if payload is None:
        return False
    try:
        artifacts = payload["artifacts"]
        native_metadata = artifacts["native_metadata"]
        ref_line_geometry = artifacts["ref_line_geometry"]
        ref_page_lines = artifacts["ref_page_lines"]
        pdf_uri_links = artifacts["pdf_uri_links"]
        outline_data = artifacts["pdf_outline"]
        inspection_data = artifacts.get("pdf_inspection")
        if outline_data is None:
            pdf_outline = None
        else:
            from bibr.input.pdf_outline import OutlineItem

            pdf_outline = [OutlineItem(**item) for item in outline_data]
        regions = _decode_regions(payload)
        quality = _decode_quality(payload)
        from bibr.ocr.pdf_inspection import inspection_from_dict

        pdf_inspection = inspection_from_dict(
            inspection_data,
            metadata=native_metadata,
            outline=pdf_outline,
            reference_lines=ref_line_geometry,
        )
    except Exception as e:  # noqa: BLE001 — any bad entry is a miss, not an error
        logger.info("OCR cache bundle unreadable (%s); treating as miss", e)
        _path(fs, cfg, identity, effective).unlink(missing_ok=True)
        return False

    # Publish only after the entire payload validates, so a corrupt entry can
    # never leave partially-restored state behind.
    fs.ocr_regions = regions
    fs.native_metadata = native_metadata
    fs.ref_line_geometry = ref_line_geometry
    fs.ref_page_lines = ref_page_lines
    fs.pdf_uri_links = pdf_uri_links
    fs.pdf_outline = pdf_outline
    fs.pdf_inspection = pdf_inspection
    _restore_quality(fs, quality)
    return True


def store(
    fs: FileState,
    cfg: RunConfig,
    identity: OcrRuntimeIdentity,
    regions: list[list[OcrRegionResult]],
    settings: GlobalSettings | None = None,
) -> None:
    """Atomically write OCR and native-PDF artifacts (best-effort)."""
    if not fs.file_hash:
        return
    path = _path(fs, cfg, identity, settings)
    payload = {
        "version": _CACHE_FORMAT_VERSION,
        "regions": [[r.to_dict() for r in page] for page in regions],
        "ocr_quality": {
            "pages_attempted": fs.ocr_pages_attempted,
            "pages_failed": fs.ocr_pages_failed,
            "warnings": [w.to_dict() for w in fs.warnings],
        },
        "artifacts": {
            "native_metadata": fs.native_metadata,
            "ref_line_geometry": fs.ref_line_geometry,
            "ref_page_lines": fs.ref_page_lines,
            "pdf_uri_links": fs.pdf_uri_links,
            "pdf_outline": (
                [asdict(item) for item in fs.pdf_outline] if fs.pdf_outline is not None else None
            ),
            "pdf_inspection": _inspection_payload(fs),
        },
    }
    try:
        path.parent.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
        data = json.dumps(payload)
        tmp = path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        logger.info("OCR cache write failed (%s); continuing uncached", e)
        if "tmp" in locals():
            tmp.unlink(missing_ok=True)


def _inspection_payload(fs: FileState) -> dict | None:
    from bibr.ocr.pdf_inspection import inspection_to_dict

    return inspection_to_dict(fs.pdf_inspection)

"""Pipeline context carrying per-run state shared across stages."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.pipeline.progress import ProgressTracker
    from bibr.pipeline.resources import ResourceManager
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)

ConsolidationMode = Literal["off", "fill", "replace"]
FigureExtractTier = Literal["off", "meta"]
MemoryMode = Literal["aggressive", "balanced", "keep_all"]
RunMode = Literal["standard", "xl"]
RefParseStrategy = Literal["ner", "llm", "llm-chunked", "ref-llm", "off"]
RefSegStrategy = Literal["geom", "region", "llm", "crf"]

# The stage after which the document layer's glyph columns are freed: the last
# stage whose ``requires`` names ``doc_layer`` (a test holds the two together).
LAYER_COLUMNS_FREED_AFTER = "extract"

_figure_tier_warned = False


def _warn_figure_tier_inert(tier: FigureExtractTier) -> None:
    """Warn once per process that a non-``off`` figure tier does nothing.

    ``FigureOptions`` documents a vision-LLM stage that attaches
    ``figure[].analysis``, and the whole config surface for it exists
    (``FIG_MODEL``, ``FIG_MAX_FIGURES``, ...) — but no stage reads any of it.
    Accepting ``FIG_EXTRACT=meta`` and producing no ``analysis`` looked like a
    silent extraction failure; say so instead.
    """
    global _figure_tier_warned
    if _figure_tier_warned:
        return
    _figure_tier_warned = True
    logger.warning(
        "Figure extraction tier %r is configured but not implemented — no "
        "figure analysis is produced. Unset FIG_EXTRACT / figure_extract to "
        "silence this.",
        tier,
    )


def _default_settings_snapshot() -> GlobalSettings:
    """Keep direct context construction isolated without eagerly loading config."""
    from bibr.config import snapshot_settings

    return snapshot_settings()


@dataclass
class RunConfig:
    """Per-chunk run parameters (immutable within a chunk)."""

    memory_mode: MemoryMode = "balanced"
    ocr_backend: str = "paddle"
    ocr_url: str | None = None
    ocr_model: str | None = None
    ocr_profile: str | None = None
    device: str | None = None
    crossref: bool | None = None
    """Crossref/resolver reference enrichment for this run. ``None`` follows
    ``Settings.crossref.enrich`` (off by default); ``True`` forces it on and
    ``False`` forces it off regardless of the setting. Resolve through
    :meth:`enrichment_enabled` rather than reading the field directly."""
    equations: bool = True
    start_page: int | None = None
    end_page: int | None = None
    llm_backend: str = "cloud"
    include_figures: bool | None = None
    """Emit base64 figure images. ``None`` means fall back to ``Settings.FIGURE_IMAGES``."""
    figure_extract: FigureExtractTier | None = None
    """Figure-analysis tier. ``None`` defers to ``Settings.fig.extract``."""
    include_regions: bool = False
    """Emit the ``extraction.regions`` debug payload (per-region layout: bbox,
    font, content, etc.). Off by default — the field is large and not
    consumed by standard downstream consumers like Metacheck."""
    include_region_meta: bool = False
    """Emit the per-text underscore region metadata (``_bbox_2d``,
    ``_font_size``, ``_region_type``, …; v4 training features). Off by
    default — ≈19% of output bytes and, like ``extraction.regions``, not
    part of the Metacheck-facing API."""
    include_diagnostics: bool = False
    """Emit verbose per-candidate stage receipts (``citation_linking``,
    ``caption_assignment``, ``reference_yield``, ``identity.receipt``).
    Off by default in v13.0 to keep standard exports compact and fast."""
    no_llm: bool = False
    """When True, skip all LLM-driven steps (section classification fallback,
    implicit section detection, metadata extraction, equation extraction,
    citation linking) and Crossref enrichment. Produces structural output
    only — intended for training-data preprocessing."""
    mode: RunMode = "xl"
    """Resolved run mode. ``"standard"`` makes no LLM call: the pipeline runs on
    the :func:`~bibr.run_mode.standard_settings` overlay, with the front-matter
    tagger reading the title, authors and abstract. ``"xl"`` uses the configured
    LLM. ``"auto"`` never reaches a run — :func:`~bibr.run_mode.resolve_mode`
    turns it into one of these two."""
    consolidate: ConsolidationMode | None = None
    """Per-run consolidation mode ("off"/"fill"/"replace"). ``None`` defers
    to ``Settings.crossref.consolidate``."""
    ref_seg_strategy: RefSegStrategy | None = None
    """Per-run reference segmentation strategy ("geom"/"llm"/"crf").
    ``None`` defers to ``Settings.REF_SEG_STRATEGY``."""
    ref_parse_strategy: RefParseStrategy | None = None
    """Per-run reference parse strategy. ``None`` defers to ``REF_PARSE_STRATEGY``."""

    @property
    def skips_llm(self) -> bool:
        """True when this run makes no LLM call: standard mode, or ``no_llm``."""
        return self.no_llm or self.mode == "standard"

    def effective_settings(self, settings: GlobalSettings) -> GlobalSettings:
        """Apply the run's mode before selecting models or resolving request defaults.

        A structure-only run skips the standard overlay, including its front tagger.
        The base settings can be shared by standard and XL requests on one worker.
        """
        if self.mode != "standard" or self.no_llm:
            return settings
        from bibr.run_mode import standard_settings

        return standard_settings(settings)

    def reference_strategies(self, settings: GlobalSettings) -> tuple[str, str]:
        """Resolve this run's overrides against its mode-specific settings."""
        from bibr.run_mode import resolve_ref_strategies

        return resolve_ref_strategies(
            self.ref_seg_strategy,
            self.ref_parse_strategy,
            settings=settings,
            llm_skipped=self.skips_llm,
        )

    def enrichment_enabled(self, settings: GlobalSettings) -> bool:
        """Whether Crossref/resolver reference enrichment runs for this chunk.

        Tri-state resolution of :attr:`crossref`: an explicit ``True``/``False``
        wins, ``None`` defers to ``settings.crossref.enrich``. ``no_llm`` runs
        never enrich (there are no LLM-parsed references to enrich, and the
        mode promises no external calls). Whether reference *extraction* is
        off (``ref_parse_strategy == "off"``) is a separate question that the
        stages check alongside this one.
        """
        if self.no_llm:
            return False
        if self.crossref is not None:
            return bool(self.crossref)
        return bool(settings.crossref.enrich)

    def figure_extract_tier(self, settings: GlobalSettings) -> FigureExtractTier:
        """Resolve the per-run figure-analysis tier.

        NOTE: no figure-analysis stage consumes this yet — see
        :meth:`emit_figures`. Anything other than ``"off"`` is accepted and
        then does nothing, so warn rather than let it pass silently.
        """
        tier = self.figure_extract if self.figure_extract is not None else settings.fig.extract
        if tier != "off":
            _warn_figure_tier_inert(tier)
        return tier

    def emit_figures(self, settings: GlobalSettings) -> bool:
        """Whether OCR must retain figure crops for output or analysis.

        Currently unused. It exists for the figure-analysis tier described in
        :class:`~bibr.config.FigureOptions`, whose stage is not built: the two
        sites that decide crop retention (``OcrStage`` and the OCR cache key)
        deliberately keep asking ``include_figures``/``FIGURE_IMAGES`` alone,
        because retaining crops for a consumer that does not exist would cost
        memory and cache-key churn for nothing. Wire this in together with the
        stage that reads the crops, not before.
        """
        emit_images = self.include_figures
        if emit_images is None:
            emit_images = settings.FIGURE_IMAGES
        return emit_images or self.figure_extract_tier(settings) != "off"


@dataclass
class StageSignals:
    """Cross-stage coordination signals, shared by reference across sub-contexts.

    ``InterleavedRenderOcrStage`` creates per-window sub-contexts via
    ``dataclasses.replace(ctx, file_states=group)``; plain dataclass fields on
    ``PipelineContext`` would NOT propagate across those copies (each
    ``replace`` gets independent field slots). This object is created once per
    chunk and threaded through every ``replace`` copy by reference, so a
    signal written in one window is visible in later windows and the outer
    context.
    """

    any_needs_ocr: bool = True
    preloading_ocr: bool = False
    ocr_init_error: BaseException | None = None
    defer_ocr_teardown: bool = False
    defer_layout_teardown: bool = False


@dataclass
class PipelineContext:
    """Mutable per-chunk context threaded through stages."""

    file_states: list[FileState]
    progress: ProgressTracker
    resources: ResourceManager
    config: RunConfig
    settings: GlobalSettings = field(default_factory=_default_settings_snapshot)
    """Concrete runtime settings owned by the enclosing pipeline."""
    scratch: dict[str, Any] = field(default_factory=dict)
    """Free-form scratch for inter-stage signals (e.g. ``"stage_timings"``)."""
    signals: StageSignals = field(default_factory=StageSignals)
    """Typed cross-stage coordination signals; see ``StageSignals``."""

    def alive(self) -> list[FileState]:
        """Return file states that have not errored."""
        return [fs for fs in self.file_states if fs.error is None]

    def free_after_stage(self, stage_name: str) -> None:
        """Reclaim per-file intermediate memory at known stage boundaries.

        Centralizes freeing policy so that a partial-stage failure still
        runs the relevant ``free_*`` calls on every file (errored or alive).
        Stages no longer need to call ``fs.free_*`` themselves. A file that
        has errored (and has no exported result to preserve) is fully freed
        at the next boundary — it will never be exported, so holding its
        buffers until GC just pins memory. In every memory mode the document
        layer's glyph columns go after :data:`LAYER_COLUMNS_FREED_AFTER`, the
        last stage that requires the layer; the rest of it lives until
        ``free_all``.
        """
        for fs in self.file_states:
            if stage_name == "ocr":
                fs.free_pre_ocr()
            elif stage_name == "parse":
                fs.free_pre_parse()
            elif stage_name == LAYER_COLUMNS_FREED_AFTER:
                fs.free_layer_columns()
            if fs.error is not None and fs.result_json is None:
                fs.free_all()

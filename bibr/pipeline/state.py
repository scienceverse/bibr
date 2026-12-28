"""Per-file pipeline state.

``FileState`` is the carrier every stage reads from and writes to. It lives
in the generic ``bibr.pipeline`` layer — stages, the ``Pipeline`` base class,
and ``PipelineContext`` all depend on it, and none of them may import from
``bibr.local`` (the single-machine orchestrator is a *consumer* of this
layer, not a dependency of it). ``bibr.local.pipeline`` re-exports it for
backward compatibility.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

    from bibr.document.model import DocumentLayer
    from bibr.extract.pdf_doi_evidence import PdfDoiEvidence
    from bibr.input.docx_native import DocxParser
    from bibr.input.epub_native import EpubParser
    from bibr.input.html_native import HtmlParser
    from bibr.input.jats_native import JatsParser
    from bibr.input.pdf_outline import OutlineItem
    from bibr.ocr.pdf_inspection import PdfInspection
    from bibr.ocr.types import OcrRegionResult
    from bibr.paper import Paper
    from bibr.paper_contents import PaperContents
    from bibr.pipeline.artifacts import ArtifactDisposition, ArtifactSink, RunState
    from bibr.pipeline.identity import DoiSelection, ExpectedIdentity
    from bibr.processing_warnings import ProcessingWarning

logger = logging.getLogger(__name__)


@dataclass
class FileState:
    """Tracks per-file intermediate state through the pipeline.

    Fields are populated progressively and nulled after each stage to
    bound memory.  ``error`` gates participation in subsequent stages.
    """

    path: Path
    paper_id: str | None = None
    # sha256[:16] of the input bytes; set by ValidateStage. Used for LLM usage
    # attribution, training-data keys, and cache identity.
    file_hash: str | None = None
    # Full SHA-256 supplied by streaming upload readers. ValidateStage derives
    # ``file_hash`` from it and hashes bytes only when this is absent.
    content_sha256: str | None = None
    expected_identity: "ExpectedIdentity | None" = None
    manifest_output_path: Path | None = None
    doi_selection: "DoiSelection | None" = None
    artifact_sink: "ArtifactSink | None" = None
    artifact_started: bool = False
    core_sha256: str | None = None
    artifact_disposition: "ArtifactDisposition | None" = None
    enrichment_state: "RunState | None" = None
    enrichment_warnings: "list[ProcessingWarning]" = field(default_factory=list)
    enrichment_detail: str | None = None

    # Populated during processing — nulled progressively
    pdf_bytes: bytes | None = None
    # Input bytes the caller supplied (a serve upload has no file at ``path``).
    # Unlike ``pdf_bytes`` they are kept past OCR: the identity stage rereads
    # the PDF's text layer, links and metadata. The caller holds them anyway.
    caller_bytes: bytes | None = None
    page_images: "list[PILImage | None] | None" = None
    page_indices: list[int] | None = None
    # DPI at which ``page_images`` were rasterized by LayoutStage. When lower
    # than ``settings.layout.dpi`` (lazy clip-rect OCR mode), OcrStage renders
    # only the regions that actually need OCR at full/font-scaled DPI from pdf_bytes.
    layout_render_dpi: int | None = None
    layout_results: list[list[dict[str, Any]]] | None = None
    pdf_inspection: "PdfInspection | None" = None
    # Typed Region IR: OcrStage emits OcrRegionResult objects (wire-format
    # dicts stay stage-internal); ParseSegmentStage hands them to PDFParser.
    ocr_regions: "list[list[OcrRegionResult]] | None" = None
    # Each inspected page's class (bibr.scan.page_kind), by absolute page index.
    page_kinds: dict[int, str] | None = None
    # The text-layer backend read this file's regions (bibr.ocr.text_layer).
    text_layer_read: bool = False
    # Why the text-layer read turned down the OCR layer of this file's scans,
    # when it tried that layer in place of refusing the file (bibr.ocr.text_layer).
    text_layer_ocr_layer_refusal: str | None = None
    # Pages OCR attempted, and pages that failed wholesale. A page that raises
    # substitutes an empty region list, contributing to neither side of the
    # region-level success ratio — so a run where most pages died outright
    # scored 100% and sailed through ``_check_ocr_success``. Recorded per file
    # by ``OcrStage._ocr_one_file`` so the gate can see them.
    ocr_pages_attempted: int = 0
    ocr_pages_failed: int = 0
    ref_line_geometry: list[dict[str, Any]] | None = None
    # Every page's text-layer lines and URI link annotations, in the layout
    # frame (``PdfInspection.page_lines`` / ``uri_links``); the extract stage's
    # reference line stream reads them.
    ref_page_lines: list[dict[str, Any]] | None = None
    pdf_uri_links: list[dict[str, Any]] | None = None
    # PDF outline (bookmarks) harvested by NativeTextStage when
    # ``Settings.pipeline.outline_headings`` is on; handed to PDFParser as an
    # authoritative heading-hierarchy signal. Internal-only, never exported.
    pdf_outline: "list[OutlineItem] | None" = None
    # Guarded PDF doc-info metadata (title/doi/keywords) harvested by
    # NativeTextStage; consumed as post_parse's fill-empty backstop.
    native_metadata: dict[str, Any] | None = None
    # Front-page PDF DOI evidence harvested during NativeTextStage's single PDF
    # open; kept past free_pre_ocr() for IdentityValidationStage and freed in free_all().
    pdf_doi_evidence: "PdfDoiEvidence | None" = field(default=None, compare=False, repr=False)
    # Reusable HTML DOM or parsed ePub package produced during validation.
    native_validation_artifact: object | None = None
    contents: "PaperContents | None" = None
    paper: "Paper | None" = None
    result_json: dict[str, Any] | None = None
    # Native parser (DOCX, JATS-XML, HTML, or ePub) held across the handling stage →
    # ParseSegmentStage so the parser instance can be reused for segmentation.
    _native_parser: "DocxParser | JatsParser | HtmlParser | EpubParser | None" = None
    # Optional companion PDF paired with a JATS XML input for multimodal fusion
    # (page grounding, bounding boxes, figure crops, image-only table recovery,
    # and XML-vs-PDF discrepancy checks).
    companion_pdf_path: Path | None = None
    companion_pdf_bytes: bytes | None = field(default=None, compare=False, repr=False)

    # Error tracking
    error: str | None = None
    error_code: str | None = None  # ErrorCode value for structured reporting
    failed_stage: str | None = None
    original_error: BaseException | None = None
    # The failure is a service's or model's, not this file's: see
    # ``set_error(outage=True)``.
    error_outage: bool = False
    stage_times: dict = field(default_factory=dict)
    warnings: "list[ProcessingWarning]" = field(default_factory=list)
    # The document layer (``bibr.document``), built by NativeTextStage or
    # rebuilt at the parse hand-off when ``pipeline.document_layer`` is on,
    # and handed on as ``PaperContents.document``. In every memory mode its
    # glyph columns are freed after the last stage that requires it, and the
    # rest of it lives until ``free_all``.
    doc_layer: "DocumentLayer | None" = field(default=None, compare=False, repr=False, kw_only=True)
    # The layer was asked for once, inline or rebuilt; a failed build leaves
    # doc_layer None and is not tried again.
    doc_layer_attempted: bool = field(default=False, compare=False, repr=False, kw_only=True)

    def free_pre_ocr(self):
        """Free data consumed by OCR stage."""
        # The scan path's page classes are read from the inspection and the
        # layout, which go here; classify while they are still held.
        if self.page_kinds is None and self.pdf_inspection is not None:
            from bibr.scan.page_kind import ensure_page_kinds

            try:
                ensure_page_kinds(self)
            except Exception:  # noqa: BLE001 - classes are evidence, never a failure
                logger.debug("Page classification failed for %s", self.path, exc_info=True)
        self.pdf_bytes = None
        self.page_images = None
        self.layout_results = None
        self.pdf_inspection = None

    def free_pre_parse(self):
        """Free data consumed by parse stage."""
        self.ocr_regions = None
        self.ref_line_geometry = None
        self.ref_page_lines = None
        self.pdf_uri_links = None
        self.pdf_outline = None
        # page_indices is consumed in OCR; drop it now to reclaim memory
        # across large-chunk runs.
        self.page_indices = None
        # Native parser is held across its handling stage →
        # ParseSegmentStage so the parser can be reused; release after parse.
        self._native_parser = None
        self.companion_pdf_bytes = None

    def free_layer_columns(self):
        """Free the document layer's glyph columns after the last stage that requires it.

        The layer stays, in ``doc_layer`` and ``contents.document``, with
        ``columns_freed`` set. Runs for every file, layer or not, so it must
        not raise, and it is duck-typed so that a run with the layer off never
        imports ``bibr.document``.
        """
        free_columns = getattr(self.doc_layer, "free_columns", None)
        if free_columns is not None:
            free_columns()

    def set_error(
        self,
        message: str,
        *,
        code: str | None = None,
        stage: str | None = None,
        exc: BaseException | None = None,
        outage: bool = False,
    ):
        """Set structured error info.

        ``exc`` captures the originating exception so it can be chained via
        ``raise ... from`` in the outer pipeline boundary, preserving the
        traceback for structured loggers and debuggers. ``outage`` marks a
        failure that says nothing about this file — a layout model, OCR engine
        or LLM server that could not start, or an OCR service that went down —
        so callers can tell it from the file's own (``bibr batch`` runs such
        papers again when the run is resumed).
        """
        self.error = message
        self.error_code = code
        self.failed_stage = stage
        self.error_outage = outage
        if exc is not None:
            self.original_error = exc

    def free_all(self):
        """Free all intermediate state after export."""
        # A paper freed before its enrich stage ran (it errored) still owns an
        # in-flight enrichment prefetch; cancel it rather than orphan it.
        if self.paper is not None:
            from bibr.pipeline.enrich_prefetch import cancel_prefetch

            cancel_prefetch(self.paper)
        self.pdf_bytes = None
        self.caller_bytes = None
        self.companion_pdf_bytes = None
        self.page_images = None
        self.page_indices = None
        self.layout_results = None
        self.pdf_inspection = None
        self.ocr_regions = None
        self.ref_line_geometry = None
        self.ref_page_lines = None
        self.pdf_uri_links = None
        self.pdf_outline = None
        self.pdf_doi_evidence = None
        self.native_validation_artifact = None
        self.doc_layer = None
        self.contents = None
        self.paper = None


def _alive(file_states: list[FileState]) -> list[FileState]:
    """Return file states that have not errored."""
    return [fs for fs in file_states if fs.error is None]

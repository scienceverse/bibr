"""One-open, detached inspection of born-digital PDF data."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from bibr.extract.pdf_doi_evidence import (
    _INFO_KEYS as _DOI_INFO_KEYS,
)
from bibr.extract.pdf_doi_evidence import (
    PdfDoiEvidence,
    _printed_char_records,
    build_pdf_doi_evidence,
)
from bibr.input.consolidate_text import count_printed_words
from bibr.input.name_gaps import rows_with_wide_gaps
from bibr.input.pdf_metadata import harvest_docinfo, read_docinfo
from bibr.input.pdf_outline import OutlineItem, _walk_pdfium_outline
from bibr.ocr.envelope_icons import mark_envelopes
from bibr.ocr.lines_without_box import take_up_lines
from bibr.ocr.native_text import (
    DEFAULT_ELIGIBLE_LABELS,
    _attach_bbox_pdf_pts,
    _build_page_char_records,
    _cached_image_coverage,
    _cached_invisible_share,
    _coverage_qualifies,
    _fill_page_regions_from_textpage,
    _is_invisible_text_layer_page_cached,
    _page_crop_box,
    _page_rotation,
    _part_stacked_headings,
    _pdf_points_to_normalized_bbox,
    _prepare_page_fill_cache,
    _sample_page_font_metadata,
    _share_qualifies,
    open_text_page,
)
from bibr.ocr.pdf_links import PdfUriLink, link_text_spans, page_uri_links
from bibr.ocr.ref_geometry import (
    LineRecord,
    _extract_page_chars,
    group_chars_into_lines,
    record_to_dict,
    reference_lines_from_pages,
)
from bibr.ocr.ref_patterns import _REF_HEADER_RE
from bibr.ocr.utils import pdfium_lock
from bibr.utils.link_targets import LinkTargets

if TYPE_CHECKING:
    from bibr.document.harvest import LayerBuilder, RenderBudget
    from bibr.document.model import DocumentLayer
    from bibr.ocr.text_layer import TextLayerStream
    from bibr.ocr.types import PageTextCache

logger = logging.getLogger(__name__)

# 0-based page indices whose DOI evidence is harvested inline during inspect_pdf
# (matches IdentityValidationStage._EVIDENCE_PAGES = (1, 2), 1-based).
_DOI_EVIDENCE_PAGE_INDICES = frozenset((0, 1))


@dataclass(frozen=True)
class PdfPageInspection:
    index: int
    width: float
    height: float
    crop_box: tuple[float, float, float, float]
    char_count: int
    # A scan whose text layer is a hidden OCR layer (see
    # ``_is_invisible_text_layer_page``): no text-layer data is read from it,
    # apart from the regions' OCR fallback text (``_invisible_layer_text``).
    invisible_text_layer: bool = False
    # Diagonal watermark strings removed before the text layer was read
    # ("For Review Only", "RETRACTED"; see ``strip_furniture_objects``).
    watermarks: tuple[str, ...] = ()
    # The text-layer backend's page verdict (``bibr.ocr.text_layer``): None
    # when that backend did not read the page, else whether the page's text
    # layer passed its gates, and if not, why (``reason`` names the gate).
    text_layer_ok: bool | None = None
    text_layer_reason: str | None = None


@dataclass(frozen=True)
class PdfInspection:
    pages: tuple[PdfPageInspection, ...]
    layout_results: list[list[dict[str, Any]]]
    metadata: dict[str, Any]
    outline: list[OutlineItem]
    reference_lines: list[dict[str, Any]]
    component_errors: dict[str, str] = field(default_factory=dict)
    # Every text-layer line of every page, each with its box in the 0..1000
    # layout space as ``bbox``, ``page`` as the 1-based PDF page number (the
    # one region summaries carry, also under ``--start-page``), plus the
    # PDF-point geometry the geom features read and the ``rotation`` left
    # between it and the page as shown (0 unless the text is shown sideways).
    # The reference line stream selects the lines inside the located section's
    # layout regions from these. Captured with ``include_ref_geometry``.
    page_lines: list[dict[str, Any]] = field(default_factory=list)
    # URI link annotations (``page``, layout-space ``bbox``, ``uri``), same
    # frame and capture condition as ``page_lines``. Web links with a visible
    # label also carry the label and a little context for sentence alignment.
    uri_links: list[dict[str, Any]] = field(default_factory=list)
    # The PDF-native document layer (``bibr.document``), built with
    # ``include_doc_layer``. Never serialized with the inspection.
    document: DocumentLayer | None = field(default=None, compare=False, repr=False)
    # Front-page DOI evidence harvested inline so IdentityValidationStage does
    # not have to re-read/re-hash/re-open the PDF. Never serialized.
    pdf_doi_evidence: PdfDoiEvidence | None = field(default=None, compare=False, repr=False)


def inspect_pdf(
    pdf_bytes: bytes,
    layout_results: list[list[dict]],
    *,
    page_indices: list[int] | tuple[int, ...] | None = None,
    first_page_text: str = "",
    fill_native_text: bool,
    include_outline: bool,
    include_ref_geometry: bool,
    min_chars: int,
    min_printable_ratio: float,
    eligible_labels: frozenset[str] = DEFAULT_ELIGIBLE_LABELS,
    reject_invisible_text_layer: bool = False,
    include_doc_layer: bool = False,
    render_budget: RenderBudget | None = None,
    text_layer: TextLayerStream | None = None,
    include_ocr_grounding: bool = False,
) -> PdfInspection:
    """Inspect a PDF under one lock/open and return plain detached values.

    With *reject_invisible_text_layer*, a scanned page whose text layer is an
    invisible OCR layer is read like a page without one: no native fill, font
    metadata or text lines come from it, so OCR reads its regions. The text
    the fill would have taken stays on each region as the fallback OcrStage
    uses when OCR returns nothing for the page.

    With *include_doc_layer*, every page's text layer is also harvested into
    ``PdfInspection.document`` (see ``bibr.document``), with render recipes
    for *render_budget*. The harvest only reads: every other field is the
    same with it on or off, and its failures go to the layer's own
    ``component_errors``.

    With *text_layer*, each page whose text layer is read here is also handed
    to that stream once its regions are final, with the char records and chars
    read from it (see :class:`bibr.ocr.text_layer.TextLayerStream`). Nothing
    else changes.
    """
    import pypdfium2

    layouts = deepcopy(layout_results)
    pages: list[PdfPageInspection] = []
    component_errors: dict[str, str] = {}
    page_lines = {}
    header_page: int | None = None
    stream_lines: list[dict[str, Any]] = []
    gap_rows: list[tuple[str, ...]] = []
    uri_links: list[dict[str, Any]] = []
    docinfo: dict[str, Any] = {}
    doi_info_values: dict[str, str] = {}
    outline: list[OutlineItem] = []
    layer_builder = _layer_builder(pdf_bytes, render_budget) if include_doc_layer else None
    document: DocumentLayer | None = None
    broken_lines_by_slot: dict[int, list[LineRecord]] = {}
    pending_pages: list[tuple[Any, ...]] = []
    doi_raw_pages: list[
        tuple[int, tuple[float, float, float, float], int, list, list, list[tuple]]
    ] = []
    doi_evidence_failed = False

    # Hold pdfium_lock across the full PdfDocument open -> read -> close
    # lifetime (PDFium maintains global mutable C state that can be corrupted
    # if a second document opens while this one is alive), while deferring all
    # pure-Python work (native text fill, ref-line grouping, URI projection,
    # text-layer reading, DOI evidence, document layer) until after doc.close().
    with pdfium_lock:
        doc = pypdfium2.PdfDocument(pdf_bytes)
        try:
            doc_len = len(doc)
            if page_indices is None:
                page_pairs = list(enumerate(range(doc_len)))
            else:
                if len(page_indices) != len(layouts):
                    raise ValueError("page_indices must align one-to-one with layout_results")
                if len(set(page_indices)) != len(page_indices):
                    raise ValueError("page_indices must not contain duplicates")
                if any(page_index < 0 for page_index in page_indices):
                    raise ValueError("page_indices must not contain negative values")
                if any(page_index >= doc_len for page_index in page_indices):
                    raise ValueError("page_indices contains an out-of-range PDF page")
                page_pairs = list(enumerate(page_indices))

            try:
                docinfo = read_docinfo(doc)
            except Exception as exc:  # noqa: BLE001 - best-effort component
                component_errors["metadata"] = _error_text(exc)

            try:
                for key in _DOI_INFO_KEYS:
                    if key in docinfo:
                        doi_info_values[key] = str(docinfo[key] or "")
                    else:
                        doi_info_values[key] = str(doc.get_metadata_value(key) or "")
            except Exception:  # noqa: BLE001 - best-effort; identity stage falls back
                doi_evidence_failed = True

            if layer_builder is not None:
                try:
                    layer_builder.start(doc)
                except Exception as exc:  # noqa: BLE001 - the layer is optional
                    layer_builder.errors["start"] = _error_text(exc)

            page_heights: dict[int, float] = {}
            for layout_slot, page_index in page_pairs:
                regions = layouts[layout_slot] if layout_slot < len(layouts) else []
                needs_text = fill_native_text or include_ref_geometry
                collect_doi_page = (
                    needs_text
                    and page_index in _DOI_EVIDENCE_PAGE_INDICES
                    and not doi_evidence_failed
                )
                char_count = 0
                invisible_text_layer = False
                watermarks: list[str] = []
                furniture: list[tuple] = []
                walk: list[tuple] | None = None
                trace = records = page_chars = doi_printed = None
                page_cache: PageTextCache = {}
                page_links_raw: list[PdfUriLink] | None = None
                uri_links_failed = False
                page_link_targets: LinkTargets | None = None
                fill_cache_ready = False
                fallback_cache: PageTextCache | None = None
                capture_ref = False

                page = doc[page_index]
                try:
                    width, height = page.get_size()
                    page_heights[page_index] = float(height)
                    crop_box = _page_crop_box(page)
                    rotation = _page_rotation(page)
                    # Address lists stand on the first page or at the paper's end.
                    if page_index in (0, doc_len - 1):
                        try:
                            mark_envelopes(page, regions, crop_box, rotation)
                        except Exception as exc:  # noqa: BLE001 - best-effort component
                            component_errors[f"envelopes:{page_index}"] = _error_text(exc)
                    if (
                        include_ref_geometry
                        or collect_doi_page
                        or fill_native_text
                        or text_layer is not None
                    ):
                        try:
                            page_links_raw = page_uri_links(doc, page, page_index)
                            if page_links_raw:
                                page_link_targets = LinkTargets(link.uri for link in page_links_raw)
                        except Exception as exc:  # noqa: BLE001 - best-effort component
                            uri_links_failed = True
                            if include_ref_geometry:
                                component_errors[f"uri_links:{page_index}"] = _error_text(exc)
                    if needs_text:
                        if layer_builder is None:
                            textpage = (
                                open_text_page(page, watermarks, furniture, page_cache=page_cache)
                                if collect_doi_page
                                else open_text_page(page, watermarks, page_cache=page_cache)
                            )
                        else:
                            walk = []
                            textpage = open_text_page(
                                page, watermarks, furniture, walk, page_cache=page_cache
                            )
                        try:
                            if layer_builder is not None:
                                trace, records = layer_builder.records(
                                    textpage,
                                    page_index,
                                    has_legacy_math_font=page_cache.get("has_legacy_math_font"),
                                )
                                if trace is not None and trace.complete:
                                    page_cache["codes"] = trace.codes
                                    page_cache["boxes"] = trace.boxes
                            char_count = textpage.count_chars()
                            if reject_invisible_text_layer and char_count:
                                try:
                                    invisible_text_layer = _is_invisible_text_layer_page_cached(
                                        page, textpage, crop_box, page_cache
                                    )
                                except Exception as exc:  # noqa: BLE001 - keeps the text layer
                                    component_errors[f"invisible_text_layer:{page_index}"] = (
                                        _error_text(exc)
                                    )
                            # Prime raw char geometry (``codes`` / ``boxes``) before
                            # ``_part_stacked_headings`` and ``take_up_lines`` so unboxed-line
                            # recovery runs on every page (including page >= 3 when
                            # ``include_doc_layer=False``, ``text_layer=None``, and
                            # ``include_ref_geometry=False``). Style and region-dependent
                            # preparation stays in ``_prepare_page_fill_cache`` afterwards
                            # because those two passes mutate ``regions``.
                            if (
                                fill_native_text
                                and not invisible_text_layer
                                and (
                                    records is None
                                    or "codes" not in page_cache
                                    or "boxes" not in page_cache
                                )
                            ):
                                raw_out: PageTextCache = {}
                                try:
                                    built = _build_page_char_records(
                                        textpage,
                                        raw_out=raw_out,
                                        has_legacy_math_font=page_cache.get("has_legacy_math_font"),
                                    )
                                    if records is None:
                                        records = built
                                    if "codes" in raw_out:
                                        page_cache.setdefault("codes", raw_out["codes"])
                                        page_cache.setdefault("boxes", raw_out["boxes"])
                                except Exception:  # noqa: BLE001
                                    if records is None:
                                        records = None
                            if fill_native_text and not invisible_text_layer:
                                try:
                                    if not rotation:
                                        _part_stacked_headings(
                                            textpage, crop_box, char_count, regions, page_cache
                                        )
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"font_metadata:{page_index}"] = _error_text(
                                        exc
                                    )
                                try:
                                    if not rotation:
                                        take_up_lines(textpage, crop_box, regions, page_cache)
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"lines_without_box:{page_index}"] = (
                                        _error_text(exc)
                                    )
                                try:
                                    records = _prepare_page_fill_cache(
                                        page,
                                        textpage,
                                        crop_box,
                                        regions,
                                        eligible_labels=eligible_labels,
                                        page_idx=page_index,
                                        page_cache=page_cache,
                                        records=records,
                                        include_page_furniture=True,
                                        include_styles=True,
                                    )
                                    fill_cache_ready = True
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"native_text:{page_index}"] = _error_text(exc)
                                # Best-effort, as in fill_native_text_and_fonts: a
                                # font sampling failure never discards the fill.
                                try:
                                    _sample_page_font_metadata(
                                        textpage,
                                        crop_box,
                                        char_count,
                                        regions,
                                        rotation,
                                        page_cache=page_cache,
                                        scanned=_looks_scanned(
                                            page, textpage, crop_box, page_cache
                                        ),
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"font_metadata:{page_index}"] = _error_text(
                                        exc
                                    )
                            elif fill_native_text:
                                try:
                                    fallback_cache = {}
                                    if "codes" in page_cache and "boxes" in page_cache:
                                        fallback_cache["codes"] = page_cache["codes"]
                                        fallback_cache["boxes"] = page_cache["boxes"]
                                    if "has_legacy_math_font" in page_cache:
                                        fallback_cache["has_legacy_math_font"] = page_cache[
                                            "has_legacy_math_font"
                                        ]
                                    if "invisible_share" in page_cache:
                                        fallback_cache["invisible_share"] = page_cache[
                                            "invisible_share"
                                        ]
                                    records = _prepare_page_fill_cache(
                                        page,
                                        textpage,
                                        crop_box,
                                        regions,
                                        eligible_labels=eligible_labels,
                                        page_idx=page_index,
                                        page_cache=fallback_cache,
                                        records=records,
                                        include_page_furniture=False,
                                        include_styles=False,
                                    )
                                    # Fallback text ignores ``_styled``; avoid touching textpage.
                                    fallback_cache["char_styles"] = {}
                                    fill_cache_ready = True
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"native_text:{page_index}"] = _error_text(exc)
                            if include_ref_geometry and not invisible_text_layer:
                                try:
                                    if header_page is None:
                                        full_text = textpage.get_text_range() or ""
                                        if _REF_HEADER_RE.search(full_text):
                                            header_page = page_index
                                    capture_ref = header_page is not None
                                    page_chars = _extract_page_chars(
                                        textpage,
                                        codes=page_cache.get("codes"),
                                        char_boxes=page_cache.get("boxes"),
                                        has_legacy_math_font=page_cache.get("has_legacy_math_font"),
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    component_errors[f"ref_geometry:{page_index}"] = _error_text(
                                        exc
                                    )
                            if (
                                page_chars is None
                                and include_ocr_grounding
                                and fill_native_text
                                and not invisible_text_layer
                                and any(r.get("task_type") in ("table", "formula") for r in regions)
                            ):
                                try:
                                    page_chars = _extract_page_chars(
                                        textpage,
                                        codes=page_cache.get("codes"),
                                        char_boxes=page_cache.get("boxes"),
                                        has_legacy_math_font=page_cache.get("has_legacy_math_font"),
                                    )
                                except Exception:  # noqa: BLE001 — table/formula harvest is optional
                                    page_chars = None
                            if collect_doi_page:
                                try:
                                    has_inv = page_cache.get("has_invisible_text")
                                    if has_inv is None:
                                        from bibr.ocr.native_text import (
                                            _page_has_invisible_text_objects,
                                        )

                                        has_inv = _page_has_invisible_text_objects(page)
                                        if has_inv is not None:
                                            page_cache["has_invisible_text"] = has_inv
                                    doi_printed = _printed_char_records(
                                        textpage,
                                        codes=page_cache.get("codes"),
                                        char_boxes=page_cache.get("boxes"),
                                        has_invisible_text=has_inv,
                                    )
                                except Exception:  # noqa: BLE001
                                    doi_evidence_failed = True
                            if layer_builder is not None:
                                _harvest_page(
                                    layer_builder,
                                    page,
                                    textpage,
                                    page_index,
                                    crop_box,
                                    rotation,
                                    trace,
                                    records,
                                    furniture,
                                    walk,
                                )
                            if text_layer is not None and layout_slot < len(layouts):
                                text_layer.add_page(
                                    layout_slot,
                                    page,
                                    textpage,
                                    page_index,
                                    crop_box,
                                    rotation,
                                    regions,
                                    records=records,
                                    chars=page_chars,
                                    page_cache=page_cache,
                                    copy_regions=False,
                                    links=page_link_targets,
                                )
                        finally:
                            textpage.close()
                    elif layer_builder is not None:
                        # Nothing else reads this page's text layer; the layer
                        # still does, through the same furniture strip.
                        _harvest_unread_page(layer_builder, page, page_index, crop_box, rotation)
                    if include_ref_geometry and page_links_raw is None and not uri_links_failed:
                        try:
                            page_links_raw = page_uri_links(doc, page, page_index)
                        except Exception as exc:  # noqa: BLE001 - best-effort component
                            uri_links_failed = True
                            component_errors[f"uri_links:{page_index}"] = _error_text(exc)
                    if (
                        collect_doi_page
                        and not doi_evidence_failed
                        and doi_printed is not None
                        and not uri_links_failed
                        and page_links_raw is None
                    ):
                        try:
                            page_links_raw = page_uri_links(doc, page, page_index)
                        except Exception:  # noqa: BLE001
                            doi_evidence_failed = True
                finally:
                    page.close()

                if collect_doi_page and not doi_evidence_failed and doi_printed is not None:
                    if uri_links_failed:
                        doi_evidence_failed = True
                    elif page_links_raw is not None:
                        doi_raw_pages.append(
                            (
                                page_index + 1,
                                crop_box,
                                rotation,
                                doi_printed,
                                page_links_raw,
                                furniture,
                            )
                        )

                pages.append(
                    PdfPageInspection(
                        index=page_index,
                        width=float(width),
                        height=float(height),
                        crop_box=crop_box,
                        char_count=char_count,
                        invisible_text_layer=invisible_text_layer,
                        watermarks=tuple(watermarks),
                    )
                )
                pending_pages.append(
                    (
                        layout_slot,
                        page_index,
                        width,
                        height,
                        crop_box,
                        rotation,
                        invisible_text_layer,
                        fill_cache_ready,
                        records,
                        fallback_cache if invisible_text_layer else page_cache,
                        page_link_targets,
                        page_chars,
                        capture_ref,
                        page_links_raw,
                    )
                )
            # Release last-page temporaries before outline walk.
            trace = records = walk = page_chars = doi_printed = None

            if include_outline:
                try:
                    outline = _walk_pdfium_outline(doc, page_heights=page_heights)
                except Exception as exc:  # noqa: BLE001
                    component_errors["outline"] = _error_text(exc)
        finally:
            doc.close()

    # Pure-Python post-processing runs after releasing the process-wide
    # pdfium_lock so C++ PDFium renders on other threads can overlap it.
    document_words = count_printed_words(
        "\n".join(
            "".join(record[0] for record in records or ())
            for *_, records, _cache, _targets, _chars, _ref, _links in pending_pages
        )
    )
    pending_pages.reverse()
    while pending_pages:
        (
            layout_slot,
            page_index,
            width,
            height,
            crop_box,
            rotation,
            invisible_text_layer,
            fill_cache_ready,
            records,
            fill_cache,
            page_link_targets,
            page_chars,
            capture_ref,
            page_links_raw,
        ) = pending_pages.pop()
        regions = layouts[layout_slot] if layout_slot < len(layouts) else []
        page_w_rounded = round(float(width), 2)
        page_h_rounded = round(float(height), 2)
        for region in regions:
            region["_page_w"] = page_w_rounded
            region["_page_h"] = page_h_rounded
        _attach_bbox_pdf_pts(crop_box, regions, rotation)

        if fill_native_text and fill_cache_ready:
            if not invisible_text_layer:
                try:
                    _fill_page_regions_from_textpage(
                        None,
                        crop_box,
                        regions,
                        min_chars=min_chars,
                        eligible_labels=eligible_labels,
                        min_printable_ratio=min_printable_ratio,
                        page_idx=page_index,
                        rotation=rotation,
                        records=records,
                        page=None,
                        page_cache=fill_cache,
                        links=page_link_targets,
                        document_words=document_words,
                    )
                    if include_ocr_grounding and page_chars:
                        try:
                            from bibr.ocr.formula_grounding import attach_formula_pdf_text
                            from bibr.ocr.table_projection import attach_table_pdf_words

                            attach_table_pdf_words(
                                regions,
                                page_chars,
                                crop_box=crop_box,
                                rotation=rotation,
                                page_height_pt=float(height),
                            )
                            attach_formula_pdf_text(
                                regions,
                                page_chars,
                                crop_box=crop_box,
                                rotation=rotation,
                            )
                        except Exception:  # noqa: BLE001 — projection/grounding harvest is optional
                            logger.debug(
                                "Table/formula PDF-text harvest failed on page %d",
                                page_index,
                                exc_info=True,
                            )
                except Exception as exc:  # noqa: BLE001
                    component_errors[f"native_text:{page_index}"] = _error_text(exc)
            else:
                try:
                    _keep_layer_text_as_ocr_fallback(
                        None,
                        crop_box,
                        regions,
                        min_chars=min_chars,
                        eligible_labels=eligible_labels,
                        min_printable_ratio=min_printable_ratio,
                        page_idx=page_index,
                        rotation=rotation,
                        records=records,
                        page_cache=fill_cache,
                        document_words=document_words,
                    )
                except Exception as exc:  # noqa: BLE001
                    component_errors[f"native_text:{page_index}"] = _error_text(exc)

        if include_ref_geometry and not invisible_text_layer and page_chars is not None:
            try:
                shown_chars, shown_box, turn = _chars_as_shown(page_chars, crop_box, rotation)
                broken_chars = _break_wrapped_lines(shown_chars)
                broken_lines = group_chars_into_lines(broken_chars, page_index)
                if layout_slot == 0:  # the title page
                    gap_rows = rows_with_wide_gaps(broken_chars)
                if capture_ref:
                    page_lines[page_index] = (
                        broken_lines
                        if broken_chars is shown_chars
                        else group_chars_into_lines(shown_chars, page_index)
                    )
                if rotation == 0:  # the text layer reads lines in the page's own frame
                    broken_lines_by_slot[layout_slot] = broken_lines
                stream_lines.extend(_page_line_dicts(broken_lines, page_index + 1, shown_box, turn))
            except Exception as exc:  # noqa: BLE001
                component_errors[f"ref_geometry:{page_index}"] = _error_text(exc)

        if include_ref_geometry and page_links_raw is not None:
            uri_links.extend(
                _uri_link_dicts(
                    page_links_raw,
                    page_index + 1,
                    crop_box,
                    rotation,
                    page_chars,
                )
            )

    if text_layer is not None:
        text_layer.process_pending(
            broken_lines_by_slot=broken_lines_by_slot, document_words=document_words
        )
    if include_ocr_grounding and fill_native_text:
        # Document-level broken-font trust vote across all inspected regions:
        # if a PDF carries widespread PUA/U+FFFD corruption, mark unfilled
        # tables so table projection trusts VLM text directly.
        from bibr.ocr.table_arbiter import FontTrustTracker

        tracker = FontTrustTracker()
        for page_regs in layouts:
            for reg in page_regs:
                sample = reg.get("_native_text_candidate") or reg.get("content") or ""
                if sample:
                    tracker.record_text(str(sample))
        if tracker.is_untrusted():
            for page_regs in layouts:
                for reg in page_regs:
                    if reg.get("_table_pdf_words") is not None:
                        reg["_doc_font_untrusted"] = True

    pdf_doi_evidence: PdfDoiEvidence | None = None
    if not doi_evidence_failed and doi_raw_pages:
        try:
            pdf_doi_evidence = build_pdf_doi_evidence(doi_info_values, doi_raw_pages)
        except Exception:  # noqa: BLE001 - best-effort; identity stage falls back cleanly
            pdf_doi_evidence = None

    if layer_builder is not None:
        # Spans, lines and tags need no pdfium: built after the lock is released.
        try:
            document = layer_builder.finish()
        except Exception:  # noqa: BLE001 - the layer is optional
            logger.warning("Could not finish the document layer", exc_info=True)

    # Before native fill, joining the empty layout rows can yield only newlines.
    # Verify against the now populated first page in that case, too.
    verification_text = first_page_text
    if not verification_text.strip() and layouts:
        verification_text = "\n".join(str(region.get("content") or "") for region in layouts[0])
    metadata = harvest_docinfo(docinfo, verification_text, pdf_bytes=pdf_bytes)
    if gap_rows:
        metadata["_gap_rows"] = gap_rows
    reference_lines = [
        record_to_dict(record) for record in reference_lines_from_pages(page_lines, header_page)
    ]
    return PdfInspection(
        pages=tuple(pages),
        layout_results=layouts,
        metadata=metadata,
        outline=outline,
        reference_lines=reference_lines,
        component_errors=component_errors,
        page_lines=stream_lines,
        uri_links=uri_links,
        document=document,
        pdf_doi_evidence=pdf_doi_evidence,
    )


def _looks_scanned(page, textpage, crop_box, page_cache: PageTextCache) -> bool:
    """Whether a picture covers the page, or most of its text is invisible.

    Such text comes from an OCR engine, which guesses the size of every line.
    """
    if _coverage_qualifies(_cached_image_coverage(page, crop_box, page_cache)):
        return True
    try:
        return _share_qualifies(_cached_invisible_share(page, textpage, page_cache))
    except RuntimeError:  # this PDFium build cannot tell invisible text apart
        return False


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def _layer_builder(pdf_bytes: bytes, render_budget: RenderBudget | None) -> LayerBuilder | None:
    try:
        from bibr.document.harvest import LayerBuilder

        return LayerBuilder(pdf_bytes, render_budget)
    except Exception:  # noqa: BLE001 - the layer is optional
        logger.warning("Could not start the document layer", exc_info=True)
        return None


def _harvest_page(
    builder: LayerBuilder,
    page,
    textpage,
    page_index: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    trace,
    records,
    furniture: list[tuple],
    walk: list[tuple] | None,
) -> None:
    """Add a page to the document layer; a failure stays in the layer's errors."""
    try:
        builder.add_page(
            page,
            textpage,
            page_index=page_index,
            crop_box=crop_box,
            rotation=rotation,
            trace=trace,
            records=records,
            furniture=furniture,
            walk=walk,
        )
    except Exception as exc:  # noqa: BLE001
        builder.page_failed(page_index, f"harvest:{page_index}", exc)


def _harvest_unread_page(
    builder: LayerBuilder,
    page,
    page_index: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> None:
    """Harvest a page the inspection itself does not read the text layer of."""
    try:
        furniture: list[tuple] = []
        walk: list[tuple] = []
        textpage = open_text_page(page, [], furniture, walk)
        try:
            trace, records = builder.records(textpage, page_index)
            _harvest_page(
                builder,
                page,
                textpage,
                page_index,
                crop_box,
                rotation,
                trace,
                records,
                furniture,
                walk,
            )
        finally:
            textpage.close()
    except Exception as exc:  # noqa: BLE001
        builder.page_failed(page_index, f"harvest:{page_index}", exc)


def _keep_layer_text_as_ocr_fallback(textpage, crop_box, regions: list[dict], **fill) -> None:
    """Keep a flagged scan page's layer text as each region's OCR fallback.

    The page is read by OCR, but its invisible layer is what the native fill
    read before: the text the fill would take goes into
    ``_invisible_layer_text``, and OcrStage uses it only when OCR returns
    nothing for the page (an outage), so the page is never blanker than the
    layer. The fill runs on copies, so the regions stay unfilled.
    """
    candidates = [dict(region) for region in regions]
    _fill_page_regions_from_textpage(textpage, crop_box, candidates, **fill)
    for region, candidate in zip(regions, candidates, strict=True):
        if candidate.get("_native_text_used"):
            region["_invisible_layer_text"] = candidate["content"]


def _chars_as_shown(
    chars: list[tuple[str, tuple[float, float, float, float]]],
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> tuple[
    list[tuple[str, tuple[float, float, float, float]]], tuple[float, float, float, float], int
]:
    """The glyph boxes and the page box as the reader sees the page, and the turn still left.

    ``/Rotate`` turns the page but not the frame of its text layer. There the
    printed lines run up, down or backwards, so neither their breaks nor their
    indents and gaps can be read from the boxes. A page whose text is shown
    sideways has its lines upright in its own frame and stays in it.
    """
    if rotation == 0:
        return chars, crop_box, 0
    width, height = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
    if rotation in (90, 270):
        width, height = height, width
    shown = []
    for char, box in chars:
        left, top, right, bottom = _pdf_points_to_normalized_bbox(box, crop_box, rotation)
        shown.append(
            (
                char,
                (
                    left * width / 1000.0,
                    height - bottom * height / 1000.0,
                    right * width / 1000.0,
                    height - top * height / 1000.0,
                ),
            )
        )
    glyphs = [box for char, box in shown if not char.isspace()]
    rightward = sum(
        after[0] > box[0] and after[1] < box[3] and after[3] > box[1]
        for box, after in pairwise(glyphs)
    )
    if 2 * rightward < len(glyphs):
        return chars, crop_box, rotation
    return shown, (0.0, 0.0, width, height), 0


def _break_wrapped_lines(
    chars: list[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Insert a line break where the text wraps to a new baseline without one.

    PDFium joins a line that ends in a hyphen (which it reads as U+FFFE) to
    the next, and on line-numbered manuscripts the next line's margin number
    sits between the two halves of the word. A glyph wholly below the
    previous glyph and to its left starts a new printed line; U+FFFE is read
    as the hyphen it prints.
    """
    out: list[tuple[str, tuple[float, float, float, float]]] = []
    previous: tuple[float, float, float, float] | None = None
    start = 0
    for index, (char, box) in enumerate(chars):
        if char in ("\n", "\r"):
            previous = None
        elif not char.isspace():
            wrap = previous is not None and box[3] <= previous[1] and box[0] < previous[0]
            if wrap or char == "\ufffe":
                # Most pages need few edits. Share the untouched tuples.
                out.extend(chars[start:index])
                if wrap:
                    out.append(("\n", box))
                out.append(("-", box) if char == "\ufffe" else chars[index])
                start = index + 1
            previous = box
    if not start:
        return chars
    out.extend(chars[start:])
    return out


def _layout_box(
    box_pts: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> list[float]:
    return [round(v, 2) for v in _pdf_points_to_normalized_bbox(box_pts, crop_box, rotation)]


def _page_line_dicts(
    records: list[LineRecord],
    page_number: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> list[dict[str, Any]]:
    """Serialize one page's text-layer lines for the reference line stream."""
    lines: list[dict[str, Any]] = []
    for record in records:
        line = {
            key: round(value, 2) if isinstance(value, float) else value
            for key, value in record_to_dict(record).items()
        }
        line["page"] = page_number
        line["rotation"] = rotation
        line["bbox"] = _layout_box(
            (record.x0, record.y_bottom, record.x1, record.y_top), crop_box, rotation
        )
        lines.append(line)
    return lines


def _uri_link_dicts(
    links: list[PdfUriLink],
    page_number: int,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    chars: list[tuple[str, tuple[float, float, float, float]]] | None = None,
) -> list[dict[str, Any]]:
    rows = [
        {"page": page_number, "bbox": _layout_box(link.rect, crop_box, rotation), "uri": link.uri}
        for link in links
    ]
    if chars and links:
        for start, end, i in link_text_spans(links, chars):
            rows[i]["anchor"] = "".join(c for c, _ in chars[start:end])
            rows[i]["before"] = "".join(c for c, _ in chars[max(0, start - 32) : start])
            rows[i]["after"] = "".join(c for c, _ in chars[end : end + 32])
    return rows


def inspection_to_dict(inspection: PdfInspection | None) -> dict[str, Any] | None:
    """Serialize stable detached inspection fields without duplicating layouts."""
    if inspection is None:
        return None
    return {
        "pages": [asdict(page) for page in inspection.pages],
        "component_errors": dict(inspection.component_errors),
    }


def inspection_from_dict(
    data: dict[str, Any] | None,
    *,
    metadata: dict[str, Any] | None,
    outline: list[OutlineItem] | None,
    reference_lines: list[dict[str, Any]] | None,
) -> PdfInspection | None:
    """Restore a cache-safe inspection using the artifact bundle's data."""
    if data is None:
        return None
    return PdfInspection(
        pages=tuple(
            PdfPageInspection(
                **{
                    **page,
                    "crop_box": tuple(page["crop_box"]),
                    "watermarks": tuple(page.get("watermarks", ())),
                }
            )
            for page in data.get("pages", [])
        ),
        layout_results=[],
        metadata=metadata or {},
        outline=outline or [],
        reference_lines=reference_lines or [],
        component_errors=dict(data.get("component_errors", {})),
    )

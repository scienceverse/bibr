"""Visual PDF region cropping for bibr exports.

Renders the exact PDF region(s) for a ``table_id``, ``figure_id``, ``text_id``,
or 1-based ``page`` from the original PDF, together with a framed full-page
overview so table captions, footnotes, and surrounding context stay visible.

Safety & provenance guarantees:

- **Source hash verification.** Only a PDF export and the byte-identical
  source PDF can supply visual evidence. XML and unknown sources have no
  verifiable PDF coordinate frame.
- **Explicit geometry provenance.** Every crop records whether its box came
  from ``float_part`` (exact table/figure piece), ``text_region_approximate``
  (opt-in paragraph/region box), ``page_fallback`` (no box available), or
  ``page``.
- **Bounded rasterization & PDFium locking.** Clamps effective DPI via
  :func:`~bibr.ocr.image_utils.fitting_render_dpi` and serializes PDFium access
  under :data:`~bibr.ocr.utils.pdfium_lock`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from bibr.evidence._common import Evidence, as_export_dict, export_provenance, positive_int, rows_of

if TYPE_CHECKING:
    from PIL import Image

__all__ = [
    "CROP_SCHEMA_VERSION",
    "CropResult",
    "GeometrySource",
    "HashStatus",
    "RenderedCrop",
    "RenderedPageOverview",
    "TargetType",
    "render_crop",
]

CROP_SCHEMA_VERSION = "bibr-crop/1"

TargetType = Literal["table", "figure", "text", "page"]
GeometrySource = Literal["float_part", "text_region_approximate", "page_fallback", "page"]
HashStatus = Literal["verified"]

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_BoxPt = tuple[float, float, float, float]


@dataclass(frozen=True)
class RenderedCrop:
    """One rendered image piece for the requested target."""

    page: int
    part_index: int
    bbox_pt: _BoxPt | None
    crop_box_pt: _BoxPt
    dpi: int
    geometry_source: GeometrySource
    image: Image.Image

    def metadata_dict(self) -> dict[str, Any]:
        w, h = self.image.size
        return {
            "page": self.page,
            "part_index": self.part_index,
            "bbox_pt": list(self.bbox_pt) if self.bbox_pt is not None else None,
            "crop_box_pt": list(self.crop_box_pt),
            "dpi": self.dpi,
            "width_px": w,
            "height_px": h,
            "geometry_source": self.geometry_source,
        }


@dataclass(frozen=True)
class RenderedPageOverview:
    """Full displayed page with the target bounding box(es) framed in red."""

    page: int
    dpi: int
    boxes_pt: tuple[_BoxPt, ...]
    image: Image.Image

    def metadata_dict(self) -> dict[str, Any]:
        w, h = self.image.size
        return {
            "page": self.page,
            "dpi": self.dpi,
            "width_px": w,
            "height_px": h,
            "boxes_pt": [list(b) for b in self.boxes_pt],
        }


@dataclass(frozen=True)
class CropResult(Evidence):
    """Rendered crop image(s), optional framed page overview(s), and provenance."""

    pdf_sha256: str
    hash_status: HashStatus
    target_type: TargetType
    target_id: int
    crops: tuple[RenderedCrop, ...]
    page_overviews: tuple[RenderedPageOverview, ...] = ()

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CROP_SCHEMA_VERSION,
            **self.provenance.to_dict(),
            "pdf_sha256": self.pdf_sha256,
            "hash_status": self.hash_status,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "crops": [c.metadata_dict() for c in self.crops],
            "page_overviews": [o.metadata_dict() for o in self.page_overviews],
        }

    def save(
        self,
        out: str | Path,
        *,
        image_format: str = "png",
        write_metadata: bool = True,
    ) -> list[Path]:
        """Save rendered crop(s) and overview(s) to a file path or directory.

        When *out* has an image extension (``.png``, ``.jpg``, ``.jpeg``,
        ``.webp``), a single crop writes directly to *out* (multi-part targets
        append ``-part-N`` before the suffix) and any page overview writes to
        ``<stem>.page<N>.<ext>`` with a sibling crop metadata JSON file. When *out* is a directory path, all images and
        ``crop.json`` (when *write_metadata* is True) are written inside it.
        """
        target = Path(out)
        suffix = target.suffix.lower()
        written: list[Path] = []

        single_file = suffix in _IMAGE_SUFFIXES
        directory = target.parent if single_file else target
        ext = suffix if single_file else "." + image_format.lower().lstrip(".")
        if ext not in _IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported crop image format {ext!r}")
        fmt = "JPEG" if ext in (".jpg", ".jpeg") else ext[1:].upper()
        directory.mkdir(parents=True, exist_ok=True)
        prefix = target.stem if single_file else f"{self.target_type}-{self.target_id}"
        meta = self.metadata_dict()
        for crop, item in zip(self.crops, meta["crops"], strict=True):
            if single_file:
                path = (
                    target
                    if len(self.crops) == 1
                    else target.with_name(f"{prefix}-part-{crop.part_index}{target.suffix}")
                )
            elif self.target_type == "page":
                path = directory / f"page-{crop.page}{ext}"
            else:
                path = directory / f"{prefix}-part-{crop.part_index}-p{crop.page}{ext}"
            crop.image.save(path, format=fmt)
            written.append(path)
            item["file"] = path.name

        for overview, item in zip(self.page_overviews, meta["page_overviews"], strict=True):
            name = (
                f"{prefix}.page{overview.page}{target.suffix}"
                if single_file
                else f"{prefix}-page-{overview.page}-overview{ext}"
            )
            path = directory / name
            overview.image.save(path, format=fmt)
            written.append(path)
            item["file"] = path.name

        if write_metadata:
            meta_path = directory / (f"{prefix}.crop.json" if single_file else "crop.json")
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            written.append(meta_path)

        return written


def _valid_box(raw: Any) -> _BoxPt | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    vals: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        fval = float(item)
        if not math.isfinite(fval):
            return None
        vals.append(fval)
    x0, y0, x1, y1 = vals
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _clamp_dpi(
    width_pt: float,
    height_pt: float,
    dpi: int,
    max_render_pixels: int,
    max_render_dimension: int,
) -> int:
    from bibr.ocr.image_utils import fitting_render_dpi

    reduced = fitting_render_dpi(width_pt, height_pt, dpi, max_render_pixels, max_render_dimension)
    if reduced < 1:
        raise ValueError("PDF region exceeds the render budget even at 1 DPI")
    return reduced


@dataclass(frozen=True)
class _PlannedRegion:
    page: int
    part_index: int
    bbox_pt: _BoxPt | None
    geometry_source: GeometrySource


def _resolve_target_regions(
    data: Mapping[str, Any],
    *,
    table_id: int | None,
    figure_id: int | None,
    text_id: int | None,
    page: int | None,
) -> tuple[TargetType, int, list[_PlannedRegion]]:
    chosen = [
        (name, val)
        for name, val in (
            ("table", table_id),
            ("figure", figure_id),
            ("text", text_id),
            ("page", page),
        )
        if val is not None
    ]
    if len(chosen) != 1:
        raise ValueError("pass exactly one of table_id, figure_id, text_id, or page")

    target_type_raw, target_val = chosen[0]
    target_id = positive_int(target_val)
    if target_id is None:
        raise ValueError(f"{target_type_raw}_id must be a positive integer, got {target_val!r}")

    if target_type_raw == "page":
        return "page", target_id, [_PlannedRegion(target_id, 1, None, "page")]

    extraction = data.get("extraction")
    extraction_dict = extraction if isinstance(extraction, dict) else {}

    if target_type_raw in ("table", "figure"):
        target_type: TargetType = "table" if target_type_raw == "table" else "figure"
        id_key = f"{target_type}_id"
        obj = next(
            (r for r in rows_of(data, target_type) if positive_int(r.get(id_key)) == target_id),
            None,
        )
        if obj is None:
            raise KeyError(f"{id_key} {target_id} not found in export")

        float_parts = [
            p
            for p in rows_of(extraction_dict, "float_parts")
            if p.get("object_type") == target_type and positive_int(p.get("object_id")) == target_id
        ]
        float_parts.sort(key=lambda p: positive_int(p.get("part_index")) or 0)

        planned: list[_PlannedRegion] = []
        seen_parts: set[int] = set()
        for part in float_parts:
            pno = positive_int(part.get("page_number"))
            part_index = positive_int(part.get("part_index"))
            if part_index is None or part_index in seen_parts:
                raise ValueError(f"Invalid or duplicate part_index for {id_key} {target_id}")
            seen_parts.add(part_index)
            box = _valid_box(part.get("bbox"))
            if part.get("bbox") is not None and box is None:
                raise ValueError(f"Invalid bounding box for {id_key} {target_id}")
            if pno is None:
                if len(float_parts) == 1 and box is None:
                    break
                raise ValueError(f"Missing page for {id_key} {target_id} part {part_index}")
            planned.append(
                _PlannedRegion(pno, part_index, box, "float_part" if box else "page_fallback")
            )
        if planned:
            return target_type, target_id, planned

        fallback_page = positive_int(obj.get("page_number"))
        if fallback_page is None:
            raise ValueError(f"{id_key} {target_id} has neither bounding boxes nor a page_number")
        return target_type, target_id, [_PlannedRegion(fallback_page, 1, None, "page_fallback")]

    # text_id
    trow = next(
        (r for r in rows_of(data, "text") if positive_int(r.get("text_id")) == target_id),
        None,
    )
    if trow is None:
        raise KeyError(f"text_id {target_id} not found in export")

    treg = next(
        (
            r
            for r in rows_of(extraction_dict, "text_regions")
            if positive_int(r.get("text_id")) == target_id
        ),
        None,
    )
    if treg is not None:
        pno = positive_int(treg.get("page_number")) or positive_int(trow.get("page_number"))
        box = _valid_box(treg.get("bbox"))
        if pno is not None and box is not None:
            return "text", target_id, [_PlannedRegion(pno, 1, box, "text_region_approximate")]

    fallback_page = positive_int(trow.get("page_number"))
    if fallback_page is None:
        raise ValueError(f"text_id {target_id} has no page_number in export")
    return "text", target_id, [_PlannedRegion(fallback_page, 1, None, "page_fallback")]


def _render_region(
    pdf_page: Any,
    region: _PlannedRegion,
    *,
    dpi: int,
    margin_pt: float,
    max_render_pixels: int,
    max_render_dimension: int,
) -> RenderedCrop:
    disp_w, disp_h = pdf_page.get_size()
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError(f"Invalid PDF page size on page {region.page}: {disp_w}x{disp_h}")

    if region.bbox_pt is not None:
        rx0, ry0, rx1, ry1 = region.bbox_pt
        if rx0 >= disp_w or ry0 >= disp_h or rx1 <= 0 or ry1 <= 0:
            raise ValueError(f"Bounding box outside PDF page {region.page}")
        x0 = max(0.0, min(disp_w, rx0 - margin_pt))
        y0 = max(0.0, min(disp_h, ry0 - margin_pt))
        x1 = max(0.0, min(disp_w, rx1 + margin_pt))
        y1 = max(0.0, min(disp_h, ry1 + margin_pt))
        if x1 - x0 < 2.0 or y1 - y0 < 2.0:
            raise ValueError("Bounding box too small to render")
    else:
        x0, y0, x1, y1 = 0.0, 0.0, float(disp_w), float(disp_h)

    crop_w_pt = x1 - x0
    crop_h_pt = y1 - y0
    eff_dpi = _clamp_dpi(crop_w_pt, crop_h_pt, dpi, max_render_pixels, max_render_dimension)
    scale = eff_dpi / 72.0

    left_cut = x0
    right_cut = max(0.0, disp_w - x1)
    top_cut = y0
    bottom_cut = max(0.0, disp_h - y1)

    src_w = math.ceil(disp_w * scale)
    src_h = math.ceil(disp_h * scale)
    if (
        src_w - math.ceil(left_cut * scale) - math.ceil(right_cut * scale) < 2
        or src_h - math.ceil(bottom_cut * scale) - math.ceil(top_cut * scale) < 2
    ):
        raise ValueError("PDF crop too small at requested DPI")

    bitmap = pdf_page.render(
        scale=scale,
        crop=(left_cut, bottom_cut, right_cut, top_cut),
        rev_byteorder=True,
    )
    try:
        img = bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()

    return RenderedCrop(
        page=region.page,
        part_index=region.part_index,
        bbox_pt=region.bbox_pt,
        crop_box_pt=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
        dpi=eff_dpi,
        geometry_source=region.geometry_source,
        image=img,
    )


def _render_overview(
    pdf_page: Any,
    page_number: int,
    boxes_pt: list[_BoxPt],
    *,
    overview_dpi: int,
    max_render_pixels: int,
    max_render_dimension: int,
) -> RenderedPageOverview:
    from PIL import ImageDraw

    disp_w, disp_h = pdf_page.get_size()
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError(f"Invalid PDF page size on page {page_number}: {disp_w}x{disp_h}")

    eff_dpi = _clamp_dpi(disp_w, disp_h, overview_dpi, max_render_pixels, max_render_dimension)
    scale = eff_dpi / 72.0
    bitmap = pdf_page.render(scale=scale, rev_byteorder=True)
    try:
        img = bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()

    if boxes_pt:
        draw = ImageDraw.Draw(img)
        w_px, h_px = img.size
        line_w = max(2, round(eff_dpi / 45))
        for bx0, by0, bx1, by1 in boxes_pt:
            px0 = max(0, min(w_px - 1, round(bx0 * scale)))
            py0 = max(0, min(h_px - 1, round(by0 * scale)))
            px1 = max(0, min(w_px - 1, round(bx1 * scale)))
            py1 = max(0, min(h_px - 1, round(by1 * scale)))
            if px1 > px0 and py1 > py0:
                draw.rectangle([px0, py0, px1, py1], outline=(220, 38, 38), width=line_w)

    return RenderedPageOverview(
        page=page_number,
        dpi=eff_dpi,
        boxes_pt=tuple(boxes_pt),
        image=img,
    )


def render_crop(
    pdf: str | Path | bytes,
    paper: Any,
    *,
    table_id: int | None = None,
    figure_id: int | None = None,
    text_id: int | None = None,
    page: int | None = None,
    dpi: int = 200,
    margin_pt: float = 12.0,
    include_page_overview: bool = True,
    overview_dpi: int = 120,
    max_render_pixels: int = 25_000_000,
    max_render_dimension: int = 10_000,
) -> CropResult:
    """Render visual crop(s) and framed page overview(s) for one export object."""
    if not positive_int(dpi) or not positive_int(overview_dpi):
        raise ValueError("dpi and overview_dpi must be positive integers")
    if not positive_int(max_render_pixels) or not positive_int(max_render_dimension):
        raise ValueError("Render limits must be positive integers")
    if not math.isfinite(margin_pt) or margin_pt < 0:
        raise ValueError("margin_pt must be finite and non-negative")

    data = as_export_dict(paper)
    prov = export_provenance(data)
    if prov.input_format != "pdf":
        raise ValueError("Crop unavailable. This export does not identify a source PDF.")
    if not prov.source_sha256:
        raise ValueError("Crop unavailable. Export has no source.sha256 to verify the PDF.")

    if isinstance(pdf, bytes):
        pdf_bytes = pdf
    else:
        pdf_path = Path(pdf)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf}")
        pdf_bytes = pdf_path.read_bytes()

    pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    if pdf_sha256 != prov.source_sha256:
        raise ValueError("PDF sha256 does not match export source.sha256")

    target_type, target_id, regions = _resolve_target_regions(
        data,
        table_id=table_id,
        figure_id=figure_id,
        text_id=text_id,
        page=page,
    )

    import pypdfium2

    from bibr.ocr.utils import pdfium_lock

    crops: list[RenderedCrop] = []
    overviews: list[RenderedPageOverview] = []

    with pdfium_lock:
        try:
            doc = pypdfium2.PdfDocument(pdf_bytes)
        except pypdfium2.PdfiumError as exc:
            raise ValueError(f"Cannot open source PDF. {exc}") from exc
        try:
            n_pages = len(doc)
            for reg in regions:
                if reg.page < 1 or reg.page > n_pages:
                    raise ValueError(
                        f"page {reg.page} is out of range for PDF with {n_pages} page(s)"
                    )

            # Group boxes per page for framed overviews.
            by_page: dict[int, list[_PlannedRegion]] = {}
            for reg in regions:
                by_page.setdefault(reg.page, []).append(reg)

            rendered_by_key: dict[tuple[int, int], RenderedCrop] = {}
            for pno, page_regs in by_page.items():
                pdf_page = doc[pno - 1]
                try:
                    boxes_for_overview: list[_BoxPt] = []
                    for reg in page_regs:
                        rendered = _render_region(
                            pdf_page,
                            reg,
                            dpi=dpi,
                            margin_pt=margin_pt,
                            max_render_pixels=max_render_pixels,
                            max_render_dimension=max_render_dimension,
                        )
                        rendered_by_key[(reg.page, reg.part_index)] = rendered
                        if reg.bbox_pt is not None:
                            boxes_for_overview.append(reg.bbox_pt)
                    if include_page_overview and target_type != "page":
                        overviews.append(
                            _render_overview(
                                pdf_page,
                                pno,
                                boxes_for_overview,
                                overview_dpi=overview_dpi,
                                max_render_pixels=max_render_pixels,
                                max_render_dimension=max_render_dimension,
                            )
                        )
                finally:
                    pdf_page.close()

            for reg in regions:
                crops.append(rendered_by_key[(reg.page, reg.part_index)])
        except pypdfium2.PdfiumError as exc:
            raise ValueError(f"Cannot render source PDF. {exc}") from exc
        finally:
            doc.close()

    overviews.sort(key=lambda o: o.page)
    return CropResult(
        provenance=prov,
        pdf_sha256=pdf_sha256,
        hash_status="verified",
        target_type=target_type,
        target_id=target_id,
        crops=tuple(crops),
        page_overviews=tuple(overviews),
    )

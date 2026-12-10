"""JATS + PDF multimodal fusion.

Combines native publisher/repository JATS XML (clean prose, exact structure,
native ``<xref>`` citations, structured references) with a researcher's
companion PDF (exact page numbers, bounding boxes for click-to-highlight,
cropped figure images, text-layer recovery of image-only JATS tables, and
XML-vs-PDF statistical discrepancy checks) — with zero VLM startup cost.
"""

from bibr.fusion.fuse import FusionReport, fuse_jats_with_pdf
from bibr.fusion.pairing import is_jats_xml_path, pair_companion_pdfs

__all__ = [
    "FusionReport",
    "fuse_jats_with_pdf",
    "is_jats_xml_path",
    "pair_companion_pdfs",
]

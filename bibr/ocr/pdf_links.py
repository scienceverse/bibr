"""URI link annotations of a PDF: page, rectangle and target URI.

Some publishers print a "[CrossRef]", "[PubMed]" or "Google Scholar" label
after each reference and put the reference's DOI only in that label's link
annotation (MDPI, BMJ, IOP): the text layer never prints it. The reader here
returns every URI link with its rectangle, so a caller can map a link onto the
text beneath it. :func:`doi_from_uri` recognises a DOI link target.

Rectangles are PDF points in the page's user space (origin bottom-left, y up),
the frame the text layer's character boxes use.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import unquote

from bibr.ocr.utils import pdfium_lock
from bibr.utils.text import normalize_doi, unescape_uri


@dataclass(frozen=True)
class PdfUriLink:
    """One URI link annotation on a page."""

    page_index: int
    rect: tuple[float, float, float, float]
    uri: str


def link_text_spans(
    links: list[PdfUriLink],
    chars: list[tuple[str, tuple[float, float, float, float]]],
) -> list[tuple[int, int, int]]:
    """Return (start, end, link index) for visible runs under web links.

    Characters and rectangles are both still in PDF points. Use glyph centres
    because a link rectangle often also clips the line above or below. Index
    the rectangles in horizontal bands to avoid a page scan per link.
    """
    bands: dict[int, list[int]] = defaultdict(list)
    for i, link in enumerate(links):
        if not link.uri.lower().startswith(("http://", "https://")):
            continue
        x0, y0, x1, y1 = link.rect
        # A page-sized hotspot has no meaningful label. Bound the number of
        # buckets even for malformed PDF coordinates.
        if not all(map(math.isfinite, link.rect)) or x1 <= x0 or not 0 < y1 - y0 <= 72:
            continue
        for band in range(int(y0 / 16), int(y1 / 16) + 1):
            bands[band].append(i)
    if not bands:
        return []
    starts = [-1] * len(links)
    ends = [-1] * len(links)
    previous_end = 0
    for pos, (char, box) in enumerate(chars):
        if not char or char.isspace():
            continue
        previous, previous_end = previous_end, pos + 1
        y = (box[1] + box[3]) * 0.5
        if not math.isfinite(y) or not (indices := bands.get(int(y / 16))):
            continue
        x = (box[0] + box[2]) * 0.5
        for i in indices:
            x0, y0, x1, y1 = links[i].rect
            if x0 <= x <= x1 and y0 <= y <= y1:
                if starts[i] == -1:
                    starts[i] = pos
                elif ends[i] != previous:
                    # The rectangle cuts two independent runs with visible
                    # text outside it in between. Neither is a reliable label.
                    starts[i] = -2
                ends[i] = pos + 1
    spans: list[tuple[int, int, int]] = []
    for start, i in sorted((p, i) for i, p in enumerate(starts) if p >= 0):
        end = ends[i]
        if end - start > 512:
            continue
        if spans:
            prev, stop, j = spans[-1]
            # A label wrapped across two lines often has one rectangle per
            # line. Keep separate links on neighbouring words on one line.
            if (
                links[j].uri == links[i].uri
                and start <= stop + 8
                and end - prev <= 512
                and (start <= stop or any(c in {"\r", "\n"} for c, _ in chars[stop:start]))
                and all(c.isspace() for c, _ in chars[stop:start])
            ):
                spans[-1] = (prev, max(stop, end), j)
                continue
        spans.append((start, end, i))
    return spans


def page_uri_links(document, page, page_index: int) -> list[PdfUriLink]:
    """Every URI link annotation on an open *page* of an open *document*.

    Operates on caller-provided pypdfium2 objects; the caller holds
    :data:`bibr.ocr.utils.pdfium_lock`. Links whose action is not a URI (a
    jump inside the document, a launch action) are skipped. The pdfium read is
    the document layer's (:func:`bibr.document.links.read_page_uri_links`), so
    the two never disagree about what a link annotation says.
    """
    # Imported here: bibr.export modules import this one, and must never load the layer.
    from bibr.document import links

    return [
        PdfUriLink(page_index=page_index, rect=rect, uri=uri)
        for rect, uri in links.read_page_uri_links(links.reader_api(), document, page)
    ]


def read_uri_links(
    pdf_bytes: bytes, page_indices: list[int] | tuple[int, ...] | None = None
) -> list[PdfUriLink]:
    """Every URI link annotation in *pdf_bytes*, in page order.

    ``page_indices`` limits the read to those 0-based pages; out-of-range
    indices are ignored.
    """
    import pypdfium2

    links: list[PdfUriLink] = []
    with pdfium_lock:
        document = pypdfium2.PdfDocument(pdf_bytes)
        try:
            count = len(document)
            indices = range(count) if page_indices is None else page_indices
            for page_index in indices:
                if not 0 <= page_index < count:
                    continue
                page = document[page_index]
                try:
                    links.extend(page_uri_links(document, page, page_index))
                finally:
                    page.close()
        finally:
            document.close()
    return links


# HTML entities a publisher left in the URI, sometimes escaped twice
# ("&amp;lt;" for "<"), are undone this many times at most.
_MAX_UNESCAPES = 3


def doi_from_uri(uri: str | None) -> str | None:
    """The DOI a link targets, or None.

    Accepts doi.org / dx.doi.org URLs (http or https) and ``doi:`` URIs, with
    HTML entities and percent-encoding undone. Any other URL, including a
    publisher page whose path merely contains a DOI, returns None, and so
    does a target holding a NUL or a replacement character or that is not
    DOI-shaped once decoded.
    """
    if not uri:
        return None
    text = uri.strip()
    for _ in range(_MAX_UNESCAPES):
        unescaped = unescape_uri(text)
        if unescaped == text:
            break
        text = unescaped
    lower = text.lower()
    if lower.startswith("doi:"):
        candidate = text[4:]
    else:
        for prefix in ("https://", "http://"):
            if lower.startswith(prefix):
                lower = lower[len(prefix) :]
                text = text[len(prefix) :]
                break
        else:
            return None
        for host in ("doi.org/", "dx.doi.org/", "www.doi.org/"):
            if lower.startswith(host):
                candidate = text[len(host) :]
                break
        else:
            return None
    candidate = unquote(candidate.split("#", 1)[0].split("?", 1)[0]).strip()
    if "\x00" in candidate or "\ufffd" in candidate:
        return None
    return normalize_doi(candidate)

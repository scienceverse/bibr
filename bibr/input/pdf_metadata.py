"""Native PDF doc-info metadata harvest.

Born-digital PDFs often carry publisher-set document-info metadata (Title,
a DOI in Subject/Keywords, a keyword list). Reading it is free — but
doc-info is also routinely junk: word processors stamp the source filename
as Title ("Microsoft Word - draft_v3.docx") and the submitting user as
Author. Every harvested field therefore passes a guard. Field decisions can
fill empty unowned fields from ``doc_info_candidates``. A verified title can
also corroborate a word boundary, glyph or repeated heading in the selected
record (``title_candidates``). The harvested
DOI is no candidate: the identity stage alone chooses the DOI, and reads the
PDF's document information itself, as agreement evidence only.

Title guard: accepted only when it is verifiably PRINTED on the first page
(token containment against the native first-page text, hyphenation- and
line-wrap-tolerant). Without usable verification text (scanned PDF) the
title is rejected outright — the junk rate of unverifiable doc-info titles
is too high.
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any

from bibr.utils.text import normalize_doi

logger = logging.getLogger(__name__)

# The DOI character set of ``doi_identity``: parentheses belong to Elsevier PII
# DOIs ("10.1016/S2255-4971(15)30333-5"), and a comma ends the DOI in a
# comma-separated Keywords field.
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_JUNK_TITLE_RE = re.compile(
    r"(?i)(microsoft word|powerpoint|libreoffice|untitled"
    r"|\.docx?\b|\.tex\b|\.pdf\b|\.dvi\b|\.qxd\b|\.indd\b|\.fm\b)"
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Below this much first-page text there is nothing meaningful to verify a
# title against (blank/scanned page), so title harvesting is disabled.
_MIN_VERIFICATION_CHARS = 200

# Fraction of the title's tokens that must appear on the first page.
_TITLE_TOKEN_MATCH_RATIO = 0.8


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _title_printed_on_page(title: str, page_text: str) -> bool:
    # Undo hyphenated line wraps ("Atten-\ntion" → "Attention") before
    # tokenizing so a wrapped printed title still matches.
    dehyphenated = re.sub(r"-\s*\n\s*", "", page_text)
    if len(dehyphenated) < _MIN_VERIFICATION_CHARS:
        return False
    page_tokens = set(_tokens(dehyphenated))
    title_tokens = _tokens(title)
    if not title_tokens:
        return False
    matched = sum(1 for t in title_tokens if t in page_tokens)
    return matched / len(title_tokens) >= _TITLE_TOKEN_MATCH_RATIO


def _harvest_title(info: dict[str, Any], first_page_text: str) -> str | None:
    title = str(info.get("Title") or "").strip()
    # Publishers sometimes store literal XML character references in
    # Info/Title. Decode only complete numeric entities before verification.
    if "&#" in title:
        title = re.sub(r"&#(?:\d{1,7}|[xX][0-9a-fA-F]{1,6});", lambda m: html.unescape(m[0]), title)
    if len(title) < 8:
        return None
    if _JUNK_TITLE_RE.search(title):
        return None
    if not any(c.isalpha() for c in title):
        return None
    if not _title_printed_on_page(title, first_page_text):
        return None
    return title


def _harvest_doi(info: dict[str, Any]) -> str | None:
    for field in ("Subject", "Keywords"):
        m = _DOI_RE.search(str(info.get(field) or ""))
        if m:
            doi = normalize_doi(m.group(0))
            if doi:
                return doi
    return None


def _harvest_keywords(info: dict[str, Any]) -> list[str] | None:
    raw = str(info.get("Keywords") or "").strip().rstrip(" .;")
    if not raw:
        return None
    sep = ";" if ";" in raw else ","
    candidates = [k.strip() for k in raw.split(sep) if k.strip()]
    # Same shape heuristic as the section-scrape recovery in post_parse:
    # a plausible keyword list is short entries without sentence periods
    # (this also rejects URLs and DOIs masquerading as keywords).
    if not (1 <= len(candidates) <= 15):
        return None
    if not all(len(k) <= 80 and "." not in k and any(c.isalpha() for c in k) for k in candidates):
        return None
    return candidates


def _byline_name_pattern(name: str) -> re.Pattern[str]:
    # A full name, with any of its spaces missing, followed by a raised
    # affiliation number. A suffix of a longer surname must never match.
    words = r"(\s*)".join(re.escape(word) for word in name.split())
    return re.compile(r"(?<![^\W\d_])" + words + r"(?=\s*\d{1,2}\b)")


def _author_spaces(raw: str, page: str) -> list[str]:
    """Space hints only. Never take names or their order from PDF metadata.

    The PDF text layer sometimes loses a space inside a name, leaving the
    tagger with a single word such as 'NadiaRivera'. Require three distinct
    full names in the creator list to be printed with byline numbers
    on this page. Keep only the ones that lost an internal space.
    """
    if not page or not raw or len(raw) > 16000:
        return []
    entries = raw.split(";" if ";" in raw else ",")
    if len(entries) < 3:
        return []
    names: dict[str, set[str]] = {}
    for entry in entries:
        parts = entry.split()
        if (
            2 <= len(parts) <= 6
            and len(entry) <= 80
            and entry.strip()[:1].isupper()
            and all(re.fullmatch(r"[^\W\d_](?:[^\W\d_]|[.'’-])*", word) for word in parts)
        ):
            names.setdefault("".join(parts).casefold(), set()).add(" ".join(parts))
    confirmed = 0
    repairs: list[str] = []
    for values in names.values():
        if len(values) != 1:
            continue
        name = next(iter(values))
        match = _byline_name_pattern(name).search(page)
        if match:
            confirmed += 1
            if "" in match.groups() and all(
                gap or word[0].isupper()
                for gap, word in zip(match.groups(), name.split()[1:], strict=True)
            ):
                repairs.append(name)
    return repairs if confirmed >= 3 else []


def restore_author_spaces(text: str, repairs: list[str]) -> str:
    """Insert only corroborated word boundaries in a front-tagger input."""
    for name in repairs:
        first, *rest = name.split()
        if first not in text:
            continue

        def spaced(match: re.Match[str], first: str = first, rest: list[str] = rest) -> str:
            return first + "".join(
                (gap or " ") + word for gap, word in zip(match.groups(), rest, strict=True)
            )

        text = _byline_name_pattern(name).sub(spaced, text)
    return text


def pdf_creator_names(pdf: bytes, info: dict[str, Any], page: str) -> tuple[str, ...]:
    """Read an unambiguous Dublin Core creator sequence as spelling evidence.

    An embedded figure, an attachment, or an earlier revision can carry its
    own XMP packet. Accept only one simple, uncompressed sequence whose first
    name agrees with the document's Author field and whose surname is printed
    on the page. Spacing fixes require exact printed names. Expanding any
    initials also requires the entire ordered byline to agree.
    """
    first = str(info.get("Author") or "").strip()
    if not first or len(first) > 120 or len(first.split()) < 2 or first.split()[-1] not in page:
        return ()
    start = pdf.find(b"<dc:creator>")
    if start < 0 or pdf.find(b"<dc:creator>", start + 1) >= 0:
        return ()
    end = pdf.find(b"</dc:creator>", start, start + 65536)
    if end < 0:
        return ()
    sequence = pdf[start + len(b"<dc:creator>") : end].strip()
    if not (sequence.startswith(b"<rdf:Seq>") and sequence.endswith(b"</rdf:Seq>")):
        return ()
    # Read only plain list items. No general XML parsing or entity resolution.
    items = re.findall(rb"<rdf:li>([^<>]{2,240})</rdf:li>", sequence)
    if len(items) < 2 or len(items) != sequence.count(b"<rdf:li"):
        return ()
    try:
        names = tuple(" ".join(html.unescape(item.decode()).split()) for item in items)
    except UnicodeDecodeError:
        return ()
    return names if names[0] == first else ()


def harvest_docinfo(
    info: dict[str, Any], first_page_text: str, *, pdf_bytes: bytes | None = None
) -> dict[str, Any]:
    """Harvest guarded metadata from a PDF document-info dict.

    Returns a dict with any of ``title``/``doi``/``keywords`` that passed
    their guards (possibly empty). Internal byline hints require proof
    from the printed page and never enter ``doc_info_candidates``.
    """
    out: dict[str, Any] = {}
    title = _harvest_title(info, first_page_text)
    if title:
        out["title"] = title
    doi = _harvest_doi(info)
    if doi:
        out["doi"] = doi
    keywords = _harvest_keywords(info)
    if keywords:
        out["keywords"] = keywords
    creators = pdf_creator_names(pdf_bytes, info, first_page_text) if pdf_bytes else ()
    if creators:
        out["_pdf_creators"] = creators
    repairs = _author_spaces(";".join(creators) or str(info.get("Author") or ""), first_page_text)
    if repairs:
        out["_author_spaces"] = repairs
    return out


def read_docinfo(doc: Any) -> dict[str, Any]:
    """Read the fields used for metadata and for corroborating byline spaces."""
    info = {k: doc.get_metadata_value(k) for k in ("Title", "Subject", "Keywords")}
    try:
        info["Author"] = doc.get_metadata_value("Author")
    except Exception:
        logger.debug("PDF byline spacing hints unavailable", exc_info=True)
    return info


def harvest_pdf_metadata(pdf_bytes: bytes, first_page_text: str) -> dict[str, Any]:
    """Read the doc-info dictionary from *pdf_bytes* and harvest it.

    Best-effort: any pdfium failure returns ``{}``. Callers run this off the
    event loop (it takes the shared pdfium lock).
    """
    from bibr.ocr.utils import pdfium_lock

    try:
        import pypdfium2 as pdfium

        with pdfium_lock:
            doc = pdfium.PdfDocument(pdf_bytes)
            try:
                info = read_docinfo(doc)
            finally:
                doc.close()
    except Exception:
        logger.debug("PDF doc-info read failed", exc_info=True)
        return {}
    return harvest_docinfo(info, first_page_text)

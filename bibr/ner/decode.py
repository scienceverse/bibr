"""Pure BIO-span decoder for the ref parser.

Turns a parallel ``(tags, offsets)`` sequence over an original reference string
into ``{field: verbatim_text}``, where ``field`` is the BIO field name (the part
after the ``B-``/``I-`` prefix, e.g. ``AUTHOR``, ``TITLE``, ``YEAR``). Disjoint
spans for the same field are joined with a single space, except adjacent
``AUTHOR``/``EDITOR`` spans whose intervening ``O`` text is a printed author-list
separator (comma, semicolon, ampersand, or conjunction), which is preserved so
multi-author lists do not collapse into a single run-on string. No torch / model
deps, so it is cheap to unit-test.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Fields whose consecutive spans represent items of a printed name list.
_LIST_SEPARATOR_FIELDS = frozenset({"AUTHOR", "EDITOR"})
_LIST_PUNCT = r"[,;&/、，；・·＆]"
_LIST_WORD_CONJ = r"(?:(?i:and|und|et|ve|dan|og|och|en|ed|és|și|та|и)|[yie])"
_LIST_SCRIPT_CONJ = r"[و和与與및]"
# Intervening text between two adjacent AUTHOR or EDITOR spans carrying only
# printed list punctuation or a conjunction (never digits, years, or labels).
_AUTHOR_LIST_SEP_RE = re.compile(
    rf"^(?:"
    rf"\.?\s*{_LIST_PUNCT}(?:\s*{_LIST_PUNCT})*(?:\s*{_LIST_WORD_CONJ}\s+|\s*{_LIST_SCRIPT_CONJ}\s*|\s*)"
    rf"|\.?[ \t\r\n]+{_LIST_WORD_CONJ}[ \t\r\n]+"
    rf"|\s*{_LIST_SCRIPT_CONJ}\s*"
    rf")$"
)
_WS_RUN_RE = re.compile(r"\s+")

# A whole page range the tagger dropped into the PAGE_RANGE_END slot without
# tagging its start ("20-26", "41–49", "S13-S20"). Both sides must carry a
# digit; a leading/trailing letter is allowed for supplement/article labels.
_PAGE_SPAN_RE = re.compile(
    r"^([A-Za-z]{0,2}\d{1,6}[A-Za-z]?)\s*[-–—]{1,2}\s*([A-Za-z]{0,2}\d{1,6}[A-Za-z]?)$"
)

# A publication year printed as its own token inside a YEAR span
# ("18.11.2011", "March 3, 2011", "2011a", "1398/2019", or Solar/Islamic
# Hijri "1403"). Gregorian years (1500..2099) take precedence whenever both
# calendars appear; Solar/Lunar Hijri (1300..1499) is used only as fallback.
_GREGORIAN_YEAR_IN_SPAN_RE = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
_HIJRI_YEAR_IN_SPAN_RE = re.compile(r"(?<!\d)(1[34]\d\d)(?!\d)")

# BIO field name -> PaperReference field name. Every field type in the tag
# scheme has a target: the five that used to be dropped here (ARXIV, PMID,
# SERIES, ACCESS_DATE, NOTE) were trained -- PMID reaches 0.947 F1 on the
# JATS-supervised corpus -- and then thrown away at decode. YEAR is the one
# exception, handled below because it is the only field converted to an int.
# ``test_every_tagged_field_reaches_paper_reference`` guards the invariant.
_FIELD_TO_PAPER_REF: dict[str, str] = {
    "TITLE": "title",
    "AUTHOR": "authors",
    "CONTAINER": "container",
    "VOLUME": "volume",
    "ISSUE": "issue",
    "DOI": "doi",
    "PAGES": "first_page",
    "PAGE_RANGE_START": "first_page",
    "PAGE_RANGE_END": "last_page",
    "PUBLISHER": "publisher",
    "URL": "url",
    "EDITION": "edition",
    "EDITOR": "editors",
    "ARXIV": "arxiv",
    "PMID": "pmid",
    "SERIES": "series",
    "ACCESS_DATE": "access_date",
    "NOTE": "note",
}


def decode_bio_spans(
    tags: list[str],
    offsets: list[tuple[int, int]],
    text: str,
) -> dict[str, str]:
    """Decode BIO ``tags`` (aligned to ``offsets``) into ``{field: text}``."""
    raw_spans: list[tuple[str, int, int]] = []
    cur_field: str | None = None
    cur_start: int | None = None

    for tag, (ts, _te) in zip(tags, offsets, strict=False):
        if tag.startswith("B-"):
            if cur_field is not None and cur_start is not None:
                raw_spans.append((cur_field, cur_start, ts))
            cur_field = tag[2:]
            cur_start = ts
        elif tag.startswith("I-"):
            field = tag[2:]
            if cur_field != field:
                if cur_field is not None and cur_start is not None:
                    raw_spans.append((cur_field, cur_start, ts))
                cur_field = field
                cur_start = ts
        else:  # "O" (or anything non-B/I)
            if cur_field is not None and cur_start is not None:
                raw_spans.append((cur_field, cur_start, ts))
            cur_field = None
            cur_start = None

    if cur_field is not None and cur_start is not None:
        last_end = offsets[-1][1] if offsets else len(text)
        raw_spans.append((cur_field, cur_start, last_end))

    # Keep non-empty trimmed spans in document order so we know whether two
    # spans of the same field were separated only by "O" tokens.
    ordered: list[tuple[str, int, int, str]] = []
    for field, s, e in raw_spans:
        if e <= s:
            continue
        raw_slice = text[s:e]
        stripped = raw_slice.strip()
        if not stripped:
            continue
        lead = len(raw_slice) - len(raw_slice.lstrip())
        trail = len(raw_slice) - len(raw_slice.rstrip())
        ordered.append((field, s + lead, e - trail, stripped))

    by_field: dict[str, list[tuple[int, int, int, str]]] = {}
    for pos, (field, s, e, stripped) in enumerate(ordered):
        by_field.setdefault(field, []).append((pos, s, e, stripped))

    out: dict[str, str] = {}
    for field, items in by_field.items():
        if field not in _LIST_SEPARATOR_FIELDS or len(items) == 1:
            out[field] = " ".join(stripped for _, _, _, stripped in items)
            continue
        pieces = [items[0][3]]
        prev_pos, _, prev_end, _ = items[0]
        for pos, start, end, stripped in items[1:]:
            sep = " "
            if pos == prev_pos + 1 and prev_end <= start:
                gap = text[prev_end:start]
                if _AUTHOR_LIST_SEP_RE.match(gap):
                    sep = _WS_RUN_RE.sub(" ", gap)
            pieces.append(sep)
            pieces.append(stripped)
            prev_pos, prev_end = pos, end
        out[field] = "".join(pieces)
    return out


def _split_page_span(out: dict[str, str | int]) -> None:
    """Repair a dashed span left whole in the ``last_page`` slot, in place.

    The tagger routinely emits ``PAGE_RANGE_END`` for the entire "20-26" span
    and leaves the start token ``O``, which exports a ``last_page`` with a null
    ``first_page``. Splitting is only applied when it cannot destroy a value:
    ``first_page`` must be absent, or already equal to the span's start.
    """
    last = out.get("last_page")
    if not isinstance(last, str):
        return
    match = _PAGE_SPAN_RE.match(last.strip())
    if match is None:
        return
    start, end = match.group(1), match.group(2)
    first = out.get("first_page")
    if first is None:
        out["first_page"] = start
    elif not (isinstance(first, str) and first.strip() == start):
        # Independently tagged, disagreeing start — don't guess which is right.
        logger.debug("last_page span %r disagrees with first_page %r; left as-is", last, first)
        return
    out["last_page"] = end


def map_fields_to_paper_ref(raw: dict[str, str]) -> dict[str, str | int]:
    """Map BIO field names (``AUTHOR``, ``TITLE``, ``YEAR``, ...) to the flat
    dict of ``PaperReference`` field names expected by ``RefParser.parse``.

    ``YEAR`` is converted to an int from its first four digits; a non-numeric
    year (e.g. "in press", "n.d.") is dropped. Unmapped fields are skipped.
    Both ``PAGES`` and ``PAGE_RANGE_START`` map to ``first_page``; when both are
    present, the more specific ``PAGE_RANGE_START`` wins. A dashed span left
    whole in the last-page slot is split into ``first_page`` / ``last_page``.
    """
    out: dict[str, str | int] = {}
    for field, value in raw.items():
        if field == "PAGES" and "PAGE_RANGE_START" in raw:
            logger.debug(
                "Both PAGES and PAGE_RANGE_START tagged; keeping PAGE_RANGE_START for first_page"
            )
            continue
        if field == "YEAR":
            # Prefer a standalone Gregorian year (1500..2099) whenever present
            # (e.g. "1398/2019", "1398 (2019)", "1439/2018"), falling back to a
            # Solar/Lunar Hijri year (1300..1499) only when no Gregorian year
            # appears. Reject 2-3 digit fragments ("23", "145") and non-year
            # digit concatenations ("18.11" -> 1811).
            standalone = _GREGORIAN_YEAR_IN_SPAN_RE.search(value) or _HIJRI_YEAR_IN_SPAN_RE.search(
                value
            )
            if standalone is not None:
                out["year"] = int(standalone.group(1))
            continue
        paper_field = _FIELD_TO_PAPER_REF.get(field)
        if paper_field is not None:
            out[paper_field] = value
    _split_page_span(out)
    return out

"""Pending-footnote buffer.

Footnotes appear inline in OCR reading order but must be relocated to a
dedicated 'Footnote N' section after the main body. This buffer
accumulates them as they arrive and surfaces them in document order
during ``create_content_sections``.

Previously a single instance var on PDFParser; extracted here so the
record format is colocated with the buffering logic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from bibr.utils.text import doi_before_notice

# The marker a footnote is printed with: a number, or one of the conventional
# footnote symbols (optionally doubled, as in "††"; "∗" is the asterisk
# operator many typesets print). Anchored at the start and required to be
# followed by whitespace or a bracket so an opening word is never mistaken for
# a marker. A superscript number the text layer glued to the note's first word
# ("10Beginning of …") counts too, but only before a capitalised word: "3D
# printing", "5HT" and "19th" open with a number of their own.
_PRINTED_MARKER_RE = re.compile(
    r"^\s*(?:([0-9]{1,3}|[*∗†‡§¶#]{1,3})\s*[).\]]?\s+|([0-9]{1,3})(?=[A-Z][a-z]))"
)


def printed_marker(text: str) -> str | None:
    """Extract the marker a footnote was printed with, if it carries one.

    Footnote xrefs used the buffer ordinal, which only coincides with the
    printed marker when every footnote in the paper was captured, in order,
    exactly once. Papers that restart numbering per page, use symbols, or lose
    one footnote to OCR then exported xref contents that match nothing a reader
    can see on the page.
    """
    match = _PRINTED_MARKER_RE.match(text)
    return (match.group(1) or match.group(2)) if match else None


# What a note about the authors says: whom to write to, or who did as much.
_ABOUT_AUTHORS_RE = re.compile(
    r"^(?:co-?)?correspond(?:ing|ence)\b|^to whom correspondence\b"
    r"|\bcontributed\s+equally(?!\s+to\s+the\s+(?!work|study|paper|article|manuscript))"
    r"|^equal\s+contributions?\b|\b(?:co-?|shared?\s+)(?:first|senior|last)\s+author"
    r"|^(?-i:(?:[A-Z][\w.'’‑-]*|d[aeiou]s?|del|la|v[ao]n|der)\s+){1,8}[\w.+-]+@[\w.-]+\.\w+(?:$|;)",
    re.IGNORECASE,
)
# An address whose institution bears no name of a kind: "Northwell Health,
# Manhasset, NY, USA". Every part of it opens with a capital or a number, and the
# last one is a country.
_PLACE_LIST_RE = re.compile(r"(?:[A-Z\d][^,;]*,\s*){2,}([A-Z][^,;]*)")
# A work that a note cites has its year in brackets, or ends with the year or a page:
# "Ministry of Health, Annual Report (Oslo, 1990), 12."
_CITED_WORK_RE = re.compile(
    r"\([^()]*\b(?:1[5-9]|20)\d\d[a-z]?\)"
    r"|[,.]\s*(?:\d{1,3}(?:\s*[-–]\s*\d{1,3})?|(?:1[5-9]|20)\d\d)\.?$"
)


def marks_an_author(text: str, *, front_page: bool) -> bool:
    """Whether the mark of a note stands beside an author's name.

    A note that names the corresponding author or says who contributed equally
    does. So does an address, but only on the *front_page* of a paper: later
    notes name institutions as the source of something.
    """
    from bibr.extract.affiliation_rules import _is_country
    from bibr.front_tagger.assemble import _reads_as_affiliation

    note = _PRINTED_MARKER_RE.sub("", text, count=1).strip()
    if _ABOUT_AUTHORS_RE.search(note):
        return True
    if not front_page:
        return False
    places = _PLACE_LIST_RE.fullmatch(note)
    return (places is not None and _is_country(places[1])) or (
        _reads_as_affiliation(note) and _CITED_WORK_RE.search(note) is None
    )


class FootnoteBuffer:
    """Buffer for footnote records pending relocation to a Footnotes section.

    Each record is a 5-tuple ``(text, page_number, body_section_id,
    deferred_text_index, from_ocr)`` — the index lets
    ``create_content_sections`` find the nearest preceding sentence after
    segmentation populates real text_ids, and ``from_ocr`` is False when the
    note was read from the PDF text layer.
    """

    def __init__(self) -> None:
        self._records: list[tuple[str, int, int, int, bool]] = []
        self._seen: set[tuple[str, int]] = set()

    def record(
        self,
        *,
        text: str,
        page_number: int,
        body_section_id: int,
        deferred_text_index: int,
        from_ocr: bool = True,
    ) -> None:
        """Append a footnote record (deferred to create_content_sections).

        Identical text on the same page is dropped. Layout routinely emits the
        same page-bottom note twice — once per column, or once per overlapping
        region the resolver did not collapse — and each copy became its own
        "Footnote N" section and its own xref, inflating both and pushing every
        later footnote's number off by one. The same text on a *different*
        page is kept: repeating a note per page is a real convention.
        """
        # A second box over the copyright notice may also contain the
        # preceding DOI line. Retain the notice without repeating the DOI.
        doi = doi_before_notice(text)
        if doi and (doi, page_number) in self._seen:
            text = text[len(doi) :].lstrip()
        key = (" ".join(text.split()), page_number)
        if key in self._seen:
            return
        self._seen.add(key)
        self._records.append((text, page_number, body_section_id, deferred_text_index, from_ocr))

    def shift_deferred_indices(self, position: int, delta: int = 1, *, ties_from: int = 0) -> None:
        """Shift every record after *position*, and ties captured later, by *delta*.

        Inserting a deferred entry ahead of a footnote moves the entry the
        footnote's ``deferred_text_index`` points at, so the anchor follows
        it (see ``replay_unowned_captions``). A record at exactly *position*
        shifts only when it is record number *ties_from* or later (0-based,
        in capture order), i.e. when it was captured after the inserted
        entry. One captured earlier was printed before it and keeps its index.
        """
        self._records = [
            (
                text,
                page,
                section,
                (
                    index + delta
                    if index > position or (index == position and ordinal >= ties_from)
                    else index
                ),
                from_ocr,
            )
            for ordinal, (text, page, section, index, from_ocr) in enumerate(self._records)
        ]

    def __len__(self) -> int:
        """Number of records captured so far."""
        return len(self._records)

    def __iter__(self) -> Iterator[tuple[str, int, int, int, bool]]:
        """Iterate records in insertion order without consuming the buffer."""
        return iter(self._records)

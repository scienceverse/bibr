"""Locate clickable labels in PDF prose, including captions and footnotes.

A printed address has its own detector. For an annotation on words ("data
repository", "Movie 2"), the destination cannot be inferred from the text.
Require the actual glyphs under the annotation in a sentence on its page.
Use surrounding words to resolve repeated labels and short anchors.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSentence,
    PaperSupplement,
    PaperURLLink,
)
from bibr.structure.annotation_links import decode_unreserved
from bibr.structure.implicit_sections import title_prose_ids
from bibr.structure.table_links import web_target
from bibr.utils.text import clean_extracted_url, is_url_safe_doi, strip_spurious_doi_resolver

if TYPE_CHECKING:
    from bibr.models import PaperMetadata
    from bibr.structure.assembler import DocumentAssembler

# Ignore line breaks, discretionary hyphens and differences between typeset
# dashes while matching. The exported label always comes from the sentence.
_GAPS = re.compile(r"[\s\u00ad\u200b-\u200d\u2060\ufeff\ufffe\u2010-\u2015\u2212-]+")
_ADDRESS = re.compile(r"(?:https?://|www\.|(?:doi:)?10\.\d{4,9}/)", re.I)
_CITATION = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\b")
_NAVIGATION = re.compile(
    r"openaccess|checkforupdates|crossref|pubmed|googlescholar|readonline|viewarticle"
    r"|metrics&more|articlerecommendations|permissions|reprints|copyright"
    r"|digitalobjectidentifier|articleunderreview|academiceditor.*",
    re.I,
)
_LICENSE = re.compile(
    r"open.access.article|distributed under|this (?:article|work|paper) (?:is|may)"
    r"|copyright|©|licen[cs]ed under|(?:to view|see) a copy of (?:this|the) licen[cs]e",
    re.I,
)
_SUPPLEMENT_SECTION = re.compile(
    r"\b(?:suppl(?:ement(?:al|ary)?)?|supporting information|(?:multimedia|online) appendix|additional files?|checklist)\b",
    re.I,
)
_FILE_INFO = re.compile(
    r"(?:\bfile\b.*\b\d+(?:[.,]\d+)?\s*[kmgt]?b\b|\((?:docx?|xlsx?|pdf|csv|pptx?|zip|tiff?|jpe?g|png|mp4|mov)\))",
    re.I,
)
_FILE_EXT_TAG = re.compile(
    r"^(?:docx?|xlsx?|pdf|csv|pptx?|zip|tiff?|jpe?g|png|mp4|mov)$",
    re.I,
)
_SUPPL_FILE_URL = re.compile(r"/suppl_file/", re.I)
_ASSET = re.compile(
    r"(?:S\d+(?:\s+\w+){1,3}|(?:supplement(?:ary|al)?|additional|multimedia)\s+(?:file|appendix|figure|table|data)\s*\d+|checklist\s*\d+)",
    re.I,
)


def _compact(text: str) -> str:
    return _GAPS.sub("", text)


def _anchor(row: dict[str, Any]) -> str:
    value = row.get("anchor")
    return value if isinstance(value, str) else ""


def keep_link_labels_together(
    assembler: DocumentAssembler, segments: list[list[str]], rows: list[dict[str, Any]]
) -> list[list[str]]:
    """Undo a sentence break between two words of one clickable phrase.

    A file name or a lab name sometimes looks like two short sentences to
    the segmenter. Require the uninterrupted phrase in the source paragraph
    and under a link on that page. Never join across terminal punctuation.
    """
    labels: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        label = " ".join(_anchor(row).split()).strip(".,;:")
        if (
            " " in label
            and row.get("page")
            and not _ADDRESS.search(_compact(label))
            and web_target(row.get("uri"))
        ):
            labels[row["page"]].add(label)
    if not labels:
        return segments
    result = segments.copy()
    entries = (entry for entry in assembler if entry.needs_segmentation)
    for i, (entry, parts) in enumerate(zip(entries, segments, strict=False)):
        if len(parts) < 2 or entry.page_spans or entry.page_number not in labels:
            continue
        phrases = [label for label in labels[entry.page_number] if label in entry.text]
        if not phrases:
            continue
        joined = [parts[0]]
        for part in parts[1:]:
            left, right = joined[-1].rstrip(), part.lstrip()
            if left and right and left[-1].isalnum() and right[0].isalnum():
                both = left + " " + right
                if any(
                    label in both and label not in left and label not in right for label in phrases
                ):
                    joined[-1] = both
                    continue
            joined.append(part)
        result[i] = joined
    return result


@dataclass
class _Passage:
    """Lazy character mapping shared by all the annotations on a sentence."""

    sent: PaperSentence

    @cached_property
    def text(self) -> str:
        return _compact(self.sent.text)

    @cached_property
    def positions(self) -> list[int]:
        return [i for i, c in enumerate(self.sent.text) if not _GAPS.fullmatch(c)]

    def offsets(self, start: int, end: int) -> tuple[int, int]:
        return self.positions[start], self.positions[end - 1] + 1

    def overlaps(self, row: dict[str, Any]) -> bool | None:
        """A sentence has paragraph geometry at best. Don't assume a line box."""
        rect = row.get("bbox")
        if (
            not isinstance(rect, (list, tuple))
            or len(rect) != 4
            or not all(isinstance(n, (int, float)) for n in rect)
        ):
            return None
        x, y = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        known = False
        for region in self.sent.provenance:
            if region.page_no == row["page"] and region.bbox:
                known = True
                x0, y0, x1, y1 = region.bbox
                if x0 - 4 <= x <= x1 + 4 and y0 - 4 <= y <= y1 + 4:
                    return True
        return False if known else None


def _web_address(uri: object) -> str | None:
    url = web_target(uri)
    if not url or "\ufffd" in url:
        return None
    url = decode_unreserved(url)
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").removeprefix("www.")
        _ = parts.port
    except ValueError:
        return None
    if (
        "." not in host
        or any(
            not part or not part.replace("-", "").isalnum() for part in host.rstrip(".").split(".")
        )
        or parts.username is not None
        or not any(c.isalpha() for c in host)
    ):
        return None
    # Some typesetters escape even the separator after the parameter name.
    # Never unquote delimiters *inside* a value or turn %2F into a path break.
    if "=" not in parts.query and re.match(r"^[\w.-]+%3[dD]", parts.query):
        query = re.sub("%3[dD]", "=", parts.query, count=1)
        url = parts._replace(query=query).geturl()
    return url


def _destination(link: dict[str, Any], label: str, doi: str) -> str | None:
    """A web target on words, excluding navigation, bylines and citation links."""
    if not label or _ADDRESS.search(label) or _NAVIGATION.fullmatch(label):
        return None
    url = _web_address(link.get("uri"))
    if not url:
        return None
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    if host in {"orcid.org", "crossmark.crossref.org", "paperpile.com"}:
        return None
    path = unquote(parts.path).casefold()
    if host == "icmje.org" and "disclosure" in path:
        return None
    if path.startswith(("/action/", "/author/", "/authors/", "/profile/")):
        return None
    if link["page"] == 1 and path.startswith(("/journals/", "/journal/", "/gateways/")):
        return None
    if host == "ncbi.nlm.nih.gov" and label.isdigit() and "pubmed" in url.casefold():
        return None
    # An anchor on words pointing to this article's own page or bare DOI is an
    # internal cross-reference, not an external link (supplemental endpoints
    # carry /suppl or a query like ?goto=supporting-info).
    if doi and (
        path.rstrip("/").endswith("/" + doi + "/full")
        or (
            path.rstrip("/").endswith("/" + doi)
            and (parts.fragment or (not parts.query and "/suppl" not in path))
        )
    ):
        return None
    if host in {"doi.org", "dx.doi.org"} and not any(c.isalpha() for c in label):
        return None
    if _CITATION.search(link["anchor"]) and ("(" in label or "etal" in label.casefold()):
        return None
    return url


def _agreement(left: str, right: str) -> int:
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return min(len(left), len(right))


def _locate(
    link: dict[str, Any],
    label: str,
    sentences: list[_Passage],
    cited: dict[int, list[tuple[int, int]]],
) -> tuple[PaperSentence, int, int] | None:
    before = _compact(link.get("before") or "")[::-1]
    after = _compact(link.get("after") or "")
    if len(label) < 5 and len(before) + len(after) < 6:
        return None
    best = None
    high = -1
    for passage in sentences:
        sent, text = passage.sent, passage.text
        start = text.find(label)
        if start < 0:
            continue
        overlaps = passage.overlaps(link)
        while start >= 0:
            end = start + len(label)
            lo, hi = passage.offsets(start, end)
            left = text[max(0, start - len(before)) : start][::-1]
            score = _agreement(before, left) + _agreement(after, text[end : end + len(after)])
            start = text.find(label, end)
            # Geometry can break ties between otherwise identical text in
            # different columns. A paragraph box alone cannot place a digit.
            if overlaps is False and score < 12:
                continue
            if len(label) < 5 and score < 6:
                continue
            score += 8 if overlaps else 0
            if score < high:
                continue
            if lo and sent.text[lo - 1].isalnum() and label[0].isalnum():
                continue
            # A link may end immediately before a panel ("Figure S1A") or
            # a superscript citation ("GitHub68"). The latter must have a
            # separate bibliography span starting exactly there.
            if (
                hi < len(sent.text)
                and sent.text[hi].isalnum()
                and label[-1].isalnum()
                and not (
                    after.startswith(sent.text[hi])
                    and score >= 6
                    and (
                        (label[-1].isdigit() and sent.text[hi].isupper())
                        or (
                            sent.text[hi].isdigit()
                            and any(a == hi for a, _ in cited.get(sent.text_id, ()))
                        )
                    )
                )
            ):
                continue
            best = (sent, lo, hi) if score > high else None
            high = score
    return best


_SUPPL_NARRATIVE_AFTER_PERIOD = re.compile(
    r"^\s*(?:the\s+supporting\s+information\b|(?:describes?|shows?|presents?|summarizes?|contains?|includes?|provides?|lists?)\b)",
    re.I,
)
_SUPPL_LISTING_DELIM = re.compile(r"^(?:\s*\([^)]+\))?\s*(?:$|([:.\u2013\u2014-]))")


def _is_outside_supplement_listing(text: str) -> bool:
    if m := _ASSET.match(text):
        return bool(_SUPPL_LISTING_DELIM.match(text[m.end() :]))
    if (m := _SUPPLEMENT_SECTION.match(text)) and _FILE_INFO.search(text):
        tail = text[m.end() :]
        delim = _SUPPL_LISTING_DELIM.match(tail)
        if not delim:
            return False
        return not (
            delim.group(1) == "." and _SUPPL_NARRATIVE_AFTER_PERIOD.search(tail[delim.end() :])
        )
    return False


def _supplement(
    sent: PaperSentence, header: str, label: str, url: str = ""
) -> tuple[str, bool] | None:
    """Identify a supplement link as ``(label, has_caption)``.

    Inventory listings under a supplement heading attach ``sent.text_id`` as a
    supplement caption. Narrative prose mentions outside supplement headings
    with a downloadable ``/suppl_file/`` target still register in
    ``supplements[]`` without turning the prose sentence into ``kind='caption'``.
    """
    in_supp_section = bool(_SUPPLEMENT_SECTION.search(header) or _ASSET.match(header))
    text = sent.text.strip(" []")
    if in_supp_section:
        if _FILE_INFO.search(text) and (
            _FILE_INFO.search(label)
            or label.lower() == "download file"
            or _FILE_EXT_TAG.fullmatch(label.strip())
        ):
            return header, True
        if _ASSET.fullmatch(label) and (text.startswith(label) or _FILE_INFO.search(text)):
            return label, True
        return None
    # Outside a Supplementary heading, route clickable supplementary-file
    # downloads on generic SI/file-format anchors (e.g. "Supporting
    # Information", "PDF") to supplements[], while keeping specific asset
    # references ("Figure S4", "Movie 1") in url[].
    if url and _SUPPL_FILE_URL.search(urlsplit(url).path):
        cleaned_label = label.strip()
        if (
            _SUPPLEMENT_SECTION.fullmatch(cleaned_label)
            or _FILE_INFO.search(cleaned_label)
            or _FILE_EXT_TAG.fullmatch(cleaned_label)
        ):
            return cleaned_label, _is_outside_supplement_listing(text)
    return None


_WEB_PREFIX = re.compile(r"^(?:https?://)?(?:www\.)?", re.I)
_WRAP_CHARACTERS = re.compile(r"[\s\u00ad\u200b-\u200d\u2060\ufeff]+")
_ENCODED_LINE_BREAK = re.compile(r"%0[9ad]", re.I)
_PRINTED_DOI = re.compile(r"^(?:dx\.)?doi\.org/10\.\d{4,9}/", re.I)


def _address_key(address: str) -> str:
    # Unlike a label a path or accession can differ by a single hyphen.
    address = _WRAP_CHARACTERS.sub("", address).replace("\ufffe", "-")
    return _WEB_PREFIX.sub("", address).rstrip("/")


def _overrun(extra: str, after: str) -> bool:
    """Only cut a suffix if the next text outside the rectangle explains it."""
    if not extra or not after or extra[0] in "/?&#%+=":
        return False
    rest = _WRAP_CHARACTERS.sub("", after).lstrip(",;")
    if not rest.startswith(extra):
        return False
    # A new reference number or a different field starts on the next line.
    # Do not cut a path just because a PDF links only its first line.
    if re.match(r"\s+\d+[.)]\s", after) and extra.isdecimal():
        return True
    if re.match(r"[.,;]?\s*(?:\(?accessed\b|pubmed:|\d+[./]\d+\b)", after, re.I):
        return True
    return bool(re.match(r"\s*[\r\n]\s*(?:\d+[A-Z]|[A-Z]/[A-Z]\s)", after))


def _printed_target(row: dict[str, Any]) -> tuple[str, str] | None:
    """Pair a printed address with a corroborating clickable target.

    An annotation alone is not authoritative. A redirect, tracking query
    or a different record on the same host is not a spelling correction.
    """
    printed = clean_extracted_url("".join(row["anchor"].split()))
    target = _web_address(row.get("uri"))
    if not target:
        return None
    target = clean_extracted_url(target)
    if "#" in printed and "#" not in target:
        target = target.replace("%23", "#", 1)
    shown = _address_key(strip_spurious_doi_resolver(printed))
    expected = _address_key(target)
    if shown == expected:
        return printed, target
    if (
        _PRINTED_DOI.match(shown)
        and not re.search(r'[<>"?#\\]', printed)
        and is_url_safe_doi(shown.partition("/")[2])
        and unquote(expected) == shown
    ):
        # A resolver can percent-encode even the slash before the DOI suffix.
        # Preserve the exact form printed by the author when both agree.
        return printed, printed
    if shown == _ENCODED_LINE_BREAK.sub("", expected):
        return printed, _ENCODED_LINE_BREAK.sub("", target)
    if expected.startswith(shown + "?view_only=") and "?" not in shown:
        # A deposit's view-only link may display just the public landing
        # page. The access key in the hyperlink is needed to open it.
        return printed, target
    # A broken font may map the equals sign to a digit. Insist on the
    # whole address on both sides of that single delimiter.
    prefix, sep, suffix = expected.partition("=")
    if not (
        sep
        and "?" in prefix
        and suffix
        and len(shown) == len(expected)
        and shown.startswith(prefix)
        and shown[len(prefix)].isdigit()
        and shown.endswith(suffix)
    ):
        return None
    return printed, target


def _printed_span(
    row: dict[str, Any],
    passage: _Passage,
    link: PaperURLLink,
    keys: set[str],
    printed: str,
    target: str,
    citations: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Verify that a particular extracted URL was cut short or ran on."""
    key, shown = _address_key(link.url), _address_key(printed)
    if not key or key == _address_key(target):
        return None
    same = key in {shown, _address_key(web_target(row.get("uri")) or "")}
    if not same and (
        len(key) < 12 or key in keys or not (key.startswith(shown) or shown.startswith(key))
    ):
        return None
    text = passage.text
    label, short = _compact(printed), _compact(link.url)
    start = text.find(label)
    if start < 0:
        # A line or reference boundary can drop the last characters of an
        # address. Require a unique completion and the preceding words too.
        before = _compact(row.get("before") or "")
        # A printed dot at a column break belongs to the address when
        # the annotation covers the following line as well.
        if text.endswith(short + ".") and label.startswith(short + "."):
            short += "."
        if not (
            len(key) >= 12
            and label.startswith(short)
            and len(before) >= 12
            and text.endswith(before[-12:] + short)
            and sum(k.startswith(key) for k in keys) == 1
        ):
            return None
        label = short
        start = len(text) - len(label)
    if text.find(label, start + 1) >= 0 or text.count(short) > 1:
        return None
    span = passage.offsets(start, start + len(label))
    if not same and key.startswith(shown):
        after = row.get("after") or ""
        extra = key[len(shown) :]
        # A second, damaged text layer can insert debris between the
        # address and the next line. Check both sides of that insertion.
        following = _compact(after)
        next_line = (
            after.startswith(("\n", "\r"))
            and len(following) >= 12
            and not following.startswith(_compact(extra))
            and text.startswith(short, start)
            and following[:12] in text[start + len(short) : start + len(short) + 48]
        )
        # A sentence-final period followed by a raised citation looks like
        # a version suffix. Keep a real suffix unless the marker is linked
        # to a reference and the PDF rectangle ends before the period.
        citation = (
            re.fullmatch(r"[.,]?\d{1,4}", extra)
            and following.startswith(extra)
            and (span[1] + int(extra[0] in ".,"), span[1] + len(extra)) in citations
        )
        if not (citation or next_line or _overrun(extra, after)):
            return None
    return span


def _repair_printed(
    rows: list[dict[str, Any]],
    by_page: dict[int, list[_Passage]],
    links: dict[int, list[PaperURLLink]],
    cited: dict[int, list[tuple[int, int]]],
) -> bool:
    """Require one unambiguous placement before revising a printed address."""
    if not links:
        return False
    # Only inspect links sharing a prefix with the printed link or target.
    printed: dict[tuple[int, str], list[tuple[_Passage, PaperURLLink]]] = defaultdict(list)
    for page, passages in by_page.items():
        for passage in passages:
            for link in links.get(passage.sent.text_id, ()):
                printed[page, _address_key(link.url)[:12]].append((passage, link))
    keys = {_address_key(t) for row in rows if (t := web_target(row.get("uri")))}
    proposals: dict[int, tuple[PaperSentence, PaperURLLink, int, int, str]] = {}
    conflicts: set[int] = set()
    for row in rows:
        if not row.get("page") or not _anchor(row).lower().startswith(("http", "www.")):
            continue
        pair = _printed_target(row)
        if not pair:
            continue
        label, target = pair
        prefixes = {_address_key(address)[:12] for address in (label, row["uri"])}
        candidates = [
            (p.sent, link, span)
            for prefix in prefixes
            for p, link in printed.get((row["page"], prefix), ())
            if link.url != target
            and (
                span := _printed_span(
                    row, p, link, keys, label, target, cited.get(p.sent.text_id, [])
                )
            )
        ]
        for sent, link, (start, end) in candidates:
            # The same repository URL may occur several times on one
            # page. Each occurrence needs its own independent proof that
            # the apparent last digits are a separate citation.
            if len(candidates) > 1 and (
                link.start != start
                or link.end is None
                or (end, link.end) not in cited.get(sent.text_id, ())
                or not sent.text[end : link.end].isdecimal()
                or _address_key(sent.text[start:end]) != _address_key(target)
            ):
                continue
            # Compare proposals before mutating links. PDF annotation order
            # must never decide which private access key is attached.
            previous = proposals.get(id(link))
            if previous and previous[2:] != (start, end, target):
                conflicts.add(id(link))
            proposals[id(link)] = sent, link, start, end, target
    for key, (sent, link, start, end, target) in proposals.items():
        if key in conflicts:
            continue
        link.start, link.end = start, end
        link.link_text = sent.text[start:end]
        link.url = target
    return len(proposals) > len(conflicts)


_Candidate = tuple[PaperSentence, int, int, str]


_MAILTO = re.compile(r"mailto:([\w.+-]+)@((?:[\w-]+\.)+[a-z]{2,})", re.I | re.ASCII)
_EMAIL_LABEL = re.compile(r"\b(?:correspond(?:ence|ing author)|e-?mail(?: address)?)\s*[:：]", re.I)


def _printed_email(row: dict[str, Any], passages: list[_Passage]) -> _Candidate | None:
    """A PDF mail link must name the address actually printed on its page.

    The annotation often has no glyph label. Require the complete address
    in a single sentence, tolerating layout spaces around the @ sign. No
    query parameters, additional recipients or unrelated clickable words.
    """
    uri = row.get("uri")
    if not isinstance(uri, str) or not (mail := _MAILTO.fullmatch(uri)):
        return None
    pattern = re.compile(
        rf"(?<![\w.+@-]){re.escape(mail[1])}\s*@\s*{re.escape(mail[2])}(?![\w@-]|\.\w)",
        re.I,
    )
    found = None
    for passage in passages:
        if "@" not in passage.sent.text or passage.overlaps(row) is False:
            continue
        for match in pattern.finditer(passage.sent.text):
            if found:
                return None
            found = (passage.sent, match.start(), match.end(), uri)
    return found


def _unambiguous(matches: list[_Candidate]) -> Iterator[_Candidate]:
    """Collapse nested rectangles on one label and reject competing targets."""
    matches.sort(key=lambda m: (m[0].text_id, m[1], -m[2]))
    i = 0
    while i < len(matches):
        first = matches[i]
        sent, _, right, target = first
        i += 1
        ambiguous = False
        while i < len(matches) and matches[i][0] is sent and matches[i][1] < right:
            _, _, end, url = matches[i]
            ambiguous |= url != target or end > right
            right = max(right, end)
            i += 1
        if not ambiguous:
            yield first


def add_pdf_anchor_links(contents: PaperContents, metadata: PaperMetadata) -> int:
    """Recover links on words after references, sentence text and citations settle."""
    if not contents.pdf_uri_links:
        return 0
    existing: dict[int, list[PaperURLLink]] = defaultdict(list)
    for link in contents.links:
        if link.text_id is not None and link.table_id is None:
            existing[link.text_id].append(link)
    by_page: dict[int, list[_Passage]] = defaultdict(list)
    for sent in contents.sentences:
        if sent.is_display_formula:
            continue
        passage = _Passage(sent)
        pages = {p.page_no for p in sent.provenance}
        if sent.page_number:
            pages.add(sent.page_number)
        for page in pages:
            by_page[page].append(passage)
    cited: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for xref in contents.xrefs:
        if xref.xref_type == "bib" and xref.start is not None and xref.end is not None:
            cited[xref.text_id].append((xref.start, xref.end))
    repaired = _repair_printed(contents.pdf_uri_links, by_page, existing, cited)
    headers = {s.section_id: s.header for s in contents.sections}
    excluded = {
        section.section_id
        for section in contents.sections
        if section.section_type in {CanonicalSection.REFERENCES, CanonicalSection.TITLE}
    }
    references = {ref.text_id for ref in metadata.references}
    prose_ids = title_prose_ids(contents.sentences, contents.sections)
    title_sections = {
        s.section_id for s in contents.sections if s.section_type == CanonicalSection.TITLE
    }
    mail_by_page = {}
    for page, passages in by_page.items():
        by_page[page] = [
            p
            for p in passages
            if (p.sent.section_id not in excluded or p.sent.text_id in prose_ids)
            and p.sent.text_id not in references
        ]
        mail_by_page[page] = [
            p
            for p in passages
            if "@" in p.sent.text
            and p.sent.text_id not in references
            and (
                p.sent.section_id not in excluded
                or p.sent.text_id in prose_ids
                or (p.sent.section_id in title_sections and _EMAIL_LABEL.search(p.sent.text))
            )
        ]

    doi = (metadata.doi or "").casefold()
    matches: list[_Candidate] = []
    for row in contents.pdf_uri_links:
        if row.get("page") not in by_page:
            continue
        if email := _printed_email(row, mail_by_page[row["page"]]):
            sent, start, end, url = email
            if not any(item.url == url for item in existing.get(sent.text_id, ())):
                matches.append(email)
            continue
        if not _anchor(row):
            continue
        label = _compact(row["anchor"]).strip(".,;:")
        if not any(c.isalnum() for c in label):
            continue
        url = _destination(row, label, doi)
        if not url:
            continue
        match = _locate(row, label, by_page[row["page"]], cited)
        if not match:
            continue
        sent, start, end = match
        if row["page"] == 1 and re.search(
            r"\b(?:section of the journal|submitted to)\b", sent.text, re.I
        ):
            continue
        host = (urlsplit(url).hostname or "").removeprefix("www.")
        if host == "creativecommons.org" and _LICENSE.search(sent.text):
            continue
        # A bare host used as a label ("protocols.io") can point at a
        # particular record. Avoid duplicating an existing text link or
        # turning part of an address into a second link.
        if "." in label and (
            any(
                item.start is None
                and (
                    _address_key(item.url) == _address_key(url)
                    or _compact(_address_key(item.url)).casefold() == label.casefold()
                )
                for item in existing.get(sent.text_id, ())
            )
            or (label.casefold() == host and sent.text[end:].startswith("/"))
        ):
            continue
        if any(a < end and b > start for a, b in cited.get(sent.text_id, ())):
            continue
        if any(
            item.start is not None
            and item.end is not None
            and item.start < end
            and item.end > start
            for item in existing.get(sent.text_id, ())
        ):
            continue
        matches.append((sent, start, end, url))
    listed_by_url: dict[str, PaperSupplement] = {s.url: s for s in contents.supplements if s.url}
    found: list[PaperURLLink] = []
    for sent, start, end, url in _unambiguous(matches):
        shown = sent.text[start:end]
        supp_match = _supplement(sent, headers.get(sent.section_id, ""), shown, url)
        if supp_match:
            asset, has_caption = supp_match
            existing_supp = listed_by_url.get(url)
            if existing_supp is None:
                supp = PaperSupplement(
                    len(contents.supplements) + 1,
                    label=asset,
                    text_id=sent.text_id if has_caption else None,
                    caption=sent.text if has_caption else None,
                    url=url,
                )
                contents.supplements.append(supp)
                listed_by_url[url] = supp
            elif has_caption and existing_supp.text_id is None:
                existing_supp.label = asset
                existing_supp.text_id = sent.text_id
                existing_supp.caption = sent.text
            continue
        found.append(
            PaperURLLink(
                url=url,
                section_id=sent.section_id,
                paragraph_id=sent.paragraph_id,
                text_id=sent.text_id,
                link_text=shown,
                start=start,
                end=end,
            )
        )
    if found or repaired:
        contents.links.extend(found)
        contents.invalidate_text_caches()
    return len(found)

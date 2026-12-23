"""Links checked against the PDF's own link annotations.

A clickable link names its target in a link annotation, whatever the page
prints. The text a link is read from can be wrong where the annotation is
right: a text layer or OCR that misreads a character ("BioRender.com/raOoidx"
for ".../ra0oidx", "peerl.21463" for "peerj.21463"), or drops one. And a link
the text rules miss (a wrap they cannot judge, an odd host) is still named
there. Two passes use the targets, after every sentence has its links:

- :func:`repair_links` respells a link that is one or two edits from exactly
  one target on the same host, and from no other, as that target;
- :func:`add_annotated_links` adds a link for a target whose printed form a
  sentence holds (spaces and invisible characters left out) when no link
  found already covers it, and completes a link cut short of a target the
  same sentence prints whole.

Neither runs in a reference list, and a target counts only where the page
prints it: an annotation on "Supplementary data" adds nothing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

from bibr.paper_contents import PaperContents, PaperSentence, PaperURLLink
from bibr.utils.link_targets import printed_forms
from bibr.utils.text import clean_extracted_url, find_text_links, strip_spurious_doi_resolver

# Edits a misread link may be from its target, and the shortest target (after
# its scheme) a repair or an addition trusts.
_MAX_EDITS = 2
_MIN_TARGET = 12
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_INVISIBLE_OR_SPACE_RE = re.compile(r"[\s​‌‍⁠﻿­]+")


# Characters no link target holds: controls (a NUL some PDFs end a URI with),
# white space and the replacement character.
_UNPRINTABLE_RE = re.compile(r"[\x00-\x20\x7f\ufffd]")
# A percent-encoded character that needs no encoding ("%2D" for "-").
_NEEDLESS_ESCAPE_RE = re.compile(r"%(2[dD]|2[eE]|5[fF]|7[eE]|3[0-9]|[46][1-9a-fA-F]|[57][0-9aA])")
_DOI_AS_HOST_RE = re.compile(r"^(?:https?://)(10\.\d{4,9}/.+)$", re.IGNORECASE)


def decode_unreserved(uri: str) -> str:
    """Undo escapes for unreserved URI characters, preserving delimiters."""
    return _NEEDLESS_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), uri)


def reanchor_printed_links(links: Sequence[PaperURLLink], texts: dict[int, str]) -> None:
    """Move printed URL spans onto the final text after inline markup is removed.

    An old span shifted by a citation or a formula can cover the beginning
    of the next linked label. Match whole addresses again in those sentences
    only, so a shorter address inside another link cannot take its place.
    """
    groups: dict[int, list[PaperURLLink]] = {}
    for link in links:
        if link.text_id is not None and link.start is not None and link.end is not None:
            groups.setdefault(link.text_id, []).append(link)
    for tid, group in groups.items():
        text = texts.get(tid, "")
        stale = {
            link.link_text or link.url
            for link in group
            if _INVISIBLE_OR_SPACE_RE.sub("", text[link.start : link.end])
            != _INVISIBLE_OR_SPACE_RE.sub("", link.link_text or link.url)
        }
        if not stale:
            continue
        pending: dict[str, list[PaperURLLink]] = {key: [] for key in stale}
        for link in group:
            if (key := link.link_text or link.url) in stale:
                pending[key].append(link)
        matches: dict[str, list[tuple[int, int]]] = {}
        for item in find_text_links(text):
            matches.setdefault(item.link_text or item.url, []).append((item.start, item.end))
        for key, same in pending.items():
            spans = matches.get(key, [])
            if len(same) != len(spans):
                for link in same:
                    link.start = link.end = None
                continue
            same.sort(key=lambda link: link.start or 0)
            for link, (start, end) in zip(same, spans, strict=True):
                link.start, link.end = start, end


def clean_target(uri: str) -> str | None:
    """An annotation's target as a link, or None when it is no usable link.

    Publishers' annotations carry what a printed link does not: a NUL at the
    end, a ")" or ";" of the sentence, a DOI given as the host
    ("http://10.17605/OSF.IO/…"), a resolver in front of a full URL
    ("http://doi.org/https://doi.org/…"), and "-" or "." percent-encoded.
    """
    uri = uri.strip().rstrip("\x00")
    if not uri or _UNPRINTABLE_RE.search(uri) or not _SCHEME_RE.match(uri):
        return None
    uri = strip_spurious_doi_resolver(uri)
    doi = _DOI_AS_HOST_RE.match(uri)
    if doi:
        uri = "https://doi.org/" + doi.group(1)
    uri = decode_unreserved(uri)
    uri = clean_extracted_url(uri).rstrip(";")
    return uri if _SCHEME_RE.match(uri) and len(_rest(uri)) >= _MIN_TARGET else None


def _clean_targets(targets: Iterable[object]) -> list[str]:
    cleaned = (clean_target(uri) for uri in targets if isinstance(uri, str))
    return list(dict.fromkeys(uri for uri in cleaned if uri))


def _rest(url: str) -> str:
    """*url* without its scheme, a leading "www." and a trailing "/"."""
    rest = _SCHEME_RE.sub("", url.strip())
    if rest.lower().startswith("www."):
        rest = rest[4:]
    return rest.rstrip("/")


def _host(url: str) -> str:
    return _rest(url).split("/", 1)[0].lower()


def _key(url: str) -> str:
    key = _rest(url).casefold()
    # Older annotations often resolve the same printed DOI via dx.doi.org.
    return key[3:] if key.startswith("dx.doi.org/10.") else key


def _printed_separately(text: str, form: str) -> bool:
    """A bare DOI or host inside another address is not a second link."""
    start = text.find(form)
    while start >= 0:
        if not start or text[start - 1] not in "/@":
            return True
        start = text.find(form, start + 1)
    return False


def _edits(a: str, b: str, limit: int) -> int:
    """Levenshtein distance of *a* and *b*, or ``limit + 1`` once it is past *limit*."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _digits_only_change(a: str, b: str) -> bool:
    """Whether *a* and *b* are the same length and differ only in digits.

    "zenodo.1234" and "zenodo.1235" are two deposits, not one misread.
    """
    return len(a) == len(b) and all(
        x == y or (x.isdigit() and y.isdigit()) for x, y in zip(a, b, strict=True)
    )


def repair_links(
    links: Sequence[PaperURLLink],
    targets: Iterable[str],
    in_reference_list: Callable[[int], bool],
) -> int:
    """Respell each link one or two edits from a single target; returns how many."""
    by_host: dict[str, list[str]] = {}
    keys: set[str] = set()
    for uri in _clean_targets(targets):
        if "%" in uri:
            continue  # an encoded target is printed otherwise: no near match proves a misread
        by_host.setdefault(_host(uri), []).append(uri)
        keys.add(_key(uri))
    repaired = 0
    for link in links:
        if link.table_id is not None or in_reference_list(link.section_id):
            continue
        if _key(link.url) in keys:
            continue
        printed = _rest(link.url)
        near = [
            uri
            for uri in by_host.get(_host(link.url), ())
            if abs(len(printed) - len(_rest(uri))) <= 1
            and _edits(printed, _rest(uri), _MAX_EDITS) <= _MAX_EDITS
            and not _digits_only_change(printed, _rest(uri))
        ]
        if len({_key(uri) for uri in near}) == 1:
            link.url = near[0]
            repaired += 1
    return repaired


def add_annotated_links(
    links: list[PaperURLLink],
    sentences: Sequence[PaperSentence],
    targets: Iterable[str],
    in_reference_list: Callable[[int], bool],
) -> int:
    """Add (or complete) a link for each target a sentence prints; returns how many."""
    found = [_key(link.url) for link in links]
    excluded_ids = {
        sent.text_id
        for sent in sentences
        if in_reference_list(sent.section_id) or sent.is_display_formula
    }
    compact: list[tuple[PaperSentence, str]] = [
        (sent, _INVISIBLE_OR_SPACE_RE.sub("", sent.text).casefold())
        for sent in sentences
        if sent.text_id not in excluded_ids
    ]
    sentence_text = {sent.text_id: text for sent, text in compact}
    reference_text = {
        sent.text_id: _INVISIBLE_OR_SPACE_RE.sub("", sent.text).casefold()
        for sent in sentences
        if in_reference_list(sent.section_id)
    }
    added = 0
    seen: set[str] = set()
    for uri in _clean_targets(targets):
        key = _key(uri)
        if len(key) < _MIN_TARGET or "/" not in key or key in seen:
            continue
        seen.add(key)
        forms = sorted(
            (f for f in printed_forms(uri) if "/" in f and len(f) >= _MIN_TARGET),
            key=len,
            reverse=True,
        )
        if key in found or any(other.startswith(key) for other in found):
            continue  # found already, or a longer link on its path ("…/abc/files")
        # A link cut short of the target, in a sentence that prints the whole of
        # it ("…?view_only=80b0" for the full key): the target is its end.
        prefix_found = False
        for i, link in enumerate(links):
            if not key.startswith(found[i]):
                continue
            text_id = link.text_id if link.table_id is None and link.where is None else None
            # A reference or formula cannot claim a target printed in the body. A reference
            # whose link broke inside the host ("https://doi.or", "g/10.1002/…") gets its own.
            if text_id in excluded_ids:
                if "/" not in found[i] and any(f in reference_text.get(text_id, "") for f in forms):
                    link.url = uri
                    found[i] = key
                    added += 1
                continue
            prefix_found = True
            if text_id is not None and any(f in sentence_text.get(text_id, "") for f in forms):
                link.url = uri
                found[i] = key
                added += 1
                break
        if prefix_found:
            continue
        for sent, text in compact:
            form = next((f for f in forms if f in text and _printed_separately(text, f)), None)
            if form is None:
                continue
            links.append(
                PaperURLLink(
                    url=uri,
                    section_id=sent.section_id,
                    paragraph_id=sent.paragraph_id,
                    text_id=sent.text_id,
                    link_text=None if _SCHEME_RE.match(form) else form,
                    completed=not _SCHEME_RE.match(form),
                )
            )
            found.append(key)
            added += 1
            break
    return added


def add_furniture_links(contents: PaperContents) -> int:
    """Add deduplicated URLs from running page headers and footers as ``where='furniture'``.

    Scans ``contents.detected_headers`` and ``contents.detected_footers`` with
    ``bare=False`` (explicit schemes and ``www.`` URLs only, never synthesizing
    links from bare DOIs), completes/recovers clickable PDF ``/URI`` targets
    printed in headers or footers, and repairs 1–2 edit OCR typos via
    :func:`repair_links`. Any URL already present in body, reference or table
    links is skipped so content rows keep ownership, and repeated running
    headers/footers emit one row per distinct normalized URL.
    """
    furniture_lines = list(
        dict.fromkeys(
            text.strip()
            for text in (
                *(contents.detected_headers or ()),
                *(contents.detected_footers or ()),
            )
            if isinstance(text, str) and text.strip()
        )
    )
    if not furniture_lines:
        return 0

    seen = {_key(link.url) for link in contents.links}
    uri_targets = _clean_targets(
        link.get("uri") for link in (contents.pdf_uri_links or ()) if isinstance(link, dict)
    )
    compact_lines = [_INVISIBLE_OR_SPACE_RE.sub("", line).casefold() for line in furniture_lines]
    new_links: list[PaperURLLink] = []

    for line, compact in zip(furniture_lines, compact_lines, strict=True):
        for found in find_text_links(line, bare=False):
            url = found.url
            key = _key(url)
            if not key or key in seen:
                continue
            for target in uri_targets:
                tkey = _key(target)
                if tkey.startswith(key) and len(tkey) > len(key):
                    forms = [f for f in printed_forms(target) if "/" in f and len(f) >= _MIN_TARGET]
                    if any(f in compact for f in forms):
                        url = target
                        key = tkey
                        break
            if key in seen:
                continue
            seen.add(key)
            new_links.append(
                PaperURLLink(
                    url=url,
                    section_id=0,
                    paragraph_id=None,
                    text_id=None,
                    link_text=found.link_text,
                    completed=found.link_text is not None,
                    where="furniture",
                )
            )

    for target in uri_targets:
        key = _key(target)
        if (
            len(key) < _MIN_TARGET
            or "/" not in key
            or key in seen
            or any(other.startswith(key) for other in seen)
        ):
            continue
        forms = sorted(
            (f for f in printed_forms(target) if "/" in f and len(f) >= _MIN_TARGET),
            key=len,
            reverse=True,
        )
        for compact in compact_lines:
            form = next((f for f in forms if f in compact), None)
            if form is None:
                continue
            seen.add(key)
            new_links.append(
                PaperURLLink(
                    url=target,
                    section_id=0,
                    paragraph_id=None,
                    text_id=None,
                    link_text=None if _SCHEME_RE.match(form) else form,
                    completed=not _SCHEME_RE.match(form),
                    where="furniture",
                )
            )
            break

    if not new_links:
        return 0
    if uri_targets and repair_links(new_links, uri_targets, lambda _sid: False):
        # Two OCR spellings can resolve to one target, including a body URL.
        seen = {_key(link.url) for link in contents.links}
        unique = []
        for link in new_links:
            key = _key(link.url)
            if key not in seen:
                seen.add(key)
                unique.append(link)
        if not unique:
            return 0
        new_links = unique
    contents.links.extend(new_links)
    contents.invalidate_text_caches()
    return len(new_links)

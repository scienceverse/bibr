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

from bibr.paper_contents import PaperSentence, PaperURLLink
from bibr.utils.link_targets import printed_forms
from bibr.utils.text import clean_extracted_url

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
_DOUBLED_SCHEME_RE = re.compile(r"^https?://[^/]+/(?=https?://)", re.IGNORECASE)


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
    uri = _DOUBLED_SCHEME_RE.sub("", uri)
    doi = _DOI_AS_HOST_RE.match(uri)
    if doi:
        uri = "https://doi.org/" + doi.group(1)
    uri = _NEEDLESS_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), uri)
    uri = clean_extracted_url(uri).rstrip(";")
    return uri if _SCHEME_RE.match(uri) and len(_rest(uri)) >= _MIN_TARGET else None


def _clean_targets(targets: Iterable[str]) -> list[str]:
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
    return _rest(url).casefold()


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
    sentence_text = {
        sent.text_id: _INVISIBLE_OR_SPACE_RE.sub("", sent.text).casefold() for sent in sentences
    }
    compact: list[tuple[PaperSentence, str]] = [
        (sent, _INVISIBLE_OR_SPACE_RE.sub("", sent.text).casefold())
        for sent in sentences
        if not in_reference_list(sent.section_id) and not sent.is_display_formula
    ]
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
        short = [
            i
            for i, other in enumerate(found)
            if key.startswith(other)
            and links[i].table_id is None
            and any(f in sentence_text.get(links[i].text_id, "") for f in forms)
        ]
        if short:
            links[short[0]].url = uri
            found[short[0]] = key
            added += 1
            continue
        if any(key.startswith(other) for other in found):
            continue
        for sent, text in compact:
            form = next((f for f in forms if f in text), None)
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

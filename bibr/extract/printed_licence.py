"""Read the licence that a paper prints for itself.

Most open-access papers say on their first or last page under which Creative
Commons licence they are published ("This is an open access article under the
terms of the Creative Commons Attribution License, ..."). The front-matter model
sees the first two pages only and is not trained on every publisher's wording,
so this module reads that sentence from all regions of the paper. The value is
used when the extraction left ``license`` empty; it never replaces one.

A paper can name other licences: of a figure it reuses, of its data, of a
questionnaire, or of the accepted manuscript its authors may post. So a licence
counts only in a sentence that is about the paper ("this article is licensed
under ...") or in a rights line ("© ... Published under CC BY"), and never in a
caption, a reference or a sentence about something else.

The version is often not printed. The link behind the licence's name says it
then ("creativecommons.org/licenses/by/4.0/"); without such a link the licence
is given without a version ("CC BY").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple


class _Licence(NamedTuple):
    kind: str  # "by", "by-nc", ..., "cc0"
    version: str | None


_NAMES_CC = re.compile(r"creative\s*commons|\bCC[\s-]*BY\b|\bCC[\s-]?0\b", re.IGNORECASE)
_URL = re.compile(
    r"creativecommons\.\s?org/\s?(?:licen[sc]es/\s?(?P<kind>by(?:-nc)?(?:-sa|-nd)?)(?![a-z-])"
    r"(?:/\s?(?P<version>\d\.\d))?|publicdomain/\s?zero/)",
    re.IGNORECASE,
)
_SHORT = re.compile(
    r"\bCC[\s-]*(?P<kind>BY(?:[\s-]+NC)?(?:[\s-]+(?:SA|ND))?)\b(?![\s-]+(?:NC|ND|SA)\b)"
    r"(?:[\s,-]*(?:v(?:ersion)?\.?\s*)?(?P<version>\d\.\d))?",
    re.IGNORECASE,
)
# The licence's name in words, up to the word that ends it or to what the licence permits.
_LONG = re.compile(
    r"creative\s*commons\b(?P<name>.{0,40}?\battribution\b.{0,80}?)"
    r"(?=\blicen[sc]e|\bwhich\b|\bthat\b|\bpermit|\ballow|https?:|[;.](?:\s|$)|$)",
    re.IGNORECASE,
)
_ZERO = re.compile(r"\bCC[\s-]?0\b|creative\s*commons\s+(?:zero|cc0)", re.IGNORECASE)
_VERSION = re.compile(r"(?<![\d.])[1-4]\.0(?![\d.])")

_WORK = (
    r"(?:article|work|paper|publication|chapter|manuscript|preprint|document|content|review|report|"
    r"protocol|art[ií]culo|artigo|artikel|beitrag|trabajo|trabalho)"
)
# "This article is licensed under ...", "This is an open access article under ...",
# "This work is published and licensed by ... and incorporates the Creative Commons ...".
_THIS_WORK = re.compile(
    rf"\b(?:(?:this|the\s+present|este|esta|cet|dieser?)\s+"
    rf"(?:is|(?:\w+[\s-]+){{0,3}}{_WORK}|es|é|est|ist)|the\s+(?:article|paper|work))\b"
    r"(?P<between>[^.;]{0,140}?)"
    r"\b(?:licen[sc]ed|distributed|published|available|under|accordance|bajo|sob|sous|unter|copyrighted)\b",
    re.IGNORECASE,
)
# A rights line: it begins with the copyright sign, or with the words that license.
_RIGHTS_LINE = re.compile(
    r"^\W*(?:©|\(c\)|copyright\b|open\s+access\b|creative\s+commons\b|cc[\s-]*by\b|"
    r"(?:licen[sc]ed|published|distributed|available|re-?use\s+permitted)\s+"
    r"(?:\w+\s+){0,8}?(?:under|as)\b|it\s+is\s+made\s+available\s+under\b)",
    re.IGNORECASE,
)
# What else a licence can be about.
_OTHER_THING = re.compile(
    r"\b(?:images?|figures?|photo\w*|illustrations?|icons?|pictures?|maps?|clip\s?art|data\s?sets?|"
    r"data(?:base)?s?|code|software|questionnaires?|scales?|instruments?|items?|videos?|"
    r"supplement\w*|materials?|templates?|models?)\b[^.;]{0,120}?"
    r"\b(?:licen[sc]ed?|under|available|cc[\s-]*(?:by|0))\b"
    r"|\b(?:adapted|reproduced|reprinted|modified|taken|redrawn|created\s+(?:with|in|by|using)|"
    r"obtained|downloaded|sourced)\b"
    r"|\bcontributors\b|openstreetmap|accepted\s+manuscript|for\s+the\s+purposes?\s+of\s+open\s+access|\bwaiver\b|"
    r"public\s+domain\s+dedication",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.;]) (?=[\"“(©]?[A-ZÀ-Ý©])")
_NOT_READ = frozenset(
    {"reference", "reference_content", "figure_title", "table_title", "chart_title"}
)


def _plain(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u2010", "-").replace("\u2011", "-")
    # A name broken over two lines: "Attribution-NonCommer-\ncial".
    text = re.sub(r"(?<=[a-z])-\s*[\r\n]+\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text.replace("\u2013", "-").replace("\u2014", "-")).strip()


def _kind_in_words(name: str) -> str:
    parts = ["by"]
    if re.search(r"non[\s-]*commercial", name, re.IGNORECASE):
        parts.append("nc")
    if re.search(r"\bno(?:n)?[\s-]*deriv|noderiv", name, re.IGNORECASE):
        parts.append("nd")
    elif re.search(r"share[\s-]*alike", name, re.IGNORECASE):
        parts.append("sa")
    return "-".join(parts)


def _named(text: str) -> _Licence | None:
    """The Creative Commons licence that *text* names first, if any."""
    if m := _URL.search(text):
        if m.group("kind"):
            return _Licence(m.group("kind").lower(), m.group("version") or _version(text))
        return _Licence("cc0", "1.0")
    kinds: list[str] = []
    if m := _LONG.search(text):
        kinds.append(_kind_in_words(m.group("name")))
    if s := _SHORT.search(text):
        kinds.append(re.sub(r"[\s-]+", "-", s.group("kind").lower()))
    if kinds:
        # The name in words loses a part more easily than the short form gains one.
        kind = max(kinds, key=len)
        return _Licence(kind, (s.group("version") if s else None) or _version(text))
    if _ZERO.search(text):
        return _Licence("cc0", "1.0")
    return None


def _version(text: str) -> str | None:
    """The version printed with the licence: a number like "4.0" after its name."""
    m = _NAMES_CC.search(text)
    found = _VERSION.search(text[m.start() : m.start() + 220]) if m else None
    return found.group() if found else None


def _about_the_paper(sentence: str, opens_rights_line: bool) -> bool:
    if own := _THIS_WORK.search(sentence):
        # "This article uses images available under CC BY": something stands between.
        return not _OTHER_THING.search(own.group("between") + " under")
    return opens_rights_line and not _OTHER_THING.search(sentence)


def _in_region(text: str, *, outer_page: bool = True) -> _Licence | None:
    """The paper's own licence in one region: from the sentence about the paper on.

    A rights line that does not say what it is about counts on the paper's first
    and last two pages only; on a page between them it can belong to a figure.
    """
    sentences = [s for s in _SENTENCE_END.split(text) if s]
    rights = False
    for k, sentence in enumerate(sentences):
        # A rights line goes on over its full stops: "© 2026 by A. Smith. Published by ...".
        rights = rights or (outer_page and bool(_RIGHTS_LINE.search(sentence)))
        if not _about_the_paper(sentence, rights):
            continue
        named = _named(sentence)
        # "To view a copy of this licence, visit http://creativecommons.org/..."
        rest = " ".join(sentences[k + 1 :])
        if (
            named is None
            and _THIS_WORK.search(sentence)
            and re.search(r"licen[sc]e", sentence, re.I)
        ):
            named = _named(rest[:400]) if rest else None
        if named is None:
            continue
        more = _URL.search(rest) if named.version is None else None
        if more and more["version"] and (more["kind"] or "").lower() == named.kind:
            named = named._replace(version=more["version"])
        return named
    return None


def _linked_version(kind: str, page: int, links: Sequence[Mapping[str, Any]]) -> str | None:
    """The version in the links to this kind of licence: on the same page, else in the paper."""
    on_page: set[str] = set()
    elsewhere: set[str] = set()
    for link in links:
        m = _URL.search(str(link.get("uri") or ""))
        if m and m.group("version") and (m.group("kind") or "").lower() == kind:
            (on_page if link.get("page") == page else elsewhere).add(m.group("version"))
    found = on_page or elsewhere
    return next(iter(found)) if len(found) == 1 else None


def read_printed_licence(
    pages: Iterable[Iterable[Any]],
    links: Sequence[Mapping[str, Any]] | None = None,
    *,
    first_page: int = 1,
) -> str | None:
    """The Creative Commons licence the paper prints for itself, as "CC BY-NC 4.0", or None.

    ``pages`` are the regions of each page in reading order, ``links`` the link
    annotations of the PDF. When two places name different licences for the paper,
    the first one counts. A paper that prints only the licence's badge has it from
    the link behind the badge on its first page.
    """
    pages, links = list(pages), links or ()
    for number, regions in enumerate(pages):
        page, outer = first_page + number, number < 2 or number >= len(pages) - 2
        for region in regions:
            get = (
                region.get
                if isinstance(region, Mapping)
                else lambda n, r=region: getattr(r, n, None)
            )
            text = str(get("content") or "")
            if not _NAMES_CC.search(text) and "creativecommons" not in text.lower():
                continue
            if str(get("label") or get("native_label") or "") in _NOT_READ:
                continue
            if named := _in_region(_plain(text), outer_page=outer):
                version = named.version or _linked_version(named.kind, page, links)
                return _label(named._replace(version=version))
    badges = {
        named
        for link in links
        if link.get("page") == first_page and (named := _named(str(link.get("uri") or "")))
    }
    return _label(badges.pop()) if len(badges) == 1 else None


def _label(licence: _Licence) -> str:
    name = "CC0" if licence.kind == "cc0" else f"CC {licence.kind.upper()}"
    return f"{name} {licence.version}" if licence.version else name


__all__ = ["read_printed_licence"]

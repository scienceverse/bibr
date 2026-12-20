"""Recover deferred end-of-paper author lists (e.g. Nature Portfolio).

Large-consortium Nature Portfolio articles (Nature, Nature Medicine, Nature
Ecology & Evolution, Nature Human Behaviour, Nature Nanotechnology, Nature
Methods, etc.) omit the author byline from page 1 and instead print a deferred
pointer such as::

    A list of authors and their affiliations appears at the end of the paper.

The full keyed author list and numbered affiliations are printed at the end of
the main article body (after References / Acknowledgements / Author
contributions / Competing interests, before Extended Data). Because front-matter
extraction only inspects the opening pages, standard-mode extraction would
otherwise emit zero authors and zero affiliations.

Recovery runs only when front-matter extraction produced zero authors. A
letter to the editor can instead sign off with a degree-keyed list followed
by the matching institutions, without a front-page pointer.
"""

from __future__ import annotations

import re
import string
from typing import Any

from bibr.extract.affiliation_rules import _names_org
from bibr.models import ORGANIZATION_ROLE
from bibr.schemas import PaperAuthor

_DEFERRED_NOTICE_RE = re.compile(
    r"\b(?:a\s+(?:full\s+)?)?list\s+of\s+authors\s+and\s+(?:their\s+)?affiliations\s+"
    r"appears\s+(?:at\s+the\s+end\s+of\s+the\s+paper|online)\b",
    re.IGNORECASE,
)

# Each author entry in a Nature end-of-paper block looks like:
#   "Peter B. Pearman 1,2,3,61 ,"  or  "Michael Bruford59,60,62,63"
# with optional thin space / unicode space before trailing affiliation digits.
_KEYED_ENTRY_RE = re.compile(
    r"^(?P<name>[A-ZÀ-ÖØ-Þ][^\d,;]{1,90}?)\s*(?P<keys>\d{1,3}(?:\s*,\s*\d{1,3})*)\s*[*†‡§]?$"
)
_AFFIL_START_RE = re.compile(
    r"(?:^|\n)\s*1\s*(?:\n\s*)?(?:Department|Institute|School|Faculty|Centre|Center|"
    r"Division|Laboratory|Lab|University|Hospital|College|Clinic|Program|Unit|Section|"
    r"Museum|National|Swiss|German|French|Max\s+Planck|Broad\s+Institute|Wellcome|"
    r"Howard\s+Hughes|CNRS|INSERM|CSIC|ETH|MIT|MRC|NIH|CAS|CIBIO|IKERBASQUE|BC3)\b"
)
_NAME_PARTICLES = frozenset(
    {
        "van",
        "der",
        "den",
        "de",
        "del",
        "della",
        "di",
        "da",
        "dos",
        "das",
        "du",
        "la",
        "le",
        "von",
        "zu",
        "ter",
        "ten",
        "bin",
        "ibn",
        "al",
        "el",
        "st.",
        "st",
    }
)
_GENERATIONAL_SUFFIXES = frozenset(
    {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "junior", "júnior", "filho", "neto"}
)
_NON_NAME_WORDS = frozenset(
    {
        "received",
        "accepted",
        "published",
        "online",
        "correspondence",
        "acknowledgements",
        "acknowledgments",
        "references",
        "extended",
        "supplementary",
        "reporting",
        "summary",
        "competing",
        "interests",
        "author",
        "authors",
        "contributions",
        "additional",
        "information",
        "nature",
        "portfolio",
        "article",
        "copyright",
        "springer",
        "publisher",
        "licence",
        "license",
        "figure",
        "table",
        "methods",
        "funding",
        "data",
        "code",
        "availability",
        "grant",
        "supported",
        "university",
        "department",
        "institute",
        "hospital",
        "college",
        "school",
        "center",
        "centre",
    }
)
_LEADING_COPYRIGHT_RE = re.compile(r"^©\s+.{0,180}?\b(?:19|20)\d{2}\b\s*")
_MIN_DEFERRED_AUTHORS = 2
_LETTER_OPENING_RE = re.compile(r"^\s*(?:dear|to the)\s+editor\s*[:,]", re.I)
_CREDENTIAL_MARKS_RE = re.compile(
    r",\s*(?:MD|PhD|BS|MS|MSc|MPH|MBBS|DO|RN|DPhil)\s*,?\s*"
    r"(?P<keys>[a-z](?:\s*,\s*[a-z](?!\w))*)(?=\s|,|$)"
)
_LETTER_GROUP_RE = re.compile(
    r"(?:and\s+)?(?:the\s+)?(?P<group>[A-Z][\w '\u2019-]{2,100}\s+"
    r"(?:Group|Consortium|Collaborative|Investigators|Team|Network))"
)


def has_deferred_author_notice(contents: Any) -> bool:
    """Return True when page 1–2 explicitly states that authors appear at the end."""
    regions = getattr(contents, "region_summaries", None) or []
    for reg in regions:
        page = getattr(reg, "page", 0) or 0
        if page > 2:
            continue
        text = getattr(reg, "content", "") or ""
        if _DEFERRED_NOTICE_RE.search(text):
            return True
    sentences = getattr(contents, "sentences", None) or []
    for sent in sentences:
        page = getattr(sent, "page_number", None) or getattr(sent, "page", 0) or 0
        if page > 2:
            continue
        text = getattr(sent, "text", "") or ""
        if _DEFERRED_NOTICE_RE.search(text):
            return True
    return False


def _split_name_parts(raw_name: str) -> tuple[str, str] | None:
    """Split a clean person name into ``(given, family)``, or None if invalid."""
    cleaned = " ".join(raw_name.replace("\u2009", " ").replace("\u00a0", " ").split())
    cleaned = cleaned.strip(" ,;.*†‡§&")
    if not cleaned or any(ch.isdigit() for ch in cleaned) or "@" in cleaned or ":" in cleaned:
        return None
    if len(cleaned) < 4 or len(cleaned) > 75:
        return None
    tokens = cleaned.split()
    if len(tokens) < 2 or len(tokens) > 6:
        return None
    if any(tok.casefold().strip(".,") in _NON_NAME_WORDS for tok in tokens):
        return None
    # Every non-particle, non-suffix token must start with an uppercase letter.
    for tok in tokens:
        low = tok.casefold().strip(".")
        if low in _NAME_PARTICLES or low in _GENERATIONAL_SUFFIXES:
            continue
        letters = tok.replace("-", "").replace("'", "").replace("\u2019", "").replace(".", "")
        if not letters or not letters.isalpha() or not tok[0].isupper():
            return None

    # Keep trailing generational suffix attached to family name.
    family_start = len(tokens) - 1
    if family_start >= 2 and tokens[family_start].casefold() in _GENERATIONAL_SUFFIXES:
        family_start -= 1
    while family_start > 1 and tokens[family_start - 1].casefold() in _NAME_PARTICLES:
        family_start -= 1
    given = " ".join(tokens[:family_start]).strip()
    family = " ".join(tokens[family_start:]).strip()
    if not given or not family:
        return None
    return given, family


def _parse_keyed_author_block(text: str) -> list[PaperAuthor]:
    """Parse a Nature-style comma/`&`-separated keyed author block into PaperAuthor entries."""
    # Normalise thin spaces and newlines to single spaces.
    norm = " ".join(text.replace("\u2009", " ").replace("\u00a0", " ").split())
    if not norm:
        return []
    # Cut off right where numbered affiliations start if both landed in one region.
    aff_m = _AFFIL_START_RE.search(text)
    if aff_m is not None:
        norm = " ".join(text[: aff_m.start()].replace("\u2009", " ").replace("\u00a0", " ").split())
    # Strip a leading copyright notice that fused into the start of the author block
    # ("© The Author(s) 2024 Peter B. Pearman 1,2,3 , ...").
    norm = _LEADING_COPYRIGHT_RE.sub("", norm).strip()
    if not norm:
        return []
    # Split on commas or `&` that follow a digit (affiliation key) or mark:
    #   "Peter B. Pearman 1,2,3 , Olivier Broennimann 4,5 & Michael Bruford 59,60"
    # Note: commas INSIDE affiliation keys ("1,2,3") are followed by digits, not spaces+capital.
    parts = re.split(
        r"(?<=[\d*†‡§])\s*(?:,|&|\band\b)\s+(?=[A-ZÀ-ÖØ-Þ])",
        norm,
    )
    if len(parts) < _MIN_DEFERRED_AUTHORS:
        return []
    authors: list[PaperAuthor] = []
    seen: set[tuple[str, str]] = set()
    keyed_hits = 0
    for raw in parts:
        chunk = raw.strip(" ,;&")
        if not chunk:
            continue
        m = _KEYED_ENTRY_RE.match(chunk)
        if m is not None:
            keyed_hits += 1
            raw_name = m.group("name")
        else:
            # Allow unkeyed entry only if it looks like a clean person name (e.g. consortium/last author).
            raw_name = re.sub(r"\s*\d+(?:\s*,\s*\d+)*\s*[*†‡§]?$", "", chunk)
        split = _split_name_parts(raw_name)
        if split is None:
            continue
        given, family = split
        key = (given.casefold(), family.casefold())
        if key in seen:
            continue
        seen.add(key)
        authors.append(
            PaperAuthor(author_id=len(authors) + 1, given=given, family=family, affiliation="")
        )
    if len(authors) < _MIN_DEFERRED_AUTHORS:
        return []
    min_keyed = len(authors) if len(authors) < 5 else max(3, len(authors) // 2)
    if keyed_hits < min_keyed:
        return []
    return authors


def _letter_signatures(text: str) -> list[PaperAuthor]:
    """Read 'Name, MD,a Name, PhD,a,b From the University ..., UKa; Hospital ..., UKb'."""
    byline, separator, addresses = text.partition(" From ")
    if not separator:
        return []
    addresses = addresses.removeprefix("the ")
    entries = addresses.split(";")
    if not 2 <= len(entries) <= len(string.ascii_lowercase):
        return []
    institutions: dict[str, str] = {}
    for key, entry in zip(string.ascii_lowercase, entries, strict=False):
        entry = entry.strip().removeprefix("and ").rstrip(".")
        if not entry.endswith(key):
            return []
        value = entry[:-1].rstrip(" .")
        if not value[:1].isupper() or "," not in value or not _names_org(value) or "@" in value:
            return []
        institutions[key] = value

    start = 0
    authors: list[PaperAuthor] = []
    used: set[str] = set()
    seen: set[tuple[str, str]] = set()
    for match in _CREDENTIAL_MARKS_RE.finditer(byline):
        name = byline[start : match.start()].strip(", ").removeprefix("and ")
        parts = _split_name_parts(name)
        keys = re.findall(r"[a-z]", match["keys"])
        if not parts or parts in seen or not set(keys) <= institutions.keys():
            return []
        seen.add(parts)
        used.update(keys)
        authors.append(
            PaperAuthor(
                author_id=len(authors) + 1,
                given=parts[0],
                family=parts[1],
                affiliation="; ".join(institutions[key] for key in dict.fromkeys(keys)),
            )
        )
        start = match.end()
    if len(authors) < _MIN_DEFERRED_AUTHORS or used != institutions.keys():
        return []
    tail = byline[start:].strip(", ")
    if tail:
        group = _LETTER_GROUP_RE.fullmatch(tail)
        if not group:
            return []
        authors.append(
            PaperAuthor(
                author_id=len(authors) + 1,
                given="",
                family=group["group"],
                affiliation="",
                role=[ORGANIZATION_ROLE],
            )
        )
    return authors


def _signed_letter(contents: Any) -> list[PaperAuthor]:
    sentences = getattr(contents, "sentences", None) or []
    if not any(
        _LETTER_OPENING_RE.match(sentence.text)
        for sentence in sentences
        if getattr(sentence, "page_number", None) == 1
    ):
        return []
    candidates = []
    for i, sentence in enumerate(sentences):
        if (getattr(sentence, "page_number", None) or 0) <= 1 or "From " not in sentence.text:
            continue
        text = " ".join(sentence.text.split())
        # A marker raised after the last full stop can be a sentence of its own.
        if i + 1 < len(sentences) and re.fullmatch(r"[a-z]", sentences[i + 1].text.strip()):
            text += sentences[i + 1].text.strip()
        if authors := _letter_signatures(text):
            candidates.append(authors)
    return candidates[0] if len(candidates) == 1 else []


def extract_deferred_authors(contents: Any) -> list[PaperAuthor]:
    """Recover a deferred author list or a signed letter to the editor."""
    if not has_deferred_author_notice(contents):
        return _signed_letter(contents)

    regions = getattr(contents, "region_summaries", None) or []
    if not regions:
        return []

    # Candidate regions are text regions after page 2 (end of main article, before Reporting Summary).
    # Concatenate consecutive candidate regions on the same or adjacent pages when a huge author list
    # wraps across a page break.
    best: list[PaperAuthor] = []
    text_regions = [
        r
        for r in regions
        if (getattr(r, "page", 0) or 0) >= 2
        and (getattr(r, "content", "") or "").strip()
        and str(getattr(r, "label", "") or "").lower()
        not in ("header", "footer", "page_number", "table", "figure")
    ]
    for idx, reg in enumerate(text_regions):
        content = getattr(reg, "content", "") or ""
        # Quick filter: must contain comma/`&`-separated keyed names.
        if ("," not in content and "&" not in content) or not re.search(
            r"[A-Za-z]\s*\d{1,3}", content
        ):
            continue
        parsed = _parse_keyed_author_block(content)
        # Try merging with the immediately following region on the same/next page if it continues the list.
        if parsed and idx + 1 < len(text_regions):
            nxt = text_regions[idx + 1]
            if (getattr(nxt, "page", 0) or 0) - (getattr(reg, "page", 0) or 0) <= 1:
                merged = _parse_keyed_author_block(
                    content + " " + (getattr(nxt, "content", "") or "")
                )
                if len(merged) > len(parsed):
                    parsed = merged
        if len(parsed) > len(best):
            best = parsed
    return best

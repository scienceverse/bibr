"""Reconcile lettered bylines with a complete printed list of addresses."""

from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING

from bibr.extract.affiliation_rules import _DEPT, _names_org, parse_affiliation
from bibr.extract.deferred_authors import _split_name_parts
from bibr.extract.research_integrity import affiliation_key
from bibr.paper import PaperAuthor

if TYPE_CHECKING:
    import pandas as pd

LETTERED_BYLINE = "lettered_byline_reconciled"
AFFILIATIONS_LABEL_RE = re.compile(r"^\s*(?:authors?['’]?\s+)?affiliations?\s*:\s*", re.I)
_ENTRY_RE = re.compile(r",\s*(?=(?:and )?[A-ZÀ-Þ])")
_KEY_RE = re.compile(r"[a-z]|[0-9]{1,2}|[†‡*⁎]+")
_ADDRESS_RE = re.compile(r"(?:^|[; ]|(?<=[a-zà-ÿ]\.) *)(?:and )?([a-z]) *(?=[A-ZÀ-Þ])")
_NOTE_RE = re.compile(r"([a-z]) *These authors contributed equally\b")
# The letters of the ORCID icon behind an author's marks: "Lucia Marsha,b,1 ID , Carl Reedb ID".
_ORCID_ICON_RE = re.compile(r"(?<=[a-z0-9*†‡]) +iD(?= *(?:,|$)| +and\b)", re.I)


def _read_byline(line: str) -> list[tuple[str, str, list[str]]]:
    """Split 'Nora Westa,1, Jo Reid b,c, and Lee Golda,b,*' at name boundaries."""
    entries = []
    for item in _ENTRY_RE.split(line):
        name, *tail = (part.strip() for part in item.removeprefix("and ").split(","))
        if (
            not name
            or name[-1] not in string.ascii_lowercase
            or not all(_KEY_RE.fullmatch(token) for token in tail)
        ):
            return []
        parts = _split_name_parts(name[:-1])
        if not parts:
            return []
        keys = [name[-1], *(token for token in tail if token.isalpha())]
        entries.append((*parts, keys))
    return entries


def _institutions(lines: list[str], keys: set[str]) -> dict[str, str]:
    # Two addresses sometimes share a line, with a bare space between them.
    block = "; ".join(
        line
        for line in lines
        if _ADDRESS_RE.match(line)
        and not _NOTE_RE.match(line)
        and (_names_org(line[1:]) or _DEPT.search(line[1:]))
    )
    markers = list(_ADDRESS_RE.finditer(block))
    letters = [m[1] for m in markers]
    if set(letters) != keys or "".join(letters) != string.ascii_lowercase[: len(keys)]:
        return {}
    values = {}
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(block)
        value = block[marker.end() : end].strip(" ;.")
        # "Complexity Science Hub Vienna, Vienna, Austria": the country speaks for the name.
        if (
            "," not in value
            or "@" in value
            or not (_names_org(value) or _DEPT.search(value) or parse_affiliation(value)["country"])
        ):
            return {}
        values[marker[1]] = value
    return values


def reconcile_letter_byline(
    authors: list[PaperAuthor], frame: pd.DataFrame, front: int
) -> list[PaperAuthor]:
    """Restore a clipped or unlinked byline only with complete two-way evidence.

    The first two names must anchor a single front-page row. All other names
    must match in order, even after a gap. Every name in that row has to carry
    a key, every key must be defined and every definition used. A lone letter
    at the end of a surname is weak evidence. Require a key printed apart
    or each unmarked name repeated as a contribution label on the same page.
    """
    if len(authors) < 2 or not authors[0].given or not {"page_number", "text"}.issubset(frame):
        return []
    opening = [
        " ".join(line.split())
        for line in frame.loc[frame["page_number"] == front, "text"]
        if isinstance(line, str)
    ]
    # Only in the byline: an address may end in "Boise ID".
    first = authors[0].given + " "
    opening = [_ORCID_ICON_RE.sub("", s) if s.startswith(first) else s for s in opening]
    candidates = [
        (s, entries)
        for s in opening
        if s.startswith(first) and "," in s and len(entries := _read_byline(s)) >= len(authors)
    ]
    if len(candidates) != 1:
        return []
    line, entries = candidates[0]
    if len(entries) == len(authors) and all(a.affiliation for a in authors):
        return []
    if len({(given, family) for given, family, _ in entries}) < len(entries):
        return []
    if not re.search(r"[, ] *[a-z](?=[ ,]|$)", line) and not all(
        any(f"{given} {family}:" in text for text in opening) for given, family, _ in entries
    ):
        return []
    notes = {m[1] for text in opening if (m := _NOTE_RE.match(text))}
    keys = {key for _, _, marks in entries for key in marks} - notes
    if len(keys) < 2:
        return []
    # A labelled late list may be printed several pages past the tagger's
    # window. Otherwise use the address rows directly below the byline.
    labelled = [
        " ".join(AFFILIATIONS_LABEL_RE.sub("", text).split())
        for text in frame["text"]
        if isinstance(text, str) and AFFILIATIONS_LABEL_RE.match(text)
    ]
    nearby = opening[opening.index(line) + 1 :] + [
        " ".join(text.split())
        for text in frame.loc[frame["page_number"] == front + 1, "text"]
        if isinstance(text, str)
    ]
    addresses = _institutions(labelled or nearby, keys)
    if not addresses:
        return []
    # A missing marker can resemble the last letter of a real surname.
    # A labelled address block alone cannot prove that "Silva" means
    # "Silv" + key a when other people have separately printed marks.
    joined = all(f"{given} {family}{marks[0]}" in line for given, family, marks in entries)
    resolved: list[PaperAuthor] = []
    matched = 0
    for i, (given, family, marks) in enumerate(entries):
        values = [addresses[k] for k in marks if k in addresses]
        if not values:
            return []
        affiliation = "; ".join(dict.fromkeys(values))
        author = authors[matched] if matched < len(authors) else None
        old = f"{author.given} {author.family}" if author else ""
        printed = f"{given} {family}"
        separate = f"{printed} {marks[0]}" in line
        if author and author.family and old in (printed, printed + marks[0]):
            if old != printed and not separate and not (labelled and joined):
                return []
            prior = {affiliation_key(v) for v in (author.affiliation or "").split(";") if v.strip()}
            if not prior.issubset({affiliation_key(v) for v in values}):
                return []
            matched += 1
            family = author.family if old == printed else author.family[:-1]
            resolved.append(
                author.model_copy(
                    update={"author_id": i + 1, "family": family, "affiliation": affiliation}
                )
            )
        elif i < 2 or not (separate or joined):
            return []
        else:
            resolved.append(
                PaperAuthor(author_id=i + 1, given=given, family=family, affiliation=affiliation)
            )
    return resolved if matched == len(authors) else []

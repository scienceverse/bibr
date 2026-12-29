"""Recognise a printed list of keywords even without its own layout heading."""

import re
from collections.abc import Sequence

# Titles and prose can begin with "Keywords". Only treat a standalone
# labelled list of three or more short phrases as a section boundary. A
# colon or an uppercase heading distinguishes it from "Keywords such as…".
_LABEL = r"(?:key[ -]?words|index terms|palabras clave|palavras-chave|kata kunci|mots[- ]cl[ée]s)"
# One region can contain several lines of a wrapped keyword list.
_ITEM = r"[^,;•·.!?:]{1,80}"
_ITEM_RE = re.compile(_ITEM)
KEYWORD_LIST = (
    rf"(?:{_LABEL}\s*[:–—]\s*|(?-i:KEY[ -]?WORDS)\s+)"
    rf"{_ITEM}(?:[,;•·]{_ITEM}){{2,14}}[.;]?\s*$"
)
_LIST = re.compile(KEYWORD_LIST, re.IGNORECASE)
_HEADING = re.compile(rf"^{_LABEL}\b\s*[:–—]?\s*", re.IGNORECASE)


def keyword_list(text: str, *, section: bool = False, abstract: bool = False) -> list[str]:
    """Split a keyword section, or require stronger evidence in an untyped row."""
    text = " ".join(text.split())
    heading = _HEADING.match(text)
    if not section and not (
        _LIST.fullmatch(text) or (abstract and heading and re.match(r"Key[ -]?words\s+[A-Z]", text))
    ):
        return []
    if heading and text[heading.end() :].startswith((",", ";", "·", "•")):
        # "keywords" can itself be the first actual keyword in a typed list.
        heading = None
    raw = (text[heading.end() :] if heading else text).rstrip(" .;")
    sep = next((s for s in (";", "·", "•") if s in raw), ",")
    entries = [item.strip() for item in raw.split(sep) if item.strip()]
    if not (1 if section else 3) <= len(entries) <= 15:
        return []
    if any(
        len(item) > 80 or len(item.split()) > 10 or re.search(r"[a-z]{2,}[.!?](?:\s|$)", item)
        for item in entries
    ):
        return []
    return entries


def opens_keywords(text: str) -> bool:
    """Whether a row opens with the label of a keyword list, in the languages of ``_LABEL``."""
    return _HEADING.match(" ".join(text.split())) is not None


def completes(printed: Sequence[str], keywords: Sequence[str]) -> bool:
    """Whether a printed list holds all of *keywords* and more.

    A single one can be missing in a list of three or more: it is the paper's short title.
    """
    return set(keywords) < set(printed) or (len(keywords) == 1 and len(printed) > 2)


def page_keywords(lines: Sequence[dict]) -> list[str]:
    """Read an unboxed list in the PDF margin or above a graphical abstract.

    Only follow nearby lines in the same column. A vertical sidebar needs
    a standalone label, while a running list needs actual separators.
    """
    found = []
    for i, line in enumerate(lines):
        if line.get("page") not in (1, 2) or not line.get("bbox"):
            continue
        text = str(line.get("text") or "").strip()
        heading = _HEADING.match(text)
        if not heading:
            continue
        vertical = not text[heading.end() :]
        if vertical and not text.endswith(":"):
            continue
        left, top, right, bottom = line["bbox"]
        height = bottom - top
        parts: list[str] = []
        for row in lines[i + 1 : i + 17]:
            if row.get("page") != line["page"] or not row.get("bbox"):
                break
            x, y, _, end = row["bbox"]
            part = str(row.get("text") or "").strip()
            if not part or end <= bottom or not -height / 2 <= y - bottom <= height:
                break
            if vertical:
                if abs(x - left) > 8 or not _ITEM_RE.fullmatch(part) or len(part.split()) > 7:
                    break
                parts.append(part)
            elif (text.endswith((",", ";", "·", "•")) and abs(x - left) < 150) or (
                right - left > 600
                and not text.endswith(".")
                and ((abs(x - left) <= 8 and part[0].islower()) or 50 < x - left < 150)
            ):
                text += " " + part
                right = row["bbox"][2]
            else:
                break
            bottom = end
        if vertical:
            if not 3 <= len(parts) <= 15:
                continue
            text = "; ".join(parts)
        values = keyword_list(text, section=vertical, abstract=True)
        if values and values not in found:
            found.append(values)
    return found[0] if len(found) == 1 else []

"""Recover a clipped edge of a tagged abstract from the PDF's printed lines."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# Labels at the start of structured paragraphs.
_LEAD = re.compile(r"^(?:background|objectives?|purpose|aims?|introduction)\b", re.I)
_SECOND = re.compile(r"^(?:methods?|objectives?|purpose|aims?)\b", re.I)
_CLOSING = re.compile(
    r"^(?:conclusions?|interpretation|discussion|(?:clinical )?trial registration)\b", re.I
)
_STOP = re.compile(
    r"^(?:key\s*words?\b|(?:[1I][.)]?\s*)?(?:introduction|background)\s*$|"
    r"graphical abstract\b|paper context\b|research in context\b|article history\b|"
    r"significance(?: statement)?$|highlights\b|[©ª]|copyright\b|"
    r"[^\w@]*(?:19|20)\d\d (?:the authors?\b|published\b))",
    re.I,
)
_OTHER = re.compile(
    r"^(?:references|methods?|results?|abstract|significance|key points|supplementary information|"
    r"funding statement|acknowledgments?|data availability|plain language|cite|article)\b|@",
    re.I,
)
_CLOSED = re.compile(r"""[.!?][”’"')\]]?$""")
_ANCHOR = 24  # Require a substantial exact match at a printed line boundary.


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def _opening(text: str, lines: list[dict]) -> str:
    """The layout can miss some or all of the first structured paragraph."""
    if not (_SECOND.match(text) or text[:1].islower()):
        return ""
    heads = [i for i, row in enumerate(lines) if row["text"].strip().casefold() == "abstract"]
    if len(heads) != 1 or heads[0] + 2 >= len(lines):
        return ""
    i = heads[0]
    lead = lines[i + 1]["text"].strip()
    if not _LEAD.match(lead) or (_SECOND.match(lead) and _LEAD.match(text)):
        return ""
    left = lines[i]["bbox"][0]
    bottom = lines[i]["bbox"][3]
    start = _letters(text)[:_ANCHOR]
    if len(start) < _ANCHOR:
        return ""
    parts: list[str] = []
    for row in lines[i + 1 :]:
        x, y, _, b = row["bbox"]
        height = b - y
        line = row["text"].strip()
        if row["page"] != lines[i]["page"] or abs(x - left) > height:
            break
        # A heading can be farther from the first line than two text rows.
        if not -height / 3 < y - bottom < (2 if parts else 3) * height or "@" in line:
            break
        if parts and _letters(line).startswith(start):
            closed = _CLOSED.search(parts[-1])
            if (closed and _SECOND.match(line)) or (not closed and line[:1].islower()):
                return "\n".join(parts)
            break
        if not line or _OTHER.search(line) or _STOP.match(line) or _CLOSING.match(line):
            break
        parts.append(line)
        bottom = b
    return ""


def _column(lines: list[dict], start: int, height: float, *, structured: bool) -> str:
    """Read through aligned lines up to an explicit boundary on their page."""
    first = lines[start]
    left, top, _, _ = first["bbox"]
    right, bottom = left, top
    parts: list[str] = []
    for row in lines[start:]:
        line = row["text"].strip()
        if not line or row["page"] != first["page"]:
            break
        x, y, r, b = row["bbox"]
        if _STOP.match(line):
            if not parts or not -height / 3 < y - bottom < 6 * height:
                break
            # Registration links sometimes end the abstract without a period.
            if _CLOSED.search(parts[-1]) or re.search(r"\b\w+\.\w+/\w+$", parts[-1]):
                return "\n".join(parts)
            break
        inline = abs(b - bottom) < height / 3 and abs(right - x) < height
        aligned = abs(x - left) < 2 * height and -height / 3 < y - bottom < 2 * height
        if not (inline or aligned):
            break
        if _OTHER.search(line) and not (structured and re.match(r"^(?:Methods?|Results?):", line)):
            break
        parts.append(line)
        bottom, right = b, r
    return ""


def _continuation(text: str, lines: list[dict]) -> str:
    """Match the last line, then require a continuous column ending at an explicit boundary."""
    closed = _CLOSED.search(text)
    structured = bool(_LEAD.match(text))
    if closed and not structured:
        return ""
    normalized = _letters(text)
    end = normalized[-_ANCHOR:]
    if len(end) < _ANCHOR:
        return ""
    hits = [i for i, t in enumerate(lines) if t["page"] == 1 and _letters(t["text"]).endswith(end)]
    if len(hits) != 1:
        return ""
    i = hits[0]
    # A tagger span already crossing a printed boundary can end deep
    # inside another summary. Do not extend that summary onto page two.
    if any(
        _STOP.match(lines[j]["text"])
        and _letters(lines[j - 1]["text"] + lines[j]["text"]) in normalized
        for j in range(1, i)
    ):
        return ""
    x, y, right, bottom = lines[i]["bbox"]
    height = bottom - y
    candidates = []
    if i + 1 < len(lines) and lines[i + 1]["page"] == 1:
        # Never jump over a printed end of the abstract to the next page.
        following = lines[i + 1]
        left, top, _, _ = following["bbox"]
        if (
            abs(left - x) < height
            and -height / 3 < top - bottom < 3 * height
            and _STOP.match(following["text"].strip())
        ):
            return ""
        candidates.append(i + 1)
    if bottom > 500:
        # A page's native text stream may put its first column after its body.
        # Take the top line, below the running header, in the same column.
        starts = [
            j
            for j, t in enumerate(lines)
            if t["page"] == 2
            and 60 < t["bbox"][1] < 200
            and (abs(t["bbox"][0] - x) < 2 * height or _CLOSING.match(t["text"]))
        ]
        if starts:
            candidates.append(min(starts, key=lambda j: lines[j]["bbox"][1]))

    for j in candidates:
        first = lines[j]
        left, top, _, b = first["bbox"]
        line = first["text"].strip()
        if not line or not height / 2 < b - top < 1.6 * height:
            continue
        across = first["page"] == 1 and left > right and top < y and left - x > 200
        below = abs(left - x) < height and -height / 3 < top - bottom < height
        if first["page"] == 1 and not (across or below):
            continue
        labelled = structured and _CLOSING.match(line)
        if not labelled and (closed or not (across or line[0].islower())):
            continue
        tail = _column(lines, j, height, structured=structured)
        if tail:
            printed = _letters(tail)
            if len(printed) < _ANCHOR or printed not in normalized:
                return tail
    return ""


def complete_abstract(text: str, page_lines: Sequence[dict]) -> str:
    """Only add lines anchored to an existing abstract on the opening spread."""
    if not page_lines or len(text.split()) < 40:
        return text
    if _CLOSED.search(text) and not (
        _LEAD.match(text) or _SECOND.match(text) or text[:1].islower()
    ):
        return text
    lines = [t for t in page_lines if t.get("page") in (1, 2)]
    if any(t.get("rotation") or not t.get("text") or not t.get("bbox") for t in lines):
        return text
    before = _opening(text, lines)
    after = _continuation(text, lines)
    # A missing majority needs both the opening and closing abstract labels.
    if len(before) + len(after) > len(text) and not (
        _LEAD.match(text) and any(_CLOSING.match(row) for row in after.splitlines())
    ):
        return text
    # Keep physical breaks for the field decision's hyphen and list handling.
    return "\n".join(part for part in (before, text, after) if part)

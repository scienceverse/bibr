"""Inline formatting written into OCR output, as a styled source.

OCR models write sub- and superscripts as LaTeX (``$R^{2}$``, ``$x_{i}$``,
``\\(\\chi^2\\)``), now and then emphasis as LaTeX (``\\textit{}``,
``\\mathbf{}``), Markdown (``**bold**``, ``*italic*``) or HTML (``<sup>``,
``<i>``). The pipeline flattens all of that to plain text
(``clean_text_content_late``). :func:`styled_from_ocr` reads the same markers
first and returns the region's text as a styled source
(:mod:`bibr.utils.inline_markup`), or None when the text holds none.

The markers are swapped for private-use characters, the text goes through the
pipeline's own late cleaning (so its plain form matches what the sentences
end up holding), and the private-use characters are then read back as style
changes.
"""

from __future__ import annotations

import re

from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

# One private-use code point opens, the next closes, each style.
_OPEN = {ITALIC: "", BOLD: "", SUB: "", SUP: ""}
_CLOSE = {ITALIC: "", BOLD: "", SUB: "", SUP: ""}
_MARK_STYLE = {mark: (bit, True) for bit, mark in _OPEN.items()} | {
    mark: (bit, False) for bit, mark in _CLOSE.items()
}

_COMMAND_STYLE = {
    "textit": ITALIC,
    "mathit": ITALIC,
    "emph": ITALIC,
    "textsl": ITALIC,
    "textbf": BOLD,
    "mathbf": BOLD,
    "boldsymbol": BOLD,
    "bm": BOLD,
    "pmb": BOLD,
}
_STYLED_COMMAND_RE = re.compile(r"\\(" + "|".join(_COMMAND_STYLE) + r")\s*\{")
_HTML_TAG_RE = re.compile(r"<(/?)(sup|sub|i|em|b|strong)\s*>", re.IGNORECASE)
_HTML_STYLE = {"sup": SUP, "sub": SUB, "i": ITALIC, "em": ITALIC, "b": BOLD, "strong": BOLD}
_MD_BOLD_RE = re.compile(r"(?<![*\w])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![*\w])")
_MD_ITALIC_RE = re.compile(r"(?<![*\w])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![*\w])")
# A script of one character inside math: ``R^2``, ``x_i``, ``\chi^\prime``.
_SINGLE_SCRIPT_RE = re.compile(r"([\^_])(\\[A-Za-z]+|[A-Za-z0-9*+\-′'])")
_MATH_SPAN_RE = re.compile(r"\$(?!\$)([^$\n]+?)\$|\\\((.+?)\\\)", re.DOTALL)
_DIGIT_LED_MATH_RE = re.compile(r"^\d[\d.,]*\s*[\^_\\{×·±*/=<>+\-]")
_HINTS = ("^", "_", "\\", "<", "*")


def _wrap(text: str, bit: int) -> str:
    return _OPEN[bit] + text + _CLOSE[bit]


def _closing_brace(text: str, start: int) -> int:
    """Index of the brace closing the group opened just before *start*, or -1."""
    depth = 1
    pos = start
    while pos < len(text):
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def _mark_braced(text: str, *, in_math: bool) -> str:
    """Swap ``^{…}``, ``_{…}`` and the styling commands for marks, innermost first."""
    out: list[str] = []
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if ch in "^_" and pos + 1 < len(text) and text[pos + 1] == "{":
            end = _closing_brace(text, pos + 2)
            if end < 0:
                out.append(text[pos:])
                break
            inner = _mark_braced(text[pos + 2 : end], in_math=in_math)
            out.append(_wrap(inner, SUP if ch == "^" else SUB))
            pos = end + 1
            continue
        if ch == "\\":
            m = _STYLED_COMMAND_RE.match(text, pos)
            if m is not None:
                end = _closing_brace(text, m.end())
                if end < 0:
                    out.append(text[pos:])
                    break
                inner = _mark_braced(text[m.end() : end], in_math=in_math)
                out.append(_wrap(inner, _COMMAND_STYLE[m.group(1)]))
                pos = end + 1
                continue
        out.append(ch)
        pos += 1
    marked = "".join(out)
    if in_math and ("^" in marked or "_" in marked):
        marked = _SINGLE_SCRIPT_RE.sub(
            lambda m: _wrap(m.group(2), SUP if m.group(1) == "^" else SUB), marked
        )
    return marked


def _mark(content: str) -> str:
    def math(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            inner = m.group(1)
            if inner[:1].isdigit() and not _DIGIT_LED_MATH_RE.match(inner):
                # A currency amount, not math (keep $10^{-3}$, $2^n$, $3.2 \times 10^{-5}$).
                return m.group(0)
            return "$" + _mark_braced(inner, in_math=True) + "$"
        return "\\(" + _mark_braced(m.group(2), in_math=True) + "\\)"

    marked = _MATH_SPAN_RE.sub(math, content) if ("$" in content or "\\(" in content) else content
    # Outside math only the braced forms count: ``^{3}`` is an OCR leak, a bare
    # ``^x`` or ``_x`` an exponent or an identifier.
    if "{" in marked:
        parts: list[str] = []
        pos = 0
        for m in _MATH_SPAN_RE.finditer(marked):
            parts.append(_mark_braced(marked[pos : m.start()], in_math=False))
            parts.append(m.group(0))
            pos = m.end()
        parts.append(_mark_braced(marked[pos:], in_math=False))
        marked = "".join(parts)
    if "<" in marked:
        marked = _HTML_TAG_RE.sub(
            lambda m: (_CLOSE if m.group(1) else _OPEN)[_HTML_STYLE[m.group(2).lower()]], marked
        )
    if "*" in marked:
        marked = _MD_BOLD_RE.sub(lambda m: _wrap(m.group(1), BOLD), marked)
        marked = _MD_ITALIC_RE.sub(lambda m: _wrap(m.group(1), ITALIC), marked)
    return marked


def styled_from_ocr(content: str | None) -> str | None:
    """The OCR text *content* as a styled source; None when it marks no formatting."""
    if not content or not any(hint in content for hint in _HINTS):
        return None
    marked = _mark(content)
    if not any(mark in marked for mark in _MARK_STYLE):
        return None
    from bibr.input.consolidate_text import clean_text_content_late

    cleaned = clean_text_content_late(marked, from_ocr=True)
    builder = StyledText()
    depth = dict.fromkeys(_OPEN, 0)
    style = 0
    run: list[str] = []
    for ch in cleaned:
        hit = _MARK_STYLE.get(ch)
        if hit is None:
            run.append(ch)
            continue
        builder.add("".join(run), style)
        run = []
        bit, opening = hit
        depth[bit] = depth[bit] + 1 if opening else max(0, depth[bit] - 1)
        style = sum(b for b, count in depth.items() if count)
    builder.add("".join(run), style)
    return builder.markup()

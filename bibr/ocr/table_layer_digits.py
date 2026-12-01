"""Correct digits an OCR model misread in a table, from the page's text layer.

Tables always go to the vision model, even on a page with a good text layer:
the model reads a table's structure (spans, multi-level headers) better than
geometry does. It also misreads a digit now and then. In a Psychological
Science table, ``t(111)`` came out as ``t(171)`` four times, and a test's
degrees of freedom are what a reader checks.

The text layer prints the same numbers, so this module lines the OCR'd
numbers up against the layer's numbers in the region, in reading order, and
corrects a number only when all of these hold:

- the two sit opposite each other in a run the alignment pairs one to one;
- they have the same length and differ in exactly one character, a digit in
  both;
- the OCR'd value occurs in the table more often than in the layer, and the
  layer's value less often.

Nothing else changes: structure, words and every other number stay as the
model read them, and a number in LaTeX maths (``\\(R^{2}\\)``, ``\\beta_{01}``)
is never changed. A layer that reads the table in another order leaves runs
unpaired, and an unpaired number is never changed.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

# A number as a table prints it: digits, with "." or "," between digit groups.
# Digits inside a word are left alone: a chemical formula ("C4H10O3") or an
# accession ("JBPGM000000000") lines up badly with the layer, whose copy can
# differ in length or in a letter the correction cannot write.
_NUMBER_RE = re.compile(r"(?<![^\W\d_])\d+(?:[.,]\d+)*(?![^\W\d_])")
# The text between two tags.
_TEXT_NODE_RE = re.compile(r">([^<]+)<")
# Maths the model wrote as LaTeX: an inline span, or a sub- or superscript.
# Its digits are never corrected. The layer breaks a script up ("β10" reads
# "βµ 10"), so a subscript lines up with the wrong layer number: correcting
# ``\beta_{01}`` from it gave ``\beta_{00}``, the intercept again.
_LATEX_SPAN_RE = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]|\$[^$]*\$|[_^](?:\{[^{}]*\}|\w)", re.DOTALL)
# Above this many numbers on either side the alignment is skipped: it is
# quadratic in the worst case, and no printed table holds this many.
_MAX_NUMBERS = 6000


def _one_digit_apart(a: str, b: str) -> bool:
    if len(a) != len(b) or a == b:
        return False
    diffs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    return len(diffs) == 1 and diffs[0][0].isdigit() and diffs[0][1].isdigit()


def correct_table_digits(table_html: str, layer_text: str) -> tuple[str, int]:
    """*table_html* with misread digits corrected from *layer_text*, and how many.

    *layer_text* is the PDF text layer inside the table's region. See the
    module docstring for when a number is changed.
    """
    if not layer_text or not table_html:
        return table_html, 0
    layer = _NUMBER_RE.findall(unicodedata.normalize("NFKC", layer_text))
    nodes = list(_TEXT_NODE_RE.finditer(table_html))
    found: list[tuple[int, int, int, str]] = []  # (node, start, end, value)
    for node_index, node in enumerate(nodes):
        text = node.group(1)
        maths = (
            [(m.start(), m.end()) for m in _LATEX_SPAN_RE.finditer(text)]
            if ("\\" in text or "$" in text or "_" in text or "^" in text)
            else []
        )
        for m in _NUMBER_RE.finditer(text):
            if any(lo <= m.start() < hi for lo, hi in maths):
                continue
            found.append((node_index, m.start(), m.end(), m.group(0)))
    if not layer or not found or len(layer) > _MAX_NUMBERS or len(found) > _MAX_NUMBERS:
        return table_html, 0

    ocr_values = [value for *_, value in found]
    ocr_count, layer_count = Counter(ocr_values), Counter(layer)
    fixes: dict[int, str] = {}
    matcher = SequenceMatcher(None, ocr_values, layer, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace" or i2 - i1 != j2 - j1:
            continue
        for k in range(i2 - i1):
            read, printed = ocr_values[i1 + k], layer[j1 + k]
            if (
                _one_digit_apart(read, printed)
                and ocr_count[read] > layer_count[read]
                and layer_count[printed] > ocr_count[printed]
            ):
                fixes[i1 + k] = printed
                ocr_count[read] -= 1
                ocr_count[printed] += 1
    if not fixes:
        return table_html, 0

    by_node: dict[int, list[tuple[int, int, str]]] = {}
    for index, printed in fixes.items():
        node_index, start, end, _ = found[index]
        by_node.setdefault(node_index, []).append((start, end, printed))
    out: list[str] = []
    pos = 0
    for node_index, node in enumerate(nodes):
        if node_index not in by_node:
            continue
        text = node.group(1)
        pieces: list[str] = []
        cursor = 0
        for start, end, printed in sorted(by_node[node_index]):
            pieces.append(text[cursor:start])
            pieces.append(html.escape(printed, quote=False))
            cursor = end
        pieces.append(text[cursor:])
        out.append(table_html[pos : node.start(1)])
        out.append("".join(pieces))
        pos = node.end(1)
    out.append(table_html[pos:])
    return "".join(out), len(fixes)

"""Styled sources read from structured inputs (JATS, HTML, ePub).

The native parsers flatten an element to plain text with their own walkers,
which handle whitespace, MathML and word boundaries carefully. The styled
source does not need to match that text exactly: the export aligns each
sentence against it (:mod:`bibr.utils.inline_markup`). So it is read here by
a second, simple walk that only tracks which tags each piece of text sits in,
and only for an element that holds a formatting tag at all.

JATS: ``<italic>``, ``<bold>``, ``<sup>``, ``<sub>``; in MathML the scripts of
``<msup>``, ``<msub>`` and ``<msubsup>``, and a one-letter ``<mi>``, which
renders italic. HTML and XHTML (ePub): ``<i>``, ``<em>``, ``<b>``,
``<strong>``, ``<sup>``, ``<sub>``, ``<var>`` and ``<cite>`` as italic, and
the same MathML.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

JATS_STYLES: dict[str, int] = {"italic": ITALIC, "bold": BOLD, "sup": SUP, "sub": SUB}
HTML_STYLES: dict[str, int] = {
    "i": ITALIC,
    "em": ITALIC,
    "var": ITALIC,
    "cite": ITALIC,
    "b": BOLD,
    "strong": BOLD,
    "sup": SUP,
    "sub": SUB,
}
# MathML elements whose children after the first are scripts.
_MATH_SCRIPTS: dict[str, tuple[int, ...]] = {
    "msup": (0, SUP),
    "msub": (0, SUB),
    "msubsup": (0, SUB, SUP),
}
# Elements whose text is never part of the running text.
_SKIP_XML = frozenset({"annotation", "annotation-xml", "tex-math", "alt-text", "long-desc"})


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _mi_style(el: Any, attr: Callable[[Any, str], str | None]) -> int:
    variant = (attr(el, "mathvariant") or "").lower()
    if variant:
        style = 0
        if "italic" in variant:
            style |= ITALIC
        if "bold" in variant:
            style |= BOLD
        return style
    return ITALIC


def styled_from_xml(
    el: Any,
    styles: dict[str, int] = JATS_STYLES,
    *,
    skip: Iterable[str] = (),
    separate: Iterable[str] = (),
) -> str | None:
    """The styled source of an lxml/ElementTree element; None when it holds
    no formatting tag.

    Subtrees named in *skip* are left out (their text is read elsewhere);
    elements named in *separate* start and end with a space.
    """
    if el is None:
        return None
    wanted = set(styles) | {"mi", *_MATH_SCRIPTS}
    if not any(_local(node.tag) in wanted for node in el.iter() if node is not el):
        return None
    skipped = _SKIP_XML | set(skip)
    separated = set(separate)
    builder = StyledText()

    def attr(node: Any, name: str) -> str | None:
        return node.get(name)

    # Explicit stack: (node, style, phase) where phase 0 = enter, 1 = tail.
    stack: list[tuple[Any, int, int]] = [(el, 0, 0)]
    while stack:
        node, style, phase = stack.pop()
        name = _local(node.tag)
        if phase == 1:
            if name in separated:
                builder.add(" ")
            if node.tail and node is not el:
                builder.add(node.tail, style)
            continue
        own = style | styles.get(name, 0)
        if name == "mi":
            text = "".join(node.itertext()).strip()
            if len(text) == 1 and text.isalpha():
                own |= _mi_style(node, attr)
        # The tail is read in the parent's style, after the children.
        stack.append((node, style, 1))
        if name in separated:
            builder.add(" ")
        if node.text:
            builder.add(node.text, own)
        scripts = _MATH_SCRIPTS.get(name)
        pending: list[tuple[Any, int, int]] = []
        elem_index = 0
        for child in node:
            if not isinstance(child.tag, str):
                # Comments and processing instructions still carry tail text in parent's style.
                if child.tail:
                    pending.append((_TailOnly(child.tail), own, 1))
                continue
            child_name = _local(child.tag)
            if child_name in skipped:
                if child.tail:
                    pending.append((_TailOnly(child.tail), own, 1))
                elem_index += 1
                continue
            child_style = own
            if scripts is not None and 0 < elem_index < len(scripts):
                child_style = own | scripts[elem_index]
            pending.append((child, child_style, 0))
            elem_index += 1
        stack.extend(reversed(pending))
    return builder.markup()


class _TailOnly:
    """Stands in for a skipped element: only its tail is read."""

    __slots__ = ("tail",)
    tag = ""
    text = None

    def __init__(self, tail: str) -> None:
        self.tail = tail

    def __iter__(self):
        return iter(())


def styled_from_soup(tag: Any, *, separate: Callable[[str], bool] | None = None) -> str | None:
    """The styled source of a BeautifulSoup tag (or a list of sibling nodes);
    None when it holds no formatting tag.

    *separate(name)* says whether an element starts and ends a word.
    """
    from bs4 import CData, NavigableString, Tag

    nodes = tag if isinstance(tag, list) else [tag]
    wanted = set(HTML_STYLES) | {"mi", *_MATH_SCRIPTS}

    def has_style(node: Any) -> bool:
        if not isinstance(node, Tag):
            return False
        if (node.name or "").lower() in wanted:
            return True
        return node.find(lambda t: (t.name or "").lower() in wanted) is not None

    if not any(has_style(node) for node in nodes):
        return None
    builder = StyledText()
    root_style = 0
    stack: list[tuple[Any, int, int]] = [(node, root_style, 0) for node in reversed(nodes)]
    while stack:
        node, style, phase = stack.pop()
        if isinstance(node, Tag):
            name = (node.name or "").lower()
            if name in ("script", "style", "annotation", "annotation-xml", "template"):
                continue
            sep = separate(name) if separate is not None else False
            if phase == 1:
                if sep:
                    builder.add(" ")
                continue
            own = style | HTML_STYLES.get(name, 0)
            if name == "mi":
                text = node.get_text().strip()
                if len(text) == 1 and text.isalpha():
                    own |= _mi_style(node, lambda n, k: n.get(k))
            if sep:
                builder.add(" ")
            stack.append((node, style, 1))
            children = [c for c in node.children if isinstance(c, (Tag, NavigableString))]
            scripts = _MATH_SCRIPTS.get(name)
            element_index = 0
            pending: list[tuple[Any, int, int]] = []
            for child in children:
                child_style = own
                if isinstance(child, Tag):
                    if scripts is not None and 0 < element_index < len(scripts):
                        child_style = own | scripts[element_index]
                    element_index += 1
                pending.append((child, child_style, 0))
            stack.extend(reversed(pending))
        elif type(node) in (NavigableString, CData):
            builder.add(str(node), style)
    return builder.markup()

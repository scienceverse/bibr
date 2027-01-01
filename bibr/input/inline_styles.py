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

import re
from collections.abc import Callable, Iterable
from typing import Any

from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

# Shared Unicode power/subscript helpers so JATS _Walker and styled_from_xml
# agree on the exact characters and never double-raise (e.g. 10<sup>⁻⁵</sup>).
SUP_POWER_TRANS = str.maketrans("0123456789+-−–‐‑", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻⁻⁻")
SUB_DF_TRANS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_POWER_EXP_RE = re.compile(r"[+−–‐‑⁺⁻-]?[0-9⁰¹²³⁴-⁹]{1,3}[∗*]?")
BASE_TEN_RE = re.compile(r"(?:^|(?<![\d.]))10\s*$")
CHI_BASE_RE = re.compile(r"(?:^|(?<![A-Za-z0-9_]))[χX]\s*$")
DF_SUB_TEXT_RE = re.compile(r"^\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)?$")
DF_STAT_BEFORE_RE = re.compile(r"(?:^|(?<![A-Za-z0-9_]))(?:[tFrH]|[χX][²2])\s*$")
DF_COMP_AFTER_RE = re.compile(r"^\s*(?:<=|>=|≤|≥|⩽|⩾|≈|=|<|>)")


def _xml_local(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def xml_has_xref(el: Any) -> bool:
    """True when *el* contains any ``<xref>`` descendant."""
    return any(_xml_local(desc.tag) == "xref" for desc in el.iter() if desc is not el)


def xml_tail_after(el: Any) -> str:
    """Immediate following text after *el* (its tail, or its next sibling's text)."""
    if el.tail and el.tail.strip():
        return str(el.tail)
    parent = el.getparent()
    if parent is None:
        return str(el.tail or "")
    nxt = el.getnext()
    while nxt is not None:
        if isinstance(nxt.tag, str):
            txt = "".join(nxt.itertext())
            if txt.strip():
                return txt
        elif nxt.tail and nxt.tail.strip():
            return str(nxt.tail)
        nxt = nxt.getnext()
    return str(parent.tail or "")


def split_ten_prefix(node: Any) -> bool:
    """Is this the leading digit in a split MathML power such as 1<msup>0 …?"""
    if _xml_local(node.tag) != "mn" or (node.text or "").strip() != "1":
        return False
    sibling = node.getnext()
    return (
        sibling is not None
        and _xml_local(sibling.tag) == "msup"
        and len(sibling) == 2
        and "".join(sibling[0].itertext()).strip() == "0"
        and bool(_POWER_EXP_RE.fullmatch("".join(sibling[1].itertext()).strip()))
    )


def math_power_ten(base: str, exponent: str, preceding_text: str) -> str | None:
    """Some MathML producers place the leading 1 outside the superscript base."""
    split = base == "0" and re.search(r"(?<![\d.])1\s*$", preceding_text)
    if (base == "10" or split) and _POWER_EXP_RE.fullmatch(exponent):
        return base + exponent.translate(SUP_POWER_TRANS)
    return None


def power_ten_unicode(sup_el: Any, preceding_text: str) -> str | None:
    """Render a numeric exponent in plain text without re-raising styled digits."""
    if xml_has_xref(sup_el):
        return None
    raw = "".join(sup_el.itertext()).strip()
    if _POWER_EXP_RE.fullmatch(raw) and any(c in "⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹" for c in raw):
        return raw.translate(SUP_POWER_TRANS)
    # A publisher can mix a raised Unicode digit with separately styled
    # digits, e.g. 10<sup>-</sup>¹<sup>07</sup>. Keep the full exponent
    # raised in plain text and avoid a second shift in formatted text.
    prefix = re.search(r"(?<![\d.])10[⁺⁻]([⁰¹²³⁴-⁹]{1,2})$", preceding_text)
    if prefix and re.fullmatch(r"[0-9]{1,2}", raw) and len(prefix[1]) + len(raw) <= 3:
        return raw.translate(SUP_POWER_TRANS)
    if not BASE_TEN_RE.search(preceding_text):
        return None
    if re.fullmatch(r"[+−–‐‑-]?[0-9]{1,3}\.[0-9]+", raw):
        # Unicode has no superscript decimal point. Keep the grouping explicit.
        return "^" + raw
    if raw in ("-", "−", "+") and re.match("[⁰¹²³⁴-⁹]", sup_el.tail or ""):
        return raw.translate(SUP_POWER_TRANS)
    if not _POWER_EXP_RE.fullmatch(raw):
        return None
    return raw.translate(SUP_POWER_TRANS)


def chi_square_unicode(sup_el: Any, preceding_text: str) -> str | None:
    """Return ``'²'`` for ``χ<sup>2</sup>`` / ``X<sup>2</sup>`` without xrefs, else ``None``."""
    if xml_has_xref(sup_el):
        return None
    if not CHI_BASE_RE.search(preceding_text):
        return None
    if "".join(sup_el.itertext()).strip() == "2":
        return "²"
    return None


def df_subscript_unicode(sub_el: Any, preceding_text: str) -> str | None:
    """Return Unicode subscript digits for ``t<sub>31</sub> = ...`` / ``χ<sup>2</sup><sub>1</sub> = ...``."""
    if xml_has_xref(sub_el):
        return None
    if not DF_STAT_BEFORE_RE.search(preceding_text):
        return None
    raw = "".join(sub_el.itertext()).strip()
    if not raw or not DF_SUB_TEXT_RE.fullmatch(raw):
        return None
    if not DF_COMP_AFTER_RE.match(xml_tail_after(sub_el)):
        return None
    return raw.translate(SUB_DF_TRANS)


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


def _mi_style(variant: object) -> int:
    if not isinstance(variant, str) or not variant:
        return ITALIC
    variant = variant.lower()
    style = 0
    if "italic" in variant:
        style |= ITALIC
    if "bold" in variant:
        style |= BOLD
    return style


_FN_XREF_TYPES = frozenset({"fn", "table-fn", "corresp", "author-notes"})


def styled_from_xml(
    el: Any,
    styles: dict[str, int] = JATS_STYLES,
    *,
    skip: Iterable[str] = (),
    separate: Iterable[str] = (),
    skip_fn_xrefs: bool = False,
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

    # Explicit stack: (node, style, phase) where phase 0 = enter, 1 = tail.
    stack: list[tuple[Any, int, int]] = [(el, 0, 0)]
    while stack:
        node, style, phase = stack.pop()
        name = _local(node.tag)
        if phase == 1:
            if name in separated:
                builder.add(" ")
            if (
                node.tail
                and node is not el
                and not (styles is JATS_STYLES and node.tail.isspace() and split_ten_prefix(node))
            ):
                builder.add(node.tail, style)
            continue
        own = style | styles.get(name, 0)
        if name == "mi":
            text = "".join(node.itertext()).strip()
            if len(text) == 1 and text.isalpha():
                own |= _mi_style(node.get("mathvariant"))
        # Mirror JATS Unicode power-of-10 / χ² / subscript-df rendering with
        # SUP/SUB cleared so transfer() never double-raises (10<sup>⁻⁵</sup>).
        if (
            node is not el
            and styles is JATS_STYLES
            and name in {"sup", "sub", "msup", "msub", "msubsup"}
        ):
            prev_plain = "".join(builder._chars[-16:])
            if name == "sup":
                if (u_exp := power_ten_unicode(node, prev_plain)) is not None or (
                    u_exp := chi_square_unicode(node, prev_plain)
                ) is not None:
                    builder.add(u_exp, style & ~SUP)
                    if node.tail:
                        builder.add(node.tail, style)
                    continue
            elif name == "sub":
                if (u_sub := df_subscript_unicode(node, prev_plain)) is not None:
                    builder.add(u_sub, style & ~SUB)
                    if node.tail:
                        builder.add(node.tail, style)
                    continue
            elif name == "msup":
                kids = [c for c in node if isinstance(c.tag, str)]
                if len(kids) == 2:
                    base_txt = "".join(kids[0].itertext()).strip()
                    exp_txt = "".join(kids[1].itertext()).strip()
                    if (power := math_power_ten(base_txt, exp_txt, prev_plain)) is not None:
                        builder.add(power, style & ~SUP)
                        if node.tail:
                            builder.add(node.tail, style)
                        continue
                    if base_txt in ("χ", "X") and exp_txt == "2":
                        builder.add(base_txt + "²", style & ~SUP)
                        if node.tail:
                            builder.add(node.tail, style)
                        continue
            elif name == "msub":
                kids = [c for c in node if isinstance(c.tag, str)]
                if len(kids) == 2:
                    base_txt = "".join(kids[0].itertext()).strip()
                    sub_txt = "".join(kids[1].itertext()).strip()
                    if (
                        DF_STAT_BEFORE_RE.search(base_txt)
                        and DF_SUB_TEXT_RE.fullmatch(sub_txt)
                        and DF_COMP_AFTER_RE.match(xml_tail_after(node))
                    ):
                        base_style = style | (
                            ITALIC if len(base_txt) == 1 and base_txt.isalpha() else 0
                        )
                        builder.add(base_txt, base_style)
                        builder.add(sub_txt.translate(SUB_DF_TRANS), style & ~SUB)
                        if node.tail:
                            builder.add(node.tail, style)
                        continue
            elif name == "msubsup":
                kids = [c for c in node if isinstance(c.tag, str)]
                if len(kids) == 3:
                    base_txt = "".join(kids[0].itertext()).strip()
                    sub_txt = "".join(kids[1].itertext()).strip()
                    sup_txt = "".join(kids[2].itertext()).strip()
                    if (
                        base_txt in ("χ", "X")
                        and sup_txt == "2"
                        and DF_SUB_TEXT_RE.fullmatch(sub_txt)
                        and DF_COMP_AFTER_RE.match(xml_tail_after(node))
                    ):
                        builder.add(
                            base_txt + "²" + sub_txt.translate(SUB_DF_TRANS), style & ~(SUP | SUB)
                        )
                        if node.tail:
                            builder.add(node.tail, style)
                        continue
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
            if child_name in skipped or (
                skip_fn_xrefs
                and child_name == "xref"
                and (child.get("ref-type") or "").strip().lower() in _FN_XREF_TYPES
            ):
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
                    own |= _mi_style(node.get("mathvariant"))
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

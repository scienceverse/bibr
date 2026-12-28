"""OOXML Math Markup Language (OMML) helpers.

Recursively flattens ``<m:oMath>`` / ``<m:oMathPara>`` subtrees into readable
plain text preserving structural math semantics (fractions, roots, subscripts,
Unicode superscripts, delimiters, n-ary operators, and matrices) so downstream
statistics extraction (e.g. ``η_p²``, ``χ²(2)``, ``10⁻⁵``) and paragraph flow
remain intact without depending on a full math renderer.
"""

from __future__ import annotations

import re

OMML_NAMESPACE = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_M = f"{{{OMML_NAMESPACE}}}"
_M_VAL = f"{_M}val"
_M_T = f"{_M}t"

_MAX_OMML_DEPTH = 64

# Property containers whose descendants carry formatting flags, not visible math.
_SKIP_TAGS = frozenset(
    {
        "accPr",
        "argPr",
        "barPr",
        "borderBoxPr",
        "boxPr",
        "ctrlPr",
        "dPr",
        "eqArrPr",
        "fPr",
        "funcPr",
        "groupChrPr",
        "limLowPr",
        "limUppPr",
        "mPr",
        "mcs",
        "naryPr",
        "oMathParaPr",
        "phantPr",
        "rPr",
        "radPr",
        "sPrePr",
        "sSubPr",
        "sSubSupPr",
        "sSupPr",
    }
)

# Unicode superscript mapping so statistical notation (χ²(2), R², η_p², 10⁻⁵)
# remains directly extractable by EquationExtractor after flattening.
_SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "−": "⁻",
    "–": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "n": "ⁿ",
    "i": "ⁱ",
}

_SIMPLE_ATOM_RE = re.compile(r"^[\w\u0370-\u03FF⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱ.]+$")
_TOP_BINARY_OP_RE = re.compile(r"[+\-−–/=\s]")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    if tag.startswith(_M):
        return tag[len(_M) :]
    return tag.rsplit("}", 1)[-1]


def _child(el, local: str):
    for child in el:
        if _local_name(child.tag) == local:
            return child
    return None


def _children(el, local: str) -> list:
    return [child for child in el if _local_name(child.tag) == local]


def _prop_val(el, pr_name: str, child_name: str, default: str) -> str:
    pr = _child(el, pr_name)
    if pr is None:
        return default
    node = _child(pr, child_name)
    if node is None:
        return default
    val = node.get(_M_VAL)
    if val is None:
        val = node.get("val")
    return default if val is None else val


def _is_wrapped(text: str) -> bool:
    if len(text) < 2 or text[0] != "(" or text[-1] != ")":
        return False
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx != len(text) - 1:
                return False
    return depth == 0


def _wrap_if_compound(text: str) -> str:
    if not text or _is_wrapped(text):
        return text
    if _SIMPLE_ATOM_RE.fullmatch(text):
        return text
    if _TOP_BINARY_OP_RE.search(text):
        return f"({text})"
    return text


def _to_unicode_superscript(text: str) -> str | None:
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return None
    if all(ch in _SUPERSCRIPT_MAP for ch in compact):
        return "".join(_SUPERSCRIPT_MAP[ch] for ch in compact)
    return None


def _format_sup(sup: str) -> str:
    sup = sup.strip()
    if not sup:
        return ""
    uni = _to_unicode_superscript(sup)
    if uni is not None:
        return uni
    return f"^{sup}" if len(sup) == 1 else f"^{{{sup}}}"


def _format_sub(sub: str) -> str:
    sub = sub.strip()
    if not sub:
        return ""
    if _SIMPLE_ATOM_RE.fullmatch(sub):
        return f"_{sub}"
    return f"_{{{sub}}}"


def _flat_text(el) -> str:
    return "".join(t.text for t in el.iter(_M_T) if t.text)


def _walk(el, depth: int = 0) -> str:
    if depth > _MAX_OMML_DEPTH:
        return _flat_text(el)

    ln = _local_name(el.tag)
    if ln in _SKIP_TAGS:
        return ""
    if ln == "t":
        return el.text or ""

    if ln == "f":
        num_el = _child(el, "num")
        den_el = _child(el, "den")
        num = _walk(num_el, depth + 1).strip() if num_el is not None else ""
        den = _walk(den_el, depth + 1).strip() if den_el is not None else ""
        if num and den:
            return f"{_wrap_if_compound(num)}/{_wrap_if_compound(den)}"
        return num or den

    if ln == "rad":
        e_el = _child(el, "e")
        deg_el = _child(el, "deg")
        radicand = _walk(e_el, depth + 1).strip() if e_el is not None else ""
        deg = _walk(deg_el, depth + 1).strip() if deg_el is not None else ""
        if not radicand:
            return ""
        inner = radicand if _SIMPLE_ATOM_RE.fullmatch(radicand) else f"({radicand})"
        if deg:
            uni = _to_unicode_superscript(deg)
            prefix = uni if uni is not None else f"{deg}"
            return f"{prefix}√{inner}"
        return f"√{inner}"

    if ln == "sSup":
        e_el = _child(el, "e")
        sup_el = _child(el, "sup")
        base = _walk(e_el, depth + 1) if e_el is not None else ""
        sup = _walk(sup_el, depth + 1) if sup_el is not None else ""
        return f"{base}{_format_sup(sup)}"

    if ln == "sSub":
        e_el = _child(el, "e")
        sub_el = _child(el, "sub")
        base = _walk(e_el, depth + 1) if e_el is not None else ""
        sub = _walk(sub_el, depth + 1) if sub_el is not None else ""
        return f"{base}{_format_sub(sub)}"

    if ln == "sSubSup":
        e_el = _child(el, "e")
        sub_el = _child(el, "sub")
        sup_el = _child(el, "sup")
        base = _walk(e_el, depth + 1) if e_el is not None else ""
        sub = _walk(sub_el, depth + 1) if sub_el is not None else ""
        sup = _walk(sup_el, depth + 1) if sup_el is not None else ""
        return f"{base}{_format_sub(sub)}{_format_sup(sup)}"

    if ln == "d":
        beg = _prop_val(el, "dPr", "begChr", "(")
        end = _prop_val(el, "dPr", "endChr", ")")
        sep = _prop_val(el, "dPr", "sepChr", "|")
        parts = [_walk(e, depth + 1) for e in _children(el, "e")]
        return f"{beg}{sep.join(parts)}{end}"

    if ln == "nary":
        op = _prop_val(el, "naryPr", "chr", "∫")
        sub_el = _child(el, "sub")
        sup_el = _child(el, "sup")
        e_el = _child(el, "e")
        sub = _walk(sub_el, depth + 1) if sub_el is not None else ""
        sup = _walk(sup_el, depth + 1) if sup_el is not None else ""
        body = _walk(e_el, depth + 1).strip() if e_el is not None else ""
        head = f"{op}{_format_sub(sub)}{_format_sup(sup)}"
        return f"{head} {body}".strip() if body else head

    if ln == "m":
        row_strs: list[str] = []
        for mr in _children(el, "mr"):
            cells = [_walk(e, depth + 1).strip() for e in _children(mr, "e")]
            row_strs.append(", ".join(cells))
        return "; ".join(row_strs)

    return "".join(_walk(child, depth + 1) for child in el)


def omml_to_text(omath_el) -> str:
    """Recursively convert an OMML subtree to plain text.

    Preserves fractions (``m:f``), roots (``m:rad``), Unicode superscripts
    (``m:sSup``), subscripts (``m:sSub``), sub-superscripts (``m:sSubSup``),
    delimiters (``m:d``), n-ary operators (``m:nary``), and matrices (``m:m``).
    Unknown container tags fall back to concatenating their children.
    """
    return _walk(omath_el, 0).strip()

"""Read text, p-values, test statistics and numbers in one way.

The publisher's XML (JATS), GROBID's TEI and a bibr export all pass through
these functions, so a difference in a score comes from the texts and not from
two ways of reading them.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

_NOT_PRINTED = frozenset({"annotation", "annotation-xml", "alt-text", "long-desc"})
_SPACE_AFTER = frozenset(
    {"p", "title", "label", "sec", "td", "th", "list-item", "break", "br", "caption", "note"}
    | {"row", "cell"}
)


def local(element: Any) -> str:
    """The tag without its namespace; "" for a comment or a processing instruction."""
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def is_inside(element: Any, names: frozenset[str]) -> bool:
    """Whether one of these elements is around it."""
    return any(local(parent) in names for parent in element.iterancestors())


# ---------------------------------------------------------------------------
# From XML to text
# ---------------------------------------------------------------------------

_DF = re.compile(r"\(?\d[\d., N=]*\)?")
_BEFORE_DF = re.compile(r"(?:(?<![A-Za-z])[tFrzZQH]|χ ?2?|(?<![A-Za-z])X ?2)\s*$")


def _is_df_subscript(element: Any, before: list[str]) -> bool:
    """Whether this is the subscript in t₃₁ or F₁,₉₇: numbers, right after the name of a statistic."""
    parent = element.getparent()
    math = parent is not None and local(parent) == "msub" and parent.index(element) == 1
    if local(element) != "sub" and not math:
        return False
    content = "".join(element.itertext()).strip()
    return bool(_DF.fullmatch(content) and _BEFORE_DF.search("".join(before[-4:])))


def text(
    element: Any,
    skip: frozenset[str] = frozenset(),
    apart: frozenset[str] = frozenset(),
    *,
    raised: str = " ",
    bracket_df: bool = False,
) -> str:
    """The printed text of an element, without the elements in *skip*.

    A space goes before the elements in *apart*, and *raised* before a raised
    part that follows a digit: "2024" and the citation 32 are two numbers, and
    so are the 10 and the 6 of a power of ten. With "^", 10<sup>-4</sup> is
    still a power for p_values(). TeX is read only where no MathML stands
    beside it. With *bracket_df*, degrees of freedom that are a
    subscript in the XML get brackets: "t(31)" for t₃₁.
    """
    out: list[str] = []

    def after_digit() -> bool:
        return next((s for s in reversed(out) if s), "")[-1:].isdigit()

    def walk(x: Any) -> None:
        tag = local(x)
        if not tag or tag in skip or tag in _NOT_PRINTED:
            return
        children = list(x)
        if tag == "alternatives" and any(local(c) == "math" for c in children):
            children = [c for c in children if local(c) == "math"]
        if tag == "tex-math":
            out.append(tex(x.text or ""))
            return
        brackets = bracket_df and _is_df_subscript(x, out)
        if brackets:
            out.append("(")
        elif tag == "sup" and after_digit():
            out.append(raised)
        elif tag in apart:
            out.append(" ")
        out.append(x.text or "")
        for i, child in enumerate(children):
            is_raised = tag in ("msup", "msubsup") and 0 < i == len(children) - 1
            if is_raised and after_digit():
                out.append(raised)
            walk(child)
            out.append(child.tail or "")
        if brackets:
            out.append(")")
        if tag in _SPACE_AFTER:
            out.append(" ")

    walk(element)
    return re.sub(r"\s+", " ", "".join(out)).strip()


# TeX commands for a printed character. All other commands only set the type.
_TEX_CHARACTERS = {
    r"leq?": "≤", r"geq?": "≥", "(?:lt|textless)": "<", "(?:gt|textgreater)": ">", "times": "×", "pm": "±", "approx": "≈",
    "cong": "≅", "cdot": "·", "sim": "~", "prime": "'", "alpha": "α", "beta": "β", "gamma": "γ",
    "(?:var)?epsilon": "ε", "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "(?:var)?phi": "φ", "(?:up)?chi": "χ", "omega": "ω",
    "Delta": "Δ", "Omega": "Ω",
}  # fmt: skip
_TEX_TYPE = re.compile(
    r"\\(?:math(?:rm|it|bf|sf|ord|bfit)|text(?:rm|it|bf|sf)?|boldsymbol|varvec|bm|pmb|rm|it|bf"
    r"|operatorname|left|right|big|Big)(?![A-Za-z])\s*"
)


def tex(source: str) -> str:
    """A formula in TeX as plain text."""
    document = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", source, re.DOTALL)
    s = (document.group(1) if document else source).strip().strip("$")
    s = _TEX_TYPE.sub("", s)
    s = re.sub(r"\\(?:[:,;!> ]|q?quad(?![A-Za-z]))", " ", s)
    for name, character in {**_TEX_CHARACTERS, "[A-Za-z]+": ""}.items():
        s = re.sub(rf"\\{name}(?![A-Za-z])\s*", character, s)
    return re.sub(r"[{}\\^_]", "", s)


# ---------------------------------------------------------------------------
# One spelling for one character
# ---------------------------------------------------------------------------

_ONE_SPELLING = str.maketrans(
    {
        **dict.fromkeys("−–—‐‑", "-"),
        **dict.fromkeys("\u00ad\u200b\u2061\u2062\u2063", ""),
        "⩽": "≤",
        "⩾": "≥",
    }
)
_RAISED_EXPONENT = re.compile("[⁺⁻][⁰¹²³⁴-⁹]+")


def norm(s: str | None) -> str:
    """Text with one spelling for dashes, signs and spaces. 10⁻⁴ becomes 10^-4, so that it can
    still be told from a 10-4 that lost its raised sign."""
    s = _RAISED_EXPONENT.sub(lambda m: "^" + m.group(), s or "")
    s = unicodedata.normalize("NFKC", s).translate(_ONE_SPELLING)
    s = s.replace("<=", "≤").replace(">=", "≥")
    s = re.sub(r"(?<=\d)·(?=\d)", ".", s)
    return re.sub(r"\s+", " ", s)


def key(s: str | None) -> str:
    """Only the letters, digits and a few signs, in lower case: for comparing names and headings."""
    return re.sub(r"[^0-9a-zα-ωά-ώ%<>=²]", "", norm(s).lower())


_SECTION_NUMBER = re.compile(
    r"^\s*(?:\(\d+(?:\.\d+)*\)\s*|\d+(?:\.\d+)*\s*(?:[.):|]\s*|\s+)"
    r"|(?:[IVX]+|[A-Z]|S\d+)\s*[.):|]\s*)"
)


def heading_key(s: str) -> str:
    """A heading without its number: "2.1 Methods", "II. Methods", but "[3H]Ryanodine binding"."""
    return key(_SECTION_NUMBER.sub("", norm(s), count=1)) or key(s)


# ---------------------------------------------------------------------------
# p-values, test statistics, numbers
# ---------------------------------------------------------------------------

_P_VALUE = re.compile(
    r"""(?<![A-Za-z0-9²]) [pP]s? (?:[ _-]?(?:values?|val))? [ ]? (?P<relation>[=<>≤≥]) [ ]?
    (?: (?P<value>\d?\.\d+|\d) (?: [ ]? (?: [×x*·][ ]?10[ ]?(?P<mark>\^|\*\*)? | (?P<e>[eE]) ) [ ]?
            \{? (?P<exponent>-[ ]?\d+) )?
      | 10[ ]?(?P<mark10>\^|\*\*)?[ ]? \{? (?P<exponent10>-[ ]?\d+) )
    (?![\d%])""",
    re.VERBOSE,
)
_PARTIAL_ETA = re.compile(r"[ηωε] ?_?\^? ?(?:2 ?_? ?[pP]|[pP] ?\^? ?2)(?![A-Za-z])")


def p_values(s: str) -> tuple[Counter[Any], Counter[Any]]:
    """The p-values in a text: those without a power of ten, and those with one.

    The first are counted as (relation, value), the second as (relation,
    value, readable). A power of ten is readable when the text says that the
    exponent is one: 10⁻⁴, 10^-4, 10**-4 or 1e-4. In "10-4" and "10 -4" the
    raised sign is lost, and a program reads 10, or 10 minus 4.
    """
    plain: Counter[Any] = Counter()
    powers: Counter[Any] = Counter()
    for m in _P_VALUE.finditer(_PARTIAL_ETA.sub("η2", norm(s))):  # "η2 p = .02" is no p-value
        exponent = m["exponent"] or m["exponent10"]
        value = float(m["value"] or 1) * 10 ** int((exponent or "0").replace(" ", ""))
        value = float(f"{value:.6g}")
        if value > 1:
            continue
        if exponent:
            powers[m["relation"], value, bool(m["mark"] or m["mark10"] or m["e"])] += 1
        else:
            plain[m["relation"], value] += 1
    return plain, powers


_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_STATISTIC = re.compile(
    r"(?<![A-Za-z])(t|F|r|z|Z|Q|H|χ ?2|χ|X ?2) ?"
    r"\( ?(\d+(?:\.\d+)?)(?: ?, ?(?:N ?= ?)?(\d+(?:[.,]\d+)?))? ?\) ?"
    rf"([=<>≤≥]) ?(-? ?{_NUMBER})"
)


def statistics(s: str) -> Counter[Any]:
    """Test statistics with their degrees of freedom in brackets: "t(23) = 2.45"."""
    out: Counter[Any] = Counter()
    for name, df1, df2, relation, value in _STATISTIC.findall(norm(s)):
        second = float(df2.replace(",", "")) if df2 else None
        name = "chi2" if name[0] in "χX" else name
        out[name, float(df1), second, relation, float(value.replace(" ", ""))] += 1
    return out


# norm() makes one sign of a minus and a dash; numbers() has to tell them apart.
_MINUS, _DASH = "\ue000", "\ue001"
_KEEP_SIGNS = str.maketrans({"−": _MINUS, "–": _DASH, "—": _DASH})
_SIGNED_NUMBER = re.compile(rf"(?<![\d.A-Za-z])([{_MINUS}{_DASH}-]?)( ?)({_NUMBER})")


def numbers(cell: str) -> list[float]:
    """The numbers in a table cell. After another number, a minus sign is still a minus ("16 −7.8"),
    but a dash, or a hyphen with a space after it, is a range ("2–7")."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", norm((cell or "").translate(_KEEP_SIGNS)))
    out = []
    for m in _SIGNED_NUMBER.finditer(s):
        sign, space, digits = m.groups()
        after_number = s[: m.start()].rstrip()[-1:].isdigit()
        minus = sign == _MINUS or (sign and (not after_number or (sign == "-" and not space)))
        out.append(-float(digits) if minus else float(digits))
    return out

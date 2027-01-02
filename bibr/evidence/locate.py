"""Deterministic quote locator for bibr exports.

Maps a quoted passage (for example, from an LLM verification finding) back to
its exact address in a bibr export: ``text_id`` / ``table_id`` / ``figure_id``
/ ``equation_id`` / ``section_id``, 0-based Unicode code-point ``start`` and
``end`` offsets into the exported plain string, and 1-based ``page``.

Design contract:

- **Zero fuzzy similarity acceptance.** A high edit-similarity threshold accepts
  one-digit numeric alterations (e.g. ``0.04`` vs ``0.05``). Every accepted match
  here requires exact character matching (after deterministic whitespace, quote,
  dash, NFKC, and LaTeX-wrapper normalization) or exact alphanumeric-sequence
  matching with an explicit ``found_punctuation_diff`` status.
- **Explicit sign/operator diff check.** When a quote only matches after
  stripping punctuation and symbols (``found_punctuation_diff``), we compare
  the ordered sequence of digits, decimal marks, signs, and mathematical
  operators between the quote and the matched source text so ``p < .05`` vs
  ``p > .05``, ``r = -0.82`` vs ``r = 0.82``, or ``1.23`` vs ``12.3`` always
  sets ``sign_or_operator_diff=True``.
- **All occurrences reported** (up to *max_matches*, with ``truncated=True``
  when more exist), never silently picking the first hit.
- **Peer-review text excluded by default** (``include_reviews=False``), so
  open peer reviews are never confused with the paper's own text.
- **Provenance on every result.** Because ``text_id`` values can shift across
  bibr versions, every :class:`LocateResult` records ``paper_id``,
  ``source_sha256``, and ``bibr_version``.
"""

from __future__ import annotations

import array
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal

from bibr.evidence._common import (
    Evidence,
    ExportProvenance,
    as_export_dict,
    export_provenance,
    positive_int,
    rows_of,
    script_runs,
    table_page_ranges,
)

__all__ = [
    "LOCATED_SCHEMA_VERSION",
    "LocateMatch",
    "LocatePieceResult",
    "LocateResult",
    "LocateStatus",
    "PaperLocator",
    "locate_findings",
    "locate_quote",
]

LOCATED_SCHEMA_VERSION = "bibr-located/1"

LocateStatus = Literal[
    "found",
    "found_punctuation_diff",
    "found_in_pieces",
    "partly_found",
    "not_found",
    "empty",
    "source_mismatch",
    "paper_not_found",
]

WhereKind = Literal[
    "text",
    "table",
    "heading",
    "equation",
    "figure",
    "bib",
    "metadata",
    "review",
]

# Private-use barrier placed between independent surfaces/entries in BOTH
# normalized streams so a quote can never falsely match across unrelated
# tables, captions, equations, footnotes, or sections.
_BARRIER = "\ue000"

# Fold equivalent glyphs in both the search index and the math signature.
# The two characters of "<=" both point back to the original "≦".
_PUNCT_FOLD = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "≤": "<=",
        "⩽": "<=",
        "≦": "<=",
        "≥": ">=",
        "⩾": ">=",
        "≧": ">=",
        "∼": "~",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
    }
)

_GREEK_LATEX: dict[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
}

_OP_LATEX: dict[str, str] = {
    "leqq": "≦",
    "leqslant": "≤",
    "leq": "≤",
    "le": "≤",
    "geqslant": "≥",
    "geqq": "≧",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "cdot": "·",
    "sim": "~",
    "ll": "≪",
    "gg": "≫",
    "lt": "<",
    "gt": ">",
    "rightarrow": "→",
    "to": "→",
}

_LATEX_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|mathbf|text|mathit|operatorname|boldsymbol|textbf|textit|textsc|"
    r"mathcal|mathbb|hat|bar|tilde|overline|underline)\s*\{([^{}]*)\}"
)
_LATEX_GREEK_RE = re.compile(
    r"\\(" + "|".join(sorted(_GREEK_LATEX, key=len, reverse=True)) + r")(?![A-Za-z])"
)
_LATEX_OP_RE = re.compile(
    r"\\(" + "|".join(sorted(_OP_LATEX, key=len, reverse=True)) + r")(?![A-Za-z])"
)
_LATEX_SPACE_RE = re.compile(
    r"\\(?:left|right|big|Big|bigg|Bigg|mid|quad|qquad|,|;|!|\s)(?![A-Za-z])"
)
_LATEX_DOTS_RE = re.compile(r"\\(?:ldots|cdots|dots)(?![A-Za-z])")
_LATEX_MISC_RE = re.compile(r"\\(?:ast|prime|circ)(?![A-Za-z])")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Piece splitters for multi-part/spliced quotes (ellipses, line breaks,
# quote-stitching, semicolons, slash separators, section prefixes).
_PIECE_SPLIT_RE = re.compile(
    r"\[\s*(?:\.{2,}|…)\s*\]"
    r"|\(\s*(?:\.{2,}|…)\s*\)"
    r"|\.{3,}|…"
    r"|\r?\n+"
    r"|[\"\u201c\u201d]\s*(?:and|;|/|\.|,|vs\.?|\()?\s*[\"\u201c\u201d]"
    r"|(?<=\s)['\u2018\u2019]|['\u2018\u2019](?=[\s;,.]|$)"
    r"|\s/\s|;"
    r"|\bvs\.?\s+"
    r"|\b(?:Abstract|Introduction|Methods?|Results?|Discussion|Versus|Conclusion|"
    r"Analysis|Measures|Limitations|Table\s+\d+|Figure\s+\d+|Fig\.\s*\d+)\s*[:(]",
    re.IGNORECASE,
)

# Characters that carry mathematical/statistical meaning when comparing
# a ``found_punctuation_diff`` quote against its matched source text.
_MATH_OP_CHARS = frozenset("+-<>=≠≈±∓≪≫~%^_×÷*/")


def _delatex(text: str) -> str:
    """Strip LaTeX formatting macros while keeping Greek letters and operators."""
    text = (
        text.replace("<sup>", "^").replace("<sub>", "_").replace("</sup>", "").replace("</sub>", "")
    )
    if "\\" not in text and "$" not in text and "{" not in text and "^" not in text:
        return text
    out = text
    for _ in range(3):
        updated = _LATEX_WRAPPER_RE.sub(r"\1", out)
        if updated == out:
            break
        out = updated
    out = _LATEX_GREEK_RE.sub(lambda m: _GREEK_LATEX[m.group(1)], out)
    out = _LATEX_OP_RE.sub(lambda m: _OP_LATEX[m.group(1)], out)
    out = _LATEX_DOTS_RE.sub("...", out)
    out = _LATEX_SPACE_RE.sub(" ", out)
    out = _LATEX_MISC_RE.sub(" ", out)
    out = out.replace(r"\%", "%").replace(r"\&", "&").replace(r"\$", "$").replace(r"\_", "_")
    return re.sub(r"[\$\{\}\\]", "", out)


_SCRIPT_DIGITS = {**dict.fromkeys("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "^"), **dict.fromkeys("₀₁₂₃₄₅₆₇₈₉₊₋", "_")}


def _script_marks(plain: str, formatted: str | None = None) -> dict[int, str]:
    """Mark script boundaries before Unicode compatibility folding erases them."""
    marks: dict[int, str] = {}
    offset = 0
    previous = ""
    for tag, run in script_runs(plain, formatted):
        marker = {"<sup>": "^", "<sub>": "_"}.get(tag, "")
        for char in run:
            script = marker or _SCRIPT_DIGITS.get(char, "")
            if script and script != previous:
                marks[offset] = script
            previous = script
            offset += 1
    return marks


def _marked(text: str, marks: dict[int, str], start: int = 0) -> str:
    if not marks:
        return text
    return "".join(marks.get(i, "") + ch for i, ch in enumerate(text, start))


def _norm_char(ch: str) -> str:
    return unicodedata.normalize("NFKC", ch).translate(_PUNCT_FOLD).casefold()


def _normalize_query_nosp(text: str) -> str:
    """Whitespace-stripped, NFKC/quote/dash-folded, casefolded query."""
    cleaned = text.strip().strip("\"'“”‘’").replace(_BARRIER, "")
    out: list[str] = []
    for ch in _marked(cleaned, _script_marks(cleaned)):
        folded = _norm_char(ch)
        for fc in folded:
            if not fc.isspace():
                out.append(fc)
    return "".join(out)


def _normalize_query_alnum(text: str) -> str:
    """Letters and digits only (NFKC + casefolded), zero fuzzy edits."""
    cleaned = text.replace(_BARRIER, "")
    out: list[str] = []
    for ch in cleaned:
        folded = _norm_char(ch)
        for fc in folded:
            if fc.isalnum():
                out.append(fc)
    return "".join(out)


def _math_signature(text: str) -> str:
    """Ordered sequence of digits, decimal/thousand marks, signs and operators.

    Two strings with the same alphanumeric characters (e.g. ``1.23`` vs ``12.3``,
    ``p < .05`` vs ``p > .05``, ``r = -0.82`` vs ``r = 0.82``) produce distinct
    signatures whenever any number boundary, sign, or comparator differs.
    """
    norm = unicodedata.normalize("NFKC", _delatex(text)).translate(_PUNCT_FOLD)
    norm = re.sub(r"(?<=\d)\s+(?=\d)", "/", norm)
    # Collapse spaces so ". 05" / "- 0.82" / "p < .05" compare consistently.
    compact = "".join(ch for ch in norm if not ch.isspace())
    out: list[str] = []
    n = len(compact)
    for i, ch in enumerate(compact):
        if ch.isdigit() or ch in _MATH_OP_CHARS:
            out.append(ch)
        elif ch == ".":
            prev_d = i > 0 and compact[i - 1].isdigit()
            next_d = i + 1 < n and compact[i + 1].isdigit()
            if prev_d or next_d:
                out.append(ch)
        elif ch == ",":
            prev_d = i > 0 and compact[i - 1].isdigit()
            next_d = i + 1 < n and compact[i + 1].isdigit()
            if prev_d and next_d:
                out.append(ch)
    return "".join(out)


@dataclass(frozen=True)
class LocateMatch:
    """One exact located span inside an export."""

    where: WhereKind
    text_id: int | None = None
    end_text_id: int | None = None
    review_text_id: int | None = None
    start: int | None = None
    end: int | None = None
    page: int | None = None
    end_page: int | None = None
    section_id: int | None = None
    table_id: int | None = None
    figure_id: int | None = None
    footnote_id: int | None = None
    bib_id: int | None = None
    equation_id: int | None = None
    field_name: str | None = None
    row_index: int | None = None
    matched_text: str = ""
    match_kind: Literal["exact", "punctuation_diff"] = "exact"
    sign_or_operator_diff: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "where": self.where,
            "text_id": self.text_id,
            "end_text_id": self.end_text_id,
            "review_text_id": self.review_text_id,
            "start": self.start,
            "end": self.end,
            "page": self.page,
            "end_page": self.end_page,
            "section_id": self.section_id,
            "table_id": self.table_id,
            "figure_id": self.figure_id,
            "footnote_id": self.footnote_id,
            "bib_id": self.bib_id,
            "equation_id": self.equation_id,
            "field_name": self.field_name,
            "row_index": self.row_index,
            "matched_text": self.matched_text,
            "match_kind": self.match_kind,
            "sign_or_operator_diff": self.sign_or_operator_diff,
        }


@dataclass(frozen=True)
class LocatePieceResult:
    """Location outcome for one fragment of a multi-part quote."""

    piece: str
    status: Literal["found", "found_punctuation_diff", "not_found"]
    matches: tuple[LocateMatch, ...] = ()
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "piece": self.piece,
            "status": self.status,
            "matches": [m.to_dict() for m in self.matches],
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class LocateResult(Evidence):
    """Outcome of locating one quote inside a bibr export."""

    quote: str
    status: LocateStatus
    matches: tuple[LocateMatch, ...] = ()
    pieces: tuple[LocatePieceResult, ...] = ()
    unmatched_pieces: tuple[str, ...] = ()
    sign_or_operator_diff: bool = False
    truncated: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            **self.provenance.to_dict(),
            "quote": self.quote,
            "status": self.status,
            "sign_or_operator_diff": self.sign_or_operator_diff,
            "matches": [m.to_dict() for m in self.matches],
            "pieces": [p.to_dict() for p in self.pieces],
            "unmatched_pieces": list(self.unmatched_pieces),
            "truncated": self.truncated,
        }
        if self.error is not None:
            data["error"] = self.error
        return data


@dataclass(frozen=True)
class _IndexedEntry:
    where: WhereKind
    text: str
    text_id: int | None = None
    review_text_id: int | None = None
    page: int | None = None
    end_page: int | None = None
    section_id: int | None = None
    table_id: int | None = None
    figure_id: int | None = None
    footnote_id: int | None = None
    bib_id: int | None = None
    equation_id: int | None = None
    field_name: str | None = None
    row_index: int | None = None
    formatted: str | None = None
    # True when this entry may be matched contiguously with the next entry
    # (e.g. adjacent body/abstract sentences in reading order).
    contiguous_next: bool = False
    # False when ``text`` is a derived string (e.g. de-LaTeXed equation) rather
    # than verbatim export text, so ``start``/``end`` are emitted as None.
    verbatim_offsets: bool = True


# A quote ending at the coefficient of "1.5 × 10⁻⁵" changes the value, even
# when its comparator is an equivalent spelling of the printed one.
_NUMBER_SUFFIX = re.compile(
    r"\s*(?:[%^⁻⁺]|[eE]\s*(?:[+−-]\s*)?\d|[×xX·⋅*]\s*10\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹^⁺⁻+−-])"
)
_FLAT_EXPONENT = re.compile(r"\s*[+−-]\s*\d")


def _breaks_number_boundary(first_text: str, start_c: int, last_text: str, end_excl: int) -> bool:
    """Reject matches that slice through the middle of a numeric literal.

    Prevents ``N = 10`` from matching inside ``N = 100`` or ``p = 0.05`` from
    matching inside ``p = 0.052`` or ``2.5`` from matching inside ``12.5``.
    """
    if start_c and first_text[start_c] == "." and first_text[start_c - 1].isdigit():
        return True
    if start_c > 0 and start_c < len(first_text) and first_text[start_c].isdigit():
        prev = first_text[start_c - 1]
        if prev.isdigit():
            return True
        if prev == "." or (prev == "," and start_c >= 2 and first_text[start_c - 2].isdigit()):
            return True
    if end_excl > 0 and end_excl < len(last_text) and last_text[end_excl - 1].isdigit():
        nxt = last_text[end_excl]
        if nxt.isdigit():
            return True
        if _NUMBER_SUFFIX.match(last_text, end_excl):
            return True
        if last_text.endswith("10", 0, end_excl) and _FLAT_EXPONENT.match(last_text, end_excl):
            return True
        if nxt in ".," and end_excl + 1 < len(last_text) and last_text[end_excl + 1].isdigit():
            return True
    return False


def _has_detached_sign(first_text: str, start_c: int) -> bool:
    """True when a numeric match starts immediately after an unquoted sign."""
    if start_c <= 0 or start_c >= len(first_text):
        return False
    ch = first_text[start_c]
    starts_num = ch.isdigit() or (
        ch == "." and start_c + 1 < len(first_text) and first_text[start_c + 1].isdigit()
    )
    if not starts_num:
        return False
    prefix = first_text[:start_c].rstrip()
    if prefix.endswith(("<=", ">=")):
        return True
    if not prefix or _norm_char(prefix[-1]) not in ("-", "+", "±", "∓", "~", "<=", ">="):
        return False
    return len(prefix) == 1 or not prefix[-2].isdigit()


class _StreamIndex:
    """Dual normalized index (strict ``nosp`` + ``alnum``) with exact origin maps."""

    def __init__(self, entries: list[_IndexedEntry]) -> None:
        self._entries = entries
        self._marks = [_script_marks(entry.text, entry.formatted) for entry in entries]
        nosp_chars: list[str] = []
        nosp_entry = array.array("i")
        nosp_char = array.array("i")

        alnum_chars: list[str] = []
        alnum_entry = array.array("i")
        alnum_char = array.array("i")

        for idx, entry in enumerate(entries):
            raw = entry.text
            for c_idx, ch in enumerate(raw):
                if ch == _BARRIER:
                    continue
                folded = self._marks[idx].get(c_idx, "") + _norm_char(ch)
                for fc in folded:
                    if not fc.isspace():
                        nosp_chars.append(fc)
                        nosp_entry.append(idx)
                        nosp_char.append(c_idx)
                    if fc.isalnum():
                        alnum_chars.append(fc)
                        alnum_entry.append(idx)
                        alnum_char.append(c_idx)
            if not entry.contiguous_next:
                nosp_chars.append(_BARRIER)
                nosp_entry.append(-1)
                nosp_char.append(-1)
                alnum_chars.append(_BARRIER)
                alnum_entry.append(-1)
                alnum_char.append(-1)

        self._nosp = "".join(nosp_chars)
        self._nosp_entry = nosp_entry
        self._nosp_char = nosp_char

        self._alnum = "".join(alnum_chars)
        self._alnum_entry = alnum_entry
        self._alnum_char = alnum_char

    def _slice_match(
        self,
        start_e: int,
        start_c: int,
        end_e: int,
        end_c_incl: int,
        *,
        match_kind: Literal["exact", "punctuation_diff"],
        query_for_sig: str,
    ) -> LocateMatch:
        first = self._entries[start_e]
        last = self._entries[end_e]
        end_excl = end_c_incl + 1

        parts = []
        marked = []
        for i in range(start_e, end_e + 1):
            lo = start_c if i == start_e else 0
            hi = end_excl if i == end_e else None
            part = self._entries[i].text[lo:hi]
            parts.append(part)
            marked.append(_marked(part, self._marks[i], lo))
        matched_text = " ".join(parts)

        sign_diff = _has_detached_sign(first.text, start_c)
        if match_kind == "punctuation_diff" or any(c.isdigit() for c in matched_text):
            query = _marked(query_for_sig, _script_marks(query_for_sig))
            sign_diff |= _math_signature(query) != _math_signature(" ".join(marked))
        if sign_diff:
            match_kind = "punctuation_diff"

        offsets_ok = first.verbatim_offsets and last.verbatim_offsets
        return LocateMatch(
            where=first.where,
            text_id=first.text_id,
            end_text_id=last.text_id,
            review_text_id=first.review_text_id,
            start=start_c if offsets_ok else None,
            end=end_excl if offsets_ok else None,
            page=first.page,
            end_page=last.end_page or last.page,
            section_id=first.section_id,
            table_id=first.table_id,
            figure_id=first.figure_id,
            footnote_id=first.footnote_id,
            bib_id=first.bib_id,
            equation_id=first.equation_id,
            field_name=first.field_name,
            row_index=first.row_index,
            matched_text=matched_text,
            match_kind=match_kind,
            sign_or_operator_diff=sign_diff,
        )

    def find(
        self, needle: str, *, limit: int, query_for_sig: str, alnum: bool = False
    ) -> tuple[list[LocateMatch], list[LocateMatch], bool]:
        """Return the best tier, retaining sign differences only as fallback hits."""
        if alnum:
            haystack, entry_map, char_map = self._alnum, self._alnum_entry, self._alnum_char
        else:
            haystack, entry_map, char_map = self._nosp, self._nosp_entry, self._nosp_char
        exact: list[LocateMatch] = []
        differences: list[LocateMatch] = []
        pos = haystack.find(needle) if needle else -1
        while pos != -1:
            end = pos + len(needle) - 1
            se, ee = entry_map[pos], entry_map[end]
            start_c, end_c = char_map[pos], char_map[end]
            pos = haystack.find(needle, pos + 1)
            first, last = self._entries[se].text, self._entries[ee].text
            if _breaks_number_boundary(first, start_c, last, end_c + 1):
                continue
            if last[end_c].isdigit() and end_c + 1 in self._marks[ee]:
                continue
            hit = self._slice_match(
                se,
                start_c,
                ee,
                end_c,
                match_kind="punctuation_diff" if alnum else "exact",
                query_for_sig=query_for_sig,
            )
            if hit.match_kind == "exact":
                exact.append(hit)
                if len(exact) > limit:
                    break
            elif len(differences) <= limit:
                differences.append(hit)
                if alnum and len(differences) > limit:
                    break
        return exact[:limit], differences[:limit], len(exact or differences) > limit


def _bib_fallback_text(row: Mapping[str, Any]) -> str:
    parts = [
        row.get("authors"),
        str(row["year"]) if row.get("year") is not None else None,
        row.get("title"),
        row.get("container"),
        row.get("volume"),
        row.get("first_page"),
        row.get("doi"),
    ]
    return " ".join(str(p).strip() for p in parts if p not in (None, ""))


def _build_entries(
    data: Mapping[str, Any], *, include_reviews: bool = False
) -> list[_IndexedEntry]:
    """Flatten every searchable surface of a bibr export into indexed entries."""
    # Reverse lookup from text_id to linked float / footnote / bib objects so
    # hits inside caption, footnote, or reference text rows carry their IDs.
    section_by_caption: dict[int, int | None] = {}
    table_by_text: dict[int, int] = {}
    for tbl in rows_of(data, "table"):
        tid = positive_int(tbl.get("text_id"))
        obj_id = positive_int(tbl.get("table_id"))
        if tid is not None and obj_id is not None:
            table_by_text.setdefault(tid, obj_id)
            section_by_caption[tid] = positive_int(tbl.get("section_id"))

    figure_by_text: dict[int, int] = {}
    for fig in rows_of(data, "figure"):
        tid = positive_int(fig.get("text_id"))
        obj_id = positive_int(fig.get("figure_id"))
        if tid is not None and obj_id is not None:
            figure_by_text.setdefault(tid, obj_id)
            section_by_caption[tid] = positive_int(fig.get("section_id"))

    footnote_by_text: dict[int, int] = {}
    for fn in rows_of(data, "footnote"):
        tid = positive_int(fn.get("text_id"))
        obj_id = positive_int(fn.get("footnote_id"))
        if tid is not None and obj_id is not None:
            footnote_by_text.setdefault(tid, obj_id)

    bib_by_text: dict[int, int] = {}
    for ref in rows_of(data, "bib"):
        tid = positive_int(ref.get("text_id"))
        obj_id = positive_int(ref.get("bib_id"))
        if tid is not None and obj_id is not None:
            bib_by_text.setdefault(tid, obj_id)

    entries: list[_IndexedEntry] = []
    has_abstract_text = False

    # 1. text[] rows: narrative body/abstract rows bridge contiguously across
    # sentence boundaries; captions, footnotes, and references stay isolated.
    text_rows = rows_of(data, "text")
    raw_text_items: list[tuple[Mapping[str, Any], str, str]] = []
    for row in text_rows:
        txt = row.get("text")
        if not isinstance(txt, str) or not txt:
            continue
        kind = str(row.get("kind") or "body")
        if kind == "abstract":
            has_abstract_text = True
        raw_text_items.append((row, txt, kind))

    narrative_kinds = frozenset({"body", "abstract"})
    for idx, (row, txt, kind) in enumerate(raw_text_items):
        tid = positive_int(row.get("text_id"))
        next_same_stream = (
            kind in narrative_kinds
            and idx + 1 < len(raw_text_items)
            and raw_text_items[idx + 1][2] == kind
            and raw_text_items[idx + 1][0].get("section_id") == row.get("section_id")
        )
        entries.append(
            _IndexedEntry(
                where="text",
                text=txt,
                formatted=row.get("formatted"),
                text_id=tid,
                page=positive_int(row.get("page_number")),
                section_id=positive_int(row.get("section_id"))
                or (section_by_caption.get(tid) if tid is not None else None),
                table_id=table_by_text.get(tid) if tid is not None else None,
                figure_id=figure_by_text.get(tid) if tid is not None else None,
                footnote_id=footnote_by_text.get(tid) if tid is not None else None,
                bib_id=bib_by_text.get(tid) if tid is not None else None,
                contiguous_next=next_same_stream,
            )
        )

    # 2. Metadata title (and abstract only if no abstract text rows exist).
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        title = metadata.get("title")
        if isinstance(title, str) and title.strip():
            entries.append(
                _IndexedEntry(
                    where="metadata",
                    text=title,
                    formatted=metadata.get("title_formatted"),
                    field_name="title",
                )
            )
        abstract = metadata.get("abstract")
        if not has_abstract_text and isinstance(abstract, str) and abstract.strip():
            entries.append(_IndexedEntry(where="metadata", text=abstract, field_name="abstract"))

    # 3. Section headings.
    for sec in rows_of(data, "section"):
        header = sec.get("header")
        if not isinstance(header, str) or not header.strip():
            continue
        sid = positive_int(sec.get("section_id"))
        entries.append(
            _IndexedEntry(
                where="heading",
                text=header,
                section_id=sid,
                field_name="header",
            )
        )

    # 4. Table cells (and unlinked captions).
    table_pages = table_page_ranges(data)
    for tbl in rows_of(data, "table"):
        tbl_id = positive_int(tbl.get("table_id"))
        page = positive_int(tbl.get("page_number"))
        first_page, last_page = table_pages.get(tbl_id or 0, (page, page))
        sid = positive_int(tbl.get("section_id"))
        # Each row has its own offsets in the original cells joined by " | ".
        grid = tbl.get("contents")
        if isinstance(grid, list) and grid:
            for row_index, cells in enumerate(grid):
                if isinstance(cells, list) and cells:
                    entries.append(
                        _IndexedEntry(
                            where="table",
                            text=" | ".join(str(cell) for cell in cells),
                            table_id=tbl_id,
                            page=first_page,
                            end_page=last_page,
                            section_id=sid,
                            field_name="contents",
                            row_index=row_index,
                        )
                    )
        elif isinstance(tbl.get("html"), str):
            entries.append(
                _IndexedEntry(
                    where="table",
                    text=" ".join(_HTML_TAG_RE.sub(" ", tbl["html"]).split()),
                    table_id=tbl_id,
                    page=first_page,
                    end_page=last_page,
                    section_id=sid,
                    field_name="html",
                    verbatim_offsets=False,
                )
            )
        if positive_int(tbl.get("text_id")) is None:
            caption = tbl.get("caption")
            if isinstance(caption, str) and caption.strip():
                entries.append(
                    _IndexedEntry(
                        where="table",
                        text=caption,
                        table_id=tbl_id,
                        page=page,
                        section_id=sid,
                        field_name="caption",
                    )
                )

    # 5. Unlinked figure captions.
    for fig in rows_of(data, "figure"):
        if positive_int(fig.get("text_id")) is not None:
            continue
        caption = fig.get("caption")
        if isinstance(caption, str) and caption.strip():
            entries.append(
                _IndexedEntry(
                    where="figure",
                    text=caption,
                    figure_id=positive_int(fig.get("figure_id")),
                    page=positive_int(fig.get("page_number")),
                    section_id=positive_int(fig.get("section_id")),
                    field_name="caption",
                )
            )

    # 6. Display equations (verbatim LaTeX first; de-LaTeXed companion without
    # offsets when LaTeX wrappers are present so plain-text quotes also match).
    for eq in rows_of(data, "equation"):
        latex = eq.get("latex")
        if isinstance(latex, str) and latex.strip():
            eq_id = positive_int(eq.get("equation_id"))
            tid = positive_int(eq.get("text_id"))
            page = positive_int(eq.get("page_number"))
            sid = positive_int(eq.get("section_id"))
            entries.append(
                _IndexedEntry(
                    where="equation",
                    text=latex,
                    field_name="latex",
                    equation_id=eq_id,
                    text_id=tid,
                    page=page,
                    section_id=sid,
                    verbatim_offsets=True,
                )
            )
            plain_eq = _delatex(latex)
            if plain_eq != latex and plain_eq.strip():
                entries.append(
                    _IndexedEntry(
                        where="equation",
                        text=plain_eq,
                        field_name="latex",
                        equation_id=eq_id,
                        text_id=tid,
                        page=page,
                        section_id=sid,
                        verbatim_offsets=False,
                    )
                )

    # 7. Unlinked bibliography entries.
    for ref in rows_of(data, "bib"):
        if positive_int(ref.get("text_id")) is not None:
            continue
        fallback = _bib_fallback_text(ref)
        if fallback:
            entries.append(
                _IndexedEntry(
                    where="bib",
                    text=fallback,
                    verbatim_offsets=False,
                    bib_id=positive_int(ref.get("bib_id")),
                )
            )

    # 8. Peer-review text (opt-in only; excluded by default).
    if include_reviews:
        for rrow in rows_of(data, "review_text"):
            rtxt = rrow.get("text")
            if isinstance(rtxt, str) and rtxt.strip():
                entries.append(
                    _IndexedEntry(
                        where="review",
                        text=rtxt,
                        review_text_id=positive_int(rrow.get("review_text_id")),
                    )
                )

    return entries


def _split_pieces(quote: str, *, min_piece_alnum: int) -> list[str]:
    """Split a spliced/multi-part quote into non-trivial pieces."""
    # Separate hits for cells in different rows cannot support a quoted row.
    if "|" in quote:
        return []
    raw_pieces = [p.strip().strip("\"'“”‘’") for p in _PIECE_SPLIT_RE.split(quote)]
    pieces = [p for p in raw_pieces if _normalize_query_alnum(p)]
    # A short missing fragment (such as a changed number) still counts as
    # missing. Use the threshold only to decide whether to try splitting.
    if not any(len(_normalize_query_alnum(p)) >= min_piece_alnum for p in pieces):
        return []
    # Avoid returning the exact unsplit quote as a single "piece".
    if len(pieces) == 1 and _normalize_query_alnum(pieces[0]) == _normalize_query_alnum(quote):
        return []
    return pieces


def _dedupe_equation_hits(hits: list[LocateMatch]) -> list[LocateMatch]:
    """Drop derived (offset-less) equation hits when a verbatim hit for the same equation exists."""
    verbatim_eq_ids = {
        h.equation_id
        for h in hits
        if h.where == "equation" and h.equation_id is not None and h.start is not None
    }
    if not verbatim_eq_ids:
        return hits
    return [
        h
        for h in hits
        if not (h.where == "equation" and h.equation_id in verbatim_eq_ids and h.start is None)
    ]


class PaperLocator:
    """Pre-indexed quote locator for one bibr export.

    Build once per paper and call :meth:`locate` for every finding on that
    paper.
    """

    def __init__(self, paper: Any, *, include_reviews: bool = False) -> None:
        data = as_export_dict(paper)
        self.provenance: ExportProvenance = export_provenance(data)
        self._index = _StreamIndex(_build_entries(data, include_reviews=include_reviews))

    def _locate_unit(
        self,
        text: str,
        *,
        max_matches: int,
        min_alnum_fallback: int,
    ) -> tuple[Literal["found", "found_punctuation_diff", "not_found"], list[LocateMatch], bool]:
        # Try verbatim normalized first, then de-LaTeXed if LaTeX markup was present.
        candidates = [text]
        # A row copied from the Markdown view includes two border pipes.
        row = text.strip()
        if row.startswith("| ") and row.endswith(" |") and row.count("|") >= 3:
            candidates.append(row[1:-1].strip().replace(r"\|", "|"))
        delatexed = _delatex(text)
        if delatexed != text:
            candidates.append(delatexed)

        fallback_sign_hits: list[LocateMatch] = []
        fallback_sign_trunc = False
        for cand in candidates:
            nosp = _normalize_query_nosp(cand)
            if len(nosp) >= 3:
                hits, sign_hits, truncated = self._index.find(
                    nosp, limit=max_matches, query_for_sig=cand
                )
                hits = _dedupe_equation_hits(hits)
                if hits:
                    return "found", hits, truncated
                if sign_hits and not fallback_sign_hits:
                    fallback_sign_hits = _dedupe_equation_hits(sign_hits)
                    fallback_sign_trunc = truncated

        if fallback_sign_hits:
            return "found_punctuation_diff", fallback_sign_hits, fallback_sign_trunc

        for cand in candidates:
            alnum = _normalize_query_alnum(cand)
            if len(alnum) >= min_alnum_fallback:
                _, hits, truncated = self._index.find(
                    alnum, limit=max_matches, query_for_sig=cand, alnum=True
                )
                hits = _dedupe_equation_hits(hits)
                if hits:
                    return "found_punctuation_diff", hits, truncated

        return "not_found", [], False

    def locate(
        self,
        quote: str,
        *,
        max_matches: int = 20,
        min_piece_alnum: int = 12,
        min_alnum_fallback: int = 3,
    ) -> LocateResult:
        """Locate *quote* deterministically inside this paper export."""
        if max_matches < 1:
            raise ValueError("max_matches must be positive")
        if not isinstance(quote, str) or not quote.strip():
            return LocateResult(
                provenance=self.provenance,
                quote=quote if isinstance(quote, str) else "",
                status="empty",
            )

        status, hits, truncated = self._locate_unit(
            quote, max_matches=max_matches, min_alnum_fallback=min_alnum_fallback
        )
        if hits:
            return LocateResult(
                provenance=self.provenance,
                quote=quote,
                status=status,
                matches=tuple(hits),
                sign_or_operator_diff=any(m.sign_or_operator_diff for m in hits),
                truncated=truncated,
            )

        # Whole quote missed — try deterministic splitting (ellipses, line breaks,
        # stitched quotations, section-label prefixes).
        pieces = _split_pieces(_delatex(quote), min_piece_alnum=min_piece_alnum)
        if not pieces:
            return LocateResult(
                provenance=self.provenance,
                quote=quote,
                status="not_found",
            )

        piece_results: list[LocatePieceResult] = []
        unmatched: list[str] = []
        any_sign_diff = False
        any_truncated = False
        matched_count = 0
        for piece in pieces:
            p_status, p_hits, p_trunc = self._locate_unit(
                piece, max_matches=max_matches, min_alnum_fallback=min_alnum_fallback
            )
            if p_hits:
                matched_count += 1
                any_sign_diff = any_sign_diff or any(m.sign_or_operator_diff for m in p_hits)
                any_truncated = any_truncated or p_trunc
            else:
                unmatched.append(piece)
            piece_results.append(
                LocatePieceResult(
                    piece=piece,
                    status=p_status,
                    matches=tuple(p_hits),
                    truncated=p_trunc,
                )
            )

        if matched_count == len(pieces):
            final_status: LocateStatus = "found_in_pieces"
        elif matched_count > 0:
            final_status = "partly_found"
        else:
            final_status = "not_found"

        return LocateResult(
            provenance=self.provenance,
            quote=quote,
            status=final_status,
            pieces=tuple(piece_results),
            unmatched_pieces=tuple(unmatched),
            sign_or_operator_diff=any_sign_diff,
            truncated=any_truncated,
        )


def locate_quote(
    paper: Any,
    quote: str,
    *,
    include_reviews: bool = False,
    max_matches: int = 20,
    min_piece_alnum: int = 12,
) -> LocateResult:
    """Locate *quote* in a single bibr export (dict, :class:`Result`, or :class:`PaperExport`)."""
    return PaperLocator(paper, include_reviews=include_reviews).locate(
        quote, max_matches=max_matches, min_piece_alnum=min_piece_alnum
    )


@dataclass(frozen=True)
class LocateBatchSummary:
    """Counts produced by :func:`locate_findings`."""

    total: int
    by_status: dict[str, int] = field(default_factory=dict)
    sign_or_operator_diffs: int = 0
    papers_used: int = 0


def locate_findings(
    papers: Mapping[str, Any],
    findings: Iterable[Mapping[str, Any]],
    *,
    quote_field: str = "quote",
    paper_id_field: str = "paper_id",
    sha256_field: str = "source_sha256",
    include_reviews: bool = False,
    max_matches: int = 20,
) -> Iterator[dict[str, Any]]:
    """Stream located JSON-serializable records for *findings* against *papers*.

    *papers* maps ``paper_id`` to a bibr export (dict, ``Result``, or
    ``PaperExport``). When *papers* contains exactly one paper, a finding row
    that omits *paper_id_field* automatically targets that paper.

    If a supplied source hash, producer name, version or build SHA is missing
    or differs in the export, a source_mismatch record is emitted
    instead of silently locating against a different file revision.
    """
    locators: dict[str, PaperLocator] = {}
    sha_to_pid: dict[str, str | None] = {}
    for paper_key, paper in papers.items():
        prov = export_provenance(as_export_dict(paper))
        if prov.paper_id is not None and prov.paper_id != paper_key:
            raise ValueError("papers must be keyed by their exported paper_id")
        if prov.source_sha256:
            # One file may have several exports. Require a paper ID to choose.
            sha = prov.source_sha256
            sha_to_pid[sha] = None if sha in sha_to_pid else paper_key

    single_pid = next(iter(papers)) if len(papers) == 1 else None

    for idx, finding in enumerate(findings):
        if not isinstance(finding, Mapping):
            raise ValueError(f"finding at index {idx} must be a JSON object")

        raw_quote = finding.get(quote_field)
        quote = raw_quote if isinstance(raw_quote, str) else ""

        raw_pid = finding.get(paper_id_field)
        if raw_pid is not None and (not isinstance(raw_pid, str) or not raw_pid.strip()):
            raise ValueError(f"finding at index {idx} has an invalid paper ID")
        pid: str | None = raw_pid
        raw_sha = finding.get(sha256_field)
        if raw_sha is not None and (not isinstance(raw_sha, str) or not raw_sha.strip()):
            raise ValueError(f"finding at index {idx} has an invalid source hash")
        expected_sha = raw_sha.strip().lower() if raw_sha is not None else None

        if pid is None and expected_sha is not None:
            pid = sha_to_pid.get(expected_sha)
        if pid is None:
            pid = single_pid

        if pid is None or pid not in papers:
            result = LocateResult(
                provenance=ExportProvenance(paper_id=pid, source_sha256=expected_sha),
                quote=quote,
                status="paper_not_found",
                error="Cannot select one export. Provide a matching paper_id.",
            )
        else:
            locator = locators.get(pid)
            if locator is None:
                locator = PaperLocator(papers[pid], include_reviews=include_reviews)
                locators[pid] = locator
            prov = locator.provenance
            expected = {
                "source_sha256": expected_sha,
                "bibr_version": finding.get("bibr_version"),
                "build_sha": finding.get("build_sha"),
                "producer_name": finding.get("producer_name"),
                "producer_version": finding.get("producer_version"),
            }
            actual = prov.to_dict()
            conflicts = [k for k, v in expected.items() if v is not None and v != actual[k]]
            if conflicts:
                result = LocateResult(
                    provenance=prov,
                    quote=quote,
                    status="source_mismatch",
                    error=f"Export identity missing or different for {', '.join(conflicts)}",
                )
            else:
                result = locator.locate(quote, max_matches=max_matches)

        record = {
            "schema_version": LOCATED_SCHEMA_VERSION,
            "finding_index": idx,
            **result.to_dict(),
            "finding": dict(finding),
        }
        yield record


def write_located_findings(
    papers: Mapping[str, Any],
    findings: Iterable[Mapping[str, Any]],
    out: str | Path | IO[str],
    *,
    quote_field: str = "quote",
    paper_id_field: str = "paper_id",
    sha256_field: str = "source_sha256",
    include_reviews: bool = False,
    max_matches: int = 20,
) -> LocateBatchSummary:
    """Write located findings as JSONL to *out* and return counts."""
    counts: dict[str, int] = {}
    sign_diffs = 0
    used_papers: set[str] = set()
    total = 0

    def _write_stream(fh: IO[str]) -> None:
        nonlocal sign_diffs, total
        for rec in locate_findings(
            papers,
            findings,
            quote_field=quote_field,
            paper_id_field=paper_id_field,
            sha256_field=sha256_field,
            include_reviews=include_reviews,
            max_matches=max_matches,
        ):
            total += 1
            st = str(rec["status"])
            counts[st] = counts.get(st, 0) + 1
            if rec.get("sign_or_operator_diff"):
                sign_diffs += 1
            if rec.get("paper_id") and st not in ("paper_not_found", "source_mismatch"):
                used_papers.add(str(rec["paper_id"]))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if isinstance(out, (str, Path)):
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            _write_stream(fh)
    else:
        _write_stream(out)

    return LocateBatchSummary(
        total=total,
        by_status=counts,
        sign_or_operator_diffs=sign_diffs,
        papers_used=len(used_papers),
    )

"""CSV files for Excel, LibreOffice and other spreadsheet programs.

The statistics of papers go into one file, a row for each with its sentence
(:func:`write_statistics`, ``bibr statistics``).
"""

from __future__ import annotations

import csv
import os
import re
import secrets
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

#: The columns of :func:`statistics_rows`. The sentence comes last, where it has room.
STATISTICS_COLUMNS = (
    "paper_id",
    "file",
    "doi",
    "page",
    "section",
    "place",
    "group",
    "statistic",
    "df",
    "comparator",
    "value",
    "printed",
    "sentence",
)

#: Excel reads a CSV file as UTF-8 only when the file starts with this mark.
UTF8_MARK = "\ufeff"

# A spreadsheet runs a cell starting with "=", "@", fullwidth "＝"/"＠", or a sign
# ("+", "-", "＋", "－") before anything other than a plain signed number or conventional
# table annotation ("-0.12*", "-.25 (0.05)", "-1.2 [-2.0, -0.4]", "--").
_DIRECT_FORMULA_RE = re.compile(r"\s*[=@\uff1d\uff20].", re.DOTALL)
_SIGNED_STARTERS = frozenset("+-＋－")
_SAFE_UNSIGNED_NUM = r"(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+\-]?\d+)?%?"
_SAFE_SIGNED_NUM = rf"[+\-‐‑−–]?\s*{_SAFE_UNSIGNED_NUM}"
# Bounded quantifiers and a single annotation group keep matching strictly O(n).
_SAFE_SIGNED_CELL_RE = re.compile(
    rf"^[+\-]\s{{0,4}}{_SAFE_UNSIGNED_NUM}"
    # One star before a bracket stays disarmed: "-0.12*(0.03)" is a product to a spreadsheet.
    r"(?:\*{2,4}|[†‡§]{1,4})?"
    r"(?:"
    rf"\s{{0,4}}±\s{{0,4}}{_SAFE_UNSIGNED_NUM}"
    rf"|\s{{0,4}}\(\s{{0,4}}{_SAFE_SIGNED_NUM}(?:\s{{0,4}}(?:,|;|to|–|−)\s{{0,4}}{_SAFE_SIGNED_NUM})?\s{{0,4}}\)"
    rf"|\s{{0,4}}\[\s{{0,4}}{_SAFE_SIGNED_NUM}(?:\s{{0,4}}(?:,|;|to|–|−)\s{{0,4}}{_SAFE_SIGNED_NUM})?\s{{0,4}}\]"
    r")?"
    r"[*†‡§]{0,4}$"
)
#: A longer cell that starts with a sign is prose, not a plain number with notes.
_MAX_SIGNED_CELL_LEN = 200

# Explicit p-value names: p, P, P., ps, Ps (not uppercase PS), p's, p-value(s),
# P value(s), p_val(s), and R summary-table Pr(>|t|) / Pr(>F) headers.
_P_EXPLICIT_RE = re.compile(
    r"(?:[pP](?:\.|['’]s|[\s._\-‐‑–]*val(?:ue)?s?)?|[pP]s|Pr\s*\(\s*>[^)]+\))",
    re.ASCII,
)
# All-uppercase p-value abbreviations accepted when stripped of separators (_/-).
_ALL_CAPS_P_NAMES = frozenset(
    {
        "PFDR",
        "PFWE",
        "PFWER",
        "PBH",
        "PBY",
        "PHOLM",
        "PBONF",
        "PBONFERRONI",
        "PADJ",
        "PADJUSTED",
        "PCORR",
        "PCORRECTED",
        "PUNC",
        "PUNCORR",
        "PUNCORRECTED",
        "PCLOSE",
        "PHWE",
        "PPERM",
        "PPERMUTATION",
        "PPERMUTED",
        "PMETA",
        "PTREND",
        "PFORTREND",
        "PINT",
        "PINTERACTION",
        "PFORINTERACTION",
        "PHET",
        "PHETEROGENEITY",
        "PFORHETEROGENEITY",
        "PDIFF",
        "PDIFFERENCE",
        "PFORDIFFERENCE",
        "PFORNONLINEARITY",
        "PNOMINAL",
        "PCOMBINED",
        "PPOOLED",
        "POVERALL",
        "PVAL",
        "PVALS",
        "PVALUE",
        "PVALUES",
        "PEXACT",
    }
)
_ALL_CAPS_P_SHAPE_RE = re.compile(r"P[A-Z0-9@/._\-]+")
# Non-p-value measures starting with p/P (chemicals, proteins, indices, correlations, etc.).
_NO_P_NAME_RE = re.compile(
    r"(?:p(?:H|K[a-z]?|O2|CO2|[IE]C50|D2|A2|QCT|ERK|53)\b"
    r"|p-tau\b"
    r"|P(?:r|c|st|rec|oisson)\b"
    r"|P-gp\b|p-hat\b|p[′'](?!s\b)"
    r"|p[ηω]|(?i:pi|phi|psi|pd)\b"
    r"|(?i:pearson|pseudo|posterior|partial|power|precision|predict|proportion|probab|percent|preval))"
)
_LEADING_MINUS_RE = re.compile(r"^\s*[-‐‑−–]")

# Superscript digits/signs mapped to ASCII for numeric normalization in the value column.
_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_MAX_NUMERIC_TOKEN_LEN = 64
_PLAIN_NUM_CORE = r"(?:[1-9]\d{0,2}(?:,\d{3})+|\d+(?:[.,·⋅∙]\d+)?|[.,·⋅∙]\d+)"
_PLAIN_NUMBER_RE = re.compile(rf"^\s*(?P<sign>[+\-‐‑−–])?\s*(?P<num>{_PLAIN_NUM_CORE})\s*$")
_SUP_EXP_CORE = r"(?:[⁺⁻+\-‐‑−–]?[⁰¹²³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹0-9]*|[⁺⁻][0-9⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
_SCI_POW10_RE = re.compile(
    r"^\s*(?P<sign>[+\-‐‑−–])?\s*"
    rf"(?:(?P<coeff>{_PLAIN_NUM_CORE})\s*(?:[×xX*·⋅∙]|\\times|\\cdot)\s*)?"
    r"10(?:\s*(?:\^|\*\*)\s*(?:\{\s*(?P<exp_b>[+\-‐‑−–]?\s*\d+)\s*\}|\(\s*(?P<exp_p>[+\-‐‑−–]?\s*\d+)\s*\)|(?P<exp_c>[+\-‐‑−–]?\s*\d+))"
    rf"|(?P<exp_sup>{_SUP_EXP_CORE})"
    r"|(?P<exp_flat_gap>\s*)(?P<exp_flat>[+\-‐‑−–]\s*\d+))\s*$"
)
_SCI_E_RE = re.compile(
    rf"^\s*(?P<sign>[+\-‐‑−–])?\s*(?P<coeff>{_PLAIN_NUM_CORE})\s*[eE]\s*"
    r"(?P<exp_sign>[+\-‐‑−–])?\s*(?P<exp>\d+)\s*$"
)
# Complete numeric token inside a longer rhs string (e.g. "3.2 × 10^-5 (adjusted)", "20e-1 (ns)").
_EMBEDDED_NUM_RE = re.compile(
    rf"(?:{_PLAIN_NUM_CORE}\s*(?:[×xX*·⋅∙]|\\times|\\cdot)\s*)?"
    r"10(?:\s*(?:\^|\*\*)\s*(?:\{\s*[+\-‐‑−–]?\s*\d+\s*\}|\(\s*[+\-‐‑−–]?\s*\d+\s*\)|[+\-‐‑−–]?\s*\d+)"
    rf"|{_SUP_EXP_CORE}"
    r"|[+\-‐‑−–]\d+)"
    rf"|{_PLAIN_NUM_CORE}\s*[eE]\s*[+\-‐‑−–]?\s*\d+"
    rf"|{_PLAIN_NUM_CORE}"
)
_THOUSANDS_MULTI_RE = re.compile(r"^[1-9]\d{0,2}(?:,\d{3}){2,}$")
_THOUSANDS_SINGLE_RE = re.compile(r"^[1-9]\d{0,2},\d{3}$")
# ",05", "0,05", "0,045" or "3,2": a paper that prints one of these uses decimal commas.
_DECIMAL_COMMA_RE = re.compile(
    r"(?:[<>=≤≥]\s{0,4})?[+\-‐‑−–]?\s{0,4}(?:,\d+|0\d*,\d+|\d+,(?:\d{1,2}|\d{4,}))"
)
_PAIR_DF_RE = re.compile(r"^\s*(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\s*$")
_F_STAT_RE = re.compile(r"(?:^|[Δ∆\s'’\-])F[A-Za-z0-9_]*$|^[Δ∆]?\s*F\b")


@dataclass(frozen=True)
class StatisticsReport:
    """What :func:`write_statistics` wrote."""

    path: Path | None
    statistics: int
    papers: int
    papers_without: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]


def _is_formula_cell(text: str) -> bool:
    if _DIRECT_FORMULA_RE.match(text):
        return True
    stripped = text.strip()
    if len(stripped) <= 1 or stripped[0] not in _SIGNED_STARTERS:
        return False
    if len(stripped) > _MAX_SIGNED_CELL_LEN:
        return True
    if stripped[0] in "+-" and all(ch in "+- " for ch in stripped):
        return False
    return _SAFE_SIGNED_CELL_RE.fullmatch(stripped) is None


def csv_cell(value: Any) -> str:
    """*value* as a cell that a spreadsheet shows and never runs.

    The text comes from papers, and a PDF can come from anyone.
    """
    text = "" if value is None else str(value)
    return f"'{text}" if _is_formula_cell(text) else text


def write_csv(handle: IO[str], rows: Iterable[Sequence[Any]]) -> None:
    """Write *rows* to *handle*, which was opened with ``newline=""``."""
    writer = csv.writer(handle)
    for row in rows:
        writer.writerow([csv_cell(cell) for cell in row])


def printed_statistic(stat: Mapping[str, Any]) -> str:
    """*stat* as the paper prints it, or put together from its parts."""
    if stat.get("verbatim"):
        return str(stat["verbatim"])
    df = f"({stat['df']})" if stat.get("df") else ""
    return f"{stat.get('lhs') or ''}{df} {stat.get('comp') or ''} {stat.get('rhs') or ''}".strip()


def _normalize_decimal(
    num: str, *, decimal_comma: bool = False, is_mantissa: bool = False
) -> str | None:
    if "," in num:
        if _THOUSANDS_MULTI_RE.fullmatch(num):
            return num.replace(",", "")
        if _THOUSANDS_SINGLE_RE.fullmatch(num):
            if is_mantissa:
                # Scientific mantissas like "1,234 × 10^-5" or "1,234e-2" are decimals
                # in decimal-comma notation, never thousands-grouped integers.
                if decimal_comma or len(num.split(",", 1)[0]) == 1:
                    return num.replace(",", ".")
                return None
            if decimal_comma:
                return None  # ambiguous in a decimal-comma paper ("2,117")
            return num.replace(",", "")
        return num.replace(",", ".")
    return re.sub("[·⋅∙]", ".", num)


def _has_decimal_comma(value: str) -> bool:
    text = value.strip()
    return len(text) <= _MAX_NUMERIC_TOKEN_LEN and _DECIMAL_COMMA_RE.fullmatch(text) is not None


def _ascii_sign(sign: str | None) -> str:
    if not sign:
        return ""
    return "+" if sign == "+" else "-"


def _parse_numeric_token(
    raw: str, *, p_value: bool = False, decimal_comma: bool = False
) -> tuple[str, float] | None:
    """Parse one standalone numeric token into ``(ascii_repr, float_value)``, or ``None``."""
    text = raw.strip()
    if not text or len(text) > _MAX_NUMERIC_TOKEN_LEN:
        return None

    if match := _PLAIN_NUMBER_RE.fullmatch(text):
        num = _normalize_decimal(match.group("num"), decimal_comma=decimal_comma)
        if num is None:
            return None
        candidate = f"{_ascii_sign(match.group('sign'))}{num}"
        try:
            val = float(candidate)
        except ValueError:
            return None
        return (candidate, val) if val == val and abs(val) != float("inf") else None

    if match := _SCI_E_RE.fullmatch(text):
        coeff = _normalize_decimal(
            match.group("coeff"), decimal_comma=decimal_comma, is_mantissa=True
        )
        if coeff is None:
            return None
        exp_sign = _ascii_sign(match.group("exp_sign"))
        candidate = f"{_ascii_sign(match.group('sign'))}{coeff}e{exp_sign}{match.group('exp')}"
        try:
            val = float(candidate)
        except ValueError:
            return None
        return (candidate, val) if val == val and abs(val) != float("inf") else None

    if match := _SCI_POW10_RE.fullmatch(text):
        flat = match.group("exp_flat")
        if flat and not match.group("coeff"):
            # A range like "10–16", "10-12" or "10 – 20" is not a power of ten.
            # Bare flattened powers without a factor either use a true minus sign
            # (U+2212) or appear without whitespace around the dash on a p-value.
            if match.group("exp_flat_gap") or re.search(r"\s", flat):
                return None
            if not flat.startswith("−") and not p_value:
                return None
        if match.group("coeff"):
            coeff = _normalize_decimal(
                match.group("coeff"), decimal_comma=decimal_comma, is_mantissa=True
            )
            if coeff is None:
                return None
        else:
            coeff = "1"
        raw_exp = (
            match.group("exp_b")
            or match.group("exp_p")
            or match.group("exp_c")
            or match.group("exp_sup")
            or flat
            or ""
        )
        exp = re.sub(r"\s+", "", raw_exp.translate(_SUPERSCRIPT_TRANS))
        exp = re.sub(r"^[‐‑−–]", "-", exp)
        candidate = f"{_ascii_sign(match.group('sign'))}{coeff}e{exp}"
        try:
            val = float(candidate)
        except ValueError:
            return None
        return (candidate, val) if val == val and abs(val) != float("inf") else None

    return None


def _spreadsheet_value(raw: Any, *, p_value: bool = False, decimal_comma: bool = False) -> Any:
    """Normalize plain numeric tokens to ASCII so spreadsheets parse them as numbers.

    Typographic minus signs (``−0.23``), spaced signs (``- 0.40``), mid-dot
    decimals (``0·05``), decimal commas (``0,05``) and scientific notation
    (``3.2 × 10−5``, ``5 × 10⁻⁸``) become ASCII numbers while keeping the
    original precision; the ``printed`` column preserves the paper's spelling.
    """
    if not isinstance(raw, str):
        return raw
    parsed = _parse_numeric_token(raw, p_value=p_value, decimal_comma=decimal_comma)
    return parsed[0] if parsed is not None else raw


def _spreadsheet_df(raw: Any, lhs: Any) -> Any:
    """Keep multi-value degrees of freedom readable as text in spreadsheets.

    A compact pair like ``1,24`` or ``F(1,234)`` is rewritten with a space
    after the comma (``1, 24``, ``1, 234``) so Excel does not coerce it into a
    single number in US or European locales.
    """
    if not isinstance(raw, str):
        return raw
    match = _PAIR_DF_RE.fullmatch(raw)
    if not match:
        return raw
    first, second = match.groups()
    lhs_text = str(lhs or "").strip()
    # A non-F test with a 3-digit second group (e.g. t(1,234)) is a single large df.
    if (
        not _F_STAT_RE.search(lhs_text)
        and "." not in first
        and "." not in second
        and len(second) == 3
    ):
        return raw
    return f"{first}, {second}"


def _p_value_in_range(
    value: str, *, allow_non_numeric: bool = False, decimal_comma: bool = False
) -> bool:
    if _LEADING_MINUS_RE.match(value):
        return False
    text = value.strip()
    if text.endswith("%"):
        parsed_pct = _parse_numeric_token(text[:-1], p_value=True, decimal_comma=decimal_comma)
        if parsed_pct is not None:
            return 0.0 <= parsed_pct[1] / 100.0 <= 1.0
    parsed = _parse_numeric_token(text, p_value=True, decimal_comma=decimal_comma)
    if parsed is not None:
        return 0.0 <= parsed[1] <= 1.0
    match = _EMBEDDED_NUM_RE.search(text[:256])
    if match is None:
        return allow_non_numeric
    parsed = _parse_numeric_token(match.group(), p_value=True, decimal_comma=decimal_comma)
    if parsed is None:
        return allow_non_numeric
    val = parsed[1]
    if text[match.end() :].lstrip().startswith("%"):
        val /= 100.0
    return 0.0 <= val <= 1.0


def is_p_value(stat: Mapping[str, Any], *, decimal_comma: bool = False) -> bool:
    """Whether *stat* is a p-value: p, P, ps, p-value, p_FDR, P for trend, ...

    Named variants starting with ``p`` or ``P`` count when their value lies in
    ``[0, 1]`` (or uses a negative power of ten), while rejecting known
    non-p-value measures and uppercase acronyms outside the known p-value set.
    """
    name = str(stat.get("lhs") or "").strip()
    value = str(stat.get("rhs") or "")
    if _P_EXPLICIT_RE.fullmatch(name):
        return _p_value_in_range(value, allow_non_numeric=True, decimal_comma=decimal_comma)
    if not name.startswith(("p", "P")) or _NO_P_NAME_RE.match(name):
        return False
    if _ALL_CAPS_P_SHAPE_RE.fullmatch(name):
        normalized = re.sub(r"[_.\-]", "", name)
        if normalized not in _ALL_CAPS_P_NAMES:
            return False
    return _p_value_in_range(value, decimal_comma=decimal_comma)


def statistics_rows(
    payload: Mapping[str, Any], *, p_values_only: bool = False
) -> Iterator[tuple[Any, ...]]:
    """The statistics of one export, in :data:`STATISTICS_COLUMNS` and reading order."""
    source = payload.get("source") or {}
    metadata = payload.get("metadata") or {}
    sentences = {row.get("text_id"): row for row in payload.get("text") or ()}
    headings = {row.get("section_id"): row.get("header") for row in payload.get("section") or ()}
    stats = payload.get("stat") or ()
    decimal_comma = any(_has_decimal_comma(str(stat.get("rhs") or "")) for stat in stats)
    for stat in stats:
        p_value = is_p_value(stat, decimal_comma=decimal_comma)
        if p_values_only and not p_value:
            continue
        sentence = sentences.get(stat.get("text_id")) or {}
        yield (
            payload.get("paper_id"),
            source.get("file_name"),
            metadata.get("doi"),
            sentence.get("page_number"),
            headings.get(sentence.get("section_id")),
            sentence.get("kind"),
            stat.get("grp_id"),
            stat.get("lhs"),
            _spreadsheet_df(stat.get("df"), stat.get("lhs")),
            stat.get("comp"),
            _spreadsheet_value(stat.get("rhs"), p_value=p_value, decimal_comma=decimal_comma),
            printed_statistic(stat),
            sentence.get("text"),
        )


def write_statistics(
    sources: Iterable[Any], target: str | os.PathLike[str] | IO[str], *, p_values_only: bool = False
) -> StatisticsReport:
    """Write the statistics of *sources* to *target*, a path or an open text file.

    *sources* are read as :func:`bibr.export.tables.write_tables` reads them. A file is
    replaced whole, or left as it was when writing fails. Raises
    :class:`~bibr.export.tables.NoExportsError` when no source is an export.
    """
    from bibr.export.tables import NoExportsError, _payloads

    skipped: list[tuple[str, str]] = []
    without: list[str] = []
    papers = count = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal papers, count
        for label, payload, reason in _payloads(sources):
            if payload is None:
                skipped.append((label, reason or "skipped"))
                continue
            if not papers:
                yield STATISTICS_COLUMNS
            papers += 1
            before = count
            for row in statistics_rows(payload, p_values_only=p_values_only):
                count += 1
                yield row
            if count == before:
                without.append(str(payload.get("paper_id") or label))
        if not papers:
            raise NoExportsError(tuple(skipped))

    path: Path | None = None
    if isinstance(target, str | os.PathLike):
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Created like any new file (mode 0o666 less the umask), then moved over the target.
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(UTF8_MARK)
                write_csv(handle, rows())
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    else:
        write_csv(target, rows())
    return StatisticsReport(
        path=path,
        statistics=count,
        papers=papers,
        papers_without=tuple(without),
        skipped=tuple(skipped),
    )

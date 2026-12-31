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

# A spreadsheet runs a cell starting with "=", "@", fullwidth "＝", or a sign
# before a formula, function call, cell reference, or arithmetic expression.
# Plain numbers and common table annotations ("-0.12*", "-.25 (0.05)", "--") stay unquoted.
_DIRECT_FORMULA_RE = re.compile(r"\s*[=@\uff1d].", re.DOTALL)
_SIGNED_PREFIX_RE = re.compile(r"\s*[+\-\uff0b](.+)", re.DOTALL)
_SIGNED_LEAD_FORMULA_RE = re.compile(r"[\s+\-]*[A-Za-z(@=]")
_SIGNED_RISK_RE = re.compile(
    r"[=@|!]|[A-Za-z_][A-Za-z0-9_.]*\s*\(|(?<![A-Za-z])\$?[A-Za-z]{1,3}\$?\d+"
)
_SIGNED_ARITH_RE = re.compile(
    r"^\s*[+\-\uff0b]\s*(?:\d+(?:\.\d+)?|\.\d+)\s*"
    r"(?:[+*/^]\s*(?:\d|\.\d|\(|[A-Za-z])|-\s*(?:\d|\.\d|\())"
)
_SCI_EXP_STRIP_RE = re.compile(r"(?<=\d)[eE][+\-]?\d+")

# Explicit p-value names: p, P, ps, Ps (not uppercase PS), p-value(s), P value(s), p_val(s).
_P_EXPLICIT_RE = re.compile(r"(?:[pP](?:[\s._\-‐‑–]*val(?:ue)?s?)?|[pP]s)", re.ASCII)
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
        "PCORR",
        "PUNC",
        "PCLOSE",
        "PHWE",
        "PPERM",
        "PMETA",
        "PTREND",
        "PINT",
        "PINTERACTION",
        "PHET",
        "PDIFF",
        "PVAL",
        "PVALUE",
        "PVALUES",
        "PEXACT",
    }
)
_ALL_CAPS_P_SHAPE_RE = re.compile(r"P[A-Z0-9@/._\-]+")
# Non-p-value measures starting with p/P (chemicals, indices, correlations, proportions, etc.).
_NO_P_NAME_RE = re.compile(
    r"(?:p(?:H|K[a-z]?|O2|CO2|[IE]C50|D2|A2|QCT)\b"
    r"|P(?:r|c|st|rec|oisson)\b"
    r"|P-gp\b|p-hat\b|p[′']"
    r"|p[ηω]|(?i:pi|phi|psi|pd)\b"
    r"|(?i:pearson|pseudo|posterior|partial|power|precision|predict|proportion|probab|percent|preval))"
)
_LEADING_MINUS_RE = re.compile(r"^\s*[-‐‑−–]")
_NUMBER_RE = re.compile(r"\d*[.,·⋅∙]?\d+")
_NEGATIVE_POWER_RE = re.compile(
    r"(?:(?<![.\d])10\s*(?:\^|\*\*)?\s*[{(]?|\de\s*)[-‐‑−–⁻]",
    re.IGNORECASE,
)

# Superscript digits/signs mapped to ASCII for numeric normalization in the value column.
_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_PLAIN_NUMBER_RE = re.compile(r"^\s*(?P<sign>[+\-‐‑−–])?\s*(?P<num>\d+(?:[.,·⋅∙]\d+)?|\.\d+)\s*$")
_SCI_POW10_RE = re.compile(
    r"^\s*(?P<sign>[+\-‐‑−–])?\s*"
    r"(?:(?P<coeff>\d+(?:[.,·⋅∙]\d+)?|\.\d+)\s*(?:[×xX*·⋅∙]|\\times|\\cdot)\s*)?"
    r"10(?:\s*(?:\^|\*\*)\s*(?:\{\s*(?P<exp_b>[+\-‐‑−–]?\s*\d+)\s*\}|\(\s*(?P<exp_p>[+\-‐‑−–]?\s*\d+)\s*\)|(?P<exp_c>[+\-‐‑−–]?\s*\d+))"
    r"|(?P<exp_sup>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"|\s*(?P<exp_flat>[+\-‐‑−–]\s*\d+))\s*$"
)
_SCI_E_RE = re.compile(
    r"^\s*(?P<sign>[+\-‐‑−–])?\s*(?P<coeff>\d+(?:[.,·⋅∙]\d+)?|\.\d+)\s*[eE]\s*"
    r"(?P<exp_sign>[+\-‐‑−–])?\s*(?P<exp>\d+)\s*$"
)
_THOUSANDS_INT_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_PAIR_DF_RE = re.compile(r"^\s*(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\s*$")
_F_STAT_RE = re.compile(r"^[Δ∆]?\s*F\b")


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
    signed = _SIGNED_PREFIX_RE.match(text)
    if not signed:
        return False
    rest = signed.group(1)
    if _SIGNED_LEAD_FORMULA_RE.match(rest):
        return True
    body = _SCI_EXP_STRIP_RE.sub("", text)
    return bool(_SIGNED_RISK_RE.search(body) or _SIGNED_ARITH_RE.match(body))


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


def _normalize_decimal(num: str) -> str:
    if _THOUSANDS_INT_RE.fullmatch(num):
        return num.replace(",", "")
    return re.sub("[,·⋅∙]", ".", num)


def _spreadsheet_value(raw: Any) -> Any:
    """Normalize plain numeric tokens to ASCII so spreadsheets parse them as numbers.

    Typographic minus signs (``−0.23``), spaced signs (``- 0.40``), mid-dot
    decimals (``0·05``), decimal commas (``0,05``) and scientific notation
    (``3.2 × 10−5``, ``5 × 10⁻⁸``) become ASCII numbers while keeping the
    original precision; the ``printed`` column preserves the paper's spelling.
    """
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return raw

    def _ascii_sign(sign: str | None) -> str:
        if not sign:
            return ""
        return "+" if sign == "+" else "-"

    if match := _PLAIN_NUMBER_RE.fullmatch(text):
        num = _normalize_decimal(match.group("num"))
        candidate = f"{_ascii_sign(match.group('sign'))}{num}"
        try:
            val = float(candidate)
        except ValueError:
            return raw
        return candidate if val == val and abs(val) != float("inf") else raw

    if match := _SCI_E_RE.fullmatch(text):
        coeff = _normalize_decimal(match.group("coeff"))
        exp_sign = _ascii_sign(match.group("exp_sign"))
        candidate = f"{_ascii_sign(match.group('sign'))}{coeff}e{exp_sign}{match.group('exp')}"
        try:
            val = float(candidate)
        except ValueError:
            return raw
        return candidate if val == val and abs(val) != float("inf") else raw

    if match := _SCI_POW10_RE.fullmatch(text):
        coeff = _normalize_decimal(match.group("coeff")) if match.group("coeff") else "1"
        raw_exp = (
            match.group("exp_b")
            or match.group("exp_p")
            or match.group("exp_c")
            or match.group("exp_sup")
            or match.group("exp_flat")
            or ""
        )
        exp = re.sub(r"\s+", "", raw_exp.translate(_SUPERSCRIPT_TRANS))
        exp = re.sub(r"^[‐‑−–]", "-", exp)
        candidate = f"{_ascii_sign(match.group('sign'))}{coeff}e{exp}"
        try:
            val = float(candidate)
        except ValueError:
            return raw
        return candidate if val == val and abs(val) != float("inf") else raw

    return raw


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
        not _F_STAT_RE.match(lhs_text)
        and "." not in first
        and "." not in second
        and len(second) == 3
    ):
        return raw
    return f"{first}, {second}"


def _p_value_in_range(value: str, *, allow_non_numeric: bool = False) -> bool:
    if _LEADING_MINUS_RE.match(value):
        return False
    if _NEGATIVE_POWER_RE.search(value):
        return True
    number = _NUMBER_RE.search(value)
    if number is None:
        return allow_non_numeric
    parsed = float(re.sub("[,·⋅∙]", ".", number.group()))
    if value[number.end() :].lstrip().startswith("%"):
        parsed /= 100.0
    return 0.0 <= parsed <= 1.0


def is_p_value(stat: Mapping[str, Any]) -> bool:
    """Whether *stat* is a p-value: p, P, ps, p-value, p_FDR, P for trend, ...

    Named variants starting with ``p`` or ``P`` count when their value lies in
    ``[0, 1]`` (or uses a negative power of ten), while rejecting known
    non-p-value measures and uppercase acronyms outside the known p-value set.
    """
    name = str(stat.get("lhs") or "").strip()
    value = str(stat.get("rhs") or "")
    if _P_EXPLICIT_RE.fullmatch(name):
        return _p_value_in_range(value, allow_non_numeric=True)
    if not name.startswith(("p", "P")) or _NO_P_NAME_RE.match(name):
        return False
    if _ALL_CAPS_P_SHAPE_RE.fullmatch(name):
        normalized = re.sub(r"[_.\-]", "", name)
        if normalized not in _ALL_CAPS_P_NAMES:
            return False
    return _p_value_in_range(value)


def statistics_rows(
    payload: Mapping[str, Any], *, p_values_only: bool = False
) -> Iterator[tuple[Any, ...]]:
    """The statistics of one export, in :data:`STATISTICS_COLUMNS` and reading order."""
    source = payload.get("source") or {}
    metadata = payload.get("metadata") or {}
    sentences = {row.get("text_id"): row for row in payload.get("text") or ()}
    headings = {row.get("section_id"): row.get("header") for row in payload.get("section") or ()}
    for stat in payload.get("stat") or ():
        if p_values_only and not is_p_value(stat):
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
            _spreadsheet_value(stat.get("rhs")),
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

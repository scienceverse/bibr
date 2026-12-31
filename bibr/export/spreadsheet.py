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

# A spreadsheet runs a cell that starts with "=" or "@", or with a sign before anything
# but a number. "-0.12*" and "--" are what tables print.
_FORMULA_RE = re.compile(r"\s*(?:[=@].|[+\-](?:[\s+\-]*[A-Za-z(@=]|.*\|))", re.DOTALL)

_P_NAME_RE = re.compile(r"p(?:s|[\s._\-‐‑–]*val(?:ue)?s?)?", re.IGNORECASE)
# Other measures between 0 and 1 whose names start with a "p": PABAK is a kappa, PRE an effect size.
_NO_P_NAME_RE = re.compile(
    r"(?:PABAK|P[CP]C|PRE|PEV|PVE|PPV|PIP|PP\d*|PF|PSI|PRS|PGS|PAF)\b|"
    r"(?i:pearson|pseudo|posterior|partial|power|precision|predict|proportion|probab|percent|preval)"
)
_NUMBER_RE = re.compile(r"\d*[.,·]?\d+")
_NEGATIVE_POWER_RE = re.compile(r"(?:10|\de)\s*[-‐‑−–⁻]", re.IGNORECASE)


@dataclass(frozen=True)
class StatisticsReport:
    """What :func:`write_statistics` wrote."""

    path: Path | None
    statistics: int
    papers: int
    papers_without: tuple[str, ...]
    papers_with_tables: int
    skipped: tuple[tuple[str, str], ...]


def csv_cell(value: Any) -> str:
    """*value* as a cell that a spreadsheet shows and never runs.

    The text comes from papers, and a PDF can come from anyone.
    """
    text = "" if value is None else str(value)
    return f"'{text}" if _FORMULA_RE.match(text) else text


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


def is_p_value(stat: Mapping[str, Any]) -> bool:
    """Whether *stat* is a p-value: p, P, ps, p-value, p_FDR, P for trend, ...

    Other names that start with a "p" count with a value between 0 and 1, unless they are
    known to be another measure: papers name p-values after a gene or a group, and
    "PHQ ≥ 10" is a questionnaire.
    """
    name = str(stat.get("lhs") or "").strip()
    if _P_NAME_RE.fullmatch(name):
        return True
    if not name.startswith(("p", "P")) or _NO_P_NAME_RE.match(name):
        return False
    value = str(stat.get("rhs") or "")
    if _NEGATIVE_POWER_RE.search(value):
        return True
    number = _NUMBER_RE.search(value)
    return number is not None and float(re.sub("[,·]", ".", number.group())) <= 1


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
            stat.get("df"),
            stat.get("comp"),
            stat.get("rhs"),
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
    papers = tables = count = 0

    def rows() -> Iterator[tuple[Any, ...]]:
        nonlocal papers, tables, count
        for label, payload, reason in _payloads(sources):
            if payload is None:
                skipped.append((label, reason or "skipped"))
                continue
            if not papers:
                yield STATISTICS_COLUMNS
            papers += 1
            tables += bool(payload.get("table"))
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
        papers_with_tables=tables,
        skipped=tuple(skipped),
    )

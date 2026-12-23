"""Shared table header-row detection and multi-level header flattening.

Used by both table HTML emitters (:mod:`bibr.ocr.text_layer_tables` and
:mod:`bibr.ocr.otsl`) so ``<thead>`` / ``<th>`` semantics stay uniform across
lite text-layer and OCR paths, and by :mod:`bibr.paper_contents` /
:mod:`bibr.structure.parse_media` so multi-row headers flatten consistently
into ``"Parent / Child"`` column labels instead of pandas ``MultiIndex`` tuple
strings.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

_WS_RE = re.compile(r"\s+")
_NUM_PAT = (
    r"[<>≤≥≈~±+\-]?\s*\d+(?:,\d{3}(?!\d))*(?:\.\d+|,\d++(?!\.\d))?"
    r"(?:\s*(?:%|×\s*10\^?[+\-]?\d+|e[+\-]?\d+))?"
)
# "1, 2" can be split in several ways. Possessive loops keep the first one, so a
# long list whose bracket does not close on the line is not tried in all of them.
_PAREN_NUM_INNER = rf"{_NUM_PAT}(?:\s*(?:,|;|–|-|to|±|/)\s*{_NUM_PAT})*+"
_NUMERIC_CELL_RE = re.compile(
    rf"^(?:[pP]\s*[<>≤≥=]\s*)?{_NUM_PAT}"
    rf"(?:\s*(?:±\s*{_NUM_PAT}|[-/]\s*{_NUM_PAT}|:\s*{_NUM_PAT}"
    rf"|\(\s*{_PAREN_NUM_INNER}\s*\)|\[\s*{_PAREN_NUM_INNER}\s*\]))*+"
    rf"(?:\s*(?:[*†‡§]+|[a-d]))?$"
)
_DASH_TRANS = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
)
_COLUMN_NUMBER_RE = re.compile(r"\(\s*\d{1,2}\s*\)")  # "(1)"
_CAPTION_ROW_RE = re.compile(r"table\s+[A-Z]?\d", re.IGNORECASE)
_NAME_RE = re.compile(r"[^\W\d_]|^%$")  # a column's name has a letter, or it is "%"
_UNNAMED_LEVEL_RE = re.compile(r"^Unnamed:\s*\d+(?:_level_\d+)?$")
_MAX_HEADER_CELL_CHARS = 45
_DEFAULT_MAX_HEADER_ROWS = 4


def _is_numeric_cell(text: str) -> bool:
    """True when *text* primarily represents a numeric measurement or statistic.

    Matches plain values (``12.3``, ``<0.001*``), ``mean ± SD``, counts with
    percentages (``170482 (62.9%)``), confidence intervals
    (``-20.4 [-40.5, -0.2]``, ``0.94 (0.80; 0.99)``), and numeric ranges/ratios
    (``26-30``, ``12/45``), while rejecting header units like ``[95%CI]`` or
    ``(n=198)``.
    """
    if not text:
        return False
    norm = unicodedata.normalize("NFKC", str(text)).translate(_DASH_TRANS)
    norm = _WS_RE.sub(" ", norm).strip()
    if not norm:
        return False
    if (norm.startswith("(") and norm.endswith(")")) or (
        norm.startswith("[") and norm.endswith("]")
    ):
        norm = norm[1:-1].strip()
    return bool(_NUMERIC_CELL_RE.match(norm))


def _is_numeric_data_row(row: Sequence[str]) -> bool:
    """True when at least 40% of non-empty cells after the stub column are numeric."""
    after_stub = row[1:] if len(row) > 1 else row
    non_empty = [c for c in after_stub if c and c.strip()]
    if not non_empty:
        return False
    num_cnt = sum(1 for c in non_empty if _is_numeric_cell(c))
    return num_cnt >= max(1, len(non_empty) * 0.4)


def _is_concise_header_row(row: Sequence[str]) -> bool:
    """True when every cell in *row* is short enough to be a column header label."""
    return all(len(c.strip()) <= _MAX_HEADER_CELL_CHARS for c in row)


def _has_repeated_adjacent_text(row: Sequence[str]) -> bool:
    """True when expanded grid cells show an adjacent repeated spanner label."""
    for a, b in zip(row, row[1:], strict=False):
        if a and a.strip() and a.strip() == b.strip():
            return True
    return False


def detect_header_rows(
    grid: Sequence[Sequence[str]],
    *,
    row_has_span: Sequence[bool] | None = None,
    h_rule_after_row: Sequence[bool] | None = None,
    rowspan_crosses_after: Sequence[bool] | None = None,
    max_header_rows: int = _DEFAULT_MAX_HEADER_ROWS,
) -> int:
    """Detect how many leading rows of *grid* belong inside ``<thead>``.

    Never returns a positive count for a table with fewer than 2 rows (so
    single-row fragments keep their all-``<td>`` markup and existing drop
    semantics in :mod:`bibr.structure.parse_media`). Never crosses a ``rowspan``
    boundary indicated by *rowspan_crosses_after*.
    """
    n_rows = len(grid)
    if n_rows < 2:
        return 0
    cap = min(max_header_rows, n_rows - 1)
    if cap <= 0:
        return 0

    hdr = 0
    # Signal 1: Booktabs / midrule cue — first full-width horizontal rule below
    # the top of the table (ignored on bordered grids ruled after every row).
    if h_rule_after_row and len(h_rule_after_row) >= n_rows:
        prefix_rules = list(h_rule_after_row[:cap])
        is_all_ruled_grid = n_rows >= 3 and all(h_rule_after_row[: min(cap, n_rows - 1)])
        if not is_all_ruled_grid and any(prefix_rules):
            first_rule = next(i for i, has_r in enumerate(prefix_rules) if has_r)
            if first_rule == 0:
                hdr = 1
            elif all(
                not _is_numeric_data_row(grid[r])
                and _is_concise_header_row(grid[r])
                and any(c.strip() for c in grid[r])
                for r in range(1, first_rule + 1)
            ):
                hdr = first_rule + 1

    # Signal 2: Span / empty-stub / non-numeric continuation heuristic (also
    # extends a ruled row 0 if row 0 is a spanner header above sub-headers).
    if hdr == 0:
        hdr = 1
    while hdr < cap:
        r = hdr
        cur_row = grid[r]
        if not any(c.strip() for c in cur_row):
            break
        if _is_numeric_data_row(cur_row) or not _is_concise_header_row(cur_row):
            break
        # Do not cross a full horizontal rule that already terminated the header
        # unless the preceding row explicitly spans columns above sub-headers.
        prev_row = grid[r - 1]
        prev_span = bool(row_has_span and row_has_span[r - 1]) or _has_repeated_adjacent_text(
            prev_row
        )
        cur_span = bool(row_has_span and row_has_span[r])
        prev_empty_stub = bool(prev_row) and not prev_row[0].strip()
        if h_rule_after_row and h_rule_after_row[r - 1] and not prev_span:
            break
        if prev_span or prev_empty_stub or cur_span:
            hdr = r + 1
        else:
            break

    # Safety: never split a rowspan across the <thead>/<tbody> boundary.
    if (
        rowspan_crosses_after
        and len(rowspan_crosses_after) >= n_rows
        and hdr > 0
        and rowspan_crosses_after[hdr - 1]
    ):
        # Try extending forward monotonically through concise non-numeric
        # rows; only accept the extension if it clears the rowspan within
        # cap, otherwise shrink backward monotonically so we never
        # oscillate between rows.
        ext = hdr
        while (
            ext < cap
            and rowspan_crosses_after[ext - 1]
            and not _is_numeric_data_row(grid[ext])
            and _is_concise_header_row(grid[ext])
        ):
            ext += 1
        if not rowspan_crosses_after[ext - 1]:
            hdr = ext
        else:
            while hdr > 0 and rowspan_crosses_after[hdr - 1]:
                hdr -= 1

    return max(0, min(hdr, n_rows - 1))


def _is_value(text: str) -> bool:
    return bool(text) and not _NAME_RE.search(text)


def _has_only_names(row: Sequence[str]) -> bool:
    """True for a row of short names; numbers in sequence ("1 2 3", "2019 2020") are names, too."""
    if not _is_concise_header_row(row):
        return False
    values = [text for text in row[1:] if _is_value(text)]
    if not values:
        return True
    if len(values) == 1 or not all(re.fullmatch(r"\d{1,4}", text) for text in values):
        return False
    return [int(text) - int(values[0]) for text in values] == list(range(len(values)))


def complete_header(
    header_rows: int,
    grid: Sequence[Sequence[str]],
    spans: Sequence[tuple[int, int, int, int, float]],
) -> int:
    """The header's row count, with the rows below it that name columns it leaves without a name.

    A header can seem to end too early: at a title over several columns, at column numbers
    ("(1) (2) (3)"), or at the table's caption. The next rows belong to it when they write only
    in the first column and in or next to columns without a name, when every column but the
    first then has a name, and when numbers follow. *spans* holds the first and last row, the
    first and last column, and the score of each merged cell.
    """
    titled = {
        (r0, c) for r0, r1, c0, c1, _ in spans if r0 == r1 and c0 < c1 for c in range(c0, c1 + 1)
    }
    filled = [{c for c, text in enumerate(row) if text.strip()} for row in grid]
    own = [
        ["" if (r, c) in titled else text.strip() for c, text in enumerate(row)]
        for r, row in enumerate(grid)
    ]

    def named_by(r: int) -> set[int]:
        return {c for c, t in enumerate(own[r]) if t and not _COLUMN_NUMBER_RE.fullmatch(t)}

    named = set[int]().union(*map(named_by, range(header_rows)))
    if _CAPTION_ROW_RE.match(" ".join(filter(None, own[header_rows - 1]))):
        named = set()
    nameless = set(range(1, len(grid[0]))) - named
    # A title that was not merged stands in one of the columns it is for.
    may_fill = {0} | nameless | {c for c in named if {c - 1, c + 1} & nameless}
    end = header_rows
    while end < len(grid) and _has_only_names(own[end]):
        # Once every column has a name, only further lines of these names can follow. Their
        # first cell is empty.
        if not filled[end] or not filled[end] <= may_fill or (not nameless and 0 in filled[end]):
            break
        nameless -= named_by(end)
        end += 1
    if (
        nameless
        or any(r0 < end <= r1 for r0, r1, *_ in spans)
        # A cell that ends in a comma goes on in the next row.
        or any(text.endswith(",") for text in own[end - 1])
        or not any(
            _is_value(text) and re.search(r"\d", text)
            for row in own[end : end + 2]
            for text in row[1:]
        )
    ):
        return header_rows
    return end


def _flatten_column_levels(levels: Sequence[Any]) -> str:
    """Flatten one column's vertical header levels into ``'Parent / Child'``."""
    parts: list[str] = []
    for raw in levels:
        text = str(raw).strip()
        if not text or _UNNAMED_LEVEL_RE.match(text):
            continue
        if parts and parts[-1] == text:
            continue
        parts.append(text)
    return " / ".join(parts)


def flatten_header_levels(header_rows: Sequence[Sequence[str]]) -> list[str]:
    """Flatten one or more header rows of equal width into single-row column labels.

    Single-row headers are returned verbatim as strings. Multi-row headers join
    distinct non-empty vertical levels with ``" / "`` (matching the JATS/GROBID
    and metacheck multi-row header convention, deduplicating repeated
    consecutive labels from ``rowspan`` cells and dropping pandas ``Unnamed:``
    placeholder levels).
    """
    if not header_rows:
        return []
    width = max((len(row) for row in header_rows), default=0)
    if width == 0:
        return []
    if len(header_rows) == 1:
        row0 = header_rows[0]
        return [str(row0[c]) if c < len(row0) else "" for c in range(width)]
    return [
        _flatten_column_levels([row[c] if c < len(row) else "" for row in header_rows])
        for c in range(width)
    ]


_THEAD_OPEN_RE = re.compile(r"<thead\b", re.IGNORECASE)
_THEAD_CLOSE_RE = re.compile(r"</thead>", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)


def _first_thead(html: str) -> str:
    """The markup inside the first ``<thead>``, or "" when it is never closed.

    One pattern for both tags would look for the closing tag again from every
    opening tag, which takes minutes for thousands of tags that never close.
    """
    opened = _THEAD_OPEN_RE.search(html)
    start = html.find(">", opened.end()) + 1 if opened else 0
    closed = _THEAD_CLOSE_RE.search(html, start) if start else None
    return html[start : closed.start()] if closed else ""


def count_html_header_rows(html_str: str | None, df: Any = None) -> int | None:
    """Count printed header rows from HTML ``<thead>`` or DataFrame column levels."""
    if html_str:
        n_tr = len(_TR_RE.findall(_first_thead(html_str)))
        if n_tr > 0:
            return n_tr
    if df is not None:
        cols = getattr(df, "columns", None)
        if cols is not None and len(cols) > 0:
            nlevels = getattr(cols, "nlevels", 1)
            if isinstance(nlevels, int) and nlevels > 0:
                return nlevels
            return 1
    return None


def flatten_dataframe_columns(columns: Any) -> list[str]:
    """Convert flat or ``pd.MultiIndex`` DataFrame columns into clean header strings."""
    col_list = list(columns)
    if not col_list:
        return []
    if any(isinstance(c, tuple) for c in col_list):
        return [_flatten_column_levels(c) if isinstance(c, tuple) else str(c) for c in col_list]
    return [str(c) for c in col_list]

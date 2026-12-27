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
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

# A merged cell: first and last row, first and last column, and its score.
Span = tuple[int, int, int, int, float]

_WS_RE = re.compile(r"\s+")
_NUM_PAT = (
    r"[<>≤≥≈~±+\-]?\s*(?:\d+(?:,\d{3}(?!\d))*(?:\.\d+|,\d++(?!\.\d))?|\.\d+)"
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
_MARK_RE = re.compile(r"[-‐–—−+]+")  # "—" and "++" stand for values
_UNNAMED_LEVEL_RE = re.compile(r"^Unnamed:\s*\d+(?:_level_\d+)?$")
_WHOLE_NUMBER_LABEL_RE = re.compile(r"^\d{1,4}$")
_YEAR_SPAN_RE = re.compile(r"^(?:19|20)\d\d\s*-\s*(?:(?:19|20)\d\d|\d\d)$")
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


def _is_year(value: int) -> bool:
    return 1900 <= value <= 2100


def spanned_columns(above: Sequence[str]) -> list[bool]:
    """Per column, whether the row *above* spans it rather than labelling it.

    A grid repeats a spanning cell's text in every column it covers, and a
    row read word by word leaves the columns beside the spanner's text empty.
    """
    cells = [str(cell).strip() for cell in above]
    return [
        not text
        or (idx > 0 and cells[idx - 1] == text)
        or (idx + 1 < len(cells) and cells[idx + 1] == text)
        for idx, text in enumerate(cells)
    ]


def is_whole_number_label_row(row: Sequence[str], spanned: Sequence[bool]) -> bool:
    """True when *row* holds column labels that happen to be whole numbers.

    Years ("1990 | 2023 | 1990 | 2023"), the running numbers of factors,
    classes or correlation columns ("M | SD | 1 | 2 | 3") and dose levels
    ("0 | 1 | 3 | 10 | 30") label the columns under a spanning header, and
    count as a numeric data row. Three things together tell them from data.
    Every number is a bare whole number of at most four digits, beside cells
    of text. The numbers rise from left to right, starting again under a
    later spanner: a pair is two years or two numbers in sequence, a longer
    run only has to rise. And the row over them spans their columns
    (*spanned*, see :func:`spanned_columns`), all but at most one in each
    run; a first data row sits under a label in every column.
    """
    runs: list[list[tuple[int, bool]]] = [[]]
    for idx, raw in enumerate(row):
        if idx == 0:
            continue
        text = _WS_RE.sub(" ", unicodedata.normalize("NFKC", str(raw)).translate(_DASH_TRANS))
        text = text.strip()
        if not text:
            continue
        if _WHOLE_NUMBER_LABEL_RE.match(text):
            value = int(text)
            if runs[-1] and value <= runs[-1][-1][0]:
                runs.append([])
            runs[-1].append((value, idx < len(spanned) and bool(spanned[idx])))
        elif _YEAR_SPAN_RE.match(text) or not _is_numeric_cell(text):
            runs.append([])
        else:
            return False
    runs = [run for run in runs if run]
    if not runs:
        return False
    for run in runs:
        values = [value for value, _ in run]
        if sum(1 for _, under_spanner in run if not under_spanner) > 1:
            return False
        if len(values) == 2:
            if values[1] - values[0] != 1 and not (_is_year(values[0]) and _is_year(values[1])):
                return False
        elif len(values) < 2:
            return False
    return True


def has_number_column(rows: Sequence[Sequence[str]]) -> bool:
    """Whether a column after the first has two numbers or more, and they are at least half of it."""
    for column in list(zip_longest(*rows, fillvalue=""))[1:]:
        texts = [text for text in column if text.strip()]
        numbers = sum(map(_is_numeric_cell, texts))
        if numbers >= 2 and 2 * numbers >= len(texts):
            return True
    return False


def _is_concise_header_row(row: Sequence[str]) -> bool:
    """True when every cell in *row* is short enough to be a column header label."""
    return all(len(c.strip()) <= _MAX_HEADER_CELL_CHARS for c in row)


@dataclass(frozen=True)
class _HeadRow:
    """One of the first rows of a table."""

    texts: dict[int, str]  # of the cells that begin in this row, by their first column
    filled: set[int]  # the columns with any text in this row
    names: set[int]  # the columns this row names: no title over several columns, no "(1)"
    is_title: bool  # empty, or one text for the whole row: in the first cell or over all columns
    has_wide_cell: bool  # over several columns
    has_merged_cell: bool  # over several columns or rows

    @property
    def texts_after_first(self) -> list[str]:
        return [text for column, text in self.texts.items() if column]

    @property
    def holds_values(self) -> bool:
        """Whether at least 40% of the texts after the first column are numbers or marks."""
        texts = self.texts_after_first
        values = sum(bool(_is_numeric_cell(text) or _MARK_RE.fullmatch(text)) for text in texts)
        return values >= max(1, len(texts) * 0.4)

    @property
    def has_only_names(self) -> bool:
        return not any(map(_is_value, self.texts.values()))

    @property
    def is_in_brackets(self) -> bool:
        """Whether all texts after the first column are: "(n = 50)", "(mm)", "(1)"."""
        texts = self.texts_after_first
        return bool(texts) and all(text[0] in "([" and text[-1] in ")]" for text in texts)

    @property
    def is_concise(self) -> bool:
        return all(len(text) <= _MAX_HEADER_CELL_CHARS for text in self.texts.values())


def _head_rows(grid: Sequence[Sequence[str]], spans: Sequence[Span], count: int) -> list[_HeadRow]:
    covering = {
        (r, c): span
        for span in spans
        for r in range(span[0], min(span[1] + 1, count))
        for c in range(span[2], span[3] + 1)
    }
    rows = []
    for r in range(count):
        row = [text.strip() for text in grid[r]]
        cells = [covering.get((r, c), (r, r, c, c, 1.0)) for c in range(len(row))]
        texts = {
            c: text
            for c, (text, (top, _, left, *_)) in enumerate(zip(row, cells, strict=True))
            if text and (top, left) == (r, c)
        }
        rows.append(
            _HeadRow(
                texts=texts,
                filled={c for c, text in enumerate(row) if text},
                names={
                    c
                    for c, (text, (_, _, left, right, _)) in enumerate(zip(row, cells, strict=True))
                    if text and left == right and not _COLUMN_NUMBER_RE.fullmatch(text)
                },
                is_title=texts.keys() <= {0} and all(text in ("", row[0]) for text in row),
                has_wide_cell=any(left < right for _, _, left, right, _ in cells),
                has_merged_cell=any((r, c) in covering for c in range(len(row))),
            )
        )
    return rows


def detect_header_rows(
    grid: Sequence[Sequence[str]],
    spans: Sequence[Span] = (),
    *,
    h_rule_after_row: Sequence[bool] | None = None,
    max_header_rows: int = _DEFAULT_MAX_HEADER_ROWS,
) -> int:
    """Detect how many leading rows of *grid* belong inside ``<thead>``.

    *grid* repeats the text of a merged cell in every place that the cell covers, and
    *spans* lists these cells.

    A header with several rows goes on until every column but the first has a name of
    its own. A further line of these names ("(n = 50)", "M (SD)") belongs to it when
    values follow. It ends before a row of values, a long text, or the title or label of
    a group of rows, and at a full-width line (*h_rule_after_row*). A first cell over
    several rows belongs to the header with all of them.

    Never returns a positive count for a table with fewer than 2 rows (so
    single-row fragments keep their all-``<td>`` markup and existing drop
    semantics in :mod:`bibr.structure.parse_media`). Never cuts a cell over
    several rows.
    """
    n_rows = len(grid)
    if n_rows < 2:
        return 0
    cap = min(max_header_rows, n_rows - 1)
    if cap <= 0:
        return 0
    rows = _head_rows(grid, spans, cap + 1)
    columns = set(range(1, len(grid[0])))

    def cuts_a_cell(end: int) -> bool:
        return any(top < end <= bottom for top, bottom, *_ in spans)

    # Signal 1: Booktabs / midrule cue — first full-width horizontal rule below
    # the top of the table (ignored on bordered grids ruled after every row).
    hdr = 1
    if h_rule_after_row and len(h_rule_after_row) >= n_rows:
        prefix_rules = list(h_rule_after_row[:cap])
        is_all_ruled_grid = n_rows >= 3 and all(h_rule_after_row[: min(cap, n_rows - 1)])
        if not is_all_ruled_grid and any(prefix_rules):
            first_rule = prefix_rules.index(True)
            if all(
                row.texts and row.is_concise and not row.holds_values
                for row in rows[1 : first_rule + 1]
            ):
                hdr = first_rule + 1

    # Signal 2: the rows that are needed to name every column.
    first_cell_end = max(
        (bottom + 1 for top, bottom, left, *_ in spans if top == left == 0), default=1
    )
    label_ends = {top: bottom + 1 for top, bottom, left, *_ in spans if left == 0 and top < bottom}
    named = set[int]().union(*(row.names for row in rows[:hdr]))
    while hdr < cap:
        above, row = rows[hdr - 1 : hdr + 1]
        if h_rule_after_row and h_rule_after_row[hdr - 1] and not above.has_wide_cell:
            break
        if not row.texts or not row.is_concise:
            break
        if 0 not in row.texts and all(map(_COLUMN_NUMBER_RE.fullmatch, row.texts_after_first)):
            hdr += 1  # "(1) (2) (3)"
            continue
        # Where columns still need a name, "1 2 3" are names, and so is all that stands next
        # to a first cell over several rows ("< 20", "20-39") or, with no text in the first
        # column, below a title over several columns.
        if row.holds_values and not (
            columns - named
            and (
                hdr < first_cell_end
                or _count_up(row.texts_after_first)
                or (0 not in row.texts and above.has_wide_cell and not above.is_title)
                or is_whole_number_label_row(grid[hdr], spanned_columns(grid[hdr - 1]))
            )
        ):
            break
        below = next((other for other in rows[hdr + 1 :] if not other.is_title), None)
        ends_above_values = row.has_only_names and below is not None and below.holds_values
        if hdr >= first_cell_end:
            if row.is_title and not all(title.is_title for title in rows[:hdr]):
                break
            if 0 in named and hdr in label_ends:
                # The label of several rows, unless the values start right below them.
                end = label_ends[hdr]
                if end >= len(rows) or not rows[end].holds_values:
                    break
            if columns <= named:
                # Only a further line of these names can follow, right above the numbers. It
                # may name the first column as well where no row did.
                names_first = (
                    0 not in named
                    and row.names == columns | {0}
                    and (row.is_in_brackets or any(title.has_wide_cell for title in rows[:hdr]))
                )
                if not ends_above_values or (0 in row.texts and not names_first):
                    break
            elif not row.filled & (columns - named) or not (
                above.has_wide_cell
                or row.has_merged_cell
                or not grid[hdr - 1][0].strip()
                or (ends_above_values and 0 not in row.texts and columns <= named | row.names)
            ):
                break
        named |= row.names
        hdr += 1

    # Safety: never split a rowspan across the <thead>/<tbody> boundary. Either the
    # following rows belong to the header as well, or fewer rows do.
    if cuts_a_cell(hdr):
        end = hdr
        while (
            end < cap and cuts_a_cell(end) and rows[end].is_concise and not rows[end].holds_values
        ):
            end += 1
        if cuts_a_cell(end):
            end = next(e for e in range(hdr, -1, -1) if not cuts_a_cell(e))
        hdr = end
    return hdr


def _is_value(text: str) -> bool:
    return bool(text) and not _NAME_RE.search(text)


def _count_up(texts: Sequence[str]) -> bool:
    """True when the values among *texts* are names: "1 2 3", or years in order."""
    values = [text for text in texts if _is_value(text)]
    if len(values) < 2 or not all(re.fullmatch(r"\d{1,4}", text) for text in values):
        return False
    numbers = [int(text) for text in values]
    if all(1800 <= number < 2100 for number in numbers):
        return all(a < b for a, b in zip(numbers, numbers[1:], strict=False))
    return numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def _has_only_names(row: Sequence[str]) -> bool:
    """True for a row of short names; numbers in sequence are names, too."""
    if not _is_concise_header_row(row):
        return False
    return _count_up(row[1:]) or not any(_is_value(text) for text in row[1:])


def complete_header(
    header_rows: int,
    grid: Sequence[Sequence[str]],
    spans: Sequence[Span],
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

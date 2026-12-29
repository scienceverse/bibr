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
from itertools import pairwise, zip_longest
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
    rf"^(?:[pP]\s*[<>≤≥=]\s*|[↑↓]\s*)?{_NUM_PAT}"
    rf"(?:\s*+[*∗†‡§]++)?+"
    rf"(?:\s*(?:±\s*{_NUM_PAT}|[-/]\s*{_NUM_PAT}|:\s*{_NUM_PAT}"
    rf"|\(\s*{_PAREN_NUM_INNER}\s*\)|\[\s*{_PAREN_NUM_INNER}\s*\]))*+"
    rf"(?:\s*+(?:[*∗†‡§]++|[a-d]))?$"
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
_HEADER_STUB_WORDS = frozenset(
    {
        "analyte",
        "analytes",
        "arm",
        "arms",
        "attribute",
        "attributes",
        "band",
        "bands",
        "biomarker",
        "biomarkers",
        "category",
        "categories",
        "channel",
        "channels",
        "characteristic",
        "characteristics",
        "class",
        "classes",
        "cluster",
        "clusters",
        "cohort",
        "cohorts",
        "component",
        "components",
        "compound",
        "compounds",
        "condition",
        "conditions",
        "construct",
        "constructs",
        "country",
        "countries",
        "covariate",
        "covariates",
        "criteria",
        "criterion",
        "dimension",
        "dimensions",
        "domain",
        "domains",
        "dose",
        "doses",
        "drug",
        "drugs",
        "effect",
        "effects",
        "endpoint",
        "endpoints",
        "estimate",
        "estimates",
        "factor",
        "factors",
        "feature",
        "features",
        "fit",
        "gene",
        "genes",
        "group",
        "groups",
        "id",
        "index",
        "indicator",
        "indicators",
        "indices",
        "item",
        "items",
        "label",
        "labels",
        "layer",
        "layers",
        "level",
        "levels",
        "measure",
        "measures",
        "method",
        "methods",
        "metric",
        "metrics",
        "model",
        "models",
        "name",
        "names",
        "no",
        "outcome",
        "outcomes",
        "parameter",
        "parameters",
        "participant",
        "participants",
        "patient",
        "patients",
        "period",
        "periods",
        "phase",
        "phases",
        "phenotype",
        "phenotypes",
        "predictor",
        "predictors",
        "profile",
        "profiles",
        "properties",
        "property",
        "question",
        "questions",
        "region",
        "regions",
        "response",
        "responses",
        "sample",
        "samples",
        "scale",
        "scales",
        "score",
        "scores",
        "site",
        "sites",
        "source",
        "sources",
        "species",
        "stage",
        "stages",
        "statistic",
        "statistics",
        "step",
        "steps",
        "strain",
        "strains",
        "studies",
        "study",
        "subject",
        "subjects",
        "subscale",
        "subscales",
        "target",
        "targets",
        "task",
        "tasks",
        "term",
        "terms",
        "test",
        "tests",
        "time",
        "timepoint",
        "timepoints",
        "trait",
        "traits",
        "treatment",
        "treatments",
        "type",
        "types",
        "unit",
        "units",
        "var",
        "variable",
        "variables",
        "wave",
        "waves",
        "year",
        "years",
    }
)
_STUB_TRAILING_PAREN_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]\s*$")
_STUB_WORD_SPLIT_RE = re.compile(r"[\s/\-]+")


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


def _is_round_dose(value: int) -> bool:
    """True for standard pharmacology/experimental dose values (1, 2, 3, 5, 10, 25, ...)."""
    if value <= 0 or value > 9999:
        return False
    reduced = value
    while reduced % 10 == 0:
        reduced //= 10
    return reduced in {1, 2, 3, 4, 5, 6, 8, 12, 15, 25, 75}


def _is_lookahead_label_run(values: Sequence[int]) -> bool:
    """Strict whole-number label check for bounded 1-row lookahead outside the header box.

    Accepts only:
    - a consecutive small-integer label sequence (``0 | 1 | 2``, ``1 | 2 | 3``, ``4 | 5 | 6``);
    - a strictly increasing calendar year block (``1990 | 2023``, ``2018 | 2019 | 2020``);
    - a supported dose-level progression (``0 | 1 | 3 | 10 | 30``, ``0 | 10 | 50``, ``1 | 10 | 100``).

    Rejects arbitrary rising data observations such as ``[1, 2, 4]`` or ``[120, 135]``.
    """
    if len(values) < 2:
        return False
    if all(b - a == 1 for a, b in pairwise(values)) and 0 <= values[0] <= 20 and values[-1] <= 30:
        return True
    if all(_is_year(v) for v in values) and all(a < b for a, b in pairwise(values)):
        return True
    if len(values) >= 3 and all(a < b for a, b in pairwise(values)):
        if values[0] == 0:
            tail = values[1:]
            return (
                tail[-1] >= 5
                and all(_is_round_dose(v) for v in tail)
                and all(b >= 1.5 * a for a, b in pairwise(tail))
            )
        return (
            values[-1] >= 10
            and all(_is_round_dose(v) for v in values)
            and all(b >= 2 * a for a, b in pairwise(values))
        )
    return False


def _is_header_like_stub(text: str) -> bool:
    """True when a col-0 stub is empty or recognizably a column-header label.

    Rejects person, subject, or observation labels such as ``"Alice"``, ``"Subject 1"``,
    ``"Group A"``, ``"Mean"``, ``"N"``, or ``"Incidence"``.
    """
    norm = _WS_RE.sub(" ", unicodedata.normalize("NFKC", str(text)).translate(_DASH_TRANS)).strip()
    if not norm:
        return True
    if (norm.startswith("(") and norm.endswith(")")) or (
        norm.startswith("[") and norm.endswith("]")
    ):
        return len(norm) <= _MAX_HEADER_CELL_CHARS
    if any(ch.isdigit() for ch in norm):
        return False
    cleaned = _STUB_TRAILING_PAREN_RE.sub("", norm).strip().rstrip(":.")
    if not cleaned:
        return True
    if cleaned == "#":
        return True
    parts = [part for part in _STUB_WORD_SPLIT_RE.split(cleaned) if part]
    if not parts or len(parts) > 3:
        return False
    if any(not part.isalpha() for part in parts):
        return False
    if len(parts) == 1:
        return parts[0].lower() in _HEADER_STUB_WORDS
    # Reject instance suffixes like "Group A" or "Subject B".
    if len(parts[-1]) == 1:
        return False
    if "/" in cleaned:
        return any(part.lower() in _HEADER_STUB_WORDS for part in parts)
    return parts[-1].lower() in _HEADER_STUB_WORDS


def _extract_lookahead_runs(
    row: Sequence[str],
    geom_spanned: Sequence[bool],
) -> list[list[tuple[int, int]]] | None:
    """Extract validated numeric label runs from *row* covered by geometric spanners."""
    runs: list[list[tuple[int, int]]] = [[]]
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
            runs[-1].append((value, idx))
        elif _YEAR_SPAN_RE.match(text) or not _is_numeric_cell(text):
            runs.append([])
        else:
            return None
    runs = [run for run in runs if run]
    if not runs:
        return None
    for run in runs:
        if not _is_lookahead_label_run([value for value, _ in run]):
            return None
        if not all(col < len(geom_spanned) and geom_spanned[col] for _value, col in run):
            return None
    return runs


def should_extend_header_lookahead(
    texts: Sequence[Sequence[str]],
    in_box: int,
    span_rects: Sequence[Span],
) -> bool:
    """Strictly bounded 1-row lookahead at ``in_box`` outside AE3-TL's header box.

    Returns ``True`` only when ALL of the following hold:
    - ``in_box > 0`` and at least one body row remains after ``in_box``;
    - no row span crosses the proposed header/body boundary ``in_box + 1``;
    - candidate row ``texts[in_box]`` is concise and its col-0 stub is empty or
      recognizably header-like (never a person/observation name like ``"Alice"``);
    - a genuine geometric column spanner on row ``in_box - 1`` covers every
      column of the candidate's constrained whole-number label sequence,
      repeated year block, or supported dose pattern;
    - the next aligned body row supplies independent numeric/data evidence
      whose distribution is distinct from the label row.
    """
    if in_box <= 0 or in_box >= len(texts) - 1:
        return False
    proposed_boundary = in_box + 1
    if any(r0 < proposed_boundary <= r1 for r0, r1, *_ in span_rects):
        return False
    cand = texts[in_box]
    if len(cand) < 3 or not _is_concise_header_row(cand) or not _is_header_like_stub(cand[0]):
        return False
    above = in_box - 1
    ncols = len(cand)
    geom_spanned = [
        any(
            r0 <= above <= r1 and c0 >= 1 and c0 < c1 and c0 <= c <= c1
            for r0, r1, c0, c1, _ in span_rects
        )
        for c in range(ncols)
    ]
    runs = _extract_lookahead_runs(cand, geom_spanned)
    if not runs:
        return False
    # Next aligned body row (allowing at most one pure section-heading divider row).
    next_row = texts[in_box + 1]
    if (
        next_row
        and next_row[0].strip()
        and not any(c.strip() for c in next_row[1:])
        and in_box + 2 < len(texts)
    ):
        next_row = texts[in_box + 2]
    label_cols = [col for run in runs for _val, col in run]
    next_in_cols = [
        next_row[col].strip() for col in label_cols if col < len(next_row) and next_row[col].strip()
    ]
    if len(next_in_cols) < max(1, (len(label_cols) + 1) // 2):
        return False
    value_hits = sum(
        1 for cell in next_in_cols if _is_numeric_cell(cell) or bool(_MARK_RE.fullmatch(cell))
    )
    if value_hits < max(1, (len(next_in_cols) + 1) // 2):
        return False
    if not any(_is_numeric_cell(cell) for cell in next_row[1:] if cell.strip()):
        return False
    # Independent distribution check: either the body row contains non-bare-integer
    # data (decimals, dashes, CIs, comparators, percentages) OR it does not itself
    # form another bare whole-number label run under the same spanner.
    has_non_bare_int = any(
        not _WHOLE_NUMBER_LABEL_RE.match(
            _WS_RE.sub(" ", unicodedata.normalize("NFKC", cell).translate(_DASH_TRANS)).strip()
        )
        for cell in next_in_cols
    )
    if has_non_bare_int:
        return True
    return _extract_lookahead_runs(next_row, geom_spanned) is None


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

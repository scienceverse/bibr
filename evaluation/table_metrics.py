"""Gold-free table extraction evaluator over bibr Schema v13 ``table[]`` exports.

Always reports BOTH:
- **Simple explanatory metrics**: table detection F1 & counts, exact row/col/
  shape/header-row match rates, normalized cell text F1, numeric cell F1
  (critical for scientific statistics), and raw LaTeX residue rate.
- **Advanced structural benchmarks**:
  - **TEDS** & **TEDS-Struct** (Zhong et al., ECCV 2020 / PubTabNet) via exact
    Zhang-Shasha tree edit distance over the table HTML DOM.
  - **GriTS-Topology** & **GriTS-Content** (Smock et al., 2022 / PubTables-1M)
    via factored 2D-LCS over canonicalized 2D cell grids.

No external dependencies beyond ``rapidfuzz`` and the Python standard library.
Accepts either HTML strings (``table[].html``), 2D cell arrays
(``table[].contents`` + ``table[].header_rows``), or full bibr export dicts.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from evaluation.stats import summarize_metric

# Independent per-family scorer version so table-scorer adjustments do not
# invalidate metadata compare_runs comparisons.
TABLE_METRICS_VERSION = 5

# ---------------------------------------------------------------------------
# Normalization & numeric / LaTeX residue detection
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
# Matches integers, grouped thousands (1,234 / 17,043,250 / 75,802.85 / 1.234,56),
# standard decimals (0.05 / 12,4), and leading-dot decimals (.85 / -.13).
_NUM_ATOM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?|\.\d+)"
_NUMERIC_CELL_RE = re.compile(
    rf"^[<>≤≥≈~±+\-−]?\s*{_NUM_ATOM}(?:\s*(?:%|×\s*10\^?[+\-−]?\d+|[eE][+\-−]?\d+|±\s*{_NUM_ATOM}))?(?:\s*[*†‡]+)?$"
)
_LATEX_RESIDUE_RE = re.compile(
    r"\\(?:text(?:bf|it|rm|tt)?|mathrm|mathbf|mathit|multicolumn|multirow|hline|cline|toprule|midrule|bottomrule|pm|leq|geq|times|cdot|alpha|beta|gamma|sigma|mu)\b"
    r"|\$[^$]{1,80}\$"
    r"|\\\\"
)
_TABLE_FRAGMENT_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_MULTIINDEX_TUPLE_RE = re.compile(
    r"^\(\s*(?:'[^']*'|\"[^\"]*\")(?:\s*,\s*(?:'[^']*'|\"[^\"]*\"))+\s*\)$"
)


def normalize_cell_text(text: str) -> str:
    """NFKC + collapse whitespace + normalize minus signs for fair cell scoring."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = cleaned.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    return _WS_RE.sub(" ", cleaned).strip()


def is_numeric_cell(text: str) -> bool:
    """True when a normalized cell primarily represents a numeric measurement."""
    norm = normalize_cell_text(text)
    if not norm:
        return False
    # Strip surrounding parentheses like "(0.04)" or "[12.3]"
    if (norm.startswith("(") and norm.endswith(")")) or (
        norm.startswith("[") and norm.endswith("]")
    ):
        norm = norm[1:-1].strip()
    return bool(_NUMERIC_CELL_RE.match(norm))


def has_latex_residue(text: str) -> bool:
    """True when a cell leaks raw LaTeX formatting commands instead of clean text."""
    return bool(text and _LATEX_RESIDUE_RE.search(text))


# ---------------------------------------------------------------------------
# Canonical Table Representation (DOM tree + 2D Grid)
# ---------------------------------------------------------------------------


@dataclass
class TableNode:
    tag: str
    text: str = ""
    rowspan: int = 1
    colspan: int = 1
    children: list[TableNode] = field(default_factory=list)


@dataclass(frozen=True)
class GridCell:
    row_start: int
    col_start: int
    rowspan: int
    colspan: int
    text: str
    is_header: bool


@dataclass(frozen=True)
class ParsedTable:
    root: TableNode
    grid: tuple[tuple[GridCell, ...], ...]
    n_rows: int
    n_cols: int
    header_rows: int
    caption: str = ""
    raw_cells: tuple[str, ...] = ()

    @property
    def non_empty_cells(self) -> list[str]:
        seen: set[tuple[int, int]] = set()
        out: list[str] = []
        for row in self.grid:
            for cell in row:
                key = (cell.row_start, cell.col_start)
                if key in seen:
                    continue
                seen.add(key)
                if cell.text:
                    out.append(cell.text)
        return out


class _HtmlTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[bool, list[tuple[str, int, int, str]]]] = []
        self._in_thead = False
        self._in_row = False
        self._cur_row: list[tuple[str, int, int, str]] = []
        self._in_cell = False
        self._cell_tag = "td"
        self._cell_rowspan = 1
        self._cell_colspan = 1
        self._cell_chunks: list[str] = []

    @staticmethod
    def _parse_span(attrs: list[tuple[str, str | None]], name: str) -> int:
        for k, v in attrs:
            if k.lower() == name and v is not None:
                try:
                    val = int(v.strip())
                    if val >= 1:
                        return min(val, 100)
                except ValueError:
                    pass
        return 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "thead":
            self._in_thead = True
        elif t == "tr":
            self._in_row = True
            self._cur_row = []
        elif t in ("td", "th"):
            if not self._in_row:
                self._in_row = True
                self._cur_row = []
            self._in_cell = True
            self._cell_tag = t
            self._cell_rowspan = self._parse_span(attrs, "rowspan")
            self._cell_colspan = self._parse_span(attrs, "colspan")
            self._cell_chunks = []
        elif t == "br" and self._in_cell:
            self._cell_chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "thead":
            self._in_thead = False
        elif t in ("td", "th") and self._in_cell:
            raw = "".join(self._cell_chunks)
            self._cur_row.append((self._cell_tag, self._cell_rowspan, self._cell_colspan, raw))
            self._in_cell = False
            self._cell_chunks = []
        elif t == "tr" and self._in_row:
            if self._in_cell:
                raw = "".join(self._cell_chunks)
                self._cur_row.append((self._cell_tag, self._cell_rowspan, self._cell_colspan, raw))
                self._in_cell = False
                self._cell_chunks = []
            if self._cur_row:
                is_hdr = self._in_thead or all(c[0] == "th" for c in self._cur_row)
                self.rows.append((is_hdr, self._cur_row))
            self._in_row = False
            self._cur_row = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_chunks.append(data)


def _rows_to_parsed_table(
    rows: list[tuple[bool, list[tuple[str, int, int, str]]]],
    *,
    header_rows_override: int | None = None,
    caption: str = "",
) -> ParsedTable:
    root = TableNode(tag="table")
    thead = TableNode(tag="thead")
    tbody = TableNode(tag="tbody")

    raw_cells: list[str] = []
    # Expand spans into a dense rectangular 2D grid.
    occupied: dict[tuple[int, int], GridCell] = {}
    max_row = 0
    max_col = 0
    leading_headers = 0
    in_leading_header = True

    for r_idx, (is_hdr_row, cells) in enumerate(rows):
        if header_rows_override is not None:
            is_hdr_row = r_idx < header_rows_override
        if is_hdr_row and in_leading_header:
            leading_headers += 1
        else:
            in_leading_header = False

        tr = TableNode(tag="tr")
        col = 0
        for tag, rspan, cspan, raw_text in cells:
            while (r_idx, col) in occupied:
                col += 1
            raw_cells.append(raw_text)
            norm = normalize_cell_text(raw_text)
            cell_tag = "th" if (is_hdr_row or tag == "th") else "td"
            tr.children.append(TableNode(tag=cell_tag, text=norm, rowspan=rspan, colspan=cspan))
            gcell = GridCell(
                row_start=r_idx,
                col_start=col,
                rowspan=rspan,
                colspan=cspan,
                text=norm,
                is_header=(cell_tag == "th"),
            )
            for rr in range(r_idx, r_idx + rspan):
                for cc in range(col, col + cspan):
                    occupied[(rr, cc)] = gcell
                    max_row = max(max_row, rr + 1)
                    max_col = max(max_col, cc + 1)
            col += cspan

        if is_hdr_row:
            thead.children.append(tr)
        else:
            tbody.children.append(tr)

    if thead.children:
        root.children.append(thead)
    if tbody.children:
        root.children.append(tbody)

    grid_rows: list[tuple[GridCell, ...]] = []
    for r in range(max_row):
        row_cells: list[GridCell] = []
        for c in range(max_col):
            cell = occupied.get((r, c))
            if cell is None:
                cell = GridCell(r, c, 1, 1, "", r < leading_headers)
            row_cells.append(cell)
        grid_rows.append(tuple(row_cells))

    hdr_count = header_rows_override if header_rows_override is not None else leading_headers
    return ParsedTable(
        root=root,
        grid=tuple(grid_rows),
        n_rows=max_row,
        n_cols=max_col,
        header_rows=hdr_count,
        caption=normalize_cell_text(caption),
        raw_cells=tuple(raw_cells),
    )


def _parse_html_rows(
    html: str,
) -> list[tuple[bool, list[tuple[str, int, int, str]]]]:
    """Parse HTML markup into logical rows, merging Schema v13 multi-``<table>`` continuations.

    When *html* contains multiple ``<table>...</table>`` fragments (one per printed
    page), fragment 0 contributes its header and body rows, and each subsequent
    fragment strips genuine leading ``<thead>`` / all-``<th>`` header rows before
    appending its remaining rows as body rows. Headerless continuation pieces
    (no ``<thead>`` / ``<th>`` header rows) preserve all of their rows intact so a
    legitimate repeated first data row is never discarded.
    """
    fragments = _TABLE_FRAGMENT_RE.findall(html)
    if len(fragments) < 2:
        parser = _HtmlTableParser()
        parser.feed(html)
        parser.close()
        return parser.rows

    piece_rows: list[list[tuple[bool, list[tuple[str, int, int, str]]]]] = []
    for frag in fragments:
        parser = _HtmlTableParser()
        parser.feed(frag)
        parser.close()
        if parser.rows:
            piece_rows.append(parser.rows)
    if not piece_rows:
        return []
    if len(piece_rows) == 1:
        return piece_rows[0]

    first_rows = piece_rows[0]
    merged: list[tuple[bool, list[tuple[str, int, int, str]]]] = list(first_rows)
    for frag_rows in piece_rows[1:]:
        frag_hdr = 0
        for is_hdr, _ in frag_rows:
            if is_hdr:
                frag_hdr += 1
            else:
                break
        body_rows = frag_rows[frag_hdr:] if frag_hdr > 0 else frag_rows
        for _is_hdr, cells in body_rows:
            merged.append(
                (
                    False,
                    [
                        ("td" if tag == "th" else tag, rspan, cspan, raw)
                        for tag, rspan, cspan, raw in cells
                    ],
                )
            )
    return merged


def parse_table(table: str | Mapping[str, Any]) -> ParsedTable:
    """Parse an HTML string or Schema 13 ``table[]`` dict into a ``ParsedTable``."""
    if isinstance(table, str):
        return _rows_to_parsed_table(_parse_html_rows(table))

    caption = str(table.get("caption") or "")
    header_rows_val = table.get("header_rows")
    header_override = (
        int(header_rows_val)
        if isinstance(header_rows_val, int) and not isinstance(header_rows_val, bool)
        else None
    )

    html = table.get("html")
    if isinstance(html, str) and "<tr" in html.lower():
        parsed_rows = _parse_html_rows(html)
        if parsed_rows:
            return _rows_to_parsed_table(
                parsed_rows, header_rows_override=header_override, caption=caption
            )

    contents = table.get("contents") or []
    rows: list[tuple[bool, list[tuple[str, int, int, str]]]] = []
    # Per Schema v13 TableExport, ``contents`` flattens multi-row HTML headers
    # into a single header row ``contents[0]``; only an explicit ``header_rows == 0``
    # denotes an unheaded contents grid.
    hdr_n = 0 if header_override == 0 else (1 if contents else 0)
    for r_idx, row in enumerate(contents):
        if not isinstance(row, Sequence) or isinstance(row, str):
            continue
        is_hdr = r_idx < hdr_n
        tag = "th" if is_hdr else "td"
        rows.append((is_hdr, [(tag, 1, 1, "" if c is None else str(c)) for c in row]))
    return _rows_to_parsed_table(rows, header_rows_override=hdr_n, caption=caption)


# ---------------------------------------------------------------------------
# TEDS (Zhang-Shasha Tree Edit Distance)
# ---------------------------------------------------------------------------

_MAX_TEDS_NODES = 600


def _postorder_index(root: TableNode) -> tuple[list[TableNode], list[int], list[int]]:
    """Return (postorder nodes, leftmost-leaf index per node, keyroots)."""
    nodes: list[TableNode] = []
    lmost: list[int] = []

    def dfs(node: TableNode) -> int:
        if not node.children:
            idx = len(nodes)
            nodes.append(node)
            lmost.append(idx)
            return idx
        first_leaf = -1
        for child in node.children:
            leaf = dfs(child)
            if first_leaf < 0:
                first_leaf = leaf
        nodes.append(node)
        lmost.append(first_leaf)
        return first_leaf

    dfs(root)
    # Keyroots: root + every node with a left sibling (distinct lmost values, rightmost owner).
    by_lmost: dict[int, int] = {}
    for i, lm in enumerate(lmost):
        by_lmost[lm] = i
    keyroots = sorted(by_lmost.values())
    return nodes, lmost, keyroots


def _node_rename_cost(a: TableNode, b: TableNode, *, structure_only: bool) -> float:
    if a.tag != b.tag:
        return 1.0
    if a.tag in ("td", "th"):
        if a.rowspan != b.rowspan or a.colspan != b.colspan:
            return 1.0
        if structure_only or a.text == b.text:
            return 0.0
        if not a.text or not b.text:
            return 1.0
        return 1.0 - Levenshtein.normalized_similarity(a.text, b.text)
    return 0.0


def _teds_row_fallback(pred: ParsedTable, gold: ParsedTable, *, structure_only: bool) -> float:
    """Bounded-memory fallback for giant tables exceeding ``_MAX_TEDS_NODES``."""
    r1, r2 = pred.n_rows, gold.n_rows
    if r1 == 0 and r2 == 0:
        return 1.0
    if r1 == 0 or r2 == 0:
        return 0.0
    sim_total = 0.0
    for r in range(min(r1, r2)):
        c1, c2 = pred.n_cols, gold.n_cols
        row_sim = 0.0
        for c in range(min(c1, c2)):
            a = pred.grid[r][c]
            b = gold.grid[r][c]
            if structure_only:
                row_sim += 1.0 if (a.rowspan == b.rowspan and a.colspan == b.colspan) else 0.0
            else:
                row_sim += (
                    1.0
                    if not a.text and not b.text
                    else Levenshtein.normalized_similarity(a.text, b.text)
                )
        sim_total += row_sim / max(c1, c2, 1)
    return max(0.0, min(1.0, sim_total / max(r1, r2)))


def teds_score(pred: ParsedTable, gold: ParsedTable, *, structure_only: bool = False) -> float:
    """Tree-Edit-Distance-based Similarity (Zhong et al., 2020) in [0, 1]."""
    nodes1, l1, kr1 = _postorder_index(pred.root)
    nodes2, l2, kr2 = _postorder_index(gold.root)
    n1, n2 = len(nodes1), len(nodes2)
    if n1 == 0 and n2 == 0:
        return 1.0
    if n1 == 0 or n2 == 0:
        return 0.0
    if max(n1, n2) > _MAX_TEDS_NODES:
        return _teds_row_fallback(pred, gold, structure_only=structure_only)

    treedist = [[0.0] * n2 for _ in range(n1)]

    for x in kr1:
        lx = l1[x]
        m = x - lx + 1
        nx = nodes1[x]
        for y in kr2:
            ly = l2[y]
            n = y - ly + 1
            if m == 1 and n == 1:
                treedist[x][y] = _node_rename_cost(nx, nodes2[y], structure_only=structure_only)
                continue
            fd = [[0.0] * (n + 1) for _ in range(m + 1)]
            for i in range(1, m + 1):
                fd[i][0] = float(i)
            for j in range(1, n + 1):
                fd[0][j] = float(j)
            for i in range(1, m + 1):
                ni = lx + i - 1
                li = l1[ni]
                node_i = nodes1[ni]
                fd_i = fd[i]
                fd_im1 = fd[i - 1]
                td_ni = treedist[ni]
                for j in range(1, n + 1):
                    nj = ly + j - 1
                    lj = l2[nj]
                    if li == lx and lj == ly:
                        cost = _node_rename_cost(node_i, nodes2[nj], structure_only=structure_only)
                        v1 = fd_im1[j] + 1.0
                        v2 = fd_i[j - 1] + 1.0
                        v3 = fd_im1[j - 1] + cost
                        val = v1 if v1 < v2 else v2
                        if v3 < val:
                            val = v3
                        fd_i[j] = val
                        td_ni[nj] = val
                    else:
                        v1 = fd_im1[j] + 1.0
                        v2 = fd_i[j - 1] + 1.0
                        v3 = fd[li - lx][lj - ly] + td_ni[nj]
                        val = v1 if v1 < v2 else v2
                        if v3 < val:
                            val = v3
                        fd_i[j] = val

    dist = treedist[n1 - 1][n2 - 1]
    return max(0.0, min(1.0, 1.0 - dist / max(n1, n2)))


# ---------------------------------------------------------------------------
# GriTS (Grid Table Similarity — Topology & Content)
# ---------------------------------------------------------------------------


def _cell_rel_bbox_iou(a: GridCell, ra: int, ca: int, b: GridCell, rb: int, cb: int) -> float:
    """Relative bounding-box IoU of cells ``a`` and ``b`` anchored at ``(ra, ca)``/``(rb, cb)``."""
    ax0 = a.col_start - ca
    ay0 = a.row_start - ra
    ax1 = ax0 + a.colspan
    ay1 = ay0 + a.rowspan

    bx0 = b.col_start - cb
    by0 = b.row_start - rb
    bx1 = bx0 + b.colspan
    by1 = by0 + b.rowspan

    ix = max(0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = a.rowspan * a.colspan + b.rowspan * b.colspan - inter
    return inter / union if union > 0 else 0.0


_MAX_GRITS_OPS = 500_000


def _row_lcs_score(
    row_a: tuple[GridCell, ...],
    ra: int,
    row_b: tuple[GridCell, ...],
    rb: int,
    *,
    mode: str,
) -> float:
    ca_n = len(row_a)
    cb_n = len(row_b)
    if ca_n == 0 or cb_n == 0:
        return 0.0
    prev = [0.0] * (cb_n + 1)
    for ca in range(1, ca_n + 1):
        curr = [0.0] * (cb_n + 1)
        cell_a = row_a[ca - 1]
        a_txt = cell_a.text
        for cb in range(1, cb_n + 1):
            cell_b = row_b[cb - 1]
            if mode == "topology":
                sim = _cell_rel_bbox_iou(cell_a, ra, ca - 1, cell_b, rb, cb - 1)
            else:
                b_txt = cell_b.text
                if a_txt == b_txt:
                    sim = 1.0
                elif not a_txt or not b_txt:
                    sim = 0.0
                else:
                    sim = Levenshtein.normalized_similarity(a_txt, b_txt)
            v1 = prev[cb]
            v2 = curr[cb - 1]
            v3 = prev[cb - 1] + sim
            val = v1 if v1 > v2 else v2
            curr[cb] = v3 if v3 > val else val
        prev = curr
    return prev[cb_n]


def grits_score(pred: ParsedTable, gold: ParsedTable, *, mode: str = "topology") -> float:
    """Factored 2D-LCS Grid Table Similarity (Smock et al., 2022) in [0, 1].

    ``mode="topology"`` computes GriTS-Top; ``mode="content"`` computes GriTS-Con.
    Uses exact factored 2D-LCS up to ``_MAX_GRITS_OPS`` cell-pair comparisons and
    falls back to banded row alignment for giant multi-page tables.
    """
    r1, c1 = pred.n_rows, pred.n_cols
    r2, c2 = gold.n_rows, gold.n_cols
    if r1 == 0 and r2 == 0:
        return 1.0
    if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
        return 0.0

    use_band = (r1 * r2 * c1 * c2) > _MAX_GRITS_OPS
    band = max(16, abs(r1 - r2) + 16) if use_band else max(r1, r2)

    prev = [0.0] * (r2 + 1)
    for i in range(1, r1 + 1):
        curr = [0.0] * (r2 + 1)
        if use_band:
            j_lo = max(1, i - band)
            j_hi = min(r2, i + band)
            for j in range(1, j_lo):
                curr[j] = prev[j]
        else:
            j_lo, j_hi = 1, r2
        row_a = pred.grid[i - 1]
        for j in range(j_lo, j_hi + 1):
            row_sim = _row_lcs_score(row_a, i - 1, gold.grid[j - 1], j - 1, mode=mode)
            v1 = prev[j]
            v2 = curr[j - 1]
            v3 = prev[j - 1] + row_sim
            val = v1 if v1 > v2 else v2
            curr[j] = v3 if v3 > val else val
        if use_band:
            for j in range(j_hi + 1, r2 + 1):
                curr[j] = curr[j - 1] if curr[j - 1] > prev[j] else prev[j]
        prev = curr

    matched_sim = prev[r2]
    precision = matched_sim / (r1 * c1)
    recall = matched_sim / (r2 * c2)
    if precision + recall == 0.0:
        return 0.0
    return max(0.0, min(1.0, 2.0 * precision * recall / (precision + recall)))


# ---------------------------------------------------------------------------
# Simple cell-multiset & pair scoring
# ---------------------------------------------------------------------------


def _multiset_prf(
    pred_items: list[str], gold_items: list[str]
) -> tuple[float | None, float | None, float | None]:
    if not pred_items and not gold_items:
        return (None, None, None)
    if not gold_items:
        return (0.0, None, 0.0)
    if not pred_items:
        return (0.0, 0.0, 0.0)
    pc = Counter(pred_items)
    gc = Counter(gold_items)
    tp = sum((pc & gc).values())
    p = tp / len(pred_items)
    r = tp / len(gold_items)
    f1 = 0.0 if (p + r) == 0 else 2.0 * p * r / (p + r)
    return (p, r, f1)


def score_table_pair(
    pred: ParsedTable | str | Mapping[str, Any], gold: ParsedTable | str | Mapping[str, Any]
) -> dict[str, Any]:
    """Score one matched (predicted, gold) table pair with simple + advanced metrics."""
    pt = pred if isinstance(pred, ParsedTable) else parse_table(pred)
    gt = gold if isinstance(gold, ParsedTable) else parse_table(gold)

    pred_cells = pt.non_empty_cells
    gold_cells = gt.non_empty_cells
    cell_p, cell_r, cell_f1 = _multiset_prf(
        [c.casefold() for c in pred_cells], [c.casefold() for c in gold_cells]
    )

    pred_nums = [c.casefold() for c in pred_cells if is_numeric_cell(c)]
    gold_nums = [c.casefold() for c in gold_cells if is_numeric_cell(c)]
    num_p, num_r, num_f1 = _multiset_prf(pred_nums, gold_nums)

    non_empty_raw = [c for c in pt.raw_cells if c and c.strip()]
    latex_hits = sum(1 for c in non_empty_raw if has_latex_residue(c))
    latex_rate = latex_hits / len(non_empty_raw) if non_empty_raw else 0.0

    row_exact = 1.0 if pt.n_rows == gt.n_rows else 0.0
    col_exact = 1.0 if pt.n_cols == gt.n_cols else 0.0
    shape_exact = 1.0 if (pt.n_rows == gt.n_rows and pt.n_cols == gt.n_cols) else 0.0
    hdr_exact = 1.0 if pt.header_rows == gt.header_rows else 0.0

    return {
        # Simple human-explanatory metrics
        "pred_rows": pt.n_rows,
        "gold_rows": gt.n_rows,
        "pred_cols": pt.n_cols,
        "gold_cols": gt.n_cols,
        "exact_row_count_acc": row_exact,
        "exact_col_count_acc": col_exact,
        "exact_shape_acc": shape_exact,
        "header_rows_exact_acc": hdr_exact,
        "cell_text_precision": cell_p,
        "cell_text_recall": cell_r,
        "cell_text_f1": cell_f1,
        "numeric_cell_precision": num_p,
        "numeric_cell_recall": num_r,
        "numeric_cell_f1": num_f1,
        "latex_residue_rate": latex_rate,
        # Advanced structural metrics
        "teds": teds_score(pt, gt, structure_only=False),
        "teds_struct": teds_score(pt, gt, structure_only=True),
        "grits_top": grits_score(pt, gt, mode="topology"),
        "grits_con": grits_score(pt, gt, mode="content"),
    }


# Keep numeric tokens atomic (do not split "0.12" into "0" and "12").
_ATOMIC_TOKEN_RE = re.compile(r"[+-]?\d+(?:[.,]\d+)*(?:%|e[+-]?\d+)?|[^\W\d_]+", re.IGNORECASE)
_PLACEHOLDER_TOKENS = frozenset({"-", "na", "n/a", "ns", "nd"})
# Preserve hierarchical labels ("3.1" != "3.2") as well as alphanumeric/Roman labels.
_CAPTION_TABLE_NUM_RE = re.compile(
    r"\b(?:supplementary\s+|appendix\s+)?(?:table|tab|tabelle|tabla|tableau)\.?\s*"
    r"([A-Z]?\d+(?:\.\d+)*[A-Z]?|[IVX]+)\b",
    re.IGNORECASE,
)
_CAPTION_PREFIX_RE = re.compile(
    r"^\s*(?:supplementary\s+|appendix\s+)?(?:table|tab|tabelle|tabla|tableau)\.?\s*"
    r"(?:[A-Z]?\d+(?:\.\d+)*[A-Z]?|[IVX]+)?\s*(?:[:.\-—–]\s*)?",
    re.IGNORECASE,
)


def _caption_table_number(caption: str) -> str | None:
    if not caption:
        return None
    m = _CAPTION_TABLE_NUM_RE.search(caption)
    return m.group(1).upper() if m else None


def _caption_body(caption: str) -> str:
    """Strip bare table-label prefix ("Table 1.") so generic labels alone never drive matching."""
    if not caption:
        return ""
    return _CAPTION_PREFIX_RE.sub("", caption).strip().casefold()


def _atomic_cell_tokens(cells: Sequence[str]) -> list[str]:
    out: list[str] = []
    for cell in cells:
        for tok in _ATOMIC_TOKEN_RE.findall(cell):
            if tok not in _PLACEHOLDER_TOKENS:
                out.append(tok)
    return out


def _table_match_affinity(pred: ParsedTable, gold: ParsedTable) -> float:
    """Fast affinity in [0, 1] for bipartite table matching within one paper.

    Forbids shape-only matching when content overlap is absent or negligible, keeps numeric
    tokens atomic (preventing false matches on shared leading zeros in decimals), preserves
    hierarchical table numbers ("3.1" != "3.2"), and excludes bare generic labels ("Table 1")
    from standalone caption matching.
    """
    pred_cells = [c.casefold() for c in pred.non_empty_cells]
    gold_cells = [c.casefold() for c in gold.non_empty_cells]
    _, _, cell_f1 = _multiset_prf(pred_cells, gold_cells)

    pred_tokens = _atomic_cell_tokens(pred_cells)
    gold_tokens = _atomic_cell_tokens(gold_cells)
    _, _, token_f1 = _multiset_prf(pred_tokens, gold_tokens)
    content_sim = max(cell_f1 or 0.0, 0.8 * (token_f1 or 0.0))

    pred_body = _caption_body(pred.caption)
    gold_body = _caption_body(gold.caption)
    substantive_bodies = (
        len(pred_body) >= 12
        and len(gold_body) >= 12
        and len(pred_body.split()) >= 2
        and len(gold_body.split()) >= 2
    )
    cap_sim = (
        Levenshtein.normalized_similarity(pred_body, gold_body) if pred_body and gold_body else None
    )
    pred_num = _caption_table_number(pred.caption)
    gold_num = _caption_table_number(gold.caption)
    conflicting_caption_num = bool(pred_num and gold_num and pred_num != gold_num)

    shape_sim = 0.0
    if max(pred.n_rows, gold.n_rows) > 0 and max(pred.n_cols, gold.n_cols) > 0:
        r_ratio = min(pred.n_rows, gold.n_rows) / max(pred.n_rows, gold.n_rows)
        c_ratio = min(pred.n_cols, gold.n_cols) / max(pred.n_cols, gold.n_cols)
        shape_sim = 0.5 * (r_ratio + c_ratio)

    # Without meaningful content support, only a strong non-conflicting substantive caption body
    # (never a bare "Table 1" label) may align tables.
    if content_sim < 0.05:
        if (
            substantive_bodies
            and cap_sim is not None
            and cap_sim >= 0.75
            and not conflicting_caption_num
        ):
            return 0.5 * cap_sim
        return 0.0

    # Scale shape contribution by content support so tiny accidental overlap + shape cannot clear
    # the matching threshold on its own.
    content_support = min(1.0, content_sim / 0.25)
    # Conflicting explicit table numbers MUST penalize (never renormalize weights above a matching
    # label, which would swap twin tables such as "Table 2" vs "Table 3").
    if conflicting_caption_num:
        return 0.5 * (0.65 * content_sim + 0.15 * shape_sim * content_support)
    if pred_num and gold_num and pred_num == gold_num:
        if cap_sim is not None:
            return (
                0.60 * content_sim
                + 0.15 * content_support
                + 0.15 * cap_sim * content_support
                + 0.10 * shape_sim * content_support
            )
        return 0.70 * content_sim + 0.15 * content_support + 0.15 * shape_sim * content_support
    if cap_sim is not None:
        return (
            0.65 * content_sim
            + 0.20 * cap_sim * content_support
            + 0.15 * shape_sim * content_support
        )
    return 0.85 * content_sim + 0.15 * shape_sim * content_support


def _max_weight_bipartite_match(
    n_gold: int,
    n_pred: int,
    scored_pairs: Sequence[tuple[float, int, int]],
) -> list[tuple[int, int]]:
    """Exact maximum-weight partial one-to-one bipartite matching (Kuhn-Munkres / Hungarian).

    Every gold table may either match one admissible predicted table (weight > 0) or stay
    unmatched (weight = 0). Ties break deterministically toward smaller indices.
    """
    if n_gold == 0 or n_pred == 0 or not scored_pairs:
        return []
    weights: dict[tuple[int, int], float] = {}
    for w, gi, pi in scored_pairs:
        if w > weights.get((gi, pi), 0.0):
            weights[(gi, pi)] = w

    # Columns 0..n_pred-1 are real predictions; columns n_pred..n_pred+n_gold-1 are unmatched slots.
    n_cols = n_pred + n_gold
    big = 1e9
    cost: list[list[float]] = []
    for gi in range(n_gold):
        row = [big] * n_cols
        for pi in range(n_pred):
            edge_w = weights.get((gi, pi))
            if edge_w is not None:
                row[pi] = -edge_w + (gi * 1e-12 + pi * 1e-15)
        for dj in range(n_gold):
            row[n_pred + dj] = 0.0
        cost.append(row)

    u = [0.0] * (n_gold + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_gold + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    matched: list[tuple[int, int]] = []
    for j in range(1, n_pred + 1):
        if p[j] > 0:
            gi = p[j] - 1
            pi = j - 1
            if (gi, pi) in weights:
                matched.append((gi, pi))
    matched.sort()
    return matched


def has_multiindex_tuple_header(headers: Sequence[Any]) -> bool:
    """True when any header cell looks like a stringified pandas MultiIndex tuple."""
    return any(_MULTIINDEX_TUPLE_RE.match(str(c).strip()) for c in headers)


def check_html_contents_consistency(table: Mapping[str, Any]) -> dict[str, Any] | None:
    """Verify that a Schema v13 ``table[]`` dict's ``html`` and ``contents`` agree.

    Returns ``None`` when the dict lacks either HTML markup or a non-empty
    ``contents`` 2D array. Otherwise checks column count, body row count
    (respecting multi-row ``<thead>`` flattened into ``contents[0]`` and
    multi-``<table>`` continued tables), body cell multiset F1, optional
    ``header_rows`` agreement, and absence of stringified pandas MultiIndex
    tuple headers.
    """
    if not isinstance(table, Mapping):
        return None
    html = table.get("html")
    raw_contents = table.get("contents")
    if not isinstance(html, str) or "<tr" not in html.lower():
        return None
    if not isinstance(raw_contents, Sequence) or isinstance(raw_contents, str):
        return None
    contents_rows = [
        ["" if c is None else str(c) for c in row]
        for row in raw_contents
        if isinstance(row, Sequence) and not isinstance(row, str)
    ]
    if not contents_rows:
        return None

    fragments = _TABLE_FRAGMENT_RE.findall(html)
    if len(fragments) >= 2:
        pieces = [parse_table(frag) for frag in fragments]
        pieces = [p for p in pieces if p.n_rows > 0 and p.n_cols > 0]
    else:
        parsed = parse_table(html)
        pieces = [parsed] if (parsed.n_rows > 0 and parsed.n_cols > 0) else []
    if not pieces:
        return None

    first = pieces[0]
    html_cols = max(p.n_cols for p in pieces)
    explicit_hdr = table.get("header_rows")
    if first.header_rows > 0:
        first_hdr_n = first.header_rows
        contents_hdr_n = 1
    elif isinstance(explicit_hdr, int) and not isinstance(explicit_hdr, bool) and explicit_hdr == 0:
        first_hdr_n = 0
        contents_hdr_n = 0
    else:
        first_hdr_n = 1
        contents_hdr_n = 1

    def _pad_html_row(row: tuple[GridCell, ...], width: int) -> tuple[GridCell, ...]:
        if len(row) >= width:
            return row
        r_idx = row[0].row_start if row else 0
        return row + tuple(GridCell(r_idx, c, 1, 1, "", False) for c in range(len(row), width))

    html_body_rows_list: list[tuple[GridCell, ...]] = [
        _pad_html_row(row, html_cols) for row in first.grid[first_hdr_n:]
    ]
    for piece in pieces[1:]:
        piece_body = piece.grid[piece.header_rows :] if piece.header_rows > 0 else piece.grid
        html_body_rows_list.extend(_pad_html_row(row, html_cols) for row in piece_body)

    contents_body_rows_list = contents_rows[contents_hdr_n:]
    html_body_rows = len(html_body_rows_list)
    contents_body_rows = len(contents_body_rows_list)
    contents_cols = len(contents_rows[0])

    cols_match = all(len(r) == html_cols for r in contents_rows)
    body_rows_match = contents_body_rows == html_body_rows

    html_body_cells = [
        cell.text.casefold() for row in html_body_rows_list for cell in row if cell.text
    ]
    contents_body_cells = [
        norm.casefold()
        for row in contents_body_rows_list
        for cell in row
        if (norm := normalize_cell_text(cell))
    ]
    if not html_body_cells and not contents_body_cells:
        body_cell_f1: float | None = 1.0
    else:
        _, _, body_cell_f1 = _multiset_prf(contents_body_cells, html_body_cells)

    # Row-positional cell equality catches row/column swaps (e.g. ".05" <-> ".02"
    # swapped across rows) that a flat cell multiset F1 misses.
    positional_total = 0
    positional_matches = 0
    if cols_match and body_rows_match:
        for html_row, cont_row in zip(html_body_rows_list, contents_body_rows_list, strict=True):
            for h_cell, c_raw in zip(html_row, cont_row, strict=True):
                h_norm = h_cell.text.casefold()
                c_norm = normalize_cell_text(c_raw).casefold()
                if h_norm or c_norm:
                    positional_total += 1
                    if h_norm == c_norm:
                        positional_matches += 1
        body_cell_pos_acc: float | None = (
            1.0 if positional_total == 0 else positional_matches / positional_total
        )
        positional_exact = positional_matches == positional_total
    else:
        body_cell_pos_acc = 0.0 if (html_body_cells or contents_body_cells) else 1.0
        positional_exact = positional_total == 0 and not (html_body_cells or contents_body_cells)

    if isinstance(explicit_hdr, int) and not isinstance(explicit_hdr, bool):
        if first.header_rows > 0:
            header_rows_match = explicit_hdr == first.header_rows
        else:
            header_rows_match = explicit_hdr in (0, 1)
    else:
        header_rows_match = True
    tuple_hdr = has_multiindex_tuple_header(contents_rows[0])

    consistent = bool(
        cols_match
        and body_rows_match
        and header_rows_match
        and not tuple_hdr
        and (body_cell_f1 is None or body_cell_f1 >= 0.99)
        and positional_exact
    )
    return {
        "consistent": 1.0 if consistent else 0.0,
        "cols_match": 1.0 if cols_match else 0.0,
        "body_rows_match": 1.0 if body_rows_match else 0.0,
        "header_rows_match": 1.0 if header_rows_match else 0.0,
        "body_cell_f1": round(body_cell_f1, 4) if body_cell_f1 is not None else None,
        "body_cell_positional_acc": (
            round(body_cell_pos_acc, 4) if body_cell_pos_acc is not None else None
        ),
        "has_multiindex_tuple_header": 1.0 if tuple_hdr else 0.0,
        "html_cols": html_cols,
        "contents_cols": contents_cols,
        "html_body_rows": html_body_rows,
        "contents_body_rows": contents_body_rows,
        "html_header_rows": first.header_rows,
    }


def score_paper_tables(
    pred_tables: Sequence[str | Mapping[str, Any]],
    gold_tables: Sequence[str | Mapping[str, Any]],
    *,
    min_match_affinity: float = 0.15,
) -> dict[str, Any]:
    """Match and score all tables in one paper (simple + advanced metrics)."""
    pts = [parse_table(t) for t in pred_tables]
    gts = [parse_table(t) for t in gold_tables]
    n_pred = len(pts)
    n_gold = len(gts)

    consistency_by_pred: list[dict[str, Any] | None] = [
        check_html_contents_consistency(t) if isinstance(t, Mapping) else None for t in pred_tables
    ]
    checked_consistency = [c for c in consistency_by_pred if c is not None]
    n_checked = len(checked_consistency)
    consistency_rate = (
        sum(c["consistent"] for c in checked_consistency) / n_checked if n_checked else None
    )
    tuple_hdr_rate = (
        sum(c["has_multiindex_tuple_header"] for c in checked_consistency) / n_checked
        if n_checked
        else None
    )

    if n_pred == 0 and n_gold == 0:
        return {
            "n_pred_tables": 0,
            "n_gold_tables": 0,
            "n_matched_tables": 0,
            "tables_found_precision": None,
            "tables_found_recall": None,
            "tables_found_f1": None,
            "n_html_contents_checked": 0,
            "html_contents_consistency_rate": None,
            "multiindex_tuple_header_rate": None,
            "html_contents_checks": [],
            "matched_pairs": [],
            "teds": None,
            "teds_e2e": None,
            "teds_matched": None,
            "teds_struct": None,
            "teds_struct_matched": None,
            "grits_top": None,
            "grits_top_matched": None,
            "grits_con": None,
            "grits_con_matched": None,
        }

    scored_pairs: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gts):
        for pi, pt in enumerate(pts):
            aff = _table_match_affinity(pt, gt)
            if aff >= min_match_affinity:
                scored_pairs.append((aff, gi, pi))
    matched = _max_weight_bipartite_match(n_gold, n_pred, scored_pairs)
    tp = len(matched)
    det_p = tp / n_pred if n_pred else 0.0
    det_r = tp / n_gold if n_gold else 0.0
    det_f1 = 0.0 if (det_p + det_r) == 0.0 else 2.0 * det_p * det_r / (det_p + det_r)

    pair_scores = []
    for gi, pi in matched:
        row = {"gold_idx": gi, "pred_idx": pi, **score_table_pair(pts[pi], gts[gi])}
        chk = consistency_by_pred[pi]
        row["html_contents_consistent"] = chk["consistent"] if chk is not None else None
        row["multiindex_tuple_header"] = (
            chk["has_multiindex_tuple_header"] if chk is not None else None
        )
        pair_scores.append(row)

    def _matched_mean(key: str) -> float | None:
        vals = [float(p[key]) for p in pair_scores if p.get(key) is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def _e2e_f1_score(key: str) -> float:
        total = sum(float(p[key]) for p in pair_scores if p.get(key) is not None)
        return (2.0 * total) / (n_gold + n_pred)

    out: dict[str, Any] = {
        "n_pred_tables": n_pred,
        "n_gold_tables": n_gold,
        "n_matched_tables": tp,
        "tables_found_precision": det_p if n_pred > 0 else (0.0 if n_gold > 0 else None),
        "tables_found_recall": det_r if n_gold > 0 else None,
        "tables_found_f1": det_f1,
        "n_html_contents_checked": n_checked,
        "html_contents_consistency_rate": consistency_rate,
        "multiindex_tuple_header_rate": tuple_hdr_rate,
        "html_contents_checks": [c for c in consistency_by_pred if c is not None],
        "matched_pairs": pair_scores,
    }
    for key in (
        "exact_row_count_acc",
        "exact_col_count_acc",
        "exact_shape_acc",
        "header_rows_exact_acc",
        "cell_text_f1",
        "numeric_cell_f1",
        "latex_residue_rate",
    ):
        val = _matched_mean(key)
        out[key] = 0.0 if (val is None and n_gold > 0 and tp == 0) else val

    # Report BOTH conditional matched-only metrics (kept as ``teds``/``grits_*`` for compatibility
    # with downstream compare_release.py matched-mean checks) AND explicit end-to-end F1-weighted
    # metrics (``*_e2e`` = 2 * sum(score) / (|G| + |P|)).
    for key in ("teds", "teds_struct", "grits_top", "grits_con"):
        matched_val = _matched_mean(key)
        out[f"{key}_matched"] = matched_val
        out[key] = 0.0 if (matched_val is None and n_gold > 0 and tp == 0) else matched_val
        out[f"{key}_e2e"] = _e2e_f1_score(key)
    return out


def evaluate_table_exports(
    pred_dir: Path,
    gold_dir: Path,
    *,
    ids: set[str] | None = None,
    planned_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate table extraction across the full planned cohort of gold JSONs.

    When ``planned_ids`` is supplied, evaluation starts from that explicit manifest:
    missing gold files raise ``FileNotFoundError`` instead of silently disappearing,
    missing or invalid prediction files are scored as empty exports, and unexpected
    prediction files are recorded in ``unexpected_pred_ids``.

    Reports unambiguous corpus-micro end-to-end metrics (``teds_e2e_corpus`` /
    ``teds_e2e = 2 * S / (G + P)``), paper-averaged macro end-to-end metrics
    (``teds_e2e_macro``), and conditional matched-only metrics (``teds_conditional`` /
    ``teds_matched = S / M``).
    """
    per_paper: list[dict[str, Any]] = []
    pair_rows: list[tuple[str, dict[str, Any]]] = []
    consistency_rows: list[tuple[str, dict[str, Any]]] = []
    missing_pred: list[str] = []
    invalid_pred: list[str] = []

    if planned_ids is not None:
        cohort_ids = sorted(set(planned_ids))
        if ids is not None:
            cohort_ids = [pid for pid in cohort_ids if pid in ids]
        missing_gold = [pid for pid in cohort_ids if not (gold_dir / f"{pid}.json").is_file()]
        if missing_gold:
            raise FileNotFoundError(
                f"Missing gold table file(s) for planned_ids in {gold_dir}: {missing_gold}"
            )
        gold_paths = [gold_dir / f"{pid}.json" for pid in cohort_ids]
    else:
        gold_paths = [
            p
            for p in sorted(gold_dir.glob("*.json"))
            if not p.name.startswith("_") and (ids is None or p.stem in ids)
        ]
        cohort_ids = [p.stem for p in gold_paths]

    from bibr.local.artifacts import chew_export_of

    cohort_set = set(cohort_ids)
    ignored_pred_names = frozenset({"run_info.json", "validation_report.json"})
    unexpected_pred_ids = (
        sorted(
            p.stem
            for p in pred_dir.glob("*.json")
            if not p.name.startswith("_")
            and p.name not in ignored_pred_names
            and chew_export_of(p) is None
            and p.stem not in cohort_set
        )
        if pred_dir.is_dir()
        else []
    )

    for gold_path in gold_paths:
        pid = gold_path.stem
        gold_doc = json.loads(gold_path.read_text(encoding="utf-8"))
        raw_gold = gold_doc.get("table") if "table" in gold_doc else (gold_doc.get("tables") or [])
        gold_tables = [
            t
            for t in (raw_gold or [])
            if not (isinstance(t, Mapping) and t.get("exclusion") is not None)
        ]
        pred_path = pred_dir / gold_path.name
        is_missing = not pred_path.is_file()
        is_invalid = False
        if is_missing:
            missing_pred.append(pid)
            pred_tables: list[Any] = []
        else:
            try:
                pred_doc = json.loads(pred_path.read_text(encoding="utf-8"))
                if not isinstance(pred_doc, Mapping):
                    raise ValueError("prediction JSON root must be an object")
                raw_pred = pred_doc.get("table") or []
                if not isinstance(raw_pred, list):
                    raise ValueError("prediction 'table' field must be a list")
                pred_tables = raw_pred
            except (OSError, ValueError, TypeError):
                is_missing = True
                is_invalid = True
                missing_pred.append(pid)
                invalid_pred.append(pid)
                pred_tables = []
        res = score_paper_tables(pred_tables, gold_tables)
        per_paper.append(
            {"paper_id": pid, "missing_pred": is_missing, "invalid_pred": is_invalid, **res}
        )
        for pair in res["matched_pairs"]:
            pair_rows.append((pid, pair))
        for chk in res.get("html_contents_checks") or []:
            consistency_rows.append((pid, chk))

    total_pred = sum(r["n_pred_tables"] for r in per_paper)
    total_gold = sum(r["n_gold_tables"] for r in per_paper)
    total_matched = sum(r["n_matched_tables"] for r in per_paper)
    if total_gold == 0 and total_pred == 0:
        micro_p = micro_r = micro_f1 = None
    else:
        micro_p = total_matched / total_pred if total_pred else 0.0
        micro_r = total_matched / total_gold if total_gold else None
        if total_gold == 0 or total_pred == 0 or (micro_p + (micro_r or 0.0)) == 0.0:
            micro_f1 = 0.0
        else:
            micro_f1 = 2.0 * micro_p * (micro_r or 0.0) / (micro_p + (micro_r or 0.0))

    binary_pair_keys = frozenset(
        {
            "exact_row_count_acc",
            "exact_col_count_acc",
            "exact_shape_acc",
            "header_rows_exact_acc",
        }
    )
    metric_summaries: dict[str, Any] = {}
    for key in (
        "exact_row_count_acc",
        "exact_col_count_acc",
        "exact_shape_acc",
        "header_rows_exact_acc",
        "cell_text_f1",
        "numeric_cell_f1",
        "latex_residue_rate",
    ):
        vals = [pair[key] for _pid, pair in pair_rows if pair.get(key) is not None]
        cids = [pid for pid, pair in pair_rows if pair.get(key) is not None]
        metric_summaries[key] = summarize_metric(
            vals, cluster_ids=cids, binary=(key in binary_pair_keys)
        )

    # Conditional matched-only structural metrics (kept as ``metrics["teds"]`` / ``grits_*`` for
    # compatibility with compare_release.py's matched-mean invariant) alongside explicit
    # paper-averaged macro end-to-end metrics (``*_e2e_macro``).
    for key in ("teds", "teds_struct", "grits_top", "grits_con"):
        m_vals = [float(pair[key]) for _pid, pair in pair_rows if pair.get(key) is not None]
        m_cids = [pid for pid, pair in pair_rows if pair.get(key) is not None]
        matched_summary = summarize_metric(m_vals, cluster_ids=m_cids, binary=False)
        metric_summaries[key] = matched_summary
        metric_summaries[f"{key}_matched"] = matched_summary

        e2e_key = f"{key}_e2e"
        e2e_vals = [float(r[e2e_key]) for r in per_paper if r.get(e2e_key) is not None]
        e2e_cids = [str(r["paper_id"]) for r in per_paper if r.get(e2e_key) is not None]
        metric_summaries[f"{key}_e2e_macro"] = summarize_metric(
            e2e_vals, cluster_ids=e2e_cids, binary=False
        )

    metric_summaries["html_contents_consistency_rate"] = summarize_metric(
        [chk["consistent"] for _pid, chk in consistency_rows],
        cluster_ids=[pid for pid, _chk in consistency_rows],
        binary=True,
    )
    metric_summaries["multiindex_tuple_header_rate"] = summarize_metric(
        [chk["has_multiindex_tuple_header"] for _pid, chk in consistency_rows],
        cluster_ids=[pid for pid, _chk in consistency_rows],
        binary=True,
    )

    # Corpus micro end-to-end F1-TEDS/GriTS: 2 * sum(metric over matched pairs) / (|G| + |P|).
    denom = total_gold + total_pred

    def _corpus_e2e(metric_key: str) -> float | None:
        if denom <= 0:
            return None
        total: float = sum(
            (
                float(pair[metric_key])
                for _pid, pair in pair_rows
                if pair.get(metric_key) is not None
            ),
            0.0,
        )
        return float(round(2.0 * total / denom, 4))

    def _corpus_cond(metric_key: str) -> float | None:
        vals = [
            float(pair[metric_key]) for _pid, pair in pair_rows if pair.get(metric_key) is not None
        ]
        return round(sum(vals) / len(vals), 4) if vals else None

    teds_e2e_corpus = _corpus_e2e("teds")
    teds_conditional = _corpus_cond("teds")
    teds_struct_e2e_corpus = _corpus_e2e("teds_struct")
    grits_top_e2e_corpus = _corpus_e2e("grits_top")
    grits_con_e2e_corpus = _corpus_e2e("grits_con")
    empty_gold_papers = [r for r in per_paper if r["n_gold_tables"] == 0]
    empty_gold_correct = sum(1 for r in empty_gold_papers if r["n_pred_tables"] == 0)
    papers_planned = len(per_paper)

    return {
        "metric_family": "tables",
        "table_metrics_version": TABLE_METRICS_VERSION,
        "papers_planned": papers_planned,
        "papers_scored": papers_planned,
        "papers_present": papers_planned - len(missing_pred),
        "papers_missing": len(missing_pred),
        "missing_rate": round(len(missing_pred) / papers_planned, 4) if papers_planned else None,
        "missing_ids": missing_pred,
        "invalid_pred_ids": invalid_pred,
        "unexpected_pred_ids": unexpected_pred_ids,
        "corpus_metrics": {
            "tables_found_f1": round(micro_f1, 4) if micro_f1 is not None else None,
            "teds_conditional": teds_conditional,
            "teds_e2e": teds_e2e_corpus,
            "teds_e2e_corpus": teds_e2e_corpus,
            "teds_e2e_macro": metric_summaries["teds_e2e_macro"]["mean"],
            "teds_struct_e2e": teds_struct_e2e_corpus,
            "grits_top_e2e": grits_top_e2e_corpus,
            "grits_con_e2e": grits_con_e2e_corpus,
        },
        "simple_summary": {
            "papers_planned": papers_planned,
            "papers_missing": len(missing_pred),
            "gold_tables": total_gold,
            "pred_tables": total_pred,
            "matched_tables": total_matched,
            "tables_found_precision": round(micro_p, 4) if micro_p is not None else None,
            "tables_found_recall": round(micro_r, 4) if micro_r is not None else None,
            "tables_found_f1": round(micro_f1, 4) if micro_f1 is not None else None,
            "teds": teds_conditional,
            "teds_conditional": teds_conditional,
            "teds_matched": metric_summaries["teds_matched"]["mean"],
            "teds_e2e": teds_e2e_corpus,
            "teds_e2e_corpus": teds_e2e_corpus,
            "teds_e2e_macro": metric_summaries["teds_e2e_macro"]["mean"],
            "teds_struct": metric_summaries["teds_struct"]["mean"],
            "teds_struct_e2e": teds_struct_e2e_corpus,
            "teds_struct_e2e_macro": metric_summaries["teds_struct_e2e_macro"]["mean"],
            "teds_struct_matched": metric_summaries["teds_struct_matched"]["mean"],
            "grits_top": metric_summaries["grits_top"]["mean"],
            "grits_top_e2e": grits_top_e2e_corpus,
            "grits_top_e2e_macro": metric_summaries["grits_top_e2e_macro"]["mean"],
            "grits_top_matched": metric_summaries["grits_top_matched"]["mean"],
            "grits_con": metric_summaries["grits_con"]["mean"],
            "grits_con_e2e": grits_con_e2e_corpus,
            "grits_con_e2e_macro": metric_summaries["grits_con_e2e_macro"]["mean"],
            "grits_con_matched": metric_summaries["grits_con_matched"]["mean"],
            "exact_shape_acc": metric_summaries["exact_shape_acc"]["mean"],
            "numeric_cell_f1": metric_summaries["numeric_cell_f1"]["mean"],
            "latex_residue_rate": metric_summaries["latex_residue_rate"]["mean"],
            "html_contents_checked": len(consistency_rows),
            "html_contents_consistency_rate": metric_summaries["html_contents_consistency_rate"][
                "mean"
            ],
            "multiindex_tuple_header_rate": metric_summaries["multiindex_tuple_header_rate"][
                "mean"
            ],
            "empty_table_papers_total": len(empty_gold_papers),
            "empty_table_papers_correct": empty_gold_correct,
        },
        "metrics": metric_summaries,
        "per_paper": per_paper,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate bibr table extraction (simple shape/cell/numeric + TEDS & GriTS)."
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = evaluate_table_exports(args.results_dir, args.gold_dir)
    print(json.dumps(report["simple_summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

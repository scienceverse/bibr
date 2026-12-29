"""Are the numbers of a table there, and do they stand in the right place?

The tables of the publisher's XML, of a bibr export and of GROBID's TEI are
turned into the same grid. Two questions are asked of it:

- ``table_numbers``: which numbers does the table hold, and under which column
  name? This does not say whether a number is in the right row.
- ``score_places``: does each number cell stand in the right row and column,
  and are the row label and the column name right, too?

To find the right place, the rows of the two tables are paired first, then
their columns. Rows are paired by what stands in them, and pairs may not cross:
no reader changes the order of the rows. The work grows with the number of
cells, not with its square.

GROBID does not say where the header of a table ends (``Grid.head`` is None).
Its tables get the number of header rows, 1 to 6, that suits them best.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from rapidfuzz import fuzz

from evaluation.jats_text import key, norm, number_relations, p_values

_MAX_SPAN = 60
# A content that stands in more rows than this (such as "0" or "-") does not help to pair rows.
_MAX_REPEATS = 12
MAX_HEADER_ROWS = 6


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Cell:
    """One printed cell, at its first row and column."""

    row: int
    col: int
    rowspan: int
    colspan: int
    text: str

    def __post_init__(self) -> None:
        self.number_relations = tuple(number_relations(self.text))
        self.numbers = tuple(val for _, val in self.number_relations)
        # What the cell is recognised by: its numbers and its letters. One of them may be misread.
        self.contents: list[Any] = [c for c in (self.numbers, key(self.text)) if c]

    def rows(self) -> range:
        return range(self.row, self.row + self.rowspan)

    def places(self) -> Iterable[tuple[int, int]]:
        for r in self.rows():
            for c in range(self.col, self.col + self.colspan):
                yield r, c


@dataclass(eq=False)
class Grid:
    """A table. ``cells`` has each printed cell once; ``at`` has a merged cell at every place it covers.
    ``head`` is the number of header rows in this grid (or None where the source does not say).
    ``declared_head`` optionally records the physical HTML header depth when a flattened ``contents``
    array collapses multi-row headers into a single row.
    ``inherited_headers`` optionally carries column header labels inherited from a preceding
    headed piece of the same table onto a compatible headerless continuation (``head == 0``),
    preserving its physical header depth while retaining column semantics."""

    cells: list[Cell]
    head: int | None
    rows: int
    cols: int = 0
    at: dict[tuple[int, int], Cell] = field(default_factory=dict)
    declared_head: int | None = None
    inherited_headers: tuple[tuple[str, ...], ...] | None = None

    def text(self, row: int, col: int) -> str:
        cell = self.at.get((row, col))
        return cell.text if cell else ""


def span(value: str | None) -> int:
    """A rowspan or colspan attribute."""
    try:
        return max(1, min(_MAX_SPAN, int(value or 1)))
    except ValueError:
        return 1


def make_grid(rows: Sequence[Sequence[tuple[int, int, str]]], head: int | None) -> Grid:
    """A grid from rows of (rowspan, colspan, text)."""
    grid = Grid([], head, len(rows))
    for r, row in enumerate(rows):
        c = 0
        for rowspan, colspan, content in row:
            while (r, c) in grid.at:
                c += 1
            cell = Cell(r, c, min(rowspan, len(rows) - r), colspan, content.strip())
            grid.cells.append(cell)
            grid.at.update(dict.fromkeys(cell.places(), cell))
            c += colspan
    grid.cols = max((c for _, c in grid.at), default=-1) + 1
    return grid


def column_name(grid: Grid, head: int, col: int) -> list[str]:
    """The header cells above a column, from top to bottom; a merged one once."""
    if head == 0 and grid.inherited_headers is not None and 0 <= col < len(grid.inherited_headers):
        return list(grid.inherited_headers[col])
    texts = [t for r in range(head) if (t := grid.text(r, col))]
    return texts[:1] + [b for a, b in pairwise(texts) if a != b]


def inherit_continuation_headers(grids: Sequence[Grid]) -> list[Grid]:
    """Propagate column header names from a headed piece onto compatible headerless continuations.

    A headerless continuation (``head == 0``) with the same column count as a preceding headed
    piece of the same table inherits its column names via ``inherited_headers`` while keeping its
    physical ``head == 0`` and ``declared_head`` intact. Returns a new list without mutating inputs.
    """
    last_headers_by_cols: dict[int, tuple[tuple[str, ...], ...]] = {}
    out: list[Grid] = []
    for grid in grids:
        if grid.head is not None and grid.head > 0 and grid.cols > 0:
            hdrs = tuple(tuple(column_name(grid, grid.head, c)) for c in range(grid.cols))
            if any(hdrs):
                last_headers_by_cols[grid.cols] = hdrs
            out.append(grid)
        elif (
            grid.head == 0 and grid.inherited_headers is None and grid.cols in last_headers_by_cols
        ):
            out.append(
                Grid(
                    cells=grid.cells,
                    head=grid.head,
                    rows=grid.rows,
                    cols=grid.cols,
                    at=grid.at,
                    declared_head=grid.declared_head,
                    inherited_headers=last_headers_by_cols[grid.cols],
                )
            )
        else:
            if (
                grid.head == 0
                and grid.inherited_headers is not None
                and any(grid.inherited_headers)
            ):
                last_headers_by_cols[grid.cols] = grid.inherited_headers
            out.append(grid)
    return out


# ---------------------------------------------------------------------------
# Which numbers, and under which column name
# ---------------------------------------------------------------------------


@dataclass
class TableNumbers:
    """``plain`` counts numbers; ``named`` counts (names of the column, (relation, number)). A column
    may be called by its lowest header cell, alone or together with those above it: some publishers
    put the unit in a row of its own. ``p`` counts (relation, value) pairs in columns that hold
    p-values, except for p-values with a power of ten, which are in ``powers`` as
    (relation, value, readable)."""

    plain: Counter[float] = field(default_factory=Counter)
    named: Counter[tuple[frozenset[str], tuple[str, float]]] = field(default_factory=Counter)
    p: Counter[tuple[str, float]] = field(default_factory=Counter)
    powers: Counter[Any] = field(default_factory=Counter)

    def add(self, other: TableNumbers) -> None:
        self.plain += other.plain
        self.named += other.named
        self.p += other.p
        self.powers += other.powers


def table_numbers(grid: Grid, head: int, is_p_column: Any) -> TableNumbers:
    """The numbers below the header rows. *is_p_column* says whether a header cell names a p-value."""
    out = TableNumbers()
    names: dict[int, frozenset[str]] = {}
    p_columns = set()
    for col in range(grid.cols):
        cells = column_name(grid, head, col)
        joined = (key(" ".join(cells[i:])) for i in range(len(cells)))
        names[col] = frozenset(filter(None, joined))
        if any(is_p_column(c) for c in cells):
            p_columns.add(col)
    for cell in grid.cells:
        if cell.row < head:
            continue
        for rel, x in cell.number_relations:
            out.plain[x] += 1
            if names[cell.col]:
                out.named[names[cell.col], (rel, x)] += 1
        if cell.col in p_columns:
            normalized = norm(cell.text).lstrip()
            if re.match(r"^[pP]\b", normalized):
                prefix = ""
            elif normalized[:1] in "<>=≤≥":
                prefix = "p "
            else:
                prefix = "p ="
            _, powers = p_values(f"{prefix}{cell.text}")
            out.powers += powers
            if not powers:
                out.p.update(cell.number_relations)
    return out


def named_hits(asked: Counter[Any], given: Counter[Any]) -> int:
    """How many of the given numbers are asked for under a name they share."""
    by_number: dict[Any, tuple[list[Any], list[Any]]] = defaultdict(lambda: ([], []))
    for side, counts in enumerate((asked, given)):
        for (names, x), n in counts.items():
            by_number[x][side].append([names, n])
    hits = 0
    for wanted, offers in by_number.values():

        def fits(one: Any, others: list[Any]) -> list[Any]:
            return [o for o in others if o[0] & one[0]]

        for a in sorted(wanted, key=lambda a: (len(fits(a, offers)), sorted(a[0]))):
            for b in sorted(fits(a, offers), key=lambda b: (len(fits(b, wanted)), sorted(b[0]))):
                n = min(a[1], b[1])
                a[1] -= n
                b[1] -= n
                hits += n
    return hits


# ---------------------------------------------------------------------------
# The right row and column
# ---------------------------------------------------------------------------


def _pair_in_order(votes: dict[tuple[int, int], float]) -> dict[int, int]:
    """One-to-one pairs from votes for (a, b). Of all sets in which no pair crosses another, the one with
    the most votes in total: one strong pair in the wrong place, such as a header that is printed again
    on the next page, does not keep the others apart."""
    # The heaviest chain of pairs that ends at a given b, for rising b. One that ends at a later b is
    # kept only if it is heavier. A chain is (votes, pair, the chain before it).
    ends: list[int] = []
    chains: list[tuple[float, tuple[int, int], Any]] = []
    for (a, b), vote in sorted(votes.items(), key=lambda v: (v[0][0], -v[0][1])):
        i = bisect_left(ends, b)
        before = chains[i - 1] if i else None
        total = vote + (before[0] if before else 0)
        if i < len(ends) and ends[i] == b and chains[i][0] >= total:
            continue
        lighter = i
        while lighter < len(ends) and chains[lighter][0] <= total:
            lighter += 1
        ends[i:lighter], chains[i:lighter] = [b], [(total, (a, b), before)]
    pairs = {}
    chain = chains[-1] if chains else None
    while chain:
        _, (a, b), chain = chain
        pairs[a] = b
    return pairs


def _fill_gaps(pairs: dict[int, int], asked_size: int, given_size: int) -> dict[int, int]:
    """Where as many rows (or columns) stand between two pairs, or before the first or after the last, on
    one side as on the other, they belong together, too. They hold only what stands everywhere, such as
    "0", or were misread."""
    out = dict(pairs)
    a, b = -1, -1
    for next_a, next_b in [*sorted(pairs.items()), (asked_size, given_size)] if pairs else ():
        if next_a - a == next_b - b:
            out.update(zip(range(a + 1, next_a), range(b + 1, next_b), strict=True))
        a, b = next_a, next_b
    return out


def _votes(found: dict[Any, set[int]], contents: Iterable[Any]) -> Iterable[tuple[int, float]]:
    """The rows (or columns) of the XML that hold one of these contents, each with its vote: all that
    share a content divide one vote, so that a rare content weighs more."""
    for content in contents:
        places = found.get(content, ())
        if len(places) <= _MAX_REPEATS:
            yield from ((place, 1 / len(places)) for place in places)


def pair_rows(asked: Grid, given: Grid) -> dict[int, int]:
    """Row of *asked* -> row of *given*, by the contents that both hold. A merged cell stands in each row
    that it covers: a reader may print it in any of them. A header may be printed again on the next
    page, so its votes weigh a tenth of those of the numbers below it."""
    rows_with: dict[Any, set[int]] = defaultdict(set)
    for cell in asked.cells:
        for content in cell.contents:
            rows_with[content].update(cell.rows())
    votes: dict[tuple[int, int], float] = defaultdict(float)
    for cell in given.cells:
        for row, vote in _votes(rows_with, cell.contents):
            for given_row in cell.rows():
                votes[row, given_row] += vote if row >= (asked.head or 0) else vote / 10
    return _fill_gaps(_pair_in_order(votes), asked.rows, given.rows)


def pair_columns(asked: Grid, given: Grid, rows: dict[int, int]) -> dict[int, int]:
    """Column of *asked* -> column of *given*, by the contents that both hold in the same row."""
    columns_with: dict[tuple[int, Any], set[int]] = defaultdict(set)
    for cell in asked.cells:
        if cell.row in rows:
            for content in cell.contents:
                columns_with[rows[cell.row], content].add(cell.col)
    votes: dict[tuple[int, int], float] = defaultdict(float)
    for cell in given.cells:
        for col, vote in _votes(columns_with, ((cell.row, content) for content in cell.contents)):
            votes[col, cell.col] += vote
    return _fill_gaps(_pair_in_order(votes), asked.cols, given.cols)


def _alike(a: str, b: str) -> bool:
    a, b = key(a), key(b)
    return a == b or fuzz.ratio(a, b) >= 90


def _row_labels(grid: Grid, row: int) -> list[Cell]:
    """What a row is called: its first filled cell. If that one spans several rows, it names a group, and
    the next cell with letters belongs to the name, too ("Drug", "Before")."""
    labels: list[Cell] = []
    for col in range(grid.cols):
        cell = grid.at.get((row, col))
        if cell is None or not key(cell.text) or cell in labels:
            continue
        if labels and not re.search(r"[^\W\d_]{2}", cell.text):
            break
        labels.append(cell)
        if cell.rowspan == 1:
            break
    return labels


def _label_is_right(label: Cell, first: int, given: Grid, row: int, col: int) -> bool:
    """Whether a given row has this label: in one of its *first* filled cells (a merged one once), or,
    where the label spans several rows of the XML, above it in the same column with the cells below
    left empty."""
    texts = dict.fromkeys(given.text(row, c) for c in range(given.cols))
    filled = [t for t in texts if key(t)][:first]
    if label.rowspan > 1 and not key(given.text(row, col)):
        above = (given.text(r, col) for r in range(row - 1, max(-1, row - _MAX_SPAN), -1))
        filled += [next((t for t in above if key(t)), "")]
    return any(_alike(label.text, t) for t in filled)


@dataclass
class Places:
    """Number cells below the header and right of the first column.

    ``asked`` and ``given`` count those of the XML and of the reader, ``placed``
    those that stand in the right row and column. ``named`` counts the placed
    ones that also have the right row labels and the whole column name, of
    ``asked_named`` that have both in the XML; a placed cell that has not both
    in the XML counts neither way in ``given_named``. ``wrong`` lists the
    others as (what is wrong, row label, column name, cell).
    """

    asked: int = 0
    given: int = 0
    placed: int = 0
    asked_named: int = 0
    given_named: int = 0
    named: int = 0
    wrong: list[tuple[str, str, str, str]] = field(default_factory=list)

    def add_given(self, grid: Grid, head: int, *, include_named: bool = True) -> None:
        n = len(_number_cells(grid, head))
        self.given += n
        if include_named:
            self.given_named += n


_ORDINAL_INDEX_RE = re.compile(r"^\d+[.)]$")
_SCI_NOTATION_RE = re.compile(r"(?<=\d)\s*(?:[×x*·]\s*10\s*\^?\s*[+-]?\d+|[eE][+-]?\d+)")
_LEADING_P_RE = re.compile(r"^\s*[pP]\s*(?=[<>=≤≥])")
_TRAILING_UNIT_RE = re.compile(
    r"(?<=\d)\s*(?:mg|µg|μg|ug|kg|ng|pg|g|ml|mL|µL|μL|uL|L|mm|cm|km|m|ms|µs|μs|ns|s|min|hr|h"
    r"|Hz|kHz|MHz|GHz|mM|µM|μM|uM|nM|pM|M|mol|mmol|IU|Gy|kPa|MPa|mmHg|°C|°F|K)\s*$"
)
_LETTER_RE = re.compile(r"[^\W\d_]")


def _is_numeric_col0_cell(cell: Cell) -> bool:
    """True when a column-0 cell holds genuine numeric data rather than a stub/row-index label."""
    stripped = norm(cell.text).strip()
    if not stripped or _ORDINAL_INDEX_RE.fullmatch(stripped):
        return False
    without_sci = _SCI_NOTATION_RE.sub("", stripped)
    without_sci = _LEADING_P_RE.sub("", without_sci)
    without_sci = _TRAILING_UNIT_RE.sub("", without_sci)
    return not _LETTER_RE.search(without_sci)


def _number_cells(grid: Grid, head: int) -> list[Cell]:
    return [
        c
        for c in grid.cells
        if c.numbers and c.row >= head and (c.col > 0 or _is_numeric_col0_cell(c))
    ]


def _grid_content_overlap(a: Grid, b: Grid) -> int:
    ca = Counter(x for c in a.cells for x in c.contents)
    cb = Counter(x for c in b.cells for x in c.contents)
    return (ca & cb).total()


class _Pairing:
    """One given piece of a table, paired with one table of the XML."""

    def __init__(self, asked: Grid, given: Grid) -> None:
        self.given = given
        self.rows = pair_rows(asked, given)
        self.columns = pair_columns(asked, given, self.rows)
        self.labels = {
            a: [
                (label, _label_is_right(label, i + 2, given, b, self.columns.get(label.col, 0)))
                for i, label in enumerate(_row_labels(asked, a))
            ]
            for a, b in self.rows.items()
        }
        self.head = self._header_rows(asked) if given.head is None else given.head
        self.name_right = self._names_right(asked, self.head)
        self.eligible_given: set[Cell] = set(_number_cells(given, self.head))

    def _names_right(self, asked: Grid, head: int) -> dict[int, bool]:
        """For each column of the XML, whether the given one has its name with this many header rows."""
        return {
            a: _alike(
                " ".join(column_name(asked, asked.head or 0, a)),
                " ".join(column_name(self.given, head, b)),
            )
            for a, b in self.columns.items()
        }

    def _header_rows(self, asked: Grid) -> int:
        """The number of header rows that gives the most right names, up to the first row that belongs to
        a row with numbers in the XML."""
        with_numbers = {cell.row for cell in _number_cells(asked, asked.head or 0)}
        body = min((b for a, b in self.rows.items() if a in with_numbers), default=1)
        return max(
            range(min(body, 1), min(body, MAX_HEADER_ROWS) + 1),
            key=lambda head: (sum(self._names_right(asked, head).values()), head),
        )

    def find(
        self, cell: Cell, eligible_given: set[Cell] | None = None
    ) -> Iterable[tuple[Cell, bool, bool, bool]]:
        """The eligible given cells with the same numbers, in the row and column paired with those of
        this cell and below the header, each with whether its row labels, column name, and comparators
        are right. Only cells in the denominator's eligible-cell set may match."""
        allowed = self.eligible_given if eligible_given is None else eligible_given
        for row, col in cell.places():
            if self.rows.get(row, -1) >= self.head and col in self.columns:
                there = self.given.at.get((self.rows[row], self.columns[col]))
                if there and there in allowed and there.numbers == cell.numbers:
                    labels_right = all(ok for label, ok in self.labels[row] if label is not cell)
                    comp_right = there.number_relations == cell.number_relations
                    yield there, labels_right, self.name_right[col], comp_right


def score_places(
    asked: Sequence[Sequence[Grid]], given: Sequence[tuple[int | None, Grid]]
) -> Places:
    """*asked* has the grids of each table in the XML, more than one where the XML splits a table.
    *given* has each given piece of a table with the place in *asked* of its table, or None.

    Exclusions for picture-only tables (empty grid list) apply per table, and header-name
    eligibility applies per grid so an unheaded continuation never wipes out a headed grid.
    Matching and denominators share the exact same eligible-cell set, guaranteeing
    ``0 <= placed <= min(asked, given)`` and ``0 <= named <= min(asked_named, given_named)``."""
    out = Places()
    pieces: dict[int | None, list[Grid]] = defaultdict(list)
    for number, grid in given:
        pieces[number].append(grid)
    for grid in pieces[None]:
        out.add_given(grid, 1 if grid.head is None else grid.head)

    for number, grids in enumerate(asked):
        if not grids:
            continue
        table_pieces = inherit_continuation_headers(pieces[number])
        pairings = [[_Pairing(grid, piece) for piece in table_pieces] for grid in grids]
        # Compute one authoritative eligible-cell set per predicted piece (shared by denominators
        # and matching so an ineligible cell can never earn placement credit).
        piece_heads = [
            min((pairs[i].head for pairs in pairings), default=1) for i in range(len(table_pieces))
        ]
        piece_eligible = [
            set(_number_cells(piece, piece_heads[i])) for i, piece in enumerate(table_pieces)
        ]
        for grid_pairs in pairings:
            for i, pairing in enumerate(grid_pairs):
                pairing.eligible_given = piece_eligible[i]

        used: set[Cell] = set()
        used_by_headed: set[Cell] = set()
        used_by_unheaded: set[Cell] = set()
        matched_without_both: set[Cell] = set()

        for grid, pairs in zip(grids, pairings, strict=True):
            grid_headed = bool(grid.head)
            _score_table(
                grid,
                pairs,
                used,
                out,
                score_named=grid_headed,
                used_by_headed=used_by_headed,
                used_by_unheaded=used_by_unheaded,
                matched_without_both=matched_without_both,
            )

        headed_grids = [g for g in grids if g.head]
        unheaded_grids = [g for g in grids if not g.head]
        named_eligible_cells: set[Cell] = set()
        for i, piece in enumerate(table_pieces):
            eligible = piece_eligible[i]
            out.given += len(eligible)
            if not headed_grids:
                continue
            if not unheaded_grids:
                named_eligible_cells.update(eligible)
                continue
            # Mixed table (both headed and unheaded grids): every cell matched to a headed grid
            # counts in given_named; cells matched to an unheaded grid do not; unmatched cells
            # follow the piece's stronger grid alignment.
            best_headed = max((_grid_content_overlap(g, piece) for g in headed_grids), default=0)
            best_unheaded = max(
                (_grid_content_overlap(g, piece) for g in unheaded_grids), default=0
            )
            piece_is_headed = best_headed >= best_unheaded
            for c in eligible:
                if c in used_by_headed:
                    named_eligible_cells.add(c)
                elif c in used_by_unheaded:
                    continue
                elif piece_is_headed:
                    named_eligible_cells.add(c)

        out.given_named += len(named_eligible_cells - matched_without_both)

    assert 0 <= out.placed <= min(out.asked, out.given)
    assert 0 <= out.named <= min(out.asked_named, out.given_named)
    assert 0 <= out.given_named <= out.given
    return out


def _score_table(
    grid: Grid,
    pairings: list[_Pairing],
    used: set[Cell],
    out: Places,
    *,
    score_named: bool = True,
    used_by_headed: set[Cell] | None = None,
    used_by_unheaded: set[Cell] | None = None,
    matched_without_both: set[Cell] | None = None,
) -> None:
    """Look for each number cell of the grid. A given cell answers for one cell only."""
    head = grid.head or 0
    labels = [_row_labels(grid, row) for row in range(grid.rows)]
    names = [" ".join(column_name(grid, head, col)) for col in range(grid.cols)]
    for cell in _number_cells(grid, head):
        label = " / ".join(c.text for c in labels[cell.row] if c is not cell)
        name = names[cell.col]
        has_both = score_named and bool(label and key(name))
        out.asked += 1
        out.asked_named += has_both
        candidates = [f for pairing in pairings for f in pairing.find(cell) if f[0] not in used]
        exact = [f for f in candidates if f[3]]
        if exact:
            there, label_right, name_right, _ = max(exact, key=lambda f: f[1] + f[2])
            used.add(there)
            if score_named:
                if used_by_headed is not None:
                    used_by_headed.add(there)
                if not has_both and matched_without_both is not None:
                    matched_without_both.add(there)
            elif used_by_unheaded is not None:
                used_by_unheaded.add(there)
            out.placed += 1
            out.named += has_both and label_right and name_right
            faults = [("label", label_right), ("name", name_right)] if has_both else []
        elif candidates:
            faults = [("comparator", False)]
        else:
            faults = [("place", False)]
        if what := " and ".join(fault for fault, right in faults if not right):
            out.wrong.append((what, label, name, cell.text))


def find_owners(
    given: Sequence[tuple[str | None, Grid]], tables: Sequence[tuple[str | None, Sequence[Grid]]]
) -> list[int | None]:
    """For each given piece, the table of the XML that it belongs to (its place in *tables*).

    It belongs to a table that holds at least half of its cells: to the one
    with the same number if there is such a one, else to the one that holds
    most. Without one, the number decides alone, and without that nothing.
    """

    def contents(grids: Iterable[Grid]) -> Counter[Any]:
        return Counter(x for grid in grids for cell in grid.cells for x in cell.contents)

    in_tables = [contents(grids) for _, grids in tables]
    owners: list[int | None] = []
    for number, grid in given:
        same = [i for i, (n, _) in enumerate(tables) if number and n == number]
        mine = contents([grid])
        shared = [sum((mine & there).values()) for there in in_tables]
        holders = [i for i, n in enumerate(shared) if n and n >= 0.5 * sum(mine.values())]
        fitting = [i for i in same if i in holders] or sorted(holders, key=lambda i: -shared[i])
        owners.append(next(iter(fitting + same), None))
    return owners

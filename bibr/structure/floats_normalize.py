"""Post-assembly normalization of figures and tables.

Runs at the tail of :meth:`PDFParser.parse`, before ``detect_xrefs`` and
``create_content_sections``, so merged ``figure_id``/``table_id`` numbering
stays consistent with xrefs and synthetic section headers.

Two pathologies are handled that the inline handlers in
:class:`~bibr.structure.parse_media.MediaHandlersMixin` cannot see:

* Multi-panel figures where each panel became its own ``PaperFigure`` with a
  bare marker caption ("A", "b", "(c)", "1") or no caption at all, next to
  one figure carrying the real "FIGURE N …" caption. The inline grouping
  (``MediaHandlersMixin._group_panel_figures``) folds panel regions that
  precede their explicit caption and carries described panel titles ("(a)
  Congruent", "A Congruent") into it; panels it cannot pair are left to
  this module.
* Multi-page tables emitted once per page, the later pages captioned as
  continuations ("Table 2 … (Continued)", "Table 2. Cont.").

This module only ever *merges*; deciding whether a float survives at all
belongs to the ownership layer in
:class:`~bibr.structure.parse_media.MediaHandlersMixin`, which reconciles
printed ids against caption receipts and would be contradicted by a second,
blinder survival heuristic here.

Both mergers renumber survivors, which moves the ids ``_finalize_media``
already froze into the caption-assignment receipt. The ``*_with_remap``
variants therefore hand back the old→new object-id map, and
:func:`remap_caption_receipt` replays it onto the receipt so its
``object_id`` values still name live floats. The renumbering keeps a printed
"Figure N"/"Table N" number as the id where a caption carries one, as
``_reconcile_object_ids`` reserved it. Body mentions resolve by the printed
label itself (``PaperFigure.label``/``PaperTable.label``), not by the id.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence

import pandas as pd

from bibr.ocr.table_headers import _is_numeric_cell, flatten_dataframe_columns
from bibr.paper_contents import (
    CaptionAssignment,
    CaptionAssignmentReceipt,
    PaperFigure,
    PaperTable,
)
from bibr.structure.float_images import composite_panel_image
from bibr.structure.float_labels import (
    FloatKind,
    caption_label,
    is_continuation_caption,
    normalize_label,
    reserved_numeric_id,
)

logger = logging.getLogger(__name__)

# Bare panel markers only: a single letter (either case) or a 1-2 digit
# number, optionally parenthesized or dot-terminated. Anything with a
# descriptive tail ("A randomized trial …") is a real caption.
_BARE_PANEL_RE = re.compile(r"^\(?(?:[A-Za-z]|\d{1,2})[\).]?$")

# What a repeated continuation header is compared without: everything but
# letters and digits.
_NON_ALNUM_RE = re.compile(r"[\W_]+")

# Same threshold as parse_text._is_bbox_nearby.
_MAX_VERTICAL_GAP = 200


def _figure_bbox(fig: PaperFigure) -> list[float] | None:
    for prov in fig.provenance:
        if prov.bbox is not None:
            return list(prov.bbox)
    return None


def _union_bbox(a: list[float] | None, b: list[float] | None) -> list[float] | None:
    if a is None:
        return b
    if b is None:
        return a
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _vertically_near(a: list[float] | None, b: list[float] | None) -> bool:
    """Vertical-gap proximity, mirroring ``parse_text._is_bbox_nearby``:
    missing spatial info falls back to trusting sequential order."""
    if a is None or b is None:
        return True
    if a[3] <= b[1]:
        gap = b[1] - a[3]
    elif b[3] <= a[1]:
        gap = a[1] - b[3]
    else:
        gap = 0
    return gap <= _MAX_VERTICAL_GAP


def _renumber_honouring_printed_labels(objects, id_attribute: str, kind: FloatKind) -> None:
    """Renumber survivors, keeping the printed label as the id where there is one.

    ``_reconcile_object_ids`` deliberately reserves the printed number as the
    object id — which is how ``detect_xrefs`` resolved a body mention of
    "Figure 2" before mentions resolved by label — and it runs *before* the
    mergers here. Renumbering positionally from 1 therefore broke the
    correspondence whenever anything merged: with a caption-less panel
    absorbed into FIGURE 2, the survivors became 1 and 2, so a mention of
    "Figure 2" resolved to the figure captioned FIGURE 3. Unlabelled survivors
    take the lowest number the printed labels have not claimed.
    """
    printed: dict[int, int] = {}
    claimed: set[int] = set()
    for index, obj in enumerate(objects):
        number = reserved_numeric_id(obj.caption, kind)
        if number is not None and number not in claimed:
            printed[index] = number
            claimed.add(number)
    next_free = 1
    for index, obj in enumerate(objects):
        if index in printed:
            setattr(obj, id_attribute, printed[index])
            continue
        while next_free in claimed:
            next_free += 1
        setattr(obj, id_attribute, next_free)
        claimed.add(next_free)


def merge_figure_panels_with_remap(
    figures: list[PaperFigure],
) -> tuple[list[PaperFigure], dict[str, str]]:
    """Collapse per-panel figures into their labeled same-page figure.

    Figures whose caption is a bare panel marker are absorbed by the nearest
    labeled figure on the same page — the vertically nearest group bbox when
    one is near (``_vertically_near``), else following first (panels usually
    precede their caption in reading order), else preceding. Caption-less
    figures take the following-then-preceding target, and only when
    spatially near the group being assembled (missing bbox info falls back
    to trusting sequential order, matching ``_is_bbox_nearby``). Absorbed figures donate their provenance, and their
    crop when the survivor has none. Figures with no target are always kept —
    survival is the ownership layer's call — and so is one that got its label
    from the page. Survivors are renumbered from 1.

    Returns the merged list plus the ``figure:<old>`` → ``figure:<new>`` map
    that renumbering implies, with every absorbed panel pointing at its
    survivor. The map is empty when no panel was absorbed, because then no id
    moved.
    """
    if not figures:
        return figures, {}
    # The order rule ("following, else preceding") reads the list in id
    # order, as it always has; survivors come back in the caller's
    # (document) order. In document order a caption-less image printed just
    # above the next figure would become that figure's "following" panel.
    document_position = {id(fig): index for index, fig in enumerate(figures)}
    figures = sorted(figures, key=lambda fig: fig.figure_id)
    is_target = [caption_label(f.caption, "figure") is not None for f in figures]
    absorbed: dict[int, int] = {}  # index -> target index
    group_bbox: dict[int, list[float] | None] = {}  # target index -> union bbox

    def _vertical_gap(a: list[float], b: list[float]) -> float:
        if a[3] <= b[1]:
            return b[1] - a[3]
        if b[3] <= a[1]:
            return a[1] - b[3]
        return 0.0

    def nearest_near_target(i: int, panel_bbox: list[float], same_page: list[int]) -> int | None:
        """The same-page target whose group bbox is vertically nearest, if near."""
        best: int | None = None
        best_key: tuple[float, int] = (0.0, 0)
        for j in same_page:
            group = group_bbox.get(j, _figure_bbox(figures[j]))
            if group is None or not _vertically_near(panel_bbox, group):
                continue
            # Ties prefer the following target, as the order rule does.
            key = (_vertical_gap(panel_bbox, group), 0 if j > i else 1)
            if best is None or key < best_key:
                best, best_key = j, key
        return best

    def nearest_target(i: int, fig: PaperFigure, *, geometric: bool) -> int | None:
        same_page = [
            j
            for j in range(len(figures))
            if j != i and is_target[j] and figures[j].page_number == fig.page_number
        ]
        panel_bbox = _figure_bbox(fig)
        if geometric and panel_bbox is not None:
            # Geometry only overrides list order when it finds a near group:
            # list order alone would steal a panel sitting next to the
            # previous figure. With no near group (a tall stack whose caption
            # sits far below its top panels) the order rule below still
            # applies, since a bare marker is strong evidence on its own.
            near = nearest_near_target(i, panel_bbox, same_page)
            if near is not None:
                return near
        following = next(
            (j for j in range(i + 1, len(figures)) if j in same_page),
            None,
        )
        if following is not None:
            return following
        return next(
            (j for j in range(i - 1, -1, -1) if j in same_page),
            None,
        )

    def absorb(i: int, target: int) -> None:
        absorbed[i] = target
        current = group_bbox.get(target, _figure_bbox(figures[target]))
        group_bbox[target] = _union_bbox(current, _figure_bbox(figures[i]))

    # Pass 1 — bare panel markers: strong evidence, same-page target suffices.
    for i, fig in enumerate(figures):
        if is_target[i] or fig.label is not None:
            continue
        caption = (fig.caption or "").strip()
        if not caption or not _BARE_PANEL_RE.match(caption):
            continue
        target = nearest_target(i, fig, geometric=True)
        if target is not None:
            absorb(i, target)

    # Pass 2 — caption-less figures: weak evidence, require spatial proximity
    # to the group (which now includes pass-1 panels). Runs after pass 1 so a
    # grid of panels extends the reach to its caption-less members. The
    # target stays the order-rule one: picking the nearest group instead
    # also pulls in a separate figure whose own caption went unassigned.
    for i, fig in enumerate(figures):
        if is_target[i] or fig.label is not None or i in absorbed or (fig.caption or "").strip():
            continue
        target = nearest_target(i, fig, geometric=False)
        bbox = _figure_bbox(fig)
        if target is not None and _vertically_near(
            bbox, group_bbox.get(target, _figure_bbox(figures[target]))
        ):
            absorb(i, target)
    if not absorbed:
        return sorted(figures, key=lambda fig: document_position[id(fig)]), {}
    for i, target_idx in absorbed.items():
        survivor = figures[target_idx]
        panel = figures[i]
        survivor.provenance.extend(panel.provenance)
        survivor.parts.extend(panel.parts)
        if survivor.image_b64 is None and panel.image_b64 is not None:
            survivor.image_b64 = panel.image_b64
    for target_idx in set(absorbed.values()):
        survivor = figures[target_idx]
        # The whole figure, not just one panel's crop.
        survivor.image_b64 = composite_panel_image(survivor.parts) or survivor.image_b64
    # Snapshot the pre-merge ids before renumbering overwrites them; they are
    # what the caption receipt was frozen against.
    old_object_ids = [f"figure:{fig.figure_id}" for fig in figures]
    merged = sorted(
        (fig for i, fig in enumerate(figures) if i not in absorbed),
        key=lambda fig: document_position[id(fig)],
    )
    logger.debug(
        "merge_figure_panels: %d -> %d figures (%d panels merged)",
        len(figures),
        len(merged),
        len(absorbed),
    )
    _renumber_honouring_printed_labels(merged, "figure_id", "figure")
    remap = {
        old_object_ids[i]: f"figure:{fig.figure_id}"
        for i, fig in enumerate(figures)
        if i not in absorbed
    }
    # An absorbed panel no longer exists, so its receipt entry follows the
    # figure that swallowed it. Targets are never themselves absorbed (both
    # passes skip ``is_target``), so one hop always lands on a survivor.
    for i, target_idx in absorbed.items():
        remap[old_object_ids[i]] = f"figure:{figures[target_idx].figure_id}"
    return merged, remap


# Publisher end-matter boxes (editorial history / "Please cite as:" colophons and
# combined back-matter declarations) are sometimes drawn inside bordered boxes that
# layout detectors classify as captionless tables, leaking self-DOIs and broken
# publisher stub URLs into ``table[]`` and ``url[]``.
_EDITORIAL_COLOPHON_TABLE_RE = re.compile(
    r"(?:"
    r"\bplease\s+cite\s+as\s*:"
    r"|\bedited\b[^.]{0,80}\b(?:submitted|peer[- ]reviewed|accepted|published)\b"
    r"|\bsubmitted\b[^.]{0,120}\bpeer[- ]reviewed\b[^.]{0,120}\b(?:accepted|published)\b"
    r")",
    re.IGNORECASE,
)
_BACKMATTER_DECL_TABLE_RE = re.compile(
    r"\bauthors?[’']?\s+contributions?\b.*\bconf\s*licts?\s+of\s+interest\b"
    r"|\bconf\s*licts?\s+of\s+interest\b.*\bauthors?[’']?\s+contributions?\b",
    re.IGNORECASE | re.DOTALL,
)


def _is_non_table_endmatter_box(table: PaperTable) -> bool:
    """Return True when a captionless table is a publisher colophon or back-matter box."""
    if (table.caption or "").strip():
        return False
    parts: list[str] = []
    if table.df is not None:
        parts.extend(flatten_dataframe_columns(table.df.columns))
        for row in table.df.itertuples(index=False, name=None):
            parts.extend(str(v) for v in row if v is not None)
    elif table.tbl_html:
        parts.append(re.sub(r"<[^>]+>", " ", table.tbl_html))
    flat = " ".join(parts)
    if not flat:
        return False
    return bool(_EDITORIAL_COLOPHON_TABLE_RE.search(flat) or _BACKMATTER_DECL_TABLE_RE.search(flat))


def demote_continuation_table_headers(html_str: str) -> str:
    """Demote bogus page-local ``<thead>`` / ``<th>`` markup on a headerless continuation piece.

    Each page of a continued table is initially read on its own, so a headerless
    continuation page often arrives with its first data row wrapped in
    ``<thead><tr><th>...</th></tr></thead>``. When continuation merging restores
    that first row as data into ``contents``, demoting its ``<thead>`` / ``<th>``
    to ``<tbody>`` / ``<td>`` keeps Schema v13's per-piece ``<table>`` HTML
    semantically truthful and 100% consistent with ``contents``.
    """
    if not html_str or not html_str.strip():
        return html_str
    lower = html_str.lower()
    if "<thead" not in lower and "<th" not in lower:
        return html_str
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_str, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return html_str
    changed = False
    thead = tbl.find("thead")
    if thead is not None:
        thead_rows = list(thead.find_all("tr"))
        for tr in thead_rows:
            for th in tr.find_all("th"):
                th.name = "td"
        tbody = tbl.find("tbody")
        if tbody is None:
            tbody = soup.new_tag("tbody")
            thead.insert_after(tbody)
        for tr in reversed(thead_rows):
            tr.extract()
            tbody.insert(0, tr)
        thead.decompose()
        changed = True
    else:
        first_tr = tbl.find("tr")
        if first_tr is not None:
            cells = first_tr.find_all(["th", "td"], recursive=False)
            if cells and all(c.name == "th" for c in cells):
                for th in cells:
                    th.name = "td"
                changed = True
    return str(soup) if changed else html_str


def merge_table_continuations_with_remap(
    tables: list[PaperTable],
) -> tuple[list[PaperTable], dict[str, str]]:
    """Collapse per-page continuation tables into the first page's table.

    A table continues an earlier one when its whole printed label matches
    ("Table 3.1", not just "Table 3") *and* its caption says so
    (:func:`~bibr.structure.float_labels.is_continuation_caption`: "Table 3
    … (Continued)", "Table 3. Cont."). A bare repeated caption is not enough:
    the inline ownership layer already weighs evidence this function cannot
    see (an intervening section heading, for one) and deliberately keeps such
    tables apart.
    Rows are concatenated; a page read with another number of columns is
    joined by position, its shorter rows ending in empty cells, because its
    caption still says whose rows they are. A header the continuation page repeats is dropped
    even when it is read with other spacing, case, dashes or punctuation, and
    a continuation page whose header row was promoted to column names by the
    HTML parser (headerless page) has that row restored as data. Survivors
    are renumbered from 1.

    Returns the merged list plus the ``table:<old>`` → ``table:<new>`` map
    that renumbering implies, with every absorbed continuation page pointing
    at its survivor. The map is empty when nothing merged — unlike the figure
    pass, renumbering here is itself gated on ``merges``, so ids only move
    when a continuation was consumed.
    """
    if not tables:
        return tables, {}
    # Snapshot the pre-merge ids before renumbering overwrites them; they are
    # what the caption receipt was frozen against.
    old_object_ids = {id(table): f"table:{table.table_id}" for table in tables}
    result: list[PaperTable] = []
    by_label: dict[str, PaperTable] = {}
    absorbed: list[tuple[str, PaperTable]] = []  # old object id -> survivor
    pending_frames: dict[int, list[pd.DataFrame]] = {}
    pending_html: dict[int, list[str]] = {}
    merges = 0
    dropped = 0
    for table in tables:
        if _is_non_table_endmatter_box(table):
            dropped += 1
            continue
        caption = (table.caption or "").strip()
        label = caption_label(caption, "table")
        if label is None:
            result.append(table)
            continue
        norm_label = normalize_label(label)
        survivor = by_label.get(norm_label)
        if survivor is not None and is_continuation_caption(caption, "table"):
            pieces = _continuation_pieces(survivor.df.columns, table.df)
            if pieces is None:
                pieces = _ragged_continuation_pieces(survivor.df.columns, table.df)
                header_restored = len(pieces) == 1 and len(pieces[0]) > len(table.df)
            else:
                header_restored = len(pieces) > 1 or _is_synthetic_int_columns(table.df.columns)
            sid = id(survivor)
            frames = pending_frames.get(sid)
            if frames is None:
                frames = pending_frames[sid] = [survivor.df]
                pending_html[sid] = [survivor.tbl_html]
            frames.extend(pieces)
            part_html = (
                demote_continuation_table_headers(table.tbl_html)
                if header_restored and table.tbl_html
                else table.tbl_html
            )
            pending_html[sid].append(part_html)
            survivor.provenance.extend(table.provenance)
            survivor.parts.extend(table.parts)
            merges += 1
            absorbed.append((old_object_ids[id(table)], survivor))
            continue
        by_label[norm_label] = table
        result.append(table)
    if not merges and not dropped:
        return result, {}
    for table in result:
        frames = pending_frames.get(id(table))
        if frames is not None:
            table.df = _stack_frames(frames)
            table.tbl_html = "\n".join(h for h in pending_html[id(table)] if h and h.strip())
    logger.debug(
        "merge_table_continuations: %d -> %d tables (%d continuation pages merged, %d end-matter boxes dropped)",
        len(tables),
        len(result),
        merges,
        dropped,
    )
    _renumber_honouring_printed_labels(result, "table_id", "table")
    remap = {old_object_ids[id(table)]: f"table:{table.table_id}" for table in result}
    # A consumed continuation page no longer exists, so its receipt entry
    # follows the table that swallowed its rows. Survivors are never
    # themselves absorbed, so one hop always lands on a live table.
    for old_object_id, survivor in absorbed:
        remap[old_object_id] = f"table:{survivor.table_id}"
    return result, remap


def remap_caption_receipt(
    receipt: CaptionAssignmentReceipt, remap: dict[str, str]
) -> CaptionAssignmentReceipt:
    """Repoint a caption receipt at the ids the mergers just handed out.

    ``_finalize_media`` freezes the receipt against the printed-id
    reservation, and the two mergers above then renumber survivors from 1 —
    so an assignment naming ``figure:12`` dangles in a document whose highest
    ``figure_id`` is 10. An assignment whose object was absorbed is repointed
    at the *survivor* rather than dropped: the receipt exists to say where
    each printed caption ended up, and "absorbed into figure 1" is that
    answer.
    """
    if not remap:
        return receipt
    assignments: list[CaptionAssignment] = []
    for assignment in receipt.assignments:
        # Abstentions (object_id is None) and ids from a float class that did
        # not move are carried through untouched.
        new_object_id = remap.get(assignment.object_id or "")
        if new_object_id is None or new_object_id == assignment.object_id:
            assignments.append(assignment)
            continue
        assignments.append(
            CaptionAssignment(
                assignment.caption_id,
                new_object_id,
                assignment.score,
                assignment.reasons,
                assignment.ambiguous,
            )
        )
    return CaptionAssignmentReceipt(receipt.candidates, tuple(assignments))


def _is_synthetic_int_columns(columns: pd.Index) -> bool:
    """True for synthetic positional column indices (``0..k-1``), not real headers like ``[2020, 2021]``.

    Headerless tables produced by ``pd.DataFrame(rows)``, ``html_table_frame``,
    or ``pd.read_html`` carry either a ``RangeIndex(0, k)`` or an integer
    ``Index`` equal to ``[0, 1, ..., k-1]``. Genuine printed numeric headers
    such as years (``[2020, 2021, 2022]``) or string labels (``["0", "1"]``)
    return ``False``.
    """
    if len(columns) == 0:
        return False
    if isinstance(columns, pd.RangeIndex):
        return columns.start == 0 and columns.step == 1
    return all(isinstance(c, int) and not isinstance(c, bool) for c in columns) and list(
        columns
    ) == list(range(len(columns)))


def _header_key(label: object) -> str:
    """*label* compared the way a header repeated on a later page must match.

    Each page is read on its own, so the repeat drifts: "Mean(SD)" under
    "Mean (SD)", another case, full-width letters, an en dash or a minus sign
    for a hyphen, "p value" for "p-value", "No" for "No.". Only the letters
    and digits are compared, after flattening MultiIndex tuples, NFKC and
    casefolding.
    """
    text = flatten_dataframe_columns([label])[0] if isinstance(label, tuple) else str(label)
    return _NON_ALNUM_RE.sub("", normalize_label(unicodedata.normalize("NFKC", text)))


_HEADER_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _header_tokens(columns: pd.Index | Sequence[str]) -> set[str]:
    flat = flatten_dataframe_columns(columns) if isinstance(columns, pd.Index) else list(columns)
    joined = " ".join(unicodedata.normalize("NFKC", c).casefold() for c in flat)
    return set(_HEADER_TOKEN_RE.findall(joined))


def _continuation_pieces(s_columns: pd.Index, c_df: pd.DataFrame) -> list[pd.DataFrame] | None:
    """Frames to append to a survivor with *s_columns*, or None on column-count mismatch."""
    if len(s_columns) != len(c_df.columns):
        return None
    s_flat = flatten_dataframe_columns(s_columns)
    c_flat = flatten_dataframe_columns(c_df.columns)
    body = c_df.copy()
    body.columns = s_columns
    if _is_synthetic_int_columns(c_df.columns):
        # Headerless continuation page with synthetic 0..k-1 integer columns:
        # never emit ["0", "1", ...] as a data row.
        return [body]
    s_keys = [_header_key(c) for c in s_flat]
    c_keys = [_header_key(c) for c in c_flat]
    if c_keys == s_keys or (any(s_keys) and "".join(c_keys) == "".join(s_keys)):
        # The page repeats the header, perhaps read with other spacing, case,
        # punctuation, or a token shifted across a column boundary on a shorter
        # continuation page; the first page's labels stand and the rows align by
        # position.
        return [body]
    first_row = [_header_key(c.split(" / ")[0]) for c in s_flat]
    if any(c_keys) and all(c in ("", s) for c, s in zip(c_keys, first_row, strict=True)):
        # The page repeats only the first row of a header of several rows.
        return [body]
    leaf_row = [_header_key(c.split(" / ")[-1]) for c in s_flat]
    if any(c_keys) and c_keys == leaf_row:
        return [body]
    if _shares_header_vocabulary(s_flat, c_flat):
        return [body]
    # Headerless continuation page: the HTML parser promoted its first data
    # row to column names — restore it as clean flattened strings and align
    # positionally. A header that differs by more than that is restored as
    # well: a page whose first row is all text looks no different, and
    # dropping the row would lose printed cells.
    header_row = pd.DataFrame([c_flat], columns=s_columns)
    return [header_row, body]


def _shares_header_vocabulary(
    s_columns: pd.Index | Sequence[str], c_columns: pd.Index | Sequence[str]
) -> bool:
    """Whether two headers are made of the same words, however they are laid out.

    Multi-row headers on continuation pages can flatten with slightly different
    parent-spanner repetition (e.g. 2-row vs 3-row <thead> carrying the exact
    same header vocabulary). High vocabulary overlap is a repeated header, unless
    corresponding cells carry different decimal numbers (two data rows worded alike).
    """
    s_keys = [_header_key(str(c)) for c in s_columns]
    c_keys = [_header_key(str(c)) for c in c_columns]
    if len(s_keys) == len(c_keys) and any(
        a != b and a.isdecimal() and b.isdecimal() for a, b in zip(s_keys, c_keys, strict=True)
    ):
        return False
    s_toks = _header_tokens(s_columns)
    c_toks = _header_tokens(c_columns)
    overlap = s_toks & c_toks
    if len(s_toks) >= 3 and sum(1 for t in overlap if any(ch.isalpha() for ch in t)) >= 2:
        return len(overlap) / len(s_toks | c_toks) >= 0.75
    return False


def _header_column_positions(s_columns: pd.Index, c_columns: pd.Index) -> list[int] | None:
    """Map narrower continuation columns to matching survivor column indices, or ``None``.

    Compares flattened full header keys first, then leaf header keys (after
    ``" / "``). Returns a strictly increasing column index per continuation
    column when a unique contiguous slice or unique monotonic subsequence
    matches all named continuation headers.
    """
    s_width, c_width = len(s_columns), len(c_columns)
    if c_width == 0 or c_width >= s_width or _is_synthetic_int_columns(c_columns):
        return None
    s_flat = flatten_dataframe_columns(s_columns)
    c_flat = flatten_dataframe_columns(c_columns)
    c_keys = [_header_key(c) for c in c_flat]
    non_empty = [i for i, k in enumerate(c_keys) if k]
    if not non_empty:
        return None

    for s_keys in (
        [_header_key(c) for c in s_flat],
        [_header_key(c.split(" / ")[-1]) for c in s_flat],
    ):
        contiguous_hits = [
            offset
            for offset in range(s_width - c_width + 1)
            if all(c_keys[i] == s_keys[offset + i] for i in non_empty)
        ]
        if len(contiguous_hits) == 1:
            offset = contiguous_hits[0]
            return list(range(offset, offset + c_width))

        if len(non_empty) == c_width and c_width >= 2:
            forward: list[int] = []
            cursor = 0
            for key in c_keys:
                found = next((j for j in range(cursor, s_width) if s_keys[j] == key), None)
                if found is None:
                    forward = []
                    break
                forward.append(found)
                cursor = found + 1
            if len(forward) == c_width:
                backward: list[int] = []
                cursor = s_width - 1
                for key in reversed(c_keys):
                    found = next((j for j in range(cursor, -1, -1) if s_keys[j] == key), None)
                    if found is None:
                        backward = []
                        break
                    backward.append(found)
                    cursor = found - 1
                backward.reverse()
                if forward == backward:
                    return forward
    return None


def _column_value_kind(values: Sequence[object]) -> str | None:
    """Classify a column's non-empty cells as ``"num"``, ``"text"``, or ``None``."""
    non_empty = [str(v).strip() for v in values if v is not None and str(v).strip()]
    if not non_empty:
        return None
    num_count = sum(1 for v in non_empty if _is_numeric_cell(v))
    if num_count * 2 >= len(non_empty):
        return "num"
    if num_count == 0:
        return "text"
    return None


def _value_profile_column_positions(
    survivor_df: pd.DataFrame, piece_df: pd.DataFrame
) -> list[int] | None:
    """Right-align a narrower continuation when it clearly dropped the left text stub.

    Requires every skipped left survivor column to be purely non-numeric text,
    the continuation's leading column to be numeric, zero type mismatches on
    right-alignment, and strictly more column-type matches than left-alignment.
    """
    s_width, c_width = len(survivor_df.columns), len(piece_df.columns)
    if c_width == 0 or c_width >= s_width or len(survivor_df) == 0 or len(piece_df) == 0:
        return None
    shift = s_width - c_width
    s_kinds = [_column_value_kind(survivor_df.iloc[:, j].tolist()) for j in range(s_width)]
    c_kinds = [_column_value_kind(piece_df.iloc[:, i].tolist()) for i in range(c_width)]
    if not all(s_kinds[j] == "text" for j in range(shift)):
        return None
    if c_kinds[0] != "num":
        return None
    left_matches = sum(1 for i, ck in enumerate(c_kinds) if ck is not None and s_kinds[i] == ck)
    right_matches = sum(
        1 for i, ck in enumerate(c_kinds) if ck is not None and s_kinds[i + shift] == ck
    )
    right_mismatches = sum(
        1
        for i, ck in enumerate(c_kinds)
        if ck is not None and s_kinds[i + shift] is not None and s_kinds[i + shift] != ck
    )
    if right_mismatches == 0 and right_matches > left_matches:
        return list(range(shift, s_width))
    return None


def _ragged_continuation_pieces(s_columns: pd.Index, c_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Frames for a continuation page read with another column count than the survivor's.

    A header matching the survivor's letters, vocabulary, or a unique column
    subset is a repeat and is omitted (retaining its column labels so
    :func:`_stack_frames` aligns missing-stub continuations cleanly); synthetic
    positional integer columns (``0..k-1``) have no header to restore; any
    other header (including non-matching numeric year headers) is restored as a
    flattened data row.
    """
    if _is_synthetic_int_columns(c_df.columns):
        return [c_df]
    s_flat = flatten_dataframe_columns(s_columns)
    c_flat = flatten_dataframe_columns(c_df.columns)
    s_key = "".join(_header_key(c) for c in s_flat)
    c_key = "".join(_header_key(c) for c in c_flat)
    if (
        (s_key and s_key == c_key)
        or _shares_header_vocabulary(s_flat, c_flat)
        or _header_column_positions(s_columns, c_df.columns) is not None
    ):
        return [c_df]
    body = c_df.copy()
    body.columns = pd.RangeIndex(len(c_flat))
    header_row = pd.DataFrame([c_flat], columns=body.columns)
    return [pd.concat([header_row, body], ignore_index=True)]


def _stack_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """*frames* one under the other.

    Frames of one width carry the survivor's labels and concatenate. When a
    page was read with another column count, narrower frames check header-name
    and value-profile compatibility before padding so a continuation missing
    its left stub column does not shift values left; wider frames extend the
    survivor's labels with pandas' ``Unnamed: <k>`` placeholders.
    """
    width = max(len(frame.columns) for frame in frames)
    first_frame = frames[0]
    first = first_frame.columns
    if all(len(frame.columns) == width for frame in frames):
        aligned = [
            frame if frame.columns.equals(first) else frame.set_axis(first, axis=1)
            for frame in frames
        ]
        return pd.concat(aligned, ignore_index=True)
    blank = [f"Unnamed: {i}" for i in range(len(first), width)]
    columns: pd.Index
    if isinstance(first, pd.MultiIndex):
        columns = pd.MultiIndex.from_tuples([*first, *((name,) * first.nlevels for name in blank)])
    else:
        columns = pd.Index([*first, *blank])
    rows: list[list[object]] = []
    for idx, frame in enumerate(frames):
        positions: list[int] | None = None
        if idx > 0 and len(frame.columns) < len(first):
            positions = _header_column_positions(first, frame.columns)
            if positions is None:
                positions = _value_profile_column_positions(first_frame, frame)
        if positions is not None:
            for row in frame.itertuples(index=False, name=None):
                padded: list[object] = [""] * width
                for col_idx, val in zip(positions, row, strict=True):
                    padded[col_idx] = val
                rows.append(padded)
        else:
            for row in frame.itertuples(index=False, name=None):
                rows.append([*row, *[""] * (width - len(row))])
    return pd.DataFrame(rows, columns=columns)

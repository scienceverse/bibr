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

import pandas as pd

from bibr.paper_contents import (
    CaptionAssignment,
    CaptionAssignmentReceipt,
    PaperFigure,
    PaperTable,
)
from bibr.structure.float_images import composite_panel_image
from bibr.structure.float_labels import (
    OTHER_FIGURE_WORD,
    OTHER_TABLE_WORD,
    caption_label,
    is_continuation_caption,
    normalize_label,
)

logger = logging.getLogger(__name__)

# Bare panel markers only: a single letter (either case) or a 1-2 digit
# number, optionally parenthesized or dot-terminated. Anything with a
# descriptive tail ("A randomized trial …") is a real caption.
_BARE_PANEL_RE = re.compile(r"^\(?(?:[A-Za-z]|\d{1,2})[\).]?$")

# A caption that names its figure ("Figure 2:", "FIGURE 1 …", "Fig. 3").
_FIGURE_LABEL_NUMBER_RE = re.compile(
    rf"^(?:fig(?:ure)?\.?|{OTHER_FIGURE_WORD})\s*(\d+)\b", re.IGNORECASE
)

# The printed number the renumbering keeps as a table's id. Continuations
# match on the whole printed label instead (``caption_label``), so "Table 3.2
# (continued)" never joins "Table 3.1".
_TABLE_LABEL_RE = re.compile(rf"^(?:table|{OTHER_TABLE_WORD})\s+(\d+)\b", re.IGNORECASE)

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


def _renumber_honouring_printed_labels(objects, id_attribute: str, label_re) -> None:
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
        match = label_re.match((obj.caption or "").strip())
        if match is None:
            continue
        number = int(match.group(1))
        if number > 0 and number not in claimed:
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
    is_target = [
        _FIGURE_LABEL_NUMBER_RE.match((f.caption or "").strip()) is not None for f in figures
    ]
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
    _renumber_honouring_printed_labels(merged, "figure_id", _FIGURE_LABEL_NUMBER_RE)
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
        parts.extend(str(c) for c in table.df.columns if c is not None)
        for row in table.df.itertuples(index=False, name=None):
            parts.extend(str(v) for v in row if v is not None)
    elif table.tbl_html:
        parts.append(re.sub(r"<[^>]+>", " ", table.tbl_html))
    flat = " ".join(parts)
    if not flat:
        return False
    return bool(_EDITORIAL_COLOPHON_TABLE_RE.search(flat) or _BACKMATTER_DECL_TABLE_RE.search(flat))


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
            sid = id(survivor)
            frames = pending_frames.get(sid)
            if frames is None:
                frames = pending_frames[sid] = [survivor.df]
                pending_html[sid] = [survivor.tbl_html]
            frames.extend(pieces)
            pending_html[sid].append(table.tbl_html)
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
            table.tbl_html = "\n".join(pending_html[id(table)])
    logger.debug(
        "merge_table_continuations: %d -> %d tables (%d continuation pages merged, %d end-matter boxes dropped)",
        len(tables),
        len(result),
        merges,
        dropped,
    )
    _renumber_honouring_printed_labels(result, "table_id", _TABLE_LABEL_RE)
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


def _header_key(label: object) -> str:
    """*label* compared the way a header repeated on a later page must match.

    Each page is read on its own, so the repeat drifts: "Mean(SD)" under
    "Mean (SD)", another case, full-width letters, an en dash or a minus sign
    for a hyphen, "p value" for "p-value", "No" for "No.". Only the letters
    and digits are compared, after NFKC and casefolding.
    """
    return _NON_ALNUM_RE.sub("", normalize_label(unicodedata.normalize("NFKC", str(label))))


_HEADER_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _header_tokens(columns: pd.Index) -> set[str]:
    joined = " ".join(unicodedata.normalize("NFKC", str(c)).casefold() for c in columns)
    return set(_HEADER_TOKEN_RE.findall(joined))


def _continuation_pieces(s_columns: pd.Index, c_df: pd.DataFrame) -> list[pd.DataFrame] | None:
    """Frames to append to a survivor with *s_columns*, or None on column-count mismatch."""
    if len(s_columns) != len(c_df.columns):
        return None
    body = c_df.copy()
    body.columns = s_columns
    s_keys = [_header_key(c) for c in s_columns]
    c_keys = [_header_key(c) for c in c_df.columns]
    if c_keys == s_keys or (any(s_keys) and "".join(c_keys) == "".join(s_keys)):
        # The page repeats the header, perhaps read with other spacing, case,
        # punctuation, or a token shifted across a column boundary on a shorter
        # continuation page; the first page's labels stand and the rows align by
        # position.
        return [body]
    first_row = [_header_key(str(c).split(" / ")[0]) for c in s_columns]
    if any(c_keys) and all(c in ("", s) for c, s in zip(c_keys, first_row, strict=True)):
        # The page repeats only the first row of a header of several rows.
        return [body]
    if _shares_header_vocabulary(s_columns, c_df.columns):
        return [body]
    # Headerless continuation page: the HTML parser promoted its first data
    # row to column names — restore it and align positionally. A header that
    # differs by more than that is restored as well: a page whose first row is
    # all text looks no different, and dropping the row would lose printed
    # cells.
    header_row = pd.DataFrame([[str(c) for c in c_df.columns]], columns=s_columns)
    return [header_row, body]


def _shares_header_vocabulary(s_columns: pd.Index, c_columns: pd.Index) -> bool:
    """Whether two headers are made of the same words, however they are laid out.

    Multi-row headers on continuation pages can flatten with slightly different
    parent-spanner repetition (e.g. 2-row vs 3-row <thead> carrying the exact
    same header vocabulary). High vocabulary overlap is a repeated header.
    """
    s_toks = _header_tokens(s_columns)
    c_toks = _header_tokens(c_columns)
    overlap = s_toks & c_toks
    if len(s_toks) >= 3 and sum(1 for t in overlap if any(ch.isalpha() for ch in t)) >= 2:
        return len(overlap) / len(s_toks | c_toks) >= 0.75
    return False


def _ragged_continuation_pieces(s_columns: pd.Index, c_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Frames for a continuation page read with another column count than the survivor's.

    The cells keep their positions from the left and :func:`_stack_frames`
    pads the narrower pages. A header with the survivor's letters or words is
    a repeat and is left out; a page without a header has none to restore;
    any other header is a first row promoted to column names, restored as
    data.
    """
    s_key = "".join(_header_key(c) for c in s_columns)
    c_key = "".join(_header_key(c) for c in c_df.columns)
    if (s_key and s_key == c_key) or _shares_header_vocabulary(s_columns, c_df.columns):
        return [c_df]
    if all(isinstance(c, int) for c in c_df.columns):
        return [c_df]
    header_row = pd.DataFrame([[str(c) for c in c_df.columns]], columns=c_df.columns)
    return [header_row, c_df]


def _stack_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """*frames* one under the other.

    Frames of one width carry the survivor's labels and concatenate. When a
    page was read with another column count the rows are joined by position
    and the narrower ones end in empty cells; the survivor's labels stand and
    a column beyond them is named as pandas names a blank header.
    """
    width = max(len(frame.columns) for frame in frames)
    if all(len(frame.columns) == width for frame in frames):
        return pd.concat(frames, ignore_index=True)
    first = frames[0].columns
    blank = [f"Unnamed: {i}" for i in range(len(first), width)]
    columns: pd.Index
    if isinstance(first, pd.MultiIndex):
        columns = pd.MultiIndex.from_tuples([*first, *((name,) * first.nlevels for name in blank)])
    else:
        columns = pd.Index([*first, *blank])
    rows = [
        [*row, *[""] * (width - len(row))]
        for frame in frames
        for row in frame.itertuples(index=False, name=None)
    ]
    return pd.DataFrame(rows, columns=columns)

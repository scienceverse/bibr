"""Decode PaddleOCR-VL OTSL table output into safe canonical HTML."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

from bibr.ocr.inline_math import read_inline_math
from bibr.ocr.table_headers import detect_header_rows
from bibr.processing_warnings import ProcessingWarning, WarningCode

_MARKERS = ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>")
_MARKER_RE = re.compile("(" + "|".join(re.escape(marker) for marker in _MARKERS) + ")")
_ANCHOR_MARKERS = {"<fcel>", "<ecel>"}
_GRID_MARKERS = frozenset(_MARKERS) - {"<nl>"}
# Cells keep <sup> and <sub>, as in tables read from the text layer.
_BOLD_ITALIC_RE = re.compile(r"</?[bi]>")
_CAPTION_ROW_RE = re.compile(r"table\s+[A-Z]?\d+\s*[.:|]?\s+[^\W\d_]", re.IGNORECASE)


@dataclass(frozen=True)
class OtslDecodeResult:
    """Decoded table HTML and any recoverable structural warning."""

    html: str
    warnings: tuple[ProcessingWarning, ...] = ()


@dataclass(frozen=True)
class _Cell:
    marker: str
    content: str


@dataclass(frozen=True)
class OtslCompleteness:
    """Whether raw Paddle OTSL is a closed rectangular grid."""

    complete: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class OtslGrid:
    """Resolved rectangular OTSL grid topology (anchors, spans, and optional caption)."""

    n_rows: int
    n_cols: int
    owners: tuple[tuple[tuple[int, int], ...], ...]
    anchors: dict[tuple[int, int], str]
    extents: dict[tuple[int, int], tuple[int, int, int]]
    caption: str = ""


#: Completeness reasons that signal the generation was cut short (worth one
#: retry at a higher token budget). Everything else — ``malformed_structure``,
#: ``no_grid_cells``, ``empty`` — reproduces deterministically, so retrying
#: only burns a second full table generation.
_TRUNCATION_REASONS = frozenset({"missing_terminal_nl", "ragged_rows"})


def otsl_looks_truncated(completeness: OtslCompleteness, finish_reason: str | None) -> bool:
    """Whether a Paddle table result deserves a higher-budget retry.

    ``finish_reason == \"length\"`` is the provider saying it ran out of
    budget. A ``\"stop\"`` (or any other reported reason) means the model
    ended on EOS: at temperature 0 the same greedy decode reproduces
    identically, so even a ragged or unterminated grid is not worth a
    second generation. The structural truncation signals (an unterminated
    grid, ragged rows from a cut-off tail) only qualify when the provider
    reports no finish reason at all.
    """
    if finish_reason == "length":
        return True
    if finish_reason is not None:
        return False
    return any(reason in _TRUNCATION_REASONS for reason in completeness.reasons)


def check_otsl_completeness(raw: str) -> OtslCompleteness:
    """Validate raw OTSL before tolerant decoding pads ragged rows."""
    stripped = raw.strip()
    if not stripped:
        return OtslCompleteness(False, ("empty",))

    reasons: list[str] = []
    rows = _tokenize(stripped)
    widths = [sum(cell.marker in _GRID_MARKERS for cell in row) for row in rows]
    if not widths or not any(widths):
        reasons.append("no_grid_cells")
    elif any(width <= 0 for width in widths) or len(set(widths)) != 1:
        reasons.append("ragged_rows")
    if not stripped.endswith("<nl>"):
        reasons.append("missing_terminal_nl")

    try:
        validation_rows = [list(row) for row in rows]
        _pad_rows(validation_rows)
        _render_spanned(validation_rows)
    except ValueError:
        reasons.append("malformed_structure")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return OtslCompleteness(not unique_reasons, unique_reasons)


def decode_otsl(raw: str) -> OtslDecodeResult:
    """Decode native Paddle OTSL, preserving text if its spans are malformed."""
    stripped = raw.strip()
    if not stripped:
        # A blank table result carries no grid at all. Decoding it to
        # ``<table></table>`` used to count as filled content downstream and
        # dilute the OCR success-rate gate.
        return OtslDecodeResult("")
    # ``check_otsl_completeness`` normalises with ``.strip()`` and this did
    # not, so a single trailing newline — routine from OpenAI-compatible chat
    # completions, i.e. the default PaddleOCR-VL path — became a phantom cell
    # and destroyed the row's rowspan/colspan structure.
    rows = _tokenize(stripped)
    _pad_rows(rows)
    caption = _take_caption(rows)
    try:
        return OtslDecodeResult(_with_caption(_render_spanned(rows), caption))
    except ValueError as exc:
        return OtslDecodeResult(
            _with_caption(_render_unmerged(rows), caption),
            (ProcessingWarning(WarningCode.OCR_TABLE_MALFORMED, f"Malformed Paddle OTSL: {exc}"),),
        )


def _take_caption(rows: list[list[_Cell]]) -> str:
    """Take the table's caption out of *rows* when it was read as their first row.

    As a row over all columns it would be the header, or a part of every column's name.
    """
    first = rows[0]
    if (
        len(rows) < 3
        or len(first) < 2
        or first[0].marker != "<fcel>"
        or any(cell.marker not in ("<lcel>", "<ecel>") or cell.content for cell in first[1:])
        or any(cell.marker in ("<ucel>", "<xcel>") for cell in rows[1])
        or not _CAPTION_ROW_RE.match(first[0].content.strip())
    ):
        return ""
    return rows.pop(0)[0].content


def _with_caption(table: str, caption: str) -> str:
    if not caption:
        return table
    return table.replace("<table>", f"<table><caption>{_escape_cell(caption)}</caption>", 1)


def _tokenize(raw: str) -> list[list[_Cell]]:
    """Split exactly the OTSL structural markers into rows and cell tokens."""
    parts = _MARKER_RE.split(raw)
    rows: list[list[_Cell]] = []
    row: list[_Cell] = []

    # Whitespace between structural markers is layout, not a cell.
    if parts[0].strip():
        row.append(_Cell("<text>", parts[0]))

    for index in range(1, len(parts), 2):
        marker = parts[index]
        content = parts[index + 1]
        if marker == "<nl>":
            rows.append(row)
            row = []
            if content.strip():
                # Stray text after a row terminator precedes the next row —
                # it must open the new row, not extend the closed one.
                row.append(_Cell("<text>", content))
        elif marker in _ANCHOR_MARKERS:
            if marker == "<ecel>" and not content.strip():
                # An empty-cell marker carrying only spaces is still empty.
                content = ""
            row.append(_Cell(marker, content))
        elif not content.strip():
            # Whitespace between structural markers is layout, not a cell —
            # a continuation or empty marker carrying only spaces still
            # continues (or empties) its span.
            row.append(_Cell(marker, ""))
        else:
            row.append(_Cell(marker, content))

    if row:
        rows.append(row)
    return rows


def _pad_rows(rows: list[list[_Cell]]) -> None:
    """Pad ragged OTSL rows so continuation references share one grid."""
    width = max((len(row) for row in rows), default=0)
    for row in rows:
        row.extend(_Cell("<ecel>", "") for _ in range(width - len(row)))


def parse_otsl_grid(raw: str) -> OtslGrid | None:
    """Parse complete, rectangular Paddle OTSL into its resolved span topology.

    Returns ``None`` if *raw* is empty, ragged/truncated, or has malformed spans.
    """
    stripped = raw.strip()
    if not stripped:
        return None
    if not check_otsl_completeness(stripped).complete:
        return None
    rows = _tokenize(stripped)
    _pad_rows(rows)
    caption = _take_caption(rows)
    if not rows or not rows[0]:
        return None
    try:
        owners, anchors, extents = _resolve_grid(rows)
    except ValueError:
        return None
    n_cols = len(rows[0])
    return OtslGrid(
        n_rows=len(rows),
        n_cols=n_cols,
        owners=tuple(tuple(owner for owner in row if owner is not None) for row in owners),
        anchors=anchors,
        extents=extents,
        caption=caption,
    )


def render_otsl_grid(
    grid: OtslGrid, anchors_override: dict[tuple[int, int], str] | None = None
) -> str:
    """Render an :class:`OtslGrid` back into canonical HTML, optionally replacing cell text."""
    anchors = anchors_override if anchors_override is not None else grid.anchors
    rows_stub = [[_Cell("<fcel>", "")] * grid.n_cols for _ in range(grid.n_rows)]
    owners_list: list[list[tuple[int, int] | None]] = [list(r) for r in grid.owners]
    table_html = _render_anchors(rows_stub, owners_list, anchors, grid.extents)
    return _with_caption(table_html, grid.caption)


def _resolve_grid(
    rows: list[list[_Cell]],
) -> tuple[
    list[list[tuple[int, int] | None]],
    dict[tuple[int, int], str],
    dict[tuple[int, int], tuple[int, int, int]],
]:
    """Resolve OTSL continuation markers into owners, anchor text, and extents."""
    owners: list[list[tuple[int, int] | None]] = [[None for _ in row] for row in rows]
    anchors: dict[tuple[int, int], str] = {}
    # The last row and column of each anchor's cell, and how many places it covers.
    extents: dict[tuple[int, int], tuple[int, int, int]] = {}

    for row_index, row in enumerate(rows):
        for column_index, cell in enumerate(row):
            coordinate = (row_index, column_index)
            owner = _resolve_owner(cell.marker, owners, coordinate)
            if cell.marker in _ANCHOR_MARKERS:
                if cell.marker == "<ecel>" and cell.content:
                    raise ValueError("empty-cell marker carries text")
                anchors[owner] = cell.content
                extents[owner] = (row_index, column_index, 0)
            elif cell.content:
                raise ValueError("continuation marker carries text")

            owners[row_index][column_index] = owner
            if owner not in extents:
                raise ValueError("continuation has no anchor")
            bottom, right, places = extents[owner]
            extents[owner] = (max(bottom, row_index), max(right, column_index), places + 1)

    # No cell reaches above or left of its anchor.
    for (top, left), (bottom, right, places) in extents.items():
        if places != (bottom - top + 1) * (right - left + 1):
            raise ValueError("continuation coverage is not rectangular")

    return owners, anchors, extents


def _render_spanned(rows: list[list[_Cell]]) -> str:
    """Resolve OTSL continuation markers and render their rectangular spans."""
    owners, anchors, extents = _resolve_grid(rows)
    return _render_anchors(rows, owners, anchors, extents)


def _resolve_owner(
    marker: str,
    owners: list[list[tuple[int, int] | None]],
    coordinate: tuple[int, int],
) -> tuple[int, int]:
    """Find the anchor a structural cell marker belongs to."""
    row_index, column_index = coordinate
    if marker in _ANCHOR_MARKERS:
        return coordinate
    if marker == "<lcel>":
        if column_index == 0 or owners[row_index][column_index - 1] is None:
            raise ValueError("left continuation has no left anchor")
        return owners[row_index][column_index - 1]  # type: ignore[return-value]
    if marker == "<ucel>":
        if row_index == 0 or owners[row_index - 1][column_index] is None:
            raise ValueError("up continuation has no upper anchor")
        return owners[row_index - 1][column_index]  # type: ignore[return-value]
    if marker == "<xcel>":
        if row_index == 0 or column_index == 0:
            raise ValueError("two-dimensional continuation has no left or upper anchor")
        left = owners[row_index][column_index - 1]
        upper = owners[row_index - 1][column_index]
        if left is None or upper is None or left != upper:
            raise ValueError("two-dimensional continuation has disagreeing owners")
        return left
    raise ValueError("text appears outside a cell marker")


def _render_anchors(
    rows: list[list[_Cell]],
    owners: list[list[tuple[int, int] | None]],
    anchors: dict[tuple[int, int], str],
    extents: dict[tuple[int, int], tuple[int, int, int]],
) -> str:
    n_rows = len(rows)
    printed = {anchor: read_inline_math(content)[0] for anchor, content in anchors.items()}
    header_rows = detect_header_rows(
        [["" if owner is None else printed[owner] for owner in row] for row in owners],
        [
            (top, bottom, left, right, 1.0)
            for (top, left), (bottom, right, places) in extents.items()
            if places > 1
        ],
    )

    def _render_row(row_index: int, tag: str) -> str:
        cells: list[str] = []
        for column_index in range(len(rows[row_index])):
            anchor = (row_index, column_index)
            if owners[row_index][column_index] != anchor:
                continue
            bottom, right, _ = extents[anchor]
            row_span = bottom - row_index + 1
            column_span = right - column_index + 1
            attributes = ""
            if row_span > 1:
                attributes += f' rowspan="{row_span}"'
            if column_span > 1:
                attributes += f' colspan="{column_span}"'
            cells.append(f"<{tag}{attributes}>{_escape_cell(anchors[anchor])}</{tag}>")
        return f"<tr>{''.join(cells)}</tr>"

    if header_rows > 0:
        head_html = "".join(_render_row(r, "th") for r in range(header_rows))
        body_html = "".join(_render_row(r, "td") for r in range(header_rows, n_rows))
        return f"<table><thead>{head_html}</thead><tbody>{body_html}</tbody></table>"
    rendered_rows = [_render_row(r, "td") for r in range(n_rows)]
    return f"<table>{''.join(rendered_rows)}</table>"


def _render_unmerged(rows: list[list[_Cell]]) -> str:
    """Render every input cell separately when OTSL spans cannot be trusted."""
    rendered_rows = [
        "<tr>" + "".join(f"<td>{_escape_cell(cell.content)}</td>" for cell in row) + "</tr>"
        for row in rows
    ]
    return f"<table>{''.join(rendered_rows)}</table>"


def _escape_cell(content: str) -> str:
    """A cell's text as HTML, with its raised and lowered characters and OCR line breaks."""
    text, styled = read_inline_math(content)
    markup = html.escape(text, quote=True) if styled is None else _BOLD_ITALIC_RE.sub("", styled)
    return (
        re.sub(r"\\n(?![A-Za-z])", "<br>", markup)
        .replace("\r\n", "<br>")
        .replace("\n", "<br>")
        .replace("\r", "<br>")
    )

"""Zero-regression table arbiter and document-level font-trust tracker.

Arbitrates between three candidate representations for a born-digital table:

1. **Projected-Paddle** (:func:`bibr.ocr.table_projection.project_otsl_with_pdf_words`):
   PaddleOCR-VL-1.8 OTSL topology (rows, columns, ``rowspan``, ``colspan``,
   header hierarchy) filled with exact PDF text-layer words.
2. **AE3-TL / text-layer rebuilt table** (:mod:`bibr.ocr.table_tsr`):
   pure geometric word-box table when available.
3. **Raw-Paddle** (:func:`bibr.ocr.otsl.decode_otsl`):
   VLM-read text + OTSL structure, used on scans, untrusted/broken fonts,
   or when projection and AE3-TL are unavailable.

The arbiter enforces a strict zero-regression contract: a clean, high-confidence
AE3-TL table is never degraded by a noisy or order-violating projection, and a
broken PDF font layer is never projected over clean VLM text.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from bibr.ocr.otsl import decode_otsl, parse_otsl_grid
from bibr.ocr.table_projection import (
    PdfWord,
    TableProjectionResult,
    _has_broken_pdf_glyphs,
    _norm_key,
    project_otsl_with_pdf_words,
)

TableWinner = Literal["projected_paddle", "ae3_tl", "raw_paddle"]

_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
# 3+ separate numeric tokens crammed into a single body cell usually signals a
# collapsed column boundary (excluding parenthesized CI triples like "1.2 (0.8, 1.7)").
_MULTI_NUM_COLLISION_RE = re.compile(
    r"(?:^|\s)[-+]?\d+(?:\.\d+)?(?:\s+[-+]?\d+(?:\.\d+)?){2,}(?:\s|$)"
)


class FontTrustTracker:
    """Document-level broken-font vote accumulator across inspected pages/regions.

    A single stray replacement character in a paper is harmless, whereas repeated
    private-use / ``U+FFFD`` glyphs (``>= min_hits`` and ``>= min_broken_share``)
    indicate a systematically broken PDF font encoding where VLM visual reading
    should be trusted over PDF text-layer projection.
    """

    def __init__(self, *, min_hits: int = 5, min_broken_share: float = 0.20) -> None:
        self._min_hits = max(1, int(min_hits))
        self._min_broken_share = float(min_broken_share)
        self.total_chars = 0
        self.broken_chars = 0
        self.broken_regions = 0
        self.total_regions = 0

    def record_text(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self.total_regions += 1
        broken = 0
        non_space = 0
        for ch in cleaned:
            if ch.isspace():
                continue
            non_space += 1
            cp = ord(ch)
            if ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD):
                broken += 1
        self.total_chars += non_space
        self.broken_chars += broken
        if broken > 0:
            self.broken_regions += 1

    @property
    def broken_share(self) -> float:
        return self.broken_chars / max(1, self.total_chars)

    def is_untrusted(self) -> bool:
        return self.broken_chars >= self._min_hits and self.broken_share >= self._min_broken_share


@dataclass(frozen=True)
class TableQualityMetrics:
    """Model-agnostic conservation and geometry metrics for a 2D table grid."""

    n_rows: int
    n_cols: int
    word_conservation: float
    number_conservation: float
    extra_number_count: int
    merged_number_cells: int
    empty_cell_ratio: float
    ragged: bool


@dataclass(frozen=True)
class TableArbitrationResult:
    """Winning table representation plus full diagnostic evidence."""

    winner: TableWinner
    html: str
    reason: str
    projection: TableProjectionResult | None = None
    ae3_metrics: TableQualityMetrics | None = None
    projected_metrics: TableQualityMetrics | None = None


def _grid_from_projected(raw_otsl: str, anchors: dict[tuple[int, int], str]) -> list[list[str]]:
    grid = parse_otsl_grid(raw_otsl)
    if grid is None:
        return []
    rows: list[list[str]] = []
    for r in range(grid.n_rows):
        row_vals: list[str] = []
        seen: set[tuple[int, int]] = set()
        for c in range(grid.n_cols):
            owner = grid.owners[r][c]
            if owner in seen:
                row_vals.append("")
            else:
                seen.add(owner)
                row_vals.append(anchors.get(owner, ""))
        rows.append(row_vals)
    return rows


def score_grid_quality(
    grid: Sequence[Sequence[str]], pdf_words: Sequence[PdfWord]
) -> TableQualityMetrics:
    """Score a 2D cell grid against the table's PDF text-layer words."""
    if not grid:
        return TableQualityMetrics(0, 0, 0.0, 0.0, 0, 0, 1.0, True)

    widths = [len(row) for row in grid]
    n_rows = len(grid)
    n_cols = max(widths, default=0)
    ragged = len(set(widths)) != 1

    cell_texts = [str(cell or "").strip() for row in grid for cell in row]
    total_cells = max(1, len(cell_texts))
    empty_ratio = sum(1 for c in cell_texts if not c) / total_cells

    # Check merged numeric collisions on non-header rows (skip row 0).
    merged_num_cells = 0
    for row in grid[1:]:
        for cell in row:
            txt = str(cell or "").strip()
            if txt and "(" not in txt and _MULTI_NUM_COLLISION_RE.search(txt):
                merged_num_cells += 1

    pdf_tokens = Counter(_norm_key(w[0]) for w in pdf_words if _norm_key(w[0]))
    grid_str = " ".join(cell_texts)
    grid_tokens = Counter(_norm_key(tok) for tok in grid_str.split() if _norm_key(tok))
    if pdf_tokens:
        shared_words = sum((pdf_tokens & grid_tokens).values())
        word_cons = shared_words / sum(pdf_tokens.values())
    else:
        word_cons = 1.0

    pdf_nums = Counter(_NUM_RE.findall(" ".join(w[0] for w in pdf_words)))
    grid_nums = Counter(_NUM_RE.findall(grid_str))
    if pdf_nums:
        shared_nums = sum((pdf_nums & grid_nums).values())
        num_cons = shared_nums / sum(pdf_nums.values())
    else:
        num_cons = 1.0
    extra_nums = sum((grid_nums - pdf_nums).values())

    return TableQualityMetrics(
        n_rows=n_rows,
        n_cols=n_cols,
        word_conservation=round(word_cons, 4),
        number_conservation=round(num_cons, 4),
        extra_number_count=extra_nums,
        merged_number_cells=merged_num_cells,
        empty_cell_ratio=round(empty_ratio, 4),
        ragged=ragged,
    )


def arbitrate_table(
    raw_otsl: str,
    pdf_words: Sequence[PdfWord] | None,
    *,
    ae3_html: str | None = None,
    ae3_grid: Sequence[Sequence[str]] | None = None,
    ae3_doubtful: bool | None = None,
    ae3_kept: float | None = None,
    font_untrusted: bool = False,
) -> TableArbitrationResult:
    """Select the highest-fidelity, zero-regression table HTML.

    Uses PaddleOCR-VL OTSL + exact PDF-word projection whenever it passes
    conservation & geometric checks without regressing a verified clean AE3-TL
    table; falls back to AE3-TL or raw Paddle OTSL when projection is refused.
    """
    valid_words = [w for w in (pdf_words or ()) if (w[0] or "").strip()]
    if font_untrusted or not valid_words:
        reason = "font_untrusted" if font_untrusted else "no_pdf_words"
        return TableArbitrationResult(
            winner="raw_paddle",
            html=decode_otsl(raw_otsl).html,
            reason=reason,
        )

    # Local table-level broken-font check (independent of document tracker).
    broken_words = sum(1 for w in valid_words if _has_broken_pdf_glyphs(w[0]))
    if broken_words / len(valid_words) > 0.25:
        return TableArbitrationResult(
            winner="raw_paddle",
            html=decode_otsl(raw_otsl).html,
            reason="broken_table_font_layer",
        )

    projection = project_otsl_with_pdf_words(raw_otsl, valid_words)
    ae3_metrics = score_grid_quality(ae3_grid, valid_words) if ae3_html and ae3_grid else None
    ae3_clean = bool(
        ae3_html
        and ae3_metrics is not None
        and ae3_doubtful is False
        and (ae3_kept is None or ae3_kept >= 0.95)
        and not ae3_metrics.ragged
        and ae3_metrics.number_conservation >= 0.95
    )

    if not projection.accepted:
        if ae3_clean and ae3_html:
            return TableArbitrationResult(
                winner="ae3_tl",
                html=ae3_html,
                reason=f"projection_rejected_keep_clean_ae3:{projection.reason}",
                projection=projection,
                ae3_metrics=ae3_metrics,
            )
        return TableArbitrationResult(
            winner="raw_paddle",
            html=decode_otsl(raw_otsl).html,
            reason=f"projection_rejected_fallback_raw:{projection.reason}",
            projection=projection,
            ae3_metrics=ae3_metrics,
        )

    proj_grid = _grid_from_projected(raw_otsl, projection.projected_anchors or {})
    proj_metrics = score_grid_quality(proj_grid, valid_words)

    if ae3_clean and ae3_html and ae3_metrics is not None:
        # Strict zero-regression guard: never trade a verified clean AE3-TL
        # table for a projection that has column-order violations, more merged
        # numeric cells, or worse number conservation.
        if projection.x_order_violations > 0:
            return TableArbitrationResult(
                winner="ae3_tl",
                html=ae3_html,
                reason="projected_x_violations_keep_clean_ae3",
                projection=projection,
                ae3_metrics=ae3_metrics,
                projected_metrics=proj_metrics,
            )
        if proj_metrics.merged_number_cells > ae3_metrics.merged_number_cells:
            return TableArbitrationResult(
                winner="ae3_tl",
                html=ae3_html,
                reason="projected_merged_cols_keep_clean_ae3",
                projection=projection,
                ae3_metrics=ae3_metrics,
                projected_metrics=proj_metrics,
            )
        if proj_metrics.number_conservation + 0.02 < ae3_metrics.number_conservation:
            return TableArbitrationResult(
                winner="ae3_tl",
                html=ae3_html,
                reason="projected_lower_num_conservation_keep_clean_ae3",
                projection=projection,
                ae3_metrics=ae3_metrics,
                projected_metrics=proj_metrics,
            )

    return TableArbitrationResult(
        winner="projected_paddle",
        html=projection.html,
        reason="projected_paddle_verified",
        projection=projection,
        ae3_metrics=ae3_metrics,
        projected_metrics=proj_metrics,
    )

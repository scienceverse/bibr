"""Anti-hallucination OTSL-to-PDF-text-layer table projector.

Uses a VLM's OTSL output (e.g. PaddleOCR-VL-1.8) for **table structure**
(rows, columns, ``rowspan``, ``colspan``, header hierarchy) and layout-clean
prose/header text, while aligning **PDF text-layer words** geometrically onto
the grid to **surgically verify and repair numeric tokens** (digits, decimal
points, minus signs) without corrupting wrapped prose, headers, or rowspans.

Algorithm (Two-Pass Monotone DP + Body-Only Soft Anchors + Surgical Numeric Grounding):
1. Parse complete rectangular OTSL topology via :func:`bibr.ocr.otsl.parse_otsl_grid`.
2. Cluster upright PDF words into visual lines (y-bands), sorted top-to-bottom
   and left-to-right.
3. **Pass 1 (Monotone Row DP):** Align visual PDF lines monotonically onto OTSL
   rows (allowing many-to-one merges for wrapped multi-line cells and empty
   OTSL rows).
4. **Body-Only Soft-Anchor Column X-Estimator:** Estimate each column's
   ``[x0, x1]`` center from matched single-column (``colspan == 1``) body cells
   below headers, avoiding distortion from spanning header rows.
5. **Pass 2 (Per-Line Monotone Cell DP):** For each visual PDF line mapped to
   an OTSL row, monotonically assign every word left-to-right onto that row's
   active cell anchors using text similarity + column X-anchor proximity.
6. **Surgical Verified Numeric-Token Grounding & Gate:** Verify table-level
   glyph conservation, alignment agreement, and horizontal column monotonicity.
   For each cell independently, keep clean VLM text untouched on prose/header
   cells and matching numeric cells; surgically splice PDF text-layer numeric
   tokens in-place ONLY when numeric token count and non-numeric cell template
   lock unambiguously, the PDF font layer is clean, and the difference is a
   plausible OCR digit/decimal/sign slip — always preserving vector-drawn minus
   signs and math operators (``±``, ``≤``, ``≥``, ``×``, ``−``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from bibr.ocr.otsl import OtslGrid, parse_otsl_grid, render_otsl_grid
from bibr.ocr.table_headers import detect_header_rows

# Upright normalized word tuple: (text, x0, y0, x1, y1).
PdfWord = tuple[str, float, float, float, float]

_ALNUM_RE = re.compile(r"[a-z0-9]+")
_NUM_RE = re.compile(r"[-+−–—]?\d+(?:[.,]\d+)?")
_UNSIGNED_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NUMERIC_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"[+\-−–—]?(?:\d{1,3}(?:,\d{3})+\.\d+|\d+\.\d+|\.\d+)"
    r"(?=[a-z]{1,2}(?![A-Za-z0-9_])|[^A-Za-z0-9_]|$)"
    r"|[+\-−–—]?(?:\d{1,3}(?:,\d{3})+|\d+)(?![A-Za-z0-9_])"
    r")"
)
_TMPL_SPACE_AROUND_RE = re.compile(r"\s*([±≤≥×÷=<>()\[\]%,/])\s*")
_MATH_SYMBOL_RE = re.compile(r"[±≤≥×÷−–—αβγδεζηθικλμνξπρστυφχψωΔΣΠΩ∞≈≠√∂]")
_MIN_KEPT_WORD_SHARE = 0.95
_MIN_TEXT_AGREEMENT = 0.72
_MAX_LOW_AGREEMENT_CELL_SHARE = 0.08


@dataclass(frozen=True)
class TableProjectionResult:
    """Outcome of projecting PDF text-layer words onto an OTSL table skeleton."""

    accepted: bool
    html: str
    reason: str = ""
    kept_word_share: float = 0.0
    text_agreement: float = 0.0
    numeric_fixes: int = 0
    vlm_symbol_fallbacks: int = 0
    x_order_violations: int = 0
    projected_anchors: dict[tuple[int, int], str] | None = None


def _norm_key(text: str) -> str:
    """Canonical lowercase alphanumeric key for fuzzy VLM vs PDF alignment."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    # Normalize unicode minus/dashes to ASCII hyphen for matching.
    nfkc = nfkc.replace("−", "-").replace("–", "-").replace("—", "-")
    return "".join(_ALNUM_RE.findall(nfkc))


def _has_broken_pdf_glyphs(text: str) -> bool:
    """True when PDF text carries replacement or private-use characters."""
    for ch in text:
        cp = ord(ch)
        if ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD):
            return True
    return False


def _char_bigram_f1(a: str, b: str) -> float:
    """Fast character-bigram F1 similarity in [0, 1] on normalized alnum keys."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) == 1 or len(b) == 1:
        inter = sum(1 for ch in set(a) if ch in b)
        return (2.0 * inter) / (len(set(a)) + len(set(b)))
    bg_a: dict[str, int] = {}
    for i in range(len(a) - 1):
        g = a[i : i + 2]
        bg_a[g] = bg_a.get(g, 0) + 1
    matches = 0
    n_b = len(b) - 1
    for i in range(n_b):
        g = b[i : i + 2]
        cnt = bg_a.get(g, 0)
        if cnt > 0:
            matches += 1
            bg_a[g] = cnt - 1
    return (2.0 * matches) / ((len(a) - 1) + n_b)


def _token_similarity(pdf_text: str, vlm_text: str) -> float:
    """Combined alphanumeric bigram F1 + numeric-anchor bonus in [0, 1]."""
    ka = _norm_key(pdf_text)
    kb = _norm_key(vlm_text)
    if not ka and not kb:
        return 1.0
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    base = _char_bigram_f1(ka, kb)
    nums_a = _NUM_RE.findall(pdf_text)
    nums_b = _NUM_RE.findall(vlm_text)
    if nums_a and nums_b:
        set_b = set(nums_b)
        shared = sum(1 for n in nums_a if n in set_b)
        num_f1 = (2.0 * shared) / (len(nums_a) + len(nums_b))
        return 0.55 * base + 0.45 * num_f1
    return base


def _cluster_visual_lines(words: Sequence[PdfWord]) -> list[list[PdfWord]]:
    """Group upright PDF words into horizontal visual lines, sorted top-to-bottom."""
    valid = [w for w in words if (w[0] or "").strip()]
    if not valid:
        return []
    heights = sorted(max(1.0, float(w[4]) - float(w[2])) for w in valid)
    med_h = heights[len(heights) // 2]
    tol = max(2.0, 0.52 * med_h)

    ordered = sorted(valid, key=lambda w: ((float(w[2]) + float(w[4])) * 0.5, float(w[1])))
    lines: list[list[PdfWord]] = []
    line_y: list[tuple[float, float]] = []

    for w in ordered:
        y0, y1 = float(w[2]), float(w[4])
        cy = 0.5 * (y0 + y1)
        if not lines:
            lines.append([w])
            line_y.append((y0, y1))
            continue
        ly0, ly1 = line_y[-1]
        lcy = 0.5 * (ly0 + ly1)
        overlap = min(y1, ly1) - max(y0, ly0)
        min_h = max(1.0, min(y1 - y0, ly1 - ly0))
        if abs(cy - lcy) <= tol or (overlap / min_h) >= 0.45:
            lines[-1].append(w)
            # Running mean/union keeps line band accurate without runaway drift.
            n = len(lines[-1])
            line_y[-1] = (((ly0 * (n - 1)) + y0) / n, ((ly1 * (n - 1)) + y1) / n)
        else:
            lines.append([w])
            line_y.append((y0, y1))

    for line in lines:
        line.sort(key=lambda w: float(w[1]))
    return lines


def _row_texts(grid: OtslGrid) -> list[str]:
    """Concatenated VLM text per OTSL row (anchor cells starting or spanning that row)."""
    texts: list[str] = []
    for r in range(grid.n_rows):
        seen: set[tuple[int, int]] = set()
        parts: list[str] = []
        for c in range(grid.n_cols):
            owner = grid.owners[r][c]
            if owner in seen:
                continue
            seen.add(owner)
            txt = (grid.anchors.get(owner) or "").strip()
            if txt:
                parts.append(txt)
        texts.append(" ".join(parts))
    return texts


def _align_lines_to_rows(
    lines: Sequence[Sequence[PdfWord]],
    row_texts: Sequence[str],
) -> list[int]:
    """Pass 1: Monotone DP mapping each visual PDF line to an OTSL row index.

    Every PDF line is mapped to exactly one OTSL row ``r in [0, R)`` with
    ``map[0] <= map[1] <= ... <= map[L-1]``, permitting consecutive wrapped PDF
    lines to merge into the same OTSL row and allowing empty OTSL rows to take
    zero lines.
    """
    n_lines = len(lines)
    n_rows = len(row_texts)
    if n_lines == 0 or n_rows == 0:
        return []
    if n_rows == 1:
        return [0] * n_lines

    line_strs = [" ".join(w[0] for w in line) for line in lines]

    # Precompute similarity + gentle positional prior in [0, 1.15].
    score: list[list[float]] = [[0.0] * n_rows for _ in range(n_lines)]
    for i, lstr in enumerate(line_strs):
        pos_l = i / max(1, n_lines - 1)
        for r, rstr in enumerate(row_texts):
            pos_r = r / max(1, n_rows - 1)
            sim = _token_similarity(lstr, rstr)
            pos_prior = 0.12 * (1.0 - abs(pos_l - pos_r))
            # Slightly prefer mapping to non-empty rows when text is present.
            empty_pen = -0.25 if (lstr.strip() and not rstr.strip()) else 0.0
            score[i][r] = sim + pos_prior + empty_pen

    neg_inf = -1e9
    dp = [[neg_inf] * n_rows for _ in range(n_lines)]
    parent = [[-1] * n_rows for _ in range(n_lines)]

    for r in range(n_rows):
        # Penalize skipping leading non-empty OTSL rows slightly.
        lead_pen = -0.04 * r
        dp[0][r] = score[0][r] + lead_pen

    for i in range(1, n_lines):
        # Maintain running best over pr <= r so DP runs in O(L * R).
        best_val = neg_inf
        best_pr = 0
        for r in range(n_rows):
            # Advancing from pr < r vs staying on pr == r (wrapped continuation line).
            stay_val = dp[i - 1][r] + score[i][r] - 0.03
            if dp[i - 1][r] > best_val:
                # Candidate for strictly later rows (r' > r)
                pass
            if best_val > neg_inf:
                adv_val = best_val + score[i][r]
                if adv_val >= stay_val:
                    dp[i][r] = adv_val
                    parent[i][r] = best_pr
                else:
                    dp[i][r] = stay_val
                    parent[i][r] = r
            else:
                dp[i][r] = stay_val
                parent[i][r] = r

            # Update prefix max for next columns (prefer smaller step on ties).
            cand = dp[i - 1][r]
            if cand > best_val:
                best_val = cand
                best_pr = r

    # Backtrack from the highest-scoring final row (with small trailing-skip penalty).
    end_r = max(range(n_rows), key=lambda r: dp[n_lines - 1][r] - 0.03 * (n_rows - 1 - r))
    mapping = [0] * n_lines
    cur_r = end_r
    for i in range(n_lines - 1, -1, -1):
        mapping[i] = cur_r
        if i > 0:
            cur_r = parent[i][cur_r]
    return mapping


def _estimate_body_column_centers(
    grid: OtslGrid,
    lines: Sequence[Sequence[PdfWord]],
    line_to_row: Sequence[int],
    header_rows: int,
) -> list[float]:
    """Estimate monotone column X-centers from non-spanning body cells only."""
    col_samples: list[list[float]] = [[] for _ in range(grid.n_cols)]

    row_to_words: dict[int, list[PdfWord]] = {}
    for line, r in zip(lines, line_to_row, strict=True):
        row_to_words.setdefault(r, []).extend(line)

    # First try strict body rows (r >= header_rows); fall back to all rows if no body rows exist.
    body_start = header_rows if header_rows < grid.n_rows else 0
    for r in range(body_start, grid.n_rows):
        words = row_to_words.get(r)
        if not words:
            continue
        # Only use unambiguous single-column cells (colspan == 1).
        for c in range(grid.n_cols):
            owner = grid.owners[r][c]
            _, right, _ = grid.extents[owner]
            if right != owner[1]:
                continue  # skip colspan > 1
            vlm_txt = (grid.anchors.get(owner) or "").strip()
            vlm_key = _norm_key(vlm_txt)
            if not vlm_key:
                continue
            # Look for a strong word match (or adjacent 2-word match) on this row.
            best_sim = 0.0
            best_cx: float | None = None
            match_count = 0
            for w in words:
                sim = _token_similarity(w[0], vlm_txt)
                if sim >= 0.85:
                    match_count += 1
                if sim > best_sim:
                    best_sim = sim
                    best_cx = 0.5 * (float(w[1]) + float(w[3]))
            if best_sim >= 0.85 and match_count == 1 and best_cx is not None:
                col_samples[c].append(best_cx)

    # Compute median per column and interpolate any unobserved columns monotonically.
    all_x = [float(w[1]) for line in lines for w in line] + [
        float(w[3]) for line in lines for w in line
    ]
    x_min = min(all_x) if all_x else 0.0
    x_max = max(all_x) if all_x else 1000.0
    span = max(1.0, x_max - x_min)

    centers: list[float | None] = []
    for c in range(grid.n_cols):
        samples = sorted(col_samples[c])
        centers.append(samples[len(samples) // 2] if samples else None)

    known = [(c, cx) for c, cx in enumerate(centers) if cx is not None]
    if not known:
        return [x_min + (c + 0.5) * span / max(1, grid.n_cols) for c in range(grid.n_cols)]

    # Fill missing columns via linear interpolation / clamping.
    out = [0.0] * grid.n_cols
    for c in range(grid.n_cols):
        if centers[c] is not None:
            out[c] = float(centers[c])  # type: ignore[arg-type]
            continue
        left_known = [p for p in known if p[0] < c]
        right_known = [p for p in known if p[0] > c]
        if left_known and right_known:
            c0, x0 = left_known[-1]
            c1, x1 = right_known[0]
            frac = (c - c0) / (c1 - c0)
            out[c] = x0 + frac * (x1 - x0)
        elif left_known:
            c0, x0 = left_known[-1]
            step = (x_max - x0) / max(1, grid.n_cols - c0)
            out[c] = x0 + step * (c - c0)
        else:
            c1, x1 = right_known[0]
            step = (x1 - x_min) / max(1, c1 + 1)
            out[c] = max(x_min, x1 - step * (c1 - c))

    # Enforce weak monotonicity left-to-right.
    for c in range(1, grid.n_cols):
        if out[c] < out[c - 1]:
            out[c] = out[c - 1]
    return out


def _active_row_cells(grid: OtslGrid, row_idx: int) -> list[tuple[tuple[int, int], int, int, str]]:
    """Return ordered unique cells covering *row_idx*: ``(anchor, c_left, c_right, vlm_text)``."""
    cells: list[tuple[tuple[int, int], int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    for c in range(grid.n_cols):
        owner = grid.owners[row_idx][c]
        if owner in seen:
            continue
        seen.add(owner)
        _, right, _ = grid.extents[owner]
        cells.append((owner, owner[1], right, (grid.anchors.get(owner) or "").strip()))
    return cells


def _assign_line_words_to_cells(
    line: Sequence[PdfWord],
    cells: Sequence[tuple[tuple[int, int], int, int, str]],
    col_centers: Sequence[float],
    table_width: float,
    *,
    is_multiline_row: bool = False,
) -> dict[tuple[int, int], list[PdfWord]]:
    """Pass 2: Monotone DP partitioning one visual PDF line's words across *cells*.

    Preserves exact left-to-right word order: cell ``k`` receives a contiguous
    slice ``line[a:b]`` (possibly empty for ``<ecel>``), with every word on the
    line assigned to exactly one cell (100% glyph conservation).
    """
    n_words = len(line)
    n_cells = len(cells)
    if n_words == 0 or n_cells == 0:
        return {}
    if n_cells == 1:
        return {cells[0][0]: list(line)}

    # Expected x-center of each cell (midpoint across its spanned columns).
    cell_cx = [
        0.5 * (col_centers[c_left] + col_centers[c_right]) for _, c_left, c_right, _ in cells
    ]
    inv_w = 1.0 / max(1.0, table_width)
    # On a wrapped multi-line row, any given column may legitimately have no
    # words on a particular visual sub-line (e.g. a 1-line stub beside a 3-line
    # header), so skipping a non-empty cell on one sub-line must carry 0 penalty.
    skip_nonempty_penalty = 0.0 if is_multiline_row else -0.35

    # dp[k][j] = best score assigning words[0:j] to cells[0:k]
    neg_inf = -1e9
    dp = [[neg_inf] * (n_words + 1) for _ in range(n_cells + 1)]
    split = [[0] * (n_words + 1) for _ in range(n_cells + 1)]
    dp[0][0] = 0.0

    for k in range(1, n_cells + 1):
        _, c_left, c_right, vlm_txt = cells[k - 1]
        vlm_empty = not vlm_txt
        target_cx = cell_cx[k - 1]
        span_cols = c_right - c_left + 1
        span_bonus_w = 0.35 * span_cols / max(1, len(col_centers))

        for j in range(n_words + 1):
            # Option 1: cell k-1 takes empty slice [j:j].
            best_score = dp[k - 1][j] + (0.45 if vlm_empty else skip_nonempty_penalty)
            best_prev = j

            # Option 2: cell k-1 takes non-empty slice [p:j] for p < j.
            for p in range(j):
                if dp[k - 1][p] <= neg_inf * 0.5:
                    continue
                slice_words = line[p:j]
                slice_str = " ".join(w[0] for w in slice_words)
                slice_cx = 0.5 * (float(slice_words[0][1]) + float(slice_words[-1][3]))
                x_dist = abs(slice_cx - target_cx) * inv_w
                # Inside a colspan cell, tolerate wider horizontal offset.
                x_penalty = max(0.0, x_dist - span_bonus_w) * 2.0

                if vlm_empty:
                    # Putting words into an <ecel> is strongly discouraged unless
                    # geometry forces it.
                    cell_score = -0.9 - x_penalty
                else:
                    sim = _token_similarity(slice_str, vlm_txt)
                    # Reward substring containment for wrapped multi-line cells
                    # where one line only holds part of the cell's VLM text.
                    k_slice = _norm_key(slice_str)
                    k_vlm = _norm_key(vlm_txt)
                    if k_slice and k_vlm and k_slice in k_vlm:
                        sim = max(sim, 0.78 + 0.22 * (len(k_slice) / len(k_vlm)))
                    mismatch_pen = -0.45 if (is_multiline_row and sim < 0.15) else 0.0
                    cell_score = 1.8 * sim + mismatch_pen - x_penalty

                cand = dp[k - 1][p] + cell_score
                if cand > best_score:
                    best_score = cand
                    best_prev = p

            dp[k][j] = best_score
            split[k][j] = best_prev

    assigned: dict[tuple[int, int], list[PdfWord]] = {}
    j = n_words
    for k in range(n_cells, 0, -1):
        p = split[k][j]
        if p < j:
            assigned[cells[k - 1][0]] = list(line[p:j])
        j = p
    return assigned


def _norm_signed_nums(text: str) -> list[str]:
    norm = (text or "").replace("−", "-").replace("–", "-").replace("—", "-")
    return _NUM_RE.findall(norm)


def _levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    """Exact Levenshtein distance capped at ``max_dist + 1`` for short tokens."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[lb]


def _split_num_sign(tok: str) -> tuple[bool, bool, str]:
    """Return ``(is_neg, is_pos, unsigned_body)`` for a numeric token."""
    if tok.startswith(("-", "−", "–", "—")):
        return True, False, tok[1:]
    if tok.startswith("+"):
        return False, True, tok[1:]
    return False, False, tok


def _canonical_unsigned(unsigned: str) -> str:
    """Canonical unsigned number for equality comparison (strip commas, pad leading dot)."""
    u = unsigned.replace(",", "")
    if u.startswith("."):
        return "0" + u
    return u


def _normalize_cell_template(text: str) -> str:
    """Replace numeric spans with '#' and normalize spacing/punctuation."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    nfkc = nfkc.replace("−", "-").replace("–", "-").replace("—", "-")
    tmpl = _NUMERIC_SPAN_RE.sub("#", nfkc)
    tmpl = re.sub(r"\s+", " ", tmpl).strip()
    tmpl = _TMPL_SPACE_AROUND_RE.sub(r"\1", tmpl)
    return tmpl


def _templates_compatible(vlm_text: str, pdf_text: str) -> bool:
    """True when non-numeric structure around numbers matches closely enough to repair."""
    vt = _normalize_cell_template(vlm_text)
    pt = _normalize_cell_template(pdf_text)
    if vt == pt:
        return True
    va = _norm_key(vt.replace("#", ""))
    pa = _norm_key(pt.replace("#", ""))
    if not va and not pa:
        v_brackets = "".join(ch for ch in vt if ch in "()[]%")
        p_brackets = "".join(ch for ch in pt if ch in "()[]%")
        return v_brackets == p_brackets
    return _char_bigram_f1(va, pa) >= 0.85


def _reconcile_cell_text(pdf_text: str, vlm_text: str) -> tuple[str, bool, bool]:
    """Surgically verify and repair numeric tokens in *vlm_text* using *pdf_text*.

    Follows a strict "first, do no harm" contract verified on publisher JATS
    ground truth:
    - Prose, header, and wrapped multi-line text cells stay on clean *vlm_text*
      so 1D line/column DP boundaries never cause cross-cell word bleed.
    - Numeric cells whose digits already match *pdf_text* keep *vlm_text*
      verbatim (preserving vector-drawn minus signs, ``±`` operators, spacing,
      and footnote markers).
    - A cell is repaired in-place ONLY when *pdf_text* is font-clean, both
      sides have the exact same count of numeric tokens, the surrounding
      non-numeric cell template locks unambiguously, and each modified token is
      a plausible OCR digit, decimal-point, or dropped-minus-sign slip.

    Returns ``(chosen_text, was_numeric_fix, used_vlm_fallback)``.
    """
    pdf_clean = pdf_text.strip()
    vlm_clean = vlm_text.strip()

    if not vlm_clean:
        return "", False, False

    if not pdf_clean:
        if not _ALNUM_RE.search(vlm_clean) and _MATH_SYMBOL_RE.search(vlm_clean):
            return vlm_clean, False, True
        return vlm_clean, False, False

    # Broken/PUA font glyph in PDF text layer -> trust VLM directly.
    if _has_broken_pdf_glyphs(pdf_clean) and not _has_broken_pdf_glyphs(vlm_clean):
        return vlm_clean, False, True

    vlm_spans = list(_NUMERIC_SPAN_RE.finditer(vlm_clean))
    pdf_spans = list(_NUMERIC_SPAN_RE.finditer(pdf_clean))
    if not vlm_spans:
        return vlm_clean, False, False

    # Detect vector-drawn minus signs or math operators omitted by the PDF text layer.
    vlm_signed = _norm_signed_nums(vlm_clean)
    pdf_signed = _norm_signed_nums(pdf_clean)
    vlm_unsigned_all = _UNSIGNED_NUM_RE.findall(vlm_clean)
    pdf_unsigned_all = _UNSIGNED_NUM_RE.findall(pdf_clean)
    vlm_has_extra_minus = (
        bool(vlm_signed)
        and vlm_unsigned_all == pdf_unsigned_all
        and any(
            v.startswith("-") and not p.startswith("-")
            for p, v in zip(pdf_signed, vlm_signed, strict=True)
        )
    )
    vlm_has_extra_math = bool(
        _MATH_SYMBOL_RE.search(vlm_clean)
        and not _MATH_SYMBOL_RE.search(pdf_clean)
        and pdf_signed == vlm_signed
    )
    if vlm_has_extra_minus or vlm_has_extra_math:
        return vlm_clean, False, True

    # Surgical lock: exact same count of numeric tokens and compatible template.
    if len(vlm_spans) != len(pdf_spans):
        return vlm_clean, False, False
    if not _templates_compatible(vlm_clean, pdf_clean):
        return vlm_clean, False, False

    replacements: list[tuple[int, int, str]] = []
    for vm, pm in zip(vlm_spans, pdf_spans, strict=True):
        v_raw = vm.group(1)
        p_raw = pm.group(1)
        v_neg, _v_pos, v_u_raw = _split_num_sign(v_raw)
        p_neg, _p_pos, p_u_raw = _split_num_sign(p_raw)
        v_eq = _canonical_unsigned(v_u_raw)
        p_eq = _canonical_unsigned(p_u_raw)

        if v_eq == p_eq:
            if v_neg and not p_neg:
                continue
            if p_neg and not v_neg and v_eq not in ("0", "0.0", "0.00", "0.000"):
                replacements.append((vm.start(1), vm.end(1), "-" + v_u_raw))
            continue

        # Do not insert a second decimal dot when Paddle splits inline LaTeX
        # across the decimal point (e.g. "p = .$018^{*}$" vs PDF "p = .018*").
        if (
            p_u_raw.startswith(".")
            and not v_u_raw.startswith(".")
            and v_u_raw == p_u_raw[1:]
            and re.search(r"\.\s*\$\s*$", vlm_clean[: vm.start(1)])
        ):
            continue

        # Unsigned magnitudes differ: accept ONLY a plausible OCR slip / decimal drop.
        v_cmp = v_u_raw.replace(",", "")
        p_cmp = p_u_raw.replace(",", "")
        max_d = 1 if min(len(v_cmp), len(p_cmp)) <= 2 else 2
        if abs(len(v_cmp) - len(p_cmp)) > 1:
            continue
        if _levenshtein_bounded(v_cmp, p_cmp, max_d) > max_d:
            continue

        # Preserve VLM's vector-drawn minus sign if PDF omitted it.
        repaired = ("-" + p_u_raw) if (v_neg or p_neg) else p_raw
        replacements.append((vm.start(1), vm.end(1), repaired))

    if not replacements:
        return vlm_clean, False, False

    out = vlm_clean
    for start, end, rep in reversed(replacements):
        out = out[:start] + rep + out[end:]
    return out, True, False


def project_otsl_with_pdf_words(
    raw_otsl: str,
    pdf_words: Sequence[PdfWord],
) -> TableProjectionResult:
    """Project exact PDF text-layer words onto a PaddleOCR-VL OTSL table grid.

    Returns a :class:`TableProjectionResult` with ``accepted=True`` and canonical
    HTML when the projection passes glyph conservation, text agreement, and
    column-order verification; otherwise returns ``accepted=False`` with a
    diagnostic ``reason`` so the caller can fall back safely without regression.
    """
    grid = parse_otsl_grid(raw_otsl)
    if grid is None:
        return TableProjectionResult(False, "", reason="incomplete_or_malformed_otsl")

    valid_words = [w for w in pdf_words if (w[0] or "").strip()]
    if not valid_words:
        return TableProjectionResult(False, "", reason="no_pdf_words")

    # Refuse projection when the PDF text layer itself is predominantly garbled.
    broken_words = sum(1 for w in valid_words if _has_broken_pdf_glyphs(w[0]))
    if broken_words / len(valid_words) > 0.25:
        return TableProjectionResult(False, "", reason="broken_pdf_font_layer")

    lines = _cluster_visual_lines(valid_words)
    if not lines:
        return TableProjectionResult(False, "", reason="no_visual_lines")

    r_texts = _row_texts(grid)
    line_to_row = _align_lines_to_rows(lines, r_texts)

    # Determine header rows so column centers come strictly from body cells.
    header_rows = detect_header_rows(
        [[grid.anchors.get(owner, "") for owner in row] for row in grid.owners],
        [
            (top, bottom, left, right, 1.0)
            for (top, left), (bottom, right, places) in grid.extents.items()
            if places > 1
        ],
    )
    col_centers = _estimate_body_column_centers(grid, lines, line_to_row, header_rows)

    all_x = [float(w[1]) for w in valid_words] + [float(w[3]) for w in valid_words]
    table_width = max(1.0, max(all_x) - min(all_x))

    # Count visual lines mapped per OTSL row so wrapped multi-line rows use
    # zero skip penalty in Pass 2 DP.
    row_line_counts: dict[int, int] = {}
    for r in line_to_row:
        row_line_counts[r] = row_line_counts.get(r, 0) + 1

    # Pass 2: assign every visual line's words monotonically to that row's active cells.
    anchor_lines: dict[tuple[int, int], list[list[PdfWord]]] = {}
    placed_words = 0
    for line, r in zip(lines, line_to_row, strict=True):
        cells = _active_row_cells(grid, r)
        line_map = _assign_line_words_to_cells(
            line,
            cells,
            col_centers,
            table_width,
            is_multiline_row=row_line_counts.get(r, 1) > 1,
        )
        for anchor, ws in line_map.items():
            anchor_lines.setdefault(anchor, []).append(ws)
            placed_words += len(ws)

    kept_share = placed_words / max(1, len(valid_words))
    if kept_share < _MIN_KEPT_WORD_SHARE:
        return TableProjectionResult(
            False,
            "",
            reason="glyph_conservation_failed",
            kept_word_share=kept_share,
        )

    # Reconcile cell text, measure agreement, and check horizontal monotonicity.
    projected_anchors: dict[tuple[int, int], str] = {}
    sim_weighted = 0.0
    sim_weight = 0.0
    numeric_fixes = 0
    vlm_fallbacks = 0
    nonempty_cells = 0
    low_agreement_cells = 0

    for anchor, vlm_text in grid.anchors.items():
        word_lines = anchor_lines.get(anchor, [])
        pdf_cell_str = "\n".join(" ".join(w[0] for w in wl) for wl in word_lines)
        chosen, is_num_fix, is_fallback = _reconcile_cell_text(pdf_cell_str, vlm_text)
        projected_anchors[anchor] = chosen
        if is_num_fix:
            numeric_fixes += 1
        if is_fallback:
            vlm_fallbacks += 1

        weight = max(1, len(_norm_key(vlm_text)), len(_norm_key(pdf_cell_str)))
        if (vlm_text or "").strip() or pdf_cell_str.strip():
            # Always evaluate table-level agreement on the raw geometric PDF->VLM
            # alignment so misaligned or unrelated PDF text layers are rejected.
            align_sim = _token_similarity(pdf_cell_str, vlm_text)
            sim_weighted += align_sim * weight
            sim_weight += weight
            nonempty_cells += 1
            if align_sim < 0.60 and not is_num_fix and not is_fallback:
                low_agreement_cells += 1

    text_agreement = (sim_weighted / sim_weight) if sim_weight > 0 else 1.0
    low_cell_share = low_agreement_cells / max(1, nonempty_cells)

    # Check horizontal x-order consistency across adjacent cells in every row:
    # (1) cell horizontal centers must be strictly non-decreasing left-to-right, and
    # (2) no cell's bounding span may extend past the horizontal center of the next
    # cell (catches cross-column word bleed while tolerating slight header overhang).
    x_violations = 0
    tol_x = 0.02 * table_width
    for r in range(grid.n_rows):
        cells = _active_row_cells(grid, r)
        prev_cx: float | None = None
        prev_x1: float | None = None
        for anchor, _, _, _ in cells:
            wlines = anchor_lines.get(anchor)
            if not wlines:
                continue
            words_flat = [w for wl in wlines for w in wl]
            x1 = max(float(w[3]) for w in words_flat)
            cx = sum(0.5 * (float(w[1]) + float(w[3])) for w in words_flat) / len(words_flat)
            if prev_cx is not None and (
                cx < prev_cx - tol_x or (prev_x1 is not None and prev_x1 > cx + tol_x)
            ):
                x_violations += 1
            prev_cx = cx
            prev_x1 = x1

    if text_agreement < _MIN_TEXT_AGREEMENT:
        return TableProjectionResult(
            False,
            "",
            reason=f"low_text_agreement:{text_agreement:.2f}",
            kept_word_share=kept_share,
            text_agreement=text_agreement,
            numeric_fixes=numeric_fixes,
            vlm_symbol_fallbacks=vlm_fallbacks,
            x_order_violations=x_violations,
        )
    if low_cell_share > _MAX_LOW_AGREEMENT_CELL_SHARE or x_violations > 0:
        return TableProjectionResult(
            False,
            "",
            reason=(
                f"x_order_violations:{x_violations}"
                if x_violations > 0
                else f"cell_bleed_mismatch:{low_cell_share:.2f}"
            ),
            kept_word_share=kept_share,
            text_agreement=text_agreement,
            numeric_fixes=numeric_fixes,
            vlm_symbol_fallbacks=vlm_fallbacks,
            x_order_violations=x_violations,
        )

    projected_html = render_otsl_grid(grid, anchors_override=projected_anchors)
    return TableProjectionResult(
        accepted=True,
        html=projected_html,
        kept_word_share=kept_share,
        text_agreement=text_agreement,
        numeric_fixes=numeric_fixes,
        vlm_symbol_fallbacks=vlm_fallbacks,
        x_order_violations=x_violations,
        projected_anchors=projected_anchors,
    )


def attach_table_pdf_words(
    regions: Sequence[dict],
    page_chars: Sequence[tuple[str, tuple[float, float, float, float]]],
    *,
    crop_box: tuple[float, float, float, float],
    rotation: int,
    page_height_pt: float,
) -> int:
    """Attach upright PDF table words and median font size onto unfilled table regions.

    Runs in pure Python after ``inspect_pdf`` releases ``pdfium_lock``; fast-paths
    immediately when no unfilled ``table`` regions exist on the page. Returns the
    number of table regions annotated.
    """
    unfilled_tables = [
        r
        for r in regions
        if r.get("task_type") == "table"
        and not r.get("_native_text_used")
        and r.get("bbox_2d")
        and len(r["bbox_2d"]) >= 4
    ]
    if not unfilled_tables or not page_chars:
        return 0

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox
    from bibr.ocr.text_layer import _collect_table_chars
    from bibr.ocr.text_layer_tables import build_table_structure

    cx0, cy0, cx1, cy1 = crop_box
    crop_w = (cx1 - cx0) or 1.0
    crop_h = (cy1 - cy0) or 1.0
    if rotation % 180:
        aspect: float | None = crop_w / crop_h if crop_h > 0 else None
    else:
        aspect = crop_h / crop_w if crop_w > 0 else None

    layout_chars: list[tuple[str, tuple[float, float, float, float]]] = []
    if rotation == 0:
        append = layout_chars.append
        for ch, box in page_chars:
            if not ch:
                continue
            left, bottom, right, top = box
            u1 = (left - cx0) / crop_w * 1000.0
            u2 = (right - cx0) / crop_w * 1000.0
            v1 = (cy1 - top) / crop_h * 1000.0
            v2 = (cy1 - bottom) / crop_h * 1000.0
            append(
                (
                    ch,
                    (
                        u1 if u1 <= u2 else u2,
                        v1 if v1 <= v2 else v2,
                        u2 if u2 >= u1 else u1,
                        v2 if v2 >= v1 else v1,
                    ),
                )
            )
    else:
        for ch, box in page_chars:
            if not ch:
                continue
            nb = _pdf_points_to_normalized_bbox(box, crop_box, rotation)
            layout_chars.append((ch, (nb[0], nb[1], nb[2], nb[3])))

    if not layout_chars:
        return 0

    annotated = 0
    for region in unfilled_tables:
        bbox = region["bbox_2d"]
        chars = _collect_table_chars(
            layout_chars,
            x0=max(0.0, float(bbox[0]) - 2.0),
            y0=float(bbox[1]),
            x1=min(1000.0, float(bbox[2]) + 2.0),
            y1=float(bbox[3]),
        )
        if not chars:
            continue
        tsr_meta: dict = {}
        rebuilt = build_table_structure(chars, aspect=aspect, tsr_meta=tsr_meta)
        words_turned = tsr_meta.get("words_turned")
        if rebuilt is None or not words_turned:
            continue
        region["_table_pdf_words"] = words_turned
        if page_height_pt > 0:
            heights_pt = sorted(
                (abs(float(w[4]) - float(w[2])) / 1000.0) * page_height_pt
                for w in words_turned
                if abs(float(w[4]) - float(w[2])) > 0.5
            )
            if heights_pt:
                region["_table_font_pt"] = round(heights_pt[len(heights_pt) // 2], 2)
        annotated += 1
    return annotated

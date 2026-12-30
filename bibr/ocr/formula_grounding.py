"""Grounded equation anti-hallucination verifier and safe numeric repair.

Display equations have 2D layout (fractions, limits, matrices, custom math
fonts whose glyphs map to PUA/ASCII codes), so naive word-by-word PDF text
projection is unsafe. Instead, this module verifies VLM-generated LaTeX
against:

1. **Structural LaTeX sanity:** balanced braces ``{...}``, matched
   ``\\begin{env}``/``\\end{env}`` pairs, and absence of runaway repetition
   loops (a common VLM hallucination failure mode on small/blurry equations).
2. **Anchored numeric grounding:** compares multi-digit / decimal constants
   (e.g. ``0.043``, ``1.96``, ``256``) between the VLM LaTeX and the clean
   subset of the PDF text layer inside the formula box.
3. **Conservative 1-to-1 single-digit typo repair:** optionally repairs an
   unambiguous 1-character digit hallucination (same length, same decimal
   position, 1-to-1 ordered constant count match, non-command/non-exponent
   slot) while never altering structurally divergent expressions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bibr.ocr.table_projection import _has_broken_pdf_glyphs

# Multi-digit integers (>= 2 digits) or decimal constants (e.g. 0.043, 12.5).
# Single standalone digits (0-9) are excluded because exponents (^2), subscripts
# (_1), and equation-layout indices frequently drop or reorder in PDF text streams.
_TRUSTED_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\d+\.\d+|\d{2,})(?![A-Za-z0-9_.])")

# LaTeX commands whose brace arguments hold formatting/layout dimensions or
# equation labels rather than mathematical constants.
_IGNORED_LATEX_ARG_RE = re.compile(
    r"\\(?:tag|label|hspace|vspace|kern|mkern|arraystretch|rule|phantom)\s*\*?\s*\{[^{}]*\}"
)
_LENGTH_UNIT_RE = re.compile(r"(?:\d+\.\d+|\d+)\s*(?:pt|em|ex|mm|cm|in|mu|sp)\b")
_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")
# Trailing equation number in PDF text, e.g. "(12)" or "(2a)" or "[3.1]".
_TRAILING_EQ_TAG_RE = re.compile(r"(?:^|\s)\((\d+[A-Za-z]?(?:\.\d+)?)\)\s*$")
# Detect runaway repetition of >= 5 identical chunks of length >= 4.
_REPEAT_LOOP_RE = re.compile(r"(.{4,40}?)(?:\s*\1){4,}")


@dataclass(frozen=True)
class FormulaGroundingResult:
    """Verification and optional safe numeric repair result for one equation."""

    latex: str
    verified: bool
    unbalanced_braces: bool = False
    unbalanced_envs: bool = False
    has_repetition_loop: bool = False
    numeric_drift_before: int = 0
    numeric_drift_after: int = 0
    repairs: tuple[tuple[str, str], ...] = ()
    detected_tag: str | None = None
    reason: str = ""


def _braces_balanced(latex: str) -> bool:
    depth = 0
    i = 0
    n = len(latex)
    while i < n:
        ch = latex[i]
        if ch == "\\" and i + 1 < n:
            i += 2  # skip escaped brace \{ or \}
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _envs_balanced(latex: str) -> bool:
    stack: list[str] = []
    for kind, name in _ENV_RE.findall(latex):
        if kind == "begin":
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                return False
            stack.pop()
    return not stack


def _has_repetition_loop(latex: str) -> bool:
    compact = re.sub(r"\s+", " ", latex).strip()
    if len(compact) < 28:
        return False
    # Ignore legitimate column specifiers like {ccccccc} or \ldots / alignment runs.
    stripped = re.sub(r"\\begin\{[A-Za-z0-9*]+\}\{[lcr|p{}\s]+\}", "", compact)
    m = _REPEAT_LOOP_RE.search(stripped)
    if not m:
        return False
    unit = m.group(1).strip()
    # Ignore pure whitespace/ampersand alignment fillers like "& & & & &".
    return bool(re.search(r"[A-Za-z0-9]", unit))


def _masked_latex_for_numbers(latex: str) -> str:
    """Blank out non-math formatting arguments (same string length for span indexing)."""
    chars = list(latex)
    for pattern in (_IGNORED_LATEX_ARG_RE, _LENGTH_UNIT_RE):
        for m in pattern.finditer(latex):
            for idx in range(m.start(), m.end()):
                chars[idx] = " "
    return "".join(chars)


def _extract_trusted_number_spans(latex: str) -> list[tuple[int, int, str]]:
    masked = _masked_latex_for_numbers(latex)
    spans: list[tuple[int, int, str]] = []
    for m in _TRUSTED_NUM_RE.finditer(masked):
        start, end = m.start(), m.end()
        # Skip exponents/subscripts immediately preceded by ^ or _ (e.g. x^10 or a_12).
        if start > 0 and masked[start - 1] in ("^", "_"):
            continue
        spans.append((start, end, m.group(0)))
    return spans


def _is_single_digit_typo(a: str, b: str) -> bool:
    """True when *a* and *b* have identical length, decimal position, and 1 differing digit."""
    if len(a) != len(b) or a == b:
        return False
    if a.find(".") != b.find("."):
        return False
    diffs = 0
    for ca, cb in zip(a, b, strict=True):
        if ca != cb:
            if not (ca.isdigit() and cb.isdigit()):
                return False
            diffs += 1
            if diffs > 1:
                return False
    return diffs == 1


def verify_and_ground_formula(
    vlm_latex: str,
    pdf_text: str | None = None,
    *,
    allow_numeric_repair: bool = True,
) -> FormulaGroundingResult:
    """Verify VLM formula LaTeX and safely repair unambiguous 1-digit numeric typos.

    Never fabricates or restructures LaTeX; only replaces a multi-digit/decimal
    constant when the VLM and clean PDF text have a 1-to-1 ordered sequence of
    constants and the pair differs by exactly one digit at the same decimal
    position.
    """
    raw = (vlm_latex or "").strip()
    if not raw:
        return FormulaGroundingResult(raw, verified=False, reason="empty_formula")

    unbalanced_braces = not _braces_balanced(raw)
    unbalanced_envs = not _envs_balanced(raw)
    rep_loop = _has_repetition_loop(raw)

    detected_tag: str | None = None
    pdf_clean = (pdf_text or "").strip()
    if pdf_clean and "\\tag{" not in raw:
        tag_m = _TRAILING_EQ_TAG_RE.search(pdf_clean)
        if tag_m:
            detected_tag = tag_m.group(1)
            # Remove the trailing equation label before numeric constant comparison.
            pdf_clean = pdf_clean[: tag_m.start()].strip()

    if not pdf_clean or _has_broken_pdf_glyphs(pdf_clean):
        ok = not (unbalanced_braces or unbalanced_envs or rep_loop)
        reasons = [
            r
            for flag, r in (
                (unbalanced_braces, "unbalanced_braces"),
                (unbalanced_envs, "unbalanced_envs"),
                (rep_loop, "repetition_loop"),
            )
            if flag
        ]
        return FormulaGroundingResult(
            latex=raw,
            verified=ok,
            unbalanced_braces=unbalanced_braces,
            unbalanced_envs=unbalanced_envs,
            has_repetition_loop=rep_loop,
            detected_tag=detected_tag,
            reason=",".join(reasons) if reasons else "syntax_only_ok",
        )

    vlm_spans = _extract_trusted_number_spans(raw)
    pdf_nums = _TRUSTED_NUM_RE.findall(pdf_clean)
    vlm_nums = [val for _, _, val in vlm_spans]
    if sorted(vlm_nums) == sorted(pdf_nums):
        # In another order: the text of a fraction can start with its denominator.
        pdf_nums = vlm_nums

    drift_before = sum(1 for a, b in zip(vlm_nums, pdf_nums, strict=False) if a != b) + abs(
        len(vlm_nums) - len(pdf_nums)
    )

    repaired = raw
    repairs: list[tuple[str, str]] = []
    if allow_numeric_repair and vlm_spans and len(vlm_spans) == len(pdf_nums):
        # Apply replacements right-to-left so earlier string offsets remain valid.
        edits: list[tuple[int, int, str, str]] = []
        for (start, end, v_val), p_val in zip(vlm_spans, pdf_nums, strict=True):
            if v_val != p_val and _is_single_digit_typo(v_val, p_val):
                edits.append((start, end, v_val, p_val))
        for start, end, v_val, p_val in reversed(edits):
            repaired = repaired[:start] + p_val + repaired[end:]
            repairs.append((v_val, p_val))
        repairs.reverse()

    after_nums = [val for _, _, val in _extract_trusted_number_spans(repaired)]
    drift_after = sum(1 for a, b in zip(after_nums, pdf_nums, strict=False) if a != b) + abs(
        len(after_nums) - len(pdf_nums)
    )

    reasons = [
        r
        for flag, r in (
            (unbalanced_braces, "unbalanced_braces"),
            (unbalanced_envs, "unbalanced_envs"),
            (rep_loop, "repetition_loop"),
            (drift_after > 0, f"unrepaired_numeric_drift:{drift_after}"),
        )
        if flag
    ]
    return FormulaGroundingResult(
        latex=repaired,
        verified=not reasons,
        unbalanced_braces=unbalanced_braces,
        unbalanced_envs=unbalanced_envs,
        has_repetition_loop=rep_loop,
        numeric_drift_before=drift_before,
        numeric_drift_after=drift_after,
        repairs=tuple(repairs),
        detected_tag=detected_tag,
        reason=",".join(reasons) if reasons else ("repaired_ok" if repairs else "verified"),
    )


def attach_formula_pdf_text(
    regions: list[dict],
    page_chars: list[tuple[str, tuple[float, float, float, float]]],
    *,
    crop_box: tuple[float, float, float, float],
    rotation: int,
) -> int:
    """Attach raw PDF text inside unfilled ``formula`` regions for numeric grounding.

    Runs in pure Python after ``inspect_pdf`` releases ``pdfium_lock``; fast-paths
    immediately when no unfilled formula regions exist on the page.
    """
    unfilled = [
        r
        for r in regions
        if r.get("task_type") == "formula"
        and not r.get("_native_text_used")
        and r.get("bbox_2d")
        and len(r["bbox_2d"]) >= 4
    ]
    if not unfilled or not page_chars:
        return 0

    from bibr.ocr.native_text import _pdf_points_to_normalized_bbox

    cx0, cy0, cx1, cy1 = crop_box
    crop_w = (cx1 - cx0) or 1.0
    crop_h = (cy1 - cy0) or 1.0

    # Pre-project glyph centers into 0..1000 layout coordinates once per page.
    projected: list[tuple[str, float, float]] = []
    if rotation == 0:
        for ch, box in page_chars:
            if not ch:
                continue
            left, bottom, right, top = box
            cx = (((left + right) * 0.5) - cx0) / crop_w * 1000.0
            cy = (cy1 - ((bottom + top) * 0.5)) / crop_h * 1000.0
            projected.append((ch, cx, cy))
    else:
        for ch, box in page_chars:
            if not ch:
                continue
            nb = _pdf_points_to_normalized_bbox(box, crop_box, rotation)
            projected.append((ch, 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])))

    annotated = 0
    for region in unfilled:
        x0, y0, x1, y1 = (float(v) for v in region["bbox_2d"][:4])
        # Slight horizontal pad (+15 layout units) catches right-edge equation tags.
        x0_p, x1_p = max(0.0, x0 - 4.0), min(1000.0, x1 + 15.0)
        chars = [ch for ch, cx, cy in projected if x0_p <= cx <= x1_p and y0 <= cy <= y1]
        text = "".join(chars).strip()
        if text:
            region["_formula_pdf_text"] = text
            annotated += 1
    return annotated

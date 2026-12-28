"""OCR post-processing utilities.

Extracted from bibr._vendor.glmocr — standalone functions for merging
formula numbers, hyphenated text blocks, bullet-point inference, and
OCR content cleaning (repeated-content / hallucination removal, \t
stripping, punctuation collapsing, numbered-list normalisation).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# ---------------------------------------------------------------------------
# OCR content cleaning (ported from vendored ResultFormatter._clean_content
# and result_postprocess_utils)
# ---------------------------------------------------------------------------

# Numbered-list normalization: "(1)text" or "(A)text" → "(1) text"
_NUMBERED_PAREN_RE = re.compile(r"^(\(|\uff08)(\d+|[A-Za-z])(\)|\uff09)(.+)$")
# "1.text" or "1)text" or "A)text" → "1. text" etc.
_NUMBERED_DOT_RE = re.compile(r"^(\d+|[A-Za-z])(\.|\)|\uff09)(.+)$")

# The star of a contact line, which the OCR model writes as a Markdown bullet:
# "- name@host". A list of addresses has more than one such line.
_ADDRESS = r"(?=[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b)"
_BULLET_ADDRESS_RE = re.compile(r"^[ \t]*-[ \t]+" + _ADDRESS, re.MULTILINE)
STARRED_ADDRESS_RE = re.compile(r"\*[ \t]+" + _ADDRESS)

# A leading literal "\t" is a GLM-OCR tab artifact in prose, but in a formula
# it is the start of \theta, \tau, \text, \tilde or \times.  Formula regions
# strip a leading one only when no command name follows.  A trailing one
# cannot start a command, so every region strips it the same way.
_LEADING_TAB_RE = re.compile(r"^(\\t)+")
_FORMULA_LEADING_TAB_RE = re.compile(r"^(?:\\t(?![A-Za-z]))+")
_DOT_RUN_RE = re.compile(r"\.{3,}")
_MIDDOT_RUN_RE = re.compile(r"\u00b7{3,}")
_UNDERSCORE_RUN_RE = re.compile(r"_{3,}")
_ESC_UNDERSCORE_RUN_RE = re.compile(r"(?:\\_){3,}")
# Repeat filter length thresholds: full filtering at >= 2,048 chars and guarded
# catastrophic-loop filtering down to 256 chars (catching shorter VLM decode
# loops without touching legitimate repetitive tables or citations).
_LONG_REPEAT_MIN_CHARS = 2048
_SHORT_REPEAT_MIN_CHARS = 256
_SHORT_REPEAT_MIN_REMOVED_CHARS = 120
_SHORT_REPEAT_MIN_REMOVED_SHARE = 0.40
_HTML_TABLE_MARKUP_RE = re.compile(r"<(?:table|tr|td|th)\b", re.IGNORECASE)
_PIPE_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _strip_trailing_tabs(s: str) -> str:
    """Linear-time equivalent of ``re.sub(r'(\\t)+$', '', s)``."""
    if s.endswith(r"\t"):
        end = len(s)
        while end >= 2 and s[end - 2 : end] == r"\t":
            end -= 2
        return s[:end]
    # Python's ``$`` also matches immediately before a single trailing ``\n``.
    if s.endswith("\\t\n"):
        end = len(s) - 1
        while end >= 2 and s[end - 2 : end] == r"\t":
            end -= 2
        return s[:end] + "\n"
    return s


# Punctuation that attaches to the token before it: a space in front of it
# would split "(1)–(3)" or "(a), (b)".
_ATTACHED_PUNCTUATION = frozenset(",.;:!?)]}…-–—_^/\\%")


def _is_list_marker_rest(rest: str, sep: str) -> bool:
    """Whether *rest* can follow a list marker the OCR glued to its text.

    "1.text", "(1)12 participants" and "(a)“Always”" are list items.  After a
    period, though, a digit continues a number ("3.14", "10.1038/…",
    "0.5\\sum") and a letter carrying its own period is an abbreviation
    ("U.S. Adults", "e.g. the", "i.e., the"); a space would split those.  A
    closing parenthesis starts neither, so a word, digit or quote may follow
    it.  Punctuation that attaches to the marker ("(1)–(3)") is never split
    off, and whitespace after the marker is only normalised to one space.
    """
    first = rest[0]
    if first.isspace():
        return True
    if first in _ATTACHED_PUNCTUATION:
        return False
    if sep == ".":
        return not first.isdigit() and not (first.isalpha() and rest[1:2] == ".")
    return True


def _has_repeated_ngram(s: str, unit_len: int, min_repeats: int) -> bool:
    """Exact O(n) precondition for the consecutive-repeat search below.

    A unit of at least *unit_len* characters repeated *min_repeats* times
    contains its own leading *unit_len*-gram once per repetition. So if no
    gram of that length occurs *min_repeats* times, the backreference pattern
    cannot match and running it is pure waste — which is the common case: on
    131,199 real OCR regions, 737 of the 943 regions over 2,048 characters
    produced no repeat at all, at a median 24 ms and a p99 of 110 ms each.
    """
    if len(s) < unit_len * min_repeats:
        return False
    counts = Counter(s[i : i + unit_len] for i in range(len(s) - unit_len + 1))
    return max(counts.values(), default=0) >= min_repeats


def _find_consecutive_repeat(
    s: str,
    min_unit_len: int = 10,
    min_repeats: int = 10,
) -> str | None:
    """Find and collapse the first run of consecutive repeated patterns.

    Returns the string with the repetition replaced by a single occurrence —
    the text before and after the run is kept — or ``None`` if no repeats
    were found.

    Exact equivalent of ``re.compile(r"(.{min_unit_len,max_unit_len}?)\1{min_repeats-1,}",
    re.DOTALL).search(search_s)`` (leftmost start, then shortest unit length)
    implemented via dyadic-block anchor search in O(N log N) time instead of
    superlinear regex backtracking.
    """
    n = len(s)
    if min_unit_len < 1 or min_repeats < 2 or n < min_unit_len * min_repeats:
        return None
    _MAX_SEARCH_LEN = 50_000
    search_s = s[:_MAX_SEARCH_LEN] if n > _MAX_SEARCH_LEN else s
    m = len(search_s)
    max_unit_len = m // min_repeats
    if max_unit_len < min_unit_len:
        return None

    best_start: int | None = None
    best_len = 0

    lo = min_unit_len
    while lo <= max_unit_len:
        hi = min(lo * 2 - 1, max_unit_len)
        if min_repeats >= 3:
            step = lo
            block = lo
        else:
            step = max(1, lo // 2)
            block = max(1, (lo + 1) // 2)

        # Any valid run with start < best_start (or same start and smaller length
        # within this band) has its first grid anchor g <= best_start + step - 1.
        max_g = m - block - lo
        if best_start is not None:
            max_g = min(max_g, best_start + step - 1)

        g = 0
        while g <= max_g:
            anchor = search_s[g : g + block]
            p_start = g + lo
            p_end = min(m, g + hi + block)
            pos = search_s.find(anchor, p_start, p_end)
            while pos != -1:
                unit_len = pos - g
                if min_repeats >= 3:
                    need_end = g + (min_repeats - 1) * unit_len
                    if need_end > m:
                        pos = search_s.find(anchor, pos + 1, p_end)
                        continue
                    unit_g = search_s[g : g + unit_len]
                    ok = True
                    for k in range(1, min_repeats - 1):
                        if search_s[g + k * unit_len : g + (k + 1) * unit_len] != unit_g:
                            ok = False
                            break
                    if not ok:
                        pos = search_s.find(anchor, pos + 1, p_end)
                        continue
                    l_limit = max(0, g - step + 1)
                    l_start = g
                    while (
                        l_start > l_limit
                        and search_s[l_start - 1] == search_s[l_start - 1 + unit_len]
                    ):
                        l_start -= 1
                    # If the match extends back to g - step, g - step already found it.
                    if (
                        l_start == l_limit
                        and l_limit > 0
                        and search_s[l_limit - 1] == search_s[l_limit - 1 + unit_len]
                    ):
                        pos = search_s.find(anchor, pos + 1, p_end)
                        continue
                    needed_r = l_start + min_repeats * unit_len
                    is_repeat = needed_r <= m and (
                        need_end >= needed_r
                        or search_s[need_end:needed_r]
                        == search_s[need_end - unit_len : needed_r - unit_len]
                    )
                    if is_repeat and (
                        best_start is None
                        or l_start < best_start
                        or (l_start == best_start and unit_len < best_len)
                    ):
                        best_start = l_start
                        best_len = unit_len
                        if best_start == 0 and best_len == min_unit_len:
                            break
                        max_g = min(max_g, best_start + step - 1)
                else:
                    # min_repeats == 2: extend left (at most step) and right to check >= 2*unit_len.
                    l_limit = max(0, g - step + 1)
                    l_start = g
                    while (
                        l_start > l_limit
                        and search_s[l_start - 1] == search_s[l_start - 1 + unit_len]
                    ):
                        l_start -= 1
                    if (
                        l_start == l_limit
                        and l_limit > 0
                        and search_s[l_limit - 1] == search_s[l_limit - 1 + unit_len]
                    ):
                        pos = search_s.find(anchor, pos + 1, p_end)
                        continue
                    needed_r = l_start + 2 * unit_len
                    is_repeat = (
                        needed_r <= m
                        and search_s[l_start : l_start + unit_len]
                        == search_s[l_start + unit_len : needed_r]
                    )
                    if is_repeat and (
                        best_start is None
                        or l_start < best_start
                        or (l_start == best_start and unit_len < best_len)
                    ):
                        best_start = l_start
                        best_len = unit_len
                        if best_start == 0 and best_len == min_unit_len:
                            break
                        max_g = min(max_g, best_start + step - 1)

                pos = search_s.find(anchor, pos + 1, p_end)

            if best_start == 0 and best_len == min_unit_len:
                break
            g += step

        if best_start == 0 and best_len == min_unit_len:
            break
        lo *= 2

    if best_start is None:
        return None
    # Keep the text after the run: dropping it cut a dot-leader table of
    # contents to its first entry. A decode loop can run on past the searched
    # window, so its copies beyond the window go too, and so does a final
    # partial copy where the model hit its token cap.
    unit = s[best_start : best_start + best_len]
    end = best_start + best_len * min_repeats
    while s.startswith(unit, end):
        end += best_len
    if unit.startswith(s[end:]):
        end = n
    return s[:best_start] + unit + s[end:]


def _is_tabular_markup(text: str) -> bool:
    """True when *text* looks like HTML or pipe-delimited table markup."""
    if _HTML_TABLE_MARKUP_RE.search(text):
        return True
    pipe_lines = sum(1 for line in text.splitlines() if _PIPE_TABLE_LINE_RE.match(line))
    return pipe_lines >= 3


def _is_substantive_repeat_unit(unit: str) -> bool:
    """True when a repeated unit carries real textual/symbolic diversity, not padding."""
    alnums = [ch.casefold() for ch in unit if ch.isalnum()]
    return len(alnums) >= 3 and len(set(alnums)) >= 2


def _clean_repeated_content(
    content: str,
    min_len: int = 10,
    min_repeats: int = 10,
    line_threshold: int = 10,
    *,
    conservative: bool = False,
) -> str:
    """Remove repeated content (both consecutive and line-level).

    Catches hallucinated output where the OCR model repeats a phrase or line
    dozens of times.

    When *conservative* is True (used below 2,048 chars), additional guards
    ensure legitimate repetitive tables, numeric matrices, and short citations
    are never truncated while catastrophic OCR decode loops are still collapsed.

    Return contract: when a repeat is detected and content is trimmed, the
    result is whitespace-stripped so both detection paths emit a consistent
    surface (the consecutive-repeat path used to strip implicitly via its
    operation on ``content.strip()``, while the line-level path returned
    original-with-leading-whitespace). When no repeat is detected, *content*
    is returned unchanged.
    """
    stripped = content.strip()
    if not stripped:
        return content

    # 1. Consecutive repeat detection (O(n) n-gram precondition first).
    if len(stripped) >= min_len * min_repeats and _has_repeated_ngram(
        stripped, min_len, min_repeats
    ):
        result = _find_consecutive_repeat(stripped, min_unit_len=min_len, min_repeats=min_repeats)
        if result is not None:
            if not conservative:
                return result.strip()
            removed = len(stripped) - len(result)
            # Recover the collapsed unit from the diff between stripped and result.
            prefix_len = 0
            limit = min(len(stripped), len(result))
            while prefix_len < limit and stripped[prefix_len] == result[prefix_len]:
                prefix_len += 1
            suffix_len = 0
            rem_orig = len(stripped) - prefix_len
            rem_res = len(result) - prefix_len
            while (
                suffix_len < rem_res
                and suffix_len < rem_orig
                and stripped[len(stripped) - 1 - suffix_len] == result[len(result) - 1 - suffix_len]
            ):
                suffix_len += 1
            removed_span = stripped[prefix_len : len(stripped) - suffix_len]
            if (
                removed >= _SHORT_REPEAT_MIN_REMOVED_CHARS
                or removed / max(1, len(stripped)) >= _SHORT_REPEAT_MIN_REMOVED_SHARE
            ) and _is_substantive_repeat_unit(removed_span):
                return result.strip()

    # 2. Line-level repeat detection
    lines = [line.strip() for line in content.split("\n") if line.strip()]
    total_lines = len(lines)
    if total_lines >= line_threshold and lines:
        common, count = Counter(lines).most_common(1)[0]
        if (
            count >= line_threshold
            and (count / total_lines) >= 0.8
            and (
                not conservative or (len(common) >= min_len and _is_substantive_repeat_unit(common))
            )
        ):
            for i, line in enumerate(lines):
                if line == common:
                    consecutive = sum(
                        1 for j in range(i, min(i + 3, len(lines))) if lines[j] == common
                    )
                    if consecutive >= 3:
                        original_lines = content.split("\n")
                        non_empty_count = 0
                        for idx, orig_line in enumerate(original_lines):
                            if orig_line.strip():
                                non_empty_count += 1
                                if non_empty_count == i + 1:
                                    return "\n".join(original_lines[: idx + 1]).strip()
                        break
    return content


def clean_ocr_content(content: str, *, formula: bool = False) -> str:
    r"""Clean raw OCR output text.

    Ported from vendored ``ResultFormatter._clean_content``:

    * Strip leading/trailing literal ``\t`` sequences.
    * Collapse runs of repeated punctuation (``....`` → ``...``).
    * Remove hallucinated repeated content (full mode >=2,048 chars; guarded
      catastrophic-loop mode for 256..2,047 chars skipping tabular markup).
    * Normalise numbered-list items (``(1)text`` → ``(1) text``).
    * Put back the star of a contact line (``- name@host`` → ``* name@host``).

    Only OCR output needs this: text taken from the PDF text layer carries
    none of these artifacts. ``formula=True`` marks LaTeX from a formula
    region. There a leading ``\t`` is only stripped when no command name
    follows it (``\theta``, ``\text``), and the punctuation and list-marker
    steps are skipped: they repair prose rendering, and in LaTeX they only
    change bytes (``(a)_{n}`` → ``(a) _{n}``). The repeat trimmer still runs,
    since formula decoding loops too.
    """
    if not content:
        return content

    # 1. Strip leading/trailing literal \t
    leading = _FORMULA_LEADING_TAB_RE if formula else _LEADING_TAB_RE
    result = leading.sub("", content).lstrip()
    result = _strip_trailing_tabs(result).rstrip()

    # 2. Collapse repeated punctuation
    if not formula:
        if "..." in result:
            result = _DOT_RUN_RE.sub("...", result)
        if "\u00b7\u00b7\u00b7" in result:
            result = _MIDDOT_RUN_RE.sub("\u00b7\u00b7\u00b7", result)  # middle dot
        if "___" in result:
            result = _UNDERSCORE_RUN_RE.sub("___", result)
        if r"\_\_\_" in result:
            result = _ESC_UNDERSCORE_RUN_RE.sub(r"\_\_\_", result)

    # 3. Remove hallucinated repeated content
    if len(result) >= _LONG_REPEAT_MIN_CHARS:
        result = _clean_repeated_content(result)
    elif len(result) >= _SHORT_REPEAT_MIN_CHARS and not _is_tabular_markup(result):
        result = _clean_repeated_content(result, conservative=True)

    # 4. Normalise numbered-list formatting
    if formula:
        return result.strip()
    if "@" in result and len(_BULLET_ADDRESS_RE.findall(result)) == 1:
        result = _BULLET_ADDRESS_RE.sub("* ", result)
    #    Full-width parentheses become ASCII whether or not a space goes in.
    m = _NUMBERED_PAREN_RE.match(result)
    if m:
        _, symbol, _, rest = m.groups()
        marker, sep = f"({symbol})", ")"
    elif m := _NUMBERED_DOT_RE.match(result):
        symbol, sep, rest = m.groups()
        sep = ")" if sep == "\uff09" else sep
        marker = f"{symbol}{sep}"
    if m:
        result = (
            f"{marker} {rest.lstrip()}" if _is_list_marker_rest(rest, sep) else f"{marker}{rest}"
        )

    return result.strip()


def clean_formula_number(number_content: str) -> str:
    """Clean up formula number by removing parentheses.

    Examples: "(1)" → "1", "（2.1）" → "2.1", "3" → "3".
    """
    number_clean = number_content.strip()
    if (
        number_clean.startswith("(")
        and number_clean.endswith(")")
        or number_clean.startswith("\uff08")
        and number_clean.endswith("\uff09")
    ):
        number_clean = number_clean[1:-1]
    return number_clean


def _with_plain_number(formula: str, number: str) -> str:
    """A text-layer formula (plain text, no LaTeX) with its number appended."""
    return f"{formula.rstrip()} ({number})" if number else formula


def merge_formula_numbers(json_page_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    r"""Merge formula_number into adjacent formula block using \tag{}.

    Handles formula→formula_number and formula_number→formula adjacency.
    """
    if not json_page_results:
        return json_page_results

    merged_results: list[dict[str, Any]] = []
    skip_indices: set[int] = set()

    for i, block in enumerate(json_page_results):
        if i in skip_indices:
            continue

        native_label = block.get("native_label", "")

        # Case 1: formula_number followed by formula
        if native_label == "formula_number":
            if i + 1 < len(json_page_results):
                next_block = json_page_results[i + 1]
                if next_block.get("label") == "formula":
                    number_content = block.get("content", "").strip()
                    number_clean = clean_formula_number(number_content)

                    formula_content = next_block.get("content", "")
                    merged_block = next_block.copy()

                    if formula_content.endswith("\n$$"):
                        merged_block["content"] = (
                            formula_content[:-3] + f" \\tag{{{number_clean}}}\n$$"
                        )
                    elif formula_content.rstrip().endswith("$$"):
                        # Handle formulas ending with $$ without a preceding newline
                        stripped = formula_content.rstrip()
                        merged_block["content"] = stripped[:-2] + f" \\tag{{{number_clean}}}$$"
                    elif merged_block.get("_formula_source") == "text_layer":
                        merged_block["content"] = _with_plain_number(formula_content, number_clean)

                    merged_results.append(merged_block)
                    skip_indices.add(i + 1)
                    continue
            # Orphan formula_number (last on page, or not adjacent to a
            # formula): pass it through instead of dropping the equation
            # number from the body text.
            merged_results.append(block)
            continue

        # Case 2: formula followed by formula_number
        if block.get("label") == "formula":
            if i + 1 < len(json_page_results):
                next_block = json_page_results[i + 1]
                if next_block.get("native_label") == "formula_number":
                    number_content = next_block.get("content", "").strip()
                    number_clean = clean_formula_number(number_content)

                    formula_content = block.get("content", "")
                    merged_block = block.copy()

                    if formula_content.endswith("\n$$"):
                        merged_block["content"] = (
                            formula_content[:-3] + f" \\tag{{{number_clean}}}\n$$"
                        )
                    elif formula_content.rstrip().endswith("$$"):
                        stripped = formula_content.rstrip()
                        merged_block["content"] = stripped[:-2] + f" \\tag{{{number_clean}}}$$"
                    elif merged_block.get("_formula_source") == "text_layer":
                        merged_block["content"] = _with_plain_number(formula_content, number_clean)

                    merged_results.append(merged_block)
                    skip_indices.add(i + 1)
                    continue

            merged_results.append(block)
            continue

        merged_results.append(block)

    for idx, block in enumerate(merged_results):
        block["index"] = idx

    return merged_results


def _merged_style(left: dict[str, Any], right: dict[str, Any]) -> str | None:
    """Join glyph styles at the same break as the text, even inside a styled run."""
    from bibr.ocr.markup_styles import styled_from_ocr
    from bibr.utils.inline_markup import parse, render

    def runs(block: dict[str, Any]) -> tuple[str, list[int]]:
        content = block["content"]
        markup = block.get("_styled")
        if not markup and not block.get("_native_text_used"):
            markup = styled_from_ocr(content)
        return parse(markup) if markup else (content, [0] * len(content))

    # Glyph text can have different whitespace from the cleaned region. Trim
    # the wrap in its own coordinates, leaving the export to align other edits.
    before, styles_before = runs(left)
    after, styles_after = runs(right)
    before = before.rstrip()
    if before.endswith(("-", "‐", "‑", "\x02", "\u00ad", "\ufffe")):
        before = before[:-1]
    start = len(after) - len(after.lstrip())
    styles = styles_before[: len(before)] + styles_after[start:]
    return render(before + after[start:], styles) if any(styles) else None


def _dehyphenate_pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any] | None:
    """Return one postprocessed region when consecutive text regions split a word."""
    if left.get("label") != "text" or right.get("label") != "text":
        return None
    before, after = left.get("content"), right.get("content")
    if not isinstance(before, str) or not isinstance(after, str):
        return None
    before = before.rstrip()
    # OCR may still carry a discretionary hyphen as STX or U+00AD.
    if not before.endswith(("-", "\x02", "\u00ad")):
        return None
    after = after.lstrip()
    if not after or not after[0].islower():
        return None
    before = before[:-1]
    words = before.rsplit(maxsplit=1)
    if not words:
        return None
    from wordfreq import zipf_frequency

    word = words[-1] + after.split(maxsplit=1)[0]
    if zipf_frequency(word.lower(), "en") < 2.5:
        return None

    merged = left.copy()
    merged["content"] = before + after
    # OCR-only regions still have their markers in the merged content. A
    # native style, however, exists only in the separate glyph source.
    if left.get("_styled") or right.get("_styled"):
        merged.pop("_styled", None)
        if styled := _merged_style(left, right):
            merged["_styled"] = styled
    if not (left.get("_native_text_used") and right.get("_native_text_used")):
        merged.pop("_native_text_used", None)
        merged.pop("_text_layer_kind", None)
        if left.get("_native_text_used"):
            for key in ("_ocr_consensus", "_ocr_finish_reason"):
                if key in right:
                    merged[key] = right[key]
    raw = [r["_raw_ocr_content"] for r in (left, right) if r.get("_raw_ocr_content") is not None]
    if raw:
        merged["_raw_ocr_content"] = "\n".join(raw)

    # Export one enclosing box per postprocessed region. Keep the two
    # physical boxes for matching annotations across a column break.
    for key in ("bbox_2d", "_bbox_pdf_pts"):
        boxes = [box for r in (left, right) if (box := r.get(key)) is not None and len(box) == 4]
        if len(boxes) == 2:
            a, b = boxes
            merged[key] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            if key == "bbox_2d":
                merged["_source_boxes"] = boxes
        elif boxes:
            merged[key] = boxes[0]
    if (
        not (left.get("_page_w") and left.get("_page_h"))
        and right.get("_page_w")
        and right.get("_page_h")
    ):
        merged["_page_w"], merged["_page_h"] = right["_page_w"], right["_page_h"]
    return merged


def merge_text_blocks(json_page_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent text blocks split inside a word with Zipf frequency >= 2.5."""
    merged_results: list[dict[str, Any]] = []
    i = 0
    while i < len(json_page_results):
        block = json_page_results[i]
        i += 1
        if i < len(json_page_results) and (
            merged := _dehyphenate_pair(block, json_page_results[i])
        ):
            block = merged
            i += 1
        block["index"] = len(merged_results)
        merged_results.append(block)
    return merged_results


def format_bullet_points(
    json_page_results: list[dict[str, Any]],
    left_align_threshold: float = 10.0,
) -> list[dict[str, Any]]:
    """Detect and add missing bullet points to list items.

    If a text block sits between two bullet-pointed items and is
    left-aligned with them, prepend ``- `` to it.
    """
    if len(json_page_results) < 3:
        return json_page_results

    for i in range(1, len(json_page_results) - 1):
        current_block = json_page_results[i]
        prev_block = json_page_results[i - 1]
        next_block = json_page_results[i + 1]

        if current_block.get("native_label") != "text":
            continue
        if prev_block.get("native_label") != "text" or next_block.get("native_label") != "text":
            continue

        current_content = current_block.get("content", "")
        if current_content.startswith("- "):
            continue

        prev_content = prev_block.get("content", "")
        next_content = next_block.get("content", "")

        if not (prev_content.startswith("- ") and next_content.startswith("- ")):
            continue

        current_bbox = current_block.get("bbox_2d", [])
        prev_bbox = prev_block.get("bbox_2d", [])
        next_bbox = next_block.get("bbox_2d", [])

        if not (current_bbox and prev_bbox and next_bbox):
            continue

        current_left = current_bbox[0]
        prev_left = prev_bbox[0]
        next_left = next_bbox[0]

        if (
            abs(current_left - prev_left) <= left_align_threshold
            and abs(current_left - next_left) <= left_align_threshold
        ):
            current_block["content"] = "- " + current_content
            if styled := current_block.get("_styled"):
                current_block["_styled"] = "- " + styled

    return json_page_results

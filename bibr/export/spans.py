"""Character spans of references, links and expressions within ``text[].text``.

The exported ``xref``, ``url`` and ``eq`` rows point at a whole sentence by
``text_id``; ``start``/``end`` narrow that to the characters that printed the
item (0-based, end exclusive, in Unicode code points of the exported ``text``
string). Detectors that matched the item in the sentence record the span, and
the exporter checks it here; otherwise the item's printed form is located in
the sentence. A span that cannot be verified or located unambiguously is left
``None`` rather than guessed.

All patterns are escaped literals joined by ``\\s*``/``\\s+``, so matching is
linear in the sentence length.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable

Span = tuple[int, int]

_WS = re.compile(r"\s+")


def _squash(value: str) -> str:
    return _WS.sub("", value)


def verified_span(text: str, start: int | None, end: int | None, printed: str) -> Span | None:
    """(start, end) when it lies in *text* and covers *printed* (ignoring whitespace)."""
    if start is None or end is None or not 0 <= start < end <= len(text):
        return None
    return (start, end) if _squash(text[start:end]) == _squash(printed) else None


def _whitespace_flexible(printed: str) -> re.Pattern[str] | None:
    """*printed* as a pattern where every run of whitespace matches any run."""
    tokens = printed.split()
    if not tokens:
        return None
    return re.compile(r"\s+".join(re.escape(token) for token in tokens))


def _gap_flexible(printed: str) -> re.Pattern[str] | None:
    """*printed* as a pattern allowing whitespace between any two characters.

    For URLs, whose export form has line-wrap whitespace removed.
    """
    chars = [c for c in printed if not c.isspace()]
    if not chars:
        return None
    return re.compile(r"\s*".join(re.escape(c) for c in chars))


# Printed spellings of each normalized comparator (see
# ``bibr.extract.equation_extractor._normalize_comp``).
_COMPARATORS = {
    "≤": r"(?:≤|<=|⩽|≦)",
    "≥": r"(?:≥|>=|⩾|≧)",
    "~": r"[~∼]",
    "≪": r"(?:≪|<<)",
    "≫": r"(?:≫|>>)",
}


# A value printed on past a parsed rhs: its digits or decimals continue, or a
# range does ("n = 5" is not the start of "n = 5–6", "p = 6·10" is not "p = 6·10-²0").
# When the parsed rhs itself ends with a Unicode superscript digit ("6×10⁻¹"),
# another superscript digit also continues it ("6×10⁻¹²"), whereas after an ASCII
# exponent ("7.3x10−6") a superscript digit can be a trailing citation ("7.3x10−6¹,²").
_VALUE_CONTINUES = r"(?!\d|\.\d|[−–‐‑-]\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹])"
_SUP_VALUE_CONTINUES = r"(?!\d|\.\d|[⁰¹²³⁴⁵⁶⁷⁸⁹]|[−–‐‑-]\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹])"
_UNICODE_SUP_DIGITS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹")
_TO_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


@functools.lru_cache(maxsize=512)
def equation_pattern(
    lhs: str,
    df: str | None,
    comp: str,
    rhs: str,
    *,
    fused_lhs: bool = False,
    native_xml: bool = False,
) -> re.Pattern[str] | None:
    """Pattern for one parsed expression as it may be printed, e.g. ``t(28) = 2.10``.

    The rhs's tokens may be printed closer together than parsed: late
    clean-up prints the "10 − 6" of "9.62 × 10 − 6" as "10 −6". With
    *fused_lhs*, so may the lhs's, but not all as far apart as parsed: late
    clean-up prints the "η p 2" that the extractor read from MathML as "ηp2",
    and turns inline "$η_p²$" into "ηp²".
    """
    lhs_tokens = lhs.split()
    rhs_tokens = rhs.split()
    if not lhs_tokens or not comp.strip() or not rhs_tokens:
        return None
    lhs_p = r"\s+".join(re.escape(token) for token in lhs_tokens)
    if native_xml and re.fullmatch(r"BF[0-9]+", lhs):
        lhs_p = rf"(?:{lhs_p}|{lhs.translate(_TO_SUBSCRIPT)})"
    if fused_lhs:
        # Collapse spaces or inline-math underscores that late clean-up removed
        # ("η p 2" -> "ηp2", "$η_p²$" -> "ηp²", "$p_FWE$" -> "pFWE").
        fused_tokens = [piece for token in lhs_tokens for piece in token.split("_") if piece]
        if not fused_tokens:
            return None
        lhs_p = rf"(?!{lhs_p})" + r"\s*".join(re.escape(token) for token in fused_tokens)
    rhs_p = r"\s*".join(re.escape(token) for token in rhs_tokens)
    comp_stripped = comp.strip()
    if (
        comp_stripped == "="
        and not df
        and rhs.lstrip().startswith("[")
        and lhs.rstrip().endswith("CI")
    ):
        # APA 7 bracketed CIs ("95% CI [1.1, 1.9]", "95% CI: [1.1, 1.9]") carry
        # normalized comp="=" in StatExport while omitting "=" in print.
        comp_p = r"(?:=|:)?"
    else:
        comp_p = _COMPARATORS.get(comp_stripped, re.escape(comp_stripped))
    df_p = ""
    if df:
        df_inner = _whitespace_flexible(df)
        if df_inner is None:
            return None
        if lhs.strip() in {"F", "ΔF", "∆F"} and "," in df:
            # Support both "F(1, 97)" and unparenthesized compact "F1,97" / "F 1, 97".
            df_p = rf"(?:\s*[(\[]\s*{df_inner.pattern}\s*[)\]]|\s*{df_inner.pattern})"
        else:
            df_p = rf"\s*[(\[]\s*{df_inner.pattern}\s*[)\]]"
        # Native XML preserves subscript degrees of freedom in the sentence
        # while the structured field contains ordinary decimal digits.
        if (
            native_xml
            and re.fullmatch(r"[0-9.,\s]+", df)
            and re.fullmatch(r"(?:[Δ∆]\s?)?(?:[tFrH]|[χX]\s?[²2])", lhs.strip())
        ):
            subscript = df_inner.pattern.translate(_TO_SUBSCRIPT)
            df_p = rf"(?:{df_p}|\s*{subscript})"
    tail = _SUP_VALUE_CONTINUES if rhs_tokens[-1][-1] in _UNICODE_SUP_DIGITS else _VALUE_CONTINUES
    return re.compile(rf"{lhs_p}{df_p}\s*{comp_p}\s*{rhs_p}{tail}")


def _read_text(text: str) -> tuple[str, list[int] | None]:
    """*text* as the equation passes read it, and where each character of it lies in *text*.

    The passes read each line break, ``"\\r\\n"`` or ``"\\r"``, as one ``"\\n"``
    (``_single_char_line_breaks``). ``offsets[i]`` is the position in *text* of
    the character ``i`` of the result, and ``offsets[len(result)]`` the length
    of *text*; ``None`` when the two are the same string.
    """
    if "\r" not in text:
        return text, None
    out: list[str] = []
    offsets: list[int] = []
    i = 0
    while i < len(text):
        offsets.append(i)
        if text[i] == "\r":
            out.append("\n")
            i += 2 if text.startswith("\r\n", i) else 1
        else:
            out.append(text[i])
            i += 1
    offsets.append(len(text))
    return "".join(out), offsets


class SpanLocator:
    """Assigns spans to items of one kind across the whole paper.

    ``shared`` items that print identically in one sentence share the first
    occurrence (several bibliography targets of one ``[1, 2]`` citation);
    otherwise successive identical items take successive occurrences.
    """

    def __init__(self, texts: dict[int, str], *, shared: bool) -> None:
        self._texts = texts
        self._shared = shared
        self._taken: dict[tuple[int, str], int] = {}
        self._matches_cache: dict[tuple[int, str], list[Span]] = {}
        self._repaired: dict[int, tuple[str, str, list[int] | None]] = {}

    def text(self, text_id: int) -> str | None:
        """The exported sentence on which offsets must be checked."""
        return self._texts.get(text_id)

    def locate(
        self,
        text_id: int,
        key: str,
        pattern: Callable[[], re.Pattern[str] | None],
        *,
        literal: str | None = None,
    ) -> Span | None:
        text = self._texts.get(text_id)
        if text is None:
            return None
        cache_key = (text_id, key)
        matches = self._matches_cache.get(cache_key)
        if matches is None:
            if literal and literal in text:
                # Exact substring fast-path avoids compiling dynamic \s*/\s+
                # regexes in the common case where the printed text is verbatim.
                matches = []
                start_pos = 0
                step = len(literal)
                while True:
                    hit = text.find(literal, start_pos)
                    if hit < 0:
                        break
                    matches.append((hit, hit + step))
                    start_pos = hit + step
            else:
                compiled = pattern()
                if compiled is None:
                    return None
                matches = [m.span() for m in compiled.finditer(text)]
            self._matches_cache[cache_key] = matches
        index = 0 if self._shared else self._taken.get(cache_key, 0)
        if index >= len(matches):
            return None
        self._taken[cache_key] = index + 1
        return matches[index]

    def locate_repaired(
        self,
        text_id: int,
        key: str,
        pattern: Callable[[], re.Pattern[str] | None],
    ) -> Span | None:
        """Like ``locate``, among the matches that are there once glitches are repaired.

        An expression read through ``repair_statistic_glitches`` ("t(59) = 0.66"
        of the printed "t(59) 5 0.66") is not in the sentence as read. The
        repaired text has as many characters, so a span found in it is a span of
        the printed one (once a line break the passes read as one character is
        mapped back to the two it was printed with). Only matches the printed text
        does not hold are taken, since ``locate`` has placed those.
        """
        text = self._texts.get(text_id)
        compiled = pattern()
        if text is None or compiled is None:
            return None
        if text_id not in self._repaired:
            from bibr.extract.equation_extractor import repair_statistic_glitches

            read, offsets = _read_text(text)
            self._repaired[text_id] = (read, repair_statistic_glitches(read), offsets)
        read, repaired, offsets = self._repaired[text_id]
        if repaired == read:
            return None
        printed = {m.span() for m in compiled.finditer(text)}
        matches = []
        for found in compiled.finditer(repaired):
            span = (
                found.span() if offsets is None else (offsets[found.start()], offsets[found.end()])
            )
            if span not in printed:
                matches.append(span)
        taken = (text_id, key + "\x1frepaired")
        index = self._taken.get(taken, 0)
        if index >= len(matches):
            return None
        self._taken[taken] = index + 1
        return matches[index]


def xref_span(
    locator: SpanLocator, texts: dict[int, str], xref, *, text_id: int | None = None
) -> Span | None:
    """Span of one ``PaperXref``: its recorded span if it checks out, else located.

    Only use a verified span for a footnote reference, as in JATS. A DOCX
    mark occupies no text and PDF marks have no known offsets. Searching
    for "1" could land on any 1 in the sentence.
    """
    tid = xref.text_id if text_id is None else text_id
    contents = xref.contents or ""
    text = texts.get(tid)
    rec_start = getattr(xref, "start", None)
    rec_end = getattr(xref, "end", None)
    if rec_start is not None and rec_end is not None and rec_start == rec_end:
        # An empty recorded span means the marker was removed from the sentence
        # text (e.g. stripped superscript citation) — do not guess a match.
        return None
    if text is not None:
        recorded = verified_span(text, rec_start, rec_end, contents)
        if recorded is not None:
            return recorded
    if getattr(xref, "xref_type", None) in ("foot", "footnote"):
        return None
    stripped = contents.strip()
    if getattr(xref, "tier", None) == "flattened-superscript":
        # Bare digits of a flattened superscript must only match word-glued
        # superscript prints, never ordinary numbers like "12 mice".
        if text is None or not stripped:
            return None
        from bibr.structure.citation_linker import FLATTENED_SUP_CITE_RE

        for m in FLATTENED_SUP_CITE_RE.finditer(text):
            if m.group(2) == stripped:
                return m.span(2)
        return None
    return locator.locate(
        tid,
        contents,
        lambda: _whitespace_flexible(contents),
        literal=stripped if stripped and "  " not in stripped and "\n" not in stripped else None,
    )


def url_span(locator: SpanLocator, link, href: str, *, text_id: int | None = None) -> Span | None:
    """Span of one link: its visible text when that differs from the URL, else the URL."""
    tid = link.text_id if text_id is None else text_id
    if tid is None:
        return None
    shown = (link.link_text or "").strip()
    if getattr(link, "start", None) is not None:
        # A literal search could select a label inside a longer address.
        # A labelled annotation has already been placed using its context,
        # so a stale hint cannot attach it to a different word.
        span = verified_span(locator.text(tid) or "", link.start, link.end, shown or href)
        if span is not None or (shown and not getattr(link, "completed", False)):
            return span
    if shown and shown != href:
        return locator.locate(
            tid,
            "text:" + shown,
            lambda: _whitespace_flexible(shown),
            literal=shown if "  " not in shown and "\n" not in shown else None,
        )
    return locator.locate(
        tid,
        "url:" + href,
        lambda: _gap_flexible(href),
        literal=href if href and not any(c.isspace() for c in href) else None,
    )


def equation_span(
    locator: SpanLocator, eq, *, text_id: int | None = None, native_xml: bool = False
) -> Span | None:
    """Span of one parsed expression located by its printed components.

    A name with spaces that is not printed with them is looked for printed
    closer together (see ``equation_pattern``), among the places where it is
    not printed with them, so a row placed as parsed keeps its place.

    A row read through a repaired glitch ("t(59) = 0.66" for "t(59) 5 0.66";
    ``eq.repaired``) is last looked for in the repaired sentence, which has the
    span of the printed one. A row that was not read that way, an LLM's among
    them, is looked for as printed only.
    """
    tid = eq.text_id if text_id is None else text_id
    if tid is None:
        return None
    key = "\x1f".join((eq.lhs, eq.df or "", eq.comp, eq.rhs))

    def as_parsed():
        return equation_pattern(eq.lhs, eq.df, eq.comp, eq.rhs, native_xml=native_xml)

    def fused():
        return equation_pattern(
            eq.lhs, eq.df, eq.comp, eq.rhs, fused_lhs=True, native_xml=native_xml
        )

    collapsible = len(eq.lhs.split()) > 1 or "_" in eq.lhs
    span = locator.locate(tid, key, as_parsed)
    if span is None and collapsible:
        span = locator.locate(tid, key + "\x1ffused", fused)
    if span is None and getattr(eq, "repaired", False):
        span = locator.locate_repaired(tid, key, as_parsed)
        if span is None and collapsible:
            span = locator.locate_repaired(tid, key + "\x1ffused", fused)
    return span

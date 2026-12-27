"""Inline formatting (italic, bold, sub- and superscript) as a small HTML subset.

The export keeps every text field plain. Where the source prints part of a
row in italics, bold, or as a sub- or superscript, ``text[].formatted`` (and
``metadata.title_formatted`` / ``metadata.abstract_formatted``) carry the same
text marked up with four tags, ``<i>``, ``<b>``, ``<sub>`` and ``<sup>``, and
the three escapes ``&amp;``, ``&lt;`` and ``&gt;``. Nothing else: no
attributes, no other tags, no other entities. Removing the tags and undoing the
escapes gives back the plain text exactly (:func:`plain_text`), so offsets
into ``text`` (``eq[]``, ``url[]``, ``xref[]``) stay valid.

Parsers record what they read as a *styled source*: the paragraph (or region,
or title) in the same markup, built with :class:`StyledText`. The pipeline
then repairs, cleans and splits the plain text, so a sentence is not a slice
of its source any more. :func:`transfer` carries the styles across: it aligns
the sentence with the plain form of its source and gives each character of
the sentence the style of the source character it matches.
"""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher

ITALIC = 1
BOLD = 2
SUB = 4
SUP = 8

# Outermost first: a bold italic superscript renders "<b><i><sup>x</sup></i></b>".
_TAG_ORDER: tuple[tuple[int, str], ...] = ((BOLD, "b"), (ITALIC, "i"), (SUB, "sub"), (SUP, "sup"))
_TAG_BITS = {name: bit for bit, name in _TAG_ORDER}
_BIT_TO_NAME = dict(_TAG_ORDER)
_TOKEN_RE = re.compile(r"<(/?)(b|i|sub|sup)>|&(?:amp|lt|gt);|[^<&]+|[<&]")
_TAG_RE = re.compile(r"</?(?:b|i|sub|sup)>")
_ENTITY = {"&amp;": "&", "&lt;": "<", "&gt;": ">"}
_WS_RE = re.compile(r"\s+")

# The share of a target's non-space characters that must align with its
# source before any style is carried over; below it the source is taken to be
# some other text and the target gets no formatting.
MIN_ALIGNED_SHARE = 0.6
# The aligned source characters stand together: over a stretch longer than this
# many times the target (and _SPREAD_ROOM more), its letters were found one here and
# one there in some other text.
_MAX_SPREAD = 2.0
_SPREAD_ROOM = 64
# Above this many characters of source times target, the character alignment
# is too slow to run; the target gets no formatting.
_MAX_ALIGN_WORK = 25_000_000


def escape(text: str) -> str:
    """Escape ``&``, ``<`` and ``>`` (and nothing else) for the markup."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plain_text(markup: str) -> str:
    """The plain text of *markup*: its tags removed and its escapes undone."""
    return html.unescape(_TAG_RE.sub("", markup)) if "&" in markup else _TAG_RE.sub("", markup)


def parse(markup: str) -> tuple[str, list[int]]:
    """Split *markup* into its plain text and one style bitmask per character.

    Unbalanced tags are tolerated: a closing tag with nothing open is
    ignored, and a tag left open runs to the end. A stray ``<`` or ``&`` is
    kept as text.
    """
    chars: list[str] = []
    styles: list[int] = []
    depth = {bit: 0 for bit, _name in _TAG_ORDER}
    style = 0
    for m in _TOKEN_RE.finditer(markup):
        if m.group(2):
            bit = _TAG_BITS[m.group(2)]
            if m.group(1):
                depth[bit] = max(0, depth[bit] - 1)
            else:
                depth[bit] += 1
            style = sum(bit for bit, count in depth.items() if count)
            continue
        token = m.group(0)
        token = _ENTITY.get(token, token)
        chars.append(token)
        styles.extend([style] * len(token))
    return "".join(chars), styles


def render(text: str, styles: list[int]) -> str:
    """Mark *text* up with one style bitmask per character.

    A tag stays open while its style continues; new tags open inside the
    open ones, in the order ``b``, ``i``, ``sub``/``sup``. The markup always
    nests properly.
    """
    if len(styles) != len(text):
        raise ValueError("one style per character is needed")
    out: list[str] = []
    open_tags: list[int] = []
    current = 0
    run_start = 0

    def flush(end: int) -> None:
        if end > run_start:
            out.append(escape(text[run_start:end]))

    for pos, style in enumerate(styles):
        if style == current:
            continue
        flush(pos)
        run_start = pos
        # Tags still wanted stay open (the outermost run of them); the rest
        # close, innermost first, and the missing ones open inside.
        keep = 0
        while keep < len(open_tags) and style & open_tags[keep]:
            keep += 1
        for bit in reversed(open_tags[keep:]):
            out.append(f"</{_name_of(bit)}>")
        del open_tags[keep:]
        for bit, name in _TAG_ORDER:
            if style & bit and bit not in open_tags:
                out.append(f"<{name}>")
                open_tags.append(bit)
        current = style
    flush(len(text))
    for bit in reversed(open_tags):
        out.append(f"</{_name_of(bit)}>")
    return "".join(out)


def _name_of(bit: int) -> str:
    try:
        return _BIT_TO_NAME[bit]
    except KeyError as exc:
        raise ValueError(bit) from exc


def has_style(markup: str | None) -> bool:
    """Whether *markup* holds at least one formatting tag around text."""
    if not markup or "<" not in markup:
        return False
    _plain, styles = parse(markup)
    return any(styles)


class StyledText:
    """Builds a styled source run by run.

    ``add(text, style)`` appends plain text in one style; :meth:`markup`
    returns the HTML-subset string, or None when nothing was styled (so a
    parser stores nothing for an unformatted paragraph).
    """

    __slots__ = ("_chars", "_styles")

    def __init__(self) -> None:
        self._chars: list[str] = []
        self._styles: list[int] = []

    def add(self, text: str, style: int = 0) -> None:
        if not text:
            return
        self._chars.append(text)
        if len(text) == 1:
            self._styles.append(style)
        else:
            self._styles.extend([style] * len(text))

    def add_char(self, ch: str, style: int = 0) -> None:
        self._chars.append(ch)
        self._styles.append(style)

    def add_markup(self, markup: str | None, fallback_text: str = "") -> None:
        """Append another styled source, or *fallback_text* unstyled when it is None."""
        if markup is None:
            self.add(fallback_text)
            return
        plain, styles = parse(markup)
        self._chars.append(plain)
        self._styles.extend(styles)

    @property
    def text(self) -> str:
        return "".join(self._chars)

    def __bool__(self) -> bool:
        return bool(self._chars)

    def markup(self) -> str | None:
        """The source as markup; a space between two runs of one style joins them."""
        if not any(self._styles):
            return None
        text = self.text
        return render(text, _settle_whitespace(text, list(self._styles)))


def join_styled(parts: list[tuple[str, str | None]], separator: str = " ") -> str | None:
    """Join ``(plain, styled-or-None)`` parts the way their plain texts are joined.

    For a paragraph merged from several regions: the result is None when no
    part carries any style.
    """
    if not any(styled for _plain, styled in parts):
        return None
    builder = StyledText()
    for index, (plain, styled) in enumerate(parts):
        if index:
            builder.add(separator)
        builder.add_markup(styled, plain)
    return builder.markup()


_COLLAPSE_SPECIAL_RE = re.compile(r"[^\x21-\x7e]+")
_WS_OR_DROPPED_RE = re.compile(r"[\s\u00ad\u200b\u200c\u200d\u2060\ufeff]+")
_FOLD_CHAR_CACHE: dict[str, str] = {}


def _fold_non_ascii_char(ch: str) -> str:
    folded = _FOLD_CHAR_CACHE.get(ch)
    if folded is None:
        folded = unicodedata.normalize("NFKC", ch).translate(_FOLD_TABLE) or ch
        if len(_FOLD_CHAR_CACHE) < 4096:
            _FOLD_CHAR_CACHE[ch] = folded
    return folded


def _collapse(text: str) -> tuple[str, list[int]]:
    """*text* folded for matching, and the offset in *text* each output
    character came from.

    Each whitespace run becomes one space; compatibility forms (ligatures,
    full-width letters) are expanded and a few dashes and quotes made ASCII,
    so "ﬁ" matches "fi" and "–" matches "-"; zero-width marks and soft
    hyphens are dropped.
    """
    # Fast path for the common case: already-normalized single-spaced ASCII.
    if (
        text
        and text.isascii()
        and text[0] != " "
        and text[-1] != " "
        and "  " not in text
        and "\n" not in text
        and "\t" not in text
        and "\r" not in text
        and "\v" not in text
        and "\f" not in text
    ):
        return text, list(range(len(text)))
    out: list[str] = []
    index: list[int] = []
    out_append = out.append
    idx_append = index.append
    idx_extend = index.extend
    dropped = _DROPPED
    in_space = False
    last = 0
    for match in _COLLAPSE_SPECIAL_RE.finditer(text):
        start, end = match.span()
        if start > last:
            out_append(text[last:start])
            idx_extend(range(last, start))
            in_space = False
        for pos in range(start, end):
            ch = text[pos]
            if ch.isspace():
                if not in_space and out:
                    out_append(" ")
                    idx_append(pos)
                in_space = True
                continue
            if ch in dropped:
                continue
            in_space = False
            folded = _fold_non_ascii_char(ch)
            if len(folded) == 1:
                out_append(folded)
                idx_append(pos)
            else:
                for part in folded:
                    out_append(part)
                    idx_append(pos)
        last = end
    if last < len(text):
        out_append(text[last:])
        idx_extend(range(last, len(text)))
    if out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


_DROPPED = frozenset("\u00ad\u200b\u200c\u200d\u2060\ufeff")
_FOLD_TABLE = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


class StyleAligner:
    """Transfers the styles of one source onto the texts split from it.

    Sentences split from one paragraph share its source; the aligner keeps a
    cursor so each sentence is looked for after the one before it (two
    identical sentences in a paragraph then each find their own copy).
    """

    __slots__ = (
        "_cursor",
        "_has_styled",
        "_index",
        "_norm",
        "_plain",
        "_styled_prefix",
        "_styles",
    )

    def __init__(self, source_markup: str) -> None:
        plain, styles = parse(source_markup)
        self._plain = plain
        self._styles = _without_block_style(plain, styles)
        self._has_styled = any(self._styles)
        self._norm, self._index = _collapse(plain)
        # Prefix count of styled characters in ``_norm`` so O(1) range checks
        # can skip style materialization on unstyled slices.
        if self._has_styled:
            src_styles = self._styles
            prefix = [0] * (len(self._index) + 1)
            acc = 0
            for k, src_pos in enumerate(self._index):
                if src_styles[src_pos]:
                    acc += 1
                prefix[k + 1] = acc
            self._styled_prefix: list[int] | None = prefix
        else:
            self._styled_prefix = None
        self._cursor = 0

    @property
    def styled(self) -> bool:
        return self._has_styled

    def _align_window(
        self, start: int, end: int, target_fold: str
    ) -> tuple[list[int | None], int, int | None]:
        """Align *target_fold* against ``self._norm[start:end]``.

        Uses C-speed unique anchor matching first to lock onto verbatim
        substrings (e.g. a sentence differing only by a single de-hyphenated
        word) and runs ``SequenceMatcher`` only on the remaining short gaps,
        falling back to full ``SequenceMatcher`` when no anchors lock.
        """
        sl = self._norm[start:end]
        t_len = len(target_fold)
        s_len = len(sl)
        if s_len * t_len > _MAX_ALIGN_WORK:
            return [None] * t_len, 0, None

        src_index = self._index
        m_out: list[int | None] = [None] * t_len

        # Anchored fast path for strings long enough that O(N*M) difflib hurts.
        if t_len >= 40 and s_len >= 40:
            anchor_len = 16
            anchors: list[tuple[int, int, int]] = []  # (a_pos, b_pos, length)
            a_cur = 0
            b_cur = 0
            while b_cur + anchor_len <= t_len and a_cur < s_len:
                needle = target_fold[b_cur : b_cur + anchor_len]
                hit = sl.find(needle, a_cur)
                if hit < 0:
                    b_cur += anchor_len
                    continue
                # Only lock onto an anchor that is unique in the remaining slice
                # (prevents locking onto a repeated boilerplate phrase).
                if sl.find(needle, hit + 1) >= 0:
                    b_cur += anchor_len
                    continue
                # Extend backward into the unmatched gap, then forward as far as equal.
                a0, b0 = hit, b_cur
                prev_a = anchors[-1][0] + anchors[-1][2] if anchors else 0
                prev_b = anchors[-1][1] + anchors[-1][2] if anchors else 0
                while a0 > prev_a and b0 > prev_b and sl[a0 - 1] == target_fold[b0 - 1]:
                    a0 -= 1
                    b0 -= 1
                a1, b1 = hit + anchor_len, b_cur + anchor_len
                while a1 < s_len and b1 < t_len and sl[a1] == target_fold[b1]:
                    a1 += 1
                    b1 += 1
                anchors.append((a0, b0, a1 - a0))
                a_cur = a1
                b_cur = b1

            if anchors:
                covered = sum(ln for _, _, ln in anchors)
                if covered >= 0.65 * t_len:
                    last_pos: int | None = None
                    prev_a = 0
                    prev_b = 0
                    for a0, b0, ln in anchors:
                        # Align any small gap before this anchor via SequenceMatcher.
                        if b0 > prev_b and a0 > prev_a:
                            gap_sl = sl[prev_a:a0]
                            gap_tg = target_fold[prev_b:b0]
                            if len(gap_sl) * len(gap_tg) <= _MAX_ALIGN_WORK:
                                for ga, gb, gsz in SequenceMatcher(
                                    None, gap_sl, gap_tg, autojunk=False
                                ).get_matching_blocks():
                                    base = start + prev_a + ga
                                    for k in range(gsz):
                                        m_out[prev_b + gb + k] = src_index[base + k]
                        base = start + a0
                        for k in range(ln):
                            m_out[b0 + k] = src_index[base + k]
                        last_pos = base + ln
                        prev_a = a0 + ln
                        prev_b = b0 + ln
                    # Align trailing gap after the final anchor.
                    if prev_b < t_len and prev_a < s_len:
                        gap_sl = sl[prev_a:]
                        gap_tg = target_fold[prev_b:]
                        if len(gap_sl) * len(gap_tg) <= _MAX_ALIGN_WORK:
                            for ga, gb, gsz in SequenceMatcher(
                                None, gap_sl, gap_tg, autojunk=False
                            ).get_matching_blocks():
                                base = start + prev_a + ga
                                for k in range(gsz):
                                    m_out[prev_b + gb + k] = src_index[base + k]
                                if gsz:
                                    last_pos = base + gsz
                    al = sum(
                        1
                        for k, src in enumerate(m_out)
                        if src is not None and target_fold[k] != " "
                    )
                    return m_out, al, last_pos

        matcher = SequenceMatcher(None, sl, target_fold, autojunk=False)
        last_pos = None
        for a, b, size in matcher.get_matching_blocks():
            base = start + a
            for k in range(size):
                m_out[b + k] = src_index[base + k]
            if size:
                last_pos = base + size
        al = sum(1 for k, src in enumerate(m_out) if src is not None and target_fold[k] != " ")
        return m_out, al, last_pos

    def _styles_for_impl(self, text: str, *, skip_if_unstyled: bool = False) -> list[int] | None:
        """One style per character of *text*, or None when *text* does not
        align with the source well enough (see :data:`MIN_ALIGNED_SHARE`)."""
        if not text or not self.styled:
            return None
        target_norm, target_index = _collapse(text)
        if not target_norm:
            return None
        target_fold = target_norm
        prefix = self._styled_prefix
        found = self._norm.find(target_fold, self._cursor)
        if found < 0:
            found = self._norm.find(target_fold)
        if found >= 0:
            end_found = found + len(target_norm)
            self._cursor = end_found
            if skip_if_unstyled and prefix is not None and prefix[end_found] == prefix[found]:
                return None
            src_styles = self._styles
            src_index = self._index
            styles = [0] * len(text)
            for k, pos in enumerate(target_index):
                styles[pos] = src_styles[src_index[found + k]]
            return _settle_whitespace(text, styles)

        letters = len(target_norm) - target_norm.count(" ")
        if letters == 0:
            return None
        win_start = max(0, self._cursor - 64)
        win_end = min(len(self._norm), self._cursor + len(target_norm) * 2 + 128)
        matched, aligned, last = self._align_window(win_start, win_end, target_fold)
        if aligned < MIN_ALIGNED_SHARE * letters and (win_start > 0 or win_end < len(self._norm)):
            full_matched, full_aligned, full_last = self._align_window(
                0, len(self._norm), target_fold
            )
            if full_aligned > aligned:
                matched, aligned, last = full_matched, full_aligned, full_last
        if last is not None and aligned >= MIN_ALIGNED_SHARE * letters:
            self._cursor = max(self._cursor, last)
        if aligned < MIN_ALIGNED_SHARE * letters:
            return None
        found_at = [src for src in matched if src is not None]
        if found_at[-1] - found_at[0] > _MAX_SPREAD * len(target_norm) + _SPREAD_ROOM:
            return None
        src_styles = self._styles
        raw_styles = [src_styles[src] if src is not None else None for src in matched]
        if skip_if_unstyled and not any(raw_styles):
            return None
        norm_styles = _fill_gaps(raw_styles)
        styles = [0] * len(text)
        for k, pos in enumerate(target_index):
            styles[pos] = norm_styles[k]
        # Whitespace the collapse dropped (runs after the first space) sits
        # between two characters: it takes what both sides share.
        return _settle_whitespace(text, styles)

    def styles_for(self, text: str) -> list[int] | None:
        """One style per character of *text*, or None when *text* does not
        align with the source well enough (see :data:`MIN_ALIGNED_SHARE`)."""
        return self._styles_for_impl(text, skip_if_unstyled=False)

    def transfer(self, text: str) -> str | None:
        """*text* marked up with the source's styles; None when none land on it."""
        styles = self._styles_for_impl(text, skip_if_unstyled=True)
        if styles is None or not any(styles):
            return None
        return render(text, styles)


def _without_block_style(plain: str, styles: list[int]) -> list[int]:
    """*styles* without the italic or bold that covers every letter of the source.

    A title set in a bold face, an abstract or a caption set in italics, is
    the block's typeface, not emphasis within it (JATS does not mark it
    either), so it is not carried over.
    """
    shared = ITALIC | BOLD
    for ch, style in zip(plain, styles, strict=True):
        if ch.isalnum():
            shared &= style
            if not shared:
                return styles
    if shared == ITALIC | BOLD and not any(ch.isalnum() for ch in plain):
        return styles
    return [style & ~shared for style in styles]


def _fill_gaps(styles: list[int | None]) -> list[int]:
    """Give each unaligned character the styles both its aligned neighbours share."""
    out = [0] * len(styles)
    prev: int | None = None
    next_known: list[int | None] = [None] * len(styles)
    following: int | None = None
    for k in range(len(styles) - 1, -1, -1):
        next_known[k] = following
        if styles[k] is not None:
            following = styles[k]
    for k, style in enumerate(styles):
        if style is not None:
            out[k] = style
            prev = style
            continue
        after = next_known[k]
        out[k] = (prev & after) if prev is not None and after is not None else 0
    return out


def _settle_whitespace(text: str, styles: list[int]) -> list[int]:
    """Whitespace keeps only the styles of the characters on both sides of it,
    so a run never starts or ends with a space and sub/superscripts never
    cover a space. Dropped invisible marks (soft hyphens, zero-width chars)
    between two identically styled glyphs inherit their shared style so a
    soft hyphen inside an italic word does not split the tag."""
    if not any(styles):
        return styles
    n = len(text)
    sub_sup_mask = ~(SUB | SUP)
    for match in _WS_OR_DROPPED_RE.finditer(text):
        start, end = match.span()
        prev_style = styles[start - 1] if start > 0 else 0
        after = styles[end] if end < n else 0
        shared = prev_style & after
        if shared:
            span = text[start:end]
            if any(ch.isspace() for ch in span):
                shared &= sub_sup_mask
        for pos in range(start, end):
            styles[pos] = shared
    return styles


def transfer(text: str, source_markup: str | None) -> str | None:
    """*text* marked up with the styles of *source_markup*, a styled source it
    was taken from; None when the source carries no style that lands on it."""
    if not source_markup or not text:
        return None
    return StyleAligner(source_markup).transfer(text)


def offsets_markup(text: str, spans: list[tuple[int, int, int]]) -> str | None:
    """Mark *text* up from ``(start, end, style)`` spans; None when none applies."""
    if not spans:
        return None
    styles = [0] * len(text)
    for start, end, style in spans:
        for pos in range(max(0, start), min(len(text), end)):
            styles[pos] |= style
    if not any(styles):
        return None
    return render(text, _settle_whitespace(text, styles))


__all__ = [
    "BOLD",
    "ITALIC",
    "MIN_ALIGNED_SHARE",
    "SUB",
    "SUP",
    "StyleAligner",
    "StyledText",
    "escape",
    "has_style",
    "join_styled",
    "offsets_markup",
    "parse",
    "plain_text",
    "render",
    "transfer",
]

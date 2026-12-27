"""Tag set, word split and per-word features of the front-matter tagger.

The single source of truth for the tagger's input contract: bibr-training's
corpus builder and trainer import this module, so the model sees the same
words, the same input string and the same feature vectors at fit time and at
inference (the arrangement ``front_role_features`` has with the region-role
GBM).

The input is every text region of the paper's first ``MAX_PAGES`` pages in
reading order. Inside a region, words keep their printed spacing; regions are
joined with ``"\\n"``, so a newline in the input always means a region
boundary. Each word is labelled with one BIO tag; :mod:`.assemble` reads the
labelled spans back as printed text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from bibr.extract.front_role_features import NON_TEXT_LABELS, FrontRegion, region_features

CONTRACT_VERSION = 2

#: Pages of front matter the tagger reads (counted from the paper's first page).
MAX_PAGES = 2

FIELD_TYPES: list[str] = [
    "TITLE",
    "SUBTITLE",
    "GIVEN",
    "FAMILY",
    "AUTHOR_MARK",
    "AFFILIATION",
    "AFF_MARK",
    "EMAIL",
    "ORCID",
    "ABSTRACT",
    "KEYWORD",
    "JOURNAL",
    "VOLUME",
    "ISSUE",
    "PAGES",
    "ISSN",
    "PUBLISHER",
    "DATE",
    "LICENSE",
    "DOI",
    # Running heads, journal banners, section rubrics, page numbers and other
    # page furniture. Labelled explicitly so the model learns to cut it out of
    # a title region the parser fused it into.
    "FURNITURE",
]

BIO_TAGS: list[str] = ["O"] + [
    f"{prefix}-{field}" for field in FIELD_TYPES for prefix in ("B", "I")
]

# Layout labels one-hot encoded per word; anything else maps to "other".
LAYOUT_LABELS: tuple[str, ...] = (
    "doc_title",
    "paragraph_title",
    "text",
    "abstract",
    "header",
    "footer",
    "number",
    "footnote",
    "vision_footnote",
    "aside_text",
    "reference",
    "reference_content",
    "other",
)

_REGION_KEYS: tuple[str, ...] = (
    "x0_rel",
    "y0_rel",
    "width_rel",
    "height_rel",
    "center_offset",
    "font_rel_max",
    "font_bold",
    "is_first_on_page",
    "index_rel",
)
_WORD_KEYS: tuple[str, ...] = (
    "page_rel",
    "is_region_start",
    "word_pos_rel",
    "is_upper",
    "is_capitalized",
    "is_digit",
    "is_punct",
    "is_mark",
    "is_cjk",
    "len_scaled",
)

#: Feature vector layout, one float per key, in this order.
FEATURE_KEYS: tuple[str, ...] = (
    _REGION_KEYS + _WORD_KEYS + tuple(f"label_{label}" for label in LAYOUT_LABELS)
)
FEATURE_DIM = len(FEATURE_KEYS)

# Han, kana and Hangul characters are words of their own: unspaced CJK text
# would otherwise come out as one word carrying one tag.
_CJK = "[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]"
# Superscript and subscript digits ("Neri-Suárez²") are no letters: they are
# affiliation keys, and split off like ASCII digits.
_SCRIPT_DIGITS = "[\u00b2\u00b3\u00b9\u2070\u2074-\u2079\u2080-\u2089]"
_LETTERS = rf"(?:(?!{_CJK}|{_SCRIPT_DIGITS})[^\W\d_])+"
# A letter run may carry inner apostrophes and hyphens (O'Neil, Jean-Pierre);
# digits and every other character stand alone, so a superscript key glued to
# a name ("Smith1,2") splits into "Smith", "1", ",", "2".
WORD_RE = re.compile(rf"{_CJK}|{_LETTERS}(?:['’\-]{_LETTERS})*|\d+|{_SCRIPT_DIGITS}+|\S")
_CJK_RE = re.compile(_CJK)
_MARKS = frozenset("*†‡§¶#‖⁎∗✉☯✝")
SYMBOL_MARKS = _MARKS


@dataclass(frozen=True)
class TaggerWord:
    """One word of the tagger input; ``start``/``end`` index ``TaggerInput.text``."""

    text: str
    start: int
    end: int
    region: int  # position in ``TaggerInput.regions``


@dataclass(frozen=True)
class TaggerInput:
    text: str
    words: tuple[TaggerWord, ...]
    features: tuple[tuple[float, ...], ...]  # one FEATURE_KEYS vector per word
    regions: tuple[FrontRegion, ...]


def _region_text(region: FrontRegion) -> str:
    # A newline inside a region becomes a space: newlines mark region bounds.
    return re.sub(r"\s*\n\s*", " ", region.text or "").strip()


_LABEL_ONEHOT: dict[str, tuple[float, ...]] = {
    lbl: tuple(1.0 if candidate == lbl else 0.0 for candidate in LAYOUT_LABELS)
    for lbl in LAYOUT_LABELS
}


def _word_feature_tuple(word: str, pos: int, n_words: int) -> tuple[float, ...]:
    has_alpha = False
    n_alpha = 0
    all_upper = True
    has_alnum = False
    for ch in word:
        if ch.isalpha():
            has_alpha = True
            has_alnum = True
            n_alpha += 1
            if not ch.isupper():
                all_upper = False
        elif ch.isdigit() or ch.isalnum():
            has_alnum = True
    wlen = len(word)
    return (
        1.0 if pos == 0 else 0.0,
        pos / n_words if n_words else 0.0,
        1.0 if (has_alpha and n_alpha > 1 and all_upper) else 0.0,
        1.0 if word[:1].isupper() else 0.0,
        1.0 if word.isdigit() else 0.0,
        0.0 if has_alnum else 1.0,
        1.0 if word in _MARKS else 0.0,
        1.0 if _CJK_RE.match(word) is not None else 0.0,
        (wlen if wlen < 20 else 20) / 20.0,
    )


def _word_features(word: str, pos: int, n_words: int) -> dict[str, float]:
    vals = _word_feature_tuple(word, pos, n_words)
    return dict(zip(_WORD_KEYS[1:], vals, strict=True))


def build_tagger_input(
    regions: Sequence[FrontRegion],
    *,
    first_page_index: int = 0,
    max_pages: int = MAX_PAGES,
) -> TaggerInput:
    """The tagger's words, input string and feature rows for one paper.

    ``regions`` is the reading-order output of
    :func:`bibr.extract.front_role.build_front_regions` (every region, non-text
    ones included, so the region features match the region-role model's).
    """
    all_regions = list(regions)
    end_page = first_page_index + max_pages
    keep_indices = {
        i
        for i, r in enumerate(all_regions)
        if (r.label or "") not in NON_TEXT_LABELS and first_page_index <= r.page < end_page
    }
    region_rows = region_features(
        all_regions, include_indices=keep_indices, include_text_features=False
    )
    kept: list[tuple[FrontRegion, dict, str]] = []
    for i, (region, row) in enumerate(zip(all_regions, region_rows, strict=True)):
        if i not in keep_indices:
            continue
        text = _region_text(region)
        if text:
            kept.append((region, row, text))

    parts: list[str] = []
    words: list[TaggerWord] = []
    features: list[tuple[float, ...]] = []
    offset = 0
    for region_pos, (region, row, text) in enumerate(kept):
        if parts:
            parts.append("\n")
            offset += 1
        # A non-breaking hyphen stays inside its word like the plain one: "Bo\u2011Ake" is
        # one name. The model and the answers keep the character that is printed.
        matches = list(WORD_RE.finditer(text.replace("\u2011", "-")))
        label = region.label if region.label in LAYOUT_LABELS else "other"
        region_prefix = tuple(float(row[key]) for key in _REGION_KEYS) + (
            float(region.page - first_page_index),
        )
        label_suffix = _LABEL_ONEHOT[label]
        n_matches = len(matches)
        for pos, match in enumerate(matches):
            w_text = match.group()
            words.append(
                TaggerWord(
                    text=w_text,
                    start=offset + match.start(),
                    end=offset + match.end(),
                    region=region_pos,
                )
            )
            features.append(
                region_prefix + _word_feature_tuple(w_text, pos, n_matches) + label_suffix
            )
        parts.append(text)
        offset += len(text)

    return TaggerInput(
        text="".join(parts),
        words=tuple(words),
        features=tuple(features),
        regions=tuple(region for region, _, _ in kept),
    )


__all__ = [
    "BIO_TAGS",
    "CONTRACT_VERSION",
    "FEATURE_DIM",
    "FEATURE_KEYS",
    "FIELD_TYPES",
    "LAYOUT_LABELS",
    "MAX_PAGES",
    "SYMBOL_MARKS",
    "WORD_RE",
    "TaggerInput",
    "TaggerWord",
    "build_tagger_input",
]

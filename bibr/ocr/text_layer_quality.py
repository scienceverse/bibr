"""Page gates for reading a PDF from its text layer alone.

With no OCR model to fall back on, the text-layer backend
(:mod:`bibr.ocr.text_layer`) must decide per page whether the embedded text
can stand in for what is printed. Each gate measures one way a text layer
lies:

- **coverage**: the share of the text regions, by area and by count, that
  hold any text-layer glyph. A scan with a stray text stamp ("Downloaded
  from ...") has text, but not where the page's text is. Both shares must be
  low: one large region the layer has no text for (a screenshot of a
  questionnaire) lowers the area share of a born-digital page, but not the
  share of its regions, and is left unread on its own.
- **lexical**: Latin-script text should have the letters and function words
  of prose. A broken font encoding that maps every letter to another one (a
  Caesar shift, or the common offset of 29 code points that turns "The" into
  "7KH") moves the most common letters away; a layer with no word spaces
  glues whole lines into one token. Few function words alone is not enough
  to fail a page: a table, a list of author names or of stimulus words has
  none, but its letters are still those of a language.

The thresholds are deliberately loose: a page that fails loses all its text,
so a gate only fires on a layer that is wrong, not on one that is unusual.
They were checked on development PDFs; see the module constants.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

#: A glyph box ``(x0, y0, x1, y1)`` in the 0..1000 layout space, y down.
Box = tuple[float, float, float, float]

# --- Thresholds ---------------------------------------------------------------

#: A page fails when less than this share of its text regions holds
#: text-layer glyphs, both by area and by count.
MIN_TEXT_COVERAGE = 0.5
#: A text region counts as covered when it holds at least this many glyphs, or one
#: when it is no larger than MAX_LETTER_REGION: the letter of a figure's panel.
MIN_REGION_GLYPHS = 2
MAX_LETTER_REGION = 30.0
#: The lexical gate reads pages with at least this many letters, at least
#: this share of them Latin script ...
MIN_LEXICAL_LETTERS = 200
MIN_LATIN_LETTER_SHARE = 0.6
#: ... and counts function words on pages with at least this many tokens.
MIN_LEXICAL_TOKENS = 30
#: A page fails when more than this share of its letters sit in tokens of
#: at least GLUED_TOKEN_LETTERS letters (a layer without word spaces) ...
MAX_GLUED_LETTER_SHARE = 0.5
GLUED_TOKEN_LETTERS = 25
#: ... or when fewer than this share of its Latin letters (accents removed)
#: are the eight most common letters of its languages, COMMON_LETTERS ...
MIN_COMMON_LETTER_SHARE = 0.30
COMMON_LETTERS = frozenset("eaointsr")
#: ... or when fewer than this share of its tokens are common function words
#: and fewer than this share of its letters are common ones.
MIN_STOPWORD_SHARE = 0.04
MIN_COMMON_LETTER_SHARE_WITH_FEW_STOPWORDS = 0.45
# Checked on every page of the development sets (7,466 pages of Latin-script
# text, full-page text): 0.55 or more of their letters are common (1st
# percentile; 0.39 on the lowest page, dense mathematics), and the only
# pages that fail are the seven of one paper whose font maps every letter 29
# code points down. Function words alone failed 37 more pages: statistics
# tables, author lists, word lists and variable lists, many of them in
# appendices. With the letters of every fifth page Caesar-shifted, the gate
# catches 91% of the pages over the 25 shifts (every shift: 48% or more).

# Common function words of the Latin-script languages bibr's corpora carry.
# A text layer in any of them clears MIN_STOPWORD_SHARE many times over; a
# substituted alphabet almost never forms these words.
_STOPWORD_LINES = (
    "a an and are as at be by for from has have in is it its not of on or that the this to",
    "was were which with we our their these those also can may than been but",
    "der die das und ist im in den von zu mit sich des auf für nicht ein eine als auch es an",
    "werden aus er hat dass sie nach wird bei einer um am sind noch wie einem über so zum",
    "le la les de des du un une et est en que qui dans pour par sur au aux pas plus ce il",
    "elle sont avec ou se son sa ses leur nous vous",
    "el los las del y es en que por con para una al lo como más se su sus o sobre entre",
    "il lo la gli le di da del della che per con non una sono nel nella al",
    "o os as do da dos das em no na que com para por um uma não mais se ao à",
    "de het een en van in is op te dat die met voor zijn niet aan er ook als bij",
    "och att det som en är av för med till den på om har inte og er til af ikke paa",
    "w i z na się do nie że jest to o od po dla oraz jak",
    "a se na je že v z o do to jako pro by",
    "și în de la cu pe un o este care din pentru nu",
    "i je u na se da za od su ili kao",
    "ve bir bu da de için ile olarak olan",
    "dan yang di dari ini itu untuk dengan pada adalah tidak",
    "ja on ei että se kuin mutta tai myös",
    "és a az hogy nem egy is meg van",
    "và của các là có được trong cho một những với không này để",
    "ir kad yra su iš į tai bet kaip un ar kas par uz ja et ei see oli",
    "na ya wa kwa la katika ni za ang ng sa mga at ay",
    "dhe të në një për që me og að er í á sem",
    "i el les amb eta da ez du yn ac agus an ar die van het nie",
    "və bu ilə üçün va bilan uchun et in est ad cum non quod ut",
)
_STOPWORDS = frozenset(word for line in _STOPWORD_LINES for word in line.split())

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class PageGateResult:
    """One page's gate verdict: ``reason`` is None when the page passes."""

    reason: str | None
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.reason is None


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _coverage_boxes(chars: list[tuple[str, Box]], crop_box: Box) -> np.ndarray:
    """Project unrotated PDF glyphs for coverage without building layout char tuples.

    Match the scalar path's double precision projection and visibility checks.
    Only the surviving boxes are rounded to float32 for centre containment.
    """
    import numpy as np

    boxes = np.asarray([box for ch, box in chars if ch and not ch.isspace()], dtype=np.float64)
    if not boxes.size:
        return np.empty((0, 4), dtype=np.float32)
    cx0, cy0, cx1, cy1 = crop_box
    left, bottom, right, top = boxes.T
    u1 = (left - cx0) / ((cx1 - cx0) or 1.0) * 1000.0
    u2 = (right - cx0) / ((cx1 - cx0) or 1.0) * 1000.0
    v1 = (cy1 - top) / ((cy1 - cy0) or 1.0) * 1000.0
    v2 = (cy1 - bottom) / ((cy1 - cy0) or 1.0) * 1000.0
    x = np.minimum(u1, u2)
    y = np.minimum(v1, v2)
    keep = (x >= 0) & (x <= 1000) & (y >= 0) & (y <= 1000) & (u1 != u2) & (v1 != v2)
    # The centre calculation is symmetric in the two endpoints.
    return np.column_stack((u1[keep], v1[keep], u2[keep], v2[keep])).astype(np.float32)


def covered_regions(
    region_boxes: Sequence[Box], glyph_boxes: Sequence[Box] | np.ndarray
) -> list[bool]:
    """Per region of *region_boxes*, whether it holds text-layer glyph centres."""
    import numpy as np

    if len(glyph_boxes):
        glyphs = np.asarray(glyph_boxes, dtype=np.float32)
        cx = (glyphs[:, 0] + glyphs[:, 2]) / 2.0
        cy = (glyphs[:, 1] + glyphs[:, 3]) / 2.0
    else:
        cx = cy = np.zeros(0, dtype=np.float32)
    covered: list[bool] = []
    for box in region_boxes:
        inside = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])
        is_letter = max(box[2] - box[0], box[3] - box[1]) <= MAX_LETTER_REGION
        covered.append(int(inside.sum()) >= (1 if is_letter else MIN_REGION_GLYPHS))
    return covered


def text_coverage(region_boxes: Sequence[Box], glyph_boxes: Sequence[Box]) -> float | None:
    """Area-weighted share of *region_boxes* holding text-layer glyph centres.

    None when there is no text-labelled area to cover.
    """
    total = sum(_area(box) for box in region_boxes)
    if total <= 0:
        return None
    covered = covered_regions(region_boxes, glyph_boxes)
    return sum(_area(box) for box, hit in zip(region_boxes, covered, strict=True) if hit) / total


_ASCII_LATIN = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ASCII_COMMON = frozenset("eaointsrEAOINTSR")


@lru_cache(maxsize=512)
def _is_latin_letter(ch: str) -> bool:
    if ch in _ASCII_LATIN:
        return True
    if ord(ch) < 128:
        return False
    try:
        return unicodedata.name(ch).startswith("LATIN")
    except ValueError:
        return False


@lru_cache(maxsize=512)
def _base_letter(ch: str) -> str:
    """The letter without its accents, lower case ("É" -> "e")."""
    if ch in _ASCII_LATIN:
        return ch.lower()
    decomposed = unicodedata.normalize("NFKD", ch)
    return (decomposed[0] if decomposed else ch).lower()


def lexical_profile(texts: Iterable[str]) -> dict[str, float]:
    """Token statistics of Latin-script text; empty when there is too little.

    ``glued_letter_share``: share of letters in tokens of at least
    :data:`GLUED_TOKEN_LETTERS` letters. ``common_letter_share``: share of
    the Latin letters that are :data:`COMMON_LETTERS`. ``stopword_share``:
    share of tokens of two or more letters that are common function words.
    """
    tokens = [token for text in texts for token in _TOKEN_RE.findall(text)]
    letters = sum(len(token) for token in tokens)
    if letters < MIN_LEXICAL_LETTERS:
        return {}
    latin_count = 0
    common_count = 0
    ascii_latin = _ASCII_LATIN
    ascii_common = _ASCII_COMMON
    common_letters = COMMON_LETTERS
    for ch, count in Counter("".join(tokens)).items():
        if ch in ascii_latin:
            latin_count += count
            if ch in ascii_common:
                common_count += count
        elif _is_latin_letter(ch):
            latin_count += count
            if _base_letter(ch) in common_letters:
                common_count += count
    if latin_count / letters < MIN_LATIN_LETTER_SHARE:
        return {}
    glued = sum(len(token) for token in tokens if len(token) >= GLUED_TOKEN_LETTERS)
    profile = {
        "tokens": float(len(tokens)),
        "glued_letter_share": glued / letters,
        "common_letter_share": common_count / latin_count,
    }
    words = [token.lower() for token in tokens if len(token) >= 2]
    if len(words) >= MIN_LEXICAL_TOKENS:
        profile["stopword_share"] = sum(1 for word in words if word in _STOPWORDS) / len(words)
    return profile


def is_implausible(lexical: dict[str, float]) -> bool:
    """Whether a :func:`lexical_profile` reads as a broken encoding, not words."""
    common = lexical.get("common_letter_share", 1.0)
    return (
        lexical.get("glued_letter_share", 0.0) > MAX_GLUED_LETTER_SHARE
        or common < MIN_COMMON_LETTER_SHARE
        or (
            lexical.get("stopword_share", 1.0) < MIN_STOPWORD_SHARE
            and common < MIN_COMMON_LETTER_SHARE_WITH_FEW_STOPWORDS
        )
    )


def judge_page(
    *,
    coverage: float | None,
    rejected_regions: int,
    read_regions: int,
    lexical: dict[str, float],
    region_coverage: float | None = None,
) -> PageGateResult:
    """Combine the gate measures into one verdict, the first failing gate named.

    ``coverage`` is the area share of the text regions holding glyphs and
    ``region_coverage`` the share of them by count; the page is a scan only
    when both are low (a missing count share counts as low).
    ``rejected_regions`` of ``read_regions`` text regions with text-layer
    text failed the character gates (CID codes, U+FFFD, control or
    private-use characters); most of them failing is a broken font encoding,
    the rule :mod:`bibr.scan.page_kind` uses.
    """
    metrics: dict[str, float] = dict(lexical)
    if coverage is not None:
        metrics["coverage"] = coverage
    if region_coverage is not None:
        metrics["region_coverage"] = region_coverage
    if read_regions:
        metrics["rejected_share"] = rejected_regions / read_regions
    if (
        coverage is not None
        and coverage < MIN_TEXT_COVERAGE
        and (region_coverage is None or region_coverage < MIN_TEXT_COVERAGE)
    ):
        return PageGateResult("low_coverage", metrics)
    if rejected_regions >= 2 and rejected_regions >= 0.5 * read_regions:
        return PageGateResult("corrupt_text", metrics)
    if is_implausible(lexical):
        return PageGateResult("implausible_text", metrics)
    return PageGateResult(None, metrics)


# --- The OCR layer a scan carries ----------------------------------------------

#: A scan refused for its invisible OCR layer is read from that layer instead
#: only when at least this share of the layer's words are words a lexicon
#: knows (:func:`lexicon_word_share`). The letter and function-word gates above
#: pass a scanner's poor OCR ("tbe rcsults wcre"); this gate does not.
#: Checked on the development sets: the body text of 555 born-digital papers
#: scores 0.91 or more (0.99 median, many languages), the OCR layers of the
#: two scans that carry one 0.98.
MIN_LEXICON_WORD_SHARE = 0.7
#: Words of at least this many letters are judged ...
LEXICON_WORD_LETTERS = 3
#: ... the first this many of them, and none when there are fewer than
#: MIN_LEXICON_WORDS: a few words say nothing about the layer.
MAX_LEXICON_WORDS = 3000
MIN_LEXICON_WORDS = 50
#: Lexicons consulted beside those the text's own letters name: a Dutch,
#: Italian or Indonesian layer written without accents names none.
_BROAD_LEXICONS = ("en", "de", "fr", "es", "it", "nl", "pt", "id")


def _lexicon_script(word: str) -> bool:
    """Whether *word* is written in a script the lexicons can judge.

    The alphabets below U+0980 (Latin, Greek, Cyrillic, Hebrew, Arabic,
    Devanagari) and the extended Latin and Greek blocks. Chinese, Japanese
    and Korean run words together, so a wordfreq lookup of a run says nothing.
    """
    return all(ch < "\u0980" or "\u1e00" <= ch <= "\u1fff" for ch in word)


def lexicon_word_share(texts: Iterable[str], enough: float | None = None) -> float | None:
    """Share of the words in *texts* that a wordfreq lexicon has seen, or None.

    None when there are fewer than :data:`MIN_LEXICON_WORDS` words of
    :data:`LEXICON_WORD_LETTERS` letters or more in a script the lexicons can
    judge (:func:`_lexicon_script`). The lexicons are every one the text's
    letters name, then English and a broad Latin-script set; a word counts
    when any of them knows it at all.

    A lexicon costs a load of its table (some 30 MB each, kept for the life of
    the process), so they are consulted one at a time, each for the words the
    ones before it did not know, and with *enough* no further once that share
    is known: an English layer then loads English alone. The share returned is
    then at least *enough*, not exact; below it, every lexicon was consulted.
    """
    from bibr.input.consolidate_text import _max_zipf, _named_langs

    texts = list(texts)
    words = [
        token.lower()
        for text in texts
        for token in _TOKEN_RE.findall(text)
        if len(token) >= LEXICON_WORD_LETTERS and _lexicon_script(token)
    ][:MAX_LEXICON_WORDS]
    if len(words) < MIN_LEXICON_WORDS:
        return None
    counts = Counter(words)
    unknown = set(counts)
    known = 0
    for lang in dict.fromkeys((*_named_langs(" ".join(texts)), "en", *_BROAD_LEXICONS)):
        if not unknown or (enough is not None and known >= enough * len(words)):
            break
        found = {word for word in unknown if _max_zipf(word, (lang,)) > 0.0}
        known += sum(counts[word] for word in found)
        unknown -= found
    return known / len(words)

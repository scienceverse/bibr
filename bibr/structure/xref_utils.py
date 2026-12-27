"""Shared cross-reference and URL detection utilities.

Used by PDFParser to detect table/figure/supplementary/equation/section
cross-references and plain-text URLs in sentences.
"""

import logging
import re

from bibr.paper_contents import (
    PaperContents,
    PaperFigure,
    PaperSentence,
    PaperTable,
    PaperXref,
)
from bibr.structure.equation_labels import EQUATION_LABEL
from bibr.structure.float_labels import (
    FIGURE_WORD,
    LETTERED_LABEL,
    NUMBERED_LABEL,
    SUPPLEMENT_WORD,
    TABLE_WORD,
    FloatKind,
    is_supplementary_label,
    named_otherwise,
    normalize_label,
    opening_label,
    printed_label,
)
from bibr.utils.inline_markup import SUP, StyleAligner
from bibr.utils.text import URL_RE as URL_RE  # URL_RE re-exported here
from bibr.utils.text import collapse_ws

logger = logging.getLogger(__name__)

# Widest ``N-M`` span that is filled in element-by-element. A compound
# reference ("Tables 1-3", "[4-7]") is expanded so every id gets its own
# link, and the input is document text — so an unbounded fill lets one
# crafted or badly-OCR'd sentence ("Table 1-999999999") materialise a
# billion ints, tens of GB of RAM, from a single region. Real documents
# never enumerate more than a handful; a wider span is treated as a typo or
# a false positive and only its endpoints are kept.
MAX_INT_RANGE_SPAN = 64


def expand_int_range(lo: int, hi: int) -> list[int]:
    """Fill ``lo..hi`` inclusive, refusing to materialise an implausible span."""
    if hi - lo > MAX_INT_RANGE_SPAN:
        logger.debug("Refusing to expand implausible numeric range %d-%d", lo, hi)
        return [lo, hi]
    return list(range(lo, hi + 1))


# The dashes of a printed number range, for use inside a character class: most
# journals set "3-5" or "3–5", some a non-breaking hyphen, a figure dash or a
# minus sign.
RANGE_DASHES = r"\-\u2010-\u2013\u2212"
RANGE_DASH_RE = re.compile(f"[{RANGE_DASHES}]")

# ── Number separator used by supplementary/equation/section compound refs ──
# Matches: "1, 2 & 3", "1 and 2", "1-3"
_NUM_LIST = r"(?:\s*(?:[,&]|\band\b)\s*\d+)"
_NUM_RANGE = rf"(?:\s*[{RANGE_DASHES}]\s*\d+)?"

# ── Table / Figure xref patterns ──────────────────────────────────────────
# A mention is the word and one or more printed labels (see
# ``bibr.structure.float_labels``): "Table 3", "Tables 3.1 and 3.2", "Fig. 2a",
# "Figs. S1–S3", "Tables II and III", "Supplementary Table 4". A list holds
# numbered or lettered labels, not both, so the panels of "Fig. 2A, B" are not
# read as a figure "B".
# The letter lookbehind blocks substring matches — author names
# ("Constable 2014" → "table 2014"), suffix words with glued footnote
# markers ("stable11" → "table11"), URL path segments
# ("ditctab20121en.pdf" → "tab20121"), "config 3" → "fig 3", "unstable S1" —
# while still allowing an OCR-flattened marker glued to the word
# ("9Table 1"). Mirrors EQUATION_XREF_RE.
# A letter glued to a short form makes another word of it: "FIGO stage",
# "TBLC", "FIGS".
_LABEL_SEP = rf"\s*(?:[{RANGE_DASHES}]|,?\s*(?:&|\band\b)|,)\s*"


def _float_xref_re(word: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![A-Za-z])(?P<supplement>{SUPPLEMENT_WORD})?(?P<word>{word})\s*"
        rf"(?P<labels>{NUMBERED_LABEL}(?:{_LABEL_SEP}{NUMBERED_LABEL})*"
        rf"|(?<!fig|tab|tbl){LETTERED_LABEL}(?:{_LABEL_SEP}{LETTERED_LABEL})*)",
        re.IGNORECASE,
    )


TABLE_XREF_RE = _float_xref_re(TABLE_WORD)
FIGURE_XREF_RE = _float_xref_re(FIGURE_WORD)

# Re-reads a mention's label list one label at a time, the separator before
# each one telling a range ("1–3") from a list ("1 and 3").
_FIRST_NUMBERED_RE = re.compile(NUMBERED_LABEL, re.IGNORECASE)
_FIRST_LETTERED_RE = re.compile(LETTERED_LABEL, re.IGNORECASE)
_NEXT_NUMBERED_RE = re.compile(rf"(?P<sep>{_LABEL_SEP})(?P<label>{NUMBERED_LABEL})", re.IGNORECASE)
_NEXT_LETTERED_RE = re.compile(rf"(?P<sep>{_LABEL_SEP})(?P<label>{LETTERED_LABEL})", re.IGNORECASE)

# A caption that marks its float as a later piece of an earlier one: a
# bracketed marker near the label ("Table 3 (continued)", "FIGURE 2 (Cont.)"),
# or nothing but the label and the word ("Table 3 continued", "Figure 3.
# Cont."). Such a piece repeats the label when it was not merged into the first.
_CONTINUED_CAPTION_RE = re.compile(
    r"[(\[]\s*cont(?:inued|'d|d|\.)?\s*[)\]]"
    r"|^\s*(?:tables?|fig(?:ure)?s?\.?)\s*\S+?\s*[.:]?\s*cont(?:inued|'d|d|\.)\s*$",
    re.IGNORECASE,
)
# A label split into what precedes its last number and that number:
# "S12" → ("S", "12"), "3.1" → ("3.", "1").
_LABEL_NUMBER_RE = re.compile(r"(?P<head>.*?)(?P<number>\d+)")
# A picture that covers less of its page, in a unit where the whole page is 1000 × 1000,
# is a logo, an icon or a portrait unless it has a label or a caption.
_MIN_FIGURE_AREA = 20_000
_LETTER_PREFIX_RE = re.compile(r"[A-Za-z][.-]?")

# How a figure or table xref was resolved, exported as
# ``extraction.diagnostics.xref_tier``: by the float's printed label, or — for a
# float without one — by its position. When no float of that kind has a label, the
# printed number counts them; otherwise it is the only number that the labelled
# neighbours leave open.
LABEL_TIER = "label"
POSITION_TIER = "position"

# ── Supplementary xref patterns ───────────────────────────────────────────
# Matches: Supplementary Material, Supplemental Data 2, Supplementary Tables.
# A supplement named by a table or figure label ("Table S1", "Supplementary
# Figure 3") is read by the table/figure patterns above instead.
# Supp ids are unvalidated against real ids, so the lookbehind is the only
# defense against substring matches.
SUPP_NAMED_XREF_RE = re.compile(
    r"(?<![A-Za-z])(?:(?:Online\s+)?Supplementa(?:ry|l))\s+"
    r"(?:Tables?|Figures?|Fig\.?|Materials?|Information|Data|Methods?|Results?|Appendix)"
    r"(?:\s*(\d+" + _NUM_RANGE + _NUM_LIST + r"*))?",
    re.IGNORECASE,
)

# ── Equation xref patterns ────────────────────────────────────────────────
# Matches: Equation 3, Eq. 5, Eqs. 1-3, Equation (3), eq.(1), Eq. (2.3)
# The letter lookbehind blocks substring matches inside raw LaTeX and URLs
# ("\leq 1" → "eq 1", "osf.io/geq9x" → "eq9") while still allowing an
# OCR-flattened footnote marker glued to the word ("9Equations (1)").
# A hyphen before a lowercase short form is rejected too: unit spellings
# such as "CO2-eq. (39.1%)" would otherwise match from the "eq". A hyphen
# before longhand "Equation" is a range dash ("Equation 5-Equation 7"),
# so only the lowercase "eq" shape is refused. (An en dash is still
# allowed everywhere: longhand ranges print "Equation 5–Equation 7".)
# Dotted ids are captured whole so "Eq. (2.3)" isn't truncated to
# "Eq. (2".  The close paren is consumed only when the open paren was
# matched, so an enclosing parenthetical — "(see Equations 1 and 7)" —
# keeps its own ")". A trailing percent sign is rejected after the numbers
# ("eq. (39.1%)" is a share, not an equation).
# The match's word is captured so detect_xrefs can drop version-printed
# software ("EQS 6", "EQS 6.1", see _is_software_version_mention).
_EQ_NUM = r"\d+(?:\.\d+)*"
_EQ_NUM_RANGE = rf"(?:\s*[{RANGE_DASHES}]\s*{_EQ_NUM})?"
_EQ_NUM_LIST = rf"(?:\s*(?:[,&]|\band\b)\s*{_EQ_NUM}{_EQ_NUM_RANGE})*"
# Each number of a parenthesised list or range printed in its own parens:
# "Eqs. (1)-(3)", "Equations (2) and (3)", "Eqs. (4), (5) and (7)".
_EQ_PAREN_MORE = rf"(?:{_LABEL_SEP}\({EQUATION_LABEL}\))*"
_EQ_WORD = r"(?P<word>Equations?|Eqs?\.?)\s*"
_EQ_LABELS = (
    r"(?P<open>\()?"
    # A parenthesized label can include an appendix prefix or panel suffix.
    rf"(?P<nums>{EQUATION_LABEL}(?=\))|{_EQ_NUM}{_EQ_NUM_RANGE}{_EQ_NUM_LIST})"
    rf"(?(open)(?:\)(?P<more>{_EQ_PAREN_MORE}))?)"
)
EQUATION_XREF_RE = re.compile(
    rf"(?<![A-Za-z])(?<!-(?=(?-i:eq))){_EQ_WORD}{_EQ_LABELS}(?![\d.]*\s*%)",
    re.IGNORECASE,
)
# The XML element already identifies the kind, so the word can be outside it.
_TAGGED_EQUATION_RE = re.compile(rf"(?:{_EQ_WORD})?{_EQ_LABELS}", re.IGNORECASE)

# ── Section xref patterns ─────────────────────────────────────────────────
# Matches: Section 3, Sections 2 and 3, Subsection 2.4, §2.1, §§3.1-3.3
# The lookbehind blocks substring matches (journal name "Intersections 4:
# 26–50" → "sections 4"), but "Subsection 2.4" is a genuine section
# reference, so the "Sub" prefix is allowed explicitly.
SECTION_XREF_RE = re.compile(
    r"(?:(?<![A-Za-z])(?:Sub)?Sections?|§§?)\s*"
    r"(\d+(?:\.\d+)*"
    rf"(?:\s*[{RANGE_DASHES}]\s*\d+(?:\.\d+)*)?"
    r"(?:\s*(?:[,&]|\band\b)\s*\d+(?:\.\d+)*)*)",
    re.IGNORECASE,
)

# Every pattern above requires one of these literals (case-insensitively):
# "Table"/"Tab."→tab, "Tbl."→tbl, "Figure"/"Fig."→fig, "Supplementary"/
# "Supplemental"→supplementa, "Equation"/"Eq."→eq, "Section"/"Subsection"→
# section, and the section sign. A necessary condition, so a sentence that
# fails it can skip every pass — ~6.5 ms/paper of the shared serve event
# loop, verified match-identical on 200 real papers.
_XREF_PRESCAN_RE = re.compile(
    r"(?<![A-Za-z])(?:tab|tbl|fig|supplementa|eq(?:uation|[s.\s(\d])|(?:sub)?section)|§",
    re.IGNORECASE,
)

# Helper to parse number references like "1, 2, 3" or "1-3"
NUM_SEP_RE = re.compile(r"\d+")


def _normalize_xref_text(text: str) -> str:
    """Collapse internal whitespace (line breaks, NBSPs) inside xref content."""
    return collapse_ws(text)


def _expand_labels(text: str) -> list[str]:
    """Keep distinct printed labels when expanding a list or a bounded range."""
    labels: list[str] = []
    for part in re.split(r"[,&]|\band\b", text, flags=re.IGNORECASE):
        if not part.strip() or re.search(r"\d{10}", part):
            continue
        ends = [s.strip() for s in RANGE_DASH_RE.split(part)]
        if len(ends) == 1:
            labels.append(ends[0])
        elif len(ends) == 2 and all(s.isdecimal() for s in ends):
            # A reversed integer range is usually a typo or a false positive.
            labels.extend(map(str, expand_int_range(int(ends[0]), int(ends[1]))))
        else:
            labels.append(ends[0])
            for end in ends[1:]:
                labels[-1:] = _label_range(labels[-1], end)
    return labels


def _expand_nums(num_str: str) -> list[int]:
    """Expand the integer labels in a numbered supplement reference."""
    return [int(label) for label in _expand_labels(num_str) if label.isdecimal()]


def _equation_labels(match: re.Match[str]) -> list[str]:
    labels = match.group("nums") + re.sub(r"[()]", "", match.group("more") or "")
    return _expand_labels(labels)


def tagged_equation_labels(text: str) -> list[str]:
    """Printed members of an equation xref that supplies no XML target IDs."""
    match = _TAGGED_EQUATION_RE.fullmatch(text.strip())
    return _equation_labels(match) if match else []


def _label_range(first: str, last: str) -> list[str]:
    """The labels from *first* to *last*: "1"–"3", "S1"–"S3" (and "S1"–"3"),
    "3.1"–"3.3". Any other pair — or an implausible span — keeps its ends."""
    lo = _LABEL_NUMBER_RE.fullmatch(first)
    hi = _LABEL_NUMBER_RE.fullmatch(last)
    if lo is None or hi is None:
        return [first, last]
    head = lo.group("head")
    hi_head = hi.group("head")
    if not hi_head and _LETTER_PREFIX_RE.fullmatch(head):
        hi_head = head  # "Tables S1–3"
    lo_number, hi_number = int(lo.group("number")), int(hi.group("number"))
    if hi_head.casefold() != head.casefold() or lo_number >= hi_number:
        return [first, last]
    return [f"{head}{number}" for number in expand_int_range(lo_number, hi_number)]


def _mention_labels(match: re.Match[str]) -> list[tuple[str, bool]] | None:
    """The labels a table/figure mention prints, with ranges filled in.

    Each label comes with whether it can only name a supplement: after
    "Supplementary" a label that is neither a number (read as "S<n>") nor
    "S"-prefixed ("Supplementary Table A1"). ``None`` for a lettered label
    after a lowercase word ("the table I made"), which is prose.
    """
    text = match.group("labels")
    first = _FIRST_NUMBERED_RE.match(text)
    following = _NEXT_NUMBERED_RE
    if first is None:
        if match.group("word")[0].islower():
            return None
        first = _FIRST_LETTERED_RE.match(text)
        following = _NEXT_LETTERED_RE
    if first is None:  # the patterns above always leave one; typing guard only
        return None
    labels = [printed_label(first.group(0))]
    position = first.end()
    while (step := following.match(text, position)) is not None:
        label = printed_label(step.group("label"))
        if RANGE_DASH_RE.fullmatch(step.group("sep").strip()):
            labels[-1:] = _label_range(labels[-1], label)
        else:
            labels.append(label)
        position = step.end()
    if not match.group("supplement"):
        return [(label, False) for label in labels]
    return [
        (
            printed_label(label, supplement=True),
            not label[:1].isdigit() and not is_supplementary_label(label),
        )
        for label in labels
    ]


def _label_candidates(label: str) -> list[str]:
    """*label*, then — for a letter after a number ("2a") — the label without
    it, so a panel mention ("Figure 2a") finds figure "2"."""
    if len(label) > 1 and label[-1].isalpha() and label[-2].isdecimal():
        return [label, label[:-1]]
    return [label]


def _plain_number(label: str) -> int | None:
    """The number of a label that is one, a panel letter aside: 3 for "3" and
    "3a", ``None`` for "A1", "S2", "3.1" or "IV"."""
    number = _label_candidates(label)[-1]
    return int(number) if number.isdecimal() else None


def printed_number(label: str) -> int:
    """The first printed number ("S2" → 2) or 0 for an absent or unusable label."""
    number = NUM_SEP_RE.search(label)
    return int(number.group()) if number and len(number.group()) <= 9 else 0


def _is_software_version_mention(match: re.Match[str]) -> bool:
    """Whether an equation-pattern match names versioned software, not an equation.

    Structural-equation software is cited bare and versioned ("EQS 6.1",
    "EQS 6", Bentler): an all-caps short plural with no period. Real plural
    references print "Eqs." or "eqs", and real bare short forms ("eq 5",
    "eqs 4 and 8", "Eq (1)") take plain integers — so the caps-no-period
    plural is dropped whatever the number shape, while the dotted-number
    rule still covers the singular caps form ("EQ 2.3").
    """
    word = match.group("word")
    if word == "EQS":
        return True
    if word == "EQ":
        return "." in match.group("nums")
    return False


class _FloatIndex:
    """Where mentions of one kind of float (tables, or figures) point.

    ``by_label`` maps each normalized printed label to the ids of the floats
    printed with it. ``by_position`` lists the ids by page (a float without a
    page first), then in the order the parser produced them. ``inferred`` maps
    the numbers found for floats without a label to their ids; those in
    ``unnumbered`` get none.
    """

    def __init__(
        self,
        floats: list[tuple[int, str | None, int | None, str | None]],
        sentences: list[PaperSentence],
        kind: FloatKind,
        pattern: re.Pattern[str],
        unnumbered: frozenset[int] = frozenset(),
    ) -> None:
        self.by_label: dict[str, list[int]] = {}
        self._continued: set[int] = set()
        for float_id, label, _page, caption in floats:
            if label:
                self.by_label.setdefault(normalize_label(label), []).append(float_id)
            if caption and _CONTINUED_CAPTION_RE.search(caption[:80]):
                self._continued.add(float_id)
        ordered = sorted(floats, key=lambda item: item[2] or 0)
        self.by_position = [item[0] for item in ordered]
        self.inferred: dict[str, int] = {}
        # Only then can labelled neighbours leave a number for the others.
        if self.by_label and not all(label for _float_id, label, _page, _caption in floats):
            self.inferred = self._infer(
                [item for item in ordered if item[0] not in unnumbered],
                _mentioned_numbers(sentences, kind, pattern),
            )

    @staticmethod
    def _infer(
        ordered: list[tuple[int, str | None, int | None, str | None]],
        mentioned: dict[int, set[int | None]],
    ) -> dict[str, int]:
        """The numbers of the unlabelled floats whose neighbours leave no choice.

        Between two labelled floats, before the first and after the last, the
        numbers no float has go to the unlabelled floats there, in order. There
        must be as many of them as floats, and the text must mention each and
        not print its caption only on another page than the float's. After the
        last label the highest mentioned number is the end.
        """
        # A float labelled "A1", "S2" or "3.1", or captioned "Scheme 2", has no
        # place in the count.
        numbered = [
            (float_id, page, _plain_number(label) if label else None)
            for float_id, label, page, caption in ordered
            if (_plain_number(label) is not None if label else not named_otherwise(caption))
        ]
        used = {number for _float_id, _page, number in numbered}
        inferred: dict[str, int] = {}
        previous = 0
        waiting: list[tuple[int, int | None]] = []
        for float_id, page, number in [*numbered, (0, None, max(mentioned, default=0) + 1)]:
            if number is None:
                waiting.append((float_id, page))
                continue
            missing = [n for n in range(previous + 1, number) if n not in used]
            if len(missing) == len(waiting):
                pairs = list(zip(missing, waiting, strict=True))
                if all(
                    n in mentioned and (not mentioned[n] or page in mentioned[n])
                    for n, (_float_id, page) in pairs
                ):
                    inferred.update((str(n), float_id) for n, (float_id, _page) in pairs)
            previous, waiting = number, []
        return inferred

    def _named(self, ids: list[int]) -> int:
        """The float a label names: the only one printed with it or, when
        unmerged continuation pieces repeat the label, the only one that is not
        a continuation; else 0."""
        if len(ids) == 1:
            return ids[0]
        firsts = [float_id for float_id in ids if float_id not in self._continued]
        return firsts[0] if len(firsts) == 1 else 0

    def resolve(self, label: str, kind: str) -> tuple[str, int, str | None]:
        """``(xref_type, xref_id, tier)`` for a mention of *kind* printing *label*.

        When any float of the kind has a label, the label decides: one float
        printed with it is the target; two (ambiguous) leave the xref without
        one (``xref_id`` 0, exported as a null ``target_id``), and so does none,
        unless the number was inferred for a float without a label. When no
        float has a label, a plain number is the float's position. An
        "S"-prefixed label that no float carries names a supplement.
        """
        supplementary = is_supplementary_label(label)
        if self.by_label:
            candidates = _label_candidates(label)
            ids: list[int] = next(
                (
                    found
                    for candidate in candidates
                    if (found := self.by_label.get(normalize_label(candidate)))
                ),
                [],
            )
            if ids:
                return kind, self._named(ids), LABEL_TIER
            for candidate in candidates:
                if candidate in self.inferred:
                    return kind, self.inferred[candidate], POSITION_TIER
            if not supplementary:
                return kind, 0, LABEL_TIER
        elif not supplementary:
            number = next(
                (int(candidate) for candidate in _label_candidates(label) if candidate.isdecimal()),
                None,
            )
            if number is not None and 1 <= number <= len(self.by_position):
                return kind, self.by_position[number - 1], POSITION_TIER
            return kind, 0, POSITION_TIER
        return "supplementary", printed_number(label), None


def _is_small_picture(figure: PaperFigure) -> bool:
    """A picture without label and caption that is too small for a numbered figure."""
    boxes = [source.bbox for source in figure.provenance if source.bbox]
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    return not (figure.label or figure.caption) and bool(boxes) and area < _MIN_FIGURE_AREA


def _mentioned_numbers(
    sentences: list[PaperSentence], kind: FloatKind, pattern: re.Pattern[str]
) -> dict[int, set[int | None]]:
    """The plain numbers the text mentions, each with the pages that print its caption."""
    mentioned: dict[int, set[int | None]] = {}
    for sent in sentences:
        for match in pattern.finditer(sent.text):
            for label, _supplement_only in _mention_labels(match) or ():
                if (number := _plain_number(label)) is not None:
                    pages = mentioned.setdefault(number, set())
                    if match.start() == 0 and opening_label(sent.text, kind) == label:
                        pages.add(sent.page_number)
    return mentioned


def _without_raised_digits(sent: PaperSentence) -> str:
    """The text with each raised digit blanked out, at the same offsets.

    Raised digits cite works and are no part of a label: "Table 1<sup>10,11</sup>"
    reads "Table 110,11" as plain text.
    """
    source = sent.styled_source or ""
    styles = StyleAligner(source).styles_for(sent.text) if "<sup>" in source else None
    if styles is None:
        return sent.text
    return "".join(
        "\0" if style & SUP and char.isdigit() else char
        for char, style in zip(sent.text, styles, strict=True)
    )


def detect_xrefs(
    sentences: list[PaperSentence],
    tables: list[PaperTable],
    figures: list[PaperFigure],
    *,
    captions: list[PaperSentence] | None = None,
) -> list[PaperXref]:
    """Detect cross-references to tables, figures, supplementary materials,
    equations, and sections in sentences.

    Scans sentence text for patterns like "Table 1", "Figure 3", "Table S1",
    "Eq. 5", "Section 2", etc. and creates PaperXref objects linking each
    mention to the referenced item.

    A table or figure mention resolves by the floats' printed labels
    (``PaperTable.label``/``PaperFigure.label``): "Table 3.1" links the table
    captioned "Table 3.1", whatever its id. A float without a label takes the
    number its labelled neighbours leave open: with figures 1 and 3 labelled and
    one figure between them, "Figure 2" is that figure. Only when no float of
    that kind has a label is the printed number taken as a position: "Figure 2"
    is then the second figure by page. Every mention yields a row, with
    ``xref_id`` 0 when it names no float or two, and ``tier`` saying which way
    it resolved.

    Footnote xrefs are created separately by ``PDFParser.create_content_sections``.

    Parameters
    ----------
    sentences : list[PaperSentence]
        All sentences to scan for cross-references.
    tables : list[PaperTable]
        Tables available for cross-referencing.
    figures : list[PaperFigure]
        Figures available for cross-referencing.
    captions : list[PaperSentence], optional
        Read these instead of *sentences*, which then only tell which figure or
        table a number without a printed label means.

    Returns
    -------
    list[PaperXref]
        Detected cross-references.
    """
    xrefs: list[PaperXref] = []

    # Display formulas leave text[] for equation[]. They have no
    # exported text_id to anchor an xref.
    sentences, rows = (
        [
            sent
            for sent in part
            if not sent.is_display_formula and _XREF_PRESCAN_RE.search(sent.text)
        ]
        for part in (sentences, sentences if captions is None else captions)
    )

    float_patterns = (
        (
            "table",
            TABLE_XREF_RE,
            _FloatIndex(
                [(t.table_id, t.label, t.page_number, t.caption) for t in tables],
                sentences,
                "table",
                TABLE_XREF_RE,
            ),
        ),
        (
            "figure",
            FIGURE_XREF_RE,
            _FloatIndex(
                [(f.figure_id, f.label, f.page_number, f.caption) for f in figures],
                sentences,
                "figure",
                FIGURE_XREF_RE,
                frozenset(f.figure_id for f in figures if _is_small_picture(f)),
            ),
        ),
    )

    for sent in rows:
        text = _without_raised_digits(sent)
        # Table and figure xrefs, supplements named by a label included
        # ("Table S1", "Supplementary Figure 2"): one row per printed label.
        float_spans: list[tuple[int, int]] = []
        for kind, pattern, index in float_patterns:
            for m in pattern.finditer(text):
                labels = _mention_labels(m)
                if labels is None:
                    continue
                float_spans.append(m.span())
                for label, supplement_only in labels:
                    xref_type, xref_id, tier = (
                        ("supplementary", printed_number(label), None)
                        if supplement_only
                        else index.resolve(label, kind)
                    )
                    xrefs.append(
                        PaperXref(
                            xref_id=xref_id,
                            xref_type=xref_type,
                            contents=_normalize_xref_text(m.group(0)),
                            text_id=sent.text_id,
                            tier=tier,
                            start=m.start(),
                            end=m.end(),
                        )
                    )

        # Supplementary named refs (Supplemental Material, Supplementary Data 2)
        # that no table/figure mention above already covers. A sentence that is
        # nothing else ("Supplementary Material 1.") names a file of the list.
        for m in SUPP_NAMED_XREF_RE.finditer(text):
            if m.group() == text.strip(" .:") or any(
                start < m.end() and m.start() < end for start, end in float_spans
            ):
                continue
            if m.group(1):
                nums = _expand_nums(m.group(1))
                for num in nums:
                    xrefs.append(
                        PaperXref(
                            xref_id=num,
                            xref_type="supplementary",
                            contents=_normalize_xref_text(m.group(0)),
                            text_id=sent.text_id,
                            start=m.start(),
                            end=m.end(),
                        )
                    )
            else:
                xrefs.append(
                    PaperXref(
                        xref_id=0,
                        xref_type="supplementary",
                        contents=_normalize_xref_text(m.group(0)),
                        text_id=sent.text_id,
                        start=m.start(),
                        end=m.end(),
                    )
                )

        # Equation xrefs — no validation
        for m in EQUATION_XREF_RE.finditer(text):
            if _is_software_version_mention(m):
                continue
            for label in _equation_labels(m):
                xrefs.append(
                    PaperXref(
                        xref_id=printed_number(label),
                        xref_type="equation",
                        equation_label=label,
                        contents=_normalize_xref_text(m.group(0)),
                        text_id=sent.text_id,
                        start=m.start(),
                        end=m.end(),
                    )
                )

        # Section xrefs — no validation
        for m in SECTION_XREF_RE.finditer(text):
            # For section refs like "§2.1", extract the major number as xref_id
            if number := printed_number(m.group(1)):
                xrefs.append(
                    PaperXref(
                        xref_id=number,
                        xref_type="section",
                        contents=_normalize_xref_text(m.group(0)),
                        text_id=sent.text_id,
                        start=m.start(),
                        end=m.end(),
                    )
                )

    return xrefs


# The words before the label that a caption opens with: none in "Figure 2",
# "Extended Data" in "Extended Data Fig. 1".
_OPENING_WORDS_RE = re.compile(r"(?!See\b)(?:[A-Z][\w-]*\s+){0,3}")
# A figure or table of another work: "Adapted from Smith et al., Figure 3",
# "([12], Table 1)", "(Smith et al. 2019, Table 1)", and with the source after
# it "Figure 3 of ref. 12", "Figure 3 in Smith et al.".
_CITED_BEFORE_RE = re.compile(
    r"\b(?:adapted|modified|redrawn|reprinted|reproduced)\b[^;]*?"
    r"\b(?:from|after)\s+(?:\[|refs?\b|(?-i:[A-Z]))(?:[^.;]|\b(?:al|refs?)\.)*$"
    r"|(?:\[[\d,\s–-]+\]|\([^()]*\b(?:19|20)\d\d[a-z]?),\s*$",
    re.IGNORECASE,
)
_CITED_AFTER_RE = re.compile(
    r"[^\s.,;)]*,?\s*(?:with\s+permission\b|(?:(?:of|in|from|by)\s+)?(?:\[\d|refs?\b)"
    r"|(?:of|in|from|by)\s+[A-Z][\w’'-]+\s+(?:et\s+al\b|(?:and|&)\s+[A-Z]|\(\d))"
)
# The label right behind "taken from", and behind it the other work or a page of it:
# "Taken from Fig. 2, Levy et al. (2013)", "taken from Fig. 4 (p. 11)".
_TAKEN_FROM_RE = re.compile(
    r"\b(?:adapted|adopted|copied|modified|redrawn|reprinted|reproduced|taken)\s+from\s+$",
    re.IGNORECASE,
)
_WORK_BEHIND_RE = re.compile(
    r"[^\s.,;)]*,?\s*(?:\(pp?\.\s*\d|[A-Z][\w’'-]+"
    r"(?:\s+et\s+al\b|(?:\s+(?:and|&)\s+[A-Z][\w’'-]+)?,?\s+\(?(?:19|20)\d\d))"
)


def _is_cited_label(text: str, start: int, end: int) -> bool:
    """Whether the label at *start* to *end* names a figure or table of another work."""
    return bool(
        _CITED_BEFORE_RE.search(text, max(0, start - 300), start)
        or _CITED_AFTER_RE.match(text, end)
        or _TAKEN_FROM_RE.search(text, max(0, start - 40), start)
        and _WORK_BEHIND_RE.match(text, end)
    )


def detect_caption_xrefs(contents: PaperContents) -> list[PaperXref]:
    """Detect what the captions and notes of a paper refer to.

    Must be called once they are sentences of *contents*, each in a section of
    its own. The label a caption opens with, and any other mention of the
    figure or table it belongs to, refers to nothing. Nor does the source of
    something that comes from another work.
    """
    own = {t.section_id: ("table", t.table_id) for t in contents.tables}
    own |= {f.section_id: ("figure", f.figure_id) for f in contents.figures}
    notes = {s.section_id for s in contents.sections if s.synthetic_kind == "footnote"}
    captions = {
        s.text_id: s for s in contents.sentences if s.section_id in own or s.section_id in notes
    }
    found = detect_xrefs(
        [s for s in contents.sentences if s.text_id not in captions],
        contents.tables,
        contents.figures,
        captions=list(captions.values()),
    )
    kept = []
    for xref in found:
        caption = captions[xref.text_id]
        start, end = xref.start or 0, xref.end or 0
        if (
            own.get(caption.section_id) != (xref.xref_type, xref.xref_id)
            and not _OPENING_WORDS_RE.fullmatch(caption.text, 0, start)
            and not _is_cited_label(caption.text, start, end)
        ):
            kept.append(xref)
    return kept

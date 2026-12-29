"""Display-text repair helpers shared across the PDF-parser region mixins.

Pure string / bbox utilities extracted verbatim from
:mod:`bibr.structure.pdf_parser` so the region-handler mixins
(:mod:`~bibr.structure.parse_headings`, :mod:`~bibr.structure.parse_media`,
:mod:`~bibr.structure.parse_text`) can share them without importing the parser.

The cross-module helpers (:func:`bbox_to_tuple`,
:func:`collapse_numbered_prefix_spaces`, :func:`repair_heading_artifacts`,
:func:`strip_heading_watermark_text`, :func:`strip_markdown_emphasis`) are
public; ``_display_alias`` and ``_repair_study_marker_spacing`` remain private
module-internal helpers.
"""

import re

from bibr.paper_contents import CANONICAL_SECTION_ALIASES, FRONT_MATTER_FURNITURE_LABELS


def bbox_to_tuple(bbox: list | tuple | None) -> tuple[float, float, float, float] | None:
    """Coerce a layout region ``bbox_2d`` (list[float]) to the 4-tuple Provenance expects."""
    if bbox is None or len(bbox) < 4:
        return None
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def is_turned(box: tuple[float, float, float, float]) -> bool:
    """Is a label in this box printed up the page? A line of text is wider than tall."""
    return box[3] - box[1] > box[2] - box[0]


# Matches a leading dotted-number prefix that has at least one space *inside*
# the dotted run, e.g. "3. 1", "3. 2.1", "3. 2. 1". Used to repair a spaced
# "3. 1 Encoder" back to "3.1 Encoder" before level inference runs. Most of
# these came from bibr's own OCR list-marker normalisation
# (``bibr.ocr.postprocess.clean_ocr_content``), which no longer splits a
# number; OCR output and older cached regions can still carry them.
_NUMBERED_PREFIX_WITH_SPACES_RE = re.compile(r"^(\s*\d+(?:\.\s*\d+)+)")
# Same repair for lettered-appendix sub-headings: "A. 1" -> "A.1", "B. 2. 1"
# -> "B.2.1". A single leading uppercase letter followed by a dotted-number
# run (a digit is required after each dot, so "A. Title" is left untouched).
_LETTER_PREFIX_WITH_SPACES_RE = re.compile(r"^(\s*[A-Z](?:\.\s*\d+)+)")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_HEADING_COMPACT_RE = re.compile(r"[^a-z0-9]+")


def _compact_alias_display(alias_table) -> dict[str, str]:
    """Compact key (ASCII letters and digits) -> alias. An alias with no ASCII
    letter or digit (Cyrillic, CJK, Arabic) has an empty key and is left out:
    every such alias would share it, and the last one would be offered for
    any heading in those scripts."""
    table: dict[str, str] = {}
    for aliases in alias_table.values():
        for alias in aliases:
            key = _HEADING_COMPACT_RE.sub("", alias.lower())
            if key:
                table[key] = alias
    return table


_COMPACT_ALIAS_DISPLAY: dict[str, str] = _compact_alias_display(CANONICAL_SECTION_ALIASES)
_ALIAS_LOWER_SET: set[str] = {
    alias.lower() for aliases in CANONICAL_SECTION_ALIASES.values() for alias in aliases
}
# Match compact study/experiment labels like "Study1", "Experiment2a", "Study A",
# "Exp. 1", while NOT splitting ordinary plural/abbreviated words ("Experiments",
# "Experiments and Results", "Expt. 1").
_COMPACT_STUDY_MARKER_RE = re.compile(
    r"^\s*(?P<label>study|experiment|exp\.?)"
    r"(?:"
    r"\s*(?P<num_token>\d+[a-z]?)"
    r"|\s+(?P<spaced_token>[ivxl]+|[a-z])"
    r"|(?P<upper_token>(?-i:[A-Z]))"
    r")"
    r"(?P<rest>$|[\s:.\-–—].*)",
    re.IGNORECASE,
)

# A line that ends in a slash set against its word ("ROAM/\nEORTC-1308"): the
# next line goes on with the other half of the pair.
_SLASH_LINE_END_RE = re.compile(r"(?<=\S/)[^\S\r\n]*[\r\n]\s*")

_MD_EMPHASIS_RE = re.compile(r"^(\*{1,3}|_{1,3})(.+?)\1$", re.DOTALL)


def collapse_numbered_prefix_spaces(text: str) -> str:
    """Remove stray whitespace inside a leading dotted-number/-letter prefix.

    "3. 1 Encoder"  -> "3.1 Encoder"
    "3. 2. 1 Foo"   -> "3.2.1 Foo"
    "A. 1 Proof"    -> "A.1 Proof"
    "B. 2. 1 Lemma" -> "B.2.1 Lemma"
    "3.1 Encoder"   -> "3.1 Encoder"   (unchanged)
    "3. Background" -> "3. Background" (single number — not a multi-level prefix)
    "A. Appendix"   -> "A. Appendix"   (letter + word — no dotted-number run)
    """
    m = _NUMBERED_PREFIX_WITH_SPACES_RE.match(text) or _LETTER_PREFIX_WITH_SPACES_RE.match(text)
    if m is None:
        return text
    return re.sub(r"\.\s+", ".", m.group(1)) + text[m.end() :]


def _display_alias(alias: str) -> str:
    """Human-readable display form for a canonical lowercase alias."""
    return " ".join(part.capitalize() if part.islower() else part for part in alias.split())


def _repair_study_marker_spacing(text: str) -> str:
    """Repair compact study markers such as ``Study1`` → ``Study 1``."""
    m = _COMPACT_STUDY_MARKER_RE.match(text)
    if m is None:
        return text
    token = m.group("num_token") or m.group("spaced_token") or m.group("upper_token") or ""
    label = m.group("label")
    if label.lower().startswith("exp."):
        label_display = "Exp."
    else:
        label_display = label.capitalize()
    return f"{label_display} {token}{m.group('rest')}".strip()


def repair_heading_artifacts(text: str) -> str:
    """Clean display-only heading artifacts left after raw text cleanup.

    Raw C0 controls are stripped before parser dispatch. When those controls
    were acting as layout separators, the surviving heading can be compacted
    (``Study1`` / ``GeneralDiscussion``). This repairs only trusted, short
    section-label shapes.
    """
    text = _SLASH_LINE_END_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return text

    text = _repair_study_marker_spacing(text)

    # A header that already matches a canonical alias is not an artifact —
    # leave it alone. Without this, compact-key collisions in the alias map
    # (e.g. "keywords" vs "key words") rewrite legitimate headers. A camel
    # boundary means the text is a fused artifact, not a plain alias match.
    if _CAMEL_BOUNDARY_RE.search(text) is None and text.lower() in _ALIAS_LOWER_SET:
        return text

    key = _HEADING_COMPACT_RE.sub("", text.lower())
    alias = _COMPACT_ALIAS_DISPLAY.get(key)
    if alias and " " in alias and " " not in text:
        return _display_alias(alias)

    split = _CAMEL_BOUNDARY_RE.sub(" ", text)
    if split != text:
        key = _HEADING_COMPACT_RE.sub("", split.lower())
        alias = _COMPACT_ALIAS_DISPLAY.get(key)
        if alias and " " in alias:
            return _display_alias(alias)

    return text


# A heading line that holds a single letter is usually a watermark glyph the
# heading box caught: "IV PROPOSED METHOD\nR" under a diagonal "RETRACTED",
# "m\nPotential confounding variables" beside an accepted-manuscript stamp.
# Only a first (lowercase) or last line counts: a letter inside the heading is
# part of it ("TOWARDS\nA\nFORMALISM", "Weighted L\np\nspaces"). A last
# line is kept after a word that takes a letter ("Appendix\nA", "Study\nB")
# or after a single character.
_LETTER_TAKING_WORD_RE = re.compile(
    r"\b(?:appendix|study|experiment|part|chapter|section|phase|panel|box|group|type|"
    r"model|case|sample|table|figure|supplement|vitamin|hepatitis|class|grade|stage|"
    r"cohort|wave|trial|series|scenario|condition|option|plan|factor|protein|category|"
    r"level|hypothesis|arm|lemma|theorem|proposition|corollary|step|task|session)$",
    re.IGNORECASE,
)
# A manuscript line number caught from the gutter ("668 References"): a
# leading integer above any plausible section number.
_GUTTER_NUMBER_RE = re.compile(r"^(\d{2,4})\s+(?=[^\W\d])")
_MAX_SECTION_NUMBER = 50
# The heading as the PDF outline spells it, its number glued on, before the
# heading as printed ("22Loading Tests 2.2. Loading Tests").
_OUTLINE_PREFIX_RE = re.compile(
    r"^(?P<glued>\d+)(?P<word>[^\W\d]\S*)(?:\s.*?)?\s"
    r"(?=(?P<number>\d+(?:\.\d+)+|\d+(?=\.))\.?\s+(?P=word)(?:\s|$))"
)
# Section names and furniture labels by their letters alone, for closing up a
# letter-spaced heading whose word gaps were lost ("A R T I C L E I N F O").
# Where two names share their letters ("key words", "keywords"), the one with
# fewer words wins.
_COMPACT_HEADING_NAMES: dict[str, str] = {
    _HEADING_COMPACT_RE.sub("", name): name
    for name in sorted(
        {*_ALIAS_LOWER_SET, *FRONT_MATTER_FURNITURE_LABELS},
        key=lambda name: (-name.count(" "), name),
    )
}


def _is_alias(text: str) -> bool:
    return text.strip(" :.").lower() in _ALIAS_LOWER_SET


def _despace_letters(line: str) -> str:
    """Close up a letter-spaced line ("A B S T R A C T" → "ABSTRACT").

    Words stay apart where the line has two or more spaces between letters;
    with single spaces only, the letters must spell a known section name or
    furniture label, whose word breaks are then restored ("A R T I C L E I N
    F O" → "ARTICLE INFO"). So must the letters of a line that is only cut
    into pieces ("DATA AVA ILAB IL ITY" → "DATA AVAILABILITY"). Anything else
    is returned unchanged.
    """
    tokens = line.split()
    if not all(token.isalpha() for token in tokens):
        return line
    if min(map(len, tokens), default=0) > 2:  # words, not pieces ("Foot notes")
        return line
    words = re.split(r"\s{2,}", line.strip())
    if len(words) > 1 and len(tokens) >= 4 and all(len(token) == 1 for token in tokens):
        return " ".join(word.replace(" ", "") for word in words)
    letters = "".join(tokens)
    name = _COMPACT_HEADING_NAMES.get(letters.lower())
    if name is None:
        return line
    out: list[str] = []
    pos = 0
    for word in name.split():
        size = len(_HEADING_COMPACT_RE.sub("", word))
        out.append(letters[pos : pos + size])
        pos += size
    return " ".join(out)


def _is_watermark_glyph(lines: list[str], i: int) -> bool:
    line = lines[i]
    if len(line) != 1 or not line.isalpha():
        return False
    if i == 0:
        return line.islower()
    if i != len(lines) - 1:
        return False
    # A trailing letter is a watermark only under a heading set in capitals
    # ("IV PROPOSED METHOD\nR") or a bare section name ("Results\nR"); under
    # a mixed-case heading it is a label ("Results for Hypothesis\nA",
    # "Treatment arm\nB").
    letters = [char for line in lines[:i] for char in line if char.isalpha()]
    capitals = bool(letters) and all(char.isupper() for char in letters)
    if not capitals and not _is_alias(" ".join(lines[:i])):
        return False
    before = lines[i - 1].split()[-1]
    return len(before) > 1 and not _LETTER_TAKING_WORD_RE.search(before)


def strip_heading_watermark_text(text: str) -> str:
    """Remove watermark letters, gutter numbers, letter spacing and overprints.

    Runs on a heading region's raw text, before its lines are joined:

    - a lowercase first line, or a last line holding a single letter under a
      heading set in capitals, is dropped when the rest of the heading holds
      two or more words or is a known section name (``"V MODULE
      DESCRIPTION\\nT"`` → ``"V MODULE DESCRIPTION"``, ``"o\\nStatistical
      Analyses"`` → ``"Statistical Analyses"``), unless the line before ends
      in a word that takes a letter (``"APPENDIX\\nA"``); a mixed-case
      heading keeps its trailing letter (``"Treatment arm\\nB"``);
    - a leading integer above 50 is dropped when the rest is a known section
      name (``"668 References"`` → ``"References"``);
    - the outline's copy of the heading, its number glued on, is dropped before
      the printed one (``"4Conclusions 4. Conclusions"`` → ``"4. Conclusions"``);
    - letter-spaced lines are closed up (``"A B S T R A C T"`` →
      ``"ABSTRACT"``);
    - a heading printed several times over (``"2.1. Loading Tests 2.1.
      Loading Tests"``) is kept once.

    Text without any of these shapes is returned unchanged.
    """
    lines = [line.strip() for line in re.split(r"[\r\n]+", text)]
    lines = [line for line in lines if line]
    if not lines:
        return text
    changed = False

    if len(lines) >= 2:
        kept = [line for i, line in enumerate(lines) if not _is_watermark_glyph(lines, i)]
        rest = " ".join(kept)
        if len(kept) < len(lines) and (len(rest.split()) >= 2 or _is_alias(rest)):
            lines = kept
            changed = True

    despaced = [_despace_letters(line) for line in lines]
    if despaced != lines:
        lines = despaced
        changed = True
    joined = " ".join(lines)

    m = _GUTTER_NUMBER_RE.match(joined)
    if m and int(m.group(1)) > _MAX_SECTION_NUMBER and _is_alias(joined[m.end() :]):
        joined = joined[m.end() :]
        changed = True

    m = _OUTLINE_PREFIX_RE.match(joined)
    if m and m.group("glued") == m.group("number").replace(".", ""):
        joined = joined[m.end() :]
        changed = True

    words = joined.split()
    for period in range(1, len(words) // 2 + 1):
        if len(words) % period:
            continue
        unit = words[:period]
        if words == unit * (len(words) // period) and (period >= 2 or _is_alias(unit[0])):
            joined = " ".join(unit)
            changed = True
            break

    return joined if changed else text


def strip_markdown_emphasis(text: str) -> str:
    """Unwrap leading+trailing markdown emphasis from a heading string.

    Handles "**References**", "__Methods__", "*Discussion*", "_Title_" by
    stripping matched-pair ``*``/``_`` markers (1-3 chars) at both ends.
    Iterates so that nested wrappers like ``**_X_**`` collapse fully.
    Strips at most a few iterations — heading text shouldn't contain
    pathologically nested emphasis.
    """
    text = text.strip()
    for _ in range(3):
        m = _MD_EMPHASIS_RE.match(text)
        if m is None:
            break
        text = m.group(2).strip()
    return text

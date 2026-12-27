"""Printed figure and table labels.

A float's label is what its caption prints after the word, as printed with
whitespace removed: "3" for "Table 3.", and likewise "3.1", "S2", "A1", "IV"
or "C". A caption opening "Supplementary Table 4" or "Suppl. Fig. 4" is
labelled "S4", so it is found by a mention of "Table S4" and of "Supplementary
Table 4" alike. In-text mentions resolve against these labels
(:func:`bibr.structure.xref_utils.detect_xrefs`), compared with
:func:`normalize_label`.

The patterns here are shared by caption detection in the PDF parser and by
mention detection, so a label printed one way is read the same way in both.
"""

from __future__ import annotations

import re
from typing import Literal

FloatKind = Literal["figure", "table"]

# The words a figure or table caption, and a mention of one, open with.
FIGURE_WORD = r"(?:Figures?|Figs?\.?)"
TABLE_WORD = r"(?:Tables?|Tab\.?|Tbl\.?)"
_WORDS: dict[str, str] = {"figure": FIGURE_WORD, "table": TABLE_WORD}

# The words a caption opens with in papers written in Dutch, a Scandinavian
# language, Spanish, French, Portuguese, Polish, German or Italian. Captions
# only: mentions are read with the words above. The longer spellings come
# first, and none may run on into a letter, so "TABELA 1" is not read as
# "TABEL" with a label "A", nor "FIGURE LEGENDS" as "FIGUR" with "E".
OTHER_TABLE_WORD = r"(?:Tabella|Tabelle|Tabela|Tabell|Tabel|Tableau|Tabla)(?![A-Za-z])"
OTHER_FIGURE_WORD = r"(?:Figura|Figuur|Figur|Abbildung|Abb\.)(?![A-Za-z])"
# What a table caption opens with, up to its label: the word and the space
# after it ("Table 2", "Tabelle 2"), or the abbreviation "Tab. 2" of German
# and central European journals, which may be printed without the space.
TABLE_CAPTION_OPENER = rf"(?:(?:Table|{OTHER_TABLE_WORD})\s+|Tab\.\s*)"
_CAPTION_WORDS: dict[str, str] = {
    "figure": rf"(?:{FIGURE_WORD}|{OTHER_FIGURE_WORD})",
    "table": rf"(?:{TABLE_WORD}|{OTHER_TABLE_WORD})",
}

# The caption of a float that is numbered as neither a figure nor a table. It opens
# with a capital: a line that opens "graph A shows" goes on with a sentence.
OTHER_FLOAT_CAPTION_RE = re.compile(
    r"^(?=(?-i:[A-Z]))(?:Scheme|Box|Chart|Plate|Exhibit|Graph|Map|Diagram|Illustration|Photo)s?\.?"
    r"\s*(?:\d|[IVX]+\b|[A-Z]\b)",
    re.IGNORECASE,
)

# "Supplementary Table 4", "Supplemental Figure 2", "Suppl. Fig. 1", "Sup. Fig. 1".
SUPPLEMENT_WORD = r"(?:(?:Online\s+)?(?:Supplementa(?:ry|l)\s+|Sup(?:pl?)?\.\s*))"

# One printed label. A numbered label is a number, possibly dotted ("3.1"),
# with an optional letter prefix ("S2", "S 2", "A1", "A.1", "A-1") and an
# optional letter after it ("2a" — a panel, or a table printed as "2a"). It
# may be glued to the next word, as extracted text sometimes is ("Figure
# 3shows"). A lettered label is a roman numeral or a single capital ("IV",
# "C"); it is case-sensitive even inside an IGNORECASE pattern, so prose
# ("table civil") is no label. Numbers take at most three digits, so a year
# ("Tables 2019") is not read as one.
NUMBERED_LABEL = r"(?:[Ss]\s?|[A-Za-z][.-]?)?\d{1,3}(?:\.\d{1,3})*(?:[A-Za-z](?![A-Za-z]))?(?!\d)"
LETTERED_LABEL = r"(?-i:[IVXLCDM]+|[A-Z])(?![A-Za-z0-9])"
LABEL = rf"(?:{NUMBERED_LABEL}|{LETTERED_LABEL})"

# eLife-style supplements print their parent's label and then name themselves
# ("Figure 1—figure supplement 1", "Table 2—source data 1"). They are not the
# parent, so they get no label rather than a duplicate of the parent's.
_NOT_A_SUPPLEMENT_OF = (
    r"(?!\s*[—–-]\s*(?-i:(?:figure|table)\s+supplement|source\s+(?:data|code)|video|animation)\b)"
)

# Preprints name supplementary figures instead of numbering them ("Sup. Fig.
# PSEUDOTIME", "Sup. Fig. PT - …"). A name is a label only after a supplement
# word and a singular figure or table word, in capitals, and followed by the
# caption's separator, its end, or a capitalised title word or panel marker,
# so an all-capitals heading ("SUPPLEMENTARY TABLE OF CONTENTS") is no label.
_NAMED_SUPPLEMENT_LABEL = (
    r"(?-i:(?!(?:AND|OF|FOR|THE|LEGENDS?|CAPTIONS?)\b)[A-Z][A-Z0-9]{1,15})"
    r"(?=\s*(?:[:.–\-—|]|$)|\s+(?-i:[A-Z][a-z]|\())"
)
_SINGULAR_WORDS: dict[str, str] = {"figure": r"(?:Figure|Fig\.?)", "table": r"(?:Table|Tab\.?)"}

_CAPTION_LABEL_RES = {
    kind: re.compile(
        rf"(?P<supplement>{SUPPLEMENT_WORD})?{word}\s*(?P<label>{LABEL}){_NOT_A_SUPPLEMENT_OF}"
        rf"|{SUPPLEMENT_WORD}{_SINGULAR_WORDS[kind]}\s*(?P<named>{_NAMED_SUPPLEMENT_LABEL})",
        re.IGNORECASE,
    )
    for kind, word in _CAPTION_WORDS.items()
}

# A label element on its own (JATS ``<label>``): "Table 2", "Fig. 3.", a bare
# "S1", or PLOS's "S1 Table".
_LABEL_ELEMENT_RES = {
    kind: re.compile(
        rf"(?:(?P<supplement>{SUPPLEMENT_WORD})?{word}\s*)?(?P<label>{LABEL})"
        rf"(?:\s*{word})?\s*[.:]?",
        re.IGNORECASE,
    )
    for kind, word in _WORDS.items()
}

_SUPPLEMENTARY_LABEL_RE = re.compile(r"s[.-]?\d")


def printed_label(label: str, *, supplement: bool = False) -> str:
    """*label* as printed with whitespace removed; "S" prefixed when the word
    before it said "Supplementary" and the label does not start with one."""
    label = "".join(label.split())
    if supplement and label[:1].isdigit():
        return f"S{label}"
    return label


def caption_label(caption: str | None, kind: FloatKind) -> str | None:
    """The label *caption* prints after its figure or table word, or ``None``.

    "Table 3.1. Descriptives" → "3.1"; "TABLE IV" → "IV"; "Supplementary Table
    4" → "S4"; "Figure A1:" → "A1"; "Sup. Fig. PSEUDOTIME" → "PSEUDOTIME". A
    caption that opens with the other kind's word ("Table 2" for a figure) has
    no label of this kind.
    """
    if not caption:
        return None
    match = _CAPTION_LABEL_RES[kind].match(caption.strip())
    if match is None:
        return None
    if match.group("named") is not None:
        return match.group("named")
    return printed_label(match.group("label"), supplement=bool(match.group("supplement")))


# What a caption says when its float is a later piece of an earlier one. The
# word stands in brackets at the caption's end ("Table 3 Uses (continued)",
# "Table 3 (Cont.)"), or the caption is the label and the word and nothing
# else ("Table 2. Cont.", "Table 3 continued"). A bare word after a title is
# too likely to be caption prose.
_CONTINUED_WORD = r"cont(?:inued|['’]d|d|\.)"
_CLOSING_CONTINUED_RE = re.compile(rf"[(\[]\s*{_CONTINUED_WORD}\s*[)\]]\s*[.:]?\s*$", re.IGNORECASE)
_ONLY_CONTINUED_RE = re.compile(rf"[\s.:|]*{_CONTINUED_WORD}\s*[.:]?\s*$", re.IGNORECASE)


def is_continuation_caption(caption: str | None, kind: FloatKind) -> bool:
    """Whether *caption* marks its float as a later piece of an earlier one.

    "Table 3 Uses (Continued)", "Table 2. Cont." and "Table 3 continued" do;
    "Table 2. Continued use of the drug" does not.
    """
    if not caption:
        return False
    text = caption.strip()
    if _CLOSING_CONTINUED_RE.search(text):
        return True
    match = _CAPTION_LABEL_RES[kind].match(text)
    return match is not None and _ONLY_CONTINUED_RE.match(text, match.end()) is not None


# What follows the label where a caption opens: nothing, a separator (not the
# dash of "Figs. 2–4") or a title, perhaps after panel letters ("(A) ", "a–c ").
# Text in brackets is no title when the sentence goes on after it ("(Panel A) plots").
_TITLE_RE = re.compile(
    r"\s*(?:$|[.:|]|[—–-](?!\s*\w?\d)"
    r"|(?:\(?[A-Za-z]\)?[\s,&–-]+)*(?!\([^()]*\)\s+[a-z])[(\[“\"‘']?(?:[A-Z]\w|\d))"
)


def opening_label(text: str | None, kind: FloatKind) -> str | None:
    """The label of a *text* that opens a caption, else ``None``.

    "Fig. 3 Survival curves", "Figure 2. (A) Mean" and "Figure 4" do. A sentence
    about the figure does not: it goes on in lower case or closes a bracket
    ("Figure 2 shows", "Fig. 2 B shows", "Fig. 3). The"), names a panel ("Fig.
    2A. The") or prints the word in lower case ("figure 2. The").
    """
    text = (text or "").strip()
    match = _CAPTION_LABEL_RES[kind].match(text)
    if match is None or text[0].islower() or text[match.end() - 1].isalpha():
        return None
    return caption_label(text, kind) if _TITLE_RE.match(text, match.end()) else None


# A caption that has no label and yet numbers its float, as another kind
# ("Scheme 2", "Extended Data Fig. 1", or "Table 3" under an image) or as an
# eLife supplement; or the caption of a graphical abstract.
_OTHER_NAME_RE = re.compile(
    r"(?:[^\W\d_]+[\s.:–-]+){1,3}[A-Z]?\d|(?:graphical|visual)\s+abstract\b", re.IGNORECASE
)


def named_otherwise(caption: str | None) -> bool:
    """Whether the *caption* of a float without a label names it as something
    else ("Scheme 2"), so that no figure or table number is missing."""
    return _OTHER_NAME_RE.match((caption or "").strip()) is not None


def label_element_label(text: str | None, kind: FloatKind) -> str | None:
    """The label in a stand-alone label element such as JATS ``<label>``.

    The word is stripped ("Table 2" → "2", "Fig. 3" → "3"); a bare "S1" stays
    "S1". Anything else in the element ("Scheme 1", "Figure 1—figure supplement
    1") means it is no label of this kind.
    """
    if not text:
        return None
    match = _LABEL_ELEMENT_RES[kind].fullmatch(text.strip())
    if match is None:
        return None
    return printed_label(match.group("label"), supplement=bool(match.group("supplement")))


def normalize_label(label: str) -> str:
    """The form labels are compared in: case-insensitive, whitespace removed."""
    return "".join(label.split()).casefold()


def is_supplementary_label(label: str) -> bool:
    """True for an "S"-prefixed label: "S2", "S1.3", "S.2"."""
    return bool(_SUPPLEMENTARY_LABEL_RE.match(normalize_label(label)))

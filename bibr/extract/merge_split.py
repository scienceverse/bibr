"""Detect and split under-segmented reference strings.

A merged reference segment — two adjacent references glued into one string by an
under-segmenting segmenter — carries a structural tell that is independent of the
segmenter's own confidence: a *second* author-date onset mid-string. This module
finds those interior onsets (``find_interior_onsets``) and splits at them
(``split_merged_refs``). Pure stdlib; no network, no LLM.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable
from itertools import pairwise

# Parenthesized date anchor — mirrors geom_features.early_year_paren's date body,
# extended with "(in press)". The date must sit immediately after "(", so a year
# embedded in a longer parenthetical — "(Original work published 1900)" — does NOT
# match. That immediacy is the main precision safeguard.
_DATE_ANCHOR = re.compile(
    r"\((?:(?:19|20)\d\d[a-z]?|n\.?\s?d\.?|in press[a-z]?)\)",
    re.IGNORECASE,
)

# The volume after a date in parentheses, with its issue or its pages: a journal is
# named with the year it began ("Quarterly Journal of Experimental Psychology (2006),
# 74(6)"). The date of an entry is followed by its title, which can also open with a
# number ("1984: A novel", "1984 (2nd ed.)", "1,500 scientists").
_VOLUME_AFTER_DATE = re.compile(
    r"[\s.,]*\d{1,4}(?:\s*\(\d{1,4}(?:[-\u2010-\u2013]\d{1,4})?\)"
    r"|(?:\s*:\s*|,\s+)\d+\s*[-\u2010-\u2013]\s*\d)"
)

# Words that mark a parenthetical date as part of one reference, not a new onset.
_META_BEFORE = re.compile(
    r"published|reprinted|retrieved|cited|edition|originally"
    r"|\bed\.|\bvol\.|\bno\.|\bpp\.|\btrans\.",
    re.IGNORECASE,
)

# A parenthetical date that is an in-text citation inside a reference's own title —
# "...A correction to Cousineau (2005)", "Comment on Bem (2011)", "Reply to Wilson
# and Gilbert (2013)" — belongs to the SAME reference, not a new one. The cue verb
# (reply/comment/correction/...) plus to/on/of must abut the date with no sentence
# or paren break in between, so a ref1 title that merely *ends* "...A comment." or
# contains "Corrections for"/"...responses." far upstream is NOT suppressed.
_INTITLE_CITE = re.compile(
    r"\b(?:repl(?:y|ies|ied)|comment\w*|response|respond\w*|rejoinder|correction"
    r"|corrigend\w*|erratum|errata|critique|reanalys\w*|re-?analys\w*|replicat\w*"
    r"|reconsider\w*|revisit\w*|reexamin\w*|re-?examin\w*)\b[^.(]{0,35}"
    r"\b(?:to|on|of)\b[^.(]{0,40}$",
    re.IGNORECASE,
)
# How far before a date an in-title citation can start: it runs at most 77
# characters past the end of its cue word, so a match is missed only when the
# cue word runs past 40 letters. Searching just this tail keeps a long string
# linear.
_INTITLE_REACH = 120

_TOKEN = re.compile(r"\S+")
_CAP_TOKEN = re.compile(r"[A-Z][\w.''\-]*$")
_CAP_TOKEN_BODY = re.compile(r"[\w.''\-]+$")
_CONNECTOR = {"and", "of", "for", "the", "&", "de", "van", "von", "der"}
_MAX_LEAD = 60


def _is_cap_token(clean: str) -> bool:
    """True when ``clean`` opens with a Unicode uppercase letter and has word/name syntax."""
    return bool(clean) and clean[0].isupper() and bool(_CAP_TOKEN_BODY.match(clean))


# Bare-year reference onset (arXiv / ACL / Springer "FirstName LastName, ...
# YEAR. Title." style). Unlike _DATE_ANCHOR the year is unparenthesized, so the
# "<byline>. YEAR. <title>" shape is the whole signal: a year that opens its own
# mini-sentence — a period boundary before it, a period after it — with an author
# byline immediately preceding. group(1) is the bare 4-digit year (an optional
# disambiguating suffix letter follows) for the 1900-2035 sanity range.
_BARE_YEAR_ONSET = re.compile(r"(?<=[.)])\s+((?:19|20)\d\d)[a-z]?\.\s")
# An interior onset must start this far into the string — the first reference's
# own byline opens at offset 0 and is never an interior split.
_MIN_INTERIOR_OFFSET = 40
# Bylines run longer than _MAX_LEAD for multi-author arXiv lists ("Luisa
# Bentivogli, Bernardo Magnini, Ido Dagan, ..."); cap the byline heuristic here.
_MAX_BYLINE_LEAD = 120

# Numbered-list reference onset (Vancouver/Nature/IEEE): a reference-ending
# boundary (')' or '.') then "N. " then a letter — the next author, lowercase
# particle names ("ten Cate", "van der …") included. The lookbehind keeps the
# boundary out of the match so the onset lands on the digit (the new ref keeps
# its number). The boundary requirement excludes "Edition 2." (a word, not "."/")"
# precedes it); the increment check (below) excludes volume/page/year integers.
_NUM_ONSET = re.compile(r"(?<=[.)])\s+(\d{1,3})\.\s+(?=[^\W\d_])")
_NUMBERED_ENTRY_START = re.compile(r"\s*(\d{1,3})\.\s+(?=[^\W\d_])")
# Bracketed numbering (IEEE/ACM "[11] R. Aishwarya, …"). The marker is its
# own boundary, so nothing has to close the entry before it: an entry can end
# "Springer, Berlin, Heidelberg" with no period. Group 1 is the marker (the new
# reference keeps it), group 2 the number; at most 3 digits, so a bracketed
# year ("[2019]") never matches. The next entry opens on its author's initial,
# a quote or a parenthesis that does not hold a number ("[4] (2001)" is a
# date); ``_bracketed_interior_onsets`` also rejects a lowercase letter in any
# script, which keeps an in-title citation ("… of [3] in …") out, and the
# increment check keeps the remaining in-entry brackets out.
_BRACKET_ONSET = re.compile(r"(?<=\S)\s+(\[(\d{1,3})\])\s*(?=[^\W\d_]|[\"“‘']|\((?!\d))")
_BRACKETED_ENTRY_START = re.compile(r"\s*\[(\d{1,3})\]\s*(?=[^\W\d_]|[\"“‘'(])")

# Abbreviations that legitimately precede an interior "N." inside ONE reference
# (volume/edition/page/section markers) — a number after these is not a new ref.
_NUM_ABBREV_BEFORE = re.compile(
    r"\b(?:vol|vols|no|nos|pp|p|ed|eds|edn|chap|chaps|pt|pts|sec|secs"
    r"|fig|figs|suppl|ser|bd)\.\s*$",
    re.IGNORECASE,
)
# Longer than any abbreviation above with its period: how much text before an
# interior "N." the abbreviation search reads.
_NUM_ABBREV_REACH = 16

# Edition/volume words printed AFTER the number ("2. Aufl.", "4. Auflage",
# "3. udg.", "2. uppl.", "2. ed.", "5. baskı") in German, Nordic, Slavic,
# Hungarian, Turkish and Romance bibliographies. An interior "M. " followed by
# one of these continues the same reference even when M is the next entry
# number. Up to three qualifiers may stand between the number and the edition
# word ("2. überarb. Aufl.", "2. vollständig überarbeitete Auflage", "2. rev. ed.").
# They are matched in lowercase only: a capitalised one is the next entry's
# author ("2. Verbeek ED, …", "2. Neumann B. …").
_EDITION_QUALIFIER = (
    r"(?:(?-i:überarb|erw|vollst|neu|durchges|aktual|verb|unver|korr|ergänz|bearb|rev"
    r"|expanded|enlarged|updated|přeprac|doplněn|rozšíř|popr|uzup|átdolg|bőv|augm)"
    r"[^\W\d_]*\.?,?\s+(?:(?:und|u\.|and|a|i|és|et)\s+)?)"
)
_NUM_EDITION_AFTER = re.compile(
    rf"{_EDITION_QUALIFIER}{{0,3}}"
    r"(?:aufl(?:age)?|ausg(?:abe)?|udg(?:ave)?|utg(?:ave)?|uppl(?:aga|agan)?|oppl(?:ag)?"
    r"|painos|ed|edn|edition|éd|édition|edici[oó]n|edi[çc][ãa]o|edizione|izd|izdanje"
    r"|изд|издание|vyd|vydání|wyd|wydanie|kiad(?:ás)?|bask[ıi]|bd|jg|jahrg(?:ang)?|hrsg)\b",
    re.IGNORECASE,
)

# Any letter: the title text that separates two references' date anchors.
_LETTER = re.compile(r"[^\W\d_]")

# Prepositions and citation-cue verbs that open an in-title/in-note citation
# ("From Brown (1958) to today", "See Smith (2001)", "In Jones (2010)") rather
# than a new reference's author lead, unless closed by sentence punctuation and
# followed by explicit author syntax (comma, "&", or initials).
_LEAD_PREPOSITION_OR_CUE = frozenset(
    {
        "about",
        "after",
        "against",
        "around",
        "as",
        "before",
        "between",
        "beyond",
        "by",
        "cf",
        "compare",
        "despite",
        "during",
        "following",
        "for",
        "from",
        "in",
        "into",
        "like",
        "on",
        "over",
        "per",
        "see",
        "since",
        "through",
        "to",
        "toward",
        "towards",
        "under",
        "unlike",
        "upon",
        "using",
        "via",
        "with",
        "within",
        "without",
    }
)
_SENTENCE_CLOSE_CHARS = '.?!)]"”'
_LEAD_FIRST_WORD_RE = re.compile(r"[^\W\d_]+")
_LEAD_INITIALS_RE = re.compile(r"(?:^|[\s,])[A-ZÀ-ÖØ-Þ]\.")

# Bare-year byline and post-year title guards: reject single-word org/venue
# acronyms ("IEEE", "SPECOM", "Springer") without multi-word or initialed author
# syntax, and reject post-year tails that open with a page range, link
# boilerplate ("Publisher Full Text"), or a web/access locator rather than a
# work title.
_BYLINE_CONJUNCTION_RE = re.compile(r"\b(?:and|et|und)\b", re.IGNORECASE)
_BYLINE_WORDS_RE = re.compile(r"[^\W\d_]+")
_NON_TITLE_AFTER_YEAR_RE = re.compile(
    r"^(?:"
    r"(?:pp?\.\s*)?\d{1,6}\s*[-–—]\s*\d{1,6}(?:\s*[.,;|]|$)"
    r"|pp?\.\s*\d+"
    r"|(?:Publisher\s+Full\s+Text|PubMed\s+Abstract|PubMed\s+Central|Google\s+Scholar|CrossRef)\b"
    r"|(?:also\s+)?(?:available\s+(?:at|from|on|online)|retrieved\s+(?:from|on)"
    r"|accessed(?:\s+on)?|https?://|www\.|doi\s*:)"
    r")",
    re.IGNORECASE,
)


def _last_cap_run_start(
    s: str, tokens: list[tuple[int, int]], token_starts: list[int], end: int, reach: int
) -> int | None:
    """Start offset of the trailing run of capitalized author/org tokens in
    ``s[:end]`` (lowercase connectors allowed mid-run), or None if the last token is
    not capitalized. Numbers break the run, so an earlier journal/volume cannot be
    swept in.

    ``tokens`` are the whitespace-separated spans of ``s`` and ``token_starts``
    their starts. A run that reaches back before ``reach`` is None too: its lead
    is too long to be author-like, so the walk stops there instead of
    tokenising the whole prefix."""
    start: int | None = None
    for i in range(bisect_left(token_starts, end) - 1, -1, -1):
        off, tok_end = tokens[i]
        if off < reach and start is None:
            return None
        raw_tok = s[off : min(tok_end, end)]
        clean = raw_tok.strip(".,;&")
        if start is not None and raw_tok.endswith(".") and not _is_initials_token(raw_tok):
            break
        if not (
            _is_cap_token(clean)
            or (start is not None and (raw_tok in {"&", "…", "..."} or clean.lower() in _CONNECTOR))
        ):
            break
        if off < reach:
            return None
        start = off
    return start


_BYLINE_CONTINUATION_BEFORE_RE = re.compile(
    r"(?:[,&…]|\.\.\.|\b(?:and|et|und))$",
    re.IGNORECASE,
)


def _is_author_like(lead: str) -> bool:
    """True when ``lead`` looks like a short author/org name, not prose or a title."""
    max_len = _MAX_BYLINE_LEAD if ("," in lead or "&" in lead or "…" in lead) else _MAX_LEAD
    if not lead or len(lead) > max_len or not lead[:1].isupper():
        return False
    words = re.findall(r"[^\W\d_]+", lead)
    if not words or (len(words) == 1 and len(words[0]) < 2):
        return False
    capped = sum(1 for w in words if w[:1].isupper())
    return capped / len(words) >= 0.6


# What can stand right before an author lead and is no part of it: a web address or
# DOI with its label, which closes the reference before, and the label of the box
# with the article's own citation, read in the middle of the list ("TO CITE THIS
# ARTICLE: Gilbert, R. A. (2022)").
_OWN_CITATION_LABEL = r"\bcite\s+this\s+(?:article|paper)(?:\s+as)?\s*:"
_BEFORE_LEAD_RE = re.compile(
    rf"(?:\bdoi\s*:\s*|https?://|www\.|\b10\.\d{{4,9}}/)\S+|{_OWN_CITATION_LABEL}",
    re.IGNORECASE,
)
_OWN_CITATION_NEXT_RE = re.compile(rf"{_OWN_CITATION_LABEL}$", re.IGNORECASE)


def _lead_start(
    s: str, anchor_pos: int, tokens: list[tuple[int, int]], token_starts: list[int]
) -> int | None:
    """Offset where the reference owning the date anchor at ``anchor_pos`` begins,
    or None when the text before the anchor is not an author/org lead.

    Considers two candidate starts — the last ". " sentence boundary, and the
    trailing capitalized-token run (the softening for URL-ended prior refs like
    "...fungus-strain United Nations. (n.d.)"). Among the candidates whose lead is
    author-like, returns the smallest offset so a leading "U.S." is not dropped.
    A lead never reaches back over a link, which belongs to the reference before
    it ("..., 87, 16-37. DOI: https://doi.org/... Gilbert, R. A. (2022)"), or over
    the label of the article's own citation.
    ``tokens``/``token_starts`` are ``s``'s whitespace-separated spans.

    Only the text a lead of ``_MAX_BYLINE_LEAD`` characters can span is read, so
    a string of many merged references stays linear.
    """
    end = anchor_pos
    while end > 0 and s[end - 1].isspace():
        end -= 1
    # The lead is s[c:anchor_pos].strip(" ."): one that starts before ``reach``
    # keeps a character more than _MAX_BYLINE_LEAD before its end, too long to qualify.
    lead_end = anchor_pos
    while lead_end > 0 and s[lead_end - 1] in " .":
        lead_end -= 1
    reach = max(0, lead_end - _MAX_BYLINE_LEAD)
    while reach > 0 and s[reach - 1] in " .":
        reach -= 1
    candidates: set[int] = set()
    search_end = end
    while search_end > max(0, reach - 2):
        term = s.rfind(". ", max(0, reach - 2), search_end)
        if term == -1:
            break
        prev_toks = s[max(0, term - 32) : term].rsplit(None, 1)
        if prev_toks and _is_initials_token(prev_toks[-1]):
            search_end = term
            continue
        candidates.add(term + 2)
        break
    cap = _last_cap_run_start(s, tokens, token_starts, end, reach)
    if cap is not None:
        candidates.add(cap)
    floor = max((m.end() for m in _BEFORE_LEAD_RE.finditer(s, reach, end)), default=0)
    while floor < end and s[floor].isspace():
        floor += 1
    candidates = {max(c, floor) for c in candidates}
    valid = [
        c
        for c in candidates
        if c > 0
        and not _BYLINE_CONTINUATION_BEFORE_RE.search(s[max(0, c - 32) : c].rstrip())
        and _is_author_like(s[c:anchor_pos].strip(" ."))
    ]
    return min(valid) if valid else None


def _numbered_interior_onsets(ref_string: str) -> list[int]:
    """Char offsets (>0) where a new NUMBERED reference begins inside ``ref_string``.

    For Vancouver/Nature/IEEE bibliographies the year sits at the END of each
    reference, so the author-date heuristic finds no author lead before the second
    date and under-splits. The unambiguous delimiter is instead the sequential
    "N." marker. Anchored on a leading "N.", an interior "M." is an onset only when
    it sits at a ref-ending boundary (``_NUM_ONSET``), is not an abbreviation
    (``_NUM_ABBREV_BEFORE``, e.g. "Vol. 2."), is not an edition or volume
    number (``_NUM_EDITION_AFTER``, e.g. "2. Aufl."), and continues the
    sequence (``M == previous + 1``). The strict increment is the precision
    safeguard: volume/page/year integers don't form a run, so they can't be
    onsets. A string that starts with a bracketed number ("[10] …") gets the
    same treatment for "[M]" markers (``_bracketed_interior_onsets``). Empty
    unless the string starts with a number followed by a letter."""
    m0 = _NUMBERED_ENTRY_START.match(ref_string)
    if m0 is None:
        return _bracketed_interior_onsets(ref_string)
    expected = int(m0.group(1)) + 1
    offsets: list[int] = []
    for m in _NUM_ONSET.finditer(ref_string):
        if int(m.group(1)) != expected:
            continue
        if _NUM_ABBREV_BEFORE.search(ref_string, max(0, m.start() - _NUM_ABBREV_REACH), m.start()):
            continue
        if _NUM_EDITION_AFTER.match(ref_string, m.end()):
            continue
        offsets.append(m.start(1))
        expected += 1
    return offsets


def _bracketed_interior_onsets(ref_string: str) -> list[int]:
    """Char offsets (>0) where a new "[N]"-numbered reference begins inside
    ``ref_string``: an interior "[M]" with ``M == previous + 1``. Empty unless
    the string starts with a bracketed number."""
    m0 = _BRACKETED_ENTRY_START.match(ref_string)
    if m0 is None:
        return []
    expected = int(m0.group(1)) + 1
    offsets: list[int] = []
    for m in _BRACKET_ONSET.finditer(ref_string):
        if int(m.group(2)) != expected or ref_string[m.end() : m.end() + 1].islower():
            continue
        offsets.append(m.start(1))
        expected += 1
    return offsets


def _is_preposition_lead(ref_string: str, start: int, anchor_pos: int) -> bool:
    """True when the apparent lead opens with a preposition or citation cue
    ("From Brown", "See Smith", "In Jones") without a sentence-ending close
    and explicit author structure ("See, K.", "From, A., & Brown, B.")."""
    lead = ref_string[start:anchor_pos].strip(" .")
    m = _LEAD_FIRST_WORD_RE.match(lead)
    if m is None or m.group(0).casefold() not in _LEAD_PREPOSITION_OR_CUE:
        return False
    before = ref_string[max(0, start - 16) : start].rstrip()
    has_sentence_close = bool(before) and before[-1] in _SENTENCE_CLOSE_CHARS
    has_author_structure = "," in lead or "&" in lead or _LEAD_INITIALS_RE.search(lead) is not None
    return not (has_sentence_close and has_author_structure)


def _parendate_interior_onsets(ref_string: str) -> list[int]:
    """Char offsets (>0) where a new PARENTHESIZED-date reference begins inside
    ``ref_string`` — the author-date onset shape ("Author, A. (YEAR). ..."). An
    onset is a date anchor (``_DATE_ANCHOR``) whose preceding text is an
    author/org lead (``_lead_start``), skipping second dates that are reference
    metadata (``_META_BEFORE``), part of a journal's name (``_VOLUME_AFTER_DATE``)
    or an in-title citation (``_INTITLE_CITE``).
    Empty unless the string carries at least two parenthesized dates.

    A merge puts reference 1's title (and container) between its date and
    reference 2's author lead. A lead that opens right after the date of the
    reference it would end, as in "Brown, T. (2018). Beyond Kahneman and
    Tversky (1979): ...", is the start of a title that cites another work, so
    it is not an onset. That date is the one that opened the current
    reference (the first anchor, then each accepted onset's), not merely the
    previous anchor: a reference whose title ends in its own "(2000)" still
    ends there when the next reference follows."""
    anchors = list(_DATE_ANCHOR.finditer(ref_string))
    if len(anchors) < 2:
        return []
    tokens = [m.span() for m in _TOKEN.finditer(ref_string)]
    token_starts = [off for off, _ in tokens]
    offsets: list[int] = []
    head = anchors[0]
    for i in range(1, len(anchors)):
        at = anchors[i].start()
        between = ref_string[anchors[i - 1].end() : at]
        if _META_BEFORE.search(between) or _VOLUME_AFTER_DATE.match(ref_string, anchors[i].end()):
            continue
        if _INTITLE_CITE.search(ref_string, max(0, at - _INTITLE_REACH), at):
            continue
        start = _lead_start(ref_string, at, tokens, token_starts)
        if start is None or start <= 0 or start in offsets:
            continue
        if _is_preposition_lead(ref_string, start, at):
            continue
        if not _LETTER.search(ref_string, head.end(), start):
            continue
        offsets.append(start)
        head = anchors[i]
    return sorted(offsets)


def _looks_like_byline(lead: str) -> bool:
    """True when ``lead`` is a short author byline — mostly capitalized name
    tokens, initials, and connectors ("and"/"&"/"de"/…) rather than a title or
    prose. Starts with a capital and stays under ``_MAX_BYLINE_LEAD`` chars, so a
    title's lowercase-heavy word run is rejected."""
    lead = lead.strip()
    if not lead or len(lead) > _MAX_BYLINE_LEAD or not lead[:1].isupper():
        return False
    words = re.findall(r"[^\W\d_]+", lead)
    if not words:
        return False
    namey = sum(1 for w in words if w[:1].isupper() or w.lower() in _CONNECTOR)
    return namey / len(words) >= 0.8


_INITIALS_SEPARATOR = re.compile(r"[.\-\u2010\u2011]+")


def _is_initials_token(token: str) -> bool:
    """True for a given-name initial or a compound of initials before a family name.

    "K", "M.-A", "J.R" and "J-P" (trailing full stop already cut off or not):
    single capital letters joined by full stops and hyphens. An empty token
    (a stray full stop) counts too, as it did before compound initials were
    read. A word, a number or a page range does not.
    """
    parts = [part for part in _INITIALS_SEPARATOR.split(token.strip(".")) if part]
    return all(len(part) == 1 and part.isupper() for part in parts)


def _has_bareyear_author_syntax(byline: str) -> bool:
    """Require multi-word or initialed/punctuated author syntax for bare-year splits.

    Rejects single-word organization/publisher acronyms and conference venue
    tails ("IEEE", "SPECOM", "Springer") before "YEAR. <pages>".
    """
    if "," in byline or "&" in byline or _BYLINE_CONJUNCTION_RE.search(byline):
        return True
    if any(_is_initials_token(tok) for tok in byline.split()):
        return True
    return len(_BYLINE_WORDS_RE.findall(byline)) >= 2


def _bareyear_interior_onsets(ref_string: str) -> list[int]:
    """Char offsets (>0) where a new BARE-YEAR reference begins inside
    ``ref_string``.

    The arXiv/ACL/Springer style ("FirstName LastName, ... YEAR. Title.")
    carries neither a numbered marker nor a parenthesized date, so it slips past
    both other detectors and the geom segmenter merges the whole run into one
    record. The tell is the "<byline>. YEAR. <title>" shape: a standalone year
    (``_BARE_YEAR_ONSET``, 1900-2035) immediately preceded by a
    period-terminated author byline (``_looks_like_byline``) that itself starts
    at least ``_MIN_INTERIOR_OFFSET`` chars in. Precision guards: the byline must
    open a new reference — the preceding text must end at a full ". " boundary
    (not the whole string's start, and not on a lone author initial like
    "K. Toutanova. 2019."), must carry multi-word/initialed author syntax, the
    post-year text must open like a title rather than a page range or link
    boilerplate, and the byline span must read as names, not a title (which
    keeps a title's own embedded year from firing)."""
    offsets: list[int] = []
    for m in _BARE_YEAR_ONSET.finditer(ref_string):
        year = int(m.group(1))
        if not (1900 <= year <= 2035):
            continue
        # m.start() sits on the whitespace after the byline-terminating period.
        byline_end = m.start()
        term = ref_string.rfind(". ", max(0, byline_end - _MAX_BYLINE_LEAD - 4), byline_end)
        if term == -1:
            continue  # first reference — its byline opens the whole string
        byline_start = term + 2
        if byline_start < _MIN_INTERIOR_OFFSET:
            continue
        # A boundary on an author's initials ("... and K. Toutanova. 2019.",
        # "... and M.-A. Selosse. 2005.", "... J.R. Smith. 2019.") pauses
        # inside a single byline, not between references — the year is that
        # ref's own.
        prev_toks = ref_string[max(0, term - 32) : term].rsplit(None, 1)
        if prev_toks and _is_initials_token(prev_toks[-1]):
            continue
        byline = ref_string[byline_start:byline_end].strip(" .")
        if not _has_bareyear_author_syntax(byline) or not _looks_like_byline(byline):
            continue
        after_year = ref_string[m.end() : m.end() + 64].lstrip()
        if not _LETTER.search(after_year) or _NON_TITLE_AFTER_YEAR_RE.match(after_year):
            continue
        if byline_start not in offsets:
            offsets.append(byline_start)
    return sorted(offsets)


def find_interior_onsets(ref_string: str) -> list[int]:
    """Sorted unique char offsets (>0) where a new reference begins inside
    ``ref_string``. Empty when the string looks like a single reference."""
    # Numbered (Vancouver/Nature/IEEE) lists: the "N." markers are authoritative,
    # so use them exclusively — the author-date pass mis-fires on year-at-end
    # references (splitting at an interior journal/volume run).
    numbered = _numbered_interior_onsets(ref_string)
    if numbered:
        return numbered
    # Parenthesized author-date ("Author, A. (YEAR). ...") next; only when it
    # finds nothing do we try the bare-year ("Author. YEAR. ...") shape, so the
    # two never fight over the same string.
    parendate = _parendate_interior_onsets(ref_string)
    if parendate:
        return parendate
    return _bareyear_interior_onsets(ref_string)


def _onset_finder_for_bibliography(
    ref_strings: list[str],
) -> Callable[[str], list[int]]:
    """Choose one onset strategy for the whole bibliography.

    Printed numbering is authoritative when it appears on a strict majority
    of non-empty segments. An unnumbered continuation fragment is tolerated,
    but numbered single references never fall through to author-date rules.
    """
    nonempty = [segment for segment in ref_strings if segment.strip()]
    marked = sum(1 for segment in nonempty if _NUMBERED_ENTRY_START.match(segment))
    if nonempty and marked * 2 > len(nonempty):
        return _numbered_interior_onsets
    return find_interior_onsets


def split_merged_refs(ref_strings: list[str]) -> tuple[list[str], int]:
    """Split each string at its interior onsets. Returns (corrected, n_new).

    One-sided-safe: ``len(corrected) >= len(ref_strings)``. Best-effort: any error
    on a single string leaves that string unchanged (never raises). A split is
    accepted only when every resulting piece is non-empty after stripping; an
    all-non-empty check keeps the count strictly non-decreasing.

    :func:`kept_pieces` says which of the pieces stay in the list.
    """
    find_onsets = _onset_finder_for_bibliography(ref_strings)
    listed = _entries_by_marker(ref_strings)
    unnumbered = _unnumbered_entries(ref_strings)
    out: list[str] = []
    for idx, s in enumerate(ref_strings):
        try:
            offsets = find_onsets(s)
        except Exception:  # noqa: BLE001 — never fail extraction over a split
            offsets = []
        if not offsets:
            out.append(s)
            continue
        bounds = [0, *offsets, len(s)]
        pieces = [s[a:b].strip() for a, b in zip(bounds, bounds[1:], strict=False)]
        if all(pieces):
            out.extend(kept_pieces(pieces, listed, unnumbered, source_index=idx))
        else:
            out.append(s)
    return out, len(out) - len(ref_strings)


def kept_pieces(
    pieces: list[str],
    listed: dict[str, list[tuple[int, str]]],
    unnumbered: dict[str, list[tuple[int, str]]],
    *,
    source_index: int,
) -> list[str]:
    """The *pieces* of a split string that are references of the list.

    The first one always is. A split-off piece that repeats an entry segmented
    on its own elsewhere (same list marker, same opening words) is a copy the
    segmenter carried over from overlapping regions; it is cut off the entry it
    was glued to and not kept, so splitting never creates a duplicate reference.
    The article's own citation, which its label announces, is no reference of the
    list either.
    """
    kept = pieces[:1]
    for before, piece in pairwise(pieces):
        if _OWN_CITATION_NEXT_RE.search(before) and _is_one_work(piece):
            continue
        if not _repeats_listed_entry(piece, listed, unnumbered, source_index=source_index):
            kept.append(piece)
    return kept


def _is_one_work(piece: str) -> bool:
    """Whether *piece* prints a year once at most, and nothing after its DOI or link.

    An entry whose start was not recognised can stand behind a citation. It
    prints a year of its own, often the same one.
    """
    link = _BEFORE_LEAD_RE.search(piece)
    if link is not None:
        if link.end() < len(piece):
            return False
        piece = piece[: link.start()]
    return len(_YEAR_4D_RE.findall(piece)) <= 1


# A segment's list marker ("[12] " or "12. ") and how much text two segments
# must share: one that opens with the same marker as another and the same first
# 20-60 letters and digits is a copy of that entry, unless the two part at a
# number both of them print. Carried-over copies agree on their opening and then
# break off or turn to OCR junk; two entries of a restarted list that open alike
# ("[2] Centers for Disease Control … Report 2016;65" and "… 2021;70") part at
# their year, volume or pages and stay apart.
_MARKER_START = re.compile(r"\s*(?:\[(\d{1,3})\]|(\d{1,3})\.)\s")
_REPEAT_PREFIX_CHARS = 60
_REPEAT_MIN_CHARS = 20
_REPEAT_OCR_MIN_CHARS = 32
_REPEAT_UNNUMBERED_MIN_CHARS = 40
_REPEAT_UNNUMBERED_POST_YEAR_CHARS = 15
_REPEAT_UNNUMBERED_BUCKET_CHARS = 20
_YEAR_4D_RE = re.compile(r"(?<!\d)(?:1[6-9]|20)\d\d(?!\d)")


def _match_text(segment: str) -> str:
    return re.sub(r"\W+", "", segment).casefold()


_OCR_VOWELLESS_RE = re.compile(r"\b[b-df-hj-np-tv-xz]{3,}\b")
_OCR_SINGLE_LETTER_RE = re.compile(r"\b[b-hj-z]\b")
_OCR_MIXED_CASE_RE = re.compile(r"\b[a-z]{2,}[A-Z]{2,}[a-z]*\b")


def _entries_by_marker(ref_strings: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Comparison text of every segment that opens with a list marker, by marker number."""
    listed: dict[str, list[tuple[int, str]]] = {}
    for idx, segment in enumerate(ref_strings):
        m = _MARKER_START.match(segment)
        if m is not None:
            listed.setdefault(m.group(1) or m.group(2), []).append((idx, _match_text(segment)))
    return listed


def _unnumbered_entries(ref_strings: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Comparison text of standalone unnumbered segments bucketed by leading prefix."""
    buckets: dict[str, list[tuple[int, str]]] = {}
    for idx, segment in enumerate(ref_strings):
        if _MARKER_START.match(segment) is None:
            text = _match_text(segment)
            if len(text) >= _REPEAT_UNNUMBERED_MIN_CHARS:
                buckets.setdefault(text[:_REPEAT_UNNUMBERED_BUCKET_CHARS], []).append((idx, text))
    return buckets


def _part_at_a_number(a: str, b: str) -> bool:
    """Whether *a* and *b* first differ where both have a digit."""
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    return i is not None and a[i].isdigit() and b[i].isdigit()


def _common_prefix_len(a: str, b: str) -> int:
    """Length of the shared prefix of *a* and *b*."""
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


def _raw_tail_from_norm_prefix(piece: str, norm_len: int) -> str:
    """Slice ``piece`` after ``norm_len`` normalized characters."""
    seen = 0
    for pos, ch in enumerate(piece):
        if ch.isalnum() or ch == "_":
            seen += len(ch.casefold())
            if seen >= norm_len:
                return piece[pos + 1 :]
    return ""


def _is_ocr_noise_tail(piece: str, lcp: int) -> bool:
    """True when the unshared tail of ``piece`` looks like OCR gibberish, not real pub details."""
    tail = _raw_tail_from_norm_prefix(piece, lcp)
    if not tail:
        return False
    low = tail.lower()
    if any(ch.isdigit() for ch in tail) or "doi" in low or "http" in low:
        return False
    return bool(
        _OCR_VOWELLESS_RE.search(tail)
        or len(_OCR_SINGLE_LETTER_RE.findall(tail)) >= 2
        or _OCR_MIXED_CASE_RE.search(tail)
    )


def _repeats_listed_entry(
    piece: str,
    listed: dict[str, list[tuple[int, str]]] | dict[str, list[str]],
    unnumbered: dict[str, list[tuple[int, str]]] | dict[str, list[str]] | None = None,
    *,
    source_index: int | None = None,
) -> bool:
    """Whether ``piece`` repeats an entry that already starts its own segment.

    Handles both marker-opened entries (allowing a shorter >=32-char prefix
    when ``piece`` lacks a year and turns to OCR noise before 60 chars) and
    unnumbered author-date entries that match another segment cleanly across
    title/tail (or high-prefix + OCR-garbled tail), never comparing a piece
    against its own originating segment.
    """
    m = _MARKER_START.match(piece)
    text = _match_text(piece)
    if m is not None:
        has_year = _YEAR_4D_RE.search(piece) is not None
        for entry in listed.get(m.group(1) or m.group(2), ()):
            other_idx, other = entry if isinstance(entry, tuple) else (None, entry)
            if source_index is not None and other_idx == source_index:
                continue
            n = min(len(text), len(other), _REPEAT_PREFIX_CHARS)
            if (
                n >= _REPEAT_MIN_CHARS
                and text[:n] == other[:n]
                and not _part_at_a_number(text, other)
            ):
                return True
            if (
                not has_year
                and len(text) < len(other)
                and min(len(text), len(other)) >= _REPEAT_OCR_MIN_CHARS
                and text[:_REPEAT_OCR_MIN_CHARS] == other[:_REPEAT_OCR_MIN_CHARS]
                and not _part_at_a_number(text, other)
            ):
                return True
        return False
    if not unnumbered:
        return False
    ym = _YEAR_4D_RE.search(piece)
    if ym is None:
        return False
    prefix_to_year = _match_text(piece[: ym.end()])
    min_match = max(
        _REPEAT_UNNUMBERED_MIN_CHARS,
        len(prefix_to_year) + _REPEAT_UNNUMBERED_POST_YEAR_CHARS,
    )
    if len(text) < min_match:
        return False
    for entry in unnumbered.get(text[:_REPEAT_UNNUMBERED_BUCKET_CHARS], ()):
        other_idx, other = entry if isinstance(entry, tuple) else (None, entry)
        if source_index is not None and other_idx == source_index:
            continue
        if len(text) > len(other) or _part_at_a_number(text, other):
            continue
        lcp = _common_prefix_len(text, other)
        if lcp < min_match:
            continue
        if lcp == len(text) or (lcp * 4 >= len(text) * 3 and _is_ocr_noise_tail(piece, lcp)):
            return True
    return False

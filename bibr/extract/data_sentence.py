"""Where a paper says in its running text where its data are.

A journal prints a data availability statement under a heading or a label of its own.
A manuscript often has only a sentence for it, in the methods, the author note or the
abstract: "All data and analysis code are available at https://osf.io/...". The
statement tagger and the rules of :mod:`bibr.extract.integrity_statements` look for
statements that are set apart from the text and pass over many of these sentences.
:func:`add_data_sentence` reads them after both, and only where the statement is
still missing.

A sentence counts when it offers data, code or materials (its subject, "can be found",
"have been deposited") and names the place: an address, a repository or a request to
the authors. What the next sentence holds back ("The raw data cannot be shared.") is
taken with it, but is no statement alone: such sentences are often about the data of
others. English only.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from bibr.paper_contents import CanonicalSection

if TYPE_CHECKING:
    from bibr.extract.integrity_statements import (
        IntegrityStatementCandidate,
        IntegrityStatementResolution,
    )
    from bibr.paper_contents import PaperContents, PaperSection, PaperSentence

FIELD = "data_availability"
METHOD = "data_sentence"

# "Data collection" and "the data analysis" are something the authors did, no data.
_ACTIVITY = (
    r"(?:acquisition|analys[ei]s|analytic(?:al)?|availability|cleaning|coding|collect(?:ion|ing)|"
    r"entry|exclusions?|extraction|handling|management|(?:pre-?)?processing|protection|quality|"
    r"reduction|security|sharing|structure|transfer|use|visuali[sz]ation)\b"
)
_THING = re.compile(
    r"(?<![\w-])(?<!supplementary )(?<!supplemental )(?<!supporting )"
    rf"(?:(?P<data>data(?![ -]{_ACTIVITY})|data ?sets?)|"
    r"codebooks?|codes?|(?<!additional )materials?|scripts?|stimul(?:i|us)|syntax)(?!\w)",
    re.IGNORECASE,
)
# "are openly available", "can be found", "have been made publicly available". "The data were
# obtained from ..." says where the authors had them from, so the past tense counts only
# with a verb of giving; "data are provided as means" gives nothing away.
_MANNER = r"(?:(?:\w+ly|also|all|be|both|made|now|online|open|then)\s+)"
_OFFERED = re.compile(
    rf"\b(?:(?:are|can|could|is|may|will|would)\s+{_MANNER}{{0,4}}"
    r"(?:accessed|accessible|archived|available|deposited|downloaded|found|hosted|obtained|"
    r"posted|provided(?! as\b)|published|requested|retrieved|shared|uploaded|viewed)|"
    rf"(?:has been|have been|was|were)\s+{_MANNER}{{0,3}}"
    r"(?:accessible|archived|available|deposited|posted|shared|uploaded))\b",
    re.IGNORECASE,
)
_ADDRESS = r"https?://|\bwww\.|\bdoi\.org/|\b10\.\d{4,}/|\bosf\.io\b"
_PLACE = re.compile(
    rf"{_ADDRESS}|"
    r"\b(?:bitbucket|code ?ocean|data archive|dataverse|dryad|figshare|git ?hub|git ?lab|"
    r"hugging ?face|icpsr|mendeley data|open ?neuro|open science framework|osf|psych ?archives|"
    r"repositor(?:ies|y)|researchbox|zenodo)\b|"
    r"\b(?:by|on|upon) (?:\w+ ){0,2}requests?\b|"
    r"\b(?:contacting|from) (?:the )?(?:\w+ ){0,2}authors?\b",
    re.IGNORECASE,
)
# How far from its verb a sentence may name the thing and the place.
_REACH = 400
# A list and its address without a verb: "Data and code: https://osf.io/...".
_LISTED = re.compile(
    rf"[^.;:()]{{0,40}}?(?::|\s[-\u2013\u2014]|\savailable (?:at|from|on|via))"
    rf"\s*(?:{_ADDRESS})",
    re.IGNORECASE,
)
_LIST_START = re.compile(r"[.;:(]\s*")
# "On our project page (https://osf.io/...), the data are available."
_OPENING = re.compile(r"\A\W*(?:at|from|in|on|through|under|via)\b[^,;]*,\s+", re.IGNORECASE)
# Where the part of a sentence starts that a verb belongs to.
_CLAUSE_START = re.compile(
    rf"{_OPENING.pattern}|[;:(]\s*|(?:,\s+and|\bas well as|\bbut)\s+", re.IGNORECASE
)
_FINITE_VERB = re.compile(r"\b(?:are|can|had|has|have|is|was|were|will)\b", re.IGNORECASE)
_RELATIVE = re.compile(r"[\s,]+(?:that|which)\s*$", re.IGNORECASE)
_SAME_SUBJECT = re.compile(r"\s*(?:(?:it|they)\s*)?", re.IGNORECASE)
_IN_BRACKETS = re.compile(r"\([^()]*\)")
_AMOUNT = re.compile(r"\b(?:all|lists?|sets?|versions?) of\b", re.IGNORECASE)
# Words in front of the thing that make it no subject ("the preregistration of the data",
# "the questionnaire used to collect data") or something of others ("several datasets").
_NOT_THE_SUBJECT = re.compile(
    r"\b(?:about|are|at|been|between|by|concerning|containing|describing|for|from|had|has|have|in|"
    r"into|is|of|on|over|per|regarding|than|that|to|under|us(?:ed|ing)|was|we|were|which|who|with|"
    r"existing|few|many|multiple|numerous|other|several|similar|some|such|various)\b",
    re.IGNORECASE,
)
# "The raw data cannot be made public." The past tense is about the study: "Ages were not
# available for all of them."
_HELD_BACK = re.compile(
    r"\b(?:are|can|could|is|may|will|would)\s*not\s+(?:(?:\w+ly|be|made|yet)\s+){0,4}"
    r"(?:accessible|available|deposited|disclosed|distributed|posted|provided|public|published|"
    r"released|shared)\b",
    re.IGNORECASE,
)
# "We do not share the raw data", "It is not feasible to make the code public."
_NOT_GIVEN = re.compile(
    r"\b(?:(?:authors|we)\b.{0,100}?\b(?:can|could|do|may|will|would)\s*not|"
    r"not (?:able|allowed|feasible|permitted|possible) to|unable to)\s+(?:\w+ ){0,3}"
    r"(?:deposit|disclose|distribute|post|publish|release|share|"
    r"make(?=.{0,80}\b(?:accessible|available|public)))\b",
    re.IGNORECASE,
)
# Between two sentences of one row; not behind "Dr." or "no.".
SENTENCE_BREAK = re.compile(r"(?<=\S{3}[.!?])\s+(?=[A-Z])")
_ANY_ADDRESS = re.compile(_ADDRESS, re.IGNORECASE)
_OPENS_WITH_ADDRESS = re.compile(rf"\W*(?:{_ADDRESS})", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"'\u2019\u201d)\]]*$")


class Offer(NamedTuple):
    """What a sentence offers. The greater of two says more about the data."""

    names_data: bool
    has_verb: bool


def _is_subject(before: str) -> bool:
    """Whether the thing behind these words is what the sentence is about."""
    return not _NOT_THE_SUBJECT.search(_AMOUNT.sub(" ", before))


def _without_brackets(text: str) -> str:
    """The text with blanks for what stands in brackets."""
    return _IN_BRACKETS.sub(lambda match: " " * len(match[0]), text)


def _things_before(text: str, end: int) -> list[re.Match[str]]:
    """The data, code or materials that are the subject of the verb at ``end``."""
    head = _without_brackets(text[max(0, end - _REACH) : end])
    things = list(_THING.finditer(head))
    if relative := _RELATIVE.search(head):
        # "... in Python code, which will be made available"
        return [thing for thing in things if thing.end() == relative.start()]
    clauses = [0, *(match.end() for match in _CLAUSE_START.finditer(head))]
    until = len(head)
    if len(clauses) > 1 and _SAME_SUBJECT.fullmatch(head, clauses[-1]):
        # "The data are not public, but (they) are available on request"
        until = clauses.pop()
    subject: list[re.Match[str]] = []
    for clause in reversed(clauses):
        # "The data are easy to record, and the methods are available": another subject.
        if clause != clauses[-1] and _FINITE_VERB.search(head, clause, until):
            break
        named = [thing for thing in things if clause <= thing.start() < until]
        if named and not _is_subject(head[clause : named[0].start()]):
            break
        subject += named
        until = clause
    return subject


def _list_before(text: str, end: int) -> list[re.Match[str]]:
    """The data, code or materials of the list that ends at ``end``."""
    window = max(0, end - _REACH)
    starts = [window, *(match.end() for match in _LIST_START.finditer(text, window, end))]
    things = list(_THING.finditer(text, starts[-1], end))
    return things if things and _is_subject(text[starts[-1] : things[0].start()]) else []


def offer_in(text: str) -> Offer | None:
    """What a sentence offers when it says where data, code or materials are."""
    opening = _OPENING.match(text)
    place_first = opening is not None and _PLACE.search(opening[0]) is not None
    for verb in _OFFERED.finditer(text):
        place = place_first or _PLACE.search(text, verb.end(), verb.end() + _REACH)
        if place and (things := _things_before(text, verb.start())):
            return Offer(any(thing["data"] for thing in things), True)
    for thing in _THING.finditer(text):
        if _LISTED.match(text, thing.end()) and (things := _list_before(text, thing.end())):
            return Offer(any(thing["data"] for thing in things), False)
    return None


def _holds_back(sentence: str) -> bool:
    """Whether a sentence says that data, code or materials are not given away."""
    if _HELD_BACK.search(sentence):
        return _THING.search(sentence) is not None
    not_given = _NOT_GIVEN.search(sentence)
    return not_given is not None and _THING.search(sentence, not_given.end()) is not None


def _offers_in(row: str) -> list[tuple[str, Offer | None]]:
    """The sentences of a row, each with what it offers.

    A row is one sentence as a rule. A footnote or a caption can be more of them in one row.
    """
    return [(sentence, offer_in(sentence)) for sentence in SENTENCE_BREAK.split(row)]


def told_in(row: str) -> str:
    """The sentences of a row that say where the data are."""
    sentences = _offers_in(row)
    offering = [i for i, (_, offer) in enumerate(sentences) if offer]
    if not offering:
        # Only the address, a sentence with its address in the next row, or one that holds
        # something back.
        return row
    first, last = offering[0], offering[-1]
    if first and _holds_back(sentences[first - 1][0]):
        first -= 1
    if last + 1 < len(sentences) and _holds_back(sentences[last + 1][0]):
        last += 1
    return " ".join(sentence for sentence, _ in sentences[first : last + 1])


def candidate_from(
    field: str, method: str, told: list[PaperSentence], section: PaperSection | None
) -> IntegrityStatementCandidate:
    """The statement that these rows of one section make."""
    from bibr.extract.integrity_statements import IntegrityStatementCandidate

    return IntegrityStatementCandidate(
        field=field,
        method=method,
        heading=section.header if section is not None else None,
        section_ids=(told[0].section_id,),
        text_ids=tuple(row.text_id for row in told),
        paragraph_ids=tuple(dict.fromkeys(row.paragraph_id for row in told)),
        pages=tuple(dict.fromkeys(r.page_number for r in told if r.page_number is not None)),
        classification_source=section.classification_source if section is not None else None,
        classification_score=section.classification_score if section is not None else None,
        reason_flags=("lexical_anchor",),
        accepted=True,
    )


def add_data_sentence(
    contents: PaperContents, resolution: IntegrityStatementResolution
) -> IntegrityStatementResolution:
    """The resolution with the sentence that says where the data are, if nothing else does.

    Of several sentences the first that names data is taken, else the first about code
    or materials, together with such sentences right before and behind it and with one that
    says what is held back. A list without a verb ("Data: https://...") comes after a
    sentence of the same kind.
    """
    from bibr.extract.integrity_statements import render_integrity_statement
    from bibr.statement_tagger.pipeline import merge_field_candidates

    if render_integrity_statement(contents, resolution, FIELD):
        return resolution
    sections = {section.section_id: section for section in contents.sections}
    references = {
        section.section_id
        for section in contents.sections
        if section.section_type == CanonicalSection.REFERENCES
    }
    rows = [
        row
        for row in contents.sentences
        if not row.is_display_formula and row.section_id not in references
    ]
    texts = [" ".join(row.text.split()) for row in rows]

    def goes_on(i: int) -> bool:
        """Whether the address of row ``i`` stands in the row behind it."""
        return (
            i + 1 < len(rows)
            and rows[i + 1].section_id == rows[i].section_id
            and not _SENTENCE_END.search(texts[i])
            and not _ANY_ADDRESS.search(texts[i])
            and bool(_OPENS_WITH_ADDRESS.match(texts[i + 1]))
        )

    offers: dict[int, Offer] = {}
    for i, text in enumerate(texts):
        row = f"{text} {texts[i + 1]}" if goes_on(i) else text
        if found := [offer for _, offer in _offers_in(row) if offer]:
            offers[i] = max(found)
    if not offers:
        return resolution
    chosen = max(offers, key=lambda i: offers[i])

    def beside(i: int) -> bool:
        return i in offers and rows[i].section_id == rows[chosen].section_id

    def holds_back(i: int) -> bool:
        return (
            0 <= i < len(rows)
            and rows[i].section_id == rows[chosen].section_id
            and not SENTENCE_BREAK.search(texts[i])
            and _holds_back(texts[i])
        )

    first = last = chosen
    while beside(first - 1):
        first -= 1
    while beside(last + 1):
        last += 1
    if goes_on(last):
        last += 1
    if holds_back(first - 1):
        first -= 1
    if holds_back(last + 1):
        last += 1
    section = sections.get(rows[chosen].section_id)
    candidate = candidate_from(FIELD, METHOD, rows[first : last + 1], section)
    return merge_field_candidates(resolution, [(FIELD, candidate)])


def render_data_sentence(texts: list[str]) -> str:
    """The statement from its rows' final texts."""
    return " ".join(told_in(" ".join(text.split())) for text in texts)

"""Statements on ethics, funding and interests that a paper makes in a plain sentence.

A journal prints these statements under a heading or a label of their own. A manuscript
often has only a sentence for them: "The study was approved by the ethics committee of
..." in the methods, "We received funding from ..." in the author note. The statement
tagger and the rules of :mod:`bibr.extract.integrity_statements` look for statements that
are set apart from the text and pass over some of these sentences.
:func:`add_plain_statements` reads them after both, and only for a statement that is still
missing.

* **Ethics:** an approval or an exemption by a board, else the rules that the study
  followed, else a consent that was given.
* **Funding:** who paid for the study, or that nobody did. "Funding: None." counts, too.
* **Interests:** that the authors have none. Interests that they do have fill more than a
  sentence, so they are left to the rules and the tagger.

English only.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from bibr.extract.data_sentence import SENTENCE_BREAK, candidate_from
from bibr.paper_contents import CanonicalSection

if TYPE_CHECKING:
    from bibr.extract.integrity_statements import IntegrityStatementResolution
    from bibr.paper_contents import PaperContents

METHOD = "plain_sentence"

# How far apart two parts of a sentence may stand.
_REACH = 240

# --- Ethics ---------------------------------------------------------------------------

_ETHIC = r"(?:bio)?ethic(?:s|al)?"
_HUMANS = r"human\s+(?:participants?|research|studies|subjects?)"
_STUDY = (
    r"(?:activit(?:y|ies)|data|experiments?|investigations?|procedures?|projects?|protocols?|"
    r"research|stud(?:y|ies)|surveys?|testing|trials?|work)"
)
_BOARD = re.compile(
    r"\b(?:HREC|IACUC|IRB\w*|REC)\b|"
    r"(?i:\breview\s+boards?\b|"
    rf"\b{_ETHIC}\s+(?:\w+\s+){{0,3}}"
    r"(?:authority|boards?|commissions?|committees?|councils?|offices?|panels?|review)\b|"
    rf"\b(?:board|commission|committee)s?\s+(?:for|of|on)\s+(?:\w+\s+){{0,5}}(?:ethics|{_HUMANS})\b|"
    r"\banimal\s+(?:\w+\s+){0,4}(?:commission|committee)\b|"
    rf"\b{_HUMANS}\s+(?:\w+\s+){{0,2}}(?:board|committees?|office|protections?|review)\b)"
)
_APPROVED = re.compile(
    r"\b(?:approv(?:al|ed(?!\s+of\b)|ing)|cleared|clearance|exempt(?:ed|ion)?|granted|permission|"
    # "The board confirmed that the law on human research does not apply to the study."
    r"reviewed|waived|(?:concluded|confirmed|declared|deemed|determined|judged)\b[^.;]{0,120}?\bnot)\b",
    re.IGNORECASE,
)
_APPROVAL = (
    rf"(?:{_ETHIC}|IRB|{_HUMANS})\s+(?:\w+\s+){{0,2}}"
    r"(?:approval|clearance|exemption|permission|permits?|review|waiver)"
)
# An approval that names no board.
_APPROVAL_TOLD = re.compile(
    # "after obtaining ethical approval"
    r"\b(?:after|gained|got|granted|had|has|have|obtained|obtaining|received|under|with)\s+"
    rf"(?:\w+\s+){{0,3}}{_APPROVAL}\b|"
    # "Ethical review was not required."
    rf"\b{_APPROVAL}\b[^.;]{{0,80}}?\b(?:was|were|been)\s+(?:not\s+)?(?:\w+\s+)?"
    r"(?:acquired|given|granted|issued|necessary|needed|obtained|provided|received|required|"
    r"secured|sought|waived)\b|"
    rf"\b(?:did|do|does)\s+not\s+(?:need|require)\s+(?:\w+\s+){{0,3}}{_APPROVAL}\b|"
    # "exempt from the evaluation of its ethics"
    r"\b(?:approved|cleared|exempt(?:ed|ion)?|reviewed)\s+(?:\w+\s+){0,3}(?:by|from)\b[^.;]{0,80}?"
    r"\bethic(?:s|al)\b|"
    r"\bapproved\s+(?:the\s+)?ethics\b|"
    # "The study was approved by the University of ...", but not by its authors
    rf"\b{_STUDY}\s+(?:was|were|been)\s+(?:\w+\s+){{0,3}}approved\s+by\b"
    r"(?!\s+(?:\w+\s+){0,2}(?:authors?|coders?|reviewers?)\b)|"
    r"\b(?:was|were)\s+(?:carried\s+out|conducted|performed)\s+after\s+(?:\w+\s+){0,3}approval\b",
    re.IGNORECASE,
)
_RULES = re.compile(
    r"\bhelsinki\b|\bhuman\s+studies\s+committees\b|"
    rf"\b{_ETHIC}\s+(?:\w+\s+){{0,3}}"
    r"(?:codes?|guidelines?|principles?|procedures?|regulations?|requirements?|standards?)\b|"
    rf"\b(?:codes?|rules?)\s+of\s+(?:\w+\s+){{0,3}}{_ETHIC}\b",
    re.IGNORECASE,
)
_FOLLOWED = re.compile(
    rf"\b(?:{_STUDY}|authors?|participants|we)\b[^.;]{{0,120}}?\b(?:"
    r"(?:adhere[ds]|complie[ds]|conform(?:ed|s)|follow(?:ed|s))\b|"
    r"(?:are|is|was|were)\s+in\s+(?:accordance|compliance|line)\s+with\b|"
    r"(?:was|were)\s+(?:\w+\s+){0,3}?"
    r"(?:carried\s+out|collected|conducted|designed|done|implemented|performed|re-?used|run|"
    r"treated|undertaken)\b[^.;]{0,80}?"
    r"\b(?:accord(?:ance)?|according|agreement|compliance|conformity|following|line|under)\b)",
    re.IGNORECASE,
)
# "Ethics statement: Not applicable."
_NO_ETHICS = re.compile(
    rf"\W*{_ETHIC}(?:\s+\w+){{0,4}}\s*[:.\u2013\u2014-]\s*(?:n/?a|none|not\s+applicable)\b",
    re.IGNORECASE,
)
_PEOPLE = (
    r"(?:adults|all|both|caregivers|children|families|guardians?|individuals|mothers|parents?|"
    r"participants?|patients?|respondents|speakers|students|subjects|they|volunteers|workers)"
)
_KIND_OF_CONSENT = (
    r"(?:a|an|and|digital|electronic|full|informed|online|oral|or|parental|prior|signed|the|"
    r"their|verbal|voluntary|written)"
)
# "After giving informed consent, participants ..." tells it only in passing.
_CONSENT_TOLD = re.compile(
    rf"\b{_PEOPLE}\b[^.;:]{{0,60}}?\b(?:completed|declared|filled\s+(?:in|out)|gave|given|"
    r"granted|indicated|provided|signed)\s+"
    rf"(?:{_KIND_OF_CONSENT}[\s,/-]+){{0,8}}(?:assent|consent)\b|"
    r"\b(?:assent|consent)\b[^.;]{0,60}?\b(?:was|were|been)\s+(?:\w+\s+){0,2}"
    r"(?:acquired|collected|given|obtained|provided|received|secured|sought|waived)\b",
    re.IGNORECASE,
)
# "All authors gave their consent to the submission."
_OTHER_CONSENT = re.compile(r"\b(?:acknowledged|authors?|submission)\b", re.IGNORECASE)


def _near(first: re.Match[str], second: re.Match[str]) -> bool:
    return max(first.start(), second.start()) - min(first.end(), second.end()) <= _REACH


def _ethics_rank(text: str) -> int:
    """3 for an approval or an exemption, 2 for rules followed, 1 for a consent."""
    boards = list(_BOARD.finditer(text))
    if boards and any(_near(board, done) for done in _APPROVED.finditer(text) for board in boards):
        return 3
    if _APPROVAL_TOLD.search(text):
        return 3
    if _NO_ETHICS.match(text):
        return 2
    rules = list(_RULES.finditer(text))
    if rules and any(
        done.end() <= rule.start() and _near(done, rule)
        for done in _FOLLOWED.finditer(text)
        for rule in rules
    ):
        return 2
    return int(bool(_CONSENT_TOLD.search(text)) and not _OTHER_CONSENT.search(text))


# --- Funding --------------------------------------------------------------------------

_MONEY = (
    r"(?:awards?|bursar(?:ies|y)|fellowships?|financial\s+(?:aid|assistance|support)|financing|"
    r"funding|funds?|grants?|scholarships?|sponsorship|stipends?)"
)
_THIS_STUDY = (
    r"(?:(?:current|our|present|the|this)\s+(?:\w+\s+){0,3}?"
    r"(?:analys[ei]s|articles?|collaboration|experiments?|manuscript|papers?|preprint|projects?|"
    r"publication|reports?|research|review|stud(?:ies|y)|trials?|work|writing)|"
    r"(?:data|sample)\s+collection)"
)
# "The authors", "We", "Kim Doe", "K. L. D." and "KLD" at the start of a sentence. A person
# whose life is told is "he" or "she".
_AUTHOR = (
    r"^\W*(?i:(?:acknowledge?ments?|author\s+notes?|finally|funding)\W+)?"
    r"(?:(?i:(?:the|all)\s+(?:\w+\s+)?)?(?i:authors?)\b|(?:I|We|we)\b|(?:[A-Z]\.[\s-]?){1,4}|[A-Z]{2,4}\b|"
    r"[A-Z][\w'\u2019.-]+\s+(?:[A-Z][\w'\u2019.-]*\s+){1,3})"
)
_PAID_FOR = (
    r"(?:co-?)?(?:financed|funded|sponsored|supported)(?:\s+(?:in\s+(?:full|part)|\w+ly))?,?\s+"
    r"(?:by|from|through|under|via|with|within)\b"
)
_WAS = r"\b(?:is|are|was|were|been)\s+(?:\w+\s+){0,4}?"
_STUDY_PAID = re.compile(
    rf"\b(?i:{_THIS_STUDY})\b[^.;]{{0,80}}?(?i:{_WAS}(?:{_PAID_FOR}|made\s+possible\s+(?:by|through)\b))|"
    rf"^\W*(?i:{_PAID_FOR})|"
    rf"\b(?i:{_THIS_STUDY})\s+(?:\w+\s+){{0,3}}?(?i:received)\s+(?:\w+\s+){{0,3}}?"
    rf"(?i:{_MONEY}|support)\s+(?i:from)\b|"
    rf"\b(?i:{_MONEY}|support)\s+(?:\w+\s+){{0,6}}?(?:for|of|to)\s+(?i:conduct\s+)?(?i:{_THIS_STUDY})\b"
    rf"[^.;]{{0,60}}?(?i:{_WAS}(?:given|granted|provided|received|obtained)\s+(?:by|from|through)\b)"
)
_AUTHOR_PAID = re.compile(
    rf"{_AUTHOR}[^;]{{0,120}}?(?i:{_WAS}{_PAID_FOR}|"
    r"\b(?:acknowledges?|appreciates?|awarded|grateful|obtained|received?|receives|thanks?)\b)"
)
# An award alone can be a prize.
_MONEY_WORD = re.compile(rf"\b(?!awards?\b)(?:{_MONEY}|funded|sponsoring)\b", re.IGNORECASE)
_SUPPORT_WORD = re.compile(r"\bsupport(?:ed|ing)?\b", re.IGNORECASE)
_GRANT_NUMBER = (
    r"\b[A-Z]{1,8}[-/ ]?\d{3,}|\b\d{2,}[-/.]\d{2,}|#\s?\d{2,}|\b\d{5,}\b|\b[A-Z]\d{2}[A-Z]{2}\d+"
)
_PAYER = re.compile(
    rf"{_GRANT_NUMBER}|"
    r"\b(?:Academy|Agency|Agence|Bundesministerium|Commission|Consejo|Conselho|Coordena\w+|"
    r"Council|Endowment|Fellowship|Fondation|Fondo|Fonds|Forschungsgemeinschaft|Foundation|"
    r"Fulbright|Fund|Funda\w+|Government|Horizon|Institutes?\s+(?:for|of)|Minist\w+|"
    r"Stiftung|Trust|"
    r"AHRC|ANR|ARC|BBSRC|CAPES|CIHR|CNPq|DFG|EPSRC|ERC|ESRC|FAPESP|FCT|FWF|FWO|JSPS|KAKENHI|MRC|"
    r"NHMRC|NICHD|NIDA|NIH|NIMH|NSERC|NSF|NSFC|NWO|SNF|SNSF|SSHRC|UKRI)\b"
)
_ORGANISATION = re.compile(
    r"\b(?:Association|Center|Centre|College|Department|Faculty|Initiative|Institut\w*|"
    r"Organi[sz]ation|Program(?:me)?|School|Society|Union|Universi\w+)\b"
)
# Payments that are an author's interests, not the study's funding.
_INTERESTS_TOLD = re.compile(
    r"\b(?:advisory|conflicts?|competing|consult\w*|employe[de]s?|equity|fees?|honorari\w*|"
    r"outside|patents?|royalt\w*|shares|speakers?|stocks?)\b",
    re.IGNORECASE,
)
_NO_MONEY = (
    r"no\s+(?:(?:additional|and|commercial|conflicts?|direct|external|extramural|financial|"
    r"interests?|of|or|special|specific|third[- ]party)[\s,]+){0,6}"
    rf"{_MONEY}\b"
)
_NOBODY_PAID = re.compile(
    rf"\b(?:{_THIS_STUDY}|authors?|I|paper|we)\b[^.;]{{0,80}}?\b(?:"
    rf"(?:had|has|have|receives?|received)\s+{_NO_MONEY}|"
    rf"not\s+(?:\w+\s+)?receive[d]?\s+(?:any\s+)?(?:\w+\s+){{0,3}}{_MONEY}\b|"
    r"(?:is|was|were)\s+(?:neither|not)\s+(?:\w+\s+)?(?:funded|supported\s+by\s+any)\b|"
    r"(?:is|was|were)\s+(?:self-?funded|unfunded)\b|"
    rf"without\s+(?:any\s+)?(?:\w+\s+){{0,2}}{_MONEY}\b)|"
    rf"\b{_NO_MONEY}[^.;]{{0,40}}?\b(?:is|was|were|been)\s+(?:\w+\s+)?"
    r"(?:available|declared|obtained|provided|received|used)\b|"
    rf"^\W*there\s+(?:is|was|were)\s+{_NO_MONEY}",
    re.IGNORECASE,
)
_FUNDING_LABEL = re.compile(
    r"\W*(?:funding(?:\s+(?:information|sources?|statements?))?|"
    r"financial\s+support(?:\s+and\s+sponsorship)?|"
    r"sources?\s+of\s+(?:financial\s+)?(?:funding|support)|sponsorships?)\b(?P<colon>\s*[:.\u2013\u2014-])?\s*",
    re.IGNORECASE,
)
_NONE = re.compile(r"(?:n/?a|nil|no|none|not\s+applicable|nothing)\b", re.IGNORECASE)


def _funding_rank(text: str, *, running: bool = False) -> int:
    """2 for who paid for the study, 1 for nobody.

    In running text (``running``) only the study can be paid for: "This work was supported
    by ...", not "We received ...".
    """
    if label := _FUNDING_LABEL.match(text):
        if _NONE.match(text, label.end()):
            return 1
        named = label["colon"] or label[0].rstrip().lower().endswith("information")
        if named and _PAYER.search(text, label.end()):
            return 2
    if _NOBODY_PAID.search(text):
        return 1
    if _INTERESTS_TOLD.search(text):
        return 0
    if (paid := _STUDY_PAID.search(text)) and (
        _PAYER.search(text, paid.end()) or _ORGANISATION.search(text, paid.end())
    ):
        return 2
    if running or not (told := _AUTHOR_PAID.search(text)):
        return 0
    payer = _PAYER.search(text, told.end())
    if payer and (_MONEY_WORD.search(text) or _SUPPORT_WORD.search(text)):
        return 2
    return 2 if _MONEY_WORD.search(text) and _ORGANISATION.search(text, told.end()) else 0


# --- Interests ------------------------------------------------------------------------

_INTEREST = (
    r"(?:conflicts?\s+of\s+interests?|(?:competing|conflicting)\s+(?:\w+\s+){0,3}interests?)"
)
_WE = r"(?<!other )(?<!remaining )(?:authors?|I|we)"
_NO_INTERESTS = re.compile(
    rf"\b{_WE}\b[^.;]{{0,80}}?\bno\s+(?:[\w/-]+,?\s+){{0,8}}?{_INTEREST}\b|"
    rf"\b{_WE}\b[^.;]{{0,60}}?\b(?:nothing\s+to\s+(?:declare|disclose)|"
    r"no\s+(?:[\w/-]+\s+){0,6}(?:conflicts|interests)\s+to\s+(?:declare|disclose|report)|"
    r"(?:declares?|discloses?|reports?)\s+no\s+(?:\w+\s+){0,2}conflicts)\b|"
    rf"^\W*(?:there\s+(?:are|is|were)\s+)?no\s+(?:[\w/-]+,?\s+){{0,6}}?{_INTEREST}\b",
    re.IGNORECASE,
)


def _interests_rank(text: str) -> int:
    """1 for a sentence that says the authors have no interests to declare."""
    return int(bool(_NO_INTERESTS.search(text)))


# --- The three together ---------------------------------------------------------------

_RUNNING_TEXT = frozenset(
    {
        CanonicalSection.INTRODUCTION,
        CanonicalSection.METHODS,
        CanonicalSection.RESULTS,
        CanonicalSection.DISCUSSION,
    }
)
# These sections also tell of others' work: "Previous studies were approved by the ethics
# committee." The paper's own approval can stand in them, too, so only such a sentence is
# passed over. The type of a section is a model's guess.
_TELLS_OF_OTHERS = frozenset(
    {
        CanonicalSection.INTRODUCTION,
        CanonicalSection.RESULTS,
        CanonicalSection.DISCUSSION,
    }
)
_OTHERS_STUDY = re.compile(
    r"\b(?:cited|earlier|existing|other|past|previous|prior|reviewed|several|some|such|those)\s+"
    r"(?:\w+\s+){0,2}?(?:articles?|experiments?|papers?|research|stud(?:ies|y)|surveys?|"
    r"trials?|work)\b|\bet\s+al\b",
    re.IGNORECASE,
)


def _rank_in(field: str, text: str, section_type: CanonicalSection | None) -> int:
    running = section_type in _RUNNING_TEXT
    if field == "ethics_statement":
        if section_type in _TELLS_OF_OTHERS and _OTHERS_STUDY.search(text):
            return 0
        return _ethics_rank(text)
    if field == "funding_statement":
        return _funding_rank(text, running=running)
    return 0 if running else _interests_rank(text)


FIELDS = ("funding_statement", "coi_statement", "ethics_statement")
# A quick look before the patterns above.
_WORD = {
    "funding_statement": re.compile(
        r"award|bursar|fellowship|financ|fund|grant|scholarship|sponsor|stipend|support",
        re.IGNORECASE,
    ),
    "coi_statement": re.compile(r"conflict|interest|nothing", re.IGNORECASE),
    "ethics_statement": re.compile(
        r"approv|assent|consent|ethic|helsinki|human|review board|\bHREC\b|\bIACUC\b|\bIRB|\bREC\b",
        re.IGNORECASE,
    ),
}
# An entry of the reference list. Statements printed behind the list have neither.
_CITED_WORK = re.compile(
    r"(?:\((?:19|20)\d{2}[a-z]?\)|\[(?:19|20)\d{2}[a-z]?\])|\b(?:19|20)\d{2}\s*[;:]|\bdoi\b|https?://",
    re.IGNORECASE,
)


def _ranks(field: str, row: str, section_type: CanonicalSection | None) -> list[int]:
    """What each sentence of a row says. A footnote can be several sentences in one row."""
    if not _WORD[field].search(row) or (
        section_type == CanonicalSection.REFERENCES and _CITED_WORK.search(row)
    ):
        return []
    return [_rank_in(field, text, section_type) for text in SENTENCE_BREAK.split(row)]


def add_plain_statements(
    contents: PaperContents, resolution: IntegrityStatementResolution
) -> IntegrityStatementResolution:
    """The resolution with a plain sentence for each statement that is still missing.

    Of several sentences the first of those that say most is taken, together with others
    of its kind right before and behind it ("All participants gave informed consent.").
    """
    from bibr.extract.integrity_statements import render_integrity_statement
    from bibr.statement_tagger.pipeline import merge_field_candidates

    sections = {section.section_id: section for section in contents.sections}
    rows = [row for row in contents.sentences if not row.is_display_formula]
    additions = []
    for field in FIELDS:
        if render_integrity_statement(contents, resolution, field):
            continue
        ranks = []
        for row in rows:
            section = sections.get(row.section_id)
            section_type = section.section_type if section is not None else None
            ranks.append(max(_ranks(field, " ".join(row.text.split()), section_type), default=0))
        if not any(ranks):
            continue
        first = last = ranks.index(max(ranks))
        section_id = rows[first].section_id
        while first and ranks[first - 1] and rows[first - 1].section_id == section_id:
            first -= 1
        while last + 1 < len(rows) and ranks[last + 1] and rows[last + 1].section_id == section_id:
            last += 1
        candidate = candidate_from(field, METHOD, rows[first : last + 1], sections.get(section_id))
        additions.append((field, candidate))
    return merge_field_candidates(resolution, additions)


def render_plain_statement(
    field: str, texts: list[str], section_type: CanonicalSection | None
) -> str:
    """The statement from its rows' final texts, without what else a footnote says."""
    parts = []
    for text in texts:
        row = " ".join(text.split())
        ranks = _ranks(field, row, section_type)
        told = [i for i, rank in enumerate(ranks) if rank]
        sentences = SENTENCE_BREAK.split(row)
        parts.append(" ".join(sentences[told[0] : told[-1] + 1]) if told else row)
    return " ".join(parts)

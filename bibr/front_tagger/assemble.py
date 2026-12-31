"""Turn tagged front-matter words into the front-matter LLM calls' answers.

Pure Python: no model, no numpy. :func:`assemble` reads the labelled spans
back as printed text (character offsets into the tagger input, so nothing is
retyped) and builds the :class:`~bibr.schemas.TitleKeywordsLLM` and
:class:`~bibr.schemas.AuthorsLLM` the two LLM calls would have returned. The
rules mirror the prompts' (``bibr/clients/prompts.py``): the title printed
first, the abstract printed first when parallel ones are printed, given/family
as printed, affiliations resolved through their marks and joined with "; ".

Anything the tags leave undecided is reported in
:attr:`TaggedFrontMatter.problems`; with a problem, or a field below the
confidence bar, the caller asks the LLM as before.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import groupby
from typing import TYPE_CHECKING

from bibr.export.normalize import license_ids
from bibr.front_tagger.chinese_names import chinese_byline, read_contact_notes
from bibr.front_tagger.contract import WORD_RE, TaggerInput
from bibr.schemas import AuthorLLM, AuthorsLLM, TitleKeywordsLLM

if TYPE_CHECKING:
    from bibr.models import Affiliation

_NAME_FIELDS = frozenset({"GIVEN", "FAMILY"})
_LIST_SEPARATORS = frozenset({",", ";", "，", "；", "、", "⋅", "·", "・", "•"})
# Punctuation that unambiguously separates two distinct authors (never "Family, Given").
_AUTHOR_HARD_SEPARATORS = frozenset({";", "；", "、", "⋅", "·", "・", "•", "|"})
_SINGLE_INITIAL_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ]\.?$")
# PDF fonts sometimes place the accent in its own text run. Do not remove
# one attached to a letter, nor reinterpret an apostrophe in a surname.
_SPACING_ACCENT = r"[¨¯´ˆ-˛˝]"
_DETACHED_ACCENT_RE = re.compile(rf"(?<=\w)\s+{_SPACING_ACCENT}\s+(?=\w)")
_SPACED_CAPS_SURNAME_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ](?:\s+[A-ZÀ-ÖØ-Þ]){3,}$")
_ABOVE_TITLE_HONORIFIC_RE = re.compile(
    r"^(?:prof\.?\s+dr\.?|dr\.?\s+hab\.?|prof\.?|dr\.?|mgr\.?|doc\.?)$",
    re.IGNORECASE,
)
_SYMBOL_MARKS = frozenset("*†‡§¶#‖⁎∗✉☯✝")
_RANGE_DASHES = frozenset("-–—")
# Signs that join a letter to the rest of its surname, as words of their own: "D´Angelo".
_INSIDE_SURNAME = frozenset("'’‘´`′-‐‑")
# A letter that belongs to the surname after it, whose apostrophe was dropped or never
# printed: "O Brien", "Ó Briain", "D Angelo", "E Silva" (but "D Doe", "E Doe").
_SURNAME_LETTER_RE = re.compile(r"[OÓ] |D [AEIOUHÀÉ]|E (?:Castro|Costa|Melo|Silva|Sou[sz]a)\b")
_TRIM = " \t\n,;:.·|"
_ORCID_RE = re.compile(r"(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})[\s-]?(\d{3}[\dXx])")
_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d\d)(?!\d)")
_PAGE_RANGE_RE = re.compile(
    r"^\s*([A-Za-z]{0,2}\d+[A-Za-z]?)\s*[-–—]+\s*([A-Za-z]{0,2}\d+[A-Za-z]?)"
)
_CORRESPONDING_RE = re.compile(
    r"authors? to whom (?:any |all )?correspond|"
    r"correspond|address correspondence|reprint requests|автор для переписки|"
    r"autor(?:a)? (?:de )?correspond|auteur correspondant|korrespondenz|通讯作者|責任著者",
    re.IGNORECASE,
)
# Case-sensitive Taylor & Francis correspondence-block cue ("CONTACT Name email").
_CONTACT_CUE_RE = re.compile(r"(?:^|\b)CONTACT\b")
# With the plurals that stand above versions in two languages ("Résumés").
_ABSTRACT_WORDS = (
    r"abstracts?|summary|resumen|res[uú]menes|resumos?|r[ée]sum[ée]s?|zusammenfassung(?:en)?|"
    r"riassunt[oi]|sommario|"
    r"аннотация|анотація|резюме|abstrakt|abstrak|samenvatting|streszczenie|özet|"
    r"sammanfattning|要旨|摘\s?要|초록"
)
_ABSTRACT_HEADING_RE = re.compile(rf"^(?:{_ABSTRACT_WORDS})$", re.IGNORECASE)
# Headings of an abstract in languages the tagger is not asked to know as such.
_FURTHER_ABSTRACT_WORDS = frozenset(
    {"kurzfassung", "sammendrag", "resumé", "tiivistelmä", "ágrip", "resum", "rezumat"}
    | {"összefoglalás", "összefoglaló", "kivonat", "souhrn", "súhrn", "sažetak", "povzetek"}
    | {"izvleček", "santrauka", "kopsavilkums", "kokkuvõte", "öz", "περίληψη", "реферат"}
    | {"апстракт", "сажетак", "резиме", "چکیده", "ملخص", "الملخص", "תקציר", "tóm tắt"}
    | {"annotatsiya", "annotasiya", "xülasə", "аңдатпа", "анотация", "anotace", "anotacija"}
    | {"국문초록", "요약", "抄録", "要約", "概要"}
)
# What the parts of an abstract with labelled parts are called.
_PART_LABELS = (
    r"background|introduction|context|importance|rationale|objectives?|aims?|purpose|"
    r"questions?|methods?|materials?\s+and\s+methods|design|setting|results|findings|"
    r"conclusions?|significance|interpretation|discussion"
)
_PART_LABEL_RE = re.compile(rf"\W*(?:{_PART_LABELS})\b\W*", re.IGNORECASE)
# The heading words that split title and abstract runs without ``rules``: the
# words above less the ones the rules added, so that route reads as before.
_BASE_ABSTRACT_HEADING_RE = re.compile(
    r"^(?:abstract|summary|resumen|resumo|r[ée]sum[ée]|zusammenfassung|riassunto|"
    r"аннотация|резюме|abstrakt|samenvatting|要旨|摘要|초록)$",
    re.IGNORECASE,
)
# A keyword label between two keyword runs starts a new printed list, which is
# how parallel-language keyword lists separate ("Palabras clave" ... "Keywords").
_KEYWORD_HEADING_RE = re.compile(
    r"^(?:key\s?words?|index|palabras|palavras(?:-chave)?|mots-cl[ée]s|schl[üu]sselw[öo]rter|kata|"
    r"kunci|parole|trefwoorden|ключові|ключевые|anahtar|kelimeler|słowa|klíčová|kulcsszavak)$",
    re.IGNORECASE,
)
# The line of the keywords as a region opens: a heading of its own ("Keywords"),
# a label in front of the list ("Key words: ..."), or one in capitals.
_KEYWORDS_LINE_RE = re.compile(
    r"^\W*(?:(?i:key\s?-?words?|index\s+terms|palabras\s+clave|palavras[-\s]chave|"
    r"mots[-\s]cl[ée]s|schl[üu]sselw[öo]rter|parole\s+chiave|ключевые\s+слова)\s*(?:[:：.–—]|$)"
    r"|KEY\s?WORDS?\b)"
)
# A family name alone is complete for a group author ("ATLAS Collaboration").
_COLLECTIVE_RE = re.compile(
    r"group|consorti|collaborat|network|team|committee|investigators|study|project|"
    r"initiative|alliance|society|association|council|working|members|"
    r"task\s*force|panel|board|commission|bureau|organi[sz]ation",
    re.IGNORECASE,
)
# Postnominals that mix capitals and small letters (see _degree_word), and those of a
# Royal College's fellows and members: "FRCSEd", "FRCPath", "MRCPsych".
_MIXED_CASE_DEGREES = frozenset(
    {"PhD", "MSc", "BSc", "DSc", "MEd", "EdD", "MPhil", "DPhil", "PsyD", "DrPH", "MBChB", "PharmD"}
    | {"BHSc", "MHSc", "BASc", "MASc", "BEng", "MEng", "DEng", "BEd", "MRes", "DClinPsy"}
)
_ROYAL_COLLEGE_RE = re.compile(r"[FM]RC[PS]?(?:Ed(?:in)?|Eng|Glasg?|Can|Path|Psych|Ophth)")
# Words a byline prints between names without naming anyone.
_BYLINE_FILLERS = frozenset(
    {"and", "und", "et", "y", "e", "i", "og", "en", "och", "a", "&", "with", "on", "behalf", "of"}
    | {"the", "for", "md", "phd", "msc", "bsc", "mph", "rn", "dphil", "dr", "prof", "jr", "sr"}
)
# A publisher's name printed beside the byline (a logo, an imprint) is no one's
# name: an author whose whole name is one of these is dropped. Folded to letters
# and digits (see _fold). A short list of the ones seen, not a complete one, and
# without the ones that are surnames too ("Wiley", "Sage", "Springer").
_PUBLISHER_NAMES = frozenset(
    {
        "degruyter",
        "degruyteropen",
        "elsevier",
        "springernature",
        "johnwileysons",
        "wileyonlinelibrary",
        "taylorfrancis",
        "taylorfrancisgroup",
        "sagepublications",
        "mdpi",
        "frontiersmedia",
        "oxforduniversitypress",
        "cambridgeuniversitypress",
    }
)
# A word that makes a line of untagged text read as an institution, and the
# openings that make one read as something else (a note, a date line, a heading).
_INSTITUTION_RE = re.compile(
    r"\b(universit\w*|universid\w*|université|universität|uniwersytet|institut\w*|college|"
    r"school of|faculty|department|dept\.?|centre|center|hospital|laborator\w*|academy|"
    r"akademi\w*|polytechnic|hochschule|clinic|ministry|observatory|foundation|council|"
    r"research unit|medical|hemocentro|escola|facultad|facultat|instituto|institution|société|"
    r"company|ltd|inc\.?|gmbh|llc|"
    r"университет\w*|институт\w*|академи\w*|факультет\w*|кафедр\w*|лаборатори\w*|центр\w*|"
    r"отдел\w*|больниц\w*|госпитал\w*|клиник\w*|колледж\w*|училищ\w*|политехник\w*|"
    r"університет\w*|інститут\w*|академі\w*)\b"
    r"|(?-i:\b(?:NHS|ФГБВОУ|ФГБОУ|ФГАОУ|ГБОУ)\b)",
    re.IGNORECASE,
)
_NOT_AFFILIATION_RE = re.compile(
    r"^(correspond|received|accepted|published|email|e-mail|address|keywords?|abstract|copyright|©|"
    r"running head|this (article|paper|work|is)|\*|note|we thank|thanks|acknowledg|author note|"
    r"declaration|conflict|"
    # What a page prints around the byline: a stamp, a funder, a citation, a
    # journal's name or an imprint, a reference to the paper's own record.
    r"downloaded|access provided|funded|funding|supported by|presented|cite[sd]?\b|"
    r"send reprint|reprints?\b|journal|proceedings|transactions|annals|bulletin|volume|vol\.|"
    r"issn|doi|https?:|www\.|(?:19|20)\d\d\b|"
    # A line that goes on from a name ("and the ... Group"), or names the paper.
    r"and\b|&|with\b|on behalf|a (?:study|review|survey|trial|case)\b)",
    re.IGNORECASE,
)
# Cues that make a line something else wherever they stand in it.
_NOT_AFFILIATION_ANYWHERE_RE = re.compile(
    r"rights reserved|downloaded (?:from|by)|creative commons|licen[cs]e|grants?\s+(?:no\b|number|from|\d)|funded by|"
    r"supported by|reprint requests|\bpress\b|periodicals|publishing|\bjournal\b|https?://|www\.|\bdoi\b|"
    r"\(\s*(?:19|20)\d\d\s*\)\s*\d+\s*[:(]|^\d+\s+[\w ]{0,30}?"
    r"\b(?:road|rd|street|st|avenue|ave|boulevard|blvd|lane|drive)\b",
    re.IGNORECASE,
)
# "Ada Kell, Medical Student": a post printed where others have a degree.
_TRAINEE_KINDS = ("Medical", "Graduate", "Doctoral")
_TRAINEE_POSTS = ("Student", "Resident", "Fellow")
# A job title alone ("Professor of Medical Education") names no institution; with
# one after a comma it is an affiliation line. A key can be glued to a post.
_JOB_TITLE_RE = re.compile(
    r"^(?:(?:associate|assistant|adjunct|emeritus|visiting|senior|full)\s+)*"
    r"(?:professor|lecturer|reader|director|editor|dean|chair|head)\b"
    rf"|^(?:{'|'.join(_TRAINEE_KINDS)})\s+(?:{'|'.join(_TRAINEE_POSTS)})[a-z]?\b",
    re.IGNORECASE,
)
# "Edited by Ada Kell, West University": the address is the editor's.
_EDITOR_NOTE_RE = re.compile(
    r"\W*(?:open access\s+)?(?:edited|reviewed|approved|communicated) by\b"
    r"|\W*(?:(?:academic|associate|handling|section)\s+)?editors?\s*:",
    re.IGNORECASE,
)
# "West Review (2027) 59:5" and "WR 2026 Vol. 123": the head or foot of a page gives
# the journal, its year and its volume.
_YEAR_BEFORE_VOLUME_RE = re.compile(r"\(((?:19|20)\d\d)\)\s*\d+(?:\s*\([\w-]+\))?\s*:\s*\w+")
_MONTH = (
    r"(?i:january|february|march|april|may|june|july|august|september|october|november|"
    r"december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b"
)
_JOURNAL_BEFORE_VOLUME_RE = re.compile(
    rf"(?!{_MONTH})((?:[a-z]?[A-ZÀ-Þ])[^\d|,;:]{{1,80}}?)[\s,]+(?:{_MONTH}[\s.,–/-]*)*"
    r"(?:19|20)\d\d,?\s+(?i:vol)(?i:ume|\.)?\s*\d"
)
# Words of running prose: an affiliation line holds none of them.
_PROSE_RE = re.compile(
    r"\b(?:we|our|were|was|is|are|has|have|had|been|will|would|should|could|that|which|these|"
    r"those|their|they|its|it)\b",
    re.IGNORECASE,
)
# A heading that opens the body (or the abstract the tags did not find): the
# front matter ends there.
_SECTION_HEADING_RE = re.compile(
    r"^\W*(?:(?:\d+|[ivx]+)[.)]?\s+)?(?:abstract|summary|introduction|background|methods?|"
    r"materials? and methods?|methodology|results?|discussion|conclusions?|literature review|"
    r"theoretical (?:background|framework)|related work|overview|resumen|r[ée]sum[ée]|resumo|"
    r"zusammenfassung|einleitung|introducci[oó]n|introdu[cç][aã]o)\W*$",
    re.IGNORECASE,
)
# Where an address line, run on after an affiliation, starts ("..., USA; email: ").
_ADDRESS_CUE_RE = re.compile(r"[;,]?\s*\b(?:e-?mail|correspondence)\b.*$", re.IGNORECASE)
_MIN_AFFILIATION_LETTERS = 3
_MAX_UNTAGGED_RUN_WORDS = 30
_MAX_UNTAGGED_LINE_WORDS = 40
_MIN_ABSTRACT_WORDS = 40
_ROMAN_KEY_RE = re.compile(r"[IVX]{1,4}")
_LETTER_KEY_RE = re.compile(r"[a-h]")
_LONE_LETTER_RE = re.compile(r"[a-z]")
# A number key: "1" to "99", after superscripts are folded ("²" is "2").
_NUMBER_KEY_RE = re.compile(r"[1-9]\d?")
# What may close a printed key: "1. Institute", "1) Institute", "1−Institute", "1: Institute".
_KEY_CLOSERS = frozenset({".", ")", "-", "–", "—", "−", ":"})
_AFFILIATION_FIELDS = ("AFFILIATION", "AFF_MARK")
# A letter key glued to the next word of an affiliation line ("aComputational").
# The word may be in any script ("aUniversité"); :func:`_keyed_word_letter` reads it.
_KEYED_WORD_RE = re.compile(r"([a-z])([^\W\d_]{4,})")
# The same before an institution's name in capitals: "bIRCCS Ospedale".
_KEYED_CAPITALS_RE = re.compile(r"([a-h])([A-ZÀ-Þ]{2,})")
# Whose e-mail address stands before it: "(N.V.)", "(I.A.-B.)".
_EMAIL_OWNER_RE = re.compile(r"\([A-Z]\.(?:-?[A-Z]\.?){1,4}\)?")
# A capital key printed alone after a name in the byline ("Eng, A").
_CAPITAL_KEY_RE = re.compile(r"[A-H]")
_MAX_GLUED_LETTERS = 3
# Letters a family name keeps once a run of keys is taken off its end.
_MIN_RUN_NAME_LETTERS = 4
# Lines keyed by a glued letter that stand for each other: two, with distinct letters.
_MIN_KEYED_LINES = 2
# A byline line "ABCD 1,2 Ada Kell": what the author did, in the letters of a list such as
# "Study design A, data collection B", and the keys of their affiliations. A line with a
# number after the name is from "Kell D1, Moss E2", broken before an initial.
_CODED_NAME_RE = re.compile(r"[A-G]{1,7}((?:(?: ,)? [1-9]\d?)+) [^\W\d_]\D*")
# A lower-case run followed by a capitalised one: two of them in one word
# ("AnxietyinCollegeStudents") are words a text layer printed without spaces.
# Short pieces are acronyms and brand names ("CoViD", "ConvNeXt").
_CASE_JOIN_RE = re.compile(r"[a-z]{3}(?=[A-Z][a-z]{2})")


@dataclass(frozen=True)
class Span:
    """A run of words carrying one field, read back as printed."""

    field: str
    words: tuple[int, ...]  # indices into TaggerInput.words
    text: str
    confidence: float  # lowest word confidence in the span


# Problems that hold back the title/keywords answer; every other one holds
# back the authors answer. That call also returns the abstract, so a missing
# or clipped one sends it to the LLM.
_TITLE_PROBLEMS = frozenset(
    {
        "no_title",
        "glued_title_words",
        "repeated_title_words",
        "untagged_title_edge",
        "no_abstract",
        "short_abstract",
    }
)
# Those of them, and of the low confidences, that say nothing about the title.
_ABSTRACT_REASONS = frozenset({"no_abstract", "short_abstract", "low_confidence_abstract"})


@dataclass
class TaggedFrontMatter:
    """The tagger's two answers. A part set to ``None`` goes to its LLM call."""

    title_keywords: TitleKeywordsLLM | None  # the title/keywords call's answer
    byline: AuthorsLLM | None  # the authors call's answer
    #: Field -> confidence in [0, 1] (lowest word posterior; the abstract's is the mean).
    confidence: dict[str, float] = field(default_factory=dict)
    #: What the tags leave undecided; title problems ("no_title", "no_abstract",
    #: "short_abstract") hold back the title/keywords answer, every other
    #: problem the authors answer.
    problems: list[str] = field(default_factory=list)
    #: Affiliations the tags printed that no author carries: their marks did not
    #: resolve, several unmarked ones followed the byline, or an author's turn
    #: came after the list was used up. In print order.
    unattached_affiliations: list[str] = field(default_factory=list)
    #: Institution text the tags left out of every field, read from the print only
    #: where no author carries an affiliation (the rules in
    #: :func:`_untagged_institutions`). In print order. Empty unless ``rules``.
    untagged_affiliations: list[str] = field(default_factory=list)
    #: The page the abstract runs off the end of the tagger input on: its last
    #: word closes no sentence and only page furniture follows it on the input's
    #: last page, so it goes on past the pages read. ``None`` otherwise, and
    #: unless ``rules``.
    abstract_runs_on: int | None = None
    #: The printed title was repeated in a preceding disclosure statement.
    #: The byline and abstract were read after the disclosures.
    disclosure_cover: bool = False
    #: The text of the pages a Word file opens with, as they were read. Its title
    #: page can stand in a table or a text box, outside the document's rows of
    #: text. Empty for a PDF.
    opening_text: str = ""
    #: No page that was read prints an abstract. The layout model may still take the
    #: opening of the text for one, in a letter or an editorial. ``False`` unless
    #: ``rules``: without them an LLM looks for the abstract too.
    prints_no_abstract: bool = False
    #: The rows behind the running text that the byline was read from, in a paper
    #: that signs off with its authors. Empty otherwise, and unless ``rules``.
    closing_text: str = ""
    #: The title, where the title/keywords answer goes to the LLM only because the
    #: abstract is in doubt. It stands in for the title of the LLM's answer.
    sure_title: str | None = None

    def affiliation_rows(self, *, untagged: bool = True) -> list[Affiliation]:
        """The affiliations no author carries, as rows that name no author.

        For a run with no LLM to parse them: the export lists every author's
        affiliation already, and these are the printed ones it would miss.
        ``untagged`` adds the text the tagger left untagged (see
        :attr:`untagged_affiliations`). Rows that differ only in case, accents
        or punctuation are one row.
        """
        from bibr.extract.research_integrity import affiliation_key
        from bibr.models import Affiliation

        texts = [*self.unattached_affiliations, *(self.untagged_affiliations if untagged else [])]
        seen: set[str] = set()
        rows: list[Affiliation] = []
        for text in texts:
            key = affiliation_key(text)
            if key and key not in seen:
                seen.add(key)
                rows.append(Affiliation(text=text))
        return rows

    def _low(self, names: tuple[str, ...], min_confidence: float) -> list[str]:
        return [
            f"low_confidence_{name}"
            for name in names
            if (value := self.confidence.get(name)) is not None and value < min_confidence
        ]

    def title_reasons(self, min_confidence: float) -> list[str]:
        """Why the title/keywords answer cannot replace its call (empty when it can)."""
        problems = [p for p in self.problems if p in _TITLE_PROBLEMS]
        return problems + self._low(("title", "abstract"), min_confidence)

    def doubts_only_the_abstract(self, min_confidence: float) -> bool:
        """Whether the title/keywords answer is held back, and not because of its title."""
        reasons = self.title_reasons(min_confidence)
        return bool(reasons) and _ABSTRACT_REASONS.issuperset(reasons)

    def byline_reasons(self, min_confidence: float) -> list[str]:
        """Why the authors answer cannot replace its call (empty when it can)."""
        problems = [p for p in self.problems if p not in _TITLE_PROBLEMS]
        return problems + self._low(("authors",), min_confidence)

    def rejection_reasons(self, min_confidence: float) -> list[str]:
        return self.title_reasons(min_confidence) + self.byline_reasons(min_confidence)

    def accepted(self, min_confidence: float) -> bool:
        """Whether the tags can replace both the title/keywords and authors calls."""
        return not self.rejection_reasons(min_confidence)


def _field(tag: str) -> str | None:
    return None if tag == "O" else tag[2:]


def _spans(inp: TaggerInput, tags: Sequence[str], conf: Sequence[float]) -> list[Span]:
    """Maximal B/I runs; an I- tag after another field starts a span, as CRFs allow."""
    spans: list[Span] = []
    current: list[int] = []
    current_field: str | None = None

    def close() -> None:
        if current and current_field is not None:
            first, last = inp.words[current[0]], inp.words[current[-1]]
            text = inp.text[first.start : last.end].replace("\n", " ")
            spans.append(
                Span(
                    field=current_field,
                    words=tuple(current),
                    text=re.sub(r"\s+", " ", text).strip(),
                    confidence=min(conf[i] for i in current),
                )
            )

    for i, tag in enumerate(tags):
        name = _field(tag)
        if name is not None and tag.startswith("I-") and name == current_field:
            current.append(i)
            continue
        close()
        current, current_field = ([i], name) if name is not None else ([], None)
    close()
    return spans


# What ends a printed abstract, beside a heading: the next title, a byline, keywords.
_ABSTRACT_ENDS = frozenset({"TITLE", "SUBTITLE", "GIVEN", "FAMILY", "AUTHOR_MARK", "KEYWORD"})


def _clusters(
    spans: list[Span],
    tags: Sequence[str],
    inp: TaggerInput,
    wanted: str,
    heading: re.Pattern[str] = _BASE_ABSTRACT_HEADING_RE,
    ends: frozenset[str] | None = None,
) -> list[list[Span]]:
    """Groups of ``wanted`` spans interrupted only by untagged words or furniture.

    A printed ``heading`` word (an "Abstract"/"Resumen" label) between two runs
    also starts a new group, which is how parallel-language versions separate.
    With ``ends`` only those fields interrupt, and any other tag between two
    runs is taken for something set into the text.
    """
    groups: list[list[Span]] = []
    for span in (s for s in spans if s.field == wanted):
        if groups:
            gap = range(groups[-1][-1].words[-1] + 1, span.words[0])
            interrupted = any(
                (
                    _field(tags[i]) not in (None, "FURNITURE")
                    if ends is None
                    else _field(tags[i]) in ends
                )
                or heading.match(inp.words[i].text.strip(_TRIM) or "-")
                for i in gap
            )
            if not interrupted:
                groups[-1].append(span)
                continue
        groups.append([span])
    return groups


def _joined(group: list[Span]) -> str:
    return " ".join(span.text for span in group).strip()


def _first(spans: list[Span], name: str) -> Span | None:
    return next((s for s in spans if s.field == name), None)


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.strip(_TRIM)
    return text or None


def _is_symbol(key: str) -> bool:
    return not any(c.isalnum() for c in key)


def _mark_keys(words: list[str]) -> list[str]:
    """Affiliation keys from mark words: "1", ",", "2", "–", "4" -> 1, 2, 3, 4.

    Superscript digits read as plain ones ("²" keys the "2" affiliation), and
    a run of one repeated symbol is one key ("*", "*" -> "**").
    """
    keys: list[str] = []
    pending_range = False
    previous_symbol = False
    for raw in words:
        word = unicodedata.normalize("NFKC", raw)
        if word in _LIST_SEPARATORS:
            pending_range = previous_symbol = False
            continue
        if word in _RANGE_DASHES:
            pending_range = bool(keys) and keys[-1].isdigit()
            previous_symbol = False
            continue
        if previous_symbol and _is_symbol(word) and set(word) == set(keys[-1]):
            keys[-1] += word
        elif pending_range and _NUMBER_KEY_RE.fullmatch(word) and int(word) > int(keys[-1]):
            keys.extend(str(n) for n in range(int(keys[-1]) + 1, int(word) + 1))
        else:
            keys.append(word)
        pending_range = False
        previous_symbol = _is_symbol(word)
    return keys


def _strip_orcid_icon(name: str) -> str:
    """Drop an ORCID icon OCR glued to a name as "ID" ("HeID" -> "He")."""
    if len(name) > 3 and name.endswith("ID") and name[-3].islower():
        return name[:-2]
    return name


def _license_short(printed: str | None) -> str | None:
    if not printed:
        return None
    _, spdx = license_ids(printed)
    if not spdx:
        return None
    if spdx == "CC0-1.0":
        return "CC0 1.0"
    parts = spdx.split("-")  # CC, BY, [NC, ND|SA], version
    return f"CC {'-'.join(parts[1:-1])} {parts[-1]}"


def _published(printed: str | None) -> str | None:
    if not printed:
        return None
    if m := _ISO_DATE_RE.search(printed):
        return m.group(0)
    if m := _YEAR_RE.search(printed):
        return m.group(1)
    return None


def _page_heads_and_feet(inp: TaggerInput) -> list[str]:
    return [region.text for region in inp.regions if region.label in ("header", "footer")]


def _journal(spans: list[Span], inp: TaggerInput, *, rules: bool = False) -> str | None:
    """The journal as tagged; with ``rules``, else as the head or foot of a page prints it."""
    span = _first(spans, "JOURNAL")
    if span is not None:
        return _clean(span.text + (_spaced_out_words(inp, span) if rules else ""))
    if rules:
        for text in _page_heads_and_feet(inp):
            m = _JOURNAL_BEFORE_VOLUME_RE.match(text)
            if m and "et al" not in m[1]:
                return _clean(" ".join(m[1].split()))
    return None


def _spaced_out_words(inp: TaggerInput, span: Span) -> str:
    """The rest of a name printed with space between its letters: "Science A d va nce s".

    Only the word in front of them was tagged. The pieces are joined up to the
    next "|", and each capital opens a word.
    """
    last = span.words[-1]
    end = inp.words[_region_end(inp, last) - 1].end
    pieces = inp.text[inp.words[last].end : end].split("|")[0].split()
    letters = sum(len(piece) == 1 and piece.islower() for piece in pieces)
    if letters < 2 or not all(piece.isalpha() and len(piece) <= 4 for piece in pieces):
        return ""
    return re.sub(r"(?=[A-ZÀ-Þ])", " ", "".join(pieces))


def _year_before_volume(inp: TaggerInput) -> str | None:
    """The year of "West Review (2027) 59:5" at the head or foot of a page."""
    for text in _page_heads_and_feet(inp):
        if m := _YEAR_BEFORE_VOLUME_RE.search(text):
            return m[1]
    return None


def _title_text_problems(inp: TaggerInput, tags, first_word: int, last_word: int) -> list[str]:
    """What makes the printed title unsafe to copy as is.

    The LLM respaces a title a text layer glued together, drops a doubled
    text layer's repeat and keeps a drop-capped first word; copied print
    keeps the fault.
    """
    problems: list[str] = []
    title_words = [inp.words[i].text for i in range(first_word, last_word + 1)]
    if any(len(_CASE_JOIN_RE.findall(word)) >= 2 for word in title_words):
        problems.append("glued_title_words")
    letters = [w.casefold() for w in title_words if any(c.isalnum() for c in w)]
    trigrams = [tuple(letters[i : i + 3]) for i in range(len(letters) - 2)]
    if any(trigrams[j] in trigrams[: max(0, j - 2)] for j in range(len(trigrams))):
        problems.append("repeated_title_words")
    # One capitalised word left alone just before the title, in its region
    # (after the region's start or a tagged field) or as a region of its own,
    # is a drop-capped first word; a run of them is a rubric ("Original
    # Article") the tagger rightly left out. A lone capital before a title
    # that starts in lower case is a drop cap split off its word ("W" "ine").
    # A lone word tagged page furniture counts too: the model learned to cut
    # a title's first word from projections that did ("Wine | Quality ...").
    before = first_word - 1
    words = inp.words

    def untagged(i: int, region: int) -> bool:
        return i >= 0 and words[i].region == region and _field(tags[i]) in (None, "FURNITURE")

    if untagged(before, words[before].region if before >= 0 else -1):
        text = words[before].text
        region = words[before].region
        # A furniture word only inside the title's region: one in a region of
        # its own is a journal banner ("Cell").
        alone = not untagged(before - 1, region) and (
            region == words[first_word].region
            or (_field(tags[before]) is None and not untagged(before + 1, region))
        )
        drop_cap = len(text) == 1 and text.isupper() and words[first_word].text[:1].islower()
        if alone and text[:1].isupper() and (not text.isupper() or drop_cap):
            problems.append("untagged_title_edge")
    return problems


_CJK_SCRIPTS = frozenset({"CJK", "HIRAGANA", "KATAKANA"})
_MIN_TITLE_SCRIPT_LETTERS = 6


def _title_script(text: str) -> str | None:
    """Dominant script family of a title segment, grouping Japanese/CJK scripts.

    Requires at least :data:`_MIN_TITLE_SCRIPT_LETTERS` alphabetic characters so
    a short Greek symbol or formula term never splits a monolingual title.
    """
    counts: dict[str, int] = {}
    for char in text:
        if char.isalpha():
            script = unicodedata.name(char, "").split(" ", 1)[0]
            if script in _CJK_SCRIPTS:
                script = "CJK"
            counts[script] = counts.get(script, 0) + 1
    total = sum(counts.values())
    if total < _MIN_TITLE_SCRIPT_LETTERS:
        return None
    script, count = max(counts.items(), key=lambda item: item[1])
    return script if count * 5 >= total * 3 else None


def _second_version_start(inp: TaggerInput, group: list[Span]) -> int | None:
    """The first word of a translation the title's tags run on into, if they do.

    A title printed in two languages or scripts on rows of their own is often
    tagged as one ("Severity levels of ... analysis" "Níveis de gravidade da ...",
    or a Japanese title followed by its English translation). A row that starts a
    new region and reads as another script or language than the rows before it,
    both of a title's length, starts the second version.
    """
    from bibr.extract.front_matter import language_from_title

    words = [i for span in group for i in span.words]
    starts = [
        n
        for n in range(1, len(words))
        if inp.words[words[n]].region != inp.words[words[n - 1]].region
    ]
    for n in starts:
        before = inp.text[inp.words[words[0]].start : inp.words[words[n - 1]].end]
        after = inp.text[inp.words[words[n]].start : inp.words[words[-1]].end]
        if before.endswith((":", "：")):  # its subtitle follows
            continue
        for read in (_title_script, language_from_title):
            first, other = read(before), read(after)
            if first and other and first != other:
                return words[n]
    return None


def _cut_spans(group: list[Span], inp: TaggerInput, stop: int, *, start: int = 0) -> list[Span]:
    """The spans of ``group`` with their words before word ``start`` and from
    word ``stop`` on dropped."""
    kept: list[Span] = []
    for span in group:
        words = tuple(i for i in span.words if start <= i < stop)
        if words:
            text = inp.text[inp.words[words[0]].start : inp.words[words[-1]].end]
            kept.append(replace(span, words=words, text=re.sub(r"\s+", " ", text).strip()))
    return kept


# Labels printed above a title, in a region of their own that the tagger ran
# into the title: a manuscript's running head ("Running head: ...") and a
# book chapter's number ("Chapter 3", "Part II").
_RUNNING_HEAD_RE = re.compile(
    r"^\W*(?:running\s+(?:head|title)|short\s+(?:title|running\s+head)|kolumnentitel|"
    r"titre\s+courant)\b",
    re.IGNORECASE,
)
_CHAPTER_LABEL_RE = re.compile(
    r"(?:chapter|chapitre|kapitel|cap[ií]tulo|capitolo|rozdział|hoofdstuk|глава|розділ|"
    r"part|teil|partie)\s+(?:\d{1,3}|[IVXLC]{1,6})[.:]?",
    re.IGNORECASE,
)
# A rubric region ("Original research article") the tagger tagged in part:
# it stopped the title inside the region and opened it again, on a B- tag, in
# the next one. Two untagged words with letters after it show the region goes
# on as something else. The region must read as a rubric too, a few words set
# in capitals or mostly naming the kind of article ("ORIGINAL RESEARCH",
# "Review article | Open access"): a title's first line whose last words the
# tagger missed ("Growth of reeds in the quiet rivers of the plain", "A review
# of reed counts") is no label.
_MIN_RUBRIC_TAIL_WORDS = 2
_MAX_RUBRIC_WORDS = 5
_RUBRIC_WORD_RE = re.compile(
    r"\b(?:article|research|review|original|report|letter|editorial|communication|"
    r"perspective|commentary|opinion|studies|artigo|art[ií]culo|revisi[oó]n|revis[aã]o|"
    r"originale?|rapport|lettre|übersicht|originalarbeit|статья|обзор|исследовани[ея]|"
    r"стаття|огляд|дослідження)\b",
    re.IGNORECASE,
)


def _reads_as_rubric(inp: TaggerInput, i: int) -> bool:
    """Whether word ``i``'s region is a few words in capitals or naming a kind of article."""
    text = _printed(inp, range(_region_start(inp, i), _region_end(inp, i)))
    letters = [w for w in text.split() if any(c.isalpha() for c in w)]
    if not letters or len(letters) > _MAX_RUBRIC_WORDS:
        return False
    capitals = any(c.isupper() for c in text) and not any(c.islower() for c in text)
    return capitals or 2 * sum(bool(_RUBRIC_WORD_RE.search(w)) for w in letters) >= len(letters)


def _is_title_head_label(inp: TaggerInput, tags, first: list[int], rest: list[int]) -> bool:
    """Whether the title words ``first`` (one region) are a label above the title ``rest``."""
    text = " ".join(_printed(inp, first).split())
    # "Running head: [QUIET RIVERS]": the label itself is not in the tagged words.
    line = (inp.regions[inp.words[first[0]].region].text or "").strip()
    if (
        _RUNNING_HEAD_RE.match(text)
        or ("\n" not in line and _RUNNING_HEAD_RE.match(line))
        or _CHAPTER_LABEL_RE.fullmatch(text.strip(" .:"))
        or not any(c.isalnum() for c in text)
    ):
        return True
    tail = range(first[-1] + 1, _region_end(inp, first[-1]))
    return (
        all(tags[j] == "O" for j in tail)
        and sum(any(c.isalpha() for c in inp.words[j].text) for j in tail) >= _MIN_RUBRIC_TAIL_WORDS
        and tags[rest[0]].startswith("B-")
        and _reads_as_rubric(inp, first[0])
    )


def _trim_title_head(group: list[Span], tags, inp: TaggerInput) -> list[Span]:
    """``group`` without the labels above the title it runs on from.

    While the title spans regions, the words in its first region go when
    they are a label (:func:`_is_title_head_label`) rather than the title's
    first line.
    """
    while True:
        runs = _region_runs(inp, [i for span in group for i in span.words])
        if len(runs) < 2 or not _is_title_head_label(inp, tags, runs[0], runs[1]):
            return group
        group = _cut_spans(group, inp, len(inp.words), start=runs[1][0])


def _title(
    spans: list[Span], tags, inp: TaggerInput, conf, *, rules: bool = False
) -> tuple[str | None, float, list[str]]:
    heading = _ABSTRACT_HEADING_RE if rules else _BASE_ABSTRACT_HEADING_RE
    groups = _clusters(spans, tags, inp, "TITLE", heading=heading)
    tagged, at = groups, 0  # the version printed first
    if rules:
        from bibr.front_tagger.title_print import as_printed, own_title  # it imports this module

        groups, at = own_title(inp, tags, conf, spans, groups)
    if not groups:
        return None, 0.0, ["no_title"]
    group = groups[at]
    missed = [] if group in tagged else ["no_title"]
    second = _second_version_start(inp, group) if rules else None
    if second is not None:
        group = _cut_spans(group, inp, second)
    if rules:
        group = as_printed(inp, tags, conf, _trim_title_head(group, tags, inp))
    title = _joined(group)
    first_word, last_word = group[0].words[0], group[-1].words[-1]
    problems = missed + _title_text_problems(inp, tags, first_word, last_word)
    # The words around the title decide where it starts and stops: a running
    # head the model was unsure about counts against the title.
    edge = [i for i in (first_word - 1, last_word + 1) if 0 <= i < len(inp.words)]
    confidence = min([span.confidence for span in group] + [conf[i] for i in edge])
    # A subtitle after the next version of the title is that version's.
    next_title = groups[at + 1][0].words[0] if len(groups) > at + 1 else len(inp.words)
    if second is not None:
        next_title = second
    subtitle = next(
        (s for s in spans if s.field == "SUBTITLE" and last_word < s.words[0] < next_title), None
    )
    if subtitle is not None and subtitle.text:
        from bibr.extract.title_subtitle import _separator

        title = f"{title}{_separator(title, subtitle.text)}{subtitle.text}"
        confidence = min(confidence, subtitle.confidence)
    return title, confidence, problems


def _abstract(
    spans: list[Span], tags, inp: TaggerInput, conf, *, rules: bool = False
) -> tuple[str | None, float | None, int | None]:
    """The abstract printed first; parallel-language versions are not joined.

    Returns its text, its confidence (the mean posterior of its tagged words)
    and, with ``rules``, the page it runs off the end of the input on
    (:func:`_runs_off_input`), else ``None``.

    With ``rules`` an email, date, volume, affiliation or licence line between
    two runs does not end the abstract: such lines float into its column. The
    words are then read back from the print: the head of its region the tagger
    left out (:func:`_with_region_head`), both halves of an abstract set in two
    columns (:func:`_beside_each_other`), cut at the line of the keywords
    (:func:`_before_keywords`) and where a version in another language starts
    (:func:`_before_language_switch`), without a companion
    summary (:func:`_without_companions`), with the closing marks the tagger
    left out (:func:`_with_closing_marks`), following the same column over
    a page break (:func:`_continued_column`), read on to where the page ends it
    (:func:`~bibr.front_tagger.abstract_end.read_on`) and without a leading "Abstract"
    label (:func:`_strip_abstract_label`). With no abstract tagged at all, a
    region the layout calls one is read (:func:`_layout_abstract`).

    Which run is read, and whether it is an abstract at all, is decided in
    :mod:`~bibr.front_tagger.abstract_choice`.
    """
    if rules:
        groups = _clusters(
            spans, tags, inp, "ABSTRACT", heading=_ABSTRACT_HEADING_RE, ends=_ABSTRACT_ENDS
        )
    else:
        groups = _clusters(spans, tags, inp, "ABSTRACT")
    if not groups:
        body = _layout_abstract(inp, tags) if rules else None
        if body is None:
            return None, None, None
        # No tag vouches for it: the posteriors are the untagged reading's.
        return _printed(inp, body), 0.0, None
    runs = [[i for span in group for i in span.words] for group in groups]
    if not rules:
        return _joined(groups[0]), sum(conf[i] for i in runs[0]) / len(runs[0]), None
    # They import this module.
    from bibr.front_tagger.abstract_choice import (
        belongs_elsewhere,
        has_heading,
        in_order,
        opens_the_text,
    )
    from bibr.front_tagger.abstract_end import before_drop_cap, read_on

    opened = False
    for words in in_order(inp, tags, runs):
        picked = _with_region_head(inp, tags, conf, words)
        picked = _beside_each_other(inp, picked)
        picked = _before_keywords(inp, picked)
        picked = _before_language_switch(inp, picked)
        picked = _without_companions(inp, tags, picked)
        picked = _with_closing_marks(inp, tags, before_drop_cap(inp, picked))
        picked = _continued_column(inp, tags, picked)
        read = read_on(inp, tags, picked)
        if read[-1] > picked[-1]:
            # What was read on can open with the keywords or the other language cut off above.
            read = before_drop_cap(inp, _before_language_switch(inp, _before_keywords(inp, read)))
        picked = read
        text = _strip_abstract_label(_printed(inp, picked), bare=_may_open_with_label(inp, picked))
        if not text:
            continue
        if not has_heading(inp, picked):
            if opened or belongs_elsewhere(inp, tags, picked):
                continue
            if opens_the_text(inp, tags, picked):
                opened = True  # Now only a printed heading can show another run to be it.
                continue
        tagged = set(words)
        kept = [i for i in picked if i in tagged] or words
        confidence = sum(conf[i] for i in kept) / len(kept)
        return text, confidence, _runs_off_input(inp, picked, text)
    return None, None, None


def _printed(inp: TaggerInput, words: Sequence[int]) -> str:
    """The text of ``words`` (in order): runs of neighbours as printed, runs joined by a space."""
    runs: list[str] = []
    start = 0
    for n in range(1, len(words) + 1):
        if n == len(words) or words[n] != words[n - 1] + 1:
            first, last = inp.words[words[start]], inp.words[words[n - 1]]
            runs.append(re.sub(r"\s+", " ", inp.text[first.start : last.end]).strip())
            start = n
    return " ".join(runs).strip()


def _region_start(inp: TaggerInput, i: int) -> int:
    """The first word of word ``i``'s region."""
    region = inp.words[i].region
    while i > 0 and inp.words[i - 1].region == region:
        i -= 1
    return i


def _region_end(inp: TaggerInput, i: int) -> int:
    """One past the last word of word ``i``'s region."""
    region = inp.words[i].region
    while i < len(inp.words) and inp.words[i].region == region:
        i += 1
    return i


def _region_runs(inp: TaggerInput, words: Sequence[int]) -> list[list[int]]:
    """``words`` split where the region changes, in order."""
    runs: list[list[int]] = []
    for i in words:
        if runs and inp.words[runs[-1][-1]].region == inp.words[i].region:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _opening(inp: TaggerInput, i: int, n: int = 6) -> str:
    """The first ``n`` words of word ``i``'s region, as printed."""
    start = _region_start(inp, i)
    return _printed(inp, range(start, min(start + n, _region_end(inp, i))))


# A tagged run that opens mid-region on an unsure B- tag, after only untagged
# words, in a region the layout calls an abstract, began at the region's start:
# the tagger read the region's first words ("Purpose", "This study") as a
# heading or a rubric and cut them off. A head that repeats the abstract's
# own words is a second print of them (a doubled text layer, its glyphs often
# broken), which the tagger was right to leave out. So is a head that prints
# an abstract label after its first word ("Resumen: Contamos ... Abstract:"):
# the region holds two versions, and the tagger read the second.
_MAX_HEAD_START_CONFIDENCE = 0.5
# However sure the tag and whatever the region, an abstract that opens with a
# lower-case word right after a few untagged words of the same sentence
# ("COVID-19 | presented a poignant ...") began with those words.
_MAX_OPENING_WORDS = 12


def _opens_mid_sentence(inp: TaggerInput, start: int, i: int) -> bool:
    """Whether word ``i`` goes on with a short opening that word ``start`` began."""
    return (
        i - start <= _MAX_OPENING_WORDS
        and inp.words[i].text[:1].islower()
        and not any(inp.words[j].text in _SENTENCE_MARKS for j in range(start, i))
    )


def _labels_a_version(inp: TaggerInput, head: Sequence[int]) -> bool:
    """Whether a word of ``head`` after its first is a capitalised abstract label."""
    return any(
        not inp.words[j].text[:1].islower() and _is_heading_word(inp, j, _ABSTRACT_HEADING_RE)
        for j in head[1:]
    )


def _trigrams(inp: TaggerInput, words: Sequence[int]) -> set[tuple[str, ...]]:
    texts = [inp.words[i].text.casefold() for i in words]
    letters = [t for t in texts if any(c.isalnum() for c in t)]
    return {tuple(letters[n : n + 3]) for n in range(len(letters) - 2)}


def _repeats_words(inp: TaggerInput, head: Sequence[int], before: Sequence[int]) -> bool:
    """Whether most of the word triples of ``head`` were printed in ``before`` already."""
    own = _trigrams(inp, head)
    return bool(own) and 2 * len(own & _trigrams(inp, before)) >= len(own)


def _starts_too_late(inp: TaggerInput, start: int, i: int) -> bool:
    """Whether the words before ``i`` belong to it: "Essential tremor (" in front of "ET) is",
    or the label of the first part, "IMPORTANCE"."""
    head = inp.text[inp.words[start].start : inp.words[i].start]
    return head.count("(") > head.count(")") or bool(_PART_LABEL_RE.fullmatch(head.strip()))


def _with_region_head(inp: TaggerInput, tags, conf, words: list[int]) -> list[int]:
    """``words`` with the untagged head of each of their regions the tagger cut off."""
    head: list[int] = []
    for run in _region_runs(inp, words):
        i = run[0]
        start = _region_start(inp, i)
        unsure = (
            (inp.regions[inp.words[i].region].label or "") == "abstract"
            and tags[i].startswith("B-")
            and conf[i] < _MAX_HEAD_START_CONFIDENCE
        )
        if (
            start < i
            and (
                unsure
                or (i == words[0] and _opens_mid_sentence(inp, start, i))
                or (i - start <= _MAX_OPENING_WORDS and _starts_too_late(inp, start, i))
            )
            and all(tags[j] == "O" for j in range(start, i))
            and not _repeats_words(inp, range(start, i), [j for j in words if j < i])
            and not _labels_a_version(inp, range(start, i))
        ):
            head.extend(range(start, i))
    return sorted({*words, *head})


# A version in another language is a region of its own, of an abstract's length.
_MIN_VERSION_WORDS = 15
# A translation is about as long as the version before it, or opens with its
# own label; a short passage in another language after a long abstract (a
# survey item it quotes) is the abstract's own. A second version cut by the end
# of the input still comes to a third of the first.
_MAX_VERSION_RATIO = 3
# More boxes than an abstract is printed in. The text is compared at each of them.
_MAX_VERSION_BOXES = 40


def _word_count(inp: TaggerInput, words: Sequence[int]) -> int:
    return sum(any(c.isalnum() for c in inp.words[i].text) for i in words)


def _before_language_switch(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` up to a region that starts a version in another language or script.

    Parallel abstracts are often tagged as one run when no heading separates
    them (an English abstract under the Portuguese one). As for titles
    (:func:`_second_version_start`), a region whose text reads as another
    language or script than the text before it, both long enough to tell,
    starts the second version, and the version printed first is kept. The
    text from that region on must read as a version: it opens with an
    abstract label, or is not much shorter than the text before it
    (:data:`_MAX_VERSION_RATIO`).
    """
    from bibr.extract.front_matter import _dominant_script, language_from_title

    n = 0
    for run in _region_runs(inp, words)[:_MAX_VERSION_BOXES]:
        n += len(run)
        before, after = words[:n], words[n:]
        lengths = _word_count(inp, before), _word_count(inp, after)
        if min(lengths) < _MIN_VERSION_WORDS:
            continue
        before_text, after_text = _printed(inp, before), _printed(inp, after)
        labelled = bool(_ABSTRACT_LABEL_RE.match(after_text))
        if not labelled and lengths[0] > _MAX_VERSION_RATIO * lengths[1]:
            continue
        for read in (_dominant_script, language_from_title):
            first, other = read(before_text), read(after_text)
            if (
                first
                and other
                and first != other
                and (read is _dominant_script or _opens_in(inp, after, first))
            ):
                return _without_last_heading(inp, before)
    return words


def _without_last_heading(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` without the heading regions at their end: they head what follows.

    A translation has its own title over it, too short to tell its language.
    """
    runs = _region_runs(inp, words)
    while len(runs) > 1 and (inp.regions[inp.words[runs[-1][0]].region].label or "") in (
        "paragraph_title",
        "doc_title",
    ):
        runs.pop()
    return [i for run in runs for i in run]


# How far the tops (and, for a half the layout calls text, the bottoms) of two
# halves of an abstract may differ, as a share of the page's height.
_HALF_SLACK = 0.008


def _beside_each_other(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` with both halves of an abstract set in two columns above the text.

    Reading order runs down the left column first, so the opening of the
    introduction stands between the halves. The tagger then stops after the
    first half or reads the introduction with it. The second half starts at the
    height of the first, in the column beside it, and the first breaks off in
    mid-sentence. More paragraphs can follow in that column.
    """
    runs = _region_runs(inp, words)
    tagged = {inp.words[run[0]].region for run in runs}
    for n, run in enumerate(runs):
        index = inp.words[run[0]].region
        left = inp.regions[index]
        if left.label != "abstract" or (left.text or "").rstrip()[-1:] in _SENTENCE_MARKS:
            continue
        for k in range(index + 1, len(inp.regions)):
            right = inp.regions[k]
            if (
                right.page == left.page
                and right.x0 >= left.x1
                and abs(right.y0 - left.y0) <= _HALF_SLACK
                and (right.label == "abstract" or abs(right.y1 - left.y1) <= _HALF_SLACK)
            ):
                beside = {k}
                for j in range(k + 1, len(inp.regions)):
                    more = inp.regions[j]
                    if more.page != left.page or more.x0 < left.x1:
                        continue
                    if more.label != "abstract" and (
                        j not in tagged or more.y1 > left.y1 + _HALF_SLACK
                    ):
                        break
                    beside.add(j)
                last = max(beside)
                half = [i for i, word in enumerate(inp.words) if word.region in beside]
                after = [i for later in runs[n + 1 :] for i in later if inp.words[i].region > last]
                ended = (inp.regions[last].text or "").rstrip()[-1:] in _SENTENCE_MARKS
                before = [i for earlier in runs[: n + 1] for i in earlier]
                return before + half + ([] if ended else after)
    return words


def _before_keywords(inp: TaggerInput, words: list[int]) -> list[int]:
    """``words`` up to a region that opens with the line of the keywords.

    The tagger sometimes reads an abstract on through the heading "Keywords"
    and the list under it.
    """
    runs = _region_runs(inp, words)
    for n, run in enumerate(runs):
        if n and _KEYWORDS_LINE_RE.match(_opening(inp, run[0])):
            return [i for before in runs[:n] for i in before]
    return words


# The words of a region that tell the language it opens in.
_VERSION_OPENING_WORDS = 8


def _opens_in(inp: TaggerInput, after: Sequence[int], first: str) -> bool:
    """Whether the text ``after`` opens in another language than ``first``.

    A translation is in its language from its first words; a region of the
    abstract that quotes a passage in another language ("Most answered the
    item «¿Con qué ...?»") opens in the abstract's own.
    """
    from bibr.extract.front_matter import language_from_title

    opening = [i for i in after if any(c.isalnum() for c in inp.words[i].text)]
    last = opening[min(_VERSION_OPENING_WORDS, len(opening)) - 1]
    language = language_from_title(_printed(inp, [i for i in after if i <= last]))
    return bool(language) and language != first


# Summaries printed beside the abstract, under their own heading: a journal's
# lay summary or highlights come before or after the abstract proper, and the
# tagger often runs the two together.
_COMPANION_HEADING_RE = re.compile(
    r"^\W*(?:simple\s+summary|plain\s+(?:language|english)\s+summary|lay\s+summary|"
    r"author\s+summary|graphical\s+abstract|research\s+highlights|highlights|"
    r"(?:public\s+)?significance\s+statement|statement\s+of\s+(?:public\s+)?(?:significance|relevance)|"
    r"translational\s+abstract|general\s+(?:scientific|audience)\s+(?:summary|abstract)|"
    r"educational\s+impact\s+and\s+implications\s+statement|"
    r"elife\s+assessment|editor(?:'s|’s)?\s+evaluation|"
    r"public\s+review|impact\s+statement|in\s+brief|paper\s+context)\b",
    re.IGNORECASE,
)
# Boxed summaries; some journals print the same words as a part of the
# abstract, so only a heading region of its own opens a box.
_BOX_HEADING_RE = re.compile(
    r"^\W*(?:key\s+messages|key\s+points|what\s+is\s+already\s+known|what\s+this\s+study\s+adds|"
    r"strengths\s+and\s+limitations\s+of\s+(?:this|the)\s+study|"
    r"take[-\s]home\s+messages?|significance$)\b",
    re.IGNORECASE,
)


# The parts of a "Key Points" box. On the next page they stand under no heading.
_KEY_POINT_RE = re.compile(
    r"^\W*(?:question|findings?|meaning|(?:clinical\s+)?relevance(?:\s+statement)?)\b",
    re.IGNORECASE,
)


def _goes_on_with_key_points(inp: TaggerInput, i: int, words: Sequence[int]) -> bool:
    """Whether word ``i``'s region is a part of a box headed among the regions of ``words``,
    whose heading is none of them."""
    if not _KEY_POINT_RE.match(_opening(inp, i)):
        return False
    read = {inp.words[j].region for j in words}
    return any(
        k not in read and _BOX_HEADING_RE.match(inp.regions[k].text)
        for k in range(min(read), inp.words[i].region)
    )


def _opens_companion(opening: str, heading: bool) -> bool:
    """Whether a region opening with ``opening`` opens a companion summary.

    The heading is printed as one: capitalised, and in a heading region or
    followed by a mark, the region's end or a capitalised word. An abstract
    run on into the next region in mid-sentence ("This study" "highlights the
    need ...") opens with the same word in prose.
    """
    if heading and _BOX_HEADING_RE.match(opening):
        return True
    m = _COMPANION_HEADING_RE.match(opening)
    if not m:
        return False
    matched_text = m.group().lstrip()
    first_alpha = next((c for c in matched_text if c.isalpha()), "")
    if not first_alpha.isupper() and not matched_text.startswith("eLife"):
        return False
    after = opening[m.end() :].lstrip()
    return heading or not after or not after[0].isalnum() or after[0].isupper()


def _abstract_after_companion(inp: TaggerInput, tags, after_region: int) -> list[int]:
    """Words of an explicit ``Abstract`` section printed after a dropped companion
    summary (e.g. eLife's ``eLife Assessment`` box followed by ``Abstract``).

    Once a region that the tagger or the layout reads as abstract was taken, only
    such regions are: MDPI prints the editor, the dates and the keywords below it.
    Elsevier's keywords can stand between the heading and the text.
    """
    n_regions = len(inp.regions)
    words_by_region: dict[int, list[int]] = {}
    for idx, word in enumerate(inp.words):
        if word.region > after_region:
            words_by_region.setdefault(word.region, []).append(idx)
    start_region: int | None = None
    for reg_idx in range(after_region + 1, n_regions):
        reg = inp.regions[reg_idx]
        text = (reg.text or "").strip()
        if not text:
            continue
        if _ABSTRACT_HEADING_RE.fullmatch(text.strip(_TRIM) or "-"):
            start_region = reg_idx + 1
            break
        if _ABSTRACT_LABEL_RE.match(text):
            start_region = reg_idx
            break
    if start_region is None:
        return []
    out: list[int] = []
    seen = False
    for reg_idx in range(start_region, n_regions):
        reg = inp.regions[reg_idx]
        label = reg.label or ""
        if label in _FURNITURE_LABELS:
            continue
        text = (reg.text or "").strip()
        if not text:
            continue
        if out and label in ("doc_title", "paragraph_title"):
            break
        if out and _opens_companion(text, label == "paragraph_title"):
            break
        if _KEYWORDS_LINE_RE.match(text):
            if out:
                break
            seen = True
            continue
        own = words_by_region.get(reg_idx, [])
        abstract = label == "abstract" or any(_field(tags[i]) == "ABSTRACT" for i in own)
        if abstract or not seen:
            out.extend(own)
        seen = seen or abstract
    return out


def _abstract_before_companion(inp: TaggerInput, companion: int) -> list[int]:
    """Words of the ``Abstract`` section that ends at the companion summary in region
    ``companion``, where the tagger took only the summary.

    The notes of the page can stand between its heading and its text.
    """
    for start in range(companion - 1, -1, -1):
        if _ABSTRACT_HEADING_RE.fullmatch((inp.regions[start].text or "").strip(_TRIM) or "-"):
            break
    else:
        return []
    own: set[int] = set()
    for n in range(start + 1, companion):
        region = inp.regions[n]
        if region.label in ("doc_title", "paragraph_title") or _KEYWORDS_LINE_RE.match(
            (region.text or "").strip()
        ):
            break
        if region.label in ("text", "abstract"):
            own.add(n)
    body = [i for i, word in enumerate(inp.words) if word.region in own]
    return body if len(body) >= _MIN_ABSTRACT_WORDS else []


def _without_companions(inp: TaggerInput, tags, words: list[int]) -> list[int]:
    """``words`` without the regions of a companion summary.

    A region that opens with a companion heading (or a box heading, in a region
    the layout calls a heading) starts a summary that is not the abstract; it
    runs until a region that opens with an abstract label. The parts of a box whose
    heading was left untagged are no abstract either. When every region is
    a summary's, look for an explicit ``Abstract`` section right after it or in
    front of it before falling back to the original words.
    """
    kept: list[int] = []
    dropping = False
    last_dropped_region = -1
    for run in _region_runs(inp, words):
        reg_idx = inp.words[run[0]].region
        if _goes_on_with_key_points(inp, run[0], words):
            continue
        opening = _opening(inp, run[0])
        heading = (inp.regions[reg_idx].label or "") == "paragraph_title"
        if _opens_companion(opening, heading):
            dropping = True
            last_dropped_region = max(last_dropped_region, reg_idx)
            continue
        # Also detect when the immediately preceding heading region is a companion heading
        # (e.g. a standalone "eLife Assessment" heading followed by its body paragraph).
        if not dropping and reg_idx > 0:
            prev_reg = inp.regions[reg_idx - 1]
            prev_text = (prev_reg.text or "").strip()
            if prev_text and _opens_companion(
                prev_text, (prev_reg.label or "") in ("paragraph_title", "doc_title")
            ):
                dropping = True
                last_dropped_region = max(last_dropped_region, reg_idx)
                continue
        if dropping and (
            _ABSTRACT_LABEL_RE.match(opening)
            or (
                reg_idx > 0
                and _ABSTRACT_HEADING_RE.fullmatch(
                    (inp.regions[reg_idx - 1].text or "").strip().strip(_TRIM) or "-"
                )
            )
        ):
            dropping = False
        if not dropping:
            kept.extend(run)
        else:
            last_dropped_region = max(last_dropped_region, reg_idx)
    if kept:
        return kept
    if last_dropped_region >= 0:
        first = inp.words[words[0]].region
        return (
            _abstract_after_companion(inp, tags, last_dropped_region)
            or _abstract_before_companion(inp, first)
            or words
        )
    return words


# The marks that close a sentence. The tagger leaves the full stop after an
# abstract's last word untagged nearly always, and the one between two of its
# runs as often ("... along the river. The reeds ...").
_SENTENCE_MARKS = frozenset({".", "?", "!", "。", "．"})
# What can stand between the last word and that mark: "(Study 2).", "15%.", "“reeds”.".
_CLOSERS = frozenset({")", "]", "}", "”", "’", '"', "'", "»", "%", "+", "°"})
# How many words at the end of a box the tagger can leave out ("... population. Geographic").
_MAX_LOST_WORDS = 3


def _with_closing_marks(inp: TaggerInput, tags, words: list[int]) -> list[int]:
    """``words`` with the untagged marks printed right after each of their runs: the brackets,
    quotation marks and percent signs that close it, and the mark that ends the sentence.
    A run that goes on in another box also keeps the last few words of its own."""
    picked = set(words)
    marks: set[int] = set()
    ends: dict[int, int] = {}
    for i in words:
        j = i + 1
        if j in picked:
            continue
        region = inp.words[i].region
        if region not in ends:
            ends[region] = _region_end(inp, i)
        end = ends[region]
        rest = range(j, end)
        if (
            i != words[-1]
            and len(rest) <= _MAX_LOST_WORDS
            and all(k in picked or tags[k] == "O" for k in rest)
        ):
            marks.update(rest)
            continue
        while j < end and j not in picked and tags[j] == "O" and inp.words[j].text in _CLOSERS:
            j += 1
        if j < end and j not in picked and tags[j] == "O" and inp.words[j].text in _SENTENCE_MARKS:
            j += 1
        marks.update(range(i + 1, j))
    return sorted(picked | marks)


# The page furniture and notes that may follow an abstract cut by the end of
# the input: a later region of any other kind holds the paper's next text.
_FURNITURE_LABELS = frozenset(
    {"header", "footer", "footnote", "number", "vision_footnote", "aside_text"}
)


def _continued_column(inp: TaggerInput, tags, words: list[int]) -> list[int]:
    """Follow a wide abstract column across a page break, past a narrow sidebar.

    The tagger can read the publisher's licence and disclosure sidebar into
    the middle of the abstract, or stop at the first item of a bulleted list.
    Require the same column at the top of the next page in both cases.
    """
    if len(words) < _MIN_ABSTRACT_WORDS:
        return words
    regions = inp.regions
    page = regions[inp.words[words[0]].region].page
    if page == regions[-1].page:
        return words
    tagged = {inp.words[i].region for i in words}
    last = max(i for i in tagged if regions[i].page == page)
    col = regions[last]
    if col.label not in ("text", "abstract") or col.y1 < 0.6 or col.x1 - col.x0 < 0.5:
        return words

    def aligned(row):
        return (
            row.label in ("text", "abstract")
            and abs(row.x0 - col.x0) < 0.02
            and abs(row.x1 - col.x1) < 0.05
        )

    for start in range(last + 1, len(regions)):
        row = regions[start]
        if row.label in ("doc_title", "paragraph_title"):
            return words
        if row.label not in _FURNITURE_LABELS and row.x1 > col.x0:
            break
    else:
        return words
    if row.page != page + 1 or row.y0 > 0.2 or not aligned(row):
        return words
    if start in tagged:
        if any(
            re.match(
                r"^(?:data availability|funding|competing interests|copyright)\b", r.text, re.I
            )
            for r in regions[last + 1 : start]
            if r.x1 <= col.x0
        ):
            return [i for i in words if not last < inp.words[i].region < start]
        return words

    # Read untagged lines only when bullet markers repeat on both sides
    # of the break and a body heading explicitly ends the column.
    if (
        last != max(tagged)
        or _region_end(inp, words[-1]) != words[-1] + 1
        or not all(re.match(r"^[-•]\s", r.text) for r in (col, row))
        or col.text.strip("-• ") == row.text.strip("-• ")
    ):
        return words
    for end in range(start, len(regions)):
        row = regions[end]
        if row.label == "paragraph_title" and row.y0 < 0.4:
            extra = [i for i, w in enumerate(inp.words) if start <= w.region < end]
            if (
                extra
                and inp.words[extra[-1]].text in _SENTENCE_MARKS
                and all(tags[i] == "O" for i in extra)
            ):
                return words + extra
            break
        if not aligned(row) or (end > start and row.y0 - regions[end - 1].y1 > 0.025):
            break
    return words


# An abstract with labelled parts ("Methods: ...", or "Methods We ..." where the label
# is a line of its own) ends with one of the second kind.
_PART_LABEL_END = r"\b(?:[^.:]{0,40}:|\s+(?-i:[A-Z]))"
_ABSTRACT_PART_RE = re.compile(
    r"(?:^|[.?!]\s+)(?:background|context|introduction|importance|rationale|objectives?|aims?|"
    r"purpose|goals?|(?:study\s+)?design|setting|patients|participants|(?:materials?\s+and\s+)?methods?|"
    r"results?|findings?)" + _PART_LABEL_END,
    re.IGNORECASE,
)
_ABSTRACT_LAST_PART_RE = re.compile(
    r"(?:^|[.?!]\s+)(?:(?:\w+\s+)?(?:conclusions?|interpretations?|discussion|summary|significance|"
    r"relevance|implications?|impact|meaning|contributions?)|funding|(?:trial\s+)?registration|"
    r"level\s+of\s+evidence|key\s?words?)" + _PART_LABEL_END,
    re.IGNORECASE,
)


def _runs_off_input(inp: TaggerInput, words: list[int], text: str) -> int | None:
    """The page the abstract runs off the input on, else ``None``.

    An unfinished abstract that ends its region and is followed only by page
    furniture on the input's last page goes on past the pages the tagger read.
    It is unfinished when its last word closes no sentence, or when it has
    labelled parts without the one such an abstract ends with.
    """
    last = words[-1]
    # The tagger can leave out the comma or the bracket the page breaks at.
    end = [word.text for word in inp.words[last : _region_end(inp, last)]]
    if re.search(r"\w", "".join(end[1:])):
        return None
    if any(mark in _SENTENCE_MARKS for mark in end) and (
        not _ABSTRACT_PART_RE.search(text) or _ABSTRACT_LAST_PART_RE.search(text)
    ):
        return None
    region = inp.words[last].region
    if any((r.label or "") not in _FURNITURE_LABELS for r in inp.regions[region + 1 :]):
        return None
    page = inp.regions[region].page
    return page if page == max(r.page for r in inp.regions) else None


_ABSTRACT_LABEL_RE = re.compile(
    rf"^\W*(?:{_ABSTRACT_WORDS})\b(?P<mark>\s*(?:[]】］〕]?\s*[:.：–—]|[]】］〕]|-(?!\w)))?\s*",
    re.IGNORECASE,
)


def _strip_abstract_label(text: str, *, bare: bool = True) -> str:
    """``text`` without the "Abstract" label it opens with.

    A label is punctuated ("Abstract:", "Resumo."), in brackets ("【摘要】"), set in
    capitals ("SUMMARY") or, where it may stand ``bare`` (:func:`_may_open_with_label`),
    followed by a capitalised word ("Abstract Background"); an opening word
    in prose ("Summary statistics of ...") stays.
    """
    m = _ABSTRACT_LABEL_RE.match(text)
    if not m:
        return text
    label, rest = text[: m.end()].strip(), text[m.end() :]
    if m.group("mark") or label.isupper() or (bare and rest[:1].isupper()):
        return rest.strip()
    return text


def _may_open_with_label(inp: TaggerInput, words: Sequence[int]) -> bool:
    """Whether the abstract ``words`` may open with a label that is not punctuated.

    Only where its first word opens a region that no heading region printing
    the label comes right before: under its "Abstract" heading, an abstract
    opening "Abstract Meaning Representation (AMR) is ..." starts with a term.
    """
    first = words[0]
    if _region_start(inp, first) != first:
        return False
    if first == 0:
        return True
    above = range(_region_start(inp, first - 1), first)
    return not _ABSTRACT_HEADING_RE.match(_printed(inp, above).strip(_TRIM) or "-")


# What a region the layout calls an abstract may carry and still be untagged
# text: the furniture and the citation line set into its column.
_LAYOUT_ABSTRACT_FIELDS = frozenset(
    {None, "FURNITURE", "VOLUME", "ISSUE", "PAGES", "DATE", "JOURNAL", "DOI"}
)


def _is_heading_word(inp: TaggerInput, i: int, heading: re.Pattern[str]) -> bool:
    return bool(heading.match(inp.words[i].text.strip(_TRIM) or "-"))


def _layout_abstract(inp: TaggerInput, tags) -> list[int] | None:
    """The words of a region the layout calls an abstract, when none was tagged.

    The tagger misses an abstract printed in a layout it rarely saw. The
    layout's label alone also falls on a cover note or an opening paragraph,
    so the region must read as an abstract too: it opens with an abstract
    heading, follows a region that is only that heading, or is followed by a
    keywords line. The heading is not part of the text.
    """
    runs = _region_runs(inp, range(len(inp.words)))
    for k, run in enumerate(runs):
        if (inp.regions[inp.words[run[0]].region].label or "") != "abstract":
            continue
        if any(_field(tags[i]) not in _LAYOUT_ABSTRACT_FIELDS for i in run):
            continue
        headed = _is_heading_word(inp, run[0], _ABSTRACT_HEADING_RE)
        after_heading = k > 0 and bool(
            _ABSTRACT_HEADING_RE.match(_printed(inp, runs[k - 1]).strip(_TRIM) or "-")
        )
        following = runs[k + 1] if k + 1 < len(runs) else []
        before_keywords = bool(following) and (
            any(_field(tags[i]) == "KEYWORD" for i in following)
            or _is_heading_word(inp, following[0], _KEYWORD_HEADING_RE)
        )
        if not (headed or after_heading or before_keywords):
            continue
        body = run[1:] if headed else run
        while body and not inp.words[body[0]].text.strip(_TRIM):
            body = body[1:]
        if len(body) >= _MIN_ABSTRACT_WORDS:
            return body
    return None


def _keywords(spans: list[Span], tags, inp: TaggerInput, *, rules: bool = False) -> list[str]:
    """The keywords of the list printed first; parallel-language lists are not joined.

    With ``rules`` a keyword is closed over the ")" the tagger left outside it.
    """
    groups = _clusters(spans, tags, inp, "KEYWORD", heading=_KEYWORD_HEADING_RE)
    return [
        k
        for span in (groups[0] if groups else [])
        if (k := _clean(_closed_text(span, tags, inp) if rules else span.text))
    ]


def _closed_text(span: Span, tags, inp: TaggerInput) -> str:
    """The span's text, closed over the ")" words the tagger left just after it.

    The model ends a keyword before the parenthesis that closes its
    abbreviation ("non-small cell lung cancer (NSCLC" then ")"). Only a ")" the
    paper prints directly after the span, in its region and in no field, is
    taken, and only for as many "(" as the span leaves open.
    """
    text = span.text
    last = span.words[-1]
    while text.count("(") > text.count(")"):
        last += 1
        if (
            last >= len(inp.words)
            or inp.words[last].text != ")"
            or inp.words[last].region != inp.words[span.words[-1]].region
            or _field(tags[last]) not in (None, "FURNITURE")
        ):
            break
        text += ")"
    return text


@dataclass
class _Author:
    given: list[Span] = field(default_factory=list)
    family: list[Span] = field(default_factory=list)
    first_word: int = 0
    last_word: int = 0
    marks: list[str] = field(default_factory=list)
    #: A mark is the last letter of the name, which no print shows as raised.
    guessed_mark: bool = False
    affiliation: str = ""
    email: str | None = None
    orcid: str | None = None
    corresponding: bool = False


def _incomplete_name(author: _Author) -> bool:
    """A person with a given or a family name missing; group authors excepted."""
    if author.given and author.family:
        return False
    parts = author.family or author.given
    return not any(_COLLECTIVE_RE.search(s.text) for s in parts)


def _is_publisher(author: _Author) -> bool:
    """Whether the whole name is a publisher's, tagged as a person by its logo."""
    return _fold(" ".join(s.text for s in (*author.given, *author.family))) in _PUBLISHER_NAMES


def _untagged_byline_words(inp: TaggerInput, tags, lo: int, hi: int) -> bool:
    """Whether a capitalised word between the first and last author is in no
    field: a name the tagger dropped from the list."""
    for i in range(lo, hi + 1):
        if _field(tags[i]) is not None:
            continue
        text = inp.words[i].text
        if text[:1].isupper() and text.casefold().strip(".") not in _BYLINE_FILLERS:
            return True
    return False


def _glued_key(name: str, letters: set[str], romans: set[str]) -> str | None:
    """The affiliation key OCR glued to the end of ``name``, if one is."""
    for key in sorted(romans, key=len, reverse=True):
        stem = name[: -len(key)]
        # "LimaII" splits at the case change; all capitals ("LIMAII") only on
        # a key of two or more numerals, so "GANDHI" keeps its "I".
        if (
            name.endswith(key)
            and len(stem) >= 2
            and stem[-1].isalpha()
            and (stem[-1].islower() or len(key) >= 2)
        ):
            return key
    key = name[-1:]
    # A capital key only after a small letter: "TessA" splits, "COSTAA" does not.
    if (
        key in letters
        and len(name) >= 3
        and name[-2].isalpha()
        and (key.islower() or name[-2].islower())
    ):
        return key
    return None


def _printed_letter_keys(inp: TaggerInput, tags) -> set[str]:
    """Letters "a"-"h" the print keys an affiliation with, wherever the model left one.

    Besides the letters it tagged as marks: a lower-case letter alone at the
    start of a line that goes on with an affiliation ("a Department of X"
    with the "a" untagged), and a letter glued to the line's first word
    ("aComputational Science"). A glued word is taken only where it opens a
    line the model did not read as a name or a title, and only when that line
    reads as an affiliation or a second one opens with another letter:
    "eHealth" in a title and the "eLife" of a running head key nothing.

    Also the letters of a run of keys through the affiliation block
    (:func:`_key_chain`) and capitals printed alone in the byline
    (:func:`_capital_keys`).
    """
    letters: set[str] = set()
    keyed: list[tuple[str, bool]] = []
    words = inp.words
    for i, word in enumerate(words):
        starts_line = i == 0 or words[i - 1].region != word.region
        if _LETTER_KEY_RE.fullmatch(word.text):
            if _field(tags[i]) == "AFF_MARK" or (
                starts_line and i + 1 < len(words) and tags[i + 1] == "B-AFFILIATION"
            ):
                letters.add(word.text)
        elif _LETTER_KEY_RE.fullmatch(_keyed_word_letter(word.text) or "") and _opens_keyed_line(
            tags, i, starts_line
        ):
            keyed.append((word.text[0], _keyed_line_reads_as_affiliation(inp, tags, i)))
    if len({letter for letter, _ in keyed}) >= _MIN_KEYED_LINES:
        letters.update(letter for letter, _ in keyed)
    else:
        letters.update(letter for letter, reads in keyed if reads)
    return letters | _key_chain(inp, tags) | _capital_keys(inp, tags)


def _keyed_word_letter(text: str) -> str | None:
    """The key of a word that opens with one glued on: "a" of "aUniversité"."""
    m = _KEYED_WORD_RE.fullmatch(text)
    if m is None or not m[2][0].isupper() or not m[2][1:].islower():
        return None
    return m[1]


def _key_on_first_word(text: str) -> str | None:
    """The key on an address's first word, which can be all capitals: "b" of "bIRCCS"."""
    capitals = _KEYED_CAPITALS_RE.fullmatch(text)
    return capitals[1] if capitals else _keyed_word_letter(text)


def _key_chain(inp: TaggerInput, tags) -> set[str]:
    """Letters the affiliation block prints as a rising run of keys, however tagged.

    The model often tags one affiliation's key, or none, and runs the block
    together: "a Univ A, USA bDept B, USA c Univ C". The letters themselves show
    what they are by keying the block in order, where a lone "a" or an "eHealth"
    shows nothing. Only a region with an affiliation in it counts, or a line that
    opens with the key and reads as one; one letter may be skipped, for a key OCR
    damaged, and the skipped letter is a key too.
    """
    words = inp.words
    block = {w.region for i, w in enumerate(words) if _field(tags[i]) in _AFFILIATION_FIELDS}
    chain: list[str] = []
    for i, word in enumerate(words):
        if _field(tags[i]) not in (None, *_AFFILIATION_FIELDS):
            continue
        if not (
            word.region in block
            or (_opens_region(inp, i) and _keyed_line_reads_as_affiliation(inp, tags, i))
        ):
            continue
        if _LONE_LETTER_RE.fullmatch(word.text):
            follows = i + 1 < len(words) and words[i + 1].region == word.region
            letter = word.text if follows and words[i + 1].text[:1].isupper() else None
        else:
            letter = _key_on_first_word(word.text)
        if letter is None:
            continue
        expected = ord(chain[-1]) + 1 if chain else ord("a")
        if ord(letter) in (expected, expected + 1):
            chain.append(letter)
    if len(chain) < _MIN_KEYED_LINES:
        return set()
    return {chr(c) for c in range(ord("a"), ord(chain[-1]) + 1)}


def _opens_region(inp: TaggerInput, i: int) -> bool:
    """Whether only symbols come before word ``i`` in its region (a footnote's "*")."""
    words = inp.words
    j = i - 1
    while j >= 0 and words[j].region == words[i].region:
        if any(c.isalnum() for c in words[j].text):
            return False
        j -= 1
    return True


def _capital_keys(inp: TaggerInput, tags) -> set[str]:
    """Capitals the byline prints alone as keys: the "A" of "Cindy Eng, A"."""
    words = inp.words
    return {
        words[i].text
        for i in range(2, len(words))
        if _CAPITAL_KEY_RE.fullmatch(words[i].text)
        and _field(tags[i]) in (None, "AUTHOR_MARK")
        and words[i - 1].text == ","
        and _field(tags[i - 2]) == "FAMILY"
        and words[i].region == words[i - 2].region
    }


def _opens_keyed_line(tags, i: int, starts_line: bool) -> bool:
    """Whether the word at ``i`` can be an affiliation line's first word, key glued on.

    Its own tag leaves it outside every field but an affiliation's start or a
    mark: a word inside a title, a name, a keyword or an affiliation's text is
    not the head of a line. Away from a region's start it is also untagged and
    follows a tagged word (the name or the affiliation before it).
    """
    if tags[i] not in ("O", "B-AFFILIATION", "B-AFF_MARK"):
        return False
    return starts_line or (tags[i] == "O" and tags[i - 1] != "O")


def _keyed_line_reads_as_affiliation(inp: TaggerInput, tags, i: int) -> bool:
    """Whether the line a glued key opens goes on as an affiliation."""
    words = inp.words
    if i + 1 < len(words) and _field(tags[i + 1]) == "AFFILIATION":
        return True
    last = i
    while last + 1 < len(words) and words[last + 1].region == words[i].region:
        last += 1
    # From the word's second letter on: the key is no part of the institution's name.
    return bool(_INSTITUTION_RE.search(inp.text[words[i].start + 1 : words[last].end]))


def _degree_word(text: str) -> bool:
    """A postnominal in a comma-separated credential list, as in "MSc, MD, FRCP".

    Capitals and small letters mixed count only as spelled here: "McDonald" and
    "DeWitt" are surnames.
    """
    return (
        text in _MIXED_CASE_DEGREES
        or _ROYAL_COLLEGE_RE.fullmatch(text) is not None
        or (2 <= len(text) <= 8 and text.isalpha() and text.isupper())
    )


def _dotted_degree(inp: TaggerInput, zone: Sequence[int]) -> int:
    """How many of the words in ``zone`` are a degree printed with full stops: 4 of "Ph.D.1,3"."""
    words = inp.words
    letters, n = "", 0
    while (
        n < len(zone)
        and words[zone[n]].text.isalpha()
        and (n == 0 or words[zone[n - 1]].end == words[zone[n]].start)
    ):
        letters += words[zone[n]].text
        n += 1
        if n == len(zone) or words[zone[n]].text != ".":
            break
        n += 1
    return n if _degree_word(letters) else 0


def _credential_after(before: str, text: str) -> bool:
    """Whether ``text`` is a degree or a trainee's post, ``before`` the word in front of it."""
    if before == ",":
        return _degree_word(text) or text in _TRAINEE_KINDS
    return before in _TRAINEE_KINDS and text in _TRAINEE_POSTS


@lru_cache(maxsize=8)
def _raised_print(styled: str, text: str) -> tuple[str, tuple[bool, ...]] | None:
    """A region's characters without the spaces, and which are raised.

    The tagger input flattens line breaks. None unless all non-space characters
    of the PDF styles match the text in order, including punctuation.
    """
    from bibr.utils.inline_markup import SUP, parse

    plain, styles = parse(styled)
    compact = "".join(plain.split())
    if compact != "".join(text.split()):
        return None
    return compact, tuple(
        bool(mask & SUP) for ch, mask in zip(plain, styles, strict=True) if not ch.isspace()
    )


def _separate_raised_letter(inp: TaggerInput, index: int) -> bool:
    """Distinguish "Silva,<sup>b</sup>" from "Silv<sup>a,b</sup>".

    The word is one letter or a run ("Silva,<sup>bc</sup>"), and symbols may stand
    before it ("Silva,†<sup>b</sup>", "Silva *<sup>b</sup>").
    """
    word = inp.words[index]
    region = inp.regions[word.region]
    if (
        not isinstance(region.styled, str)
        or "<sup>" not in region.styled
        or not re.fullmatch(r"[a-z]{1,3}", unicodedata.normalize("NFKC", word.text))
        or (printed := _raised_print(region.styled, region.text)) is None
    ):
        return False
    compact, raised = printed
    start = inp.text.rfind("\n", 0, word.start) + 1
    pos = len("".join(inp.text[start : word.start].split()))
    end = pos + len(word.text)
    if compact[pos:end] != word.text or not all(raised[pos:end]):
        return False
    before = pos - 1
    while before >= 0 and (compact[before] == "," or compact[before] in _SYMBOL_MARKS):
        before -= 1
    return before >= 0 and not raised[before]


def _raised(inp: TaggerInput, index: int) -> list[bool]:
    """Which characters of a word stand raised: "a" of "Vega<sup>a</sup>" and of "Vegaᵃ"."""
    word = inp.words[index]
    raised = [unicodedata.decomposition(ch).startswith("<super>") for ch in word.text]
    region = inp.regions[word.region]
    if (
        isinstance(region.styled, str)
        and "<sup>" in region.styled
        and (printed := _raised_print(region.styled, region.text)) is not None
    ):
        compact, styles = printed
        start = inp.text.rfind("\n", 0, word.start) + 1
        pos = len("".join(inp.text[start : word.start].split()))
        end = pos + len(word.text)
        if compact[pos:end] == word.text:
            raised = [a or b for a, b in zip(raised, styles[pos:end], strict=True)]
    return raised


def _raised_letters_behind(inp: TaggerInput, index: int) -> str:
    """The raised letters a word ends with.

    Print raises a key behind a name and never the name's own last letters, so
    these are keys whether or not an affiliation with such a key was found.
    """
    word = inp.words[index]
    raised = _raised(inp, index)
    first = len(raised)
    while first and raised[first - 1]:
        first -= 1
    letters = unicodedata.normalize("NFKC", word.text[first:])
    return letters if first >= 2 and re.fullmatch(r"[a-z]{1,3}", letters) else ""


def _keys_stand_apart(inp: TaggerInput, tags, last_word: int, key: str) -> bool:
    """Whether the keys printed after a name show its last letter is its own.

    "Silva a", "Silva ᵇ" and "Silva, a" print the key apart from the name, and
    so does "Silva *,b", a run of marks set off by a space that holds a letter.
    "Vegaa, b" is the run "a, b" with its first letter glued on, so a higher
    letter says nothing, and neither does a symbol alone ("Morna *"), unless the
    letters are raised and the end of the name is not ("Silva,bc", "Silva,†b").
    """
    words = inp.words
    region = words[last_word].region
    following = [
        words[i]
        for i in range(last_word + 1, min(last_word + 3, len(words)))
        if words[i].region == region and _field(tags[i]) != "GIVEN"
    ]
    if not following:
        return False
    if _letter_key(following[0].text) is not None:
        return True
    # "Silva, MD,b" and "Silva, MDb": any keys follow the credentials.
    # The "a" of Silva is part of the name even if affiliation a exists.
    if len(following) == 2 and following[0].text == ",":
        degree = following[1].text
        if _degree_word(degree) or (_letter_key(degree[-1:]) and _degree_word(degree[:-1])):
            return True
    if (
        len(following) == 2
        and following[0].text == ","
        and (letter := _letter_key(following[1].text)) is not None
        and (letter <= key or _separate_raised_letter(inp, last_word + 2))
    ):
        return True
    set_off = following[0].start > words[last_word].end
    for i in range(last_word + 1, len(words)):
        word = words[i]
        if word.region != region or not (word.text == "," or _is_symbol_mark(word.text)):
            return word.region == region and (
                (set_off and _letter_key(word.text) is not None) or _separate_raised_letter(inp, i)
            )
    return False


def _letter_key(text: str) -> str | None:
    """*text* as a lone small letter, superscript forms included ("ᵇ" is "b")."""
    letter = unicodedata.normalize("NFKC", text)
    return letter if _LONE_LETTER_RE.fullmatch(letter) else None


def _is_symbol_mark(text: str) -> bool:
    return len(text) == 1 and not unicodedata.normalize("NFKC", text).isalnum()


def _glue_is_ruled_out(author: _Author, key: str, *, runs: bool) -> bool:
    """Whether the author's own marks rule a glued ``key`` out.

    A mark of any kind does, without ``runs``. With them a symbol ("Vegaa*") says
    nothing about a letter, and neither does a higher letter ("Vegaa,b" read as
    "a" glued and "b" tagged); a digit or numeral shows how this paper keys.
    """
    if not runs:
        return bool(author.marks)
    return any(m.isalnum() and not (_LONE_LETTER_RE.fullmatch(m) and m > key) for m in author.marks)


def _letters_shown_before(inp: TaggerInput, tags, authors: list[_Author], pos: int) -> set[str]:
    """Letter keys the byline has already shown when it reaches author ``pos``."""
    shown = {m for a in authors[:pos] for m in a.marks if _LONE_LETTER_RE.fullmatch(m)}
    if pos:
        for i in range(authors[0].first_word, authors[pos].first_word):
            if _field(tags[i]) is None and _LONE_LETTER_RE.fullmatch(inp.words[i].text):
                shown.add(inp.words[i].text)
    return shown


def _unglue_letter_keys(
    authors: list[_Author],
    by_mark: dict[str, str],
    printed_letters: Collection[str] = (),
    *,
    inp: TaggerInput | None = None,
    tags=None,
) -> None:
    """Split a superscript letter or numeral key OCR glued to a family name.

    On a paper whose affiliations are keyed "a", "b", ... (or "I", "II", ...),
    an author with no mark of their own whose family name ends in one of
    those keys printed it as a superscript: "Vegaa" is "Vega" keyed "a",
    "LIMAII" is "LIMA" keyed "II".

    ``printed_letters`` are letter keys the print shows that no affiliation
    was tagged behind (see :func:`_printed_letter_keys`).

    With ``inp`` and ``tags`` (the front-matter rules), a list of letter keys
    ("a,b") glues on as a run, taken from the end while the letters rise and
    the name keeps four letters or more, at most three. Keys are lettered in
    the order the byline first shows them, so a lower letter comes off only if
    the byline has not shown it yet: "Riosab" opening a byline is "Rios" keyed
    "a" and "b", while "Moreirab" after a name keyed "a" only loses its "b".
    "Sarab" is too short to lose more than its "b", and "Costaa" its last "a".
    A name whose keys the print sets apart keeps its letters.
    """
    runs = inp is not None
    letters = {key for key in by_mark if len(key) == 1 and key.islower()} | set(printed_letters)
    romans = {key for key in by_mark if _ROMAN_KEY_RE.fullmatch(key)}
    for pos, author in enumerate(authors):
        if not author.family:
            continue
        last = author.family[-1]
        if inp is not None and (raised := _raised_letters_behind(inp, last.words[-1])):
            author.family[-1] = replace(last, text=last.text[: -len(raised)])
            author.marks = [*raised, *(mark for mark in author.marks if mark not in raised)]
            continue
        if not letters and not romans:
            continue
        key = _glued_key(last.text, letters, romans)
        if key is None or _glue_is_ruled_out(author, key, runs=runs):
            continue
        if inp is not None and _keys_stand_apart(inp, tags, last.words[-1], key):
            continue
        shown = _letters_shown_before(inp, tags, authors, pos) if inp is not None else set()
        keys, stem = [key], last.text[: -len(key)]
        while (
            runs
            and len(key) == 1
            and len(keys) < _MAX_GLUED_LETTERS
            and len(stem) > _MIN_RUN_NAME_LETTERS
            and stem[-1] in letters
            and stem[-1] < keys[0]
            and stem[-1] not in shown
            and stem[-2].isalpha()
        ):
            keys.insert(0, stem[-1])
            stem = stem[:-1]
        author.family[-1] = replace(last, text=stem)
        author.marks = [*keys, *author.marks]
        author.guessed_mark = True


def _printed_key(text: str) -> str | None:
    """*text* as a key printed alone: a small letter or a number, superscripts included."""
    key = unicodedata.normalize("NFKC", text)
    return key if _LONE_LETTER_RE.fullmatch(key) or _NUMBER_KEY_RE.fullmatch(key) else None


# A note about the work of its authors, not about where they are.
_EQUAL_NOTE_RE = re.compile(
    r"\bcontribut\w*\s+equally|\bequal(?:ly)?\s+contribut|\b(?:shared|joint|co-?)\s?first\s+author",
    re.IGNORECASE,
)
_KEY_LIST_SEPARATORS = frozenset({",", "-", "–", "—", "and", "&"})
# The longest part of a degree behind a name ("MBBS", "FRCPC").
_MAX_DEGREE_LETTERS = 5
_GLUED_DIGIT_KEY_PREFIX_RE = re.compile(
    r"^([1-9]\d?(?:\s*[-–—,]\s*[1-9]\d?)*)([A-ZÀ-Þ][^\W\d_]{3,})$"
)


def _split_glued_digit_keys(token: str) -> tuple[list[str], str] | None:
    """Split a leading numeric key or key range glued onto an institution word ('1-2Widyatama')."""
    m = _GLUED_DIGIT_KEY_PREFIX_RE.fullmatch(token)
    if m is None:
        return None
    parts = re.findall(r"\d+|[-–—,]", m.group(1))
    keys = _mark_keys(parts)
    return (keys, m.group(2)) if keys else None


def _keys_the_address(inp: TaggerInput, tags, i: int) -> bool:
    """Whether the number at word ``i`` is the next address's: "Bea Till. ¹Department of X".

    Behind a name and set off from the address it is the name's: "Bea Till¹ Department of X".
    """
    words = inp.words
    return (
        i + 1 < len(words)
        and words[i + 1].region == words[i].region
        and _field(tags[i + 1]) == "AFFILIATION"
        and not (i > 0 and words[i - 1].end == words[i].start and words[i].end < words[i + 1].start)
    )


def _note_key(inp: TaggerInput, tags, start: int) -> str | None:
    """The raised number that keys the address which starts at word ``start`` inside a block.

    It stands right in front of the address ("Bea Till. ¹Department of X"), or it opens the
    note and the name stands between the two ("¹Ada Kell (ada@west.edu), Department of X").
    """
    words = inp.words
    first = start
    while first and words[first - 1].region == words[start].region:
        first -= 1
        if _field(tags[first]) == "AFFILIATION":
            return None

    def raised_number(i: int) -> bool:
        return (_printed_key(words[i].text) or "").isdigit() and all(_raised(inp, i))

    if (
        first < start
        and tags[start - 1] == "O"
        and raised_number(start - 1)
        and _keys_the_address(inp, tags, start - 1)
    ):
        return _printed_key(words[start - 1].text)
    # "¹Equal contribution. ²Correspondence: Department of X", "¹Equal contribution. *Corresponding
    # author at: Department of X": a second note begins between them.
    if (
        tags[first] != "O"
        or not raised_number(first)
        or any(raised_number(i) or words[i].text in _SYMBOL_MARKS for i in range(first + 1, start))
        or _EQUAL_NOTE_RE.search(inp.text[words[first].end : words[start].start])
    ):
        return None
    return _printed_key(words[first].text)


def _untagged_line_keys(
    inp: TaggerInput, tags, unmarked: list[tuple[int, str]]
) -> dict[str, tuple[int, str]]:
    """Unmarked affiliations by the key the print sets in front of them.

    "a Department of X" with the "a" left untagged, also printed "1. Department"
    or "1) Department", or ranges/lists like "1, 2 Department" / "1-2 Department".
    The affiliation follows the key directly, and the key opens the line or
    follows a tagged word (a name, a mark, the affiliation before it): a number
    inside untagged prose keys nothing. Only a raised number that opens a note
    keys the first address in it wherever that stands (:func:`_note_key`).
    """
    words = inp.words
    keyed: dict[str, tuple[int, str]] = {}
    for start, text in unmarked:
        region = words[start].region
        i = start - 1
        if i > 0 and tags[i] == "O" and words[i].text in _KEY_CLOSERS and words[i].region == region:
            i -= 1
        if i < 0 or tags[i] != "O" or words[i].region != region:
            continue
        keys: list[str] = []
        head = i
        key = _printed_key(words[i].text)
        if key is not None:
            raw_tokens = [words[i].text]
            is_num = key.isdigit()
            j = i - 1
            while j - 1 >= 0 and words[j].region == region and tags[j] == "O":
                sep = words[j].text
                prev_tok = words[j - 1].text
                prev_key = _printed_key(prev_tok)
                if (
                    sep in _KEY_LIST_SEPARATORS
                    and words[j - 1].region == region
                    and tags[j - 1] == "O"
                    and prev_key is not None
                    and prev_key.isdigit() == is_num
                ):
                    raw_tokens = [prev_tok, sep, *raw_tokens]
                    head = j - 1
                    j -= 2
                else:
                    break
            keys = _mark_keys(raw_tokens)
        elif _opens_region(inp, i) or (i and _field(tags[i - 1]) == "AFFILIATION"):
            # The tagger can leave the entire first word out of a span:
            # "aDepartment [of Biology, ...]" or "1-2Widyatama ...", also right behind
            # the address before it: "[..., New Zealand] bDepartment [of Physics, ...]".
            letter = _key_on_first_word(words[i].text)
            if letter:
                keys = [letter]
                text = f"{words[i].text[1:]} {text}"
            elif glued := _split_glued_digit_keys(words[i].text):
                keys, word_rest = glued
                text = f"{word_rest} {text}"
        if not keys:
            continue
        follows_tagged = head > 0 and tags[head - 1] != "O" and words[head - 1].region == region
        # A sentence stop between two addresses can sit outside both
        # spans, e.g. "1) West University. 2) East University".
        follows_address = (
            head >= 2
            and keys[0].isdigit()
            and words[head - 1].text in (".", ";")
            and words[head - 2].region == region
            and _field(tags[head - 2]) == "AFFILIATION"
        )
        if (
            follows_tagged
            or follows_address
            or _opens_region(inp, head)
            or (keys[0].isalpha() and _separate_raised_letter(inp, head))
        ):
            for k in keys:
                keyed.setdefault(k, (start, text))
    found = {start for start, _ in keyed.values()}
    for start, text in unmarked:
        if start not in found and (key := _note_key(inp, tags, start)):
            keyed.setdefault(key, (start, text))
    return keyed


_MAX_WORDS_IN_BRACKETS = 20


def _behind_brackets(inp: TaggerInput, i: int, stop: int) -> int:
    """The word behind the words in brackets that open at *i*, or *i* where none do.

    "Ada Kell (Norland Nation),1": the key behind what the author belongs to is the author's.
    In "Ada Kell (1)" the brackets hold the key itself.
    """
    if i >= stop or inp.words[i].text != "(":
        return i
    end = min(stop, i + _MAX_WORDS_IN_BRACKETS)
    close = next((j for j in range(i, end) if inp.words[j].text == ")"), i)
    inside = [inp.words[j].text for j in range(i, close)]
    return close + 1 if any(len(word) > 2 and word.isalpha() for word in inside) else i


def _read_untagged_marks(
    authors: list[_Author], inp: TaggerInput, tags, keys: Collection[str]
) -> None:
    """Give an author the affiliation keys printed after their name and left untagged.

    "Tana , b , d , e" where the model tagged the name alone, or one key of
    several. A word counts only if it is one of ``keys``, the keys this paper
    prints in front of an affiliation, and the reading stops at the first word
    that is neither a key nor punctuation. A comma-separated credential list
    can precede the keys ("Silva, MD, PhD,a,b", "Silva, MDa" or "Silva, Medical Studenta"). A
    letter that is also a connective ("a", "e", "i", "y") is a key only inside a list ("a , b",
    ", e"), glued to a credential or raised behind the name ("Tana †a"), and only raised letters
    are a run of keys ("Tana,bd").
    """
    words = inp.words
    for pos, author in enumerate(authors):
        stop = authors[pos + 1].first_word if pos + 1 < len(authors) else len(words)
        first = _behind_brackets(inp, author.last_word + 1, stop)
        region = words[first - 1].region
        zone = [i for i in range(first, stop) if words[i].region == region]
        marks: list[str] = []
        found = False
        behind_degree = 0
        for n, i in enumerate(zone):
            if n < behind_degree:
                continue
            text = words[i].text
            field = _field(tags[i])
            if field == "AUTHOR_MARK" or (field is None and text in _LIST_SEPARATORS):
                marks.append(text)
                continue
            if field is not None:
                break
            if _is_symbol_mark(text) or text in _RANGE_DASHES:
                continue
            glued = False
            if n and not found:
                previous = words[zone[n - 1]].text
                if _credential_after(previous, text):
                    continue
                if previous == "," and (size := _dotted_degree(inp, zone[n:])):
                    behind_degree = n + size
                    continue
                # The last credential sometimes carries the first letter
                # key. Read a whole degree first so MSc is never MS + c.
                if _credential_after(previous, text[:-1]) and _letter_key(text[-1:]) in keys:
                    text, glued = text[-1:], True
            key = _printed_key(text)
            if key not in keys:
                run = text not in keys and len({*text} & {*keys}) == len(text) > 1
                if not (run and _separate_raised_letter(inp, i)):
                    break
                marks.extend(text)
                found = True
                continue
            if key in _BYLINE_FILLERS and not glued:
                before = n > 0 and words[zone[n - 1]].text in _LIST_SEPARATORS
                after = n + 1 < len(zone) and words[zone[n + 1]].text in _LIST_SEPARATORS
                if not (before or after or _separate_raised_letter(inp, i)):
                    break
            marks.append(text)
            found = True
        if found:
            read = _mark_keys(marks)
            author.marks = [*(m for m in author.marks if m not in read), *read]


def _read_last_letter_key(
    authors: list[_Author], inp: TaggerInput, tags, keys: Collection[str]
) -> None:
    """Read the "c" of "Kay Jones, MSc" as a key: "MS" and "c".

    A whole degree is read first, so this takes the one author without a key, among authors
    who all have one, and the one letter whose address would be nobody's.
    """
    keyless = [a for a in authors if not any(mark.isalnum() for mark in a.marks)]
    left = [key for key in keys if all(key not in a.marks for a in authors)]
    if len(authors) < 2 or len(keyless) != 1 or len(left) != 1 or not _letter_key(left[0]):
        return
    words, author = inp.words, keyless[0]
    stop = next((a.first_word for a in authors if a.first_word > author.last_word), len(words))
    for i in range(author.last_word + 1, stop):
        text = words[i].text
        if words[i].region != words[author.last_word].region or _field(tags[i]) is not None:
            return
        if text[-1:] == left[0] and _credential_after(words[i - 1].text, text[:-1]):
            author.marks.append(left[0])
            return


def _read_detached_marks(authors: list[_Author], inp: TaggerInput, keys: Collection[str]) -> None:
    """Put a separate block of superscripts back on the names above it.

    A PDF can store its byline and all the raised digits in separate text
    runs. A wrapped list like "1, 2 1 3" then lands on just the last author.
    Require exactly one group per author in the same region, no competing
    marks, and the same set of keys as the printed affiliations.
    """
    if len(authors) < 2 or len(keys) < 2 or any(a.marks for a in authors[:-1]):
        return
    words = inp.words
    last = authors[-1].last_word
    region = words[last].region
    if any(words[a.first_word].region != region for a in authors):
        return
    block = re.search(
        r"[\r\n]([\d,\s]+)\Z", unicodedata.normalize("NFKC", inp.regions[region].text)
    )
    if not block:
        return
    tail = inp.text[words[last].end : words[_region_end(inp, last) - 1].end]
    if unicodedata.normalize("NFKC", tail).split() != block[1].split():
        return
    groups = [part.split(",") for part in re.sub(r",\s*", ",", block[1]).split()]
    shown = {key for group in groups for key in group}
    if (
        len(groups) != len(authors)
        or shown != set(keys)
        or not all(_NUMBER_KEY_RE.fullmatch(key) for key in shown)
    ):
        return
    for author, group in zip(authors, groups, strict=True):
        author.marks = group


def _read_marks_in_front(
    authors: list[_Author], inp: TaggerInput, tags, keys: Collection[str]
) -> bool:
    """Read the numbers of a byline that sets them in front of the names: "¹Ada Kell, ²*Omar Moss".

    Read as usual, each is the mark of the name before it, and the last author has none. So
    the first name must have one in front, and none may follow the last. Where a name between
    them has none ("¹Ada Kell, Bea Till, ²Omar Moss"), whose number is whose is not clear, and
    nobody keeps one.
    """
    if len(authors) < 2:
        return False
    words = inp.words

    def is_mark(i: int, region: int) -> bool:
        return (
            0 <= i < len(words)
            and words[i].region == region
            and _field(tags[i]) in (None, "AUTHOR_MARK")
        )

    def is_number(i: int, region: int) -> bool:
        return is_mark(i, region) and (_printed_key(words[i].text) or "").isdigit()

    def is_sign(i: int, region: int) -> bool:
        return is_mark(i, region) and words[i].text in _SYMBOL_MARKS

    def is_title(i: int, region: int) -> bool:
        """A word of "1) Ada Kell", "²Prof. (Dr.) Omar Moss" or "³Er. Bea Till"."""
        text = words[i].text if is_mark(i, region) and tags[i] == "O" else ""
        return (
            text in {".", "(", ")"}
            or text.casefold() in _HONORIFICS
            or (text.isalpha() and words[i + 1].text == ".")
        )

    def is_degree(i: int, region: int) -> bool:
        """A word of "Omar Moss, PhD, M.Sc.,²"."""
        text = words[i].text if is_mark(i, region) and tags[i] == "O" else ""
        return (
            text in {",", "."}
            or text.casefold() in _CREDENTIALS
            or (text.isalpha() and text[0].isupper() and len(text) <= _MAX_DEGREE_LETTERS)
        )

    read: list[tuple[list[str], list[int]]] = []
    for author in authors:
        region = words[author.first_word].region
        i = author.first_word - 1
        signs: list[int] = []
        while is_sign(i, region) or is_title(i, region):
            if is_sign(i, region):
                signs.insert(0, i)
            i -= 1
        numbers: list[int] = []
        while is_number(i, region) or (numbers and i >= 0 and words[i].text == ","):
            numbers.insert(0, i)
            i -= 1
        nearest = next((i for i in numbers if words[i].text != ","), 0)
        if (
            nearest
            and words[nearest - 1].end == words[nearest].start
            and words[numbers[-1]].end < words[numbers[-1] + 1].start
        ):
            return False  # "Ada Kell,¹ Omar Moss": it is set off from the second name
        read.append((_mark_keys([words[i].text for i in numbers]), signs))
    region = words[authors[-1].last_word].region
    i = authors[-1].last_word + 1
    while is_sign(i, region) or is_degree(i, region):
        i += 1
    numbered = [numbers for numbers, _ in read if numbers]
    if (
        len(numbered) < 2
        or not read[0][0]
        or (is_number(i, region) and not _keys_the_address(inp, tags, i))
        or not any(number in keys for numbers in numbered for number in numbers)
    ):
        return False
    for index, (author, (marks, signs)) in enumerate(zip(authors, read, strict=True)):
        own = [mark for mark in author.marks if _is_symbol(mark)]
        if len(numbered) == len(authors):
            # The sign in front of the next name was read as one of this name's.
            following = read[index + 1][1] if index + 1 < len(read) else []
            for mark in _mark_keys([words[i].text for i in following if tags[i] != "O"]):
                if mark in own:
                    own.remove(mark)
            own = [*marks, *_mark_keys([words[i].text for i in signs]), *own]
        author.marks = own
    return True


def _keyed_by_print(
    authors: list[_Author],
    by_mark: dict[str, str],
    unmarked: list[tuple[int, str]],
    inp: TaggerInput,
    tags,
) -> tuple[dict[str, str], list[tuple[int, str]]]:
    """Link by the keys the print shows where the model tagged none, or some.

    The model often reads the affiliations and leaves their keys untagged, in
    front of the affiliation, after the author's name or both; the affiliations
    were then exported with no author. A key in front of an affiliation is
    taken when an author carries it. On a paper with no tagged key at all, that
    is only when every author carries one, or when two or more such affiliations
    stand after the whole byline, where their position links them to no one, and
    no key was guessed from the end of a name: otherwise the affiliations stay
    unmarked and are linked by position.
    """
    line_keys = _untagged_line_keys(inp, tags, unmarked)
    if not line_keys and not by_mark:
        return by_mark, unmarked
    keys = {*by_mark, *line_keys}
    if not _read_marks_in_front(authors, inp, tags, keys):
        _read_untagged_marks(authors, inp, tags, keys)
        _read_last_letter_key(authors, inp, tags, keys)
        _read_detached_marks(authors, inp, keys)
    carried = {mark for author in authors for mark in author.marks}
    taken = {
        key: entry for key, entry in line_keys.items() if key in carried and key not in by_mark
    }
    if not taken:
        return by_mark, unmarked
    if (
        not by_mark
        and not all(any(m in taken for m in author.marks) for author in authors)
        and (
            len(taken) < 2
            or unmarked[0][0] < authors[-1].last_word
            or any(author.guessed_mark for author in authors)
        )
    ):
        return by_mark, unmarked
    moved = {start for start, _ in taken.values()}
    return (
        {**by_mark, **{key: text for key, (_, text) in taken.items()}},
        [entry for entry in unmarked if entry[0] not in moved],
    )


# So many "Family, Initials" items in a region, and all of its names read that way round.
_MIN_INVERTED_ITEMS = 2


def _given_first(names: list[Span]) -> bool:
    """Whether the byline prints given names first.

    Read from tight pairs: a given and a family part on adjacent words with no
    comma or semicolon between them.
    """
    given_family = family_given = 0
    for a, b in zip(names, names[1:], strict=False):
        if a.field != b.field and b.words[0] == a.words[-1] + 1 and not a.text.endswith((",", ";")):
            given_family += a.field == "GIVEN"
            family_given += a.field == "FAMILY"
    return given_family > family_given


def _reads_as_initials(inp: TaggerInput, span: Span) -> bool:
    """Whether a given name is initials only: "J.", "J. S.", "J.-P."."""
    letters = [inp.words[i].text for i in span.words if inp.words[i].text.isalpha()]
    return bool(letters) and all(len(text) == 1 and text.isupper() for text in letters)


def _inverted_regions(inp: TaggerInput, names: list[Span]) -> frozenset[int]:
    """The regions that print their authors as "Family, Initials" ("Reed, A., Heron, B. C.").

    At least two such items and no family name right behind a given one. What
    another region prints ("Correspondence: Ada Reed") does not change how this
    one is read.
    """
    words = inp.words
    items: dict[int, int] = {}
    direct: set[int] = set()
    for a, b in zip(names, names[1:], strict=False):
        region = words[a.words[-1]].region
        if words[b.words[0]].region != region or a.field == b.field:
            continue
        between = [words[i].text for i in range(a.words[-1] + 1, b.words[0])]
        if a.field == "GIVEN" and not between:
            direct.add(region)
        elif a.field == "FAMILY" and between == [","] and _reads_as_initials(inp, b):
            items[region] = items.get(region, 0) + 1
    return frozenset(r for r, n in items.items() if n >= _MIN_INVERTED_ITEMS and r not in direct)


def _closes_inverted_item(
    inp: TaggerInput, names: list[Span], pos: int, tagged: Collection[int]
) -> bool:
    """Whether the given name at ``names[pos]`` ends a "Family, Given" item.

    A byline that prints given names first may still print one author the other
    way round ("Ada Kell & Moss, Bea T."): :func:`_inverted_item_at` reads the
    shape. One full word alone after a one-name author ("Ada Kell, Bea Moss,
    Suprihatin, Wahyudi") has that shape too, and is the next one-name author: the
    given name must read as an inverted item's (:func:`_inverted_given`), or the
    byline (the given name's region) must print another item that does ("Moss,
    B., ..., Kell, Ada").
    """
    if not _inverted_item_at(inp, names, pos, tagged):
        return False
    region = inp.words[names[pos].words[0]].region
    return _inverted_given(inp, names[pos], tagged) or any(
        k != pos
        and names[k].field == "GIVEN"
        and inp.words[names[k].words[0]].region == region
        and _inverted_item_at(inp, names, k, tagged)
        and _inverted_given(inp, names[k], tagged)
        for k in range(1, len(names))
    )


def _inverted_given(inp: TaggerInput, given: Span, tagged: Collection[int]) -> bool:
    """Whether a given name reads as an inverted item's: initials ("Moss, B.",
    "Moss, J.R."), more words than one ("Moss, Bea T.", "Moss, Bea Ann"), or an
    initial left untagged right after it ("Moss, Bea/GIVEN T.")."""
    words = inp.words
    parts = [words[i].text for i in given.words if any(c.isalpha() for c in words[i].text)]
    after = given.words[-1] + 1
    return (
        len(parts) > 1
        or any(sum(c.isalpha() for c in part) == 1 for part in parts)
        or (
            after < len(words)
            and after not in tagged
            and words[after].region == words[given.words[-1]].region
            and len(words[after].text) == 1
            and words[after].text.isupper()
        )
    )


def _inverted_item_at(
    inp: TaggerInput, names: list[Span], pos: int, tagged: Collection[int]
) -> bool:
    """Whether the given name at ``names[pos]`` is printed as a "Family, Given"
    item: the family name right before it ends in a comma, nothing but that comma
    stands between them, and the next name part is no family name: the next item
    opens with its given name, or the list ends there. A capitalised word left
    untagged right after the given name ("Moss, Bea Toller") is a family name the
    tagger missed, so the given name opens a "Given Family" item of its own.
    """
    if pos == 0:
        return False
    words = inp.words
    before, given = names[pos - 1], names[pos]
    comma = before.words[-1] + 1
    if before.field != "FAMILY" or given.words[0] != comma + 1 or words[comma].text != ",":
        return False
    if pos + 1 < len(names) and names[pos + 1].field == "FAMILY":
        return False
    after = given.words[-1] + 1
    return not (
        after < len(words)
        and after not in tagged
        and words[after].region == words[given.words[-1]].region
        and _is_name_word(words[after].text)
    )


def _separated_authors(
    inp: TaggerInput,
    mark_words: set[int],
    current_last: int,
    next_first: int,
) -> bool:
    """Whether an explicit author separator or affiliation mark stands between two name spans
    within the same layout region."""
    words = inp.words
    if words[current_last].region != words[next_first].region:
        return False
    for i in range(current_last + 1, next_first):
        if i in mark_words:
            return True
        text = words[i].text
        if text in _AUTHOR_HARD_SEPARATORS or _is_connective(text):
            return True
    return False


def _group_authors(spans: list[Span], inp: TaggerInput | None = None) -> list[_Author]:
    """One author per given/family pair, in either printed order.

    An author is complete once it holds one name part of each kind; the next
    name part of a kind it already holds starts the next author. That reads
    "John Smith, Mary Jones" and "Smith J, Jones M" alike, and an organisation
    (a family part alone) followed by another one as two authors. In a byline
    that prints given names first, a given name also starts the next author
    after a family name, so a one-name author ("Suprihatin, Siti Nuraini") does
    not take the next author's given name. With ``inp`` (the rules), a given
    name that closes a "Family, Given" item (:func:`_closes_inverted_item`) or
    stands in a list of such items (:func:`_inverted_regions`) stays with the
    family name before it, and two name spans separated by an explicit
    author separator (``&``, ``and``, ``;``, ``⋅``, ``·``, ``•``, ``|``) or an
    ``AUTHOR_MARK`` are never merged into one author.
    """
    names = [span for span in spans if span.field in _NAME_FIELDS]
    given_first = _given_first(names)
    inverted = _inverted_regions(inp, names) if inp is not None else frozenset()
    tagged = {i for span in spans for i in span.words} if inp is not None else set()
    mark_words = (
        {i for span in spans if span.field == "AUTHOR_MARK" for i in span.words}
        if inp is not None
        else set()
    )
    authors: list[_Author] = []
    for pos, span in enumerate(names):
        slot = "given" if span.field == "GIVEN" else "family"
        current = authors[-1] if authors else None
        separated = bool(
            inp is not None
            and current is not None
            and _separated_authors(inp, mark_words, current.last_word, span.words[0])
        )
        if (
            current is None
            or separated
            or getattr(current, slot)
            or (
                given_first
                and slot == "given"
                and current.family
                and not (
                    inp is not None
                    and (
                        inp.words[span.words[0]].region in inverted
                        or _closes_inverted_item(inp, names, pos, tagged)
                    )
                )
            )
        ):
            authors.append(_Author(first_word=span.words[0]))
        getattr(authors[-1], slot).append(span)
        authors[-1].last_word = span.words[-1]
    return authors


# Byline repair (``rules``). The tagger often finds one part of a name and leaves
# the rest untagged ("Marise/GIVEN Ph. Born", "Muhammad Muddasir/FAMILY"), skips a
# whole name in a list, or reads a byline printed right under the title as page
# furniture. These words are in print, so they can be read back without a model.
_HONORIFICS = frozenset(
    {"dr", "drs", "prof", "professor", "mr", "mrs", "ms", "miss", "sir", "assoc", "assist", "rev"}
)
# Memberships and degrees printed after a name ("Fellow, IEEE", "PG Dip"). "MA" and
# "BA" stay out, being surnames too ("Ma", "Ba").
_CREDENTIALS = frozenset(
    {"fellow", "member", "senior", "student", "graduate", "ieee", "acm"}
    | {"phd", "dphil", "mphil", "msc", "bsc", "mres", "mph", "pg", "dip", "pgdip", "diploma"}
)
_NOT_GIVEN_WORDS = (
    _HONORIFICS
    | _CREDENTIALS
    | frozenset(
        {"author", "authors", "by", "editor", "editors", "corresponding", "correspondence"}
        | {"citation", "contact", "cite", "article", "reviewer", "reviewers"}
        | {"open", "access", "peer", "reviewed", "original", "research", "review", "brief"}
        | {"report", "received", "revised", "accepted", "published", "contributed", "equally"}
    )
)
_NAME_PARTICLES = frozenset(
    {"van", "der", "den", "de", "del", "della", "di", "da", "dos", "das", "du", "la", "le"}
    | {"von", "zu", "ter", "ten", "bin", "ibn", "al", "el"}
)
# In capitals these open a family name too ("Elise De Vos"); "Van" and "Le" are often given names.
_CAPITAL_PARTICLES = frozenset({"De", "Del", "Della", "Di", "Dos", "Von"})
_NAME_CONNECTIVES = frozenset({"and", "und", "et", "y", "&"})
_NAME_HYPHENS = frozenset("-\u2010\u2011")
_MIN_NAME_UNITS = 2
_MAX_NAME_UNITS = 4
_MAX_GIVEN_UNITS = 3
_MAX_NAME_GAP_WORDS = 24


def _is_connective(text: str) -> bool:
    """A list word, in any case but a lone capital, which is an initial ("B. Y. Bah")."""
    return text in _NAME_CONNECTIVES or (len(text) > 1 and text.casefold() in _NAME_CONNECTIVES)


def _is_name_word(text: str) -> bool:
    """A capitalised word of letters that is no filler, title or institution."""
    letters = text.replace("-", "").replace("'", "").replace("\u2019", "")
    return (
        text[:1].isupper()
        and letters.isalpha()
        and len(letters) >= 2
        and text.casefold() not in _BYLINE_FILLERS
        and text.casefold() not in _NOT_GIVEN_WORDS
        and not _INSTITUTION_RE.search(text)
    )


def _name_unit_end(inp: TaggerInput, tags: list[str], i: int) -> int:
    """Last word of the name word at ``i``, over hyphens printed tight ("Myeong\u2010Ha")."""
    words = inp.words
    while (
        i + 2 < len(words)
        and words[i + 1].text in _NAME_HYPHENS
        and words[i + 1].start == words[i].end
        and words[i + 2].start == words[i + 1].end
        and words[i + 2].text.isalpha()
        and tags[i + 1] == tags[i + 2] == "O"
    ):
        i += 2
    return i


def _surname_after(inp: TaggerInput, tags: list[str], i: int) -> list[int]:
    """The untagged surname printed from word ``i``: particles and one capitalised
    word, or two when a separator closes them ("García López,")."""
    words = inp.words
    region = words[i - 1].region

    def untagged(j: int) -> bool:
        return j < len(words) and words[j].region == region and tags[j] == "O"

    picked: list[int] = []
    while untagged(i) and words[i].text in _NAME_PARTICLES:
        picked.append(i)
        i += 1
    if not untagged(i) or not _is_name_word(words[i].text):
        return []
    end = _name_unit_end(inp, tags, i)
    had_particle = bool(picked)
    picked.extend(range(i, end + 1))
    following = end + 1
    if had_particle or not untagged(following) or not _is_name_word(words[following].text):
        return picked
    second_end = _name_unit_end(inp, tags, following)
    after = second_end + 1
    closed = (
        after >= len(words)
        or words[after].region != region
        or not words[after].text[:1].isalpha()
        or _is_connective(words[after].text)
    )
    if closed:
        picked.extend(range(following, second_end + 1))
    return picked


_GENERATIONAL_SUFFIXES_CI = frozenset({"jr", "sr", "junior", "júnior", "filho", "neto", "sobrinho"})
_GENERATIONAL_ROMAN = frozenset({"II", "III", "IV"})
_STACKED_AUTHOR_FURNITURE = frozenset(
    {
        "research article",
        "original article",
        "original research",
        "review article",
        "short report",
        "brief report",
        "case report",
        "perspective",
        "commentary",
        "editorial",
        "article",
        "report",
    }
)


def _given_before(inp: TaggerInput, tags: list[str], i: int) -> list[int]:
    """The untagged given names printed right before word ``i + 1``, nearest last."""
    words = inp.words
    region = words[i + 1].region
    family_in_capitals = words[i + 1].text.isupper()
    picked: list[int] = []
    units = 0
    while i >= 0 and units < _MAX_GIVEN_UNITS and words[i].region == region and tags[i] == "O":
        text = words[i].text
        if len(text) > 1 and text.isupper() and not family_in_capitals:
            break  # the end of a title in capitals, run on into the byline
        if text == ")":
            # Parenthetical preferred/alternate given name: "Xiaohan (Hannah) Guo".
            j = i - 1
            inner: list[int] = []
            while (
                j >= 0
                and len(inner) < 2
                and words[j].region == region
                and tags[j] == "O"
                and _is_name_word(words[j].text)
            ):
                inner.append(j)
                j -= 1
            if (
                inner
                and j >= 0
                and words[j].region == region
                and tags[j] == "O"
                and words[j].text == "("
            ):
                picked.append(i)
                picked.extend(inner)
                picked.append(j)
                i = j - 1
                units += 1
                continue
            break
        if (
            text == "."
            and i > 0
            and len(words[i - 1].text) == 1
            and words[i - 1].text.isupper()
            and words[i - 1].region == region
            and tags[i - 1] == "O"
        ):
            picked += [i, i - 1]
            i -= 2
        elif len(text) == 1 and text.isupper():
            picked.append(i)
            i -= 1
        elif _is_name_word(text):
            picked.append(i)
            i -= 1
            while (
                i >= 1
                and words[i].text in _NAME_HYPHENS
                and words[i].end == words[i + 1].start
                and words[i - 1].end == words[i].start
                and words[i - 1].text.isalpha()
                and tags[i] == tags[i - 1] == "O"
            ):
                picked += [i, i - 1]
                i -= 2
        else:
            break
        units += 1
    return sorted(picked)


def _name_units(inp: TaggerInput, tags: list[str], i: int, stop: int) -> list[list[int]]:
    """Name units (a word, an initial and its dot, a particle) in a row from word ``i``."""
    words = inp.words
    units: list[list[int]] = []
    while i < stop and (not units or words[i].region == words[units[-1][-1]].region):
        text = words[i].text
        if text in _NAME_PARTICLES:
            units.append([i])
            i += 1
        elif _is_name_word(text):
            end = _name_unit_end(inp, tags, i)
            units.append(list(range(i, end + 1)))
            i = end + 1
        elif len(text) == 1 and text.isupper():
            has_dot = i + 1 < stop and words[i + 1].text == "."
            units.append([i, i + 1] if has_dot else [i])
            i += 2 if has_dot else 1
        else:
            break
    return units


def _whole_name(inp: TaggerInput, units: list[list[int]]) -> bool:
    """Whether the units read as one person: two to four, a word at each end."""
    if not _MIN_NAME_UNITS <= len(units) <= _MAX_NAME_UNITS:
        return False
    return _is_name_word(inp.words[units[0][0]].text) and _is_name_word(
        inp.words[units[-1][0]].text
    )


def _tag_whole_name(inp: TaggerInput, tags: list[str], units: list[list[int]]) -> None:
    """Tag units as given names and a family name, the particles going to the family."""
    family_from = len(units) - 1
    particles = _NAME_PARTICLES | _CAPITAL_PARTICLES
    while family_from > 1 and inp.words[units[family_from - 1][0]].text in particles:
        family_from -= 1
    for pos, unit in enumerate(units):
        name = "GIVEN" if pos < family_from else "FAMILY"
        for i in unit:
            starts = pos in (0, family_from) and i == unit[0]
            tags[i] = f"{'B' if starts else 'I'}-{name}"


def _closes_item(inp: TaggerInput, i: int) -> bool:
    """Whether a list item ends with word ``i``: a separator, a list word, another mark or
    the region's end comes next."""
    words = inp.words
    if i + 1 >= len(words) or words[i + 1].region != words[i].region:
        return True
    text = words[i + 1].text
    return (
        text in _LIST_SEPARATORS
        or text in _SYMBOL_MARKS
        or text.isdigit()
        or _is_connective(text)
        or _letter_key(text) is not None
    )


def _tidy_name_spans(inp: TaggerInput, tags: list[str], spans: list[Span]) -> None:
    """Cut titles, credentials and list words from the ends of name parts; join a part split in two."""
    words = inp.words
    names = [s for s in spans if s.field in _NAME_FIELDS]
    for span in names:
        kept = list(span.words)
        while kept and (
            _is_connective(words[kept[-1]].text)
            or words[kept[-1]].text in _SYMBOL_MARKS
            or words[kept[-1]].text in _LIST_SEPARATORS
            or (len(kept) > 1 and words[kept[-1]].text.casefold() in _CREDENTIALS)
        ):
            tags[kept.pop()] = "O"
        # "Reed, A. b": a lone small letter behind an initial is the affiliation's.
        if (
            len(kept) > 2
            and _letter_key(words[kept[-1]].text)
            and words[kept[-2]].text == "."
            and _SINGLE_INITIAL_RE.fullmatch(words[kept[-3]].text)
            and _closes_item(inp, kept[-1])
        ):
            tags[kept.pop()] = "B-AUTHOR_MARK"
        # A family name alone is a surname, whatever it reads as ("Jennifer Senior").
        while (
            kept
            and (len(kept) > 1 or span.field == "GIVEN")
            and words[kept[0]].text.casefold() in _HONORIFICS
        ):
            tags[kept.pop(0)] = "O"
            if kept and words[kept[0]].text == ".":
                tags[kept.pop(0)] = "O"
        if kept:
            tags[kept[0]] = f"B-{span.field}"
            # Close a trailing parenthetical nickname left unclosed by the tagger:
            # "Zhiying (Bella" + ")" -> "Zhiying (Bella)".
            open_p = sum(words[k].text.count("(") for k in kept)
            close_p = sum(words[k].text.count(")") for k in kept)
            if open_p > close_p:
                nxt = kept[-1] + 1
                reg = words[kept[-1]].region
                close_idx: int | None = None
                if nxt < len(words) and words[nxt].region == reg and tags[nxt] == "O":
                    if words[nxt].text == ")":
                        close_idx = nxt
                    elif (
                        _is_name_word(words[nxt].text)
                        and nxt + 1 < len(words)
                        and words[nxt + 1].region == reg
                        and tags[nxt + 1] == "O"
                        and words[nxt + 1].text == ")"
                    ):
                        close_idx = nxt + 1
                if close_idx is not None and span.field == "GIVEN":
                    for k in range(nxt, close_idx + 1):
                        tags[k] = "I-GIVEN"
                elif close_idx is not None and span.field == "FAMILY":
                    # The tagger sometimes starts a nickname-bearing author as FAMILY
                    # ("Hang (Heather" [FAMILY] + ")" [O] + "Do" [O] + "1" [AUTHOR_MARK]).
                    # Promote the nickname-bearing given name to GIVEN and tag the
                    # trailing surname word as FAMILY when no GIVEN precedes this span.
                    surname_idx = close_idx + 1
                    span_pos = names.index(span)
                    has_prior_given = (
                        span_pos > 0
                        and names[span_pos - 1].field == "GIVEN"
                        and words[names[span_pos - 1].words[-1]].region == reg
                        and not any(
                            words[k].text in _LIST_SEPARATORS
                            or _is_connective(words[k].text)
                            or _field(tags[k]) == "AUTHOR_MARK"
                            for k in range(names[span_pos - 1].words[-1] + 1, kept[0])
                        )
                    )
                    if (
                        not has_prior_given
                        and surname_idx < len(words)
                        and words[surname_idx].region == reg
                        and tags[surname_idx] == "O"
                        and _is_name_word(words[surname_idx].text)
                        and not _is_connective(words[surname_idx].text)
                        and not _INSTITUTION_RE.search(words[surname_idx].text)
                    ):
                        after = surname_idx + 1
                        bounded = (
                            after == len(words)
                            or words[after].region != reg
                            or _field(tags[after]) in ("AUTHOR_MARK", "GIVEN")
                            or words[after].text in _LIST_SEPARATORS
                            or _is_connective(words[after].text)
                            or words[after].text in _SYMBOL_MARKS
                        )
                        if bounded:
                            tags[kept[0]] = "B-GIVEN"
                            for k in kept[1:]:
                                tags[k] = "I-GIVEN"
                            for k in range(nxt, close_idx + 1):
                                tags[k] = "I-GIVEN"
                            tags[surname_idx] = "B-FAMILY"
    # A single-letter middle initial tagged FAMILY between a GIVEN and another
    # GIVEN/FAMILY in the same region with no separator ("Angus" / "I." / "G." /
    # "Ramsay") is a middle initial, not a surname.
    for idx in range(1, len(names) - 1):
        prev_s, mid_s, next_s = names[idx - 1], names[idx], names[idx + 1]
        if prev_s.field != "GIVEN" or mid_s.field != "FAMILY":
            continue
        if (
            words[prev_s.words[-1]].region != words[mid_s.words[0]].region
            or words[mid_s.words[-1]].region != words[next_s.words[0]].region
        ):
            continue
        if not _SINGLE_INITIAL_RE.fullmatch(mid_s.text.strip()):
            continue
        between_before = range(prev_s.words[-1] + 1, mid_s.words[0])
        between_after = range(mid_s.words[-1] + 1, next_s.words[0])
        if any(
            words[k].text in _LIST_SEPARATORS or _is_connective(words[k].text)
            for k in (*between_before, *between_after)
        ):
            continue
        if any(_field(tags[k]) == "AUTHOR_MARK" for k in (*between_before, *between_after)):
            continue
        for k in mid_s.words:
            tags[k] = "I-GIVEN"
        if next_s.field == "GIVEN":
            for k in between_after:
                if words[k].text == ".":
                    tags[k] = "I-GIVEN"
            for k in next_s.words:
                tags[k] = "I-GIVEN"
    # Same repair when a leading single-letter middle initial was folded into the
    # start of a multi-word FAMILY span ("Jorge" [GIVEN] + "N Domínguez" [FAMILY]).
    # Guard against apostrophe/hyphen surnames like "O'Brien" or "D'Angelo", also with an
    # accent for the apostrophe or without any. An initial "O." has its period.
    for prev_s, fam_s in zip(names, names[1:], strict=False):
        if prev_s.field != "GIVEN" or fam_s.field != "FAMILY":
            continue
        if words[prev_s.words[-1]].region != words[fam_s.words[0]].region:
            continue
        between = range(prev_s.words[-1] + 1, fam_s.words[0])
        if any(
            words[k].text in _LIST_SEPARATORS
            or _is_connective(words[k].text)
            or _field(tags[k]) == "AUTHOR_MARK"
            for k in between
        ):
            continue
        if _field(tags[prev_s.words[-1]]) != "GIVEN":
            continue
        fam_words = [k for k in fam_s.words if _field(tags[k]) == "FAMILY"]
        while len(fam_words) >= 2:
            k0 = fam_words[0]
            w0 = words[k0].text
            if not (len(w0) == 1 and w0.isalpha() and w0.isupper()):
                break
            has_period = len(fam_words) >= 3 and words[fam_words[1]].text == "."
            init_end = 2 if has_period else 1
            k_next = fam_words[init_end]
            if (
                (not has_period and _SURNAME_LETTER_RE.match(f"{w0} {words[k_next].text}"))
                or words[k_next].text in _INSIDE_SURNAME
                or not any(
                    _is_name_word(words[k].text) and len(words[k].text) >= 2
                    for k in fam_words[init_end:]
                )
            ):
                break
            for k in fam_words[:init_end]:
                tags[k] = "I-GIVEN"
            tags[k_next] = "B-FAMILY"
            fam_words = fam_words[init_end:]
    for a, b in zip(names, names[1:], strict=False):
        if (
            a.field == b.field
            and b.words[0] == a.words[-1] + 1
            and words[a.words[-1]].region == words[b.words[0]].region
            and tags[b.words[0]] == f"B-{b.field}"
            and tags[a.words[-1]] != "O"
            and _fold(b.text) not in _PUBLISHER_NAMES
        ):
            tags[b.words[0]] = f"I-{b.field}"


def _trim_affiliation_line_bleed(
    inp: TaggerInput, tags: list[str], spans: list[Span], lines: list[tuple[int, int]]
) -> None:
    """Trim words from a name span that bled across a line/region break into an affiliation.

    Handles both:
    - a name span crossing a line break onto a line containing an ``AFFILIATION``
      or institution word (``Gelana\\nOda Bultum University``);
    - a single trailing word at the end of a name-only region immediately preceding
      an ``AFFILIATION`` region when the word is part of the split institution
      (``Getaye Gizaw Chala Gelana Oda`` | ``Bultum University``).
    """
    words = inp.words
    n = len(words)
    aff_lines = {
        lines[i]
        for i in range(n)
        if _field(tags[i]) == "AFFILIATION" or _INSTITUTION_RE.search(words[i].text)
    }
    for span in spans:
        if span.field not in _NAME_FIELDS:
            continue
        first_line = lines[span.words[0]]
        last_line = lines[span.words[-1]]
        if len(span.words) >= 2 and last_line != first_line and last_line in aff_lines:
            cut_words = [w_idx for w_idx in span.words if lines[w_idx] == last_line]
            after_cut = cut_words[-1] + 1
            adjacent_aff = (
                after_cut < n
                and lines[after_cut] == last_line
                and _field(tags[after_cut]) == "AFFILIATION"
            )
            for pos_c, w_idx in enumerate(cut_words):
                tags[w_idx] = (
                    ("B-AFFILIATION" if pos_c == 0 else "I-AFFILIATION") if adjacent_aff else "O"
                )
            if adjacent_aff:
                tags[after_cut] = "I-AFFILIATION"
                prev_line = lines[cut_words[0] - 1]
                prev_words = [k for k in range(n) if lines[k] == prev_line]
                if (
                    len(prev_words) == 4
                    and all(_field(tags[k]) in _NAME_FIELDS for k in prev_words)
                    and all(_is_name_word(words[k].text) for k in prev_words)
                    and _field(tags[prev_words[-1]]) == "GIVEN"
                ):
                    tags[prev_words[0]] = "B-GIVEN"
                    tags[prev_words[1]] = "B-FAMILY"
                    tags[prev_words[2]] = "B-GIVEN"
                    tags[prev_words[3]] = "B-FAMILY"
        elif (
            len(span.words) == 1
            and first_line in aff_lines
            and span.words[0] > 0
            and lines[span.words[0] - 1] != first_line
            and _field(tags[span.words[0] - 1]) in _NAME_FIELDS
            and span.words[0] + 1 < n
            and lines[span.words[0] + 1] == first_line
            and _field(tags[span.words[0] + 1]) == "AFFILIATION"
        ):
            # A single word opening an affiliation line ("Oda" before "Bultum University")
            # mis-tagged as the surname of the line above ("Getaye Gizaw Chala Gelana").
            w_idx = span.words[0]
            tags[w_idx] = "B-AFFILIATION"
            tags[w_idx + 1] = "I-AFFILIATION"
            prev_line = lines[w_idx - 1]
            prev_words = [k for k in range(n) if lines[k] == prev_line]
            if (
                len(prev_words) == 4
                and all(_field(tags[k]) in _NAME_FIELDS for k in prev_words)
                and all(_is_name_word(words[k].text) for k in prev_words)
                and _field(tags[prev_words[-1]]) == "GIVEN"
            ):
                tags[prev_words[0]] = "B-GIVEN"
                tags[prev_words[1]] = "B-FAMILY"
                tags[prev_words[2]] = "B-GIVEN"
                tags[prev_words[3]] = "B-FAMILY"
    # Region-end institution-head bleed ("Getaye Gizaw Chala Gelana Oda" | "Bultum University"):
    # an unpaired GIVEN span ending on the last word of its region whose next region starts
    # with an AFFILIATION/institution line. Drop that final word if the remaining region has
    # an even number of name words (2+ whole names).
    by_region: dict[int, list[int]] = {}
    for i, w in enumerate(words):
        by_region.setdefault(w.region, []).append(i)
    for region, members in by_region.items():
        if len(members) < 5:
            continue
        if any(_field(tags[i]) not in (None, "GIVEN", "FAMILY") for i in members):
            continue
        if any(words[i].text in _LIST_SEPARATORS or _is_connective(words[i].text) for i in members):
            continue
        last_i = members[-1]
        if _field(tags[last_i]) != "GIVEN":
            continue
        next_region = by_region.get(region + 1)
        if not next_region:
            continue
        next_starts_aff = _field(tags[next_region[0]]) == "AFFILIATION" or any(
            _INSTITUTION_RE.search(words[k].text) for k in next_region[:4]
        )
        if not next_starts_aff:
            continue
        # Only trim if the words before last_i are clean whole names (e.g. 4 words -> 2 authors)
        # and last_i sits in an unpaired GIVEN span (no FAMILY after it).
        prefix = members[:-1]
        if len(prefix) % 2 == 0 and all(_is_name_word(words[k].text) for k in prefix):
            # Re-tag prefix as 2-word authors and hand the bled institution head back to affiliation.
            tags[last_i] = "B-AFFILIATION"
            for idx in range(0, len(prefix), 2):
                tags[prefix[idx]] = "B-GIVEN"
                tags[prefix[idx + 1]] = "B-FAMILY"


def _family_before_initials(inp: TaggerInput, tags: list[str], spans: list[Span]) -> None:
    """Tag the family names left out of a "Family, Initials" list ("Reed, A., Heron/O, B. C.")."""
    words = inp.words
    names = [s for s in spans if s.field in _NAME_FIELDS]
    inverted = _inverted_regions(inp, names)
    for span in names:
        first = span.words[0]
        region = words[first].region
        if region not in inverted or span.field != "GIVEN" or not _reads_as_initials(inp, span):
            continue
        end = first - 2
        if end < 0 or words[end].region != region or words[first - 1].text != ",":
            continue
        start = end + 1
        while (
            start
            and words[start - 1].region == region
            and tags[start - 1] == "O"
            and (_is_name_word(words[start - 1].text) or words[start - 1].text in _NAME_PARTICLES)
            and end - start < _MAX_NAME_UNITS - 1
        ):
            start -= 1
        if start > end or not _is_name_word(words[end].text):
            continue
        begun = start and words[start - 1].region == region and _field(tags[start - 1]) == "FAMILY"
        for i in range(start, end + 1):
            tags[i] = f"{'B' if i == start and not begun else 'I'}-FAMILY"


def _split_unpaired_multiword_given(
    inp: TaggerInput, tags: list[str], authors: list[_Author]
) -> None:
    """Split an unpaired multi-word ``GIVEN`` ending in an initial (``Oluyombo Olawale F.``).

    Runs after :func:`_complete_names` so a given name followed by an untagged
    surname (``Fatoumata B. Y BAH``) takes its real surname first. When an author
    still holds >= 3 tokens in ``GIVEN`` with no ``FAMILY``, ends in a dotted
    initial (``F.``), and another author in the byline is inverted (``FAMILY``
    before ``GIVEN``), the leading word is the surname and the rest are the given
    names.
    """
    words = inp.words
    has_inverted_sibling = any(
        a.family and a.given and a.family[0].words[0] < a.given[0].words[0] for a in authors
    )
    if not has_inverted_sibling:
        return
    for author in authors:
        if author.family or not author.given or _is_publisher(author):
            continue
        all_words = [i for s in author.given for i in s.words]
        has_dot_after = words[all_words[-1]].text == "." or (
            all_words[-1] + 1 < len(words) and words[all_words[-1] + 1].text == "."
        )
        if not has_dot_after:
            continue
        core = [i for i in all_words if words[i].text != "."]
        if len(core) < 3:
            continue
        first_txt = words[core[0]].text
        last_txt = words[core[-1]].text
        if _is_name_word(first_txt) and _SINGLE_INITIAL_RE.fullmatch(last_txt):
            tags[core[0]] = "B-FAMILY"
            first_given = True
            for i in all_words:
                if i <= core[0]:
                    continue
                tags[i] = "B-GIVEN" if first_given else "I-GIVEN"
                first_given = False


def _complete_names(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag the part of a name printed next to the tagged part."""
    for author in authors:
        if author.given and author.family or not _incomplete_name(author) or _is_publisher(author):
            continue
        if author.given:
            picked = _surname_after(inp, tags, author.last_word + 1)
            name = "FAMILY"
        else:
            picked = _given_before(inp, tags, author.first_word - 1) if author.first_word else []
            name = "GIVEN"
        for pos, i in enumerate(picked):
            tags[i] = f"{'I' if pos else 'B'}-{name}"


def _only_separators_between(
    inp: TaggerInput, tags: list[str], authors: list[_Author], region: int, skip: range
) -> bool:
    """Whether every other gap between two authors in ``region`` holds separators,
    connectives and keys only, and there is one such gap at least: with two
    authors alone ("Ada Kell, Vela Dora, Bea Moss, Norland") nothing shows that
    the list prints no affiliation inside it."""
    words = inp.words
    checked = 0
    for a, b in zip(authors, authors[1:], strict=False):
        other = range(a.last_word + 1, b.first_word)
        if other == skip or not other or words[other[0]].region != region:
            continue
        checked += 1
        if any(
            _field(tags[i]) not in (None, "AUTHOR_MARK", "AFF_MARK")
            or (
                _field(tags[i]) is None
                and words[i].text not in _LIST_SEPARATORS
                and not _is_connective(words[i].text)
            )
            for i in other
        ):
            return False
    return checked > 0


def _list_name_read_as_affiliation(
    inp: TaggerInput, tags: list[str], gap: range, authors: list[_Author]
) -> list[list[int]]:
    """The name units of a list item between two authors that the tagger read as an
    affiliation; [] when the gap is anything else.

    "Ada Kell, Bea Moss, Ivo Marn, and Tea Roth" with "Ivo Marn" tagged an
    affiliation: the gap is in one region, holds that one affiliation span and
    nothing else but separators and keys, the span is bounded by separators (or
    a connective after it) and reads as one whole name with no institution word
    and no country ("Ada Kell, New Zealand, and Bea Moss"), and every other gap
    between two authors of the region is separators, connectives and keys only:
    a list of names that prints no affiliation inside it.
    """
    from bibr.extract.affiliation_rules import _is_country

    words = inp.words
    region = words[gap[0]].region
    if any(words[i].region != region for i in gap):
        return []
    if any(_field(tags[i]) not in (None, "AFFILIATION", "AUTHOR_MARK", "AFF_MARK") for i in gap):
        return []
    aff = [i for i in gap if _field(tags[i]) == "AFFILIATION"]
    if aff != list(range(aff[0], aff[-1] + 1)) or tags[aff[0]] != "B-AFFILIATION":
        return []
    after = aff[-1] + 1
    if words[aff[0] - 1].text not in _LIST_SEPARATORS or not (
        after < len(words)
        and (words[after].text in _LIST_SEPARATORS or _is_connective(words[after].text))
    ):
        return []
    if any(_INSTITUTION_RE.search(words[i].text) or not _is_name_word(words[i].text) for i in aff):
        return []
    if _is_country(" ".join(words[i].text for i in aff)):
        return []
    units = _name_units(inp, tags, aff[0], after)
    if not units or units[-1][-1] != aff[-1] or not _whole_name(inp, units):
        return []
    if not _only_separators_between(inp, tags, authors, region, gap):
        return []
    return units


def _names_between(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag whole names the tagger skipped in a list: between two authors, and after
    the last one when a connective leads to it ("..., and Dimitri van der Linden").
    A name between two authors that the tagger read as an affiliation is read
    back too (:func:`_list_name_read_as_affiliation`)."""
    words = inp.words
    for a, b in zip(authors, authors[1:], strict=False):
        lo, hi = a.last_word + 1, b.first_word
        gap = range(lo, hi)
        if not 0 < len(gap) <= _MAX_NAME_GAP_WORDS:
            continue
        if any(_field(tags[i]) not in (None, "AUTHOR_MARK", "AFF_MARK") for i in gap):
            if units := _list_name_read_as_affiliation(inp, tags, gap, authors):
                _tag_whole_name(inp, tags, units)
            continue
        if any(
            _INSTITUTION_RE.search(words[i].text)
            or _INSTITUTION_RE.search(f"{words[i].text} of")
            or words[i].text.casefold() in _CREDENTIALS
            or (
                words[i].text[:1].islower()
                and words[i].text not in _NAME_PARTICLES
                and not _is_connective(words[i].text)
            )
            for i in gap
        ):
            continue
        i = lo
        while i < hi:
            if words[i].text == "(":
                # "Ada Kell (Norland Nation), Bo Moss": what the author belongs to, no coauthor.
                i = next((j for j in range(i, hi) if words[j].text == ")"), i) + 1
                continue
            units = _name_units(inp, tags, i, hi)
            if not units:
                i += 1
                continue
            if _whole_name(inp, units) and all(tags[j] == "O" for unit in units for j in unit):
                _tag_whole_name(inp, tags, units)
            i = units[-1][-1] + 1
    if not authors:
        return
    i = authors[-1].last_word + 1
    region = words[i - 1].region
    while (
        i < len(words)
        and _field(tags[i]) in ("AUTHOR_MARK", "AFF_MARK")
        or (i < len(words) and words[i].text in _LIST_SEPARATORS)
    ):
        i += 1
    if i >= len(words) or not _is_connective(words[i].text):
        return
    if words[i].region != region or tags[i] != "O":
        return
    if i + 1 >= len(words) or words[i + 1].region != region:
        return
    units = _name_units(inp, tags, i + 1, len(words))
    for cut, unit in enumerate(units):
        if words[unit[0]].text in _NAME_PARTICLES:
            family = cut
            while family < len(units) and words[units[family][0]].text in _NAME_PARTICLES:
                family += 1
            units = units[: family + 1]
            break
    named = units if all(tags[i] == "O" for unit in units for i in unit) else []
    if _whole_name(inp, named):
        _tag_whole_name(inp, tags, named)


def _byline_under_title(inp: TaggerInput, tags: list[str], spans: list[Span]) -> None:
    """Tag a list of names, a collective author, or a letter-spaced author printed
    right under the title when no author is tagged.

    The region after the title, tagged nothing or furniture, qualifies when it:
    - reads as at least two people split by list separators and nothing else; OR
    - is a single collective/group author matching :data:`_COLLECTIVE_RE`
      (e.g. "BASE Medicine Task Force"); OR
    - is a single letter-spaced ALL-CAPS name (e.g. "JAN K O U M A R").
    One plain name alone is still declined: "Research Article" reads the same.
    """
    words = inp.words
    title = _first(spans, "TITLE")
    if title is not None:
        last = next((s for s in reversed(spans) if s.field == "TITLE"), title).words[-1]
        region = words[last].region + 1
    else:
        # When the tagger missed the title itself, anchor on the layout's doc_title region.
        doc_title_region = max(
            (ri for ri, reg in enumerate(inp.regions) if reg.label == "doc_title"),
            default=None,
        )
        if doc_title_region is None:
            return
        region = doc_title_region + 1
    base_region = region
    for candidate_region in (base_region, base_region + 1):
        if candidate_region >= len(inp.regions):
            break
        if candidate_region > base_region:
            prev_members = [i for i, w in enumerate(words) if w.region == base_region]
            if any(_field(tags[i]) in ("ABSTRACT", "AFFILIATION") for i in prev_members):
                break
            if inp.regions[candidate_region].page != inp.regions[base_region].page:
                break
        members = [i for i, w in enumerate(words) if w.region == candidate_region]
        if not members:
            continue
        member_texts = [words[i].text for i in members]
        # Collective/group author directly under title ("BASE Medicine Task Force") — allow a
        # stray JOURNAL/PUBLISHER tag on part of the region when the whole region reads as a
        # collective author and holds no other structured field.
        region_text = " ".join(member_texts)
        if (
            candidate_region == base_region
            and 2 <= len(members) <= 8
            and all(_field(tags[i]) in (None, "FURNITURE", "JOURNAL", "PUBLISHER") for i in members)
            and any(_field(tags[i]) in (None, "FURNITURE") for i in members)
            and _COLLECTIVE_RE.search(region_text)
            and not _INSTITUTION_RE.search(region_text)
            and not _SUBTITLE_RE.match(region_text)
            and not _ABSTRACT_HEADING_RE.match(member_texts[0])
            # A number of its own counts something ("Study group 2"); the one in a
            # trial's name does not ("I-SPY2 Trial Investigators").
            and not any(
                any(c.isdigit() for c in t) and not any(c.isalpha() for c in t)
                for t in (inp.regions[candidate_region].text or "").split()
            )
            and sum(1 for t in member_texts if t[:1].isupper()) * 2 >= len(members)
        ):
            for k, w_idx in enumerate(members):
                tags[w_idx] = "B-FAMILY" if k == 0 else "I-FAMILY"
            return
        if any(_field(tags[i]) not in (None, "FURNITURE") for i in members):
            continue
        # 1. Letter-spaced ALL-CAPS single author ("JAN K O U M A R"): 1-2 uppercase
        # given words followed by >= 3 single uppercase letters.
        if (
            candidate_region == base_region
            and len(members) >= 4
            and all(t.isalpha() and t.isupper() for t in member_texts)
            and sum(1 for t in member_texts if len(t) == 1) >= 3
        ):
            split = next((k for k, t in enumerate(member_texts) if len(t) == 1), 0)
            if 1 <= split <= 2 and all(len(t) == 1 for t in member_texts[split:]):
                for k, w_idx in enumerate(members[:split]):
                    tags[w_idx] = "B-GIVEN" if k == 0 else "I-GIVEN"
                for k, w_idx in enumerate(members[split:]):
                    tags[w_idx] = "B-FAMILY" if k == 0 else "I-FAMILY"
                return
        # 2. Standard multi-author list right under title (also allowed one region further
        # down when a non-abstract sidebar/copyright block sits between title and byline).
        names: list[list[list[int]]] = []
        i, stop = members[0], members[-1] + 1
        ok = True
        while i < stop:
            if words[i].text in _LIST_SEPARATORS or _is_connective(words[i].text):
                i += 1
                continue
            units = _name_units(inp, tags, i, stop)
            if not _whole_name(inp, units):
                ok = False
                break
            names.append(units)
            i = units[-1][-1] + 1
        if ok and len(names) >= _MIN_NAME_UNITS:
            for units in names:
                _tag_whole_name(inp, tags, units)
            return


# A subtitle in a line of its own: "A Pilot Study", "Phase-2 Study".
_SUBTITLE_RE = re.compile(r"(?:an?|phase)\b", re.IGNORECASE)

# A list of names that the tagger took for an address holds at least this many.
_MIN_LISTED_NAMES = 3


def _byline_read_as_affiliation(inp: TaggerInput, tags: list[str]) -> None:
    """Tag the list of names that the tagger took for an address, when no author is tagged.

    The region is on the first page, names no institution and no country, and is
    made of whole names, separators and marks only: "Ada Reed a,b, Ben Heron c,
    Cy Marn a". Three cities look like three names, but have no marks or initials.
    """
    from bibr.extract.affiliation_rules import _is_country

    words = inp.words
    tagged = sorted({words[i].region for i, tag in enumerate(tags) if _field(tag) == "AFFILIATION"})
    for region in tagged:
        members = [i for i, word in enumerate(words) if word.region == region]
        if inp.regions[region].page != inp.regions[words[0].region].page or any(
            _field(tags[i]) not in (None, "AFFILIATION", "AFF_MARK", "AUTHOR_MARK")
            or _INSTITUTION_RE.search(words[i].text)
            for i in members
        ):
            continue
        names: list[list[list[int]]] = []
        marks: list[int] = []
        i, stop = members[0], members[-1] + 1
        while i < stop:
            text = words[i].text
            if text in _LIST_SEPARATORS or _is_connective(text):
                i += 1
            elif names and (
                _letter_key(text)
                or _is_symbol_mark(text)
                or (text.isdigit() and len(text) <= 2)
                or all(_raised(inp, i))
            ):
                marks.append(i)
                i += 1
            else:
                units = _name_units(inp, tags, i, stop)
                if not _whole_name(inp, units) or _is_country(
                    " ".join(words[j].text for unit in units for j in unit)
                ):
                    break
                names.append(units)
                i = units[-1][-1] + 1
        else:
            if len(names) >= _MIN_LISTED_NAMES and (
                marks
                or any(
                    _SINGLE_INITIAL_RE.match(words[j].text)
                    for units in names
                    for unit in units
                    for j in unit
                )
            ):
                for i in members:
                    tags[i] = "O"
                for units in names:
                    _tag_whole_name(inp, tags, units)
                for i in marks:
                    tags[i] = "B-AUTHOR_MARK"
                return


# Trailing metadata regions or non-title lines that a tagger can run I-TITLE into.
_TITLE_TAIL_REGION_RE = re.compile(
    r"^\W*(?:"
    r"priority\s+\d+\s*\([^)]*category[^)]*\)"
    r"|research\s+category\b"
    r"|submission\s+id\s*[:#]"
    r"|article\s+(?:info|history|type)\b"
    r"|presenters?\s*[:：]?"
    r"|(?:key\s*words?|keywords?|キーワード)\s*[:：]"
    r")",
    re.IGNORECASE,
)
_TITLE_TAIL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"[○●◎]\s*[\u3400-\u9fff\u3040-\u30ff\u3005]{2,}"
    r"|(?:key\s*words?|keywords?|キーワード)\s*[:：]"
    r")",
    re.IGNORECASE,
)
_CYRILLIC_INITIAL_RE = re.compile(r"^[А-ЯЁІЇЄҐ]$")
_CYRILLIC_SURNAME_RE = re.compile(
    r"^(?:[А-ЯЁІЇЄҐ][а-яёіїєґ]{2,}(?:-[А-ЯЁІЇЄҐ][а-яёіїєґ]{2,})?"
    r"|[А-ЯЁІЇЄҐ]{3,}(?:-[А-ЯЁІЇЄҐ]{2,})?)$"
)
_CYRILLIC_NOT_SURNAME = frozenset(
    {
        "удк",
        "ббк",
        "грнти",
        "аннотация",
        "резюме",
        "введение",
        "статья",
        "рис",
        "табл",
        "университет",
        "институт",
        "академия",
        "факультет",
        "кафедра",
        "лаборатория",
        "центр",
        "отдел",
    }
)
_CJK_NAME_CHAR_RE = re.compile(r"^[\u3400-\u9fff\u3040-\u30ff\u3005]$")
_JP_PRESENTER_MARKERS = frozenset({"○", "●", "◎"})


def _trim_title_tail_tags(inp: TaggerInput, tags: list[str], lines: list[tuple[int, int]]) -> None:
    """Clear TITLE tags bled into trailing conference-category regions or
    post-title presenter/keyword lines inside a TITLE region."""
    title_words = [i for i, t in enumerate(tags) if _field(t) == "TITLE"]
    if not title_words:
        return
    # 1. Trailing non-title lines inside a TITLE-bearing region (e.g. "○芝崎良典 1"
    #    or "キーワード：..." printed under a Japanese subtitle in one layout box).
    by_region: dict[int, list[int]] = {}
    for i in title_words:
        by_region.setdefault(inp.words[i].region, []).append(i)
    for reg_words in by_region.values():
        line_groups: dict[int, list[int]] = {}
        for i in reg_words:
            line_groups.setdefault(lines[i][1], []).append(i)
        ordered_lines = sorted(line_groups)
        cut_line: int | None = None
        for pos, line_no in enumerate(ordered_lines):
            if pos == 0 and len(by_region) == 1:
                continue
            line_words = line_groups[line_no]
            text = _printed(inp, line_words)
            if _TITLE_TAIL_LINE_RE.match(text):
                cut_line = line_no
                break
        if cut_line is not None:
            for line_no in ordered_lines:
                if line_no >= cut_line:
                    for i in line_groups[line_no]:
                        tags[i] = "O"
    # 2. Whole trailing TITLE region opening with a conference/submission metadata
    #    label (e.g. "Priority 1 (Research Category)") after a real title region.
    title_words = [i for i, t in enumerate(tags) if _field(t) == "TITLE"]
    runs = _region_runs(inp, title_words)
    while len(runs) >= 2:
        tail_text = " ".join(_printed(inp, runs[-1]).split())
        if not _TITLE_TAIL_REGION_RE.match(tail_text):
            break
        for i in runs[-1]:
            tags[i] = "O"
        runs.pop()


def _parse_cyrillic_author_line(
    inp: TaggerInput, row: list[int]
) -> list[tuple[list[int], list[int], list[int]]] | None:
    """Parse a full printed line of Cyrillic initial+surname author(s).

    Matches ``Н. О. Садовникова``, ``В.В. Шишков``, ``Иванов И. И.``, or a
    comma-separated list of such names (with optional digit/symbol marks).
    Returns ``[(given_words, family_words, mark_words), ...]`` or ``None`` if
    any token on the line does not fit cleanly.
    """
    words = inp.words
    n = len(row)
    pos = 0
    parsed: list[tuple[list[int], list[int], list[int]]] = []

    def _consume_initials(start: int) -> tuple[list[int], int] | None:
        idx = start
        toks: list[int] = []
        count = 0
        while idx + 1 < n and count < 2:
            if (
                _CYRILLIC_INITIAL_RE.fullmatch(words[row[idx]].text)
                and words[row[idx + 1]].text == "."
            ):
                toks.extend((row[idx], row[idx + 1]))
                idx += 2
                count += 1
            else:
                break
        return (toks, idx) if count >= 1 else None

    def _is_cyrillic_surname(word_idx: int) -> bool:
        tok = words[word_idx].text
        return (
            bool(_CYRILLIC_SURNAME_RE.fullmatch(tok))
            and tok.casefold() not in _CYRILLIC_NOT_SURNAME
            and not _INSTITUTION_RE.search(tok)
        )

    while pos < n:
        if parsed:
            sep = words[row[pos]].text
            if sep in _LIST_SEPARATORS or sep.casefold() in {"и", "and", "&"}:
                pos += 1
                if pos >= n:
                    return None
            else:
                return None
        given: list[int]
        family: list[int]
        if (init := _consume_initials(pos)) is not None:
            given, after_init = init
            if after_init >= n or not _is_cyrillic_surname(row[after_init]):
                return None
            family = [row[after_init]]
            pos = after_init + 1
        elif _is_cyrillic_surname(row[pos]):
            family = [row[pos]]
            if (init := _consume_initials(pos + 1)) is None:
                return None
            given, pos = init
        else:
            return None
        marks: list[int] = []
        while pos < n:
            tok = words[row[pos]].text
            if (tok.isdigit() and len(tok) <= 2) or tok in _SYMBOL_MARKS:
                marks.append(row[pos])
                pos += 1
            elif marks and tok == "," and pos + 1 < n and words[row[pos + 1]].text.isdigit():
                # The comma in Иванов¹,² separates keys, not two authors.
                marks.append(row[pos])
                pos += 1
            else:
                break
        parsed.append((given, family, marks))
    return parsed or None


def _parse_jp_presenter_line(
    inp: TaggerInput, row: list[int]
) -> list[tuple[list[int], list[int], list[int]]] | None:
    """Read a presenter line or a list of explicitly spaced, keyed Japanese names."""
    words = inp.words
    if len(row) < 3:
        return None
    presenter = words[row[0]].text in _JP_PRESENTER_MARKERS
    separators = _LIST_SEPARATORS
    n = len(row)
    pos = 0
    parsed: list[tuple[list[int], list[int], list[int]]] = []
    while pos < n:
        if words[row[pos]].text in _JP_PRESENTER_MARKERS:
            pos += 1
        elif parsed and words[row[pos]].text in separators:
            pos += 1
            if pos < n and words[row[pos]].text in _JP_PRESENTER_MARKERS:
                pos += 1
        elif parsed:
            return None
        chars: list[int] = []
        while (
            pos < n
            and words[row[pos]].text not in separators
            and _CJK_NAME_CHAR_RE.fullmatch(words[row[pos]].text)
        ):
            chars.append(row[pos])
            pos += 1
        # A foreign author's name can be printed in the same family-first
        # order between two middle dots in an otherwise Japanese byline.
        if (
            not chars
            and parsed
            and pos + 1 < n
            and words[row[pos - 1]].text == "・"
            and all(re.fullmatch(r"[A-Z][a-z]+", words[i].text) for i in row[pos : pos + 2])
        ):
            chars = row[pos : pos + 2]
            pos += 2
        if not 2 <= len(chars) <= 7:
            return None
        marks: list[int] = []
        while pos < n:
            tok = words[row[pos]].text
            if (tok.isdigit() and len(tok) <= 2) or tok in _SYMBOL_MARKS:
                marks.append(row[pos])
                pos += 1
            else:
                break
        # Split family vs given on an explicit space if printed, else standard 2+k.
        split: int | None = None
        for k in range(1, len(chars)):
            gap = inp.text[words[chars[k - 1]].end : words[chars[k]].start]
            if any(c.isspace() for c in gap):
                split = k
                break
        if not presenter and (not marks or split is None):
            return None
        if split is None:
            split = 1 if len(chars) == 2 else 2
        parsed.append((chars[split:], chars[:split], marks))
    if not presenter and len(parsed) < 2:
        return None
    return parsed or None


def _tag_names(tags: list[str], parsed: list[tuple[list[int], list[int], list[int]]]) -> None:
    for given, family, marks in parsed:
        for name_field, indices in (("GIVEN", given), ("FAMILY", family), ("AUTHOR_MARK", marks)):
            for k, i in enumerate(indices):
                tags[i] = ("I-" if k else "B-") + name_field


def _align_mixed_byline(inp: TaggerInput, row: list[int], tags: list[str]) -> None:
    """A Latin name in a family-first list may be tagged in Western order.

    Only reverse it if the parallel Latin byline prints that exact pair
    in the opposite order, in the same position with the same markers.
    """
    parsed = _parse_jp_presenter_line(inp, row)
    if not parsed or len(parsed) < 2:
        return
    keys = [_printed(inp, marks) for _, _, marks in parsed]
    if len(set(keys)) < 2:
        return
    start = inp.words[row[0]].region + 1
    for i in range(start, len(inp.regions) - 1):
        title, byline = inp.regions[i : i + 2]
        if title.page or byline.page:
            return
        if title.label != "doc_title":
            continue
        if _title_script(title.text) != "LATIN":
            return
        parts = re.split(r"([†‡*§¶]+)", byline.text)
        if parts[1::2] != keys:
            return
        for (given, family, _), segment in zip(parsed, parts[::2], strict=False):
            if len(given) != 1 or len(family) != 1:
                continue
            first, last = family[0], given[0]
            if tags[first] != "B-GIVEN" or tags[last] != "B-FAMILY":
                continue
            a, b = inp.words[first].text, inp.words[last].text
            if a.isascii() and b.isascii() and segment.split()[-2:] == [b, a]:
                tags[first], tags[last] = "B-FAMILY", "B-GIVEN"
        return


def _adjacent_scripted_byline(inp: TaggerInput, tags: list[str], spans: list[Span]) -> None:
    """A complete byline in its own box can be tagged as affiliation or abstract.

    Check only the immediate neighbours of the first matching layout title,
    as a whole (commas may wrap). Keep an existing byline unless it belongs
    to the parallel title with the very same sequence of affiliation keys.
    """
    title = _first(spans, "TITLE")
    if title is None:
        # A completely missed layout title needs the stronger evidence of
        # a neighbouring list of several names with explicit initials.
        region = next((i for i, r in enumerate(inp.regions) if r.label == "doc_title"), -1)
        if region < 0:
            return
    else:
        region = inp.words[title.words[0]].region
    head = inp.regions[region]
    if head.page != 0 or head.label != "doc_title":
        return
    script = _title_script(head.text)
    if script not in {"CJK", "CYRILLIC"}:
        return
    names = [s for s in spans if s.field in _NAME_FIELDS]
    for target in (region + 1, region - 1):
        if not 0 <= target < len(inp.regions):
            continue
        box = inp.regions[target]
        if box.page != 0 or box.label not in {"text", "paragraph_title", "vision_footnote"}:
            continue
        row = [i for i, w in enumerate(inp.words) if w.region == target]
        if script == "CJK" and any(_field(tags[i]) in _NAME_FIELDS for i in row):
            _align_mixed_byline(inp, row, tags)
            continue
        if not row or any(_field(tags[i]) not in {None, "ABSTRACT", "AFFILIATION"} for i in row):
            continue
        if script == "CYRILLIC":
            # The existing scan below the title handles single untagged
            # lines, including a succession of author/affiliation blocks.
            if target > region and all(tags[i] == "O" for i in row):
                continue
            parsed = _parse_cyrillic_author_line(inp, row)
        else:
            parsed = _parse_jp_presenter_line(inp, row)
        if not parsed:
            continue
        if title is None:
            indices = [i for i, w in enumerate(inp.words) if w.region == region]
            if (
                script != "CYRILLIC"
                or len(parsed) < 2
                or names
                or len(indices) < 4
                or any(tags[i] != "O" for i in indices)
            ):
                continue
            for k, i in enumerate(indices):
                tags[i] = "B-TITLE" if k == 0 else "I-TITLE"
        if names:
            if script != "CJK" or not any(
                r.label == "doc_title" and _title_script(r.text) == "LATIN"
                for r in inp.regions[target + 1 : inp.words[names[0].words[0]].region]
            ):
                continue
            marks = [s for s in spans if s.field == "AUTHOR_MARK"]
            if [s.text for s in marks] != [_printed(inp, keys) for _, _, keys in parsed]:
                continue
            for span in names + marks:
                for i in span.words:
                    tags[i] = "O"
        for i in row:
            tags[i] = "O"
        _tag_names(tags, parsed)
        return


def _byline_under_title_scripted(
    inp: TaggerInput,
    tags: list[str],
    spans: list[Span],
    lines: list[tuple[int, int]],
) -> None:
    """Recover untagged Cyrillic (initial+surname) or Japanese presenter
    (``○Name``) authors printed between the title and abstract on page 0 when
    the tagger produced zero authors."""
    words = inp.words
    title = _first(spans, "TITLE")
    if title is not None:
        title_last_word = next((s for s in reversed(spans) if s.field == "TITLE"), title).words[-1]
        title_region = words[title_last_word].region
    else:
        doc_title_region = max(
            (ri for ri, reg in enumerate(inp.regions) if reg.label == "doc_title"),
            default=None,
        )
        if doc_title_region is None:
            return
        title_region = doc_title_region
        title_last_word = max(
            (i for i, w in enumerate(words) if w.region == doc_title_region),
            default=-1,
        )
    abstract_span = _first(spans, "ABSTRACT")
    stop_word = abstract_span.words[0] if abstract_span is not None else len(words)
    max_region = min(len(inp.regions), title_region + 12)

    candidate_rows: list[list[int]] = []
    seen_keys: dict[tuple[int, int], list[int]] = {}
    for i in range(title_last_word + 1, stop_word):
        reg_idx = words[i].region
        if reg_idx >= max_region:
            break
        reg = inp.regions[reg_idx]
        if reg.page != 0 or reg.label in {"header", "footer", "page_number"}:
            continue
        key = lines[i]
        if key not in seen_keys:
            seen_keys[key] = []
            candidate_rows.append(seen_keys[key])
        seen_keys[key].append(i)

    # Pass 1: Cyrillic initial+surname author lines (collect across regions since
    # Russian papers often interleave author -> affiliation -> email blocks).
    found_cyrillic = False
    for row in candidate_rows:
        if any(_field(tags[i]) is not None for i in row):
            continue
        if (parsed := _parse_cyrillic_author_line(inp, row)) is not None:
            _tag_names(tags, parsed)
            found_cyrillic = True
    if found_cyrillic:
        return

    # Pass 2: Japanese conference presenter line ("○芝崎良典 1").
    for row in candidate_rows:
        if any(_field(tags[i]) is not None for i in row):
            continue
        if (parsed := _parse_jp_presenter_line(inp, row)) is not None:
            _tag_names(tags, parsed)
            return


def _byline_above_title(
    inp: TaggerInput, tags: list[str], spans: list[Span], lines: list[tuple[int, int]]
) -> None:
    """Tag honorific-prefixed authors printed ABOVE the title when no author is tagged.

    Central/Eastern European layouts often print each author above the title with an
    academic honorific ("dr Bartosz Straszak, prof. UV" / "dr Paweł Łabuz"). Fires
    only when no author was found below or beside the title, and requires an explicit
    academic honorific opening a line before the title followed by a whole person name.
    """
    words = inp.words
    title = _first(spans, "TITLE")
    if title is None:
        return
    title_region = words[title.words[0]].region
    if title_region <= 0:
        return
    rows: dict[tuple[int, int], list[int]] = {}
    for i, w in enumerate(words):
        if w.region < title_region:
            rows.setdefault(lines[i], []).append(i)
    for row in rows.values():
        if len(row) < 3 or any(_field(tags[i]) not in (None, "FURNITURE") for i in row):
            continue
        i = 0
        # Consume one or two honorific tokens ("dr", "dr.", "dr hab.", "prof. dr").
        matched_honorific = False
        while i < len(row):
            tok = words[row[i]].text
            if tok == ".":
                i += 1
                continue
            if _ABOVE_TITLE_HONORIFIC_RE.fullmatch(tok) or tok.casefold() in {"hab", "hab."}:
                matched_honorific = True
                i += 1
                continue
            break
        if not matched_honorific or i >= len(row):
            continue
        # Stop before trailing comma/credentials (", prof. UV") or institution words.
        stop = row[-1] + 1
        for k in range(i, len(row)):
            tok = words[row[k]].text
            if tok in _LIST_SEPARATORS or _INSTITUTION_RE.search(tok):
                stop = row[k]
                break
        if stop <= row[i]:
            continue
        units = _name_units(inp, tags, row[i], stop)
        if units and _whole_name(inp, units):
            _tag_whole_name(inp, tags, units)


# A patronymic printed lower-case at the end of a name ("Sarvinoz Xayrulla qizi").
_PATRONYMICS = frozenset(
    {"qizi", "qizı", "kizi", "ugli", "o‘g‘li", "o'g'li", "ogli", "oglu", "uulu", "kyzy"}
)


def _word_lines(inp: TaggerInput) -> list[tuple[int, int]]:
    """(region, printed line) of every word.

    The tagger input joins a region's lines with spaces (``contract._region_text``),
    so where a line ends is read back from the region's own text: the same
    substitution, with the offsets of the joins kept.
    """
    region_start: dict[int, int] = {}
    for word in inp.words:
        region_start.setdefault(word.region, word.start)
    cuts: dict[int, list[int]] = {}
    for pos, region in enumerate(inp.regions):
        parts = re.split(r"\s*\n\s*", region.text or "")
        joined = " ".join(parts)
        lead = len(joined) - len(joined.lstrip())
        at, marks = 0, []
        for part in parts[:-1]:
            at += len(part)
            marks.append(at - lead)
            at += 1
        cuts[pos] = marks
    return [
        (w.region, bisect.bisect_right(cuts.get(w.region, []), w.start - region_start[w.region]))
        for w in inp.words
    ]


def _name_or_patronymic(text: str) -> bool:
    return _is_name_word(text) or text.casefold() in _PATRONYMICS


def _one_name_per_line(inp: TaggerInput, tags: list[str], lines: list[tuple[int, int]]) -> None:
    """Retag a byline that prints one whole name per line and no separators.

    The tagger cannot see the line breaks, so "Nikolai Haahjem Eftedal / Thomas
    Haarklau Kleppestø" comes out as "Nikolai Haahjem" and "Eftedal Thomas
    Haarklau Kleppestø". Only when a tagged name runs over a line break and every
    line of the region reads as one whole name.
    """
    words = inp.words
    by_region: dict[int, list[int]] = {}
    for i, word in enumerate(words):
        by_region.setdefault(word.region, []).append(i)
    for members in by_region.values():
        if not any(_field(tags[i]) in _NAME_FIELDS for i in members):
            continue
        if any(_field(tags[i]) not in (None, "GIVEN", "FAMILY") for i in members):
            continue
        if any(words[i].text in _LIST_SEPARATORS or _is_connective(words[i].text) for i in members):
            continue
        rows: dict[tuple[int, int], list[int]] = {}
        for i in members:
            rows.setdefault(lines[i], []).append(i)
        if len(rows) < _MIN_NAME_UNITS:
            continue
        crosses = any(
            _field(tags[i]) in _NAME_FIELDS
            and tags[i].startswith("I-")
            and lines[i] != lines[i - 1]
            for i in members[1:]
        ) or any(
            # a given name at a line end whose family starts the next line
            _field(tags[a]) == "GIVEN" and _field(tags[b]) == "FAMILY" and lines[a] != lines[b]
            for a, b in zip(members, members[1:], strict=False)
        )
        if not crosses:
            continue
        readings = []
        for row in rows.values():
            units = _name_units(inp, tags, row[0], row[-1] + 1)
            if not units or units[-1][-1] != row[-1] or not _whole_name(inp, units):
                break
            readings.append(units)
        else:
            for units in readings:
                _tag_whole_name(inp, tags, units)


# The most letters run-together initials print ("AJ"): a longer word in
# capitals is a surname.
_MAX_INITIALS_LETTERS = 2


def _surname_in_capitals(inp: TaggerInput, author: _Author, run: list[int]) -> bool:
    """Whether a family name tagged alone is printed in capitals and the words after
    it are not: "KOVAR Tilen", a surname set apart the way many bylines print it,
    with the given name after it. Initials are in capitals too ("J. Smith", "AJ
    Smith", "J.R. Smith"): a word with a period, or of two letters or fewer, is
    read as one, so a two-letter surname in capitals ("LI Wei") reads as before."""
    family = " ".join(s.text for s in author.family)
    return (
        "." not in family
        and sum(c.isalpha() for c in family) > _MAX_INITIALS_LETTERS
        and family.isupper()
        and not all(inp.words[j].text.isupper() for j in run)
    )


def _complete_lines(
    inp: TaggerInput, tags: list[str], authors: list[_Author], lines: list[tuple[int, int]]
) -> None:
    """Finish the last name on a printed line from the words left on that line.

    "Agung/GIVEN Nugraha/FAMILY Nursya’bana", "Suhaila/GIVEN Saleem/FAMILY
    Kareem/AFFILIATION" (the affiliation starting on the next line) and
    "Faried/FAMILY Dirgantara Putra": name words that run on to the end of the
    author's line are the rest of the name. An author with one part only, starting
    its line, takes the name words after it even when the line goes on
    ("Imamul/FAMILY Arifin S,Sy."). A given name alone printed right after a
    whole name on the same line, ending it, is the rest of that name's family
    ("Camila V. Bordón Gabriele/GIVEN"). A family name tagged alone stays the
    family name when it is printed in capitals and the words after it are not
    (:func:`_surname_in_capitals`): they are its given name.
    """
    words = inp.words
    n = len(words)
    for pos, author in enumerate(authors):
        line = lines[author.first_word]
        if lines[author.last_word] != line or _is_publisher(author):
            continue
        nxt = authors[pos + 1] if pos + 1 < len(authors) else None
        if nxt is not None and lines[nxt.first_word] == line:
            joinable = (
                nxt.first_word == author.last_word + 1
                and nxt.given
                and not nxt.family
                and not _is_publisher(nxt)
                and author.given
                and author.family
                and lines[nxt.last_word] == line
                and (pos + 2 >= len(authors) or lines[authors[pos + 2].first_word] != line)
                and (nxt.last_word + 1 >= n or lines[nxt.last_word + 1] != line)
                and all(
                    _name_or_patronymic(words[i].text)
                    for s in (*nxt.given, *nxt.family)
                    for i in s.words
                )
            )
            if joinable:
                last = _field(tags[author.last_word])
                for s in (*nxt.given, *nxt.family):
                    for i in s.words:
                        tags[i] = f"I-{last}"
            continue
        i = author.last_word + 1
        run: list[int] = []
        while (
            i < n
            and lines[i] == line
            and _field(tags[i]) in (None, "AFFILIATION")
            and _name_or_patronymic(words[i].text)
        ):
            run.append(i)
            i += 1
        if not run:
            continue
        at_line_end = i >= n or lines[i] != line
        affiliated = [j for j in run if _field(tags[j]) == "AFFILIATION"]
        # Only the head of an affiliation that goes on past the line: the
        # tagger glued the line's last name word onto the next line's text.
        if affiliated and (
            not at_line_end or i >= n or tags[i] != "I-AFFILIATION" or affiliated[0] != run[0]
        ):
            continue
        one_part = bool(author.given) != bool(author.family)
        starts_line = author.first_word == 0 or lines[author.first_word - 1] != line
        if len(run) > _MAX_GIVEN_UNITS or not (
            at_line_end or (one_part and starts_line and not affiliated)
        ):
            continue
        if (
            one_part
            and author.family
            and not author.given
            and _surname_in_capitals(inp, author, run)
        ):
            for k, j in enumerate(run):
                tags[j] = "I-GIVEN" if k else "B-GIVEN"
            continue
        if one_part and author.family and not author.given:
            # "Faried/FAMILY Dirgantara Putra": the tagged word starts the name.
            for s in author.family:
                for j in s.words:
                    tags[j] = "B-GIVEN" if j == author.family[0].words[0] else "I-GIVEN"
            for k, j in enumerate(run):
                tags[j] = "I-FAMILY" if k else "B-FAMILY"
            continue
        if one_part and author.given and not author.family:
            for k, j in enumerate(run):
                tags[j] = "I-FAMILY" if k else "B-FAMILY"
            continue
        last = _field(tags[author.last_word])
        for j in run:
            tags[j] = f"I-{last}"


def _names_inside_repeated_affiliations(
    inp: TaggerInput, tags: list[str], spans: list[Span], lines: list[tuple[int, int]]
) -> None:
    """Split a name line out of an affiliation printed on both sides of it.

    A byline stacked author by author prints each name on a line of its own and
    the affiliation under it, so "Faculty of Law, Norland University / Ivo Marn /
    Faculty of Law, Norland University" comes out as one affiliation span. A
    line inside such a span is the next author when it reads as one whole name
    and no institution, and the span's lines before it are printed again, word
    for word, right after it.
    """
    words = inp.words
    for span in spans:
        if span.field != "AFFILIATION":
            continue
        rows: dict[tuple[int, int], list[int]] = {}
        for i in span.words:
            rows.setdefault(lines[i], []).append(i)
        keys = list(rows)
        for pos in range(1, len(keys) - 1):
            row = rows[keys[pos]]
            units = _name_units(inp, tags, row[0], row[-1] + 1)
            if not units or units[-1][-1] != row[-1] or not _whole_name(inp, units):
                continue
            if any(_INSTITUTION_RE.search(words[i].text) for i in row):
                continue
            before = [_fold(words[i].text) for key in keys[:pos] for i in rows[key]]
            after = [_fold(words[i].text) for key in keys[pos + 1 :] for i in rows[key]]
            if after[: len(before)] != before:
                continue
            _tag_whole_name(inp, tags, units)
            tags[rows[keys[pos + 1]][0]] = "B-AFFILIATION"
            break


# Keyed authors that show a list keys every name: one key alone may be a note's.
_MIN_KEYED_AUTHORS = 2


def _ends_with_keys(tags: list[str], author: _Author) -> bool:
    return author.last_word + 1 < len(tags) and _field(tags[author.last_word + 1]) == "AUTHOR_MARK"


def _keyed_last_name(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag the last name of a keyed list that the tagger left out.

    "Ada Kell1, Bea Moss2, ivo3": when every author of the list carries a key,
    the words between the last author's separator (and a connective) and the
    next key are one more author, whatever their case; the last of them is the
    family name. Only in the byline's region, or the next one when the list
    runs on into it, and never a title, a degree or an institution word.
    """
    words = inp.words
    n = len(words)
    if len(authors) < _MIN_KEYED_AUTHORS or not all(_ends_with_keys(tags, a) for a in authors):
        return
    i = authors[-1].last_word + 1
    while i < n and _field(tags[i]) == "AUTHOR_MARK":
        i += 1
    if i >= n or words[i].text not in _LIST_SEPARATORS:
        return
    i += 1
    if i < n and _is_connective(words[i].text):
        i += 1
    run: list[int] = []
    while i < n and tags[i] == "O" and words[i].text.isalpha() and len(run) < _MAX_NAME_UNITS:
        run.append(i)
        i += 1
    if not run or i >= n or _field(tags[i]) != "AUTHOR_MARK":
        return
    region = words[authors[-1].last_word].region
    if any(words[j].region != region for j in run) and words[run[0]].region != region + 1:
        return
    if any(
        words[j].text.casefold() in _NOT_GIVEN_WORDS or _INSTITUTION_RE.search(words[j].text)
        for j in run
    ):
        return
    for k, j in enumerate(run):
        name = "FAMILY" if k == len(run) - 1 else "GIVEN"
        tags[j] = f"{'B' if k in (0, len(run) - 1) else 'I'}-{name}"


def _given_across_regions(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag the given name a region break cut off a family name.

    "Ada Kell, Ivo" ending one region and "Marn2, and Bea Moss" opening the
    next: the layout split the byline at a line break, and the family name
    opening the region takes the name words that end the region before it, back
    to a separator or a connective. Only when that region holds tagged names.
    """
    words = inp.words
    for author in authors:
        first = author.first_word
        if author.given or not author.family or first == 0:
            continue
        region = words[first - 1].region
        if region == words[first].region:
            continue
        i = first - 1
        picked: list[int] = []
        while (
            i >= 0
            and words[i].region == region
            and tags[i] == "O"
            and _is_name_word(words[i].text)
            and len(picked) < _MAX_GIVEN_UNITS
        ):
            picked.append(i)
            i -= 1
        if not picked or i < 0 or words[i].region != region:
            continue
        if words[i].text not in _LIST_SEPARATORS and not _is_connective(words[i].text):
            continue
        if not any(
            _field(tags[j]) in _NAME_FIELDS for j in range(i, -1, -1) if words[j].region == region
        ):
            continue
        for k, j in enumerate(sorted(picked)):
            tags[j] = "I-GIVEN" if k else "B-GIVEN"


_EMAIL_PART_SEPARATORS_RE = re.compile(r"[._\-]")
# An address that spells a name: a given and a family part ("ivo.marn@").
_EMAIL_NAME_PARTS = 2
# Words of an office's or a role's address, which spells no one's name
# ("editorial.office@", "data.availability@").
_ROLE_ADDRESS_WORDS = frozenset(
    {"editorial", "editor", "office", "data", "availability", "contact", "journal", "support"}
    | {"admin", "info", "press", "secretariat", "team", "help", "desk", "service", "general"}
    | {"enquiries", "inquiries", "submissions", "permissions", "reprints", "media", "managing"}
)


def _names_from_emails(inp: TaggerInput, tags: list[str], spans: list[Span]) -> None:
    """Tag a name the tagger left out that its address spells.

    A byline that runs on in prose ("Ada Kell is at Norland University, Ivo Marn
    studies with Bea Moss ... ivo.marn@vela.example") holds no list for
    :func:`_names_between` to read. Two untagged capitalised words printed next
    to each other before the address, in its region, that are the address's two
    local parts in order, are a given and a family name. Not when either part
    already is a word of a tagged name: the address is then that author's, and
    the words its name printed once more ("Correspondence: Ada Kell"). Nor when
    the two words are printed as a label ("Norland Lab: norland.lab@"), or either
    part is a role's or an office's word (``_ROLE_ADDRESS_WORDS``): an office's
    address spells the office's name ("Editorial Office editorial.office@").
    """
    words = inp.words
    known = {
        words[i].text.casefold()
        for author in _group_authors(spans, inp)
        for s in (*author.given, *author.family)
        for i in s.words
    }
    for span in spans:
        if span.field != "EMAIL" or "@" not in span.text:
            continue
        local = span.text.split("@", 1)[0].replace(" ", "").casefold()
        parts = [p for p in _EMAIL_PART_SEPARATORS_RE.split(local) if p]
        if len(parts) != _EMAIL_NAME_PARTS or any(
            p in known or p in _ROLE_ADDRESS_WORDS for p in parts
        ):
            continue
        region = words[span.words[0]].region
        members = [i for i in range(span.words[0]) if words[i].region == region]
        for a, b in zip(members, members[1:], strict=False):
            if (
                b == a + 1
                and tags[a] == tags[b] == "O"
                and _is_name_word(words[a].text)
                and _is_name_word(words[b].text)
                and [words[a].text.casefold(), words[b].text.casefold()] == parts
                and not (b + 1 < len(words) and words[b + 1].text == ":")
            ):
                tags[a], tags[b] = "B-GIVEN", "B-FAMILY"
                break


def _listed_after(inp: TaggerInput, tags: list[str], before: _Author, author: _Author) -> bool:
    """Whether only separators, keys, connectives and fillers stand between two authors."""
    words = inp.words
    return all(
        words[i].text in _LIST_SEPARATORS
        or _is_connective(words[i].text)
        or _field(tags[i]) in ("AUTHOR_MARK", "AFF_MARK")
        or words[i].text.casefold() in _BYLINE_FILLERS
        for i in range(before.last_word + 1, author.first_word)
    )


# Capitalised words an institution's name may print between its eponym and the
# institution word ("Ivo Marn Volga State University").
_MAX_EPONYM_GAP_WORDS = 3


def _opens_line(inp: TaggerInput, tags: list[str], i: int, lines: list[tuple[int, int]]) -> bool:
    """Whether only keys, marks and titles stand before word ``i`` on its line
    ("2 Ivo Marn", "Dr. Ivo Marn")."""
    words = inp.words
    j = i - 1
    while j >= 0 and lines[j] == lines[i]:
        text = words[j].text
        if not (
            _field(tags[j]) in ("AUTHOR_MARK", "AFF_MARK")
            or text.isdigit()
            or text in _SYMBOL_MARKS
            or text == "."
            or text.casefold() in _HONORIFICS
        ):
            return False
        j -= 1
    return True


def _names_an_institution(
    inp: TaggerInput,
    tags: list[str],
    author: _Author,
    lines: list[tuple[int, int]],
    *,
    same_region: bool = False,
) -> bool:
    """Whether the name is an eponym: printed inside a line, not opening it, and an
    institution word follows it on its line after nothing but a few capitalised
    words ("Faculty of Law, Ivo Marn State University"). A name opening its line,
    after its key or title at most, is the author whose affiliation the line goes
    on with ("2 Ada Kell Assistant Professor, Department of Law") — UNLESS an
    earlier author already occupies the same region and an ``AFFILIATION``-tagged
    institution head immediately follows the name on its line ("John B. Holbein /
    Associate Professor / Frank Batten School of Leadership...")."""
    words = inp.words
    line = lines[author.last_word]
    if _opens_line(inp, tags, author.first_word, lines):
        if not same_region:
            return False
        nxt = author.last_word + 1
        if nxt >= len(words) or lines[nxt] != line or _field(tags[nxt]) != "AFFILIATION":
            return False
        text = words[nxt].text
        return bool(_INSTITUTION_RE.search(text) or _INSTITUTION_RE.search(f"{text} of"))
    i = author.last_word + 1
    while i < len(words) and lines[i] == line and i - author.last_word <= _MAX_EPONYM_GAP_WORDS + 1:
        text = words[i].text
        if text in _LIST_SEPARATORS or not text[:1].isupper():
            return False
        if _INSTITUTION_RE.search(text) or _INSTITUTION_RE.search(f"{text} of"):
            return True
        i += 1
    return False


def _names_a_place(inp: TaggerInput, author: _Author, lines: list[tuple[int, int]]) -> bool:
    """Whether the name is a place in an address: an institution word earlier on its
    line, and a country after one separator closing the line ("Faculty of Law,
    Norland University, Vela Dora, Vietnam")."""
    from bibr.extract.affiliation_rules import _is_country

    words = inp.words
    n = len(words)
    line = lines[author.last_word]
    comma = author.last_word + 1
    if comma + 1 >= n or words[comma].text not in _LIST_SEPARATORS or lines[comma + 1] != line:
        return False
    i = comma + 1
    while i < n and lines[i] == line and words[i].text not in _LIST_SEPARATORS:
        i += 1
    closes = (
        i >= n
        or lines[i] != line
        or (words[i].text in _LIST_SEPARATORS and (i + 1 >= n or lines[i + 1] != line))
    )
    if not closes or not _is_country(" ".join(words[j].text for j in range(comma + 1, i))):
        return False
    start = lines[author.first_word]
    return any(
        _INSTITUTION_RE.search(words[j].text) for j in range(author.first_word) if lines[j] == start
    )


def _drop_names_in_affiliations(
    inp: TaggerInput, tags: list[str], authors: list[_Author], lines: list[tuple[int, int]]
) -> None:
    """Untag a name that is part of an institution's name or of its address.

    Affiliation lines print people's names in them: a university named after
    someone ("Ivo Marn State University") and a town named after one ("...,
    Vela Dora, Vietnam"), which the tagger reads as one more author. Only a
    whole name (a given and a family part), never the first author, nor one in
    a list of names (only separators, keys and connectives since the author
    before), nor one a key, an email or an ORCID follows.
    """
    words = inp.words
    for before, author in zip(authors, authors[1:], strict=False):
        if not (author.given and author.family) or _listed_after(inp, tags, before, author):
            continue
        after = author.last_word + 1
        if after < len(words) and _field(tags[after]) in ("AUTHOR_MARK", "EMAIL", "ORCID"):
            continue
        same_region = words[before.first_word].region == words[author.first_word].region
        if _names_an_institution(
            inp, tags, author, lines, same_region=same_region
        ) or _names_a_place(inp, author, lines):
            for s in (*author.given, *author.family):
                for i in s.words:
                    tags[i] = "O"


# What the labels of a printed citation leave after them: "Full citation:".
_CITATION_LABEL_TRIM = " \t:|.-–—"


def _own_citation_regions(inp: TaggerInput) -> tuple[set[int], bool]:
    """The regions printing the paper's own citation, and whether a label names the paper.

    A region opening with a citation label (the labels
    :func:`bibr.extract.self_citation.find_printed_citation` reads: "To cite this
    article:", "Full citation:", "Citation:") is one; a label alone in its region
    makes the next region one. The second value is true when a label says the
    citation is this paper's ("To cite this article") rather than any citation.
    """
    from bibr.extract.self_citation import _cue

    found: set[int] = set()
    names_paper = False
    for pos, region in enumerate(inp.regions):
        text = (region.text or "").strip()
        match, strong = _cue(text)
        if match is None:
            continue
        names_paper = names_paper or strong
        if text[match.end() :].strip(_CITATION_LABEL_TRIM):
            found.add(pos)
        elif pos + 1 < len(inp.regions):
            found.add(pos + 1)
    return found, names_paper


def _own_citation_text(inp: TaggerInput) -> str:
    """The paper's own citation as printed, without its label; "" when the page has none."""
    from bibr.extract.self_citation import _cue

    parts = []
    for r in sorted(_own_citation_regions(inp)[0]):
        text = (inp.regions[r].text or "").strip()
        match, _ = _cue(text)
        parts.append(text[match.end() :].lstrip(" :|-–—.") if match is not None else text)
    return " ".join(part for part in parts if part)


def _drop_own_citation_names(inp: TaggerInput, tags: list[str]) -> None:
    """Untag the names printed in the paper's own citation.

    A cover page or a first-page box prints how to cite the paper ("To cite this
    article: Kell, A., & Moss, B. (2020). ..."), the authors once more, family
    names first, which the tagger reads as a byline: "B." alone comes out as an
    author. The names in it are no byline when the tagger found a name outside
    the citation, or when the label names this paper; with no byline left, the
    authors are read from the citation itself
    (:func:`bibr.extract.self_citation.apply_printed_citation`).
    """
    regions, names_paper = _own_citation_regions(inp)
    if not regions:
        return
    words = inp.words
    outside = any(
        _field(tags[i]) in _NAME_FIELDS for i, w in enumerate(words) if w.region not in regions
    )
    if not (outside or names_paper):
        return
    for i, word in enumerate(words):
        if word.region in regions and _field(tags[i]) in (*_NAME_FIELDS, "AUTHOR_MARK"):
            tags[i] = "O"


def _attach_generational_suffixes(
    inp: TaggerInput, tags: list[str], authors: list[_Author]
) -> None:
    """Attach an untagged generational suffix immediately after a tagged family name.

    Handles printed suffixes the tagger left untagged between ``FAMILY`` and the
    affiliation mark or separator: "Márcio Fernando Tasinafo Júnior 2", "Taft
    Parsons III 2", "John Smith Jr.". Requires a non-name boundary after the
    suffix so titles like "Junior Scientist" are never absorbed.
    """
    words = inp.words
    n = len(words)
    for author in authors:
        if not (author.given and author.family):
            continue
        fam_end = author.family[-1].words[-1]
        if fam_end != author.last_word:
            continue
        j = fam_end + 1
        region = words[fam_end].region
        if j >= n or words[j].region != region or tags[j] != "O":
            continue
        tok = words[j].text
        if tok not in _GENERATIONAL_ROMAN and tok.casefold() not in _GENERATIONAL_SUFFIXES_CI:
            continue
        end = j
        if (
            end + 1 < n
            and words[end + 1].region == region
            and tags[end + 1] == "O"
            and words[end + 1].text == "."
            and words[end + 1].start == words[end].end
        ):
            end += 1
        after = end + 1
        if (
            after < n
            and words[after].region == region
            and tags[after] == "O"
            and words[after].text[:1].isalpha()
            and not _is_connective(words[after].text)
        ):
            continue
        for k in range(j, end + 1):
            tags[k] = "I-FAMILY"


def _rest_of_region(inp: TaggerInput, at: int, fits: Callable[[int], bool]) -> range | None:
    """The words behind *at* in its region, or None when one of them does not fit.

    It stops at the first that does not: a byline can have thousands of names, and each asks.
    """
    words = inp.words
    i = at + 1
    while i < len(words) and words[i].region == words[at].region:
        if not fits(i):
            return None
        i += 1
    return range(at + 1, i)


def _listed_names(inp: TaggerInput, tags: list[str], row: range) -> list[list[list[int]]]:
    """The names in a row of words with nothing but names, separators and marks, else []."""
    names = []
    i = row.start
    while i < row.stop:
        text = inp.words[i].text
        if text in _LIST_SEPARATORS or text in _SYMBOL_MARKS or text.isdigit():
            i += 1
            continue
        units = _name_units(inp, tags, i, row.stop)
        if not _whole_name(inp, units):
            return []
        names.append(units)
        i = units[-1][-1] + 1
    return names


def _byline_on_the_next_page(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag the names at the top of page 2 that go on with the byline of page 1.

    Author manuscripts print one name per line. "Ada Kell," is the last one of page 1, with only
    notes below it, and "Omar Moss, Bea Till†" stands below the running head of page 2.
    """
    words = inp.words

    def is_printed_again(name: list[list[int]]) -> bool:
        """Whether "Omar Moss" comes once more, be it as "O. Moss". "Key Points" does not."""
        initial = re.escape(words[name[0][0]].text[0])
        start, end = words[name[-1][0]].start, words[name[-1][-1]].end
        again = rf"\b{initial}\S*\s(?:\S+\s){{0,2}}{re.escape(inp.text[start:end])}\b"
        return re.search(again, inp.text[end:]) is not None

    for author in authors:
        rest = _rest_of_region(inp, author.last_word, lambda k: not words[k].text.isalpha())
        if rest is None or words[rest.stop - 1].text not in _LIST_SEPARATORS:
            continue
        i = rest.stop
        page = inp.regions[words[author.last_word].region].page
        while i < len(words):
            row = range(i, _region_end(inp, i))
            i = row.stop
            region = inp.regions[words[row.start].region]
            if region.label in ("header", "footer", "page_number", "footnote"):
                continue
            if region.page != page + 1 or any(tags[k] != "O" for k in row):
                break
            names = _listed_names(inp, tags, row)
            text = inp.text[words[row.start].start : words[row.stop - 1].end]
            marked = any(words[k].text in _SYMBOL_MARKS or words[k].text.isdigit() for k in row)
            if _COLLECTIVE_RE.search(text) or not (marked or any(map(is_printed_again, names))):
                break
            for units in names:
                _tag_whole_name(inp, tags, units)
            if not names or words[i - 1].text not in _LIST_SEPARATORS:
                break


def _byline_tail_read_as_affiliation(
    inp: TaggerInput, tags: list[str], authors: list[_Author]
) -> None:
    """Read back the last names of a byline that the tagger took for an address.

    "..., Muhammad Maaz, Salim Surani" stands over "Muhammad Maaz, Department of X, ...": every
    name of the span starts a region of its own again.
    """
    words = inp.words
    again: set[str] = set()
    i = 0
    while i < len(words):
        start, i = i, _region_end(inp, i)
        name, _, address = inp.text[words[start].start : words[i - 1].end].partition(",")
        if _INSTITUTION_RE.search(address):
            again.add(_fold(name))
    if not any(_full_author_name(author) in again for author in authors):
        return
    for author in authors:
        row = _rest_of_region(
            inp, author.last_word, lambda k: _field(tags[k]) in (None, "AFFILIATION")
        )
        if not row:
            continue
        names = _listed_names(inp, tags, row)
        if names and all(
            _fold(inp.text[words[units[0][0]].start : words[units[-1][-1]].end]) in again
            for units in names
        ):
            for k in row:
                tags[k] = "O"
            for units in names:
                _tag_whole_name(inp, tags, units)


def _names_before_in_region(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Tag untagged leading authors printed before the first tagged author in a byline region.

    When the tagger starts mid-list ("Lucas Woodley*, Xavier Roberts-Gaal*,
    Rachel/GIVEN Calcott/FAMILY*, and Fiery Cushman"), the prefix of that same
    region before the first tagged author consists purely of whole person names
    separated by commas/semicolons, affiliation marks, and connectives. Every
    non-separator/non-mark token sequence in the prefix must parse cleanly as a
    whole name (``_whole_name``) so prose, headings, and labels are never tagged.
    """
    words = inp.words
    first_by_region: dict[int, _Author] = {}
    for author in authors:
        if not (author.given and author.family):
            continue
        reg = words[author.first_word].region
        if reg not in first_by_region or author.first_word < first_by_region[reg].first_word:
            first_by_region[reg] = author

    for reg, first_author in first_by_region.items():
        # Skip repeated/secondary bylines (e.g. title page repeating a Highlights cover
        # page author) so glued affiliation keys on the secondary copy are never re-added.
        earlier_keys = {
            _full_name_key(a)
            for a in authors
            if a.given and a.family and words[a.first_word].region < reg
        }
        if _full_name_key(first_author) in earlier_keys:
            continue
        hi = first_author.first_word
        lo = hi
        while lo > 0 and words[lo - 1].region == reg:
            lo -= 1
        if lo >= hi:
            continue
        prefix = range(lo, hi)
        if any(_field(tags[k]) not in (None, "AUTHOR_MARK", "AFF_MARK") for k in prefix):
            continue
        # Must end with an explicit separator or connective before the tagged author.
        k_end = hi - 1
        while k_end >= lo and _field(tags[k_end]) in ("AUTHOR_MARK", "AFF_MARK"):
            k_end -= 1
        if k_end < lo or (
            words[k_end].text not in _LIST_SEPARATORS and not _is_connective(words[k_end].text)
        ):
            continue
        if any(
            _INSTITUTION_RE.search(words[k].text)
            or words[k].text.casefold() in _CREDENTIALS
            or words[k].text in (":", "@")
            or "http" in words[k].text.casefold()
            for k in prefix
        ):
            continue
        parsed_names: list[list[list[int]]] = []
        idx = lo
        ok = True
        while idx < hi:
            tok = words[idx].text
            if (
                _field(tags[idx]) in ("AUTHOR_MARK", "AFF_MARK")
                or tok in _LIST_SEPARATORS
                or tok in _SYMBOL_MARKS
                or _is_connective(tok)
                or tok.isdigit()
            ):
                idx += 1
                continue
            units = _name_units(inp, tags, idx, hi)
            if not units or not _whole_name(inp, units):
                ok = False
                break
            if not all(tags[j] == "O" for unit in units for j in unit):
                ok = False
                break
            parsed_names.append(units)
            idx = units[-1][-1] + 1
            # After a parsed name, consume optional inline affiliation marks / digits / symbols
            # and require a separator or connective before the next name (or end of prefix).
            while idx < hi and (
                _field(tags[idx]) in ("AUTHOR_MARK", "AFF_MARK")
                or words[idx].text in _SYMBOL_MARKS
                or words[idx].text.isdigit()
            ):
                idx += 1
            if idx < hi and (
                words[idx].text in _LIST_SEPARATORS or _is_connective(words[idx].text)
            ):
                idx += 1
            elif idx < hi:
                ok = False
                break
        if ok and parsed_names:
            for units in parsed_names:
                _tag_whole_name(inp, tags, units)


def _names_in_own_citation(
    inp: TaggerInput, spans: list[Span], authors: list[_Author]
) -> frozenset[str]:
    """The words before the title in the paper's own citation: its authors' names, folded.

    Empty when they cannot tell who is no author: the citation names none of
    ``authors``, or cuts its list short ("Kell, A., et al.").
    """
    # A name can end its line at a hyphen: "Marn-" over "Kell".
    citation = re.sub(r"(?<=[-\u2010\u2011])\s+", "", _own_citation_text(inp))
    cited = [_fold(word) for word in citation.split()]
    title = [_fold(word) for s in spans if s.field == "TITLE" for word in s.text.split()][:2]
    for pos in range(len(cited)):
        if title and cited[pos : pos + len(title)] == title:
            cited = cited[:pos]
            break
    names = frozenset(word for word in cited if len(word) > 1)
    families = {_fold(word) for a in authors for s in a.family for word in s.text.split()}
    return frozenset() if names.isdisjoint(families) or {"et", "al"} <= names else names


def _adjacent_stacked_authors(
    inp: TaggerInput, tags: list[str], spans: list[Span], authors: list[_Author]
) -> None:
    """Tag an untagged ALL-CAPS single-author region stacked next to tagged ALL-CAPS authors.

    Ubiquity Press and similar layouts stack each author in its own ALL-CAPS
    region (``CAROLIEN KONIJNENBERG`` / ``RESEARCH ARTICLE`` / ``SVEIN ÅGE KJØS
    JOHNSEN`` / ``ABSTRACT``). When all tagged authors live in single-author
    ALL-CAPS regions, recover untagged ALL-CAPS whole-name regions immediately
    neighboring them (skipping at most one generic article-type furniture region
    and stopping at ``ABSTRACT`` / ``AFFILIATION``). These layouts also print how to
    cite the paper: a region that citation does not name ("EYE OPENER", "METHODS
    NOTE") is a label, not an author.
    """
    if not authors:
        return
    words = inp.words
    author_regions = {words[a.first_word].region for a in authors}
    if any(words[a.first_word].region != words[a.last_word].region for a in authors):
        return
    if len(author_regions) != len(authors):
        return
    # Require every tagged author to be ALL-CAPS and own its entire region.
    for a in authors:
        reg = words[a.first_word].region
        reg_words = [i for i, w in enumerate(words) if w.region == reg]
        name_words = {i for s in (*a.given, *a.family) for i in s.words}
        if not name_words or any(
            i not in name_words and _field(tags[i]) not in ("AUTHOR_MARK", "AFF_MARK")
            for i in reg_words
        ):
            return
        letters = [ch for i in name_words for ch in words[i].text if ch.isalpha()]
        if not letters or not all(ch.isupper() for ch in letters):
            return

    abstract_region = min(
        (words[s.words[0]].region for s in spans if s.field == "ABSTRACT"),
        default=len(inp.regions),
    )
    last_reg = max(author_regions)
    cited = _names_in_own_citation(inp, spans, authors)
    furniture_skipped = 0
    for reg in range(last_reg + 1, min(len(inp.regions), abstract_region, last_reg + 4)):
        reg_words = [i for i, w in enumerate(words) if w.region == reg]
        if not reg_words:
            continue
        reg_text = " ".join(words[i].text for i in reg_words)
        if reg_text.casefold() in _STACKED_AUTHOR_FURNITURE:
            furniture_skipped += 1
            if furniture_skipped > 1:
                break
            continue
        if any(tags[i] != "O" for i in reg_words):
            break
        if _ABSTRACT_HEADING_RE.match(reg_text) or _KEYWORD_HEADING_RE.match(reg_text):
            break
        if any(_INSTITUTION_RE.search(words[i].text) for i in reg_words):
            break
        letters = [ch for i in reg_words for ch in words[i].text if ch.isalpha()]
        if not letters or not all(ch.isupper() for ch in letters):
            break
        units = _name_units(inp, tags, reg_words[0], reg_words[-1] + 1)
        if not (units and units[-1][-1] == reg_words[-1] and _whole_name(inp, units)):
            break
        if cited and cited.isdisjoint(_fold(word) for word in inp.regions[reg].text.split()):
            continue
        _tag_whole_name(inp, tags, units)


# What an author card prints under the name, and how long a card region runs.
_CARD_TEXT_FIELDS = frozenset({None, "AFFILIATION", "EMAIL", "ORCID", "AUTHOR_MARK", "AFF_MARK"})
_MAX_CARD_WORDS = 60
_MIN_AUTHOR_CARDS = 2


def _contact_cards(
    inp: TaggerInput, tags: list[str], authors: list[_Author], lines: list[tuple[int, int]]
) -> None:
    """Tag the authors on cards that print their contact data and that the tagger read no name on.

    A manuscript may print one card per author under its title: the name alone on
    the first line, then an ORCID iD or an email address and the institution
    ("Ada Kell / ORCID: 0000-0000-0000-0000 / Department of Physics, Norland
    University / ada@norland.example"). A mark can stand before the name
    ("#Ada Kell"). Two such cards on the first page, above the abstract, make the
    byline; one alone may be the address for correspondence, and so are all of
    them below a line that lists several authors.
    """
    words = inp.words
    if not words or len({lines[author.first_word] for author in authors}) < len(authors):
        return
    known = {_full_name_key(author) for author in authors}
    by_region: dict[int, list[int]] = {}
    for i, word in enumerate(words):
        by_region.setdefault(word.region, []).append(i)
    first_page = inp.regions[words[0].region].page
    abstract = next((words[i].region for i, t in enumerate(tags) if _field(t) == "ABSTRACT"), None)
    cards: list[tuple[list[int], list[list[int]]]] = []
    for region, card in by_region.items():
        if inp.regions[region].page != first_page or region == abstract:
            break
        head = [i for i in card if lines[i] == lines[card[0]]]
        rest = card[len(head) :]
        while head and _is_symbol_mark(words[head[0]].text):
            head.pop(0)
        if (
            not head
            or len(card) > _MAX_CARD_WORDS
            or not any(_field(tags[i]) in ("EMAIL", "ORCID") for i in rest)
        ):
            continue
        units = _name_units(inp, tags, head[0], head[-1] + 1)
        if units and units[-1][-1] == head[-1] and _whole_name(inp, units):
            cards.append((rest, units))
    if len(cards) < _MIN_AUTHOR_CARDS:
        return
    first_card = cards[0][1][0][0]
    above = {
        (_fold(author.given[0].text)[:1], _fold(author.family[-1].text.split()[-1]))
        for author in authors
        if author.given and author.family and author.first_word < first_card
    }
    if any(
        (_fold(words[units[0][0]].text)[:1], _fold("".join(words[i].text for i in units[-1])))
        in above
        for _, units in cards
    ):
        return  # the contact data of authors named above
    for rest, units in cards:
        name = [i for unit in units for i in unit]
        if (
            any(_field(tags[i]) in _NAME_FIELDS for i in (*rest, *name))
            or _fold(" ".join(words[i].text for i in name)) in known
        ):
            continue
        _tag_whole_name(inp, tags, units)
        address = []
        for i in rest:
            if tags[i] != "O":
                break
            address.append(i)
        if any(_INSTITUTION_RE.search(words[i].text) for i in address):
            for i in address:
                tags[i] = f"{'B' if i == address[0] else 'I'}-AFFILIATION"


def _stacked_author_cards(
    inp: TaggerInput, tags: list[str], authors: list[_Author], lines: list[tuple[int, int]]
) -> None:
    """Tag the author cards the tagger skipped in a stack of cards it partly read.

    A preprint cover stacks one card per author: the name alone on the card's
    first line and the affiliation and contact lines under it ("Ada Kell /
    Norland University", "Ivo Marn / Norland University", "Bea Moss / Norland
    University"). The tagger reads some of the cards and skips others whole.
    When every tagged author opens a region with the name on the region's first
    line, a region between two of those cards is another author's card when its
    first line is untagged and reads as one whole name and the lines under it
    are card text: an affiliation the tagger read, an institution, or the line
    another card prints under its name. Every region between the first and the
    last card must be a card or short card text (affiliation, email, ORCID,
    marks); anything else there, and the byline is no stack of cards. A name
    alone in its region is a card when the next region is an affiliation.

    The cards right after the last one read are taken on the strongest of
    those signs only: the line under the name is the line a read card prints
    under its name. On that sign a first line of one name word is a card too
    (a mononym: "Risna / Norland University" under "Ada Kell / Norland
    University").
    """
    if len(authors) < _MIN_AUTHOR_CARDS:
        return
    words = inp.words
    by_region: dict[int, list[int]] = {}
    for i, word in enumerate(words):
        by_region.setdefault(word.region, []).append(i)

    def under(members: list[int]) -> list[int]:
        return [i for i in members if lines[i] != lines[members[0]]]

    def line_under(members: list[int]) -> str:
        rest = under(members)
        return " ".join(_fold(words[i].text) for i in rest if lines[i] == lines[rest[0]])

    def card_text(members: list[int]) -> bool:
        return len(members) <= _MAX_CARD_WORDS and all(
            _field(tags[i]) in _CARD_TEXT_FIELDS for i in members
        )

    cards: dict[int, _Author] = {}
    for author in authors:
        region = words[author.first_word].region
        card_start = by_region[region][0]
        if (
            region in cards
            or author.first_word != card_start
            or lines[author.last_word] != lines[card_start]
        ):
            return
        cards[region] = author
    printed_under = {text for region in cards if (text := line_under(by_region[region]))}

    def unread_card(region: int) -> tuple[list[list[int]], bool] | None:
        """The name units of a skipped card, and whether the line under the
        name is one a read card prints under its name."""
        members = by_region[region]
        head = [i for i in members if lines[i] == lines[members[0]]]
        rest = under(members)
        if any(tags[i] != "O" for i in head):
            return None
        units = _name_units(inp, tags, head[0], head[-1] + 1)
        if not units or units[-1][-1] != head[-1]:
            return None
        repeats = bool(rest) and line_under(members) in printed_under
        if len(units) == 1:
            if not (repeats and _is_name_word(words[units[0][0]].text)):
                return None
        elif not _whole_name(inp, units):
            return None
        elif not rest:
            below = by_region.get(region + 1, [])
            if region + 1 in cards or not below or tags[below[0]] != "B-AFFILIATION":
                return None
        elif not (
            repeats
            or any(_field(tags[i]) == "AFFILIATION" for i in rest)
            or any(_INSTITUTION_RE.search(words[i].text) for i in rest)
        ):
            return None
        return units, repeats

    found: list[list[list[int]]] = []
    for region in range(min(cards) + 1, max(cards)):
        members = by_region.get(region)
        if region in cards or not members:
            continue
        if not card_text(members):
            return
        if (card := unread_card(region)) is not None:
            found.append(card[0])
    region = max(cards) + 1
    while (members := by_region.get(region)) and card_text(members):
        card = unread_card(region)
        if card is None or not card[1]:
            break
        found.append(card[0])
        region += 1
    for units in found:
        _tag_whole_name(inp, tags, units)


_MIN_NUMBERED_AUTHORS = 2


def _names_in_a_numbered_list(
    inp: TaggerInput, tags: list[str], authors: list[_Author], lines: list[tuple[int, int]]
) -> None:
    """Tag the names the tagger left out of a numbered list of authors.

    "1. Ada Kell / Norland University / 2. Bo Moss / Reed University / 3. Cy Orr": where two
    authors stand behind their numbers at the start of a line, the name behind another
    number of the list is an author's too.
    """
    words = inp.words
    read = {author.first_word for author in authors}
    lists: list[list[int]] = []
    for i in range(len(words) - 2):
        if (
            not re.fullmatch(r"[0-9]{1,3}", words[i].text)
            or words[i + 1].text not in (".", ")")
            or lines[i + 2] != lines[i]
            or (i > 0 and lines[i - 1] == lines[i])
        ):
            continue
        if words[i].text == "1":
            lists.append([])
        if lists and int(words[i].text) == len(lists[-1]) + 1:
            lists[-1].append(i + 2)
    for items in lists:
        if sum(i in read for i in items) < _MIN_NUMBERED_AUTHORS:
            continue
        for i in items:
            stop = next((j for j in range(i, len(words)) if lines[j] != lines[i]), len(words))
            units = _name_units(inp, tags, i, stop)
            if not units or not _whole_name(inp, units):
                continue
            end = units[-1][-1] + 1
            fields = {_field(tags[j]) for j in range(i, end)}
            # A name alone on its line can have been read as the start of the affiliation below.
            if fields == {None} and end < stop:
                alone = words[end].text in _LIST_SEPARATORS | _SYMBOL_MARKS
            else:
                alone = end == stop and fields <= {None, "AFFILIATION"}
            if alone:
                _tag_whole_name(inp, tags, units)
                if end < len(words) and tags[end] == "I-AFFILIATION":
                    tags[end] = "B-AFFILIATION"


def _names_on_keyed_lines(inp: TaggerInput, tags: list[str], lines: list[tuple[int, int]]) -> None:
    """Tag a name that fills the line up to a key the tagger read as an author's.

    "Ada Kell1 / 1Norland University / Bo Moss2 / 2Reed University": the tagger read both
    keys "2", the author's and the affiliation's, but left out the name before them.
    """
    words = inp.words
    keys = {words[i].text for i, tag in enumerate(tags) if tag == "B-AFF_MARK"}
    for i, tag in enumerate(tags):
        if tag != "B-AUTHOR_MARK" or words[i].text not in keys:
            continue
        first = i
        while first > 0 and lines[first - 1] == lines[i] and tags[first - 1] == "O":
            first -= 1
        if first > 0 and lines[first - 1] == lines[i]:
            continue
        units = _name_units(inp, tags, first, i)
        if units and units[-1][-1] == i - 1 and _whole_name(inp, units):
            _tag_whole_name(inp, tags, units)


# So many lines of a list of authors the tagger must have read.
_MIN_AUTHOR_LINES = 3
# A line that ends with one of these goes on in the next: "Weir College for Child and".
_GOES_ON_WORDS = (
    _NAME_PARTICLES
    | _NAME_CONNECTIVES
    | frozenset({"of", "for", "in", "at", "to", "on", "the", "für", "des", "der", "do", "e", "i"})
)
# A subject is no family name: "Adolescence Psychiatry, Reed University".
_SUBJECT_RE = re.compile(
    r"\w*(?:olog(?:y|ies)|iatry|iatrics|nomics|istics|etics|sciences?)|medicine|nursing|education|"
    r"research|studies|health|engineering|behaviou?r|cognition|development|psychotherapy|"
    r"rehabilitation",
    re.IGNORECASE,
)


def _opens_an_entry(inp: TaggerInput, units: list[list[int]]) -> bool:
    """Whether the words that open a line can be an author, and no address that goes on there."""
    first = inp.words[units[0][0]]
    before = [w.text for w in inp.words[: units[0][0]][-1:] if w.region == first.region]
    return not any(text.casefold() in _GOES_ON_WORDS for text in before) and not any(
        _SUBJECT_RE.fullmatch(inp.words[unit[0]].text) for unit in units
    )


def _reads_as_address(inp: TaggerInput, line: range) -> bool:
    """Whether most words of a line are names, as in the second line of an address."""
    texts = [inp.words[i].text for i in line]
    small = [t for t in texts if t[:1].islower() and t not in _GOES_ON_WORDS]
    return 5 * len(small) <= len(texts) and not any("@" in t for t in texts)


def _authors_with_their_institutions(
    inp: TaggerInput, tags: list[str], lines: list[tuple[int, int]]
) -> None:
    """Read a list that prints one author per line, the institution behind the name.

    "Ada Kell*, Norland University / Bo Moss, Reed University / Cy Orr, Weir College": where
    the tagger read most of the names, the other lines start with an author's, too. The
    affiliation of each author is what stands behind the name.
    """
    words = inp.words
    n = len(words)
    starts = [i for i in range(n) if i == 0 or lines[i - 1] != lines[i]] + [n]
    line_end = dict(zip(starts, starts[1:], strict=False))
    # The name of each line, and the separator behind it: "," or "(".
    heads: list[tuple[list[list[int]], int]] = []
    for first in starts[:-1]:
        units = _name_units(inp, tags, first, line_end[first])
        if not units or not _whole_name(inp, units):
            continue
        is_read = {_field(tags[i]) for unit in units for i in unit} <= _NAME_FIELDS
        if not is_read and not _opens_an_entry(inp, units):
            continue
        i = units[-1][-1] + 1
        while i < n and words[i].text in _SYMBOL_MARKS:
            i += 1
        # Behind a raised mark the text layer can break the line: "Ada Kell* / , Norland".
        if (
            i < n - 1
            and words[i].text in (",", "(")
            and lines[i][0] == lines[first][0]
            and lines[i][1] <= lines[first][1] + 1
            and not _degree_word(words[i + 1].text)
        ):
            heads.append((units, i))
    runs: list[list[tuple[list[list[int]], int, int]]] = []
    end = -1
    for pos, (units, separator) in enumerate(heads):
        stop = starts[bisect.bisect_right(starts, separator)]
        following = heads[pos + 1][0][0][0] if pos + 1 < len(heads) else None
        # The institution can go on in the lines below, up to the next author.
        while stop < n and stop != following and lines[stop][0] == lines[separator][0]:
            if line_end[stop] != following and not _reads_as_address(
                inp, range(stop, line_end[stop])
            ):
                break
            stop = line_end[stop]
        closing = stop - 1 if words[separator].text == "(" else stop
        text = " ".join(word.text for word in words[separator + 1 : closing])
        if not _INSTITUTION_RE.search(text) or (closing < stop and words[closing].text != ")"):
            continue
        if units[0][0] != end:
            runs.append([])
        runs[-1].append((units, separator, closing))
        end = stop
    for run in runs:
        fields = [{_field(tags[i]) for unit in units for i in unit} for units, _, _ in run]
        read = sum(bool(found & _NAME_FIELDS) for found in fields)
        if read < _MIN_AUTHOR_LINES or 2 * read <= len(run):
            continue
        for (units, separator, closing), found in zip(run, fields, strict=True):
            if not found <= _NAME_FIELDS | {None, "AFFILIATION"}:
                continue
            if not found <= _NAME_FIELDS:
                _tag_whole_name(inp, tags, units)
            _tag_institutions(inp, tags, range(separator + 1, closing))
            for i in (separator, closing):
                if i < n and words[i].text in (",", "(", ")") and _field(tags[i]) == "AFFILIATION":
                    tags[i] = "O"


def _tag_institutions(inp: TaggerInput, tags: list[str], span: range) -> None:
    """Tag the words behind an author as affiliations, one from each ";" to the next."""
    words = inp.words
    if not {_field(tags[i]) for i in span} <= {None, "AFFILIATION"}:
        return
    opens = True
    for i in span:
        # In a broken font it can be a letter: "Cur;n University".
        parts = words[i].text == ";" and (i + 1 == len(words) or words[i].end < words[i + 1].start)
        if parts or (opens and words[i].text in _NAME_CONNECTIVES):
            tags[i] = "O"
            opens = True
        else:
            tags[i] = "B-AFFILIATION" if opens else "I-AFFILIATION"
            opens = False


def _drop_names_in_brackets(inp: TaggerInput, tags: list[str], authors: list[_Author]) -> None:
    """Untag a name in brackets right behind an author's.

    "Ada Kell (Norland Nation),1 Bo Moss2": the brackets hold what the author belongs to.
    """
    words = inp.words
    for before, author in zip(authors, authors[1:], strict=False):
        start, end = author.first_word - 1, author.last_word + 1
        if (
            start == before.last_word + 1
            and end < len(words)
            and words[start].text == "("
            and words[end].text == ")"
        ):
            for i in range(author.first_word, end):
                tags[i] = "O"


def _drop_title_bleed_orphan_authors(
    inp: TaggerInput, spans: list[Span], authors: list[_Author]
) -> list[_Author]:
    """Drop author hits bled into a TITLE-bearing region when a non-title region
    carries the clean byline.

    Handles both single-token FAMILY-only fragments bled into a TITLE region and
    overlapping layout boxes where every complete author captured inside a TITLE
    region already appears in a non-title region (dropping the TITLE-region copy
    preserves printed first-author order).
    """
    words = inp.words
    title_regions = {words[i].region for s in spans if s.field == "TITLE" for i in s.words}
    if not title_regions:
        return authors
    complete_elsewhere_keys = {
        _full_name_key(a)
        for a in authors
        if a.given and a.family and words[a.first_word].region not in title_regions
    }
    if not complete_elsewhere_keys:
        return authors
    overlap_title_regions = {
        reg
        for reg in title_regions
        if (
            reg_complete := [
                _full_name_key(a)
                for a in authors
                if words[a.first_word].region == reg and a.given and a.family
            ]
        )
        and all(k in complete_elsewhere_keys for k in reg_complete)
    }
    kept: list[_Author] = []
    for a in authors:
        reg = words[a.first_word].region
        if reg in overlap_title_regions:
            continue
        if (
            not a.given
            and a.family
            and reg in title_regions
            and sum(len(s.words) for s in a.family) == 1
            and not any(_COLLECTIVE_RE.search(s.text) for s in a.family)
        ):
            continue
        kept.append(a)
    return kept


def _repeated_keyed_byline(inp: TaggerInput, tags: list[str]) -> list[str]:
    """Prefer a complete numbered copy of an unnumbered cover byline.

    The tagger can start reading names on the cover and finish on the
    article, attaching the second copy's marks to the wrong people. Require
    exactly the same ordered names and an affiliation for every author.
    """
    words = inp.words
    if not words or inp.regions[words[-1].region].page == inp.regions[words[0].region].page:
        return tags
    keys = {
        words[i].text
        for i, tag in enumerate(tags)
        if _field(tag) == "AFF_MARK" and _NUMBER_KEY_RE.fullmatch(words[i].text)
    }
    if len(keys) < 2:
        return tags
    front = inp.regions[words[0].region].page
    covers: dict[tuple[str, ...], tuple[int, int]] = {}
    stop = 0
    while stop < len(words):
        i = stop
        region = inp.regions[words[i].region]
        stop = _region_end(inp, i)
        fields = tags[i:stop]
        if any(
            _field(tag) not in (None, "GIVEN", "FAMILY", "AFFILIATION", "AUTHOR_MARK")
            for tag in fields
        ):
            continue
        if region.page == front:
            if fields.count("B-FAMILY") < 2 or re.search(r"\d", region.text):
                continue
        elif not covers or (
            fields.count("B-AUTHOR_MARK") < 2 and any(tag != "O" for tag in fields)
        ):
            continue
        spelling = tuple(
            _fold(w.text)
            for w in words[i:stop]
            if w.text != "and"
            and w.text[:1].isalpha()
            and not re.fullmatch(_SPACING_ACCENT, w.text)
        )
        if region.page == front:
            covers[spelling] = (i, stop)
            continue
        cover = covers.get(spelling)
        if not cover:
            continue
        # A contact or contribution note can have its own number in the
        # same list, beside an author's actual institution numbers.
        notes = set(
            re.findall(
                r"(?i)\b([1-9]\d?)\s*(?:lead contact|corresponding author|these authors contributed equally)\b",
                inp.text[words[stop - 1].end :],
            )
        )
        start = i
        trial = tags.copy()
        trial[cover[0] : cover[1]] = ["O"] * (cover[1] - cover[0])
        trial[i:stop] = ["O"] * (stop - i)
        count = 0
        used: set[str] = set()
        while i < stop:
            if words[i].text in ("and", "&"):
                i += 1
            units = _name_units(inp, trial, i, stop)
            if not units:
                return tags
            i = units[-1][-1] + 1
            # A floating accent can sit between two given names.
            if (
                i + 1 < stop
                and re.fullmatch(_SPACING_ACCENT, words[i].text)
                and _is_name_word(words[i + 1].text)
            ):
                units[-1].append(i)
                units.extend(_name_units(inp, trial, i + 1, stop))
                i = units[-1][-1] + 1
            if i < stop and words[i].text == ",":
                i += 1
            if not _whole_name(inp, units) or i >= stop or words[i].text not in keys:
                return tags
            _tag_whole_name(inp, trial, units)
            count += 1
            while i < stop:
                token = words[i].text
                if token in keys or token in _SYMBOL_MARKS:
                    trial[i] = "B-AUTHOR_MARK"
                    if token in keys:
                        used.add(token)
                elif token not in _LIST_SEPARATORS and token not in notes:
                    break
                i += 1
        if count >= 3 and used == keys:
            # If the model left this copy completely untagged, retain the
            # cover's exact division into given and family names.
            if all(tag == "O" for tag in fields):
                roles = {"GIVEN", "FAMILY"}
                if [t for t in tags[cover[0] : cover[1]] if _field(t) in roles] != [
                    t for t in trial[start:stop] if _field(t) in roles
                ]:
                    return tags
            return trial
    return tags


def _split_separatorless_name_pairs(
    inp: TaggerInput, tags: list[str], lines: list[tuple[int, int]]
) -> None:
    """Split separator-less space-joined multi-author lines into (Given, Family) pairs.

    Handles lines with >= 4 space-separated capitalized name tokens and no commas,
    semicolons, connectives, or marks (e.g. ``"JINTAO SONG LI ZHENG ZHENTAO ZUO ..."``)
    when the tagger either left an untagged ``O`` word adjacent to an over-long
    ``GIVEN`` (>= 2 words) before ``FAMILY``, or merged an all-caps pair into a
    4-token span / left trailing ``O`` tokens alongside 2-token pairs.
    """
    words = inp.words
    by_line: dict[tuple[int, int], list[int]] = {}
    for i, _ in enumerate(words):
        by_line.setdefault(lines[i], []).append(i)
    for row in by_line.values():
        if len(row) < 4 or len(row) % 2 != 0:
            continue
        if any(
            _field(tags[i]) not in (None, "GIVEN", "FAMILY")
            or words[i].text in _LIST_SEPARATORS
            or _is_connective(words[i].text)
            for i in row
        ):
            continue
        texts = [words[i].text for i in row]
        if any(
            not _is_name_word(t) or len(t) < 2 or t.casefold() in _NAME_PARTICLES for t in texts
        ):
            continue
        all_caps = all(t.isalpha() and t.isupper() for t in texts)
        # Mode A: an untagged O word adjacent to an over-long GIVEN (>=2 words) before FAMILY.
        has_o_before_long_given = False
        for pos in range(len(row)):
            if tags[row[pos]] == "O" and pos + 2 < len(row) and tags[row[pos + 1]] == "B-GIVEN":
                # Count GIVEN words before FAMILY.
                k = pos + 1
                g_count = 0
                while k < len(row) and _field(tags[row[k]]) == "GIVEN":
                    g_count += 1
                    k += 1
                if g_count >= 2 and k < len(row) and _field(tags[row[k]]) == "FAMILY":
                    has_o_before_long_given = True
                    break
        # Scan spans & authors within *row* in O(|row|) rather than scanning all words.
        author_sizes: list[int] = []
        cur_size = 0
        cur_has_family = False
        o_count = 0
        max_given_run = 0
        cur_given_run = 0
        max_family_run = 0
        cur_family_run = 0
        for wi in row:
            t = tags[wi]
            f = _field(t)
            if f is None:
                o_count += 1
                cur_given_run = 0
                cur_family_run = 0
                if cur_size:
                    author_sizes.append(cur_size)
                    cur_size = 0
                    cur_has_family = False
            elif f == "GIVEN":
                cur_family_run = 0
                if cur_size and (cur_has_family or t == "B-GIVEN"):
                    author_sizes.append(cur_size)
                    cur_size = 0
                    cur_has_family = False
                    cur_given_run = 0
                cur_size += 1
                cur_given_run += 1
                if cur_given_run > max_given_run:
                    max_given_run = cur_given_run
            else:
                cur_given_run = 0
                if cur_size and cur_has_family and t == "B-FAMILY":
                    author_sizes.append(cur_size)
                    cur_size = 0
                    cur_family_run = 0
                cur_size += 1
                cur_family_run += 1
                if cur_family_run > max_family_run:
                    max_family_run = cur_family_run
                cur_has_family = True
        if cur_size:
            author_sizes.append(cur_size)
        # Require positive name-tag evidence on the line so all-O banner/copyright lines
        # ("ALL RIGHTS RESERVED WORLDWIDE") are never split into fictitious authors.
        if not author_sizes:
            continue
        # Mode B (all-caps only): >=2 untagged O tokens alongside tagged name(s), or a
        # multi-author (>=6-token, >=2 tagged authors) line with an over-long (>=3) GIVEN or FAMILY span.
        # Genuine (GIVEN<=2, FAMILY<=2) compound names and single 4-token names stay intact.
        has_overlong_or_o_allcaps = all_caps and (
            o_count >= 2
            or (
                len(author_sizes) >= 2
                and len(row) >= 6
                and (max_given_run >= 3 or max_family_run >= 3)
            )
        )
        if not (has_o_before_long_given or has_overlong_or_o_allcaps):
            continue
        # Never split if all authors are <=3 tokens with zero O tokens (e.g. "JOHN PAUL JONES MARY ANN SMITH").
        if o_count == 0 and all(sz <= 3 for sz in author_sizes):
            continue
        for pos in range(0, len(row), 2):
            tags[row[pos]] = "B-GIVEN"
            tags[row[pos + 1]] = "B-FAMILY"


def _set_codes_aside(
    inp: TaggerInput, tags: Sequence[str]
) -> tuple[list[str], dict[int, list[str]]]:
    """Untag what a byline prints in front of its names: "ABCD 1,2 Ada Kell", one a line.

    The letters tell what the author did ("A: study design") and the numbers are the
    keys of their affiliations, but the tagger may read a letter as a name, and marks
    are read after a name. Returns the tags, and the keys by the first word of the name
    they stand before. Only where two lines or more are printed so.
    """
    words = inp.words
    rows: dict[tuple[int, int], list[int]] = {}
    for i, line in enumerate(_word_lines(inp)):
        rows.setdefault(line, []).append(i)
    keys: dict[int, list[str]] = {}
    aside: set[int] = set()
    for row in rows.values():
        coded = _CODED_NAME_RE.fullmatch(" ".join(words[i].text for i in row))
        if coded is None:
            continue
        printed = coded[1].split()
        name = row[1 + len(printed) :]
        if any(_field(tags[i]) in _NAME_FIELDS for i in name):
            keys[name[0]] = _mark_keys(printed)
            aside.update(row[: 1 + len(printed)])
    if len(keys) < 2:
        return list(tags), {}
    return ["O" if i in aside else tag for i, tag in enumerate(tags)], keys


def _repair_byline(inp: TaggerInput, tags: Sequence[str], conf: Sequence[float]) -> list[str]:
    """The tags with the name parts in print that the tagger left out added back,
    and the names that are no author's taken out."""
    if chinese := chinese_byline(inp, tags):
        return chinese
    repaired = list(tags)
    lines = _word_lines(inp)
    _trim_title_tail_tags(inp, repaired, lines)
    _tidy_name_spans(inp, repaired, _spans(inp, repaired, conf))
    _trim_affiliation_line_bleed(inp, repaired, _spans(inp, repaired, conf), lines)
    _family_before_initials(inp, repaired, _spans(inp, repaired, conf))
    _contact_cards(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp), lines)
    _adjacent_scripted_byline(inp, repaired, _spans(inp, repaired, conf))
    spans = _spans(inp, repaired, conf)
    authors = _group_authors(spans, inp)
    if not authors:
        _byline_under_title(inp, repaired, spans)
        if not _group_authors(_spans(inp, repaired, conf), inp):
            _byline_under_title_scripted(inp, repaired, spans, lines)
        if not _group_authors(_spans(inp, repaired, conf), inp):
            _byline_above_title(inp, repaired, spans, lines)
        if not _group_authors(_spans(inp, repaired, conf), inp):
            _byline_read_as_affiliation(inp, repaired)
            return _repeated_keyed_byline(inp, repaired)
        return repaired
    if any(_CYRILLIC_SURNAME_RE.fullmatch(s.text) for a in authors for s in a.family):
        _byline_under_title_scripted(inp, repaired, spans, lines)
        authors = _group_authors(_spans(inp, repaired, conf), inp)
    _complete_names(inp, repaired, authors)
    _attach_generational_suffixes(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _split_unpaired_multiword_given(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _names_inside_repeated_affiliations(inp, repaired, _spans(inp, repaired, conf), lines)
    _one_name_per_line(inp, repaired, lines)
    _split_separatorless_name_pairs(inp, repaired, lines)
    _complete_lines(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp), lines)
    _names_between(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _byline_on_the_next_page(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _byline_tail_read_as_affiliation(
        inp, repaired, _group_authors(_spans(inp, repaired, conf), inp)
    )
    _names_before_in_region(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _keyed_last_name(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _given_across_regions(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    cur_spans = _spans(inp, repaired, conf)
    _adjacent_stacked_authors(inp, repaired, cur_spans, _group_authors(cur_spans, inp))
    _stacked_author_cards(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp), lines)
    _names_in_a_numbered_list(
        inp, repaired, _group_authors(_spans(inp, repaired, conf), inp), lines
    )
    _names_on_keyed_lines(inp, repaired, lines)
    _authors_with_their_institutions(inp, repaired, lines)
    _drop_names_in_brackets(inp, repaired, _group_authors(_spans(inp, repaired, conf), inp))
    _names_from_emails(inp, repaired, _spans(inp, repaired, conf))
    _drop_names_in_affiliations(
        inp, repaired, _group_authors(_spans(inp, repaired, conf), inp), lines
    )
    _drop_own_citation_names(inp, repaired)
    return _repeated_keyed_byline(inp, repaired)


def _given_text(inp: TaggerInput, author: _Author, *, rules: bool = False) -> str:
    """The author's given name as printed; "" for one name printed twice.

    A given name equal to the family name is a name printed so ("Lin Lin"), its
    two parts next to each other in one region with at most a separator between
    them, and the extractor keeps it (``_convert_llm_authors``, ``tagged``). The
    same word in two places ("Suprihatin" in the byline, "Suprihatin" again in a
    correspondence line), which :func:`_group_authors` pairs into one author, is
    a one-name author's name printed twice: the family name alone, as the
    extractor reads an LLM's echo of one field into the other. With ``rules`` or
    without: the extractor keeps a tagged given name equal to the family name on
    every route, and for this one the result is the extractor's as before.
    """
    given = " ".join(s.text for s in author.given)
    if rules:
        given = _DETACHED_ACCENT_RE.sub(" ", given)
    if (
        not given
        or given.strip() != _strip_orcid_icon(" ".join(s.text for s in author.family)).strip()
    ):
        return given
    words = inp.words
    first, second = sorted(
        ([i for s in author.given for i in s.words], [i for s in author.family for i in s.words])
    )
    printed_so = words[first[0]].region == words[second[-1]].region and all(
        words[i].text in _LIST_SEPARATORS for i in range(first[-1] + 1, second[0])
    )
    return given if printed_so else ""


def _full_name_key(author: _Author) -> str:
    return _fold(" ".join(s.text for s in (*author.given, *author.family)))


_EPIGRAPH_CITE_RE = re.compile(r"^\(\s*(?:[^()]{0,40}?,\s*)?(?:1[5-9]\d{2}|20\d{2})[a-z]?\s*\)")
_ACK_ASSIST_RE = re.compile(
    r"^(?:provided\s+(?:excellent\s+|valuable\s+|able\s+)?research\s+assistance\b"
    r"|assisted\s+(?:with|in)\b)",
    re.IGNORECASE,
)


def _is_post_abstract_stranger(inp: TaggerInput, author: _Author) -> bool:
    """Whether a post-abstract name is an epigraph attribution or assistance credit."""
    words = inp.words
    reg = words[author.last_word].region
    tail_tokens: list[str] = []
    i = author.last_word + 1
    while i < len(words) and words[i].region == reg and len(tail_tokens) < 10:
        tail_tokens.append(words[i].text)
        i += 1
    if not tail_tokens:
        return False
    tail = " ".join(tail_tokens)
    tail_compact = re.sub(r"\s*([(),])\s*", r"\1", tail)
    return bool(_EPIGRAPH_CITE_RE.match(tail_compact) or _ACK_ASSIST_RE.match(tail))


_CREDIT_AFTER_AUTHOR_RE = re.compile(
    r"^:\s*(?:writing\b|conceptualization\b|methodology\b|data\s+curation\b|"
    r"formal\s+analysis\b|investigation\b|supervision\b|validation\b|"
    r"visualization\b|project\s+administration\b|funding\s+acquisition\b|"
    r"resources\b|software\b|drafted\b|designed\b|performed\b|contributed\b)",
    re.IGNORECASE,
)

_ACADEMIC_ROLE_SURNAMES = frozenset(
    {
        "estudiante",
        "student",
        "alumno",
        "alumna",
        "profesor",
        "profesora",
        "professor",
        "docente",
        "investigador",
        "investigadora",
        "researcher",
        "lecturer",
        "candidate",
        "fellow",
        "becario",
        "becaria",
        "doctorando",
        "maestrando",
        "licenciado",
        "licenciada",
        "graduado",
        "graduada",
        "assistant",
        "associate",
    }
)


def _drop_credit_statement_authors(inp: TaggerInput, authors: list[_Author]) -> list[_Author]:
    """Drop author hits tagged inside CRediT contribution statements (``Name: Writing – ...``)."""
    words = inp.words
    kept: list[_Author] = []
    for a in authors:
        reg = words[a.last_word].region
        tail_tokens: list[str] = []
        i = a.last_word + 1
        while i < len(words) and words[i].region == reg and len(tail_tokens) < 8:
            tail_tokens.append(words[i].text)
            i += 1
        tail = " ".join(tail_tokens).lstrip()
        # Normalize space before colon ("Zayed : Writing" -> ": Writing")
        if tail.startswith(":"):
            tail_norm = tail
        elif tail_tokens and tail_tokens[0] == ":":
            tail_norm = ": " + " ".join(tail_tokens[1:])
        else:
            tail_norm = tail
        if _CREDIT_AFTER_AUTHOR_RE.match(tail_norm):
            continue
        kept.append(a)
    return kept


def _merge_trailing_role_surname(inp: TaggerInput, authors: list[_Author]) -> list[_Author]:
    """Reattach a compound surname when an adjacent role line was tagged as a second author.

    When layout merges an author line and its academic status line into one region
    (e.g. ``Camila V. Bordón Gabriele\\nEstudiante del Profesorado...``), the tagger
    can emit ``(Camila V., Bordón)`` followed by ``(Gabriele, Estudiante)``. Merge
    ``Gabriele`` back onto the preceding author's family name and drop the role word.
    """
    if len(authors) < 2:
        return authors
    words = inp.words
    merged: list[_Author] = [authors[0]]
    for cur in authors[1:]:
        prev = merged[-1]
        fam_words = [w for s in cur.family for w in s.text.split()]
        if (
            len(fam_words) == 1
            and _fold(fam_words[0]) in _ACADEMIC_ROLE_SURNAMES
            and cur.given
            and prev.family
            and words[prev.last_word].region == words[cur.first_word].region
            and not any(
                words[i].text in _AUTHOR_HARD_SEPARATORS or _is_connective(words[i].text)
                for i in range(prev.last_word + 1, cur.first_word)
            )
        ):
            prev.family.extend(cur.given)
            prev.last_word = max(prev.last_word, cur.given[-1].words[-1])
            continue
        merged.append(cur)
    return merged


def _drop_duplicate_incomplete_authors(inp: TaggerInput, authors: list[_Author]) -> list[_Author]:
    """Drop a single-token clipped/concatenated incomplete author that duplicates a complete one.

    Layout boxes can occasionally clip an author's name across a boundary on one
    region (``HendWibowo``) while another region carries the complete name
    (``Hendy Wibowo``). Drop the incomplete duplicate when a complete author in
    the same byline matches its folded concatenation closely, promoting that
    complete author into the earlier slot when it came from a later region so
    printed first-author order is preserved.
    """
    from difflib import SequenceMatcher

    complete: list[tuple[int, str, _Author]] = [
        (idx, re.sub(r"\W+", "", _full_name_key(a)), a)
        for idx, a in enumerate(authors)
        if a.given and a.family
    ]
    if not complete:
        return authors
    words = inp.words
    promoted: set[int] = set()
    kept: list[_Author] = []
    byline_names = {
        key
        for _, key, author in complete
        if inp.regions[words[author.first_word].region].label != "footer"
    }
    for idx, a in enumerate(authors):
        if idx in promoted:
            continue
        # A running footer may repeat the whole initial-and-surname byline.
        # Keep namesakes within the byline itself.
        if (
            inp.regions[words[a.first_word].region].label == "footer"
            and a.given
            and a.family
            and re.sub(r"\W+", "", _full_name_key(a)) in byline_names
        ):
            continue
        if (not a.given or not a.family) and _incomplete_name(a):
            inc_key = re.sub(r"\W+", "", _full_name_key(a))
            match = (
                next(
                    (
                        (c_idx, ca)
                        for c_idx, ck, ca in complete
                        if c_idx != idx
                        and (
                            inc_key in ck
                            or (
                                inc_key[:3] == ck[:3]
                                and inc_key[-3:] == ck[-3:]
                                and SequenceMatcher(None, inc_key, ck).ratio() >= 0.85
                            )
                        )
                    ),
                    None,
                )
                if len(inc_key) >= 6
                else None
            )
            if match is not None:
                c_idx, ca = match
                if (
                    c_idx > idx
                    and c_idx not in promoted
                    and words[ca.first_word].region != words[a.first_word].region
                ):
                    promoted.add(c_idx)
                    kept.append(ca)
                continue
        kept.append(a)
    return kept


def _with_full_names(
    inp: TaggerInput,
    spans: list[Span],
    authors: list[_Author],
    affiliation_by_mark: Collection[str],
) -> list[_Author]:
    """Take the full name of an author of a "Family, Initials" list from the line that prints it.

    Under "Reed, A., Heron, B. C." the same people follow with their address
    ("Ada Reed, Norland University") or as the contact ("Correspondence: Ada
    Reed"), and the tagger reads them as further authors. They keep their place
    in the list. What the line with the full name prints beside it counts more:
    the email, and the address unless a mark in the list names one.
    """
    listed = _inverted_regions(inp, [s for s in spans if s.field in _NAME_FIELDS])
    if not listed:
        return authors

    def key(author: _Author) -> tuple[str, str]:
        given = _fold(" ".join(s.text for s in author.given))
        return _fold(" ".join(s.text for s in author.family)), given[:1]

    in_list = [a for a in authors if inp.words[a.first_word].region in listed]
    keys = [key(a) for a in in_list]
    merged: set[int] = set()
    for full in authors:
        name = key(full)
        if (
            inp.words[full.first_word].region in listed
            or not all(name)
            or keys.count(name) != 1
            or not any(_is_name_word(inp.words[i].text) for s in full.given for i in s.words)
        ):
            continue
        author = in_list[keys.index(name)]
        merged.add(id(full))
        if author.given is not full.given and all(_reads_as_initials(inp, s) for s in author.given):
            author.given = full.given
        if full.affiliation and not any(mark in affiliation_by_mark for mark in author.marks):
            author.affiliation = full.affiliation
        author.email = full.email or author.email
        author.orcid = author.orcid or full.orcid
        author.corresponding = author.corresponding or full.corresponding
    return [a for a in authors if id(a) not in merged]


def _drop_note_strangers(
    inp: TaggerInput, spans: list[Span], authors: list[_Author]
) -> list[_Author]:
    """Drop the people an author note after the abstract names besides the authors.

    A note printed after the abstract may repeat the byline with each author's
    post ("Ada Kell is Professor of Law at Norland University and the Ivo Marn
    Fellow"): the other names in it, a chair's or a colleague's, are no authors.
    Also drops post-abstract epigraph attributions ("Edith Pearlman (Pearlman,
    2011)") and research-assistance credits ("Marcin Stawarz provided research
    assistance.") once a complete pre-abstract byline is already present.
    """
    abstract = next((s.words[0] for s in spans if s.field == "ABSTRACT"), None)
    if abstract is None:
        return authors
    byline = {_full_name_key(a) for a in authors if a.last_word < abstract and a.given and a.family}
    if not byline:
        return authors
    words = inp.words
    notes = {
        words[a.first_word].region
        for a in authors
        if a.first_word > abstract and _full_name_key(a) in byline
    }
    return [
        a
        for a in authors
        if a.first_word < abstract
        or _full_name_key(a) in byline
        or (words[a.first_word].region not in notes and not _is_post_abstract_stranger(inp, a))
    ]


def _words_between(inp: TaggerInput, tags, lo: int, hi: int, name: str) -> list[str]:
    return [inp.words[i].text for i in range(lo, hi) if _field(tags[i]) == name]


def _without_abstract_among_names(inp: TaggerInput, tags: Sequence[str]) -> Sequence[str]:
    """*tags* without the ABSTRACT between two names of a byline.

    An author manuscript can print behind each name what the author did ("Nora Vale a,*
    [Writing – original draft], Ivo Holt b"). The tagger can take that for the abstract,
    which stands in another region, and the raised letters with it.
    """
    names: dict[int, list[int]] = {}
    starts: dict[int, int] = {}
    for i, tag in enumerate(tags):
        region = inp.words[i].region
        if _field(tag) in _NAME_FIELDS:
            names.setdefault(region, []).append(i)
        elif _field(tag) == "ABSTRACT":
            starts.setdefault(region, i)
    bylines = {
        region
        for region, start in starts.items()
        if region in names and names[region][0] < start < names[region][-1]
    }
    if len(bylines) == len(starts):
        return tags
    return [
        "O" if _field(tag) == "ABSTRACT" and word.region in bylines else tag
        for word, tag in zip(inp.words, tags, strict=True)
    ]


def assemble(
    inp: TaggerInput,
    tags: Sequence[str],
    confidences: Sequence[float],
    *,
    rules: bool = False,
) -> TaggedFrontMatter:
    """Build the front-matter answers from one paper's word tags.

    ``tags`` holds one BIO tag per ``inp.words`` entry and ``confidences`` the
    posterior of that tag (``1.0`` everywhere when the runtime has none).

    ``rules`` adds the readings that put right what a run with no LLM behind
    it would otherwise keep: a keyword closed over its parenthesis, a
    publisher's logo dropped from the authors, letter keys glued to family
    names split off (from the print and as a run), the parts of names and
    the whole names in a byline the tags left out, an abstract kept whole
    across what floats into it, and the institution text the tags left out
    (:attr:`TaggedFrontMatter.untagged_affiliations`).
    Without it the answers are the tagger's as before, and the LLM, when
    there is one, covers the rest.
    """
    if not len(tags) == len(confidences) == len(inp.words):
        raise ValueError("tags and confidences must have one entry per tagger word")
    leading_keys: dict[int, list[str]] = {}
    if rules:
        tags = _without_abstract_among_names(inp, tags)
        tags, leading_keys = _set_codes_aside(inp, tags)
        tags = _repair_byline(inp, tags, confidences)
    spans = _spans(inp, tags, confidences)
    problems: list[str] = []
    confidence: dict[str, float] = {}

    title, title_conf, title_problems = _title(spans, tags, inp, confidences, rules=rules)
    problems.extend(title_problems)
    confidence["title"] = title_conf
    abstract, abstract_conf, abstract_runs_on = _abstract(
        spans, tags, inp, confidences, rules=rules
    )
    if abstract_conf is not None:
        confidence["abstract"] = abstract_conf
    if abstract is None:
        problems.append("no_abstract")
    elif len(WORD_RE.findall(abstract)) < _MIN_ABSTRACT_WORDS:
        problems.append("short_abstract")

    pages = _clean(getattr(_first(spans, "PAGES"), "text", None))
    first_page = last_page = None
    if pages and (m := _PAGE_RANGE_RE.match(pages)):
        first_page, last_page = m.group(1), m.group(2)
    license_span = _first(spans, "LICENSE")
    title_keywords = TitleKeywordsLLM(
        title=title,
        abstract=abstract,
        keywords=_keywords(spans, tags, inp, rules=rules),
        journal=_journal(spans, inp, rules=rules),
        volume=_clean(getattr(_first(spans, "VOLUME"), "text", None)),
        issue=_clean(getattr(_first(spans, "ISSUE"), "text", None)),
        first_page=first_page,
        last_page=last_page,
        issn=_clean(getattr(_first(spans, "ISSN"), "text", None)),
        publisher=_clean(getattr(_first(spans, "PUBLISHER"), "text", None)),
        published=_published(getattr(_first(spans, "DATE"), "text", None))
        or (_year_before_volume(inp) if rules else None),
        license=_license_short(license_span.text if license_span else None),
    )

    authors = [
        a for a in _group_authors(spans, inp if rules else None) if not (rules and _is_publisher(a))
    ]
    if rules:
        authors = _drop_title_bleed_orphan_authors(inp, spans, authors)
        authors = _drop_note_strangers(inp, spans, authors)
        authors = _drop_credit_statement_authors(inp, authors)
        authors = _merge_trailing_role_surname(inp, authors)
        authors = _drop_duplicate_incomplete_authors(inp, authors)
    if not authors:
        problems.append("no_authors")
    name_words = [i for a in authors for s in (*a.given, *a.family) for i in s.words]
    confidence["authors"] = min((confidences[i] for i in name_words), default=0.0)
    if any(not a.family and not a.given for a in authors):
        problems.append("empty_author_name")
    elif any(_incomplete_name(a) for a in authors):
        problems.append("incomplete_author_name")
    if authors and _untagged_byline_words(inp, tags, authors[0].first_word, authors[-1].last_word):
        problems.append("untagged_byline_word")

    # Marks, emails and ORCIDs printed after an author and before the next
    # belong to that author.
    by_surname: dict[str, list[_Author]] = {}
    for author in authors:
        by_surname.setdefault(_surname_ending(author), []).append(author)
    for pos, author in enumerate(authors):
        stop = authors[pos + 1].first_word if pos + 1 < len(authors) else len(inp.words)
        zone_end = stop
        if pos + 1 == len(authors):
            # The last author's zone ends where the next non-mark field starts.
            zone_end = next(
                (
                    i
                    for i in range(author.last_word + 1, len(inp.words))
                    if _field(tags[i]) not in (None, "AUTHOR_MARK", "EMAIL", "ORCID", "FURNITURE")
                ),
                len(inp.words),
            )
        author.marks = [
            *leading_keys.get(author.first_word, ()),
            *_mark_keys(_words_between(inp, tags, author.last_word + 1, zone_end, "AUTHOR_MARK")),
        ]
        for span in spans:
            if not author.last_word < span.words[0] < zone_end:
                continue
            if span.field == "EMAIL" and author.email is None:
                # The last byline zone may run into an untagged footnote.
                # A separate correspondence note has its own recipient(s).
                if rules and inp.words[author.last_word].region != inp.words[span.words[0]].region:
                    from bibr.extract.author_email_harvester import (
                        email_directory_prefix,
                        printed_contact,
                    )

                    region = inp.regions[inp.words[span.words[0]].region].text
                    if (
                        email_directory_prefix(region) is not None
                        or printed_contact(region) is not None
                    ):
                        continue
                author.email = _clean(span.text)
            elif (
                span.field == "ORCID"
                and author.orcid is None
                and (m := _ORCID_RE.search(span.text))
                and not (rules and _names_somebody_else(inp, tags, span, author, by_surname))
            ):
                author.orcid = "-".join(m.groups()).upper()

    if rules:
        byline_digits = {k for a in authors for k in a.marks if _NUMBER_KEY_RE.fullmatch(k)}
        for pos, author in enumerate(authors):
            stop = (
                authors[pos + 1].first_word
                if pos + 1 < len(authors)
                else min(len(inp.words), author.last_word + 6)
            )
            for idx in range(author.last_word + 1, stop):
                if inp.words[idx].region != inp.words[author.last_word].region:
                    break
                norm = unicodedata.normalize("NFKC", inp.words[idx].text)
                if all(c.isdigit() or c in ",-–—;" for c in norm):
                    for d in re.findall(r"[1-9]\d?", norm):
                        if _NUMBER_KEY_RE.fullmatch(d):
                            byline_digits.add(d)
        confirmed_keys = (
            {k for a in authors for k in a.marks if _LONE_LETTER_RE.fullmatch(k)}
            | _key_chain(inp, tags)
            | byline_digits
        )
    else:
        confirmed_keys = set()
    affiliation_by_mark, unmarked_affiliations = _affiliations(
        spans, inp, tags, rules=rules, confirmed_keys=confirmed_keys
    )
    _unglue_letter_keys(
        authors,
        affiliation_by_mark,
        _printed_letter_keys(inp, tags) if rules else (),
        inp=inp if rules else None,
        tags=tags if rules else None,
    )
    if rules:
        unmarked_affiliations = [
            (start, text)
            for start, text in unmarked_affiliations
            if not _EDITOR_NOTE_RE.match(inp.regions[inp.words[start].region].text)
        ]
        affiliation_by_mark, unmarked_affiliations = _keyed_by_print(
            authors, affiliation_by_mark, unmarked_affiliations, inp, tags
        )
        if not affiliation_by_mark and unmarked_affiliations:
            unmarked_affiliations = _recover_interleaved_affiliations(
                authors, unmarked_affiliations, inp, tags
            )
        if not affiliation_by_mark:
            end = max((author.last_word for author in authors), default=-1)
            unmarked_affiliations = _without_contact_repeats(unmarked_affiliations, inp, end)
        unmarked_affiliations = _canonical_unmarked_affiliations(unmarked_affiliations)
    contact: list[tuple[int, str, _Author]] = []
    if rules and not affiliation_by_mark:
        contact = _contact_within_byline(authors, unmarked_affiliations, inp)
    notes = {start for start, _, _ in contact}
    unmarked_affiliations = [item for item in unmarked_affiliations if item[0] not in notes]
    if (
        rules
        and not affiliation_by_mark
        and _link_by_names_in_front(authors, unmarked_affiliations, inp, tags)
    ):
        unattached: list[str] = []
        if any(not author.affiliation for author in authors):
            problems.append("affiliations_unlinked")
    else:
        unattached = _link_affiliations(
            authors, affiliation_by_mark, unmarked_affiliations, problems, notes
        )
    for author in authors:
        # An address printed below the name, above the note, stays.
        below = [start for start, _ in unmarked_affiliations if start > author.last_word]
        if own := [
            text
            for start, text, owner in contact
            if owner is author and not (author.affiliation and below and below[0] < start)
        ]:
            author.affiliation = "; ".join(own)
    noted = rules and read_contact_notes(inp, authors)
    _assign_loose_emails(authors, spans, inp, rules=rules)
    if not noted:
        _flag_corresponding(authors, inp, tags, rules=rules)
    if rules:
        citation_confirmed = _align_surnames_from_citation(authors, inp)
        _refine_surname_from_email(authors, protected=citation_confirmed)
        authors = _with_full_names(inp, spans, authors, affiliation_by_mark)
    first_word = {
        text: span.words[0]
        for span in reversed(spans)
        if span.field == "AFFILIATION" and (text := _clean(span.text))
    }
    # Initials in brackets, tagged as an affiliation, are no row of the table.
    unattached = [t for t in unattached if sum(c.isalpha() for c in t) >= _MIN_AFFILIATION_LETTERS]
    unattached.sort(key=lambda text: first_word.get(text, 0))
    carried = any(_fold(a.affiliation) for a in authors)

    def _family_text(author: _Author) -> str:
        raw = _strip_orcid_icon(" ".join(s.text for s in author.family))
        if rules and _SPACED_CAPS_SURNAME_RE.fullmatch(raw):
            return "".join(raw.split())
        return raw

    author_rows = [
        AuthorLLM(
            given=_given_text(inp, a, rules=rules),
            family=_family_text(a),
            affiliation=a.affiliation,
            email=a.email,
            orcid=a.orcid,
            corresponding=a.corresponding,
        )
        for a in authors
    ]
    return TaggedFrontMatter(
        title_keywords=title_keywords,
        byline=AuthorsLLM(authors=author_rows),
        confidence=confidence,
        problems=problems,
        unattached_affiliations=unattached,
        untagged_affiliations=_untagged_institutions(inp, tags) if rules and not carried else [],
        abstract_runs_on=abstract_runs_on,
        prints_no_abstract=rules and abstract is None,
    )


_POSTAL_CODE_DEDUP_RE = re.compile(
    r"\b(?:"
    r"[A-Z]{1,2}\d{1,2}[A-Z]?\s*\d[A-Z]{2}"
    r"|[A-Z]\d[A-Z]\s*\d[A-Z]\d"
    r"|(?:[A-Z]{1,2}-)?\d{4,6}(?:-\d{3,4})?"
    r")\b"
)
_TRAILING_NOTE_ON_AFFIL_RE = re.compile(
    r"\s*(?:[☯*†‡§¶#‖⁎∗]|\\\(\s*\^\s*\{[^}]*\}\s*\\\))\s*"
    r"(?:these authors|equal(?:ly)?\s+contribut|co-?first|"
    r"(?:co-?)?corresponding\s+authors?\b|correspondence\b).*$",
    re.IGNORECASE,
)
_SYMBOL_ROLE_CLAUSE_RE = re.compile(r"^([*†‡§¶#‖⁎∗]+)\s*(.+)$")
_AFFIL_ROLE_SEG_RE = re.compile(
    r"^(?:"
    r"(?:(?:associate|assistant|adjunct|emeritus|visiting|senior|junior|full|clinical|"
    r"research|teaching|honorary|distinguished|executive|chief|principal)\s+)*"
    r"(?:professor|lecturer|reader|director|dean|chair|researcher|fellow|assistant|"
    r"scholar|scientist|physician|resident|intern|postdoc\w*|doctor|master|veterinarian|"
    r"engineer|specialist|manager|coordinator|officer|attorney(?:-at-law)?|member)\b"
    r"|(?:hab|ph\.?d|m\.?d|d\.?sc|m\.?sc|b\.?sc|ll\.?m|ll\.?b)\.?(\s+in\s+\w+)?"
    r"|(?:counselling|counseling|clinical|research)\s+(?:services\s+)?manager\b"
    r")",
    re.IGNORECASE,
)
_HEAD_OF_INST_PREFIX_RE = re.compile(
    r"^(?:head|chair|director|dean)\s+of\s+(?:the\s+)?(?=(?:[A-ZÀ-Þ]))",
    re.IGNORECASE,
)
_INLINE_LETTER_SPLIT_RE = re.compile(r"(?<=[.;])\s+([a-h])(?=[A-ZÀ-Þ][a-zà-ÿ]{2,})")
_INLINE_SPACED_LETTER_SPLIT_RE = re.compile(r"(?<=[.;])\s+([a-h])\s+(?=[A-ZÀ-Þ])")
# A letter key that stands apart from its address, tagged as a part of it: "e Faculty of Medicine".
_APART_LETTER_RE = re.compile(r"([a-z])\s+(?=[A-ZÀ-Þ])")
_INLINE_DIGIT_GLUED_SPLIT_RE = re.compile(
    r"(?<=[.,;])\s*([1-9]\d?)(?=[A-ZÀ-Þ](?:[a-zà-ÿ]{2,}|[A-Z]{2,}\b))"
)
_INLINE_DIGIT_SPACED_SPLIT_RE = re.compile(r"(?<=[.;])\s+([1-9]\d?)[.)]?\s+(?=[A-ZÀ-Þ])")
# What stands before the number in "No. 37 Sea Road".
_HOUSE_NUMBER_RE = re.compile(r"\b(?:No|Nr)\.\s*$", re.IGNORECASE)


def _affil_dedup_key(text: str) -> str:
    """Comparison key ignoring postal codes, '&'/'and', case, accents, and punctuation."""
    stripped = _POSTAL_CODE_DEDUP_RE.sub(" ", text)
    return _fold(stripped.replace("&", " and "))


def _strip_leading_role_prefixes(text: str) -> str:
    """Strip leading academic role/title/degree clauses before an institution name."""
    cleaned = _TRAILING_NOTE_ON_AFFIL_RE.sub("", text).strip(" ,;.")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) >= 2:
        idx = 0
        while idx < len(parts) - 1:
            seg = re.sub(r"^(?:and\s+)?[*†‡§¶#‖⁎∗]+\s*", "", parts[idx], flags=re.I).strip()
            if not seg:
                idx += 1
                continue
            if _INSTITUTION_RE.search(seg) or _HEAD_OF_INST_PREFIX_RE.match(seg):
                break
            if _AFFIL_ROLE_SEG_RE.match(seg) or (
                _AFFIL_ROLE_SEG_RE.search(seg) and len(seg.split()) <= 5
            ):
                idx += 1
                continue
            break
        if idx > 0:
            cleaned = ", ".join(parts[idx:])
    m_head = _HEAD_OF_INST_PREFIX_RE.match(cleaned)
    if m_head and _INSTITUTION_RE.search(cleaned[m_head.end() :]):
        cleaned = cleaned[m_head.end() :]
    return cleaned.strip(" ,;.")


def _split_symbol_role_affiliations(text: str) -> list[tuple[list[str], str]]:
    """Split '*Role A, †Role B, Inst 1, ‡Role C, Inst 2 and ¶Role D, Inst 3' into keyed rows."""
    raw_parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?", text) if p.strip()]
    if len(raw_parts) < 3:
        return []
    sym_clauses = sum(1 for p in raw_parts if _SYMBOL_ROLE_CLAUSE_RE.match(p))
    if sym_clauses < 2:
        return []
    # Also handle "Inst 2 and ¶Role D" where "and" was not preceded by a comma.
    expanded_parts: list[str] = []
    for p in raw_parts:
        sub = re.split(r"\s+and\s+(?=[*†‡§¶#‖⁎∗]+)", p)
        expanded_parts.extend(s.strip() for s in sub if s.strip())
    groups: list[tuple[list[str], list[str]]] = []
    cur_keys: list[str] = []
    cur_inst: list[str] = []
    for seg in expanded_parts:
        m = _SYMBOL_ROLE_CLAUSE_RE.match(seg)
        if m and not _INSTITUTION_RE.search(m.group(2)):
            if cur_inst:
                groups.append((cur_keys, cur_inst))
                cur_keys, cur_inst = [], []
            cur_keys.append(m.group(1))
        else:
            cur_inst.append(seg)
    if cur_inst:
        groups.append((cur_keys, cur_inst))
    if len(groups) < 2:
        return []
    out: list[tuple[list[str], str]] = []
    for gkeys, ginst in groups:
        inst_text = _strip_leading_role_prefixes(", ".join(ginst))
        if gkeys and inst_text and sum(c.isalpha() for c in inst_text) >= _MIN_AFFILIATION_LETTERS:
            out.append((gkeys, inst_text))
    return out if len(out) >= 2 else []


def _split_inline_affiliations(
    keys: list[str], text: str, confirmed_keys: Collection[str] = ()
) -> list[tuple[list[str], str]]:
    """Split inline marker-prefixed multi-affiliations ('Inst A. bInst B', ', 5NHH ..., 6SNF...')."""
    text = _TRAILING_NOTE_ON_AFFIL_RE.sub("", text).strip(" ;.")
    if not text:
        return []
    if sym_split := _split_symbol_role_affiliations(text):
        return sym_split
    if not keys:
        if m_rng := re.match(r"^(\d{1,2}\s*[-–—]\s*\d{1,2})\s*(?=[A-ZÀ-ÞА-ЯЁ])", text):
            rng_keys = _mark_keys(re.findall(r"\d+|[-–—]", m_rng.group(1)))
            if len(rng_keys) >= 2:
                next_seq = str(int(rng_keys[-1]) + 1)
                tail_text = text[m_rng.end() :]
                corroborated = set(rng_keys).issubset(confirmed_keys) or any(
                    m.group(1) == next_seq
                    for pat in (_INLINE_DIGIT_GLUED_SPLIT_RE, _INLINE_DIGIT_SPACED_SPLIT_RE)
                    for m in pat.finditer(tail_text)
                )
                if corroborated:
                    keys = rng_keys
                    text = tail_text.strip()
        elif m_num := re.match(
            r"^([1-9]\d?)(?=[A-ZÀ-ÞА-ЯЁ](?:[a-zà-ÿа-яё]{2,}|[A-Z]{2,}\b))", text
        ):
            keys = [m_num.group(1)]
            text = text[m_num.end() :].strip()
        elif (m_sp_num := re.match(r"^([1-9]\d?)\s+(?=[A-ZÀ-ÞА-ЯЁ])", text)) and m_sp_num.group(
            1
        ) in confirmed_keys:
            keys = [m_sp_num.group(1)]
            text = text[m_sp_num.end() :].strip()
        elif (m_let := re.match(r"^([a-h])(?=[A-ZÀ-Þ][a-zà-ÿ]{2,})", text)) and (
            m_let.group(1) in confirmed_keys
            or _INLINE_LETTER_SPLIT_RE.search(text[m_let.end() :])
            or _INLINE_SPACED_LETTER_SPLIT_RE.search(text[m_let.end() :])
        ):
            keys = [m_let.group(1)]
            text = text[m_let.end() :].strip()

    # 1. Glued or spaced lowercase letter markers after '.' or ';'.
    matches = list(_INLINE_LETTER_SPLIT_RE.finditer(text))
    if not matches:
        spaced = list(_INLINE_SPACED_LETTER_SPLIT_RE.finditer(text))
        if (
            spaced
            and all(
                "," in text[: m.start()] or _INSTITUTION_RE.search(text[: m.start()])
                for m in spaced[:1]
            )
            and all(
                _INSTITUTION_RE.search(text[m.end() :]) or "," in text[m.end() :] for m in spaced
            )
        ):
            matches = spaced
    if matches:
        out: list[tuple[list[str], str]] = []
        first = _strip_leading_role_prefixes(text[: matches[0].start()])
        if first:
            out.append((list(keys), first))
        for idx, m in enumerate(matches):
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            part = _strip_leading_role_prefixes(text[m.end() : end])
            if part:
                out.append(([m.group(1)], part))
        if len(out) >= 2:
            return out

    # 2. Inline numeric markers (glued ', 5NHH' or spaced '. 2 Dept'), not "No. 37 Sea Road".
    d_matches = [
        m
        for m in _INLINE_DIGIT_GLUED_SPLIT_RE.finditer(text)
        if not text[m.end(1) :].startswith(("D ", "M ", "st ", "nd ", "rd ", "th "))
        and not _HOUSE_NUMBER_RE.search(text[: m.start(1)])
    ]
    if not d_matches:
        d_matches = [
            m
            for m in _INLINE_DIGIT_SPACED_SPLIT_RE.finditer(text)
            if "," in text[: m.start()]
            and ("," in text[m.end() :] or _INSTITUTION_RE.search(text[m.end() :]))
            and not _HOUSE_NUMBER_RE.search(text[: m.start(1)])
        ]
    if d_matches:
        valid = []
        for idx, m in enumerate(d_matches):
            prev_end = d_matches[idx - 1].end() if idx > 0 else 0
            nxt_start = d_matches[idx + 1].start() if idx + 1 < len(d_matches) else len(text)
            before_chunk = text[prev_end : m.start()]
            after_chunk = text[m.end() : nxt_start]
            if ("," in before_chunk or _INSTITUTION_RE.search(before_chunk)) and (
                "," in after_chunk or _INSTITUTION_RE.search(after_chunk)
            ):
                valid.append(m)
        if valid:
            out = []
            first = _strip_leading_role_prefixes(text[: valid[0].start()])
            if first:
                out.append((list(keys), first))
            for idx, m in enumerate(valid):
                end = valid[idx + 1].start() if idx + 1 < len(valid) else len(text)
                part = _strip_leading_role_prefixes(text[m.end() : end])
                if part:
                    out.append(([m.group(1)], part))
            if len(out) >= 2:
                return out

    return [(keys, _strip_leading_role_prefixes(text))]


def _cut_at_raised_keys(
    inp: TaggerInput, span: Span, confirmed_keys: Collection[str]
) -> tuple[str, list[tuple[list[str], str]]]:
    """Cut "Departments of <sup>1</sup> Medicine and <sup>4</sup> Surgery, West University".

    The tagger can read several addresses on one line as a single one. A raised
    number that an author carries is never a part of an address, so it opens
    the next one, with the numbers listed beside it ("<sup>1,2</sup> Department").
    Returns the text before the first key and the keyed rows.
    """
    words = inp.words
    lists: list[list[int]] = []
    for i in span.words:
        key = _printed_key(words[i].text)
        if key is None or not key.isdigit() or not all(_raised(inp, i)):
            continue
        if lists and all(
            words[j].text in _KEY_LIST_SEPARATORS for j in range(lists[-1][-1] + 1, i)
        ):
            lists[-1].append(i)
        else:
            lists.append([i])
    opened = []
    for numbers in lists:
        keys = _mark_keys([words[i].text for i in range(numbers[0], numbers[-1] + 1)])
        if any(key in confirmed_keys for key in keys):
            opened.append((numbers[0], numbers[-1], keys))
    rows: list[tuple[list[str], str]] = []
    stop = span.words[-1] + 1
    for first, last, keys in reversed(opened):
        text = _clean(" ".join(inp.text[words[last].end : words[stop - 1].end].split())) or ""
        text = _strip_leading_role_prefixes(re.sub(r"\s+(?:and|&)$", "", text))
        if text:
            rows.insert(0, (keys, text))
        stop = first
    if not rows:
        return span.text, []
    return " ".join(inp.text[words[span.words[0]].start : words[stop].start].split()), rows


def _affiliations(
    spans: list[Span],
    inp: TaggerInput,
    tags,
    *,
    rules: bool = False,
    confirmed_keys: Collection[str] = (),
) -> tuple[dict[str, str], list[tuple[int, str]]]:
    """Affiliations keyed by the mark printed in front of them, and unmarked ones.

    Unmarked affiliations keep their first word index, for linking by position.
    With ``rules``, a mark that is a letter glued to the affiliation's first word
    ("aUniversità") keys it with the letter and gives the word back to its text,
    multi-key prefixes ("1, 2", "1-2") expand cleanly, inline multi-affiliations
    are split, also at a raised key, and role prefixes are stripped.
    """
    words = inp.words
    by_mark: dict[str, str] = {}
    unmarked: list[tuple[int, str]] = []
    previous_end = 0
    for span in spans:
        if span.field != "AFFILIATION":
            continue
        head, keyed_rows = (
            _cut_at_raised_keys(inp, span, confirmed_keys) if rules else (span.text, [])
        )
        text = _clean(head) or ""
        if not text and not keyed_rows:
            continue
        mark_indices = [
            i for i in range(previous_end, span.words[0]) if _field(tags[i]) == "AFF_MARK"
        ]
        marks = [words[i].text for i in mark_indices]
        if rules and mark_indices:
            # Expand backward across ',' / '-' / '–' / 'and' in the same region
            # when the tagger tagged only the trailing mark of '1, 2' or '1-2'.
            first_m = mark_indices[0]
            reg = words[first_m].region
            first_key = _printed_key(words[first_m].text)
            if first_key is not None:
                is_num = first_key.isdigit()
                j = first_m - 1
                while j - 1 >= previous_end and words[j].region == reg and tags[j] == "O":
                    sep = words[j].text
                    prev_tok = words[j - 1].text
                    prev_key = _printed_key(prev_tok)
                    if (
                        sep in _KEY_LIST_SEPARATORS
                        and words[j - 1].region == reg
                        and tags[j - 1] == "O"
                        and prev_key is not None
                        and prev_key.isdigit() == is_num
                    ):
                        marks = [prev_tok, sep, *marks]
                        j -= 2
                    else:
                        break
        keys = _mark_keys(marks)
        prev_bound = previous_end
        previous_end = span.words[-1] + 1
        if rules and len(marks) == 1 and (letter := _keyed_word_letter(marks[0])):
            keys, text = [letter], f"{marks[0][1:]} {text}"
        elif rules and not marks and span.words[0] > prev_bound:
            prev_i = span.words[0] - 1
            reg = words[span.words[0]].region
            if (
                tags[prev_i] == "O"
                and words[prev_i].region == reg
                and (
                    _opens_region(inp, prev_i)
                    or (
                        prev_i > 0
                        and words[prev_i - 1].region == reg
                        and words[prev_i - 1].text in (".", ";")
                    )
                )
            ):
                if (letter := _keyed_word_letter(words[prev_i].text)) and letter in confirmed_keys:
                    keys, text = [letter], f"{words[prev_i].text[1:]} {text}"
                elif glued := _split_glued_digit_keys(words[prev_i].text):
                    keys, word_rest = glued
                    text = f"{word_rest} {text}"
        if (
            rules
            and not keys
            and (apart := _APART_LETTER_RE.match(text))
            and apart[1] in confirmed_keys
            and apart[1] not in by_mark
        ):
            keys, text = [apart[1]], text[apart.end() :]
        if (
            rules
            and not keys
            and span.words[0] > 0
            and _field(tags[span.words[0] - 1]) == "EMAIL"
            and (
                _EMAIL_OWNER_RE.fullmatch(text)
                or sum(c.isalpha() for c in text) < _MIN_AFFILIATION_LETTERS
            )
        ):
            # An email's owner initials are not a second institution, nor is the "or"
            # between two emails.
            continue
        entries = (
            _split_inline_affiliations(keys, text, confirmed_keys=confirmed_keys)
            if rules
            else [(keys, text)]
        )
        if keyed_rows and not text:
            keyed_rows[0][0].extend(keys)
        for e_keys, e_text in [*entries, *keyed_rows]:
            if not e_text:
                continue
            if e_keys:
                for key in e_keys:
                    by_mark.setdefault(key, e_text)
            else:
                unmarked.append((span.words[0], e_text))
    return by_mark, unmarked


def _canonical_unmarked_affiliations(
    unmarked: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Reuse the first spelling after key resolution, keeping every position for linking."""
    if len(unmarked) <= 1:
        return unmarked
    out: list[tuple[int, str]] = []
    first: dict[str, str] = {}
    for start, text in unmarked:
        if key := _affil_dedup_key(text):
            text = first.setdefault(key, text)
        out.append((start, text))
    return out


def _untagged_address(inp: TaggerInput, tags, box: list[int]) -> tuple[int, str] | None:
    """The institution that the words ``box`` name without a tag, and its first word.

    An email address or an ORCID iD in the same box ends it.
    """
    words = inp.words
    for contact, run in groupby(box, lambda i: _field(tags[i]) in ("EMAIL", "ORCID")):
        untagged = [i for i in run if _field(tags[i]) is None]
        if contact or not 2 <= len(untagged) <= _MAX_UNTAGGED_LINE_WORDS:
            continue
        text = " ".join(inp.text[words[untagged[0]].start : words[untagged[-1]].end].split())
        text = _ADDRESS_CUE_RE.sub("", text).strip(" ,;·•*")
        if _reads_as_affiliation(text):
            return untagged[0], text
    return None


def _recover_interleaved_affiliations(
    authors: list[_Author],
    unmarked: list[tuple[int, str]],
    inp: TaggerInput,
    tags,
) -> list[tuple[int, str]]:
    """Recover untagged institution blocks sitting between authors when later authors
    already carry tagged unmarked affiliations (e.g. Cyrillic first author's affiliation
    left untagged while the second author's was tagged)."""
    if len(authors) < 2 or not unmarked:
        return unmarked
    words = inp.words
    by_region: dict[int, list[int]] = {}
    for i, w in enumerate(words):
        by_region.setdefault(w.region, []).append(i)
    abstract_word = next((i for i, t in enumerate(tags) if _field(t) == "ABSTRACT"), len(words))
    added: list[tuple[int, str]] = []
    for pos, author in enumerate(authors):
        hi = authors[pos + 1].first_word if pos + 1 < len(authors) else abstract_word
        hi = min(hi, abstract_word)
        if any(author.last_word < start < hi for start, _ in unmarked):
            continue
        # Only recover when a later author already has a following unmarked affiliation.
        if not any(start > hi for start, _ in unmarked):
            continue
        for reg, indices in by_region.items():
            if indices[-1] <= author.last_word or indices[0] >= hi:
                continue
            if _SECTION_HEADING_RE.match(inp.regions[reg].text):
                break
            fields = [_field(tags[i]) for i in indices]
            if any(f in _NAME_FIELDS or f == "ABSTRACT" for f in fields):
                continue
            if address := _untagged_address(inp, tags, indices):
                added.append(address)
                break
    if not added:
        return unmarked
    return sorted([*unmarked, *added], key=lambda item: item[0])


def _in_front(inp: TaggerInput, start: int) -> str:
    """What its region prints in front of the address that begins with the word ``start``."""
    return inp.text[inp.words[_region_start(inp, start)].start : inp.words[start].start]


def _contact_within_byline(
    authors: list[_Author], unmarked: list[tuple[int, str]], inp: TaggerInput
) -> list[tuple[int, str, _Author]]:
    """The addresses, with their owner, of a note that stands between the names.

    An author manuscript prints "Correspondence to: Dr Lin Moss, Department of X, ..." at the
    foot of page 1 and goes on with the byline on page 2. The address belongs to Lin Moss and
    is not the one below the other names of page 1.
    """
    contact = []
    for start, text in unmarked:
        first, note = _region_start(inp, start), _in_front(inp, start)
        if (
            _CORRESPONDING_RE.search(note)
            and any(author.first_word > start for author in authors)
            and not any(first <= author.first_word < start for author in authors)
        ):
            printed = _fold(note)
            # The name nearest to the address, and "Yan Liu" rather than "Yan Li".
            named = [
                (printed.rfind(name) + len(name), len(name), n)
                for n, author in enumerate(authors)
                if (name := _full_author_name(author)) and name in printed
            ]
            if not named:
                # "Dr L Moss" and "Lin B. Moss" are Lin Moss when no other author is a Moss.
                alone = [n for n, author in enumerate(authors) if _has_family_name(note, author)]
                named = [(0, 0, alone[0])] if len(alone) == 1 else []
            if named:
                contact.append((start, text, authors[max(named)[2]]))
    return contact


def _without_contact_repeats(
    unmarked: list[tuple[int, str]], inp: TaggerInput, end: int
) -> list[tuple[int, str]]:
    """Drop an address that the note to the corresponding author prints again.

    "Correspondence to: Dr Lin Moss, Department of X, West Hospital, 1 Kelp Road, ..." has every
    part of the address under the byline, and a street. It says nothing about the other authors.
    The note stands behind the last name, whose word is *end*: in "Ada Kell (corresponding
    author), Department of X", the address is the author's own.
    """

    def in_note(start: int) -> bool:
        return start > end and _CORRESPONDING_RE.search(_in_front(inp, start)) is not None

    def parts(text: str) -> set[str]:
        return {_fold(part) for part in text.split(",")}

    printed = [parts(text) for start, text in unmarked if not in_note(start)]
    return [
        (start, text)
        for start, text in unmarked
        if not (in_note(start) and any(address <= parts(text) for address in printed))
    ]


def _link_by_names_in_front(
    authors: list[_Author], unmarked: list[tuple[int, str]], inp: TaggerInput, tags
) -> bool:
    """Link the addresses under a byline that each stand behind the names of their authors.

    "Ada Kell, Omar Moss, Department of X, West University": nothing but full names of the
    byline may stand in front of an address, and every address must have some. A row of the
    list that the tagger left out ("Bea Till, East University") is read as well.
    """
    if not unmarked:
        return False
    words = inp.words
    byline = [author for author in authors if author.last_word < unmarked[0][0]]
    people = Counter(map(_full_author_name, byline))
    if any(_full_author_name(author) not in people for author in authors[len(byline) :]):
        return False  # only a list of ORCIDs may name the authors again

    def ends(name: str) -> tuple[str, str]:
        first, *more = name.split() or [""]
        return _fold(first), _fold(more[-1] if more else first)

    by_ends: dict[tuple[str, str], list[str]] = {}
    for author in byline:
        printed = " ".join(span.text for span in (*author.given, *author.family))
        by_ends.setdefault(ends(printed), []).append(_fold(printed))

    def who(printed: str) -> str | None:
        """The one author of this name; the list can print a middle name more or less."""
        name = _fold(printed)
        alike = [name] if name in people else by_ends.get(ends(printed), [])
        return alike[0] if len(alike) == 1 and people[alike[0]] == 1 else None

    named: list[tuple[str, list[str | None]]] = []
    for start, text in unmarked:
        first = start
        while (
            first
            and words[first - 1].region == words[start].region
            and _field(tags[first - 1]) not in ("AFFILIATION", "EMAIL")
        ):
            first -= 1
        before = inp.text[words[first].start : words[start].start]
        names = [who(part) for part in re.split(r"[,;:&]|\band\b", before) if _fold(part)]
        if not names or None in names:
            return False
        named.append((text, names))
    if len(named) == 1 and not people.keys() <= set(named[0][1]):
        return False  # the end of a byline can stand in the box of its only address
    i = _region_end(inp, unmarked[0][0])
    while i < unmarked[-1][0]:
        row = range(i, _region_end(inp, i))
        i = row.stop
        parts = inp.text[words[row.start].start : words[row.stop - 1].end].split(",")
        names = []
        while parts and (name := who(parts[0])):
            names.append(name)
            del parts[0]
        text = ",".join(parts).strip(_TRIM)
        if (
            names
            and all(tags[k] == "O" for k in row)
            and text[:1].isupper()
            and not _degree_word(parts[0].strip())
            and _INSTITUTION_RE.search(text)
        ):
            named.append((text, names))
    for author in authors:
        name = _full_author_name(author)
        author.affiliation = "; ".join(
            dict.fromkeys(text for text, names in named if name in names)
        )
    return True


def _names_an_author_in_brackets(text: str, authors: list[_Author]) -> bool:
    """Whether *text* is a piece of a list that says whose each address is.

    "Department of Law (A Kell), School of Music (O Moss, B Till), ...": it is not everybody's.
    """
    inside = " ".join(re.findall(r"\(([^()]*)", text))
    return any(_has_family_name(inside, author) for author in authors)


def _link_affiliations(
    authors: list[_Author],
    by_mark: dict[str, str],
    unmarked: list[tuple[int, str]],
    problems: list[str],
    notes: Collection[int] = (),
) -> list[str]:
    """Give each author their affiliations; return the tagged ones no author took.

    ``notes`` are the places of notes within the byline (see :func:`_contact_within_byline`).
    """
    tagged = list(dict.fromkeys([*by_mark.values(), *(text for _, text in unmarked)]))
    if not authors:
        return tagged
    taken: set[str] = set()
    if by_mark:
        for author in authors:
            texts: list[str] = []
            for key in author.marks:
                text = by_mark.get(key)
                if text is None:
                    if not _is_symbol(key) and "affiliation_mark_unresolved" not in problems:
                        # A digit or letter key with no affiliation behind it:
                        # the list was not read, so the LLM resolves it.
                        problems.append("affiliation_mark_unresolved")
                    continue
                if text not in texts:
                    texts.append(text)
            author.affiliation = "; ".join(texts)
            taken.update(texts)
        return [text for text in tagged if text not in taken]
    if not unmarked:
        return []
    # A single distinct institution can be printed more than once.
    if len(tagged) == 1:
        if _names_an_author_in_brackets(tagged[0], authors):
            problems.append("affiliations_unlinked")
            return tagged
        for author in authors:
            author.affiliation = tagged[0]
        return []
    # Several unmarked affiliations: link each to the authors printed between
    # it and the previous one ("Name / Institution / Name / Institution").
    starts = [start for start, _ in unmarked]
    if starts[0] > authors[-1].last_word:
        problems.append("affiliations_unlinked")
        return tagged
    for author in authors:
        pos = bisect.bisect_right(starts, author.last_word)
        # The names above a note go on behind it: an address further on is not theirs alone.
        if pos < len(unmarked) and not any(author.last_word < n < starts[pos] for n in notes):
            author.affiliation = unmarked[pos][1]
        else:
            author.affiliation = ""
        taken.add(author.affiliation)
    if any(not a.affiliation for a in authors):
        problems.append("affiliations_unlinked")
    return [text for text in tagged if text not in taken]


def _reads_as_affiliation(text: str) -> bool:
    """Whether a line of untagged text names an institution and nothing else.

    An institution word is not enough: a journal's name, a download stamp, a
    funder, an imprint or a sentence of the paper holds one as well.
    """
    return (
        bool(_INSTITUTION_RE.search(text))
        and not _NOT_AFFILIATION_RE.match(text)
        and not _NOT_AFFILIATION_ANYWHERE_RE.search(text)
        and not _EDITOR_NOTE_RE.match(text)
        and not _PROSE_RE.search(text)
        and not (_JOB_TITLE_RE.match(text) and "," not in text)
    )


def _untagged_institutions(inp: TaggerInput, tags) -> list[str]:
    """Institution text the tagger left out of every field, before the abstract.

    Two rules, for a paper in which no author took an affiliation:

    * a run of untagged words after a family name, in the byline's region
      ("Arnold K. Ho University of Michigan"), when it names an institution;
    * a region with no tagged word at all, of text, heading or header kind,
      that names an institution.

    Both stop at the abstract or at the first heading of the body (the input
    is the tagger's window of pages, and a paper with a cover sheet prints its
    affiliations on the second), and both leave out what reads as something
    else (see :func:`_reads_as_affiliation`).
    """
    words = inp.words
    by_region: dict[int, list[int]] = {}
    for i, word in enumerate(words):
        by_region.setdefault(word.region, []).append(i)

    def printed(indices: list[int]) -> str:
        """The words as printed: each run of adjacent words as one slice of the input."""
        runs: list[list[int]] = []
        for i in indices:
            if runs and i == runs[-1][-1] + 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        text = " ".join(inp.text[words[run[0]].start : words[run[-1]].end] for run in runs)
        return _ADDRESS_CUE_RE.sub("", re.sub(r"\s+", " ", text)).strip(" ,;·•*")

    found: list[str] = []
    for region, indices in by_region.items():
        fields = [_field(tags[i]) for i in indices]
        if "ABSTRACT" in fields or _SECTION_HEADING_RE.match(inp.regions[region].text):
            break
        if any(f in _NAME_FIELDS for f in fields):
            at = 0
            while at < len(indices):
                if fields[at] != "FAMILY":
                    at += 1
                    continue
                end = at + 1
                while end < len(indices) and fields[end] in (None, "AUTHOR_MARK", "AFF_MARK"):
                    end += 1
                run = [indices[n] for n in range(at + 1, end) if fields[n] is None]
                text = printed(run)
                if 2 <= len(run) <= _MAX_UNTAGGED_RUN_WORDS and _reads_as_affiliation(text):
                    found.append(text)
                at = end
        elif all(f is None for f in fields) and inp.regions[region].label in (
            "text",
            "paragraph_title",
            "header",
        ):
            text = printed(indices)
            if 2 <= len(indices) <= _MAX_UNTAGGED_LINE_WORDS and _reads_as_affiliation(text):
                found.append(text)
    return list(dict.fromkeys(found))


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if c.isalnum() and not unicodedata.combining(c)).lower()


def _full_author_name(author: _Author) -> str:
    return _fold(" ".join(s.text for s in (*author.given, *author.family)))


def _has_family_name(text: str, author: _Author) -> bool:
    """Whether the family name stands in *text* as words of its own."""
    family = " ".join(span.text for span in author.family)
    name, printed = (" ".join(map(_fold, part.split())) for part in (family, text))
    return bool(name) and f" {name} " in f" {printed} "


def _surname_ending(author: _Author) -> str:
    """The last word of the family name, by which a text can be searched for many authors."""
    return _fold((" ".join(span.text for span in author.family).split() or [""])[-1])


_ADDRESS_NAME_RE = re.compile(r"([\w.+-]{1,64})@")
_MIN_SURNAME_IN_ADDRESS = 4


def _names_somebody_else(
    inp: TaggerInput,
    tags: Sequence[str],
    orcid: Span,
    author: _Author,
    by_surname: dict[str, list[_Author]],
) -> bool:
    """Whether another author is printed between *author* and the ORCID iD, nearest to it.

    A list "Ada Kell https://orcid.org/..." below the byline opens with the first author, and
    stands behind the last one.
    """
    first = orcid.words[0]
    start = first
    while start > author.last_word + 1 and _field(tags[start - 1]) != "ORCID":
        start -= 1
    if start == first:
        return False
    text = inp.text[inp.words[start].start : inp.words[first].start]
    endings = {_fold(word) for word in re.split(r"[^\w'’-]+", text)}
    named = [a for ending in endings - {""} for a in by_surname.get(ending, ())]
    named = [a for a in named if _has_family_name(text, a)]
    if not named and (addresses := _ADDRESS_NAME_RE.findall(text)):
        # "ada.vanderkell@norland.example Orcid: ...": the address tells whose iD it is.
        address = _fold(addresses[-1])
        named = [
            a
            for ending, group in by_surname.items()
            if len(ending) >= _MIN_SURNAME_IN_ADDRESS and ending in address
            for a in group
        ]
    letters = _fold(text)

    def place(a: _Author) -> int:
        given, family = (_fold(" ".join(s.text for s in part)) for part in (a.given, a.family))
        return max(letters.rfind(given + family), letters.rfind(family + given))

    nearest = max(named, key=place, default=None)
    if nearest is not None and place(nearest) >= 0:
        return nearest is not author
    return bool(named) and not any(a is author for a in named)


def _assign_loose_emails(
    authors: list[_Author], spans: list[Span], inp: TaggerInput, *, rules: bool = False
) -> None:
    """Give an email printed away from the byline to the author it names.

    With ``rules``, of two names the address holds, one inside the other ("Berg"
    and "Steinberg" in "omsteinberg@"), it names the longer. The second address of
    an author who has one goes to nobody else ("Lin" in "long.chunlin@").
    """
    taken = {a.email for a in authors if a.email}
    for span in spans:
        if span.field != "EMAIL":
            continue
        email = _clean(span.text)
        if not email or email in taken:
            continue
        local = _fold(email.split("@", 1)[0])
        if rules:
            from bibr.extract.author_email_harvester import is_a_second_address, printed_contact

            # A local part may include a middle name shared with a different
            # author's surname. Prefer a unique full name printed with the address.
            region = inp.regions[inp.words[span.words[0]].region].text
            entry = printed_contact(region)
            if entry and entry[1] == email:
                target = _fold(entry[0])
                block = _fold(region.split(email, 1)[0])
                owners = [
                    (a, name)
                    for a in authors
                    if a.given
                    and a.family
                    and (name := _full_author_name(a))
                    and (name in block or name in local)
                ]
                if any(name == target for _, name in owners):
                    owner = owners[0][0]
                    if len(owners) == 1 and not owner.email:
                        owner.email = email
                        taken.add(email)
                    continue
            names = (
                (
                    " ".join(s.text for s in a.given),
                    " ".join(s.text for s in a.family),
                    bool(a.email),
                )
                for a in authors
            )
            if is_a_second_address(local, names):
                continue
        matches = [
            a
            for a in authors
            if a.email is None
            and (family := _fold(" ".join(s.text for s in a.family)))
            and len(family) >= 3
            and family in local
        ]
        if rules:
            families = [_fold(" ".join(s.text for s in a.family)) for a in matches]
            matches = [
                a
                for a, family in zip(matches, families, strict=True)
                if not any(family != other and family in other for other in families)
            ]
            if not matches:
                # The one author of a card, whatever the address looks like.
                card = inp.words[span.words[0]].region
                beside = [a for a in authors if inp.words[a.first_word].region == card]
                matches = [a for a in beside if a.email is None and len(beside) == 1]
        if len(matches) == 1:
            matches[0].email = email
            taken.add(email)


_CITE_AUTHOR_ENTRY_RE = re.compile(
    r"([A-ZÀ-ÖØ-Þa-zà-öø-ÿ][^\d,;():]{1,60}?)\s+([A-ZÀ-ÖØ-Þ](?:[\s.\-]?[A-ZÀ-ÖØ-Þ]){0,3})\b"
)


def _align_surnames_from_citation(authors: list[_Author], inp: TaggerInput) -> set[int]:
    """Align multi-word surname boundaries using the paper's printed 'How to cite' block.

    When a printed self-citation renders an author as '<Family> <Initials>'
    (e.g. 'Moisés de Almeida Leite R') and the byline parsed the same full token
    sequence with a narrower family span ('Rodrigo Moisés de Almeida' / 'Leite'),
    move the confirmed surname prefix from ``given`` to ``family``.
    Returns the ``id(author)`` set whose surname boundary is confirmed by the citation.
    """
    confirmed: set[int] = set()
    entries = _CITE_AUTHOR_ENTRY_RE.findall(_own_citation_text(inp))
    if not entries:
        return confirmed
    for author in authors:
        if not (author.given and author.family):
            continue
        g_spans = list(author.given)
        f_spans = list(author.family)
        g_words = [i for s in g_spans for i in s.words]
        f_words = [i for s in f_spans for i in s.words]
        all_words = g_words + f_words
        tokens = [inp.words[i].text for i in all_words]
        if len(tokens) < 2:
            continue
        g0_fold = _fold(tokens[0])
        for fam_str, inits in entries:
            fam_clean = re.sub(r"^(?:and|&)\s+", "", fam_str.strip(), flags=re.I)
            fam_tokens = fam_clean.split()
            if len(fam_tokens) < len(f_words) or len(fam_tokens) >= len(tokens):
                continue
            init_letters = [c.casefold() for c in inits if c.isalpha()]
            if not init_letters or not g0_fold or g0_fold[0] != init_letters[0]:
                continue
            suffix = tokens[-len(fam_tokens) :]
            if [_fold(t) for t in suffix] == [_fold(t) for t in fam_tokens]:
                confirmed.add(id(author))
                if len(fam_tokens) > len(f_words) and len(g_words) >= 2:
                    split_at = len(all_words) - len(fam_tokens)
                    new_g = all_words[:split_at]
                    new_f = all_words[split_at:]
                    author.given = [Span("GIVEN", tuple(new_g), _printed(inp, new_g), 1.0)]
                    author.family = [Span("FAMILY", tuple(new_f), _printed(inp, new_f), 1.0)]
                break
    return confirmed


def _refine_surname_from_email(authors: list[_Author], protected: Collection[int] = ()) -> None:
    """Split a middle name mistakenly grouped into ``family`` when the author's
    email local part matches '<given_first><last_family>' without the middle token
    (e.g. 'Conor' / 'Sinclair Smith' + 'conorsmith@uvic.ca' -> 'Conor Sinclair' / 'Smith')."""
    for author in authors:
        if id(author) in protected:
            continue
        if not (author.given and author.family and author.email):
            continue
        g_tokens = " ".join(s.text for s in author.given).split()
        f_tokens = " ".join(s.text for s in author.family).split()
        if len(g_tokens) != 1 or len(f_tokens) < 2:
            continue
        if f_tokens[0].casefold() in _NAME_PARTICLES:
            continue
        local = _fold(author.email.split("@", 1)[0])
        g_fold = _fold(g_tokens[0])
        mid_fold = _fold(f_tokens[0])
        last_fold = _fold(f_tokens[-1])
        if (
            len(mid_fold) >= 3
            and len(last_fold) >= 3
            and mid_fold not in local
            and local == f"{g_fold}{last_fold}"
        ):
            new_given = " ".join([*g_tokens, *f_tokens[:-1]])
            author.given = [replace(author.given[0], text=new_given)]
            author.family = [replace(author.family[-1], text=f_tokens[-1])]


def _flag_corresponding(
    authors: list[_Author], inp: TaggerInput, tags, *, rules: bool = False
) -> None:
    """Mark the author a "Corresponding author" note points at, by symbol, email or name."""
    region_words: dict[int, list[int]] = {}
    for i, word in enumerate(inp.words):
        region_words.setdefault(word.region, []).append(i)
    cue_regions: list[tuple[list[int], int]] = []
    symbols: set[str] = set()
    for indices in region_words.values():
        cues = _cue_positions(inp, indices)
        if cues:
            cue_regions.append((indices, cues[0]))
            symbols.update(_cue_symbol(inp, tags, indices, pos) for pos in cues)
    if rules and len(authors) == 1 and (authors[0].email or cue_regions):
        authors[0].corresponding = True
        return
    if not cue_regions:
        return
    symbols.discard("")
    if rules:
        from bibr.extract.author_email_harvester import (
            correspondence_note,
            printed_contact,
            without_email_directory,
        )

        notes = [inp.regions[inp.words[indices[0]].region].text for indices, _ in cue_regions]
        notes = [correspondence_note(note) for note in without_email_directory(notes)]
    else:
        notes = [" ".join(inp.words[i].text for i in indices) for indices, _ in cue_regions]
    cue_text = _fold("".join(notes))
    for author in authors:
        by_symbol = bool(symbols.intersection(author.marks))
        by_email = bool(author.email) and _fold(author.email or "") in cue_text
        author.corresponding = by_symbol or by_email
    if rules:
        # When a plural "Corresponding authors:" region is followed immediately by
        # separate-region named entries ("Name, Affil. Email: ..."), include them too.
        cue_reg_ids = [inp.words[indices[0]].region for indices, _ in cue_regions]
        for cr in cue_reg_ids:
            cr_text = inp.regions[cr].text or ""
            if not re.match(r"^\s*[\W\d_]*(?:co-?)?corresponding\s+authors\b", cr_text, re.I):
                continue
            extra: list[tuple[_Author, str]] = []
            for nxt_r in range(cr + 1, min(len(inp.regions), cr + 5)):
                if nxt_r not in region_words:
                    break
                nxt_txt = inp.regions[nxt_r].text or ""
                if "@" not in nxt_txt:
                    break
                entry = printed_contact(nxt_txt, under_heading=True)
                if not entry:
                    break
                target = _fold(entry[0])
                hits = [
                    a for a in authors if a.given and a.family and _full_author_name(a) == target
                ]
                if len(hits) != 1:
                    break
                extra.append((hits[0], entry[1]))
            if extra and (
                len(authors) < 3
                or sum(1 for a in authors if a.corresponding or any(a is h for h, _ in extra))
                < len(authors)
            ):
                for hit, em in extra:
                    hit.corresponding = True
                    if hit.email is None:
                        hit.email = em
    if rules and len(authors) >= 2 and all(a.corresponding for a in authors):
        # Never leave all 3+ authors flagged from a shared email directory, and for
        # 2-author non-plural '*Correspondence:' blocks restrict to the symbol-marked
        # author when only one carries the correspondence symbol.
        sym_only = [bool(symbols.intersection(a.marks)) for a in authors]
        is_plural_cue = any(
            re.search(r"\b(?:co-?)?corresponding\s+authors\b", n, re.I) for n in notes
        )
        if 1 <= sum(sym_only) < len(authors) and (len(authors) >= 3 or not is_plural_cue):
            for author, flag in zip(authors, sym_only, strict=True):
                author.corresponding = flag
            return
        if len(authors) >= 3:
            strict_lines = [
                line.strip()
                for note in notes
                for line in re.split(r"[\r\n]+|(?<=[.!?])\s+", note)
                if _CORRESPONDING_RE.search(line)
            ]
            strict_text = _fold("".join(strict_lines))
            strict_flags = [bool(a.email) and _fold(a.email or "") in strict_text for a in authors]
            if 1 <= sum(strict_flags) < len(authors):
                for author, flag in zip(authors, strict_flags, strict=True):
                    author.corresponding = flag
                return
            for author in authors:
                author.corresponding = False
    if not any(author.corresponding for author in authors):
        # Name fallback for correspondence blocks where the email is opaque or
        # the cue carries no marker symbol (e.g. Taylor & Francis "CONTACT Name email").
        # Restrict to text starting at the cue word so a byline sharing the region
        # cannot match every author.
        post_cue = [
            _fold(inp.words[i].text)
            for indices, first_cue in cue_regions
            for i in indices[first_cue:]
        ]
        post_cue_text = "".join(post_cue)
        post_cue_words = f" {' '.join(filter(None, post_cue))} "
        named: list[_Author] = []
        for author in authors:
            family = _fold(" ".join(s.text for s in author.family))
            given_full = _fold(" ".join(s.text for s in author.given))
            given_first = _fold((author.given[0].text.split() or [""])[0]) if author.given else ""
            if not family or not given_full:
                continue
            if len(family) < 3:
                # Word by word: "An Li" is not in "Japan Limited".
                given = [_fold(inp.words[i].text) for s in author.given for i in s.words]
                if f" {' '.join(filter(None, given))} {family} " in post_cue_words:
                    named.append(author)
            elif (
                f"{given_full}{family}" in post_cue_text
                or f"{family}{given_full}" in post_cue_text
                or (len(given_first) >= 2 and f"{given_first}{family}" in post_cue_text)
            ):
                named.append(author)
        # A local part can itself spell an unrelated author's full name.
        if rules and len(named) > 1 and len(notes) == 1 and (entry := printed_contact(notes[0])):
            before = _fold(notes[0].split(entry[1], 1)[0])
            printed = [a for a in named if _full_author_name(a) in before]
            if len(printed) == 1 and _full_author_name(printed[0]) == _fold(entry[0]):
                named = printed
        if named and (len(authors) < 3 or len(named) < len(authors)):
            for author in named:
                author.corresponding = True
    if rules and not any(author.corresponding for author in authors):
        # A cue alone in its region heads the next one, which then opens with the name:
        # "Correspondence" over "A. Kell, Department of Law". Over the byline itself it
        # is the label of a letter to the editor.
        bylines = {inp.words[author.first_word].region for author in authors}
        for indices, _ in cue_regions:
            region = inp.words[indices[0]].region + 1
            if len(indices) > _LONE_CUE_WORDS or region not in region_words or region in bylines:
                continue
            opening = re.split(r"[,;:(\d\n]", inp.regions[region].text.strip(), maxsplit=1)[0]
            named = [author for author in authors if _prints_name(opening, author)]
            if len(named) == 1:
                named[0].corresponding = True


def _prints_name(text: str, author: _Author) -> bool:
    """Whether *text* is the author's name, the given name in full or in initials."""
    given = " ".join(s.text for s in author.given)
    family = _fold(" ".join(s.text for s in author.family))
    printed = _fold(re.sub(r"^\s*(?:(?:Dr|Prof(?:essor)?)\b\.?\s*)+", "", text, flags=re.I))
    lead = printed.removesuffix(family)
    if lead in {"", printed}:
        return False
    initials = "".join(_fold(part)[:1] for part in re.split(r"[\s.-]+", given))
    return _fold(given).startswith(lead) or initials.startswith(lead)


# The most words of a region that holds a correspondence cue and nothing else:
# "* Corresponding author:", "Address for correspondence:".
_LONE_CUE_WORDS = 4
# How far from a correspondence cue its note's symbol may stand, in words:
# "* To whom correspondence", "Corresponding author *".
_CUE_SYMBOL_BEFORE = 4
_CUE_SYMBOL_AFTER = 3


def _cue_positions(inp: TaggerInput, indices: list[int]) -> list[int]:
    """Positions in ``indices`` of the words a correspondence cue starts on."""
    starts: list[int] = []
    offset = 0
    for i in indices:
        starts.append(offset)
        offset += len(inp.words[i].text) + 1
    text = " ".join(inp.words[i].text for i in indices)
    matches = list(_CORRESPONDING_RE.finditer(text))
    if "@" in text:
        matches.extend(_CONTACT_CUE_RE.finditer(text))
    return sorted(
        {max(pos for pos, start in enumerate(starts) if start <= m.start()) for m in matches}
    )


def _cue_symbol(inp: TaggerInput, tags, indices: list[int], cue: int) -> str:
    """The symbol the note of the cue at ``indices[cue]`` is keyed by, or "".

    A footnote region often holds several notes ("* Corresponding author ...
    † Equal contribution"): only the symbol printed next to the cue, before it
    in the same sentence or just after it, keys the corresponding author.
    """

    texts = [inp.words[i].text for i in indices]

    def symbol_at(pos: int) -> bool:
        return set(texts[pos]) <= _SYMBOL_MARKS and _field(tags[indices[pos]]) != "AUTHOR_MARK"

    def run_at(pos: int) -> str:
        """The symbol at ``pos`` with its repeats around it: "*" "*" is "**"."""
        same = {pos}
        for step in (-1, 1):
            p = pos + step
            while 0 <= p < len(texts) and texts[p] == texts[pos] and symbol_at(p):
                same.add(p)
                p += step
        return texts[pos] * len(same)

    for pos in range(cue - 1, max(-1, cue - 1 - _CUE_SYMBOL_BEFORE), -1):
        if symbol_at(pos):
            return run_at(pos)
        if inp.words[indices[pos]].text in {".", ";"}:
            break
    for pos in range(cue + 1, min(len(indices), cue + 1 + _CUE_SYMBOL_AFTER)):
        if symbol_at(pos):
            return run_at(pos)
    return ""


__all__ = ["Span", "TaggedFrontMatter", "assemble"]

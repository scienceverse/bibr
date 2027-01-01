"""Wrapper for the content (text) in a scientific paper. We should be able to retrieve it in various
formats - as a text_df, in a section:text dictionary, as a single string etc.

Is built by PDFParser from OCR output."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from bibr.input.consolidate_text import clean_text_content_late
from bibr.ocr.types import TextLayerKind
from bibr.processing_warnings import ProcessingWarning

if TYPE_CHECKING:
    import pandas as pd

    from bibr.document.model import DocumentLayer
    from bibr.extract.front_matter import FrontMatterResolution
    from bibr.extract.front_role import FrontRolePredictions
    from bibr.extract.page_head_citation import PageHead
    from bibr.extract.self_citation import PrintedCitation
    from bibr.front_tagger.assemble import TaggedFrontMatter
    from bibr.models import PaperMetadata, PaperReference
    from bibr.validation import ValidationIssue


# section classification (IMRaD+)
class CanonicalSection(StrEnum):
    TITLE = "title"
    ABSTRACT = "abstract"
    INTRODUCTION = "intro"
    METHODS = "method"
    RESULTS = "results"
    DISCUSSION = "discussion"
    REFERENCES = "references"
    ACKNOWLEDGMENT = "acknowledgment"
    FUNDING = "funding"
    KEYWORDS = "keywords"
    ENDNOTE = "endnote"
    APPENDIX = "appendix"
    OPEN_DATA = "open_data"
    AUTHOR_CONTRIBUTIONS = "author_contributions"
    COI = "coi"
    ETHICS = "ethics"
    FOOTNOTE = "footnote"
    TABLE = "table"
    FIGURE = "figure"
    UNKNOWN = "unknown"  # fallback


CANONICAL_SECTION_ALIASES = {
    # Heuristic aliases for lookup-based section classification.
    # All values must be in normalized form (lowercase, no leading numbers/dots)
    # to match the output of normalize_text().
    CanonicalSection.ABSTRACT: [
        "abstract",
        "summary",
        "precis",
        "executive summary",
        # Psych Science / Sage journal pattern: a brief policy-relevance
        # statement that appears alongside the abstract.
        "statement of relevance",
        "significance statement",
        "research highlights",
    ],
    CanonicalSection.INTRODUCTION: [
        "introduction",
        "background",
        "overview",
        "preamble",
        "motivation",
        "context",
        "background and related work",
        "background and motivation",
        "related work",
        "related works",
        "literature review",
        "state of the art",
        "prior work",
        "preliminaries",
    ],
    CanonicalSection.METHODS: [
        "method",
        "methods",
        "materials",
        "methodology",
        "experimental",
        "materials and methods",
        # Cell Press.
        "star methods",
        "star★methods",
        "materials & methods",
        "experimental section",
        "experimental design",
        "experimental setup",
        "study design",
        "procedures",
        "model",
        "data collection",
        "proposed method",
        "proposed approach",
        "implementation",
        "participants",
        "statistical analysis",
        "statistical methods",
        "measures",
        "instruments",
        "data sources",
        "study population",
        "sample",
        "research design",
        "research methodology",
    ],
    CanonicalSection.RESULTS: [
        "results",
        "findings",
        "experimental results",
        "computational results",
        "results and discussion",
        "results & discussion",
        "evaluation",
        "experiments",
        "experiments and results",
        "empirical results",
        "performance evaluation",
        "observations",
        "ablation study",
        "ablation studies",
    ],
    CanonicalSection.DISCUSSION: [
        "discussion",
        "interpretation",
        "limitations",
        "general discussion",
        "limitations and future work",
        "implications",
        "strengths and limitations",
        # Conclusions read more naturally as a flavour of discussion than as
        # an endnote (data-availability/appendix territory).
        "conclusion",
        "conclusions",
        "concluding remarks",
        "summary and conclusions",
        # Closing sections that look ahead are the end of the argument, which
        # is how section gold types them; endnotes are publisher's notes and
        # supplementary-material pointers.
        "future work",
        "outlook",
        "conclusions and future work",
        "conclusion and outlook",
        "final remarks",
        "broader impact",
        "broader impacts",
    ],
    CanonicalSection.REFERENCES: [
        "references",
        "bibliography",
        "works cited",
        "literature cited",
        "citations",
        "cited literature",
        "reference list",
    ],
    CanonicalSection.ACKNOWLEDGMENT: [
        "acknowledgments",
        "acknowledgements",
        "transparency",
        "action editor",
        # Author-metadata headings ("Corresponding author", "ORCID iDs") are
        # not listed: they name no section type, see
        # ``is_author_metadata_heading``.
    ],
    CanonicalSection.AUTHOR_CONTRIBUTIONS: [
        "author contributions",
        "author contribution",
        "credit authorship contribution statement",
        "credit author statement",
        "contribution statement",
        "authors' contributions",
        "contributors",
    ],
    CanonicalSection.COI: [
        "conflict of interest",
        "conflicts of interest",
        "competing interests",
        "competing interest",
        "declaration of interest",
        "declaration of conflicting interests",
        "declaration of competing interest",
        # Journal of Antimicrobial Chemotherapy's competing-interests heading.
        "transparency declarations",
    ],
    CanonicalSection.ETHICS: [
        "ethics",
        "ethics statement",
        "ethical approval",
        "irb approval",
        "informed consent",
        "consent to participate",
        "consent for publication",
        "ethics declaration",
        "institutional review board",
    ],
    CanonicalSection.FUNDING: [
        "funding",
        "financial support",
    ],
    CanonicalSection.KEYWORDS: [
        "keywords",
        "key words",
    ],
    # The three back-matter types that are neither a statement nor the reference
    # list, one definition each:
    # * ENDNOTE: end matter around the article: where the supplementary material
    #   is (under any wording), publisher's notes, "Additional information".
    # * APPENDIX: an appendix, content printed after the article's last part.
    # * FOOTNOTE: notes, wherever printed ("Notes", "Endnotes", "Author note"),
    #   and author-metadata blocks (see ``is_author_metadata_heading``).
    CanonicalSection.ENDNOTE: [
        "supplementary material",
        "supplementary materials",
        "supplementary information",
        "supplemental material",
        "supplemental data",
        "supporting information",
        "extended data",
        "online supplement",
        "annexes",
        "annex",
    ],
    CanonicalSection.APPENDIX: [
        "appendix",
        "appendices",
    ],
    CanonicalSection.OPEN_DATA: [
        "data availability",
        "data availability statement",
        "open practices",
        "open science",
        "open science statement",
        "code availability",
        "code availability statement",
        "materials availability",
        "data and code availability",
        "data sharing",
        "availability of data and materials",
        "availability of data and material",
        "open data",
        "reproducibility",
        "reproducibility statement",
    ],
    CanonicalSection.FIGURE: [
        "figure",
        "figures",
        # Float lists printed after a manuscript's references.
        "figure legends",
        "figure captions",
        "legends to figures",
        "tables and figures",
        "figures and tables",
    ],
    CanonicalSection.TABLE: [
        "table",
        "tables",
    ],
    CanonicalSection.FOOTNOTE: [
        "endnote",
        "endnotes",
        "footnote",
        "footnotes",
        "note",
        "notes",
    ],
}

# Recognize translated section headings so unclassified front-matter labels do not become
# spurious title sections.
_NON_ENGLISH_SECTION_ALIASES = {
    CanonicalSection.ABSTRACT: [
        "abstrak",
        "аннотация",
        "анотація",
        "özet",
        "resumen",
        "resumo",
        "résumé",
        "riassunto",
        "sammanfattning",
        "samenvatting",
        "sommario",
        "streszczenie",
        "zusammenfassung",
        "要旨",
        "摘要",
        "초록",
    ],
    CanonicalSection.KEYWORDS: [
        "kata kunci",
        "ключевые слова",
        "ключові слова",
        "anahtar kelimeler",
        "palabras clave",
        "palavras-chave",
        "palavras chave",
        "mots-clés",
        "mots clés",
        "schlagwörter",
        "schlüsselwörter",
        "słowa kluczowe",
        "キーワード",
        "关键词",
        "關鍵詞",
    ],
    CanonicalSection.REFERENCES: [
        "bibliografi",
        "bibliografia",
        "bibliografía",
        "bibliographie",
        "daftar pustaka",
        "literatur",
        "literatura",
        "literaturverzeichnis",
        "referencias",
        "referências",
        "références",
        "kaynakça",
        "literatuur",
        "literatuurlijst",
        "referências bibliográficas",
        "referencias bibliográficas",
        "riferimenti bibliografici",
        "литература",
        "список литературы",
        "список використаних джерел",
        "参考文献",
        "참고문헌",
    ],
    # The printed part names of research papers, and the longer forms some
    # journals print ("Материалы и методы исследования"): a part name inside
    # a longer heading is trusted only when it covers most of it, so a
    # common longer form is listed whole. Results merged with discussion is
    # results; conclusions are discussion.
    CanonicalSection.INTRODUCTION: [
        "pendahuluan",
        "latar belakang",
        "tinjauan pustaka",
        "introducción",
        "antecedentes",
        "introdução",
        "referencial teórico",
        "fundamentação teórica",
        "revisão da literatura",
        "revisão de literatura",
        "einleitung",
        "einführung",
        "hintergrund",
        "hintergrund und fragestellung",
        "giriş",
        "введение",
        "вступ",
        "wstęp",
        "wprowadzenie",
        "úvod",
        "inleiding",
        "introduzione",
        "はじめに",
        "緒言",
        "引言",
        "前言",
        "서론",
        "مقدمة",
        "المقدمة",
    ],
    CanonicalSection.METHODS: [
        "metode",
        "metode penelitian",
        "metodologi",
        "metodologi penelitian",
        "bahan dan metode",
        "metodología",
        "método",
        "métodos",
        "materiales y métodos",
        "material y métodos",
        "material y método",
        "participantes",
        "instrumentos",
        "análisis estadístico",
        "metodologia",
        "material e métodos",
        "material e método",
        "materiais e métodos",
        "procedimentos metodológicos",
        "procedimentos",
        "coleta de dados",
        "análise estatística",
        "tipo de estudo",
        "desenho do estudo",
        "méthodologie",
        "méthode",
        "méthodes",
        "matériel et méthodes",
        "matériels et méthodes",
        "matériel et méthode",
        "methodik",
        "methode",
        "methoden",
        "material und methoden",
        "material und methode",
        "materiaal en methoden",
        "materiali e metodi",
        "metodi",
        "metodo",
        "yöntem",
        "yöntemler",
        "gereç ve yöntem",
        "gereç ve yöntemler",
        "materyal ve yöntem",
        "materyal ve metot",
        "metody",
        "metodyka",
        "materiał i metody",
        "materiały i metody",
        "materiál a metody",
        "методы",
        "методика",
        "методология",
        "методы исследования",
        "материалы и методы",
        "материал и методы",
        "материалы и методы исследования",
        "методи",
        "методи дослідження",
        "матеріали та методи",
        "матеріали і методи",
        "方法",
        "材料与方法",
        "资料与方法",
        "研究方法",
        "対象と方法",
        "材料と方法",
        "방법",
        "연구 방법",
        "연구방법",
        "대상 및 방법",
        "المنهجية",
        "منهجية البحث",
    ],
    CanonicalSection.RESULTS: [
        "hasil",
        "hasil dan pembahasan",
        "hasil penelitian",
        "hasil penelitian dan pembahasan",
        "resultados",
        "resultados y discusión",
        "resultados e discussão",
        "resultados e discussões",
        "résultats",
        "résultats et discussion",
        "ergebnisse",
        "ergebnisse und diskussion",
        "resultaten",
        "risultati",
        "risultati e discussione",
        "bulgular",
        "bulgular ve tartışma",
        "wyniki",
        "wyniki badań",
        "wyniki i dyskusja",
        "výsledky",
        "výsledky a diskuse",
        "результаты",
        "результаты исследования",
        "результаты и обсуждение",
        "результаты и их обсуждение",
        "результаты исследования и их обсуждение",
        "результати",
        "результати дослідження",
        "результати та обговорення",
        "результати і обговорення",
        "结果",
        "结果与讨论",
        "结果与分析",
        "結果",
        "結果と考察",
        "결과",
        "연구 결과",
        "연구결과",
        "결과 및 고찰",
        "النتائج",
        "النتائج والمناقشة",
    ],
    CanonicalSection.DISCUSSION: [
        "pembahasan",
        "kesimpulan",
        "kesimpulan dan saran",
        "simpulan",
        "discusión",
        "conclusiones",
        "conclusión",
        "consideraciones finales",
        "limitaciones",
        "discussão",
        "conclusões",
        "conclusão",
        "considerações finais",
        "limitações",
        "limitações do estudo",
        "diskussion",
        "schlussfolgerung",
        "schlussfolgerungen",
        "fazit",
        "fazit für die praxis",
        "limitationen",
        "ausblick",
        "discussie",
        "conclusie",
        "conclusies",
        "discussione",
        "discussione e conclusioni",
        "conclusioni",
        "conclusione",
        "tartışma",
        "sonuç",
        "tartışma ve sonuç",
        "dyskusja",
        "wnioski",
        "diskuse",
        "závěr",
        "závěry",
        "обсуждение",
        "обсуждение результатов",
        "заключение",
        "выводы",
        "обговорення",
        "обговорення результатів",
        "висновки",
        "討論",
        "讨论",
        "结论",
        "考察",
        "結論",
        "おわりに",
        "고찰",
        "결론",
        "논의",
        "المناقشة",
        "الخاتمة",
        "الاستنتاجات",
    ],
}

for _section, _aliases in _NON_ENGLISH_SECTION_ALIASES.items():
    CANONICAL_SECTION_ALIASES.setdefault(_section, []).extend(
        alias for alias in _aliases if alias not in CANONICAL_SECTION_ALIASES.get(_section, ())
    )
del _section, _aliases


# Printed page furniture — article-type kickers, badges and info-box labels
# that are neither a section heading nor an article title. The section
# classifier has no vocabulary member for "journal furniture", so on these rows
# it emitted TITLE confidently and they seeded false front-matter records
# (10.1515_ffp-2017-0016 "SHORT COMMUNICATION" stole the DOI row from the real
# record). Lives here rather than in ``bibr.extract.front_matter`` because both
# the structure layer (section classification, running-header detection) and
# the extract layer need it, and structure must not import extract.
FRONT_MATTER_FURNITURE_LABELS = frozenset(
    {
        "article history",
        "article info",
        "article information",
        "check for updates",
        "copyright",
        "how to cite this article",
        "open access",
        "original article",
        "original research",
        "research article",
        "short communication",
        "to cite this article",
        "you may also like",
    }
)

# Labels a manuscript prints in front of its title ("Title: ..."): they name the row.
TITLE_NAME_LABELS = frozenset(
    {
        "title",
        "article title",
        "paper title",
        "manuscript title",
        "full title",
        "title of the article",
        "title of the paper",
        "title of the manuscript",
        "titel",
        "titre",
        "titolo",
        "título",
        "tytuł",
        "název",
        "название",
        "başlık",
    }
)


# What a line below the title opens with when it does not go on with it: the label of its
# short form, or a word about the manuscript ("This paper is under review").
_WORK = r"(?:paper|manuscript|article|pre-?print|chapter|version|draft)"
NOT_TITLE_LINE_RE = re.compile(
    r"\W*(?:(?:(?:(?:short|running|abbreviated)\s+){1,2}(?:title|head(?:er|ing|line)?)|kolumnentitel|"
    r"kurztitel|titre\s+court|titre\s+courant|t[ií]tulo\s+(?:corto|abreviado|resumido)|"
    r"titolo\s+breve)\s?[:：]|manuscript\s+draft\s?-"
    rf"|this\s+(?:{_WORK}\s+(?:is|has|was|will|may|might)|is\s+(?:an?|the)\s+(?:\S+\s+){{0,3}}?{_WORK})\b)",
    re.IGNORECASE,
)


# Printed journal/proceedings mastheads. Like the furniture labels above, these
# are needed both in the structure layer (a masthead repeated as a page banner
# must stay demoted) and in the extract layer (it must never be selected as the
# article title).
FRONT_MATTER_MASTHEAD_RE = re.compile(
    r"^(?:program abstracts?|proceedings|session\s+\d+\b|table of contents|contents\b|"
    r"in\s+this\s+issue\b|journal of\b|annual (?:scientific )?meeting\b)",
    re.IGNORECASE,
)


def is_exact_front_matter_furniture(text: str) -> bool:
    """Anchored match: the whole row is a printed furniture label, not content.

    Anchored full-string matching only — a substring of a genuine title must
    never match.
    """

    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return normalized.strip(" :.") in FRONT_MATTER_FURNITURE_LABELS


# Headings that group other sections without being a section type of their
# own: the BMC/Springer "Declarations" block, and the fixed box headings of
# Lancet ("Research in context"), AHA ("Clinical Perspective") and BMJ ("What
# this study adds") papers. A list of abbreviations is no part of the paper
# either. The classifier types them UNKNOWN without asking the model or the LLM,
# which read them as Acknowledgments or as IMRaD parts, and the hierarchy keeps
# them top level without letting them parent the body.
SECTION_CONTAINER_HEADINGS = frozenset(
    {
        "abbreviations",
        "abbreviations used",
        "abbreviations and acronyms",
        "list of abbreviations",
        "paper context",
        "declarations",
        "statements and declarations",
        "research in context",
        "evidence before this study",
        "added value of this study",
        "implications of all the available evidence",
        "clinical perspective",
        "what is new",
        "what are the clinical implications",
        "key messages",
        "what is already known",
        "what is already known on this topic",
        "what this study adds",
        "what this paper adds",
    }
)

# Manuscript and preprint cover-sheet labels printed as headings ("Word count",
# "Running title: ...", "Posted Date: September 29th, 2026", "Manuscript
# Number: ...", "Disclaimer: The manuscript ...", "RESPONSIBLE EDITOR Ada Lee"), the
# dates of an article ("Published: July 24, 2026") and eLife's list of its versions
# ("Reviewed preprint v1"). They name no section: the classifier types them UNKNOWN
# instead of letting the model or the LLM guess a title or an abstract.
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_SECTION_FURNITURE_RE = re.compile(
    r"^(?:word counts?|running (?:title|head)|short title|posted date|"
    r"manuscript (?:number|no|id)|author(?:s|\(s\))?|corresponding authors?|disclaimer)\s*(?::.*)?$"
    r"|^responsible editor\b"
    r"|^(?:received|revised|submitted|accepted|published)(?: online| on| for publication)?\s*:?\s*"
    rf"(?:{_MONTH}\s+\d|\d{{1,4}}[\s./‐–-]+(?:\d|{_MONTH}))"
    r"|^reviewed preprint(?: v\d+)?$|^version of record\s*:?$"
)

# Author-metadata labels printed as headings: where to write to an author, who
# the authors are, their affiliations, biographies and ORCID iDs
# ("Correspondence to:", "*Corresponding author", "Author details", "About the
# authors", "Affiliations", "ORCID iDs"). They name no section type either. A
# classifier that has to answer picks acknowledgments, and the address, the
# biography or the affiliation list then counts as acknowledgment text. The
# front-matter reader finds these blocks by position and by their heading, not
# by a section type. "Author note" is left to the classifier: in APA
# manuscripts it holds the acknowledgments and the funding statement.
_AUTHOR_METADATA_HEADING_RE = re.compile(
    r"^[\W_]*(?:"
    r"(?:address(?:es)? for |authors? for |for )?correspondence(?: to| address(?:es)?)?"
    r"|corresponding authors?(?:['’]s?)?(?: (?:address|e-?mail|information|details))?"
    r"|authors?['’]?s?['’]? (?:details|information|affiliations?|biograph(?:y|ies))"
    r"|authors? and affiliations?|affiliations?"
    r"|about the authors?(?: ?\(s\))?|information about the authors?(?: ?\(s\))?"
    r"|notes on (?:the )?contributors?|biographical notes?"
    r"|(?:authors?['’]?s?['’]? )?orcid(?:s| ids?)?(?: of the authors?)?"
    r"|(?:информация|сведения) об автор(?:е|ах)|об автор(?:е|ах)"
    r"|(?:endere[cç]o para |direcci[oó]n (?:de|para) |autora? (?:de|para) )?correspond[eê]ncia"
    r"|korrespondenzadresse|korrespondierende[rn]? autor(?:in)?"
    r"|adresse de correspondance|correspondance|auteure? correspondante?"
    r")\s*(?:[:/].*)?$"
)


# More box headings, which the classifier is still asked about. The front-matter
# record ends at the first heading typed as body: with no type here, it would run
# on through the box into an article that opens without a heading. Once the
# record is built, a body type is taken from them as well.
_BOX_HEADINGS = frozenset(
    {
        "how this study might affect research, practice or policy",
        "what is the central question of this study",
        "what is the main finding and its importance",
        "highlights",
        "article highlights",
        "key points",
    }
)


def _heading_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def is_section_container_heading(text: str) -> bool:
    """Whether a heading only groups other sections (``SECTION_CONTAINER_HEADINGS``)."""
    return _heading_key(text).strip(" :.?!") in SECTION_CONTAINER_HEADINGS


def is_foreign_abstract_heading(text: str) -> bool:
    """Whether a heading is the abstract's name in another language ("RIASSUNTO")."""
    names = _NON_ENGLISH_SECTION_ALIASES[CanonicalSection.ABSTRACT]
    return _heading_key(text).strip(" :.") in names


def is_box_heading(text: str) -> bool:
    """Whether a heading opens a box that says what the paper adds (``_BOX_HEADINGS``)."""
    return _heading_key(text).strip(" :.?!∙•") in _BOX_HEADINGS


def is_author_metadata_heading(text: str) -> bool:
    """Whether a heading labels author metadata (correspondence, details, affiliations, ORCID)."""
    return _AUTHOR_METADATA_HEADING_RE.match(_heading_key(text).strip(" .")) is not None


def is_cover_sheet_label(text: str) -> bool:
    """Whether a line is a cover-sheet label ("Running title: ...", "Disclaimer: ...")."""
    return _SECTION_FURNITURE_RE.match(_heading_key(text).strip(" .")) is not None


def is_section_furniture_heading(text: str) -> bool:
    """Whether a heading is a cover-sheet label or an author-metadata label.

    Neither opens body text. The classifier answers UNKNOWN for a cover-sheet
    label and FOOTNOTE for an author-metadata label.
    """
    return is_cover_sheet_label(text) or is_author_metadata_heading(text)


@dataclass
class Provenance:
    """Spatial source of a parsed item on a source page.

    ``bbox`` follows glmocr's normalised 0–1000 coordinate system as
    ``(x1, y1, x2, y2)``.  Multiple instances per node are allowed when
    content spans pages or non-contiguous regions (e.g. column wraps).
    Internal-only: never exported in the JSON schema.
    """

    page_no: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class CaptionCandidate:
    """One source caption region considered for document-wide ownership."""

    caption_id: str
    text: str
    object_type: str
    page_number: int | None
    bbox: tuple[float, float, float, float] | None
    source_index: int


@dataclass(frozen=True)
class CaptionAssignment:
    """Deterministic caption ownership decision, including abstentions."""

    caption_id: str
    object_id: str | None
    score: float
    reasons: tuple[str, ...]
    ambiguous: bool = False


@dataclass(frozen=True)
class CaptionAssignmentReceipt:
    """Lossless caption candidates and their document-wide decisions."""

    candidates: tuple[CaptionCandidate, ...]
    assignments: tuple[CaptionAssignment, ...]


@dataclass
class PaperSection:
    """
    A flat representation of the Table of Contents.

    ``children`` is populated post-parse from ``parent_section_id`` to
    expose the tree without breaking the existing flat list contract.
    """

    section_id: int  # The unique ID (0=Root, then 1, 2, ...)
    header: str  # "Data Collection"
    level: int  # 1–6 (numbering-aware); 0 reserved for Root. Internal-only.
    parent_section_id: int | None  # Points to the containing section
    section_type: CanonicalSection = CanonicalSection.UNKNOWN
    # A positional reference section has no classifier score.
    classification_score: float | None = 0.0
    # Provenance of the classification decision — which tier produced
    # ``section_type``/``classification_score``: "exact_alias", "substring_alias",
    # "alias_prior", "model", "llm", "parent_context", "title", "implicit",
    # "positional", "appendix_repair", "imrad_dedup" (type reset because a
    # higher-trust duplicate kept it), "statement_tagger" (the opt-in
    # statement tagger), "run_in_label" (an end-matter paragraph that opens
    # with a printed statement label), or "abstract_text" (the section that holds
    # the words of the decided abstract). None when unclassified. Exported, with
    # the score, as ``extraction.diagnostics.section_classification``.
    classification_source: str | None = None
    # Optional signal from the trained section classifier — True/False when the
    # MiniLM head produced a prediction, None when no signal was available
    # (alias-lookup hit, LLM-only path, or no_llm). Consumed by
    # ``assign_hierarchy_from_top_level`` in ``section_tree.py``.
    is_top_level_predicted: bool | None = None
    # Transient flag: True when this section's ``level`` was assigned from a
    # confidently matched PDF-outline (bookmark) entry. Signals
    # ``assign_hierarchy_from_top_level`` to treat the level/parent as
    # authoritative (like a numbered heading) and not overwrite it. Never
    # serialized (json_export builds SectionExport from named fields).
    outline_level_authoritative: bool = False
    # Transient, never serialized: the type the heading is set in, read from the
    # PDF text layer as (size in points, weight 4-8, upright, centred); "centred" is None
    # where the heading fills its lines. None for a heading OCR read and for formats
    # without pages. Consumed by ``nest_by_print`` in ``heading_styles.py``.
    print_style: tuple[float, int, bool, bool | None] | None = None
    # Transient, never serialized: True for a label without a number that starts its
    # paragraph ("Participants. We asked ..."). It lies below the heading printed
    # before it; see ``nest_run_in_labels`` in ``heading_styles.py``.
    is_run_in: bool = False
    provenance: list[Provenance] = field(default_factory=list)
    children: list[PaperSection] = field(default_factory=list, repr=False, compare=False)
    # Internal provenance: an inferred label is not text printed in the document.
    # Keep this independent of classification_source, which later tiers overwrite.
    header_is_synthetic: bool = False
    # "figure", "table" or "footnote" on the section ``create_content_sections``
    # makes to hold one caption or footnote. The export has no such sections:
    # their sentences become the caption and footnote rows that ``figure``,
    # ``table`` and ``footnote`` point at.
    synthetic_kind: str | None = None
    # On a footnote's synthetic section: the marker the note is printed with
    # ("1", "*", "†"); None when none is printed or detected.
    footnote_label: str | None = None
    # JATS may print a section number separately from the heading.
    section_label: str | None = None
    # Transient, never serialized: True when JATS/BITS XML explicitly declared
    # this section's semantic type (@sec-type, <abstract>, <notes notes-type>,
    # <ack>, <app>, <ref-list>). Scoped strictly to XML; HTML/ePub stay False.
    native_type_authoritative: bool = field(default=False, repr=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class NativeReferenceAnchor:
    """Source identity of a JATS reference row, including unparsed entries."""

    position: int  # 1-based position across all ref-lists
    list_id: int  # position of the first direct <ref> in this <ref-list>
    label: str  # explicit <label>, empty when omitted
    doi: str | None = field(default=None, kw_only=True)  # tagged in an otherwise plain citation


@dataclass
class PaperSentence:
    """
    Lightweight sentence object.
    """

    text_id: int
    text: str
    section_id: int  # originating section
    paragraph_id: int  # originating paragraph
    page_number: int | None = None  # source page (1-based, PDF only)
    is_display_formula: bool = False  # True when this sentence holds a display-math formula
    # Source bboxes for the underlying paragraph(s).  All sentences split from a
    # single paragraph share the same provenance list — sub-sentence bbox is
    # not derivable from region-level OCR output.  Empty for DOCX-native input.
    provenance: list[Provenance] = field(default_factory=list)
    # Training-side region metadata sourced from the first contributing layout region.
    # Keys: font_size, font_bold, is_italic, bbox (0..1000 layout space),
    # region_type, plus region_page/region_index: that region's RegionSummary
    # ``(page, index)``, and list_entry (OcrRegionResult.list_entry).
    # None for DOCX-native input or when font metadata was not extracted.
    region_meta: dict | None = None
    # Whether any of the text may come from OCR. ``finalize_text`` repairs OCR
    # artifacts only there. Native parsers (DOCX, JATS, HTML, ePub) and PDF
    # paragraphs built only from the embedded text layer set False; unknown
    # provenance keeps the default, so it still gets the OCR repairs.
    from_ocr: bool = True
    # The ``$…$`` spans the parser itself wrote into ``text`` (DOCX inline
    # equations). ``finalize_text`` unwraps these wherever they sit, glued to a
    # word included ("the $n$th"); other dollar signs in document text are
    # mostly literal, so only a tightly delimited pair of them counts as math.
    # Like ``from_ocr`` it lives only here: no export or checkpoint reads it.
    inline_math: tuple[str, ...] = ()
    # The paragraph (or region) this sentence was split from, with its inline
    # formatting, as a styled source (bibr.utils.inline_markup); None when the
    # source printed none. Sentences of one paragraph share the same string.
    # The export carries its styles onto the final text as ``text[].formatted``.
    styled_source: str | None = None
    native_reference: NativeReferenceAnchor | None = None
    # A display equation's separate printed label, without outer parentheses.
    formula_label: str | None = None


@dataclass
class RegionSummary:
    """Compact summary of a layout-detected region, preserved for analysis."""

    page: int
    index: int
    label: str
    bbox: tuple[float, float, float, float] | None
    font_size: float | None = None
    font_weight: float | None = None
    font_bold: bool | None = None
    section_id: int | None = None
    content: str | None = None
    canonical_ocr_content: str | None = None
    raw_ocr_content: str | None = None
    native_text_candidate: str | None = None
    native_text_rejection_reason: str | None = None
    bbox_height: float | None = None
    bbox_width: float | None = None
    char_density: float | None = None
    estimated_line_height: float | None = None
    # Where the region's text came from: "text_layer" (the PDF's own text,
    # including a scan's hidden OCR layer kept for an OCR failure) or "ocr".
    # None for a region without text. A region merged from a text-layer half
    # and an OCR half is "ocr".
    source: Literal["text_layer", "ocr"] | None = None
    # The backend of the reading a scan-consensus escalation kept instead of
    # the primary OCR's; None when the primary reading stands.
    ocr_backend: str | None = None
    # How the text-layer OCR backend read the region: "text", "table_rebuilt",
    # "table_tsr", "formula_plain", "formula_latex" or "unread"; None on every other route.
    read_as: TextLayerKind | None = None
    # A text-layer region whose box cuts a printed line (its text may end
    # mid-token); see bibr.ocr.native_text._box_cuts_a_line.
    native_text_edge_cut: bool = False
    # A region with one e-mail address and an envelope drawn at its left edge; see
    # bibr.ocr.envelope_icons.
    envelope: bool = False


@dataclass
class PaperURLLink:
    url: str
    section_id: int  # originating section
    # Originating paragraph and sentence; None for a link printed in a table
    # cell, which is in no sentence (``table_id`` names its table).
    paragraph_id: int | None = None
    text_id: int | None = None
    link_text: str | None = None  # text of the hyperlink (None for plain-text URLs)
    # True when the paper prints no full URL here: bibr completed a URL printed
    # without its scheme, or a bare DOI. Such a link is left out of a reference
    # list (see bibr.export.json_export._links_outside_reference_entries).
    completed: bool = False
    # ``PaperTable.table_id`` of the table whose cell prints the link (see
    # bibr.structure.table_links); None for a link in a sentence.
    table_id: int | None = None
    # Provenance when the link lies outside ``text[]`` and ``table[]`` (e.g.
    # ``"furniture"`` for a running page header or footer); None otherwise.
    where: str | None = None
    # Position in the source sentence, checked again against the final text
    # on export. Identical labels can point to different resources.
    start: int | None = None
    end: int | None = None


@dataclass
class PaperTablePart:
    """One physical table region retained inside a logical table."""

    page_number: int | None
    bbox: tuple[float, float, float, float] | None
    tbl_html: str | None
    df: pd.DataFrame
    provenance: list[Provenance] = field(default_factory=list)
    # True when some values may well stand in the wrong row or column.
    doubtful: bool = False

    @property
    def contents(self) -> list[list[str]]:
        from bibr.ocr.table_headers import flatten_dataframe_columns

        # A header-only frame (columns, no rows) still exports its header row.
        if len(self.df.columns) == 0:
            return []
        return [flatten_dataframe_columns(self.df.columns)] + [
            [str(value) for value in row] for row in self.df.values.tolist()
        ]


@dataclass(eq=False)
class PaperTable:
    table_id: int
    df: pd.DataFrame
    tbl_html: str
    section_id: int
    caption: str | None = None
    page_number: int | None = None  # source page (1-based, PDF only)
    provenance: list[Provenance] = field(default_factory=list)
    # Body section where the table was originally declared (preserved before
    # ``create_content_sections`` reassigns ``section_id`` to the table's own
    # synthetic section). Exported as the table's ``section_id``.
    _body_section_id: int | None = field(default=None)
    # True when the float was met inside a <p>: its caption used to merge into
    # the paragraph sentence, so the caption sentence keeps the URL regex pass.
    _in_paragraph: bool = field(default=False)
    # Number of printed header rows (``<thead>`` rows) flattened into contents[0].
    header_rows: int | None = field(default=None, kw_only=True)
    # Additional leading <th> rows in a JATS frame without a <thead>.
    _header_rows_in_data: int = field(default=0, kw_only=True, repr=False)
    parts: list[PaperTablePart] = field(default_factory=list)
    # Printed label without the word ("3", "3.1", "S2", "IV"), from the
    # caption (``bibr.structure.float_labels``); in-text mentions resolve by it.
    label: str | None = None

    @property
    def doubtful(self) -> bool:
        """Whether some values of any part may well stand in the wrong row or column."""
        return any(part.doubtful for part in self.parts)

    @property
    def contents(self) -> list[list[str]]:
        """Convert DataFrame to ``[headers_row, *data_rows]`` with all values stringified.

        Multi-level (``MultiIndex``) column headers are flattened into
        ``"Parent / Child"`` strings instead of Python tuple literals. A
        header-only frame (columns, no rows) yields just ``[headers_row]``;
        only a column-less frame yields ``[]``.
        """
        from bibr.ocr.table_headers import flatten_dataframe_columns, flatten_header_levels

        if len(self.df.columns) == 0:
            return []
        headers = flatten_dataframe_columns(self.df.columns)
        data = [[str(v) for v in row] for row in self.df.values.tolist()]
        if extra := self._header_rows_in_data:
            headers = flatten_header_levels([headers, *data[:extra]])
            data = data[extra:]
        return [headers] + data


@dataclass
class PaperFigurePart:
    """One physical figure/chart region retained inside a logical figure."""

    page_number: int | None
    bbox: tuple[float, float, float, float] | None
    image_b64: str | None
    provenance: list[Provenance] = field(default_factory=list)


@dataclass
class PaperFigure:
    figure_id: int
    section_id: int  # section where figure appears
    image_b64: str | None  # base64-encoded JPEG of the cropped figure region
    caption: str | None  # alt text / caption
    page_number: int | None = None  # source page (1-based, PDF only)
    provenance: list[Provenance] = field(default_factory=list)
    # Body section where the figure was originally declared (preserved before
    # ``create_content_sections`` reassigns ``section_id`` to the figure's own
    # synthetic section). Exported as the figure's ``section_id``.
    _body_section_id: int | None = field(default=None)
    # True when the float was met inside a <p> (see PaperTable._in_paragraph).
    _in_paragraph: bool = field(default=False)
    parts: list[PaperFigurePart] = field(default_factory=list)
    # Printed label without the word ("3", "3.1", "S2", "A1"), from the
    # caption (``bibr.structure.float_labels``) or, for a PDF figure without
    # one, from the page next to it; in-text mentions resolve by it.
    label: str | None = None


@dataclass
class PaperXref:
    """Cross-reference linking a sentence to a referenced item."""

    # ID of the referenced item: bib_id, table_id, figure_id, or the text_id of
    # the footnote's sentence (the export turns it into a footnote_id); 0 for a
    # citation or float reference without an unambiguous target. For
    # equation, section and supplementary references it is the number they
    # print (0 when none), which the export does not publish.
    xref_id: int
    xref_type: str  # "bib", "table", "figure", "foot", "supplementary", "equation", "section"
    contents: str  # The reference text as it appears (e.g., "[1]", "Table 2", "Figure 3")
    text_id: int  # The sentence containing this reference
    # How the xref was linked: for bib xrefs the detection tier ("numeric",
    # "paren-numeric", "flattened-superscript", "author-year", "llm"), for
    # table/figure xrefs "label" or "position" (``detect_xrefs``); None for
    # other types and until the citation linker records it. Exported as
    # ``extraction.diagnostics.xref_tier``.
    tier: str | None = None
    # Character span of the reference in the sentence text, when the detector
    # matched it there; the exporter verifies it (and locates ``contents``
    # itself when absent) before emitting ``xref[].start``/``end``.
    start: int | None = None
    end: int | None = None
    # An explicit structural target from native markup. Section/supplement ID
    # or formula sentence text_id, 0 for an unresolved ID, None for no ID.
    # Kept separate from the printed xref_id so a bad ID cannot turn into
    # a plausible-looking link by number.
    native_target_id: int | None = None
    # One member of a printed equation list. The full span is shared, and
    # the integer xref_id alone cannot distinguish (2), (2a) and (2.1).
    equation_label: str | None = None


@dataclass(frozen=True)
class CitationCandidate:
    """Evidence-bearing inline-citation span considered by the linker."""

    text_id: int
    start: int
    end: int
    raw: str
    style: str
    bib_ids: tuple[int, ...]
    evidence: tuple[str, ...]
    confidence: float
    accepted: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class CitationLinkingReceipt:
    """Internal diagnostic record for one paper's citation-linking pass."""

    style_scores: dict[str, float]
    candidates: tuple[CitationCandidate, ...]
    resolved_candidate_fraction: float | None
    unique_linked_bib_fraction: float | None


@dataclass(frozen=True)
class ReferenceSegmentationAttempt:
    """One evidence-bearing tier considered during reference segmentation."""

    strategy: str
    spans: tuple[tuple[int, int], ...]
    credible_starts: int | None
    selected: bool
    reason_flags: tuple[str, ...]


@dataclass(frozen=True)
class ReferenceYieldReceipt:
    """Internal diagnostic record for reference segmentation and parse yield."""

    credible_source_starts: int | None
    attempts: tuple[ReferenceSegmentationAttempt, ...]
    selected_spans: tuple[tuple[int, int], ...]
    source_character_coverage: float | None
    parsed_count: int
    valid_count: int
    duplicate_rate: float
    reason_flags: tuple[str, ...]


@dataclass
class PaperEquation:
    """A decomposed equation component extracted from a sentence."""

    text_id: int  # sentence containing this expression
    grp_id: int  # globally unique group ID (1-based)
    lhs: str  # left-hand side statistic name (e.g., "t", "p", "α")
    comp: str  # comparison operator ("=", "<", ">", "≤", "≥", "≈")
    rhs: str  # right-hand side (e.g., "3.42", ".003", "[2.0, 4.7]")
    df: str = ""  # degrees of freedom from the LHS parenthetical (e.g., "28" for t(28))
    # Read from the sentence once its text-layer glitches were put right
    # ("t(59) = 0.66" for the printed "t(59) 5 0.66"), so that its printed form is
    # found there: see ``repair_statistic_glitches``
    repaired: bool = False


@dataclass
class PaperSupplement:
    """One supplementary file declared by the input (e.g. JATS supplementary-material)."""

    supplement_id: int
    label: str | None = None
    text_id: int | None = None
    caption: str | None = None
    doi: str | None = None
    url: str | None = None
    file_name: str | None = None
    media_type: str | None = None


@dataclass
class PaperSubject:
    """One classified subject term declared by the input."""

    subject_id: int
    scheme: str
    term: str
    code: str | None = None


@dataclass
class PaperContributor:
    """One credited non-author contributor (editor, reviewer, etc.)."""

    contributor_id: int
    given: str | None = None
    family: str | None = None
    literal: str | None = None
    orcid: str | None = None
    role: list[str] = field(default_factory=list)
    affiliation: str | None = None


@dataclass
class PaperReview:
    """One published peer-review document (decision letter, referee report, response)."""

    review_id: int
    review_type: str
    title: str | None = None
    round: int | None = None
    date: str | None = None
    doi: str | None = None
    url: str | None = None
    contributor_ids: list[int] = field(default_factory=list)


@dataclass
class PaperReviewText:
    """One paragraph of a published peer-review document (kept out of text[])."""

    review_text_id: int
    review_id: int
    paragraph_id: int
    text: str


@dataclass
class PaperContents:
    sentences: list[PaperSentence]
    sections: list[PaperSection]
    tables: list[PaperTable]
    links: list[PaperURLLink]
    sections_text: dict[int, str]
    figures: list[PaperFigure] = field(default_factory=list)
    xrefs: list[PaperXref] = field(default_factory=list)
    citation_receipt: CitationLinkingReceipt | None = None
    equations: list[PaperEquation] = field(default_factory=list)
    detected_title: str | None = None
    # The title and the abstract as styled sources (bibr.utils.inline_markup),
    # when the parser read them with their inline formatting; None otherwise.
    # The export carries their styles onto metadata.title / metadata.abstract.
    title_styled: str | None = None
    abstract_styled: str | None = None
    detected_headers: list[str] = field(default_factory=list)
    detected_footers: list[str] = field(default_factory=list)
    layout_hints: list[tuple[str, int]] = field(default_factory=list)
    region_summaries: list[RegionSummary] = field(default_factory=list)
    # Page size in PDF points (as displayed) by 1-based page number; empty for
    # inputs without pages. The frame of the exported bounding boxes.
    page_sizes: dict[int, tuple[float, float]] = field(default_factory=dict)
    # Immutable record-boundary IR built after section classification and
    # before implicit-section normalization mutates the section structure.
    # Internal-only; metadata consumers opt into it incrementally.
    front_matter_resolution: FrontMatterResolution | None = None
    # Per-region role scores from the optional front-role classifier
    # (bibr/extract/front_role.py), keyed by (page_number, region index) —
    # the same key RegionSummary carries. None when the model is disabled or
    # the input had no OCR regions (native DOCX/JATS/HTML). Internal-only.
    front_role_predictions: FrontRolePredictions | None = None
    # The front-matter tagger's answer (bibr/front_tagger/), assembled into the
    # title/keywords and authors LLM responses. None unless
    # ML_FRONT_TAGGER_MODE is on and the input had OCR regions, or was a Word
    # file in a standard run, and also when the tagger was asked and failed.
    # Internal-only.
    front_tagger_result: TaggedFrontMatter | None = None
    front_tagger_asked: bool = False
    # Warnings recorded during content-level extraction (e.g. reference
    # segmentation falling back to CRF); surfaced onto
    # ``Paper.processing_warnings`` in post_parse.
    processing_warnings: list[ProcessingWarning] = field(default_factory=list)
    # What a standard run left to XL for want of an LLM, by name and count:
    # ``citations`` (author-year citations no regex tier linked), ``equations``
    # (sentences the regex pass kept alone) and ``integrity`` (1 when the
    # structured funders, author roles and affiliation parts were not parsed).
    # Empty in a full run. Internal-only.
    llm_skipped: dict[str, int] = field(default_factory=dict)
    # Per-line reference-section geometry (serialized LineRecords) captured in
    # the OCR-stage native-text pass; consumed by the geom segmenter in extract.
    # None for DOCX / non-native / no-text-layer input (→ LLM cascade).
    ref_line_geometry: list[dict] | None = None
    # Every page's text-layer lines (``bbox`` in the 0..1000 layout frame,
    # ``page`` the 1-based layout page) and URI link annotations, captured
    # with the geometry above. The reference line stream keeps the lines
    # inside the located reference section's layout regions and maps DOI links
    # onto them. None when not captured (no text layer, non-geom strategy).
    ref_page_lines: list[dict] | None = None
    pdf_uri_links: list[dict] | None = None
    # Corroboration for the spelling of given names on a printed byline.
    pdf_creator_names: tuple[str, ...] = field(default=(), repr=False, kw_only=True)
    # Front-matter metadata parsed natively from a structured input format
    # (JATS XML); when set, post-parse uses it as the PaperMetadata base and
    # skips the core LLM extraction. None for PDF/DOCX (→ LLM extraction).
    preparsed_metadata: PaperMetadata | None = None
    # References parsed directly from structured element-citations (JATS); when
    # set, post-parse assigns them to metadata.references and skips the
    # ReferenceExtractor entirely. None otherwise.
    native_references: list[PaperReference] | None = None
    # Pre-segmented reference strings from unstructured mixed-citations (JATS):
    # each entry is one full reference. Consumed by the ``native`` segmentation
    # branch so LLM/geom segmentation is skipped, then parsed as configured.
    native_ref_strings: list[str] | None = None
    # True when every ``native_ref_strings`` entry is exactly one reference by
    # construction (one JATS <ref> each), so reference extraction keeps them
    # verbatim: no junk filter, no merge split. HTML leaves it False because
    # its walker also collects non-reference lists and text blocks under a
    # references heading (navigation, "Download BibTeX"), which the filter
    # still has to drop.
    native_ref_strings_authoritative: bool = False
    # Per-position (1-based source position) structured references from a hybrid JATS
    # ref-list where some <ref>s carry structured citation tags and others are
    # plain text. ReferenceExtractor parses only the unstructured positions and
    # merges them back with these pre-parsed entries in source order. The
    # linker translates the original positions into dense bib_ids.
    native_partial_references: dict[int, PaperReference] | None = None
    # Inline bibliography xrefs parsed directly from native markup (JATS <xref
    # ref-type="bibr" rid="...">). Kept apart from ``xrefs`` until citation
    # linking runs so ``--refs off`` and ``no_llm`` never emit dangling bib
    # links, and so ``detect_bib_xrefs`` can seed from them and fill in any
    # untagged citations without duplicating or contradicting native links.
    native_bib_xrefs: list[PaperXref] = field(default_factory=list)
    # Internal diagnostics appended at the tail to preserve positional callers.
    reference_yield_receipt: ReferenceYieldReceipt | None = None
    reference_review_receipt: dict | None = field(default=None, kw_only=True)
    reference_boundary_reason_flags: list[str] = field(default_factory=list)
    structure_validation_issues: list[ValidationIssue] = field(default_factory=list)
    # The internal document layer (``bibr.document``) when
    # ``pipeline.document_layer`` is on; its glyph columns are freed after
    # PostParse (``DocumentLayer.columns_freed``). Keyword-only so positional
    # callers and the receipt staying last are unaffected; never exported.
    document: DocumentLayer | None = field(default=None, compare=False, repr=False, kw_only=True)
    # Transient, never serialized: True strictly for JATS/BITS XML inputs so
    # XML-authoritative section/hierarchy rules never affect HTML, ePub, DOCX, or PDF.
    native_xml_authoritative: bool = field(default=False, repr=False, kw_only=True)
    # The running heads that print the paper's volume and pages
    # (``bibr.extract.page_head_citation``), used by the identity stage for
    # what the labelled citation line does not give.
    page_heads: tuple[PageHead, ...] = field(default=(), kw_only=True)
    # The paper's own citation line on its first page and its parse
    # (``bibr.extract.self_citation``), read in post-parse; the identity stage
    # compares it with the extraction and records what it filled in the
    # receipt, exported as ``extraction.diagnostics.self_citation``.
    printed_citation: PrintedCitation | None = field(default=None, kw_only=True)
    printed_citation_receipt: dict | None = field(default=None, kw_only=True)
    # The licence that the paper prints for itself on any of its pages
    # (``bibr.extract.printed_licence``), used when the front matter gave none.
    printed_licence: str | None = field(default=None, kw_only=True)
    # Schema 12.6 publisher-XML tables (populated by native XML parsers when declared).
    # Keyword-only before caption_assignment_receipt so positional callers and
    # the trailing receipt contract stay intact.
    supplements: list[PaperSupplement] = field(default_factory=list, kw_only=True)
    subjects: list[PaperSubject] = field(default_factory=list, kw_only=True)
    contributors: list[PaperContributor] = field(default_factory=list, kw_only=True)
    reviews: list[PaperReview] = field(default_factory=list, kw_only=True)
    review_texts: list[PaperReviewText] = field(default_factory=list, kw_only=True)
    caption_assignment_receipt: CaptionAssignmentReceipt | None = None

    def invalidate_text_caches(self) -> None:
        """Drop cached DataFrames whose contents derive from sentence text or links.

        Call after any in-place mutation of ``self.sentences``, ``self.links``,
        or ``self.equations`` so subsequent ``*_df`` reads rebuild from current
        state.
        """
        self.__dict__.pop("sentences_df", None)
        self.__dict__.pop("text_df", None)
        self.__dict__.pop("links_df", None)
        self.__dict__.pop("equations_df", None)

    def finalize_text(self) -> None:
        """Run late-phase text cleaning on all sentences.

        Strips inline math delimiters (``$...$``) and flattens LaTeX
        commands (``^{}``, ``\\alpha``, etc.) that were intentionally
        preserved during parsing so that citation linking, equation
        extraction, and xref detection could operate on the raw patterns.
        Outside ``$...$`` spans only sentences with OCR text are cleaned
        (``PaperSentence.from_ocr``; see ``clean_text_content_late``).

        Display-formula sentences are skipped — their LaTeX content is
        the actual data and should not be cleaned.

        Must be called **after** all extraction stages (which access
        ``sentences_df``).  Sentence-derived caches are invalidated so
        ``text_df`` and ``sentences_df`` reflect the cleaned text on next
        access.
        """
        for sent in self.sentences:
            if not sent.is_display_formula:
                sent.text = clean_text_content_late(
                    sent.text, from_ocr=sent.from_ocr, inline_math=sent.inline_math
                )
        self.invalidate_text_caches()

    @cached_property
    def links_df(self) -> pd.DataFrame:
        """Populate a flattened DataFrame with all URL links."""
        import pandas as pd

        rows = []
        for link in self.links:
            rows.append(
                {
                    "url": link.url,
                    "link_text": link.link_text,
                    "text_id": link.text_id,
                }
            )
        return pd.DataFrame(rows, columns=["url", "link_text", "text_id"])

    @cached_property
    def text_df(self) -> pd.DataFrame:
        """Export view — all sections including bibliography."""
        import pandas as pd

        rows = []
        for sent in self.sentences:
            text = "[equation]" if sent.is_display_formula else sent.text
            rows.append(
                {
                    "text_id": sent.text_id,
                    "section_id": sent.section_id,
                    "paragraph_id": sent.paragraph_id,
                    "text": text,
                    "page_number": sent.page_number,
                }
            )
        return pd.DataFrame(
            rows, columns=["text_id", "section_id", "paragraph_id", "text", "page_number"]
        )

    @cached_property
    def equations_df(self) -> pd.DataFrame:
        """DataFrame of decomposed equations extracted from sentences."""
        import pandas as pd

        rows = []
        for eq in self.equations:
            rows.append(
                {
                    "text_id": eq.text_id,
                    "grp_id": eq.grp_id,
                    "lhs": eq.lhs,
                    "df": eq.df,
                    "comp": eq.comp,
                    "rhs": eq.rhs,
                }
            )
        return pd.DataFrame(rows, columns=["text_id", "grp_id", "lhs", "df", "comp", "rhs"])

    @cached_property
    def sentences_df(self) -> pd.DataFrame:
        """Internal view — includes ALL sections (needed by extractor for reference parsing).

        The extractor uses sentences_df with section_name lookups. This builds
        a denormalized view with section headers for that purpose.
        """
        import pandas as pd

        section_map = {s.section_id: s for s in self.sections}
        rows = []
        for sent in self.sentences:
            sec = section_map.get(sent.section_id)
            rows.append(
                {
                    "text_id": sent.text_id,
                    "section_id": sent.section_id,
                    "paragraph_id": sent.paragraph_id,
                    "text": sent.text,
                    "section_name": sec.header if sec and sec.level > 0 else None,
                    "section_type": (
                        sec.section_type if sec is not None else CanonicalSection.UNKNOWN
                    ),
                    "page_number": sent.page_number,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "text_id",
                "section_id",
                "paragraph_id",
                "text",
                "section_name",
                "section_type",
                "page_number",
            ],
        )

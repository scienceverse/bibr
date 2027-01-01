"""PostParseStage — concurrent extractor invocation across files."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import Callable, Collection
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from bibr.clients.skipped import SkippedLlmClient, is_skipped, note_skipped
from bibr.exceptions import LlmCallError, ModelOverrideError, ProcessingError
from bibr.field_states import FieldScope
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.current_paper import note_paper
from bibr.utils.semaphore import clamped_semaphore
from bibr.utils.text import NAME_CHAR_CLS

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.extract.front_matter import FrontMatterResolution
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import CitationLinkingReceipt, PaperContents, PaperSection
    from bibr.pipeline.classifier_resources import ClassifierResources
    from bibr.pipeline.context import PipelineContext
    from bibr.pipeline.enrich_prefetch import EnrichmentPrefetchHandle, RorPrefetchHandle
    from bibr.pipeline.identity import ExpectedIdentity
    from bibr.pipeline.state import FileState
    from bibr.structure.paper_classifier_common import PaperClassifierOptions
    from bibr.validation import ValidationIssue

logger = logging.getLogger(__name__)

# In-text author-year citation marker: a capitalised surname, optional
# co-authors / "et al.", then a 4-digit year. Used only to size the body's
# distinct citation count for the reference-undercount safety net (residual #3);
# numeric "[1]" citation styles yield zero here and are sized from the citation
# linker's receipt instead (``_count_numbered_citations``).
_INTEXT_CITE_RE = re.compile(
    r"([A-Z]" + NAME_CHAR_CLS + r"+)"
    r"(?:[,\s]+(?:et\s+al\.?|&|and|[A-Z]" + NAME_CHAR_CLS + r"+))*"
    r"[,\s]*\(?\s*((?:1[6-9]|20)\d{2})[a-z]?\)?"
)

# Only judge when the body cites enough distinct works, and only warn on a
# gross deficit — conservative so a dropped lead reference (off-by-one, which
# leaves no output trace) never trips it and short papers are never flagged.
_MIN_BODY_CITES_FOR_WARNING = 15
_REF_DEFICIT_RATIO = 0.5

# A numbered bibliography is cited almost densely from 1 upward. Cited numbers
# only count up to the highest n that has at least this share of 1..n cited, so
# stray bracketed integers far above the list (values, intervals) cannot
# inflate the count.
_NUMBERED_CITE_MIN_DENSITY = 0.5

# Section-type tiers that read the heading itself; their type is kept when
# the heading's context says otherwise.
_HEADING_TYPE_SOURCES = frozenset({"exact_alias", "substring_alias", "title"})
# Subheadings a structured abstract prints as rows of their own.
_STRUCTURED_ABSTRACT_LABEL_RE = re.compile(
    r"^(?:background(?: and (?:aims?|objectives?|purpose))?|context|objectives?"
    r"|aims?(?: and objectives)?|purpose|methods?|methodology|materials and methods|design"
    r"|study design|setting|participants|patients|population studied|interventions?"
    r"|(?:main )?outcome measures?|measurements|results?|findings|conclusions?"
    r"|conclusions? and relevance|interpretation|limitations|significance|implications"
    # The same labels in the languages whose part names the alias table
    # holds: "Métodos", "Material und Methoden" or "Conclusão" in a
    # structured abstract is the abstract's, not the body's part.
    r"|hintergrund(?: und (?:fragestellung|zielsetzung))?|fragestellung|ziel(?:e|setzung)?"
    r"|objetivos?|contexto|antecedentes|objectifs?|contexte|obiettiv[oi]|цель(?: исследования)?"
    r"|мета|cel(?: pracy| badania)?|amaç|tujuan|latar belakang|目的|背景"
    r"|m[ée]todos?|methoden?|methodik|méthodes?|metod[io]|metodolog[íi]a|metody|metode"
    r"|material(?:es|e)? (?:und|e|y) (?:methoden?|métodos?)|materiais e métodos"
    r"|matériels? et méthodes?|materiali e metodi|materiał(?:y)? i metody|bahan dan metode"
    r"|методы|материал(?:ы)? и методы|методи|матеріали (?:та|і) методи"
    r"|yöntem(?:ler)?|gereç ve yöntem(?:ler)?|方法|材料与方法|资料与方法"
    r"|resultados|résultats|ergebnisse|risultati|результаты|результати|wyniki|bulgular|hasil|结果"
    r"|conclus(?:ão|ões|ión|iones|ione|ioni)|schlussfolgerung(?:en)?|fazit|выводы|заключение"
    r"|висновки|wnioski|sonuç|kesimpulan|simpulan|结论)$",
    re.IGNORECASE,
)
_ABSTRACT_LABEL_MAX_SENTENCES = 8
_ABSTRACT_CLOSE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+\S|(?:introduction|introducción|introdução|introduzione|einleitung"
    r"|einführung|inleiding|введение|вступ|wstęp|wprowadzenie|pendahuluan|giriş|引言)$)",
    re.IGNORECASE,
)
# Paper types whose body is argument, not an IMRaD report. Case studies are
# left out: they print their methods and results like a research paper.
_NON_IMRAD_PAPER_TYPES = frozenset({"review", "commentary"})
# A heading that names its own part ("Treatment Methods", "Historical
# Background") keeps its type in a review body, and so do its subsections.
_GUESSED_SOURCES = frozenset({"model", "llm", "alias_prior"})
_ALIAS_SOURCES = _HEADING_TYPE_SOURCES - {"title"}
_SYSTEMATIC_REVIEW_RE = re.compile(
    r"\b(?:systematic(?:\s+literature)?\s+review|scoping\s+review|umbrella\s+review"
    r"|meta-?\s?analys[ie]s|meta-?\s?analytic)",
    re.IGNORECASE,
)
# The printed title heading may carry the subtitle's first line or the byline,
# so a heading counts as the paper's title when one text starts the other. A
# body heading that only opens the title ("Geographical accessibility") is
# too short a share of it to count, and neither text may be under 20
# characters unless the two are the same ("On Bullshit").
_TITLE_MATCH_MIN_CHARS = 20
_TITLE_MATCH_MIN_SHARE = 0.5


def _title_key(text: str | None) -> str:
    return re.sub(r"[\W_]+", " ", (text or "").casefold()).strip()


def _title_match_share(header: str, paper_title: str | None) -> float:
    """How much of the paper title the heading prints from the start: 1.0 for
    the whole title (alone or with a byline after it), the covered share (at
    least half) for a heading that holds only its first lines, else 0.0."""
    heading, title = _title_key(header), _title_key(paper_title)
    if not heading or not title:
        return 0.0
    if heading == title:
        return 1.0
    if min(len(heading), len(title)) < _TITLE_MATCH_MIN_CHARS:
        return 0.0
    if heading.startswith(title):
        return 1.0
    if title.startswith(heading) and len(heading) >= _TITLE_MATCH_MIN_SHARE * len(title):
        return len(heading) / len(title)
    return 0.0


# Words that name a part, in the languages whose part names the alias table
# holds: "Treatment Methods", "Методы лечения", "Main findings".
_PART_WORD_RES = {
    "intro": re.compile(
        r"introdu|background|antecedentes|einleitung|einführung|hintergrund|inleiding|введени"
        r"|вступ|wstęp|wprowadzeni|úvod|pendahuluan|latar belakang|giriş|引言|前言|はじめに|緒言"
        r"|서론|مقدمة"
        # The framework and the state of research an essay builds on.
        r"|theoretical (?:framework|background|foundations?)|conceptual framework|literature review"
        r"|review of (?:the )?literature"
        r"|state of the art|related work|marco teórico|referencial teórico|fundamentação teórica"
        r"|revis[ãi][oó]n? d[aeo] (?:la )?literatura|tinjauan pustaka|kajian pustaka"
        r"|обзор литературы|stand der forschung",
        re.IGNORECASE,
    ),
    "method": re.compile(r"m[eé]th?od|метод|yöntem|方法|방법", re.IGNORECASE),
    "results": re.compile(
        r"r[eé]sult|risultat|finding|hallazgo|achado|ergebnis|wynik|výsled|результат|bulgu"
        r"|\bhasil\b|结果|結果|결과|النتائج",
        re.IGNORECASE,
    ),
}
# Methods subsections that are a heading of their own ("Data", "Subjects",
# "Study area"): a methods guess on one is a report's methods, whatever the
# paper type says. Matched against the whole normalised heading.
_METHODS_PART_HEADING_RE = re.compile(
    r"data(?:sets?| sets?| and (?:samples?|variables|measures|sources?))?|samples?|sampling"
    r"|subjects|patients|respondents|procedures?|materials?|measures|measurements?"
    r"|apparatus|stimuli|instruments?|setting|study (?:area|site|setting|population|sample)"
    r"|(?:experimental|research|study) (?:design|set-?up|procedures?)"
    r"|data (?:collection|analysis|sources?)|statistical analys[ie]s"
    r"|empirical (?:strategy|approach|specification)|(?:identification|estimation) strategy"
    r"|econometric (?:model|approach|specification)"
    r"|amostra|muestra|sujetos|procedimientos?|probanden|stichprobe|выборка|участники"
)


# Headings have six levels.
_DEEPEST_LEVEL = 6


def _names_its_part(section: PaperSection) -> bool:
    """Whether a heading's own words name the part it is typed as: a part
    word ("Data and methods", "Результаты исследования") or, for methods, a
    methods subsection name ("Data", "Sample")."""
    from bibr.paper_contents import CanonicalSection
    from bibr.utils.text import normalize_text

    header = section.header or ""
    pattern = _PART_WORD_RES.get(section.section_type.value)
    if pattern is not None and pattern.search(header):
        return True
    return section.section_type == CanonicalSection.METHODS and bool(
        _METHODS_PART_HEADING_RE.fullmatch(normalize_text(header).strip(" :;-–—"))
    )


def _prints_a_study_part(section: PaperSection) -> bool:
    """Whether a section is a methods or results part the paper prints: typed
    from its heading's own words, or guessed on a heading that names the part.
    A guess on a topical heading ("Accountability") is not one."""
    from bibr.paper_contents import CanonicalSection

    if section.section_type not in (CanonicalSection.METHODS, CanonicalSection.RESULTS):
        return False
    if section.classification_source in _HEADING_TYPE_SOURCES:
        return True
    return section.classification_source in _GUESSED_SOURCES and _names_its_part(section)


def _references_from_notes(contents: PaperContents) -> bool:
    """Whether references were read from the citations in the paper's notes."""
    receipt = getattr(contents, "reference_yield_receipt", None)
    return receipt is not None and any(
        attempt.strategy == "footnotes" and attempt.selected for attempt in receipt.attempts
    )


def _inherit_child_section_types(
    sections: list[PaperSection], only_ids: set[int] | None = None
) -> None:
    """Give a subsection the IMRaD type of the part it is printed in.

    The classifier and the LLM type each heading alone, so "3.2 Structural
    characterization" under "3 Results" reads as methods. A child that is
    ENDNOTE or IMRaD-typed by the model, the LLM or a parent takes its
    parent's IMRaD type when the parent is confirmed: by numbering (3.2 -> 3),
    as a part-name heading ("Results"), or as a subsection that lies in such a
    part and has its type. An untyped child takes the type of any IMRaD-typed
    parent. Under an untyped parent (a "Study 1" scope or a
    topic heading) an untyped child takes the methods, results or discussion
    type of the sibling printed just before it, so "Virtual reality scenario"
    after "Participants" stays methods. Children typed from their own heading text (alias hits) keep
    their type, and a label that names no section ("Published: July 24, 2026") gets none. Runs in
    document order, so a grandchild sees its parent's inherited type. ``only_ids`` limits the
    children considered.
    """
    from bibr.paper_contents import (
        CanonicalSection,
        is_exact_front_matter_furniture,
        is_section_container_heading,
        is_section_furniture_heading,
    )
    from bibr.structure.section_classifier import may_be_ai_topic
    from bibr.structure.section_tree import (
        IMRAD_ANCHORS,
        is_part_heading,
        names_discussion_part,
        numbering_parent_ids,
    )
    from bibr.utils.text import normalize_text

    inheriting = IMRAD_ANCHORS | {CanonicalSection.UNKNOWN, CanonicalSection.ENDNOTE, None}
    # A results or discussion guess is not pulled back into the introduction
    # or the methods: "3.1 Effect of treatment" after "2.1 Data" (its "3
    # Results" heading lost) is not a method. Between results and discussion
    # the part decides ("Principal findings" under "Discussion").
    late_types = (CanonicalSection.RESULTS, CanonicalSection.DISCUSSION)
    early_types = (CanonicalSection.INTRODUCTION, CanonicalSection.METHODS)
    untyped_types = (CanonicalSection.UNKNOWN, None)
    by_id = {section.section_id: section for section in sections}
    numbered_parents = numbering_parent_ids(sections)

    def in_a_part(section: PaperSection) -> bool:
        above: PaperSection | None = section
        for _ in range(_DEEPEST_LEVEL):
            if above is None or above.level == 0 or above.section_type != section.section_type:
                return False
            if is_part_heading(above.header or ""):
                return True
            if above.parent_section_id is None:
                return False
            above = by_id.get(above.parent_section_id)
        return False

    last_child: dict[int, PaperSection] = {}
    for section in sections:
        previous = None
        if section.level > 0 and section.parent_section_id is not None:
            previous = last_child.get(section.parent_section_id)
            last_child[section.parent_section_id] = section
        if only_ids is not None and section.section_id not in only_ids:
            continue
        if section.level == 0 or section.section_type not in inheriting:
            continue
        if getattr(section, "native_type_authoritative", False):
            continue
        header = section.header or ""
        if (
            is_exact_front_matter_furniture(header)
            or is_section_furniture_heading(header)
            or is_section_container_heading(header)
        ):
            continue
        if section.section_type == CanonicalSection.ENDNOTE and may_be_ai_topic(section.header):
            holder = by_id.get(section.parent_section_id or 0)
            if holder is not None and holder.section_type in (
                CanonicalSection.METHODS,
                CanonicalSection.RESULTS,
            ):
                section.section_type = holder.section_type
                section.classification_score = 0.75
                section.classification_source = "parent_context"
            continue
        if section.classification_source in _HEADING_TYPE_SOURCES:
            continue
        untyped = section.section_type in untyped_types
        parent_id = numbered_parents.get(section.section_id)
        if parent_id is not None:
            parent = by_id.get(parent_id)
        else:
            if section.parent_section_id is None:
                continue
            parent = by_id.get(section.parent_section_id)
            if parent is None or not (untyped or in_a_part(parent)):
                continue
        source = parent
        if (
            untyped
            and parent is not None
            and parent.level > 0
            and parent.section_type in untyped_types
        ):
            # An "Overview" or "Opening remarks" heading in a later part reads
            # as introduction to the model; following it would spread one
            # wrong guess over the whole part.
            source = previous
            if source is not None and source.section_type == CanonicalSection.INTRODUCTION:
                source = None
        if (
            source is None
            or source.section_type not in IMRAD_ANCHORS
            or source.section_type == section.section_type
            or (section.section_type in late_types and source.section_type in early_types)
            # "Discussion of the results", printed as the last subsection of "Results".
            # A "Focus group discussion" is a topic.
            or (
                section.section_type == CanonicalSection.DISCUSSION
                and names_discussion_part(section.header or "")
                and (
                    is_part_heading(section.header or "")
                    or normalize_text(section.header or "").startswith("discussion")
                )
            )
        ):
            continue
        section.section_type = source.section_type
        section.classification_score = min(float(source.classification_score or 0.7), 0.75)
        section.classification_source = "parent_context"


def _structured_abstract_labels(
    contents: PaperContents,
) -> tuple[PaperSection, list[PaperSection]] | None:
    """The printed subheadings of a structured abstract, with their Abstract.

    Some layouts print "Background" / "Methods" / "Results" / "Conclusions"
    as rows of their own inside the abstract. They open sections the
    classifier types as body parts, so the front-matter collector, which
    reads only front-matter sections, cut the abstract at the first of them,
    and the hierarchy made them anchors for the body's Results and
    Discussion. A run of at least two distinct labels right after a printed
    Abstract heading, each over a short text, closed by a Keywords heading, a
    numbered heading or an Introduction on the same or the next page, belongs
    to the abstract; a label's text is counted on the page it starts on.
    Sections between the labels that are not labels (a sidebar) are skipped;
    an IMRaD-typed section that is not a label, or the references, ends the
    scan. Returns ``(abstract, labels)`` or ``None``.
    """
    from bibr.paper_contents import CanonicalSection

    sections = [s for s in contents.sections if s.level > 0 and not s.synthetic_kind]
    # Sentences per section and page: a label's text is counted on the page
    # it starts on, so sidebar statements (Funding, Data availability) that
    # the reading order files under the last label on the next page do not
    # make a short abstract part look like a body section.
    counts: dict[tuple[int, int | None], int] = {}
    for sentence in contents.sentences:
        slot = (sentence.section_id, sentence.page_number)
        counts[slot] = counts.get(slot, 0) + 1
    start = next(
        (
            i
            for i, s in enumerate(sections)
            if s.section_type == CanonicalSection.ABSTRACT
            and s.header.strip()
            and not s.header_is_synthetic
        ),
        None,
    )
    if start is None:
        return None
    abstract = sections[start]
    pages = [item.page_no for item in abstract.provenance if item.page_no is not None]
    abstract_page = min(pages) if pages else None
    labels = []
    seen: set[str] = set()
    closed = False
    for section in sections[start + 1 :]:
        header = " ".join(section.header.split()).strip(" :.")
        page = min((item.page_no for item in section.provenance if item.page_no), default=None)
        if abstract_page is not None and page is not None and page > abstract_page + 1:
            break
        if section.section_type == CanonicalSection.KEYWORDS or _ABSTRACT_CLOSE_RE.match(header):
            closed = True
            break
        if _STRUCTURED_ABSTRACT_LABEL_RE.fullmatch(header):
            key = header.casefold()
            if page is None:
                count = sum(n for (sid, _), n in counts.items() if sid == section.section_id)
            else:
                count = counts.get((section.section_id, page), 0) + counts.get(
                    (section.section_id, None), 0
                )
            if key in seen or count > _ABSTRACT_LABEL_MAX_SENTENCES:
                break
            seen.add(key)
            labels.append(section)
            continue
        if section.section_type in {
            CanonicalSection.INTRODUCTION,
            CanonicalSection.METHODS,
            CanonicalSection.RESULTS,
            CanonicalSection.DISCUSSION,
            CanonicalSection.REFERENCES,
        }:
            break
    if not closed or len(seen) < 2:
        return None
    return abstract, labels


def _gate_non_imrad_section_types(
    sections,
    paper_type: str | None,
    *,
    review_body: bool,
    title_abstract: str = "",
    paper_title: str | None = None,
    native_xml: bool = False,
) -> None:
    """Retype section guesses that only fit an IMRaD research paper.

    - A model or LLM ``title`` on any heading but the paper's title (a body
      heading in capitals, a cover label, an author name) becomes UNKNOWN and
      then takes its part's type, if any. The heading the title pass found
      when it matches the extracted paper title, else the title-typed heading
      that matches it best (the first on a tie, none after the first alias
      heading that follows a title-typed one), keeps it, also after a
      masthead or cover label; a running head before it, or the title
      repeated later, does not.
    - With ``review_body`` on, in a review or commentary that prints no
      methods or results part, the introduction, methods and results guesses
      after the first introduction become discussion: the body of such a
      paper is argument, not a report. The paper-type label is a guess, so a
      paper is left alone when it prints a methods or results part: a heading
      typed so from its own words ("Methods", "Participants", "Материалы и
      методы"), or a model, LLM or alias-prior guess on a heading that names
      the part ("Data and methods", "Main findings") or is a methods
      subsection name ("Data", "Sample"). A guess on a topical heading
      ("Accountability") does not count. A systematic, scoping or umbrella
      review or a meta-analysis (named in the title or abstract) is left
      alone too. The subsections of an introduction, and a heading that names
      its own part ("Historical Background"), keep their type; a methods or
      results guess among those subsections takes the introduction's type.
    """
    from bibr.paper_contents import CanonicalSection
    from bibr.structure.section_tree import numbering_parent_ids

    body = [section for section in sections if section.level > 0]
    # The heading the paper's title is printed in: the heading the title pass
    # found when it matches the extracted title (it is a cover label when it
    # does not), else the title-typed heading that matches it best (the first
    # on a tie). That search stops at the first heading typed from its own
    # words ("Abstract", "Methods") once a title-typed heading has been seen:
    # a repeat after it is a running head. The heading keeps its type. The
    # first heading is exempt (it may be the title itself) unless the title
    # heading is a title guess too, then a masthead before it is a cover label.
    has_title = any(section.classification_source == "title" for section in body)
    title_heading = next(
        (
            section
            for section in body
            if section.classification_source == "title"
            and _title_match_share(section.header, paper_title) > 0
        ),
        None,
    )
    if title_heading is None:
        best_share = 0.0
        seen_title = False
        for section in body:
            if seen_title and section.classification_source in _ALIAS_SOURCES:
                break
            if section.section_type != CanonicalSection.TITLE:
                continue
            seen_title = True
            share = _title_match_share(section.header, paper_title)
            if share > best_share:
                title_heading, best_share = section, share
    title_found = title_heading is not None
    retitled: set[int] = set()
    for index, section in enumerate(body):
        if getattr(section, "native_type_authoritative", False):
            continue
        if (
            section.section_type == CanonicalSection.TITLE
            and section.classification_source not in _HEADING_TYPE_SOURCES
            and (native_xml or has_title or index > 0 or title_found)
            and section is not title_heading
        ):
            section.section_type = CanonicalSection.UNKNOWN
            section.classification_score = 0.0
            retitled.add(section.section_id)
    if retitled:
        for section in body:
            # What they hold waited for their type.
            if section.parent_section_id in retitled:
                retitled.add(section.section_id)
        _inherit_child_section_types(sections, only_ids=retitled)

    if not review_body:
        return
    kind = re.sub(r"[\s-]+", "_", (paper_type or "").strip().lower())
    if kind not in _NON_IMRAD_PAPER_TYPES:
        return
    if any(_prints_a_study_part(section) for section in body):
        return
    if _SYSTEMATIC_REVIEW_RE.search(title_abstract or ""):
        return
    guessed = {CanonicalSection.INTRODUCTION, CanonicalSection.METHODS, CanonicalSection.RESULTS}
    first_intro = next(
        (s.section_id for s in body if s.section_type == CanonicalSection.INTRODUCTION), None
    )
    # An introduction that stays one holds the subsections numbered under it
    # ("4. Literature review" > "4.1") or guessed introduction on their own
    # ("Introduction" > "Scope of this review"). A heading that only follows
    # the Introduction in an unnumbered commentary got its type from that
    # parent, and is body. So is one below an introduction whose heading bibr
    # added.
    intro_roots = {
        s.section_id
        for s in body
        if s.section_type == CanonicalSection.INTRODUCTION
        and not s.header_is_synthetic
        and (s.section_id == first_intro or s.classification_source in _HEADING_TYPE_SOURCES)
    }
    numbered_parents = numbering_parent_ids(sections)
    kept: set[int] = set(intro_roots)
    for section in body:
        if section.parent_section_id in intro_roots:
            if (
                numbered_parents.get(section.section_id) == section.parent_section_id
                or section.classification_source in _GUESSED_SOURCES
            ):
                kept.add(section.section_id)
            continue
        if section.parent_section_id in kept or (
            section.section_id != first_intro
            and section.section_type in guessed
            and section.classification_source not in _HEADING_TYPE_SOURCES
            and _names_its_part(section)
        ):
            kept.add(section.section_id)
    by_id = {section.section_id: section for section in body}
    study_types = (CanonicalSection.METHODS, CanonicalSection.RESULTS)
    seen_intro = False
    for section in body:
        if section.section_type == CanonicalSection.INTRODUCTION and not seen_intro:
            seen_intro = True
            continue
        if (
            not seen_intro
            or section.section_type not in guessed
            or section.classification_source in _HEADING_TYPE_SOURCES
            or getattr(section, "native_type_authoritative", False)
        ):
            continue
        if section.section_id not in kept:
            section.section_type = CanonicalSection.DISCUSSION
            section.classification_source = "positional"
            continue
        # A kept subsection of an introduction is part of it: a methods or
        # results guess there ("1.2 The data problem") is the classifier
        # reading one heading alone. The parent was settled first.
        parent = by_id.get(section.parent_section_id)
        if (
            section.section_type in study_types
            and parent is not None
            and parent.section_type == CanonicalSection.INTRODUCTION
        ):
            section.section_type = CanonicalSection.INTRODUCTION
            section.classification_score = min(float(parent.classification_score or 0.7), 0.75)
            section.classification_source = "parent_context"


def _count_distinct_intext_citations(text: str) -> int:
    """Count distinct (surname, year) author-year citations in *text*."""
    if not text:
        return 0
    return len({(m.group(1).lower(), m.group(2)) for m in _INTEXT_CITE_RE.finditer(text)})


def _count_numbered_citations(numbers: set[int]) -> int:
    """Count the distinct cited reference numbers inside the dense run from 1.

    With the numbers sorted, the i-th smallest one ``n`` has exactly ``i``
    cited numbers at or below it; the run extends to the largest ``n`` where
    that is at least ``_NUMBERED_CITE_MIN_DENSITY`` of ``1..n``.
    """
    count = 0
    for i, number in enumerate(sorted(numbers), start=1):
        if i >= _NUMBERED_CITE_MIN_DENSITY * number:
            count = i
    return count


def _low_reference_count_warning(
    body_text: str, n_refs: int, *, cited_numbers: set[int] | None = None
) -> ProcessingWarning | None:
    """Return a warning when extracted references are grossly fewer than the
    body's distinct in-text citations (likely OCR reference-region omission),
    else None. General gross-drop net — not a single-dropped-reference detector.

    Author-year citations are counted from *body_text*; numeric ones from
    *cited_numbers*, the printed reference numbers the body's markers cite
    (``citation_linker.cited_reference_numbers``). The larger count decides.
    """
    n_author_year = _count_distinct_intext_citations(body_text)
    n_numbered = _count_numbered_citations(cited_numbers or set())
    n_cited = max(n_author_year, n_numbered)
    if n_cited >= _MIN_BODY_CITES_FOR_WARNING and n_refs < _REF_DEFICIT_RATIO * n_cited:
        by_number = " by number" if n_numbered > n_author_year else ""
        cites = f"The text cites {n_cited} different works{by_number}, but "
        if n_refs:
            verb = "reference was" if n_refs == 1 else "references were"
            found = f"only {n_refs} {verb} read. Compare the reference list with the paper."
        else:
            # Half of a scan, or the first pages of a paper, has no list to read.
            found = "no reference list was found. Check that the file is complete."
        return ProcessingWarning(WarningCode.REF_UNDER_EXTRACTION_SUSPECTED, cites + found)
    return None


def _attach_text_quality(
    paper: Paper, contents: PaperContents, settings: GlobalSettings | None = None
) -> None:
    """Compute and attach the report-only parse-quality score (never alters
    extracted data).

    Text units are the layout regions preserved on ``contents.region_summaries``
    — they carry the per-region label (mapped via ``PDFParser.LABEL_TREATMENT``)
    and source page the donor's per-cell rating needs. ``RegionSummary.content``
    is the parser's 200-char region preview, which is ample for the pervasive
    garbage patterns rated (mojibake, token loops, symbol soup, spaced letters).
    Empty scoreable regions are kept (not filtered here): the scorer treats an
    empty prose region as an OCR-coverage failure (0.0), so a page whose text
    regions came back blank is reflected in the score. DOCX-native input
    populates no region summaries, so its score stays ``None`` (there is no OCR
    garbage to rate). Sets ``paper.text_quality`` and, below
    ``Settings.pipeline.text_quality_warn_threshold``, appends a
    ``LOW_TEXT_QUALITY`` processing warning.
    """
    from bibr.config import snapshot_settings
    from bibr.structure.text_quality import paper_text_quality

    effective = settings if settings is not None else snapshot_settings()

    # Empty regions are intentionally NOT filtered out here: an empty scoreable
    # region (content/heading/footnote/section-hint) is an OCR-coverage failure
    # the scorer rates 0.0. Non-scoreable empties are ignored inside
    # paper_text_quality via the treatment filter, so this stays targeted.
    regions = (
        (rs.page, rs.label, rs.content)
        for rs in (getattr(contents, "region_summaries", None) or [])
    )
    report = paper_text_quality(regions)
    if report is None:
        return
    paper.text_quality = report.score
    threshold = effective.pipeline.text_quality_warn_threshold
    if report.score < threshold:
        warning = ProcessingWarning(
            WarningCode.LOW_TEXT_QUALITY,
            f"text-quality score {report.score:.2f} is below {threshold:g}",
        )
        logger.warning("Low text quality: %s", warning.message)
        paper.processing_warnings.append(warning)


async def _classify_sections(
    contents: PaperContents,
    layout_hints: list[tuple[str, int]] | None,
    no_llm: bool,
    llm_client,
    *,
    classifier_resources: ClassifierResources | None = None,
    settings: GlobalSettings | None = None,
) -> set[int]:
    """Section classification (lookup + LLM fallback), title tagging,
    layout-hint overrides, and scoped hierarchy assignment. Mutates
    ``contents``. Study-scope ids are transient locals — never serialized.
    Returns the headings for :func:`nest_below_introduction`."""
    from bibr.paper_contents import CanonicalSection
    from bibr.structure.heading_styles import nest_by_print, nest_run_in_labels
    from bibr.structure.implicit_sections import introduce_below_repeated_title
    from bibr.structure.section_classifier import (
        classify_headers_batch,
        classify_headers_batch_async,
        type_case_reports,
    )
    from bibr.structure.section_tree import (
        assign_hierarchy_from_top_level,
        assign_provisional_scopes,
        close_scopes,
        detect_study_markers,
    )

    native_xml = bool(getattr(contents, "native_xml_authoritative", False))

    # Study-marker detection runs on raw headers BEFORE classification; the
    # regex is the sole authority on scope boundaries.
    markers = detect_study_markers(contents.sections)
    provisional_scopes = assign_provisional_scopes(contents.sections, markers)

    # The detected paper title is excluded from the LLM-driven header
    # classification (it's a unique string the LLM has no chance to
    # canonicalize) and assigned section_type=TITLE directly below.
    classifiable = [
        s
        for s in contents.sections
        if s.level > 0
        and (native_xml or not (contents.detected_title and s.header == contents.detected_title))
    ]
    if classifiable:
        headers = [s.header for s in classifiable]
        if no_llm:
            # Sync lookup-only path returns 2-tuples (no model, no LLM). The
            # source is derived from the score: 1.0 = exact alias table hit,
            # 0.95 = word-boundary substring hit, 0.0 = miss (UNKNOWN).
            lookup_classifications = classify_headers_batch(headers)
            classifications: list[tuple[CanonicalSection, float, bool | None, str | None]] = [
                (
                    canon,
                    score,
                    None,
                    ("exact_alias" if score >= 1.0 else "substring_alias") if score > 0 else None,
                )
                for canon, score in lookup_classifications
            ]
        else:
            body_snippets = [contents.sections_text.get(s.section_id, "") for s in classifiable]
            scope_context: list[str | None] | None = None
            if markers:
                # Label each header with the raw text of the marker that
                # opened its provisional scope (None outside any scope).
                label_by_scope: dict[int, str] = {}
                for sec in contents.sections:
                    info = markers.get(sec.section_id)
                    if info is not None:
                        label_by_scope.setdefault(
                            provisional_scopes.get(sec.section_id, 0), info.header
                        )
                scope_context = [
                    label_by_scope.get(provisional_scopes.get(s.section_id, 0))
                    for s in classifiable
                ]
            classifications = await classify_headers_batch_async(
                headers,
                body_snippets=body_snippets,
                llm_client=llm_client,
                scope_context=scope_context,
                degradation_warnings=contents.processing_warnings,
                classifier_resources=classifier_resources,
                settings=settings,
            )
        for section, (canon, score, is_top, source) in zip(
            classifiable, classifications, strict=True
        ):
            # Keep all headings in the classifier's context, but only apply
            # predictions to sections whose role isn't already declared.
            if getattr(section, "native_type_authoritative", False):
                continue
            section.section_type = canon
            section.classification_score = score
            section.classification_source = source
            # The trained classifier emits a per-section is_top_level
            # prediction. Route it onto the section so the hierarchy
            # builder (assign_hierarchy_from_top_level) can consume it.
            # ``None`` for alias-lookup hits / LLM-path / no_llm — leaves
            # the type-based positional rule in charge.
            if is_top is not None:
                section.is_top_level_predicted = is_top

        # Compound markers ("Study 2: Methods"): the post-marker remainder's
        # alias type is deterministic — it overrides the classifier.
        for section in classifiable:
            if getattr(section, "native_type_authoritative", False):
                continue
            info = markers.get(section.section_id)
            if info is not None and info.remainder_type is not None:
                section.section_type = info.remainder_type
                section.classification_score = 0.95
                section.classification_source = "exact_alias"
            # A body heading named "Summary" isn't another front-matter abstract.
            if native_xml and section.section_type in (
                CanonicalSection.TITLE,
                CanonicalSection.ABSTRACT,
            ):
                section.section_type = CanonicalSection.UNKNOWN
                section.classification_score = 0.0
                section.classification_source = None

    # Tag the title section directly — it was excluded from classification
    # because its header text is unique to the paper.
    if contents.detected_title and not native_xml:
        for section in contents.sections:
            if section.level > 0 and section.header == contents.detected_title:
                section.section_type = CanonicalSection.TITLE
                section.classification_score = 1.0
                section.classification_source = "title"
                break

    if layout_hints:
        contents.layout_hints = layout_hints

    # A structured abstract's printed subheadings are the abstract's (PDF/HTML
    # layout heuristic; JATS already folds structured abstracts flatly).
    structured_abstract = None if native_xml else _structured_abstract_labels(contents)
    if structured_abstract is not None:
        for section in structured_abstract[1]:
            if section.section_type != CanonicalSection.ABSTRACT:
                logger.info("Structured-abstract label %r folded into the abstract", section.header)
            section.section_type = CanonicalSection.ABSTRACT
            section.classification_source = "parent_context"
            section.classification_score = max(float(section.classification_score or 0.0), 0.8)
    type_case_reports(contents.sections)
    if native_xml:
        # XML parents, including appendices and run-in labels, are explicit.
        # Layout-based hierarchy repair only applies to the other formats.
        _inherit_child_section_types(contents.sections)
        return set()

    introduce_below_repeated_title(contents)

    # Scope closing needs the final section types: General Discussion and
    # back matter revert themselves and all followers to scope 0.
    scope_ids = close_scopes(contents.sections, provisional_scopes, markers)

    # Section hierarchy: numbered headings take their depth and numbered
    # parent; unnumbered ones follow document order (part names open level-1
    # sections, other headings sit under the most recent body section, back
    # matter never contains what follows it), with first-of-type anchors kept
    # per study scope.
    #
    # Runs for DOCX too: it intentionally canonicalizes the native Word
    # hierarchy that `docx_native` builds, flattening unnumbered headings to
    # the same IMRaD 1-2 shape as the PDF path (output uniformity by design —
    # see specs/2026-06-15-docx-hierarchy-flattening-issue.md).
    assign_hierarchy_from_top_level(contents.sections, scope_ids=scope_ids, marker_ids=set(markers))
    # The type a heading is printed in shows levels its name and order cannot.
    lower = nest_by_print(contents.sections, marker_ids=set(markers))
    nest_run_in_labels(contents.sections)
    if structured_abstract is not None:
        abstract, labels = structured_abstract
        for section in labels:
            section.level = min(abstract.level + 1, 6)
            section.parent_section_id = abstract.section_id
    _inherit_child_section_types(contents.sections)
    return lower


def _join_empty_heading(contents: PaperContents, populated_ids: set[int]) -> None:
    """Name a section the parser opened by the printed heading that stands empty above it.

    The parser opens an "Abstract" of its own for a region the layout model
    labels abstract, unless the heading above it reads "Abstract" or "Summary".
    Under "RIASSUNTO" the printed heading then stands empty beside it. With a
    third abstract heading in the paper it is open whose text that is. In a paper
    that prints no abstract, the region can stand under "1. Introduction".
    """
    from bibr.paper_contents import CanonicalSection, is_foreign_abstract_heading
    from bibr.structure.implicit_sections import _names_introduction

    abstracts = [
        section.section_id
        for section in contents.sections
        if section.level > 0 and section.section_type == CanonicalSection.ABSTRACT
    ]
    held_ids = (
        populated_ids
        | {figure._body_section_id for figure in contents.figures}
        | {table._body_section_id for table in contents.tables}
        | {section.parent_section_id for section in contents.sections}
    )
    for printed, added in zip(contents.sections, contents.sections[1:], strict=False):
        if (
            printed.section_id in held_ids
            or printed.header_is_synthetic
            or not added.header_is_synthetic
            or added.section_id not in populated_ids
        ):
            continue
        header = printed.header or ""
        if added.section_type == CanonicalSection.INTRODUCTION:
            its_own = _names_introduction(header)
        else:
            its_own = is_foreign_abstract_heading(header) and abstracts == [
                printed.section_id,
                added.section_id,
            ]
        if its_own:
            added.header = printed.header
            added.header_is_synthetic = False
            added.classification_source = printed.classification_source
            added.classification_score = printed.classification_score
            added.provenance = printed.provenance
            for region in contents.region_summaries:
                if region.section_id == printed.section_id:
                    region.section_id = added.section_id
            for link in contents.links:
                if link.section_id == printed.section_id:
                    link.section_id = added.section_id
            contents.sections.remove(printed)
            return


def _open_letter_at_its_salutation(contents: PaperContents) -> None:
    """Type the text under "Dear Editor," as the opening of a letter that has no other."""
    from bibr.paper_contents import CanonicalSection
    from bibr.structure.section_classifier import is_salutation

    with_text = {sentence.section_id for sentence in contents.sentences}
    for section in contents.sections:
        if (
            section.section_type in (CanonicalSection.UNKNOWN, None)
            and section.section_id in with_text
            and is_salutation(section.header or "")
        ):
            section.section_type = CanonicalSection.INTRODUCTION
            section.classification_source, section.classification_score = "exact_alias", 1.0
            return


async def _normalize_section_structure(
    contents: PaperContents,
    no_llm: bool,
    llm_client,
    file_hash: str,
    *,
    settings: GlobalSettings,
) -> None:
    """Detect implicit Abstract/Introduction boundaries (LLM, gated on
    availability) then enforce IMRaD ordering and section sanity.

    Implicit detection classifies front-matter text to recover an Abstract or
    Introduction the layout model missed, falling back to the positional
    page-1 heuristic when the LLM is disabled or fails. The two ``enforce_*``
    passes run unconditionally (pure, no LLM). Mutates ``contents``.
    """
    from bibr.paper import enforce_imrad_order, enforce_section_sanity
    from bibr.paper_contents import CanonicalSection, is_box_heading
    from bibr.structure.implicit_sections import (
        _BODY_TYPES,
        _demote_synthetic_non_imrad_abstract,
        resume_body_after_floats,
        resume_introduction_after_asides,
    )

    native_xml = bool(getattr(contents, "native_xml_authoritative", False))
    if native_xml:
        populated_ids = {s.section_id for s in contents.sentences if s.section_id is not None}
        enforce_imrad_order(contents.sections, populated_ids)
        enforce_section_sanity(contents.sections, populated_ids)
        return

    # A box ("Highlights") is no part of the body, whatever its text reads like.
    opening_boxes = []
    for section in contents.sections:
        if is_box_heading(section.header or "") and section.section_type in _BODY_TYPES:
            if section.section_type == CanonicalSection.INTRODUCTION:
                opening_boxes.append(
                    (section, section.classification_source, section.classification_score)
                )
            section.section_type = CanonicalSection.UNKNOWN
            section.classification_source, section.classification_score = None, 0.0

    # Before the front matter is read: an opening cut by a page-foot author note
    # is one run of text again when the implicit Introduction is looked for.
    resume_body_after_floats(contents)

    if not no_llm:
        from bibr.structure.implicit_sections import detect_implicit_sections

        await detect_implicit_sections(
            contents,
            file_hash=file_hash,
            llm_client=llm_client,
            settings=settings,
        )
    else:
        _demote_synthetic_non_imrad_abstract(contents)

    # An Introduction found just now, without a heading, can be cut by a box too.
    resume_introduction_after_asides(contents)
    if not any(s.section_type == CanonicalSection.INTRODUCTION for s in contents.sections):
        # The opening can still be filed under the box: its type says where.
        for section, source, score in opening_boxes:
            section.section_type = CanonicalSection.INTRODUCTION
            section.classification_source, section.classification_score = source, score
        _open_letter_at_its_salutation(contents)

    # Keep a front-matter TITLE section ahead of any opening ABSTRACT/INTRODUCTION
    # when front-matter splitting placed them before it.
    title_idx = next(
        (
            i
            for i, s in enumerate(contents.sections)
            if s.level > 0 and s.section_type == CanonicalSection.TITLE
        ),
        None,
    )
    if title_idx is not None:
        first_open_idx = next(
            (
                i
                for i, s in enumerate(contents.sections)
                if s.level > 0
                and s.section_type in (CanonicalSection.ABSTRACT, CanonicalSection.INTRODUCTION)
            ),
            None,
        )
        if first_open_idx is not None and title_idx > first_open_idx:
            title_sec = contents.sections.pop(title_idx)
            contents.sections.insert(first_open_idx, title_sec)

    populated_ids = {s.section_id for s in contents.sentences if s.section_id is not None}
    _join_empty_heading(contents, populated_ids)
    enforce_imrad_order(contents.sections, populated_ids)
    enforce_section_sanity(contents.sections, populated_ids)


def _attach_front_matter_resolution(
    contents: PaperContents,
    expected_identity: ExpectedIdentity | None = None,
    *,
    metadata_llm_active: bool = False,
    settings: GlobalSettings | None = None,
) -> tuple[ValidationIssue, ...]:
    """Build record ownership before normalization mutates section boundaries."""

    from bibr.extract.front_matter import resolve_front_matter

    target_required = bool(
        expected_identity is not None
        and contents.preparsed_metadata is None
        and (
            expected_identity.doi_required
            or expected_identity.expected_doi is not None
            or expected_identity.expected_doi_sha256 is not None
            or expected_identity.expected_title is not None
            or expected_identity.target_block_hint is not None
        )
    ) or bool(metadata_llm_active and contents.preparsed_metadata is None)
    resolution, issues = resolve_front_matter(
        contents,
        expected_identity=expected_identity,
        target_required=target_required,
        settings=settings,
    )
    contents.front_matter_resolution = resolution
    return issues


def _tagged_title_page_stands(contents: PaperContents) -> bool:
    """Whether what the tagger read in a Word file stands where the front-matter
    resolver picked no record.

    The resolver groups the document's rows of text. A title page set in a table
    or a text box is in none of them, and one above a list of contents can pass
    for a journal issue's. It abstains then, as for a file of several papers, but
    without a second record nothing competes with the tagger's title page: a
    title with an abstract or an institution, neither of which a journal's list
    of contents prints.
    """

    tagged, resolution = contents.front_tagger_result, contents.front_matter_resolution
    if (
        tagged is None
        or not tagged.opening_text
        or resolution is None
        or resolution.selected_block_id is not None
        or len(resolution.blocks) > 1
    ):
        return False
    front, authors = tagged.title_keywords, tagged.byline.authors if tagged.byline else ()
    institution = tagged.unattached_affiliations or any(author.affiliation for author in authors)
    return bool(front and front.title and (front.abstract or institution))


def _tagged_title_page_resolution(contents: PaperContents) -> FrontMatterResolution:
    """Build a narrowly scoped single-record resolution for a Word title page.

    Replaces wiping ``front_matter_resolution`` to ``None`` when
    :func:`_tagged_title_page_stands` holds: selects one synthetic block built
    from the tagger's ``opening_text`` so core extraction does not abstain
    early while ``assess_author_grounding`` and fabrication checks still run
    against the opening text.
    """
    from bibr.extract.front_matter import (
        AFFILIATION_MARKER_RE,
        FrontMatterBlock,
        FrontMatterCandidate,
        FrontMatterResolution,
    )

    tagged = contents.front_tagger_result
    existing = contents.front_matter_resolution
    assert tagged is not None and existing is not None
    front = tagged.title_keywords
    title_norm = " ".join((front.title or "").casefold().split()) if front else ""
    abstract_norm = " ".join((front.abstract or "").casefold().split()) if front else ""
    authors = tagged.byline.authors if tagged.byline else ()
    author_families = tuple(
        fam for a in authors if (fam := " ".join((a.family or "").casefold().split()))
    )

    # Map normalized sentence text to matching opening sentences so allowed_text_ids
    # stays anchored to real rows when the title page came from paragraphs rather than a table.
    sents_by_norm: dict[str, list[Any]] = {}
    for sent in getattr(contents, "sentences", None) or ():
        key = " ".join((getattr(sent, "text", None) or "").casefold().split())
        if key:
            sents_by_norm.setdefault(key, []).append(sent)

    lines = [line.strip() for line in tagged.opening_text.splitlines() if line.strip()]
    candidates: list[FrontMatterCandidate] = []
    title_cids: list[str] = []
    allowed_tids: set[int] = set()
    allowed_sids: set[int] = set()

    for order, line in enumerate(lines, start=1):
        norm = " ".join(line.casefold().split())
        roles: set[str] = set()
        if title_norm and (norm == title_norm or (len(norm) >= 8 and norm in title_norm)):
            roles.add("title")
        if abstract_norm and (norm == abstract_norm or (len(norm) >= 25 and norm in abstract_norm)):
            roles.add("abstract")
        if AFFILIATION_MARKER_RE.search(line):
            roles.add("affiliation")
        if (
            author_families
            and "title" not in roles
            and "abstract" not in roles
            and "affiliation" not in roles
            and len(line.split()) < 25
            and any(fam in norm for fam in author_families)
        ):
            roles.add("byline")

        matched_sents = sents_by_norm.get(norm) or ()
        tids = tuple(s.text_id for s in matched_sents if getattr(s, "text_id", None) is not None)
        sid = next(
            (s.section_id for s in matched_sents if getattr(s, "section_id", None) is not None),
            None,
        )
        allowed_tids.update(tids)
        if sid is not None:
            allowed_sids.add(sid)

        cid = f"tagged-opening-{order}"
        if "title" in roles:
            title_cids.append(cid)
        candidates.append(
            FrontMatterCandidate(
                candidate_id=cid,
                source_kind="paragraph",
                reading_order=order,
                page=None,
                bbox=None,
                region_label="doc_title" if "title" in roles else "text",
                font_size=None,
                font_bold=None,
                section_id=sid,
                text_ids=tids,
                paragraph_id=None,
                raw_text=line,
                normalized_text=norm,
                roles=frozenset(roles),
            )
        )

    if not title_cids and front and front.title:
        title_text = front.title.strip()
        cid = "tagged-opening-0"
        title_cids.append(cid)
        candidates.insert(
            0,
            FrontMatterCandidate(
                candidate_id=cid,
                source_kind="paragraph",
                reading_order=0,
                page=None,
                bbox=None,
                region_label="doc_title",
                font_size=None,
                font_bold=None,
                section_id=None,
                text_ids=(),
                paragraph_id=None,
                raw_text=title_text,
                normalized_text=title_norm,
                roles=frozenset({"title"}),
            ),
        )

    block_id = "tagged-title-page-1"
    block = FrontMatterBlock(
        block_id=block_id,
        candidate_ids=tuple(c.candidate_id for c in candidates),
        title_candidate_ids=tuple(title_cids),
        pages=(),
        bbox=None,
        normalized_text=" ".join(c.normalized_text for c in candidates if c.normalized_text),
    )
    reason_flags = tuple(
        dict.fromkeys((*getattr(existing, "reason_flags", ()), "tagged_title_page_fallback"))
    )
    return FrontMatterResolution(
        candidates=tuple(candidates),
        blocks=(block,),
        selected_block_id=block_id,
        selection_method="tagged_title_page",
        reason_flags=reason_flags,
        allowed_text_ids=frozenset(allowed_tids),
        allowed_section_ids=frozenset(allowed_sids),
    )


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Whether *fn* accepts keyword argument *name* (explicitly or via ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind != inspect.Parameter.POSITIONAL_ONLY)
        for p in params
    )


def _notify_sections(listener: Callable[[], None] | None) -> None:
    """Invoke *listener* once section types are stable; failures never propagate."""
    if listener is None:
        return
    try:
        listener()
    except Exception:  # noqa: BLE001 — a listener must never break extraction
        logger.warning("on_sections_ready callback failed", exc_info=True)


def _notify_references(listener: Callable[[list], None] | None, references: list) -> None:
    """Hand parsed references to the optional listener; its failure never propagates."""
    if listener is None or not references:
        return
    try:
        listener(references)
    except Exception:  # noqa: BLE001 — a listener must never break extraction
        logger.warning("on_references_ready callback failed", exc_info=True)


async def _resolve_preparsed_references(
    contents: PaperContents,
    paper_metadata: PaperMetadata,
    file_hash: str,
    llm_client,
    ref_seg_strategy: str | None,
    ref_parse_strategy: str | None,
    *,
    settings: GlobalSettings,
    on_references_ready: Callable[[list], None] | None = None,
    on_sections_ready: Callable[[], None] | None = None,
    memory_mode: str | None = None,
) -> PaperMetadata:
    """Fill references onto a natively-preparsed (JATS) ``PaperMetadata``.

    Structured element-citations arrive already parsed on
    ``contents.native_references`` and are assigned directly (no extractor).
    Otherwise the normal ``ReferenceExtractor`` runs — its ``native``
    segmentation branch consumes ``contents.native_ref_strings`` so LLM/geom
    segmentation is skipped, then parses via the configured strategy. Mutates
    and returns *paper_metadata*.

    ``ref_seg_strategy`` / ``ref_parse_strategy`` are the already-resolved
    strategy names (``post_parse`` resolves once at the top); they are passed
    verbatim to the extractor, which normalizes them idempotently.
    """
    # ``--refs off`` means no references in the output (and no downstream
    # Crossref enrichment), even when the JATS ref-list came pre-parsed for
    # free — checked before the native assignment so the semantics match the
    # PDF/DOCX path.
    if ref_parse_strategy == "off":
        from bibr.validation import clear_reference_state

        clear_reference_state(paper_metadata)
        _notify_sections(on_sections_ready)
        return paper_metadata

    if contents.native_references is not None:
        paper_metadata.references = contents.native_references
        _notify_sections(on_sections_ready)
        _notify_references(on_references_ready, paper_metadata.references)
        return paper_metadata

    from bibr.extract.extractor import MetadataExtractor, reference_section_not_found

    extractor = MetadataExtractor(
        contents,
        file_hash=file_hash,
        llm_client=llm_client,
        ref_seg_strategy=ref_seg_strategy,
        ref_parse_strategy=ref_parse_strategy,
        settings=settings,
        memory_mode=memory_mode,
    )
    try:
        ref_df = extractor._collect_reference_rows()
    except ValueError as e:
        _notify_sections(on_sections_ready)
        from_notes = extractor.refs.note_citations_for(0)
        if from_notes is not None:
            try:
                paper_metadata.references = await extractor.refs.extract_from_notes(from_notes, [])
            except asyncio.CancelledError:
                raise
            except (ProcessingError, ModelOverrideError):
                raise
            except Exception as exc:  # noqa: BLE001 — refs are best-effort, never fatal
                from bibr.validation import mark_references_incomplete

                mark_references_incomplete(paper_metadata, exc)
                contents.processing_warnings.append(
                    reference_section_not_found(e, from_notes=False)
                )
                return paper_metadata
            if paper_metadata.references:
                contents.processing_warnings.append(reference_section_not_found(e, from_notes=True))
                _notify_references(on_references_ready, paper_metadata.references)
                return paper_metadata
        logger.warning("The reference list is empty: %s", e)
        contents.processing_warnings.append(reference_section_not_found(e, from_notes=False))
        return paper_metadata
    except (ProcessingError, ModelOverrideError):
        raise
    except Exception as e:  # noqa: BLE001 — core metadata already exists
        _notify_sections(on_sections_ready)
        from bibr.validation import mark_references_incomplete

        mark_references_incomplete(paper_metadata, e)
        logger.error(
            "Native reference row collection failed after core metadata succeeded: %s",
            paper_metadata._references_incomplete_diagnostic,
        )
        return paper_metadata
    _notify_sections(on_sections_ready)
    if ref_df is not None and not ref_df.empty:
        try:
            paper_metadata.references = await extractor._extract_references(ref_df)
            _notify_references(on_references_ready, paper_metadata.references)
        except asyncio.CancelledError:
            raise
        except (ProcessingError, ModelOverrideError):
            raise
        except Exception as e:  # noqa: BLE001 — refs are best-effort, never fatal
            from bibr.validation import mark_references_incomplete

            mark_references_incomplete(paper_metadata, e)
            logger.error(
                "Native reference extraction failed after core metadata succeeded: %s",
                paper_metadata._references_incomplete_diagnostic,
            )
    return paper_metadata


async def _classify_preparsed_metadata(
    contents: PaperContents,
    paper_metadata: PaperMetadata,
    file_hash: str,
    *,
    settings: GlobalSettings,
    classifier_resources: ClassifierResources | None = None,
) -> None:
    """Run the local trained paper classifier on native-metadata inputs (JATS/HTML/ePub).

    Native formats skip the core LLM extractor, so without this step their
    ``paper_type``, ``oecd_l1``, and ``oecd_l2`` stay empty even though the
    multilingual ``mmBERT-small`` classifier is already configured and loaded.
    Runs locally with no LLM fallback or escalation, preserving the guarantee
    that native front matter makes zero core LLM calls.
    """
    if not settings.ml.paper_classifier_model_id:
        return
    existing_paper_type = (paper_metadata.paper_type or "").strip()
    existing_oecd_l1 = (paper_metadata.oecd_l1 or "").strip()
    existing_oecd_l2 = (paper_metadata.oecd_l2 or "").strip()
    if existing_paper_type and existing_oecd_l1:
        return

    from bibr.extract.core_metadata import CoreMetadataExtractor
    from bibr.extract.field_decisions import (
        Classification,
        FieldCandidate,
        apply_decision,
        decide_classification,
    )
    from bibr.structure import paper_classifier
    from bibr.structure.paper_classifier_common import (
        _build_input_text,
        _clean_str,
        apply_paper_classification_gates,
        extract_paper_classification_input,
    )
    from bibr.utils.model_overrides import note_inference_failure, note_inference_success

    title = (paper_metadata.title or "").strip()
    abstract = (paper_metadata.abstract or "").strip()
    paper_input = extract_paper_classification_input(
        contents,
        title=title,
        abstract=abstract,
        keywords=tuple(paper_metadata.keywords),
        journal=paper_metadata.journal,
        article_type=getattr(paper_metadata, "article_type", None),
    )

    fn = paper_classifier.classify_paper_async
    accepts_paper_input = _accepts_kwarg(fn, "paper_input")
    has_title_or_abstract = bool(_build_input_text(title, abstract))
    has_v2_context = any(
        _clean_str(getattr(paper_input, field, ""))
        for field in ("title", "abstract", "banner", "journal", "keywords", "headings", "excerpt")
    )
    if not has_title_or_abstract and not (accepts_paper_input and has_v2_context):
        return

    result = None
    degraded_reason: str | None = None
    try:
        kwargs: PaperClassifierOptions = {}
        if _accepts_kwarg(fn, "classifier_resources"):
            kwargs["classifier_resources"] = classifier_resources
        if _accepts_kwarg(fn, "settings"):
            kwargs["settings"] = settings
        if accepts_paper_input:
            kwargs["paper_input"] = paper_input
        result = await fn(title, abstract, **kwargs)
    except (ProcessingError, ModelOverrideError):
        raise
    except Exception as exc:  # noqa: BLE001 — degrade cleanly like CoreMetadataExtractor
        logger.warning("Trained paper classifier unavailable on native input: %s", exc)
        degraded_reason = type(exc).__name__
        override_warning = note_inference_failure(
            settings, "ML_PAPER_CLASSIFIER_MODEL_ID", exc, paper=file_hash
        )
        if override_warning is not None:
            contents.processing_warnings.append(
                ProcessingWarning(WarningCode(override_warning.code), override_warning.message)
            )
    else:
        note_inference_success(settings, "ML_PAPER_CLASSIFIER_MODEL_ID", paper=file_hash)

    if result is None:
        if not has_title_or_abstract and degraded_reason is None:
            return
        contents.processing_warnings.append(
            ProcessingWarning(
                WarningCode.PAPER_CLASSIFIER_DEGRADED,
                (
                    f"trained classifier raised {degraded_reason}"
                    if degraded_reason
                    else "trained classifier unavailable"
                )
                + "; native input has no LLM classification fallback",
            )
        )
        contents.processing_warnings.append(
            ProcessingWarning(
                WarningCode.PAPER_CLASSIFICATION_FAILED,
                "the trained classifier did not answer for native input",
            )
        )
        return

    oecd_l1, l1_score, oecd_l2, l2_score, paper_type, pt_score = result
    (
        paper_type,
        oecd_l1,
        oecd_l2,
        paper_type_confidence,
        oecd_confidence,
    ) = apply_paper_classification_gates(
        oecd_l1,
        l1_score,
        oecd_l2,
        l2_score,
        paper_type,
        pt_score,
        l1_min_confidence=float(settings.ml.paper_classifier_l1_min_confidence),
        l2_min_confidence=float(settings.ml.paper_classifier_l2_min_confidence),
    )

    final_paper_type = existing_paper_type or paper_type
    final_pt_conf = (
        paper_metadata.paper_type_confidence if existing_paper_type else paper_type_confidence
    )
    final_oecd_l1 = existing_oecd_l1 or oecd_l1
    final_oecd_l2 = existing_oecd_l2 if existing_oecd_l1 else (existing_oecd_l2 or oecd_l2)
    final_oecd_conf = paper_metadata.oecd_confidence if existing_oecd_l1 else oecd_confidence

    is_notice, notice_type = CoreMetadataExtractor._apply_correction_notice_guard(title)
    notice = notice_type if (is_notice and not existing_paper_type) else None
    source = "native" if existing_paper_type else "classifier"
    candidates = [
        FieldCandidate(
            "paper_type",
            source,
            Classification(
                final_paper_type,
                final_pt_conf,
                final_oecd_l1,
                final_oecd_l2,
                final_oecd_conf,
            ),
        )
    ]
    apply_decision(paper_metadata, decide_classification(candidates, notice=notice))


async def _extract_metadata_and_equations(
    contents: PaperContents,
    file_hash: str,
    no_llm: bool,
    llm_client,
    extract_equations: bool = True,
    ref_seg_strategy: str | None = None,
    ref_parse_strategy: str | None = None,
    *,
    settings: GlobalSettings | None = None,
    classifier_resources: ClassifierResources | None = None,
    front_matter_resolution: FrontMatterResolution | None = None,
    validation_issue_sink: list[ValidationIssue] | None = None,
    on_references_ready: Callable[[list], None] | None = None,
    on_sections_ready: Callable[[], None] | None = None,
    on_references_parsed: Callable[[list], None] | None = None,
    on_core_ready: Callable[[Any], None] | None = None,
    memory_mode: str | None = None,
) -> PaperMetadata:
    """Phase 1: metadata + equation extraction in parallel.

    Returns the extracted ``PaperMetadata``; equation results are written to
    ``contents.equations``.

    When the input was parsed natively (JATS XML), the front matter is already
    on ``contents.preparsed_metadata`` — that becomes the base and the core LLM
    extraction (title/authors/classification) is skipped. References still run
    (directly from structured element-citations, or via the extractor's
    ``native`` segmentation branch). This holds under ``no_llm`` too: the
    preparsed metadata is entirely LLM-free.

    ``ref_seg_strategy`` / ``ref_parse_strategy`` are the already-resolved
    strategy names when called from ``post_parse`` (resolved once at the top);
    direct callers may pass raw names or ``None`` — only the ``== "off"`` test
    matters here, and both ``None`` and ``"ner"`` read as "not off".
    """
    from bibr.config import snapshot_settings
    from bibr.extract.extractor import MetadataExtractor
    from bibr.models import PaperMetadata

    effective_settings = settings if settings is not None else snapshot_settings()

    preparsed = contents.preparsed_metadata
    extractor = None

    if no_llm:
        contents.equations = []
        if preparsed is not None:
            if ref_parse_strategy == "off":
                from bibr.validation import clear_reference_state

                clear_reference_state(preparsed)
            elif contents.native_references is not None:
                preparsed.references = contents.native_references
            return preparsed
        return PaperMetadata(doi="", title="")

    combined_ref_listener: Callable[[list], None] | None
    if on_references_ready is not None and on_references_parsed is not None:

        def combined_ref_listener(references: list) -> None:
            _notify_references(on_references_ready, references)
            _notify_references(on_references_parsed, references)
    else:
        combined_ref_listener = on_references_ready or on_references_parsed

    if preparsed is not None:

        async def _resolve_preparsed() -> PaperMetadata:
            if on_core_ready is not None:
                try:
                    on_core_ready(preparsed)
                except Exception:  # noqa: BLE001 — listener must never break extraction
                    logger.warning("on_core_ready callback failed", exc_info=True)
            classify_task: asyncio.Task | None = None

            def _on_preparsed_sections_ready() -> None:
                nonlocal classify_task
                _notify_sections(on_sections_ready)
                # Paper classification only reads preparsed front matter and
                # finalized section types, so overlap it with reference parsing.
                if classify_task is None:
                    classify_task = asyncio.create_task(
                        _classify_preparsed_metadata(
                            contents,
                            preparsed,
                            file_hash,
                            settings=effective_settings,
                            classifier_resources=classifier_resources,
                        )
                    )

            try:
                resolved = await _resolve_preparsed_references(
                    contents,
                    preparsed,
                    file_hash,
                    llm_client,
                    ref_seg_strategy,
                    ref_parse_strategy,
                    settings=effective_settings,
                    on_references_ready=combined_ref_listener,
                    on_sections_ready=_on_preparsed_sections_ready,
                    memory_mode=memory_mode,
                )
                if classify_task is None:
                    await _classify_preparsed_metadata(
                        contents,
                        resolved,
                        file_hash,
                        settings=effective_settings,
                        classifier_resources=classifier_resources,
                    )
                else:
                    await classify_task
                    classify_task = None
                return resolved
            finally:
                if classify_task is not None:
                    if not classify_task.done():
                        classify_task.cancel()
                        await asyncio.gather(classify_task, return_exceptions=True)
                    elif not classify_task.cancelled():
                        classify_task.exception()

        meta_coro = _resolve_preparsed()
    else:
        extractor = MetadataExtractor(
            contents,
            file_hash=file_hash,
            llm_client=llm_client,
            ref_seg_strategy=ref_seg_strategy,
            ref_parse_strategy=ref_parse_strategy,
            settings=effective_settings,
            classifier_resources=classifier_resources,
            front_matter_resolution=front_matter_resolution,
            memory_mode=memory_mode,
        )
        # Pass each listener only when set and accepted so extractor doubles
        # that take no kwargs see the unchanged call.
        extract_fn = extractor.extract_all_metadata
        extract_kwargs: dict[str, Any] = {}
        if combined_ref_listener is not None and _accepts_kwarg(extract_fn, "on_references_ready"):
            extract_kwargs["on_references_ready"] = combined_ref_listener
        if on_sections_ready is not None and _accepts_kwarg(extract_fn, "on_sections_ready"):
            extract_kwargs["on_sections_ready"] = on_sections_ready
        if on_core_ready is not None and _accepts_kwarg(extract_fn, "on_core_ready"):
            extract_kwargs["on_core_ready"] = on_core_ready
        meta_coro = extract_fn(**extract_kwargs)

    eq_coro = None
    regex_equations: list = []
    if extract_equations and effective_settings.EQUATION_EXTRACTION:
        from bibr.extract.equation_extractor import EquationExtractor

        eq_extractor = (
            EquationExtractor(native_xml=True)
            if getattr(contents, "native_xml_authoritative", False)
            else EquationExtractor()
        )

        async def _run_equations():
            nonlocal regex_equations
            # The regex pass is synchronous and always completes; only the LLM
            # fan-out can exceed the budget. Running it inside this coroutine
            # (outside wait_for) lets it overlap with metadata extraction while
            # preserving regex equations on an LLM timeout.
            regex_equations = await asyncio.to_thread(
                eq_extractor.extract_from_sentences,
                contents.sentences,
                contents.sections,
                repair_glitches=effective_settings.EQUATION_REPAIR_GLITCHES,
            )
            return await asyncio.wait_for(
                eq_extractor.extract_with_llm_fallback(
                    contents.sentences,
                    contents.sections,
                    llm_client,
                    min_regex_stats=effective_settings.EQUATION_LLM_FALLBACK_MIN_REGEX_STATS,
                    regex_equations=regex_equations,
                ),
                timeout=float(effective_settings.EQUATION_EXTRACTION_TIMEOUT_SECONDS),
            )

        eq_coro = _run_equations()

    if eq_coro is None:
        metadata = await meta_coro
        if validation_issue_sink is not None and extractor is not None:
            validation_issue_sink.extend(extractor.validation_issues)
        return metadata

    results = await asyncio.gather(meta_coro, eq_coro, return_exceptions=True)
    for result in results:
        if isinstance(result, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            raise result
    for result in results:
        if isinstance(result, ProcessingError):
            raise result
    if isinstance(results[0], BaseException):
        raise results[0]
    if isinstance(results[1], BaseException):
        timed_out = isinstance(results[1], (TimeoutError, asyncio.TimeoutError))
        if timed_out:
            logger.warning(
                "Equation LLM fallback timed out after %ss; keeping %d regex equation(s)",
                effective_settings.EQUATION_EXTRACTION_TIMEOUT_SECONDS,
                len(regex_equations),
            )
            contents.processing_warnings.append(
                ProcessingWarning(
                    WarningCode.EQUATION_LLM_FALLBACK_TIMEOUT,
                    "timed out after "
                    f"{effective_settings.EQUATION_EXTRACTION_TIMEOUT_SECONDS}s; kept regex-only "
                    "equation extraction",
                )
            )
        else:
            logger.warning("Equation extraction failed: %s", results[1])
            contents.processing_warnings.append(
                ProcessingWarning(
                    WarningCode.EQUATION_LLM_FALLBACK_FAILED,
                    f"{type(results[1]).__name__}; kept regex-only equation extraction",
                )
            )
        # The regex pass ran to completion before the fan-out started — ship it.
        contents.equations = regex_equations
    else:
        contents.equations = results[1]
    if is_skipped(llm_client):
        note_skipped(contents, "equations", eq_extractor.llm_skipped_candidates)
    failed_batches = eq_extractor.llm_batch_failures
    if failed_batches:
        # Each failed batch kept only its regex equations; say how many and why.
        contents.processing_warnings.append(
            ProcessingWarning(
                WarningCode.EQUATION_LLM_FALLBACK_FAILED,
                f"{len(failed_batches)} of {eq_extractor.llm_batch_count} LLM batch(es) failed "
                f"({', '.join(sorted(set(failed_batches)))}); their sentences kept regex-only "
                "equation extraction",
            )
        )
    if validation_issue_sink is not None and extractor is not None:
        validation_issue_sink.extend(extractor.validation_issues)
    return results[0]


async def _read_printed_citation(
    contents: PaperContents,
    file_hash: str,
    llm_client,
    *,
    no_llm: bool,
    parse_strategy: str | None,
    settings: GlobalSettings,
    memory_mode: str | None,
) -> None:
    """Find and parse the paper's own citation line (``bibr.extract.self_citation``).

    Only with ``SELF_CITATION_METADATA`` on, on an input that does not declare
    its own metadata, and with the local reference parser (the ``ner``
    strategy, which a standard run always uses): an LLM parse strategy would spend
    a call on it, and a run without an LLM parses no references. A failure
    leaves the paper without the line, never fails it.
    """
    if (
        getattr(settings, "SELF_CITATION_METADATA", False) is not True
        or no_llm
        or parse_strategy != "ner"
        or getattr(contents, "preparsed_metadata", None) is not None
    ):
        return
    from bibr.extract.self_citation import read_printed_citation

    try:
        await asyncio.to_thread(
            read_printed_citation,
            contents,
            file_hash=file_hash,
            llm_client=llm_client,
            settings=settings,
            memory_mode=memory_mode,
        )
    except ModelOverrideError:
        raise
    except Exception:  # noqa: BLE001 - a second source must never break extraction
        logger.warning("Reading the printed citation failed", exc_info=True)


def _read_page_heads(contents: PaperContents, settings: GlobalSettings) -> None:
    """Collect the running heads that print the paper's volume (``page_head_citation``).

    With ``SELF_CITATION_METADATA`` on, on an input that does not declare its own
    metadata. No model reads them, so it needs neither an LLM nor the parser.
    """
    if (
        getattr(settings, "SELF_CITATION_METADATA", False) is not True
        or getattr(contents, "preparsed_metadata", None) is not None
    ):
        return
    from bibr.extract.page_head_citation import manuscript_lines, read_page_heads

    contents.page_heads = read_page_heads(
        [
            *(contents.detected_headers or ()),
            *(contents.detected_footers or ()),
            *manuscript_lines(contents),
        ]
    )


def _decide_record_fields(paper_metadata, *, native: bool, doc_info_authors=None) -> None:
    """Decide the fields the core extractor decides, when it did not run.

    An input that declares its front matter (JATS, HTML) supplies its own
    authors, publication date, journal and publisher; a run without an LLM has
    none, and the PDF doc-info may fill the authors (*doc_info_authors*, given
    only when the doc-info may fill).
    """
    from bibr.extract.field_decisions import (
        Classification,
        FieldDecision,
        apply_decision,
        decide_authors,
        decide_value,
        field_decisions_of,
        incumbent_candidate,
    )

    ledger = field_decisions_of(paper_metadata)
    if ledger is not None and "author" in ledger:
        return
    source = "native" if native else None
    authors = [incumbent_candidate(paper_metadata, "author", source=source)]
    if doc_info_authors is not None:
        authors.append(doc_info_authors)
    apply_decision(paper_metadata, decide_authors(authors))
    for name in ("published", "journal", "publisher"):
        apply_decision(
            paper_metadata,
            decide_value(name, incumbent_candidate(paper_metadata, name, source=source)),
        )
    if ledger is None or "paper_type" not in ledger:
        apply_decision(
            paper_metadata,
            FieldDecision(
                "paper_type",
                Classification(
                    paper_metadata.paper_type,
                    paper_metadata.paper_type_confidence,
                    paper_metadata.oecd_l1,
                    paper_metadata.oecd_l2,
                    paper_metadata.oecd_confidence,
                ),
                None,
                "not_classified",
            ),
        )


def _lists_linked_affiliations(text: str, linked: Collection[str], names: Collection[str]) -> bool:
    """Whether *text* is a list that has gone to its authors: "West University (Kell); East ...".

    The tagger can read such a list as one affiliation, which no author carries, or read one
    address of it up to somewhere in its names: "West University (Kell, Moss". *linked* are the
    addresses of the authors and *names* their family names and initials.
    """
    from bibr.extract.research_integrity import affiliation_key

    people = " ".join(re.findall(r"\(([^()]*)", text)).casefold()
    if not any(
        re.search(rf"\b{re.escape(name.casefold())}(?!\w)", people) for name in names if name
    ):
        return False
    keys = {affiliation_key(address) for address in linked} - {""}
    address, bracket, _ = text.rpartition(" (")
    if bracket and affiliation_key(address) in keys:
        return True
    rest = affiliation_key(text)
    found = 0
    for key in sorted(keys, key=len, reverse=True):
        if key in rest:
            rest = rest.replace(key, " ")
            found += 1
    return found > 1


def _apply_front_matter_rules(contents, paper_metadata, *, abstained: bool = False) -> None:
    """What the local front-matter rules add to the tagger's answer, in a run with no LLM.

    The title's language, which a PDF does not declare, and the affiliations the
    tagger printed that no author carries, which the LLM parse would have listed.
    When front-matter selection *abstained*, the tagger's rows can be two papers',
    so no affiliation is added.
    """
    from bibr.extract.field_decisions import (
        FieldCandidate,
        apply_decision,
        decide_value,
        field_decisions_of,
    )
    from bibr.extract.front_matter import fill_language
    from bibr.extract.letter_affiliations import LETTERED_BYLINE

    fill_language(paper_metadata)
    if abstained:
        return
    # A complete lettered byline accounts for every address. Its original
    # unlinked spans may include clipped words or even part of the byline.
    ledger = field_decisions_of(paper_metadata)
    byline = ledger.get("author") if ledger is not None else None
    if byline and byline.selected and LETTERED_BYLINE in byline.selected.transforms:
        return
    tagged = getattr(contents, "front_tagger_result", None)
    rows = tagged.affiliation_rows() if tagged is not None else []
    linked = {t for a in paper_metadata.authors for t in (a.affiliation or "").split("; ")}
    names = {a.family or "" for a in paper_metadata.authors}
    for author in paper_metadata.authors:
        initials = [word[0] for word in f"{author.given or ''} {author.family or ''}".split()]
        names |= {"".join(initials), "".join(f"{letter}." for letter in initials)}
    rows = [row for row in rows if not _lists_linked_affiliations(row.text, linked, names)]
    if rows and not paper_metadata.affiliations:
        apply_decision(
            paper_metadata,
            decide_value("affiliations", FieldCandidate("affiliations", "front_tagger", rows)),
        )


def _masthead_publisher(
    contents: PaperContents, paper_metadata: PaperMetadata, settings: GlobalSettings
) -> str | None:
    """The publisher a title must not be.

    A run with the tagger alone does not export the publisher it read, but the
    reading still tells a masthead from a title.
    """
    if paper_metadata.publisher or settings.ml.front_tagger_mode != "only":
        return paper_metadata.publisher
    tagged = contents.front_tagger_result
    read = tagged.title_keywords if tagged is not None else None
    return read.publisher if read is not None else None


def _body_text_excluding_references(contents: PaperContents) -> str:
    """Concatenate body sentence text, excluding the reference-list section
    (whose author-year entries would otherwise dominate the citation count)."""
    from bibr.paper_contents import CanonicalSection

    ref_section_ids = {
        s.section_id for s in contents.sections if s.section_type == CanonicalSection.REFERENCES
    }
    return " ".join(s.text for s in contents.sentences if s.section_id not in ref_section_ids)


def _finalize_abstract_and_keywords(
    contents,
    paper_metadata,
    *,
    resolution=None,
    validation_issue_sink: list[ValidationIssue] | None = None,
    native: bool = False,
    doc_info_keywords=None,
    abstained: bool = False,
) -> None:
    """Decide the abstract and keywords, once per paper (writes ``paper_metadata``):

    - abstract: prefer the LLM-extracted string (clean, deduplicated); fall
      back to joining ABSTRACT-typed section sentences only when the LLM
      produced nothing usable. The LLM string wins because layout regions
      (running headers, copyright lines, affiliation blocks) routinely flow
      into the abstract section and would corrupt a blind join.
    - keywords: the extracted list, else the PDF doc-info's (*doc_info_keywords*,
      given only when the doc-info may fill), else the KEYWORD-typed sections.
      Without LLM the keywords section often spills into the intro, so only
      the first sentence is used and anything that doesn't look like a keyword
      list (long or sentence-like entries) is rejected.
    - a correction notice's extracted abstract and keywords are never used
      (the core extractor vetoes them); nothing is chosen when front-matter
      selection *abstained*.

    *native* says the input declared the incumbent values (JATS, HTML). This
    lives in post-parse, not the export layer: ``json_export`` serializes
    metadata verbatim and must not re-derive it.
    """
    from bibr.extract.field_decisions import (
        FieldCandidate,
        apply_decision,
        decide_abstract,
        decide_keywords,
        incumbent_candidate,
    )
    from bibr.paper_contents import CanonicalSection
    from bibr.structure.implicit_sections import select_abstract_span
    from bibr.structure.keyword_lists import completes, keyword_list, page_keywords

    source = "native" if native else None
    abstract_incumbent = incumbent_candidate(paper_metadata, "abstract", source=source)
    keywords_incumbent = incumbent_candidate(paper_metadata, "keywords", source=source)
    if abstained:
        for decision in (
            decide_abstract(
                abstract_incumbent,
                fallback=None,
                explicitly_absent=False,
                printed_abstract=False,
                abstained=True,
            ),
            decide_keywords(keywords_incumbent, doc_info=None, section=None, abstained=True),
        ):
            apply_decision(paper_metadata, decision)
        return

    selection = select_abstract_span(contents, resolution) if resolution is not None else None

    extracted_abstract = (
        (abstract_incumbent.value or "").strip() if abstract_incumbent.veto is None else ""
    )
    # The layout can clip a paragraph even when the PDF text is intact.
    # Printed lines have no record ownership on multi-article pages.
    lines = getattr(contents, "ref_page_lines", None)
    if (
        not native
        and extracted_abstract
        and abstract_incumbent.source == "front_tagger"
        and isinstance(lines, list)
        and lines
        and getattr(resolution, "selected_block_id", None) is not None
        and len(getattr(resolution, "blocks", ())) == 1
    ):
        from dataclasses import replace

        from bibr.structure.abstract_lines import complete_abstract

        completed = complete_abstract(extracted_abstract, lines)
        if completed != extracted_abstract:
            abstract_incumbent = replace(
                abstract_incumbent,
                value=completed,
                transforms=(*abstract_incumbent.transforms, "printed_abstract_completed"),
            )
            extracted_abstract = completed
    # A layout hint or positional inference can name body prose "Abstract".
    # Preserve a completed extraction's explicit null unless the document has
    # a printed abstract heading in the selected span. Missing fields and
    # no-LLM runs retain the existing fallback behavior.
    explicit_absence = paper_metadata._abstract_explicitly_absent
    selected_section_ids = (
        {
            sentence.section_id
            for sentence in contents.sentences
            if sentence.text_id in selection.text_ids
        }
        if selection is not None
        else {section.section_id for section in contents.sections}
    )
    printed_abstract = any(
        section.section_id in selected_section_ids
        and section.section_type == CanonicalSection.ABSTRACT
        and section.header.strip()
        and not section.header_is_synthetic
        for section in contents.sections
    )
    fallback = None
    if selection is not None:
        fallback = FieldCandidate(
            "abstract",
            "abstract_section",
            selection.text,
            evidence_ids=tuple(selection.evidence_ids),
        )
    else:
        native_xml = bool(getattr(contents, "native_xml_authoritative", False))
        abstract_section_ids = set()
        for s in contents.sections:
            if s.section_type == CanonicalSection.ABSTRACT:
                abstract_section_ids.add(s.section_id)
            elif not native_xml and s.section_type in (CanonicalSection.UNKNOWN, None) and s.header:
                from bibr.utils.text import normalize_text

                if normalize_text(s.header) == "abstract":
                    abstract_section_ids.add(s.section_id)
        if abstract_section_ids:
            fallback = FieldCandidate(
                "abstract",
                "abstract_section",
                " ".join(
                    sent.text
                    for sent in contents.sentences
                    if sent.section_id in abstract_section_ids and not sent.is_display_formula
                ),
            )
    # The text the suspicion check reads: the extracted string, or the
    # fallback's text before the final strip.
    abstract_text = extracted_abstract
    if not abstract_text and (not explicit_absence or printed_abstract) and fallback is not None:
        abstract_text = fallback.value

    section_keywords = None
    extracted = keywords_incumbent.value
    kw_section_ids = {
        s.section_id for s in contents.sections if s.section_type == CanonicalSection.KEYWORDS
    }
    if kw_section_ids:
        kw_sentences = [
            sent.text for sent in contents.sentences if sent.section_id in kw_section_ids
        ]
        if kw_sentences:
            candidates = keyword_list(kw_sentences[0], section=True)
            if candidates:
                section_keywords = FieldCandidate("keywords", "keywords_section", candidates)
    elif not native and not keywords_incumbent.veto:
        # A printed list may share its block with the abstract or follow the
        # references. Do not treat a search strategy in the methods as metadata.
        # It can also complete the extracted keywords.
        types = {s.section_id: s.section_type for s in contents.sections}
        for sent in contents.sentences:
            kind = types.get(sent.section_id)
            if kind not in (
                CanonicalSection.ABSTRACT,
                CanonicalSection.ACKNOWLEDGMENT,
                CanonicalSection.UNKNOWN,
                None,
            ):
                continue
            candidates = keyword_list(sent.text, abstract=kind == CanonicalSection.ABSTRACT)
            if candidates and (not extracted or completes(candidates, extracted)):
                section_keywords = FieldCandidate("keywords", "keywords_section", candidates)
                break
        # A sidebar can be missing from the layout entirely. The existing
        # PDF line stream is page-scoped, so abstain on multi-record files.
        if (
            section_keywords is None
            and isinstance(lines, list)
            and len(getattr(resolution, "blocks", ())) <= 1
        ):
            candidates = page_keywords(lines)
            if candidates and not any(
                types.get(sent.section_id) in {CanonicalSection.METHODS, CanonicalSection.RESULTS}
                and any(value in sent.text for value in candidates)
                and "keyword" in sent.text.casefold().replace(" ", "")
                for sent in contents.sentences
            ):
                section_keywords = FieldCandidate("keywords", "keywords_section", candidates)

    if abstract_text and selection is not None and validation_issue_sink is not None:
        from bibr.validation import (
            IssueSeverity,
            ValidationIssue,
            abstract_suspicion_reasons,
        )

        reference_ids = {
            section.section_id
            for section in contents.sections
            if section.section_type in {CanonicalSection.REFERENCES, CanonicalSection.ENDNOTE}
        }
        # A Word file can print its abstract in a table or a text box, outside the sentences.
        opening_text = getattr(contents.front_tagger_result, "opening_text", "")
        reasons = abstract_suspicion_reasons(
            abstract_text,
            " ".join(
                sentence.text
                for sentence in contents.sentences
                if sentence.section_id not in reference_ids and not sentence.is_display_formula
            ),
            opening_text=opening_text,
        )
        if reasons:
            validation_issue_sink.append(
                ValidationIssue(
                    code="VAL_ABSTRACT_SUSPECT",
                    severity=IssueSeverity.WARNING,
                    message=f"abstract suspicion: {', '.join(reasons)}",
                    origin_stage="extract",
                    evidence_ids=selection.evidence_ids,
                    blocking=False,
                )
            )

    for decision in (
        decide_abstract(
            abstract_incumbent,
            fallback=fallback,
            explicitly_absent=explicit_absence,
            printed_abstract=printed_abstract,
            abstained=False,
        ),
        decide_keywords(
            keywords_incumbent,
            doc_info=doc_info_keywords,
            section=section_keywords,
            abstained=False,
        ),
    ):
        apply_decision(paper_metadata, decision)


async def _link_citations(
    contents: PaperContents,
    paper_metadata,
    file_hash: str,
    llm_client,
    *,
    rule_tier3: bool = False,
    emit_unmatched_citations: bool = False,
    validation_issue_sink: list[ValidationIssue] | None = None,
    warning_sink: list[ProcessingWarning] | None = None,
) -> None:
    """Inline citation → bib linking.

    Detects inline citations and links them to bibliography entries, extending
    ``contents.xrefs``. Read-only on sentences/sections, so it runs
    concurrently with research-integrity extraction. Superscript cleanup is
    intentionally *not* here — it mutates body-sentence text and must run after
    abstract finalization, so ``post_parse`` calls
    ``strip_citation_superscripts`` as a separate late step.
    """
    from bibr.export.validation import xref_low_coverage_issue
    from bibr.structure.citation_linker import detect_bib_xrefs

    receipt_sink: list[CitationLinkingReceipt] = []
    native_bib = getattr(contents, "native_bib_xrefs", None) or None
    bib_xrefs = await detect_bib_xrefs(
        sentences=contents.sentences,
        sections=contents.sections,
        references=paper_metadata.references,
        llm_client=llm_client,
        file_hash=file_hash,
        receipt_sink=receipt_sink,
        references_from_notes=_references_from_notes(contents),
        rule_tier3=rule_tier3,
        existing_bib_xrefs=native_bib,
        emit_unmatched_citations=emit_unmatched_citations,
    )
    contents.xrefs.extend(bib_xrefs)
    contents.citation_receipt = receipt_sink[0] if receipt_sink else None
    if is_skipped(llm_client) and contents.citation_receipt is not None:
        # Tier 3 never ran: these are the author-year citations it would have been offered.
        note_skipped(
            contents,
            "citations",
            sum(
                1
                for candidate in contents.citation_receipt.candidates
                if candidate.style == "author-year" and not candidate.accepted
            ),
        )
    if contents.citation_receipt is not None:
        failed = [
            reason.removeprefix("llm_failed:")
            for candidate in contents.citation_receipt.candidates
            for reason in candidate.rejection_reasons
            if reason.startswith("llm_failed:")
        ]
        if failed:
            target_warnings = (
                warning_sink if warning_sink is not None else contents.processing_warnings
            )
            target_warnings.append(
                ProcessingWarning(
                    WarningCode.CITATION_LLM_FAILED,
                    f"{failed[0]}: {len(failed)} ambiguous in-text citation(s) left unlinked",
                )
            )
    if validation_issue_sink is not None:
        issue = xref_low_coverage_issue(
            {reference.bib_id for reference in paper_metadata.references},
            {xref.xref_id for xref in bib_xrefs if xref.xref_type == "bib" and xref.xref_id},
            bib_count=len(paper_metadata.references),
            origin_stage="post_parse",
        )
        if issue is not None:
            validation_issue_sink.append(issue)


def _usage_totals_by_label(
    labels: dict[tuple[str, str | None, str | None], dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Sum ``(label, provider, model)``-keyed usage buckets down to label-only.

    ``LLMClient.usage_labels_pop_file`` partitions by the full triple (a label
    can run under more than one provider/model within a file) so the per-triple
    counts never blend a stale provider stamp with a new engine's token counts.
    The export carries those triples verbatim (``extraction.usage.breakdown``),
    but two consumers are label-keyed by contract and must not gain an engine
    dimension: ``SafeLlmDiagnostics`` (which requires unique labels) and
    ``qualification_provenance`` (read by an external deployment gate). Both are
    fed from here.
    """
    collapsed: dict[str, dict[str, int]] = {}
    for (label, _provider, _model), counts in labels.items():
        bucket = collapsed.setdefault(label, {})
        for name, value in counts.items():
            bucket[name] = bucket.get(name, 0) + value
    return collapsed


def _build_qualification_provenance(
    llm_client,
    settings: GlobalSettings,
    *,
    usage_by_label: dict,
    protocol_hashes: dict,
) -> dict | None:
    """Assemble the deployment-qualification provenance surface for a paper."""
    from bibr.clients.nuextract import (
        NUEXTRACT3_FP8_EXPECTED_JINJA_SHA256,
        NUEXTRACT3_FP8_EXPECTED_REVISION,
        NUEXTRACT3_FP8_MODEL_ID,
    )
    from bibr.export.qualification_provenance import (
        DeploymentIdentity,
        build_qualification_provenance,
    )

    structured_backend = getattr(llm_client, "resolved_structured_backend", None)
    model_id = settings.llm.model
    # The expected pins belong to the FP8 repo. Stamping them on any other
    # NuExtract 3 deployment (bf16, GGUF, MLX, whichever backend) would record a
    # commit and template that deployment never loaded, so it reports only
    # what LLM_MODEL_REVISION / LLM_JINJA_SHA256 declare.
    is_nuextract_fp8 = (model_id or "").strip().lower() == NUEXTRACT3_FP8_MODEL_ID.lower()
    identity = DeploymentIdentity(
        bibr_sha=settings.pipeline.bibr_sha or settings.BIBR_BUILD_SHA,
        platform_sha=settings.pipeline.platform_sha,
        model_id=model_id,
        model_revision=settings.llm.model_revision
        or (NUEXTRACT3_FP8_EXPECTED_REVISION if is_nuextract_fp8 else None),
        jinja_sha256=settings.llm.jinja_sha256
        or (NUEXTRACT3_FP8_EXPECTED_JINJA_SHA256 if is_nuextract_fp8 else None),
        structured_backend=structured_backend,
        # Temperature is a declared qualification axis only for the native
        # protocol arms. For non-native backends it is not part of the
        # protocol identity the gate compares, so report None (the arm's
        # requested temperature is likewise null) rather than the ambient
        # sampling temperature, which would false-flag an identity mismatch.
        temperature=(
            settings.llm.temperature if structured_backend == "nuextract-native" else None
        ),
        thinking_mode=False,
    )
    return build_qualification_provenance(
        usage_by_label=usage_by_label,
        protocol_hashes_by_label=protocol_hashes,
        identity=identity,
    )


async def post_parse(
    contents: PaperContents,
    file_name: str,
    file_hash: str,
    paper_id: str | None = None,
    ocr_metadata: dict | None = None,
    layout_hints: list[tuple[str, int]] | None = None,
    no_llm: bool = False,
    extract_equations: bool = True,
    *,
    llm_client=None,
    ref_seg_strategy: str | None = None,
    ref_parse_strategy: str | None = None,
    settings: GlobalSettings | None = None,
    classifier_resources: ClassifierResources | None = None,
    expected_identity: ExpectedIdentity | None = None,
    enrichment_prefetch: bool = False,
    memory_mode: str | None = None,
) -> Paper:
    """Post-parse pipeline: classification, extraction, linking.

    Shared between the serve and local pipelines.

    When ``enrichment_prefetch`` is set (the run will enrich references), the
    enrich stage's up-front network work starts as a task the moment the
    references are parsed — while citation linking and structured-integrity
    LLM calls are still in flight — and rides the returned ``Paper`` as
    ``paper.enrichment_prefetch`` for ``CrossrefEnricher`` to consume. It is
    cancelled if post-parse fails after it started. Nothing is started for
    ``no_llm``, ``refs=off`` or an empty reference list.

    When ``no_llm=True``, all LLM-driven steps are skipped: section
    classification falls back to alias-table lookup only, implicit section
    detection / metadata extraction / equation extraction / citation linking
    are all bypassed. The returned ``Paper`` has an empty ``PaperMetadata``
    (title populated from OCR-detected title when available). Intended for
    ML-training-data preprocessing where metadata will be re-labeled later.
    """
    from bibr.clients.llm import LLMClient, new_usage_context_key, usage_file_context
    from bibr.config import snapshot_settings
    from bibr.extract.field_decisions import (
        apply_decision,
        decide_title,
        incumbent_candidate,
    )
    from bibr.extract.ref_extractor import _resolve_ref_strategies
    from bibr.paper import doc_info_candidates
    from bibr.structure.heading_styles import nest_below_introduction, nest_run_in_labels

    # Single LLMClient for the entire post-parse pipeline — shared across
    # section classification, implicit section detection, and metadata extraction
    # so that the agent cache, rate limiter, and circuit breaker state are reused.
    effective_settings = settings if settings is not None else snapshot_settings()
    owns_client = False
    if no_llm:
        llm_client = None
    elif llm_client is None:
        llm_client = LLMClient(settings=effective_settings)
        owns_client = True

    # Resolve the reference seg/parse strategies ONCE per file. The resolved
    # pair flows to the extractor (which re-normalizes idempotently) and to the
    # under-extraction gate below, so no phase re-resolves per file.
    seg_strategy, parse_strategy = _resolve_ref_strategies(
        ref_seg_strategy,
        ref_parse_strategy,
        settings=effective_settings,
        llm_skipped=is_skipped(llm_client),
    )

    file_usage: dict[str, dict[str, int]] = {}
    file_usage_labels: dict[tuple[str, str | None, str | None], dict[str, int]] = {}
    file_protocol_hashes: dict[str, dict[str, str]] = {}
    file_llm_trace: list[dict] = []
    front_matter_issues: tuple[ValidationIssue, ...] = ()
    metadata_issues: list[ValidationIssue] = []

    prefetch_handle: EnrichmentPrefetchHandle | None = None
    ror_prefetch_handle: RorPrefetchHandle | None = None
    on_references_ready = None
    on_core_ready = None
    ror_prefetch_enabled = bool(
        enrichment_prefetch
        and not no_llm
        and parse_strategy != "off"
        and getattr(getattr(effective_settings, "ror", None), "enrich", False)
    )
    if enrichment_prefetch and not no_llm and parse_strategy != "off":
        from bibr.pipeline.enrich_prefetch import start_enrichment_prefetch

        def on_references_ready(references: list) -> None:
            nonlocal prefetch_handle
            if prefetch_handle is None:
                prefetch_handle = start_enrichment_prefetch(references, settings=effective_settings)
                if prefetch_handle is not None:
                    pending_prefetches.callback(prefetch_handle.cancel)

    def _prefetch_ror_for(metadata: Any, *, include_funders: bool = False) -> None:
        nonlocal ror_prefetch_handle
        if not ror_prefetch_enabled or metadata is None:
            return
        from bibr.enrich.organizations import affiliation_texts
        from bibr.pipeline.enrich_prefetch import start_ror_prefetch

        texts = affiliation_texts(metadata)
        if include_funders:
            texts.extend(f.funder for f in getattr(metadata, "funding", ()) if f.funder)
        if not texts:
            return
        if ror_prefetch_handle is None:
            ror_prefetch_handle = start_ror_prefetch(texts, settings=effective_settings)
            if ror_prefetch_handle is not None:
                pending_prefetches.callback(ror_prefetch_handle.cancel)
        else:
            ror_prefetch_handle.add_texts(texts)

    if ror_prefetch_enabled:

        def on_core_ready(metadata: Any) -> None:
            _prefetch_ror_for(metadata, include_funders=False)

    _read_page_heads(contents, effective_settings)

    # The client is shared across concurrently-processed files; the contextvar
    # scopes usage attribution to this file's task tree (no snapshot diffing).
    # The key is unique per invocation (not the bare content hash) so
    # reprocessing a file never accumulates across runs and concurrent
    # duplicate files don't share a bucket; popped below to stay bounded.
    usage_key = new_usage_context_key(file_hash)
    terminal_processing_error: ProcessingError | None = None
    stmt_task: asyncio.Task | None = None
    cite_task: asyncio.Task | None = None
    printed_cite_task: asyncio.Task | None = None
    cite_issues: list[ValidationIssue] = []
    cite_warnings: list[ProcessingWarning] = []

    def _start_stmt_task() -> None:
        nonlocal stmt_task
        if stmt_task is None and effective_settings.ml.statement_tagger_model_id and not no_llm:
            from bibr.statement_tagger.pipeline import predict_statement_tags

            stmt_task = asyncio.create_task(
                asyncio.to_thread(predict_statement_tags, contents, effective_settings)
            )

    def _start_cite_task(references_owner: Any) -> None:
        nonlocal cite_task
        if cite_task is None and not no_llm:
            cite_kwargs: dict[str, Any] = {
                "rule_tier3": effective_settings.CITATION_RULE_TIER3,
                "validation_issue_sink": cite_issues,
            }
            if _accepts_kwarg(_link_citations, "warning_sink"):
                cite_kwargs["warning_sink"] = cite_warnings
            if getattr(
                effective_settings, "EXPORT_UNMATCHED_CITATIONS", False
            ) is True and _accepts_kwarg(_link_citations, "emit_unmatched_citations"):
                cite_kwargs["emit_unmatched_citations"] = True
            cite_task = asyncio.create_task(
                _link_citations(
                    contents,
                    references_owner,
                    file_hash,
                    llm_client,
                    **cite_kwargs,
                )
            )

    def _start_printed_cite_task() -> None:
        nonlocal printed_cite_task
        if printed_cite_task is None and not no_llm:
            printed_cite_task = asyncio.create_task(
                _read_printed_citation(
                    contents,
                    file_hash,
                    llm_client,
                    no_llm=no_llm,
                    parse_strategy=parse_strategy,
                    settings=effective_settings,
                    memory_mode=memory_mode,
                )
            )

    def _on_references_parsed(references: list) -> None:
        # Once references are parsed, overlap citation linking and the page-1
        # printed-citation NER read with any remaining core-metadata / equation
        # LLM calls. Both are read-only on sentences/sections.
        _start_cite_task(SimpleNamespace(references=references))
        _start_printed_cite_task()

    # Until a fully assembled paper can take ownership, even failures in
    # client cleanup or final assembly must cancel both prefetches.
    with ExitStack() as pending_prefetches, usage_file_context(usage_key):
        try:
            # --- Sections: classify then normalize (implicit + enforce) ---
            lower_headings = await _classify_sections(
                contents,
                layout_hints,
                no_llm,
                llm_client,
                classifier_resources=classifier_resources,
                settings=effective_settings,
            )
            # Off the event loop: on a book-length text this is seconds of plain Python.
            front_matter_issues = await asyncio.to_thread(
                _attach_front_matter_resolution,
                contents,
                expected_identity,
                metadata_llm_active=not no_llm,
                settings=effective_settings,
            )
            await _normalize_section_structure(
                contents,
                no_llm,
                llm_client,
                file_hash,
                settings=effective_settings,
            )
            if lower_headings:
                moved = nest_below_introduction(contents.sections, lower_headings)
                nest_run_in_labels(contents.sections)
                _inherit_child_section_types(contents.sections, only_ids=moved)
            detected_title = contents.detected_title
            if expected_identity is None and _tagged_title_page_stands(contents):
                contents.front_matter_resolution = _tagged_title_page_resolution(contents)
                front_matter_issues = ()
                # The first heading of the text is one of the body's, not the title.
                detected_title = None

            # --- Metadata + Equations in parallel ---
            # RefLocator finishes any REFERENCES section retyping before core/
            # reference tasks start, so ``stmt_task`` starts on
            # ``on_sections_ready`` and overlaps core/reference/equation work.
            # ``cite_task`` and ``printed_cite_task`` start on
            # ``on_references_parsed`` (right after ref_task finishes).
            extract_extra: dict[str, Any] = {}
            if not no_llm:
                if _accepts_kwarg(_extract_metadata_and_equations, "on_sections_ready"):
                    extract_extra["on_sections_ready"] = _start_stmt_task
                if _accepts_kwarg(_extract_metadata_and_equations, "on_references_parsed"):
                    extract_extra["on_references_parsed"] = _on_references_parsed
                if on_core_ready is not None and _accepts_kwarg(
                    _extract_metadata_and_equations, "on_core_ready"
                ):
                    extract_extra["on_core_ready"] = on_core_ready
            paper_metadata = await _extract_metadata_and_equations(
                contents,
                file_hash,
                no_llm,
                llm_client,
                extract_equations=extract_equations,
                ref_seg_strategy=seg_strategy,
                ref_parse_strategy=parse_strategy,
                settings=effective_settings,
                classifier_resources=classifier_resources,
                front_matter_resolution=contents.front_matter_resolution,
                validation_issue_sink=metadata_issues,
                on_references_ready=on_references_ready,
                memory_mode=memory_mode,
                **extract_extra,
            )
            # Fallbacks when an early hook did not fire (refs=off, empty
            # references, ref failure, or a monkeypatched extract helper).
            # Every task started here still overlaps title decisions and
            # integrity rules; all three are awaited before
            # ``apply_statement_tagger`` can mutate ``contents.sections``.
            _start_stmt_task()
            _start_cite_task(paper_metadata)
            _start_printed_cite_task()
            # A standard run on an input with no page for the tagger to read has
            # no reading to put in the front-matter record's place, so the
            # record owns nothing: the title and abstract come from the
            # document's headings and sections, and any doc-info can fill.
            front_matter_not_read = any(
                warning.code == WarningCode.FRONT_MATTER_NOT_READ
                for warning in contents.processing_warnings
            )
            native_metadata = contents.preparsed_metadata is not None
            scoped_resolution = (
                contents.front_matter_resolution
                if not native_metadata
                and not front_matter_not_read
                and (not no_llm or any(issue.blocking for issue in front_matter_issues))
                else None
            )
            metadata_ownership_scoped = scoped_resolution is not None
            metadata_abstained = (
                scoped_resolution is not None and scoped_resolution.selected_block_id is None
            )
            # The OCR/doc-info metadata may fill empty fields only when no
            # front-matter record owns them.
            doc_info = (
                doc_info_candidates(ocr_metadata)
                if ocr_metadata and not metadata_ownership_scoped
                else {}
            )
            # The core extractor decides the authors and the fields only it
            # produces; decide them here when it did not run. The doc-info
            # authors are in hand before the author-name snapshot below, which
            # grounds named funding declarations, is taken.
            _decide_record_fields(
                paper_metadata, native=native_metadata, doc_info_authors=doc_info.get("author")
            )

            # The title: the extracted one, the ownership-scoped null-title
            # safety net (one safe selected-record title row, then the layout
            # title under the same filters), byline adjacency for multilingual
            # front matter (default off), the layout title and unknown-header
            # scan outside ownership scope, then the doc-info.
            title_decision = decide_title(
                incumbent_candidate(
                    paper_metadata, "title", source="native" if native_metadata else None
                ),
                resolution=contents.front_matter_resolution,
                detected_title=detected_title,
                sections=contents.sections,
                journal=paper_metadata.journal,
                publisher=_masthead_publisher(contents, paper_metadata, effective_settings),
                scoped=metadata_ownership_scoped,
                abstained=metadata_abstained,
                prefer_byline_adjacent=bool(
                    getattr(
                        getattr(effective_settings, "pipeline", None),
                        "title_prefer_byline_adjacent",
                        False,
                    )
                ),
                doc_info=doc_info.get("title"),
                verified_pdf_title=ocr_metadata.get("title") if ocr_metadata else None,
                contents=contents,
            )
            apply_decision(paper_metadata, title_decision)
            metadata_issues.extend(title_decision.issues)
            if effective_settings.FRONT_TAGGER_RULES:
                _apply_front_matter_rules(contents, paper_metadata, abstained=metadata_abstained)

            # Build statement candidates while section labels and source IDs
            # are stable, but delay materialization until after late cleaning.
            # This keeps exported scalar text and structured-funding evidence
            # byte-aligned with the final sentence text.
            from bibr.extract.integrity_statements import (
                apply_integrity_resolution,
                resolve_integrity_statements,
            )
            from bibr.extract.research_integrity import extract_structured_integrity

            # Synchronous regex sweep over every sentence — median 28-37 ms,
            # max 66 ms on 479 real PMC exports. Threaded for the same reason
            # as the citation tiers: serve runs one async worker, so this on
            # the loop delays every co-resident request.
            integrity_resolution = await asyncio.to_thread(
                resolve_integrity_statements,
                contents,
                mode=effective_settings.pipeline.integrity_statement_mode,
                author_names=tuple(
                    (author.given, author.family) for author in paper_metadata.authors
                ),
            )
            # Printed-citation reading and citation linking must finish before
            # ``apply_statement_tagger`` can mutate ``contents.sections`` and
            # before late text cleaning strips superscript markers.
            if printed_cite_task is not None:
                await printed_cite_task
                printed_cite_task = None
            if cite_task is not None:
                await cite_task
                cite_task = None
            if cite_warnings:
                contents.processing_warnings.extend(cite_warnings)
            if stmt_task is not None:
                # The statement tagger: its statements join the resolution
                # (bibr/statement_tagger/pipeline.py). Null, nothing loads; a
                # --no-llm run, which uses no extraction model, does not run it.
                from bibr.statement_tagger.pipeline import apply_statement_tagger

                precomputed = await stmt_task
                stmt_task = None
                if precomputed is not None:
                    # Threaded like the rules above: candidate building runs
                    # over every statement and block, off the serve loop.
                    integrity_resolution = await asyncio.to_thread(
                        apply_statement_tagger,
                        contents,
                        integrity_resolution,
                        effective_settings,
                        precomputed=precomputed,
                    )

            if not getattr(contents, "native_xml_authoritative", False):
                # Statements printed as end-matter paragraphs under a run-in label get
                # the section their label names; the fields above are already read.
                from bibr.structure.statement_sections import section_labelled_statements

                section_labelled_statements(contents)

                # The title and the authors are known now. They were read from the
                # headings of the first page, so those could not change before.
                from bibr.structure.page_labels import unsection_page_labels

                unsection_page_labels(
                    contents,
                    paper_metadata.title,
                    [(author.given, author.family) for author in paper_metadata.authors],
                )

            if cite_issues:
                metadata_issues.extend(cite_issues)

            # The abstract and keywords are decided here (extracted values,
            # section and doc-info fallbacks) — the export layer serializes
            # them verbatim.
            _finalize_abstract_and_keywords(
                contents,
                paper_metadata,
                resolution=(
                    contents.front_matter_resolution if metadata_ownership_scoped else None
                ),
                validation_issue_sink=metadata_issues,
                native=native_metadata,
                doc_info_keywords=doc_info.get("keywords"),
                abstained=metadata_abstained,
            )
            # An abstract printed without a heading stands in the title's section
            # until its text is known.
            if not native_metadata:
                from bibr.structure.abstract_section import section_abstract_rows

                section_abstract_rows(contents, paper_metadata.abstract)

            # Superscript cleanup runs last: it needs the ``^{N}`` markers
            # preserved through citation detection above, and must follow
            # abstract finalization (which reads unstripped body text) — hence
            # it is split out of ``_link_citations``.
            if not no_llm:
                from bibr.structure.citation_linker import strip_citation_superscripts

                contents.citation_receipt = strip_citation_superscripts(
                    contents.sentences,
                    contents.sections,
                    contents.citation_receipt,
                    xrefs=contents.xrefs,
                )

            # Late text cleaning now precedes integrity rendering. Candidate
            # acceptance and provenance were frozen above; only their selected
            # text IDs are rendered from the cleaned sentence objects here.
            await asyncio.to_thread(contents.finalize_text)
            final_texts = {sent.text_id: sent.text for sent in contents.sentences}
            if contents.citation_receipt is not None:
                from bibr.structure.citation_linker import reanchor_citation_receipt

                # The receipt's offsets index the sentences as cleaned.
                contents.citation_receipt = reanchor_citation_receipt(
                    contents.citation_receipt,
                    final_texts,
                )
            if contents.xrefs:
                from bibr.structure.citation_linker import reanchor_xrefs

                reanchor_xrefs(contents.xrefs, final_texts)
            if contents.links and contents.pdf_uri_links:
                from bibr.structure.annotation_links import reanchor_printed_links

                reanchor_printed_links(contents.links, final_texts)
            # Where neither the rules nor the tagger found a data statement, a sentence
            # of the text may still say where the data are.
            from bibr.extract.data_sentence import add_data_sentence
            from bibr.extract.plain_statements import add_plain_statements

            integrity_resolution = await asyncio.to_thread(
                add_data_sentence, contents, integrity_resolution
            )
            integrity_resolution = await asyncio.to_thread(
                add_plain_statements, contents, integrity_resolution
            )
            # A publisher can give each author a separate disclosure. Selecting
            # only the sentences with a declaration cue drops the other authors.
            if (
                getattr(contents, "native_xml_authoritative", False)
                and not paper_metadata.coi_statement
            ):
                from bibr.paper_contents import CanonicalSection

                declared_coi = {
                    s.section_id
                    for s in contents.sections
                    if s.native_type_authoritative and s.section_type == CanonicalSection.COI
                }
                if declared_coi:
                    paper_metadata.coi_statement = (
                        " ".join(
                            row.text for row in contents.sentences if row.section_id in declared_coi
                        ).strip()
                        or None
                    )
            apply_integrity_resolution(contents, paper_metadata, integrity_resolution)
            # The shadow comparison (legacy copy vs bounded selection) is a
            # development signal, not a problem with the paper: keep it out of
            # the exported validation issues.
            for issue in integrity_resolution.issues:
                logger.debug(
                    "%s: %s (%s)", issue.code, issue.message, ", ".join(issue.evidence_ids)
                )

            if not no_llm:
                await extract_structured_integrity(
                    contents,
                    paper_metadata,
                    llm_client,
                    file_hash,
                    integrity_resolution=integrity_resolution,
                    funding_rules=effective_settings.FUNDING_RULES,
                    affiliation_rules=effective_settings.AFFILIATION_RULES,
                    contribution_rules=effective_settings.CONTRIBUTION_RULES,
                )
            # Kick off ROR lookups for funders (and any affiliations added by
            # front-matter rules) so they overlap IdentityValidationStage and
            # CoreCheckpointStage. Already-prefetched affiliations are skipped.
            _prefetch_ror_for(paper_metadata, include_funders=True)

        except ProcessingError as exc:
            terminal_processing_error = exc
            raise
        finally:
            bg_tasks: tuple[asyncio.Task[Any] | None, ...] = (
                stmt_task,
                cite_task,
                printed_cite_task,
            )
            pending = [t for t in bg_tasks if t is not None and not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                try:
                    await asyncio.gather(*pending, return_exceptions=True)
                except asyncio.CancelledError:
                    pass
            # Retrieve any exception on already-completed unawaited tasks so
            # Python never warns "Task exception was never retrieved".
            for bg_task in bg_tasks:
                if bg_task is not None and bg_task.done() and not bg_task.cancelled():
                    bg_task.exception()
            # Capture-and-evict in the finally so the bucket is removed even
            # when a phase raises — shared (serve/local) clients are never
            # closed per file, so a leaked bucket would accumulate forever.
            if (
                usage_key is not None
                and llm_client is not None
                and hasattr(llm_client, "usage_pop_file")
            ):
                popped = llm_client.usage_pop_file(usage_key)
                if getattr(llm_client, "_track_usage", False):
                    file_usage = popped
            if (
                usage_key is not None
                and llm_client is not None
                and hasattr(llm_client, "usage_labels_pop_file")
            ):
                popped_labels = llm_client.usage_labels_pop_file(usage_key)
                if getattr(llm_client, "_track_usage", False):
                    file_usage_labels = popped_labels
            if (
                usage_key is not None
                and llm_client is not None
                and hasattr(llm_client, "protocol_hashes_pop_file")
            ):
                popped_hashes = llm_client.protocol_hashes_pop_file(usage_key)
                if getattr(llm_client, "_track_usage", False):
                    file_protocol_hashes = popped_hashes
            if (
                usage_key is not None
                and llm_client is not None
                and hasattr(llm_client, "traces_pop_file")
            ):
                popped_trace = llm_client.traces_pop_file(usage_key)
                if getattr(llm_client, "_track_usage", False):
                    file_llm_trace = popped_trace
            if (
                terminal_processing_error is not None
                and terminal_processing_error.safe_diagnostics is not None
            ):
                terminal_processing_error.safe_diagnostics = (
                    terminal_processing_error.safe_diagnostics.with_file_usage(
                        file_usage,
                        _usage_totals_by_label(file_usage_labels),
                    )
                )
            # Clean up LLM client resources (rate limiter / Redis connections)
            # Only close if we created the client ourselves (owns_client=True).
            if owns_client and llm_client is not None:
                try:
                    await llm_client.close()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if terminal_processing_error is None:
                        raise
                    logger.warning("LLM client cleanup failed after terminal processing error")

        scope = FieldScope(
            no_llm=no_llm,
            standard_mode=is_skipped(llm_client),
            native_metadata=contents.preparsed_metadata is not None,
            references_off=parse_strategy == "off",
            # The reference list comes from the input's structured citations, the
            # paper's notes or the configured parser.
            references_source=(
                "native"
                if contents.native_references is not None
                else "footnotes"
                if _references_from_notes(contents)
                else str(parse_strategy or "llm")
            ),
        )
        paper = _build_paper(
            contents,
            paper_metadata,
            file_name,
            file_hash,
            paper_id,
            settings=effective_settings,
            scope=scope,
        )
        paper.enrichment_prefetch = prefetch_handle
        paper.ror_prefetch = ror_prefetch_handle
        paper.validation_issues.extend(front_matter_issues)
        paper.validation_issues.extend(metadata_issues)
        paper.llm_usage_labels = file_usage_labels
        paper.llm_trace = file_llm_trace
        if llm_client is not None and getattr(llm_client, "_track_usage", False):
            paper.qualification_provenance = _build_qualification_provenance(
                llm_client,
                effective_settings,
                # Label-keyed by contract — the external gate's shape must not gain
                # an engine dimension.
                usage_by_label=_usage_totals_by_label(file_usage_labels),
                protocol_hashes=file_protocol_hashes,
            )

        pending_prefetches.pop_all()
        return paper


def _build_paper(
    contents: PaperContents,
    paper_metadata: PaperMetadata,
    file_name: str,
    file_hash: str,
    paper_id: str | None,
    *,
    settings: GlobalSettings,
    scope: FieldScope,
) -> Paper:
    """Assemble the final ``Paper`` object from extracted parts."""
    from bibr.extract.field_decisions import field_decisions_of
    from bibr.input.file import InputFile, InputFormat
    from bibr.paper import Paper, ProcessingStatus

    # Section types that only fit an IMRaD paper, once the paper type is
    # known and the title and statements no longer read the section types.
    _gate_non_imrad_section_types(
        contents.sections,
        paper_metadata.paper_type,
        review_body=settings.pipeline.non_imrad_body_as_discussion,
        title_abstract=" ".join(
            filter(
                None,
                (
                    getattr(paper_metadata, "title", None),
                    getattr(paper_metadata, "abstract", None),
                ),
            )
        ),
        paper_title=getattr(paper_metadata, "title", None),
        native_xml=bool(getattr(contents, "native_xml_authoritative", False)),
    )

    # Populate Section.children from parent_section_id pointers, after all
    # section list mutations (implicit detection, re-parenting, IMRaD ordering).
    from bibr.structure.section_tree import build_section_tree

    build_section_tree(contents.sections)

    from bibr.input.supported_files import file_extension_of, file_type_for_extension

    ext_lower = file_extension_of(file_name)
    file_type = (
        "XML"
        if getattr(contents, "native_xml_authoritative", False)
        else "HTML"
        if ext_lower == ".htm"
        else file_type_for_extension(ext_lower)
    )

    # The front-matter readers see the first two pages; many papers print their
    # licence on the last one, or without the version those readers ask for.
    if not paper_metadata.license and (licence := contents.printed_licence):
        paper_metadata.license = licence

    input_file_obj = InputFile(path=file_name)
    input_file_obj.file_hash = file_hash
    input_file_obj.input_format = InputFormat(
        file_extension=ext_lower.lstrip("."),
        detected_mime_type="",
        file_type=file_type,
    )

    paper = Paper(
        input_file=input_file_obj,
        contents=contents,
        metadata=paper_metadata,
        processing_status=ProcessingStatus(parsed=True),
        paper_id=paper_id,
        field_scope=scope,
        field_decisions=field_decisions_of(paper_metadata),
    )

    # Content-level warnings (e.g. reference-segmentation CRF fallback) come
    # first; post-parse-level warnings are appended after them.
    paper.processing_warnings.extend(contents.processing_warnings)

    # Surface suspected reference under-extraction (residual #3): a body that
    # cites far more distinct works than were parsed signals dropped reference
    # regions (OCR omission). Warning-only — never alters extracted data.
    # Skipped when reference extraction is off by design (--refs off): zero
    # parsed references would spuriously trip the net on every cited paper.
    if not scope.no_llm and not scope.references_off:
        from bibr.structure.citation_linker import cited_reference_numbers

        warning = _low_reference_count_warning(
            _body_text_excluding_references(contents),
            len(paper_metadata.references),
            cited_numbers=cited_reference_numbers(contents.citation_receipt),
        )
        if warning:
            logger.warning("%s", warning.message)
            paper.processing_warnings.append(warning)

    # Report-only parse-quality score (Docling port): rates each region's text
    # for extraction garbage and attaches a paper-level scalar + threshold
    # warning. Never alters extracted data.
    if settings.pipeline.text_quality_report:
        _attach_text_quality(paper, contents, settings)

    return paper


class PostParseStage:
    name = "extract"
    # FileState fields consumed / populated (see validate_stage_contracts).
    # The document layer, handed on as ``contents.document``, is whole up to
    # here: its glyph columns are freed after the last stage that requires it
    # (``bibr.pipeline.context.LAYER_COLUMNS_FREED_AFTER``).
    requires = ("contents", "file_hash", "native_metadata", "doc_layer")
    produces = ("paper",)

    async def run(self, ctx: PipelineContext) -> None:
        ctx.progress.stage_start(self.name)
        t0 = time.monotonic()
        alive = ctx.alive()
        # Clamped: settings load rejects 0, but an injected settings object can
        # still carry it, and Semaphore(0) would hang every task forever.
        sem = clamped_semaphore(ctx.settings.pipeline.max_concurrent_post_parse)
        # Start enrichment's network prefetch under the LLM tail only when this
        # run will actually enrich (post_parse itself skips it for refs=off /
        # no_llm / no references).
        enrichment_prefetch = bool(ctx.config.enrichment_enabled(ctx.settings))

        async def _gated(fs: FileState) -> None:
            from bibr.pipeline.stages.parse_segment import paper_key
            from bibr.utils.model_overrides import paper_scope

            note_paper(fs.path.name)
            async with sem:
                if fs.contents is None:
                    raise RuntimeError("Paper contents missing after parsing")
                fs_t0 = time.monotonic()
                file_hash = fs.file_hash or ""
                # Names the paper an overridden model's inference error is counted
                # under (bibr.utils.model_overrides.note_inference_failure).
                with paper_scope(paper_key(fs)):
                    result = await post_parse(
                        contents=fs.contents,
                        file_name=fs.path.name,
                        file_hash=file_hash,
                        paper_id=fs.paper_id,
                        ocr_metadata=fs.native_metadata,
                        layout_hints=fs.contents.layout_hints or None,
                        no_llm=ctx.config.no_llm,
                        extract_equations=ctx.config.equations,
                        # --no-llm passes none; a standard run, the client that makes no
                        # call, so that nothing builds a real one.
                        llm_client=(
                            None
                            if ctx.config.no_llm
                            else SkippedLlmClient()
                            if ctx.config.mode == "standard"
                            else ctx.resources.llm_client
                        ),
                        ref_seg_strategy=ctx.config.ref_seg_strategy,
                        ref_parse_strategy=ctx.config.ref_parse_strategy,
                        settings=ctx.settings,
                        classifier_resources=ctx.resources.classifiers,
                        expected_identity=fs.expected_identity,
                        enrichment_prefetch=enrichment_prefetch,
                        memory_mode=ctx.config.memory_mode,
                    )
                # Publish each finished paper immediately. If a sibling is
                # cancelled, chunk cleanup can still reach this paper's prefetch.
                fs.paper = result
                result.input_file.sha256 = fs.content_sha256
                fs.stage_times[self.name] = time.monotonic() - fs_t0

        results = await asyncio.gather(*(_gated(fs) for fs in alive), return_exceptions=True)
        for fs, result in zip(alive, results, strict=True):
            if isinstance(result, BaseException):
                self._record_failure(fs, result)

        if ctx.config.memory_mode == "aggressive":
            # The NER reference parser (~1 GB) is a process-wide singleton
            # outside the layout/segmenter lifecycle: release it now so the
            # next chunk's OCR/LLM phases get the whole machine, mirroring
            # the layout/segmenter unloads in aggressive mode.
            ctx.resources.unload_ner_parser()

        logger.debug("Post-parse stage: %.1fs", time.monotonic() - t0)
        ctx.progress.stage_end(self.name)

    def _record_failure(self, fs: FileState, error: BaseException) -> None:
        """Keep typed failures usable by both batch and single-file callers."""
        protocol_failure = False
        outage = False
        if isinstance(error, ProcessingError):
            error.failed_stage = error.failed_stage or self.name
            error_code = error.error_code or "extraction_failed"
            protocol_failure = error_code == "llm_invalid_output"
            outage = error.outage
        elif isinstance(error, LlmCallError):
            error_code = error.error_code
        else:
            error_code = "extraction_failed"

        if protocol_failure:
            # gather() retains the coroutine traceback. Keep paper and completion
            # frame locals off the long-lived FileState and out of the log.
            error.__traceback__ = None
            error.__context__ = None
            if error.__cause__ is not None:
                error.__cause__.__traceback__ = None
        fs.set_error(
            f"Post-parse failed: {error}",
            code=error_code,
            stage=self.name,
            exc=error,
            outage=outage,
        )
        logger.warning(
            "Post-parse failed for %s: %s",
            fs.path.name,
            error,
            exc_info=None if protocol_failure else error,
        )

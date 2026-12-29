"""
Section Classifier for scientific paper sections.

Provides semantic classification of paper section headers into canonical types.
Uses a combination of exact/fuzzy lookup and LLM-based classification for
headers that don't match known aliases.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, Field, model_validator

from bibr.clients.nuextract_schema import NuExtractSchemaPolicy
from bibr.clients.skipped import is_skipped
from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import ModelOverrideError, ProcessingError
from bibr.paper_contents import (
    CANONICAL_SECTION_ALIASES,
    CanonicalSection,
    is_author_metadata_heading,
    is_exact_front_matter_furniture,
    is_section_container_heading,
    is_section_furniture_heading,
)
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.structure import section_classifier_common
from bibr.structure._classifier_cache import ClassifierCache
from bibr.structure.section_classifier_common import (
    HeaderContext as HeaderContext,
)
from bibr.structure.section_classifier_common import (
    HeadingForm,
    SectionPrediction,
    _position_bucket,
    clean_raw_heading,
    model_heading_form,
    resolve_heading_form,
)
from bibr.utils.locks import inference_lock_for
from bibr.utils.model_overrides import note_inference_failure, note_inference_success
from bibr.utils.text import normalize_text

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from bibr.clients.llm_protocol import LlmClient
    from bibr.paper_contents import PaperSection
    from bibr.pipeline.classifier_resources import ClassifierResources
    from bibr.structure.section_classifier_common import SectionClassifier

logger = logging.getLogger(__name__)

SECTION_CLASSIFIER_DEGRADED_WARNING = ProcessingWarning(
    WarningCode.SECTION_CLASSIFIER_DEGRADED,
    "The trained section classifier is configured but did not answer; the LLM tier classified "
    "the section headers",
)
# A standard run has no LLM tier to take over. With no trained classifier set up, the
# alias table and its prior are the whole classifier, which is a setting, not a
# failure: the export stays final.
SECTION_CLASSIFIER_DEGRADED_STANDARD_WARNING = ProcessingWarning(
    WarningCode.SECTION_CLASSIFIER_DEGRADED,
    "No trained section classifier is set up and standard mode has no LLM tier; headers the alias "
    "table does not settle keep their alias prior or stay unknown",
)
# With one set up that did not answer (an outage, a failed load), nothing took its
# place, so the export is not final and serve does not cache it.
SECTION_CLASSIFIER_FAILED_WARNING = ProcessingWarning(
    WarningCode.SECTION_CLASSIFIER_FAILED,
    "The trained section classifier is configured but did not answer, and standard mode has no LLM "
    "tier; headers the alias table does not settle keep their alias prior or stay unknown",
)


def _note_once(degradation_warnings: list[ProcessingWarning] | None, warning: ProcessingWarning):
    if degradation_warnings is not None and warning not in degradation_warnings:
        degradation_warnings.append(warning)


def _note_section_classifier_degraded(
    degradation_warnings: list[ProcessingWarning] | None,
    *,
    llm_tier: bool = True,
) -> None:
    """Record once per paper that the configured trained tier did not answer.

    Whatever the cause — a core install without torch, weights that failed
    to load, a serve-side classifier resource in its degraded state, or an
    inference error — the LLM tier decides instead (*llm_tier*). A standard run has
    none, so nothing covered the gap and the failure is recorded as one.
    """
    _note_once(
        degradation_warnings,
        SECTION_CLASSIFIER_DEGRADED_WARNING if llm_tier else SECTION_CLASSIFIER_FAILED_WARNING,
    )


def _normalize_header_echo(header: str | None) -> str:
    """Fold a header for echo comparison.

    The LLM echoes each header back; models routinely differ from the input in
    case, surrounding whitespace, or a trailing colon / numbering dot. Compare
    on that folded form so cosmetic differences don't force a real match into
    the unmatched bucket.
    """
    return re.sub(r"\s+", " ", (header or "").strip().rstrip(".:").casefold()).strip()


_model_cache: ClassifierCache[SectionClassifier] = ClassifierCache("section")


def _get_trained_model(settings: GlobalSettings | None = None) -> SectionClassifier | None:
    """Load the configured classifier. Async callers must use _get_trained_model_async."""
    return _model_cache.get(section_classifier_common.load_section_classifier, settings)


async def _get_trained_model_async(
    settings: GlobalSettings | None = None,
) -> SectionClassifier | None:
    return await _model_cache.get_async(section_classifier_common.load_section_classifier, settings)


# Collapse thresholds for an unset ``ml.section_classifier_min_confidence``.
# With LLM escalation on, every collapse goes to the LLM, which types the
# headers the model is less sure of better than the model does; with it off a
# collapse stays UNKNOWN, and the higher threshold only discards labels.
_MIN_CONFIDENCE_WITH_ESCALATION = 0.9
_MIN_CONFIDENCE_WITHOUT_ESCALATION = 0.5
# A trained type at or above this probability is one the pipeline trusts without
# asking the LLM. Below it, a type that a lower threshold kept is the model's
# guess; readers that must not hinge on a guess compare against this.
TRUSTED_TYPE_CONFIDENCE = _MIN_CONFIDENCE_WITH_ESCALATION


def _min_confidence(settings: GlobalSettings) -> float:
    """Type-head probability below which a trained prediction collapses to UNKNOWN.

    An explicit ``ml.section_classifier_min_confidence`` applies as set; unset,
    the threshold follows ``ml.section_classifier_llm_escalation``.
    """
    ml = settings.ml
    if ml.section_classifier_min_confidence is not None:
        return float(ml.section_classifier_min_confidence)
    if ml.section_classifier_llm_escalation:
        return _MIN_CONFIDENCE_WITH_ESCALATION
    return _MIN_CONFIDENCE_WITHOUT_ESCALATION


async def _classify_trained_batch(
    items: list[HeaderContext],
    *,
    classifier_resources: ClassifierResources | None = None,
    settings: GlobalSettings | None = None,
) -> list[tuple[CanonicalSection, float, bool | None]]:
    """Run the trained MiniLM classifier on document-context items.

    Returns ``(canonical, score, is_top_level)`` per item. When the type-head
    softmax probability falls below :func:`_min_confidence` the prediction
    collapses to ``UNKNOWN`` and ``is_top_level`` is set to ``None`` —
    failures in the tail (rare classes) typically show up as low-confidence
    spreads, and acting on them adds noise downstream.
    ``classify_batch`` is a synchronous PyTorch forward pass; we offload to a
    thread so the async caller stays non-blocking.
    """
    if not items:
        return []
    effective = settings if settings is not None else snapshot_settings()
    if classifier_resources is not None:
        preds = await classifier_resources.classify_sections(items)
    else:
        model = (
            await _get_trained_model_async()
            if settings is None
            else await _get_trained_model_async(effective)
        )
        if model is None:
            return []

        def _locked_classify() -> list[SectionPrediction]:
            with inference_lock_for(getattr(model, "session", None)):
                return model.classify_batch(items)

        preds = await asyncio.to_thread(_locked_classify)
    if preds is None:
        return []
    threshold = _min_confidence(effective)
    out: list[tuple[CanonicalSection, float, bool | None]] = []
    for p in preds:
        score = float(p.score)
        if score < threshold:
            out.append((CanonicalSection.UNKNOWN, score, None))
        else:
            out.append((p.canonical_type, score, bool(p.is_top_level)))
    return out


# Valid canonical section values for LLM response validation
_VALID_SECTION_VALUES = {s.value for s in CanonicalSection}


def _collapsed_below_threshold(canonical: CanonicalSection, is_top_level: bool | None) -> bool:
    """True when an UNKNOWN prediction is a below-threshold collapse.

    :func:`_classify_trained_batch` sets ``is_top_level`` to ``None`` only
    for that case; the model's genuine ``unknown`` class predictions carry a
    real ``is_top_level`` bool (confidently unknown).
    """
    return canonical == CanonicalSection.UNKNOWN and is_top_level is None


def _is_confident_unknown(
    canonical: CanonicalSection,
    score: float,
    is_top_level: bool | None,
) -> bool:
    """True when the trained model actively predicted ``unknown`` at trusted confidence.

    Trusted ``unknown`` predictions (``score >= TRUSTED_TYPE_CONFIDENCE`` with a
    real ``is_top_level`` bool) are neither blindly escalated to the LLM nor
    overwritten by an untrusted ``alias_prior`` (``0.6``).
    """
    return (
        canonical == CanonicalSection.UNKNOWN
        and is_top_level is not None
        and score >= TRUSTED_TYPE_CONFIDENCE
    )


def _llm_body_snippet_key(body: str) -> str:
    """Body snippet text as rendered into :func:`_classify_llm_batch`."""
    return body[:500].replace("\n", " ").strip() if body else ""


def _active_heading_form(
    model: object | None,
    *,
    classifier_resources: ClassifierResources | None,
    settings: GlobalSettings,
) -> HeadingForm:
    """Resolve whether the active trained classifier expects raw or normalized headings."""
    model_id = settings.ml.section_classifier_model_id
    revision = settings.ml.section_classifier_revision
    if classifier_resources is not None:
        if getattr(classifier_resources, "heading_form", None) is not None:
            return model_heading_form(
                classifier_resources,
                model_id=model_id,
                revision=revision,
            )
        managed = getattr(classifier_resources, "_section", None)
        if managed is not None:
            managed_model = getattr(managed, "model", None)
            managed_id = getattr(managed, "model_id", None) or model_id
            managed_rev = getattr(managed, "revision", None) or revision
            return model_heading_form(
                managed_model,
                model_id=managed_id,
                revision=managed_rev,
            )
        return resolve_heading_form(model_id=model_id, revision=revision)
    return model_heading_form(model, model_id=model_id, revision=revision)


# Single source of truth for the section types the LLM classifier may return,
# with the prompt-facing description of each. Drives both the pydantic field
# description and the prompt's "Valid section types" block so the two can't
# drift apart. Order is the order shown in the prompt.
_LLM_SECTION_TYPE_DESCRIPTIONS: tuple[tuple[str, str], ...] = (
    ("title", "Paper title or running head (the heading that IS the paper's title)"),
    ("abstract", "Paper abstract or summary"),
    ("intro", "Introduction, background, related work, literature review"),
    ("method", "Methods, materials, experimental setup, procedures, participants"),
    ("results", "Results, findings, evaluation, experiments"),
    (
        "discussion",
        "Discussion, interpretation, limitations, conclusions, concluding remarks, outlook, "
        "future work",
    ),
    ("references", "References, bibliography"),
    ("acknowledgment", "General acknowledgments, transparency statements, action editor"),
    ("funding", "Funding, financial support, grants"),
    ("keywords", "Keywords, key words"),
    (
        "open_data",
        "Data availability, code availability, materials availability, open practices, "
        "open science statements",
    ),
    ("author_contributions", "Author contributions, CRediT authorship contribution statement"),
    ("coi", "Conflict of interest, competing interests, declaration of conflicting interests"),
    ("ethics", "Ethics statement, ethical approval, IRB approval, informed consent"),
    (
        "endnote",
        "End matter around the article: a pointer to supplementary or supporting material, "
        "extended data, publisher's note",
    ),
    ("appendix", "Appendix, appendices: content printed after the article's last part"),
    (
        "footnote",
        "Notes, endnotes, author notes, and author-metadata blocks "
        "(corresponding author, ORCID, author details)",
    ),
    ("unknown", "Cannot determine the section type"),
)


def _llm_section_type_field_description() -> str:
    """Pydantic field description enumerating the allowed section types."""
    values = ", ".join(v for v, _ in _LLM_SECTION_TYPE_DESCRIPTIONS)
    return f"The canonical section type. Must be one of: {values}"


def _llm_section_type_prompt_block() -> str:
    """The prompt's ``- value: description`` lines, one per allowed type."""
    return "\n".join(f"- {v}: {d}" for v, d in _LLM_SECTION_TYPE_DESCRIPTIONS)


# Precomputed reverse lookup: alias → CanonicalSection (for O(1) exact match)
_ALIAS_EXACT_LOOKUP: dict[str, CanonicalSection] = {
    alias: section for section, aliases in CANONICAL_SECTION_ALIASES.items() for alias in aliases
}
# Names that count only as the whole heading.
_WHOLE_HEADINGS: dict[str, CanonicalSection] = {
    # The end matter that Nature's journals, PeerJ and the American Chemical Society print
    # under one heading: supplementary files, statements, rights.
    "additional information": CanonicalSection.ENDNOTE,
    "additional information and declarations": CanonicalSection.ENDNOTE,
    "associated content": CanonicalSection.ENDNOTE,
    # The American Psychological Association asks for this part of the methods. It says
    # where the data, materials and code are. "Transparency" alone heads end notes.
    "transparency and openness": CanonicalSection.OPEN_DATA,
    "transparency and openness statement": CanonicalSection.OPEN_DATA,
    "transparency and openness statements": CanonicalSection.OPEN_DATA,
    "openness and transparency": CanonicalSection.OPEN_DATA,
    "openness and transparency statement": CanonicalSection.OPEN_DATA,
    "study area": CanonicalSection.METHODS,
    "study areas": CanonicalSection.METHODS,
    "study site": CanonicalSection.METHODS,
    "study sites": CanonicalSection.METHODS,
}
# What stays of a number or a bullet, and a colon: "2 | Study Area", "3) Case report:", "■ NOTES".
_NUMBER_REST = " |)■:"
# The subject of a disclosure matters. Match these labels in full so a
# topical heading such as "Attitudes toward AI disclosure" stays eligible
# for body classification.
_ALIAS_EXACT_LOOKUP.update(
    {
        "grant disclosure": CanonicalSection.FUNDING,
        "grant disclosures": CanonicalSection.FUNDING,
        "ai disclosure": CanonicalSection.ENDNOTE,
        "generative ai disclosure": CanonicalSection.ENDNOTE,
        "use of ai disclosure": CanonicalSection.ENDNOTE,
        "artificial intelligence disclosure": CanonicalSection.ENDNOTE,
    }
)

# A statement on the use of AI, in the words of many journals: "Generative AI
# statement", "AI Use Declaration", "Declaration of generative AI and AI-assisted
# technologies in the writing process". It is end matter. A topic ("Attitudes
# toward AI use", "Use of AI tools") does not match.
_AI = r"(?:generative )?(?:ai|artificial intelligence)(?: \(ai\))?"
_AI_STATEMENT_RE = re.compile(
    rf"(?:declaration|disclosure|statement)s? (?:of|on|about|regarding)(?: the)?(?: use of)? {_AI}\b.*"
    rf"|{_AI}(?:[-‐‑ ]assisted (?:tools|technologies))?(?: use)?"
    r" (?:statement|declaration|disclosure)(?: statement)?"
    r"|generative ai use"
    rf"|use of {_AI}(?: tools| technologies)? in .*\b(?:manuscript|writing)\b.*"
)

_AI_STATEMENT_WORD_RE = re.compile(r"statement|declaration|manuscript|writing process")

# The main part of a case report.
_CASE_REPORT_RE = re.compile(
    r"(?:clinical )?case (?:report|presentation|description)s?"
    r"|(?:report|presentation|description) of (?:the |a )?(?:clinical )?cases?"
    r"|caso cl[ií]nico|cas clinique|fallbericht|(?:relato|reporte) del? caso|relato do caso"
    r"|(?:presentaci[oó]n|descripci[oó]n) del caso|pr[eé]sentation du cas"
)

# How a letter opens.
_SALUTATION_RE = re.compile(
    r"(?:dear (?:sirs?|madam|sir or madam|editors?(?:[- ]in[- ]chief)?)|to the editors?|sirs?)"
    r"\s*[,:;!–—-]*"
)


def is_ai_statement(header_text: str) -> bool:
    """Whether a heading opens a statement on the use of AI."""
    return _AI_STATEMENT_RE.fullmatch(normalize_text(header_text)) is not None


def may_be_ai_topic(header_text: str) -> bool:
    """Whether a heading typed as a statement on the use of AI can be a topic as
    well ("Generative AI use" among the measures of a survey)."""
    return (
        is_ai_statement(header_text)
        and _AI_STATEMENT_WORD_RE.search(normalize_text(header_text)) is None
    )


def type_case_reports(sections: Iterable[PaperSection]) -> None:
    """Type "Case report" below the abstract or introduction as methods, as PubMed does.

    Above a title "CASE REPORT" is the kind of article.
    """
    opening = (CanonicalSection.ABSTRACT, CanonicalSection.KEYWORDS, CanonicalSection.INTRODUCTION)
    text_began = False
    for section in sections:
        header = normalize_text(section.header or "").strip(_NUMBER_REST)
        if (
            text_began
            and section.level > 0
            and section.section_type != CanonicalSection.ABSTRACT
            and _CASE_REPORT_RE.fullmatch(header)
        ):
            section.section_type = CanonicalSection.METHODS
            section.classification_source, section.classification_score = "exact_alias", 1.0
        text_began = text_began or section.section_type in opening


def is_salutation(header_text: str) -> bool:
    """Whether a heading is the salutation of a letter ("Dear Editor,")."""
    return _SALUTATION_RE.fullmatch(normalize_text(header_text)) is not None


# Some topics share the classifier's vocabulary with interest declarations.
# Retain an explicit reference to interests even under one of these headings.
_DISCLOSURE_TOPIC = re.compile(
    r"\bself[-\s]disclosur|^theme\b.*\bdisclosur|"
    r"\bcompeting (?:explanations?|hypotheses|theories|models?|risks?)\b",
    re.IGNORECASE,
)


def _build_alias_substring_re() -> re.Pattern[str]:
    pairs: list[tuple[str, CanonicalSection]] = []
    for section, aliases in CANONICAL_SECTION_ALIASES.items():
        for alias in aliases:
            pairs.append((alias, section))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    pattern = "|".join(rf"\b{re.escape(alias)}\b" for alias, _ in pairs)
    return re.compile(pattern)


_ALIAS_SUBSTRING_RE = _build_alias_substring_re()
_ALIAS_TO_SECTION: dict[str, CanonicalSection] = {
    alias: section for section, aliases in CANONICAL_SECTION_ALIASES.items() for alias in aliases
}


_LLM_KEY_DECORATION_RE = re.compile(r"^[^A-Za-z_]+|[^A-Za-z0-9_]+$")


def _sanitize_llm_keys(data: object) -> object:
    """Strip stray non-word decoration from dict keys emitted by reasoning models.

    GPT-5-class models occasionally produce keys like ``<header`` or ``header>``
    (Harmony channel-tag leakage or prompt-mirroring). Without sanitization the
    pydantic field lookup misses and the whole LLM response is discarded.
    """
    if not isinstance(data, dict):
        return data
    cleaned: dict = {}
    for k, v in data.items():
        if isinstance(k, str):
            new_k = _LLM_KEY_DECORATION_RE.sub("", k)
            cleaned[new_k or k] = v
        else:
            cleaned[k] = v
    return cleaned


class SectionClassification(BaseModel):
    """One source header paired with its canonical section classification."""

    nuextract_policy: ClassVar[NuExtractSchemaPolicy] = NuExtractSchemaPolicy(
        semantics={"header": "verbatim-string"},
        choices={"section_type": tuple(value for value, _ in _LLM_SECTION_TYPE_DESCRIPTIONS)},
    )

    header: str = Field(description="The original header text")
    section_type: str = Field(description=_llm_section_type_field_description())

    _sanitize = model_validator(mode="before")(_sanitize_llm_keys)


class SectionClassificationResult(BaseModel):
    """Structured result for a batch of section headers."""

    nuextract_policy: ClassVar[NuExtractSchemaPolicy] = NuExtractSchemaPolicy()

    classifications: list[SectionClassification] = Field(
        description="List of classified section headers"
    )

    _sanitize = model_validator(mode="before")(_sanitize_llm_keys)


# A word-boundary substring alias hit is trusted outright only when the alias
# accounts for at least this fraction of the (normalized) header — e.g.
# "materials and methods section" (0.72) is trusted, "limitations of existing
# theories" (0.34) is not and must be confirmed by the model/LLM.
_SUBSTRING_TRUST_COVERAGE = 0.6
# Score assigned when an untrusted alias hit is used as the last-resort
# fallback after the model/LLM returned UNKNOWN.
_ALIAS_PRIOR_SCORE = 0.6


def _classify_lookup_full(header_text: str) -> tuple[CanonicalSection, float, bool]:
    """Alias lookup returning ``(section, score, trusted)``.

    Exact matches are trusted at 1.0. Word-boundary substring matches score
    0.95 but are only *trusted* when the alias covers most of the header
    (``_SUBSTRING_TRUST_COVERAGE``); generic one-word aliases ("model",
    "limitations") inside longer headers are returned untrusted so the
    caller can confirm them with the trained model / LLM. Coverage counts
    every hit of the chosen type: "ethics approval and consent to
    participate" is covered by "ethics" and "consent to participate" together.
    """
    header = header_text.lower()  # defensive: never trust the caller to normalize

    # Direct Lookup (O(1) via precomputed reverse dict)
    exact = _ALIAS_EXACT_LOOKUP.get(header) or _WHOLE_HEADINGS.get(header.strip(_NUMBER_REST))
    if exact is not None:
        return exact, 1.0, True
    if _AI_STATEMENT_RE.fullmatch(header):
        return CanonicalSection.ENDNOTE, 1.0, True

    # Word-boundary Substring Lookup — longest match wins to avoid short
    # aliases (e.g. "model") stealing headers from longer, more
    # specific aliases (e.g. "statistical methods").
    # Uses \b word boundaries to prevent partial-word matches
    # (e.g. "preferences" must not match the "references" alias).
    best: tuple[CanonicalSection, int] | None = None
    covered: dict[CanonicalSection, int] = {}
    for m in _ALIAS_SUBSTRING_RE.finditer(header):
        alias = m.group(0)
        section = _ALIAS_TO_SECTION.get(alias)
        if section is None:
            continue
        # finditer hits never overlap, so their lengths add up.
        covered[section] = covered.get(section, 0) + len(alias)
        if best is None or len(alias) > best[1]:
            best = (section, len(alias))

    if best is not None:
        coverage = covered[best[0]] / max(len(header), 1)
        return best[0], 0.95, coverage >= _SUBSTRING_TRUST_COVERAGE

    return CanonicalSection.UNKNOWN, 0.0, False


def _classify_lookup(header_text: str) -> tuple[CanonicalSection, float]:
    """Exact or substring alias match; substring hits score 0.95.

    Lookup-only contract used by the sync/no_llm path — trust semantics are
    intentionally ignored here (no model to confirm against).
    """
    section, score, _trusted = _classify_lookup_full(header_text)
    return section, score


def _fitting_spans(lines: list[str], limit_of: Callable[[str], int]) -> list[tuple[int, int]]:
    """Split *lines* into consecutive ``(start, stop)`` runs whose joined text
    *limit_of* keeps whole. A line too long even alone gets a run of its own."""
    spans: list[tuple[int, int]] = []
    start = 0
    for end in range(1, len(lines)):
        run = "\n".join(lines[start : end + 1])
        if limit_of(run) < len(run):
            spans.append((start, end))
            start = end
    spans.append((start, len(lines)))
    return spans


async def _classify_llm_batch(
    header_texts: list[str],
    body_snippets: list[str] | None = None,
    llm_client: LlmClient | None = None,
    scope_context: list[str | None] | None = None,
    *,
    settings: GlobalSettings | None = None,
    degradation_warnings: list[ProcessingWarning] | None = None,
) -> list[tuple[CanonicalSection, float]]:
    """Use LLM to classify unknown section headers in a single batch call.

    A list too long for one prompt (``LLM_MAX_INPUT_CHARS``, the server's
    context window) is classified in several calls, one per part that fits.

    Args:
        header_texts: Section headers to classify.
        body_snippets: Optional body text snippets (one per header) to provide
            additional context for ambiguous headers. Truncated to first 200 chars.
        llm_client: Optional pre-existing LlmClient to reuse. If None, creates
            a temporary one (legacy behaviour).
        scope_context: Optional per-header study-marker labels (parallel list,
            ``None`` outside any scope). Adds one terse context line per scope
            just above the section list; with no labels the prompt is
            byte-identical to the scopeless one. The marker regex — not the
            LLM — stays the sole authority on scope boundaries.
    """
    if not header_texts:
        return []

    from bibr.clients.llm import LLMClient, _task_max_tokens

    effective = settings if settings is not None else snapshot_settings()
    owns_client = llm_client is None
    if owns_client:
        llm_client = LLMClient(settings=effective)
    assert llm_client is not None  # noqa: S101 — owns_client branch sets it

    try:
        # Build the section block with optional body snippets for context.
        # Plain numbered format (no brackets/colons) avoids tempting reasoning
        # models into echoing decorated JSON keys in the response.
        lines = []
        for i, text in enumerate(header_texts):
            line = f"{i + 1}. {text}"
            if body_snippets and i < len(body_snippets) and body_snippets[i]:
                snippet = body_snippets[i][:500].replace("\n", " ").strip()
                if snippet:
                    line += f" — opening text: {snippet}..."
            lines.append(line)
        sections_block = "\n".join(lines)

        # A list longer than LLM_MAX_INPUT_CHARS or the server's context window
        # goes out in several calls. Sent whole, the 80 headings of one paper
        # made a 17,332-token prompt that a 16,384-token Ollama rejected.
        max_tokens = _task_max_tokens(effective, effective.llm.section_max_tokens)
        if isinstance(llm_client, LLMClient):
            await llm_client.ensure_server_context()
            client = llm_client

            def limit_of(text: str) -> int:
                return client.input_limit(text, max_tokens=max_tokens)

        else:

            def limit_of(text: str) -> int:
                return min(len(text), effective.llm.max_input_chars)

        if len(lines) > 1 and limit_of(sections_block) < len(sections_block):
            results: list[tuple[CanonicalSection, float]] = []
            for start, stop in _fitting_spans(lines, limit_of):
                results += await _classify_llm_batch(
                    header_texts[start:stop],
                    body_snippets[start:stop] if body_snippets else None,
                    llm_client,
                    scope_context[start:stop] if scope_context else None,
                    settings=effective,
                    degradation_warnings=degradation_warnings,
                )
            return results

        body_instruction = ""
        if body_snippets:
            body_instruction = (
                "\nUse the opening-text snippet to help disambiguate headers "
                "that could belong to multiple section types.\n"
            )

        # One terse line per study scope ("Headers 3..6 are inside 'Study 2'
        # of a multi-study paper."). Empty when no headers carry a scope label
        # — keeps the prompt byte-identical to the scopeless one. Placed just
        # above the section list (not at the front) so the static instruction
        # stays a byte-identical leading prefix across calls — local MLX
        # runtimes reuse cached prefill for it (radix prefix cache).
        scope_block = ""
        if scope_context:
            spans: dict[str, list[int]] = {}
            for i, label in enumerate(scope_context[: len(header_texts)]):
                if label:
                    spans.setdefault(label, [i, i])[1] = i
            if spans:
                scope_lines = [
                    f"Headers {lo + 1}..{hi + 1} are inside '{label}' of a multi-study paper."
                    for label, (lo, hi) in spans.items()
                ]
                scope_block = "\n".join(scope_lines) + "\n\n"

        instructions = f"""Classify each section header into a canonical section type for a scientific paper.

Valid section types:
{_llm_section_type_prompt_block()}
{body_instruction}
"""
        document = f"""{scope_block}Sections to classify:
{sections_block}
"""

        from bibr.clients.prompts import part

        result = await llm_client.invoke_structured(
            SectionClassificationResult,
            [
                {
                    "role": "user",
                    "content": [
                        part(instructions, cache=True, nuextract_role="instructions"),
                        part(document, nuextract_role="document"),
                    ],
                }
            ],
            "You are a scientific paper section classifier.",
            label="section_classifier",
            max_tokens=max_tokens,
        )

        classifications = result.classifications
        results = []
        # Map LLM results back to their inputs. Position alone was trusted
        # here, so a short or reordered response shifted every classification
        # after the first omission onto the wrong header — silently, and for
        # the rest of the document. The response echoes each header, so verify
        # the echo before trusting the position.
        normalized = [_normalize_header_echo(text) for text in header_texts]
        # Models that don't echo (empty header field) keep the old positional
        # mapping, but only when the count also matches exactly.
        positional_ok = len(classifications) == len(header_texts) and all(
            not _normalize_header_echo(cls.header)
            or _normalize_header_echo(cls.header) == normalized[idx]
            for idx, cls in enumerate(classifications)
        )
        llm_map = {}
        if positional_ok:
            for idx, cls in enumerate(classifications):
                llm_map[idx] = cls.section_type
        else:
            logger.warning(
                "LLM section classification did not line up with its input "
                "(%d classifications for %d headers); matching on echoed header text",
                len(classifications),
                len(header_texts),
            )
            by_text: dict[str, list[int]] = {}
            for i, text in enumerate(normalized):
                by_text.setdefault(text, []).append(i)
            for cls in classifications:
                echoed = _normalize_header_echo(cls.header)
                # Unmatched classifications are dropped rather than assigned to
                # the next free slot: an unplaceable label is no evidence about
                # any particular header, and those headers fall through to
                # ``unknown`` below.
                for i in by_text.get(echoed, ()):
                    if i not in llm_map:
                        llm_map[i] = cls.section_type
                        break

        for i, _text in enumerate(header_texts):
            section_val = llm_map.get(i, "unknown")
            if section_val in _VALID_SECTION_VALUES:
                canon = CanonicalSection(section_val)
                # LLM-returned "unknown" is no more confident than a lookup miss.
                score = (
                    effective.layout.section_classification_score
                    if canon != CanonicalSection.UNKNOWN
                    else 0.0
                )
                results.append((canon, score))
            else:
                results.append((CanonicalSection.UNKNOWN, 0.0))

        return results

    except ProcessingError:
        raise
    except Exception as e:
        from bibr.clients.llm import llm_failure_code

        logger.warning("LLM section classification failed: %s", e)
        if degradation_warnings is not None:
            degradation_warnings.append(
                ProcessingWarning(
                    WarningCode.SECTION_CLASSIFIER_LLM_FAILED,
                    f"{llm_failure_code(e)}: {len(header_texts)} header(s) were not classified",
                )
            )
        return [(CanonicalSection.UNKNOWN, 0.0)] * len(header_texts)
    finally:
        if owns_client and llm_client is not None:
            await llm_client.close()


def classify_header(header_text: str) -> tuple[CanonicalSection, float]:
    """Classify a single header using lookup only (sync convenience function).

    For headers that don't match lookup, returns UNKNOWN.
    Use classify_headers_batch for LLM fallback on unknowns.
    """
    clean_text = normalize_text(header_text)
    return _classify_lookup(clean_text)


async def classify_headers_batch_async(
    header_texts: list[str],
    body_snippets: list[str] | None = None,
    llm_client: LlmClient | None = None,
    scope_context: list[str | None] | None = None,
    *,
    classifier_resources: ClassifierResources | None = None,
    settings: GlobalSettings | None = None,
    degradation_warnings: list[ProcessingWarning] | None = None,
) -> list[tuple[CanonicalSection, float, bool | None, str | None]]:
    """Classify multiple headers efficiently (async version with model fallback).

    Pipeline (per header):
      1. Fast alias lookup — trusted exact/word-boundary aliases bypass both
         the trained model and the LLM.
      2. For lookup misses: if ``Settings.ml.section_classifier_model_id`` is
         set, route through the trained MiniLM classifier (which also predicts
         ``is_top_level``). Otherwise fall through to the LLM.

    Returns a list of ``(canonical, score, is_top_level, source)`` tuples,
    parallel to ``header_texts``. ``is_top_level`` is ``True``/``False`` only
    when the trained model produced it; ``None`` for alias-lookup hits and the
    LLM path. ``source`` names the tier that produced the decision
    ("exact_alias", "substring_alias", "model", "llm", "alias_prior") or
    ``None`` when the result is UNKNOWN.

    Args:
        header_texts: Section headers to classify, in document order — the
            order is used to derive each header's document-context (relative
            position, previous/next heading) for the trained-model path.
        body_snippets: Optional body text snippets (one per header, parallel
            list) passed to the trained model / LLM for ambiguous headers.
        llm_client: Optional pre-existing LlmClient to reuse for the LLM path.
        scope_context: Optional study-marker labels (one per header, parallel
            list; ``None`` outside any scope). Forwarded to the LLM fallback
            as terse per-scope prompt context — the trained-model path
            ignores it.
    """
    effective = settings if settings is not None else snapshot_settings()
    explicit_runtime = classifier_resources is not None or settings is not None
    # A standard run asks no LLM: the trained model and the alias table decide.
    llm_tier = not is_skipped(llm_client)
    n = len(header_texts)
    results: list[tuple[CanonicalSection, float, bool | None, str | None] | None] = [None] * n
    # Maintain three distinct heading representations per section:
    # 1. Original printed heading (header_texts[i]): provenance, display,
    #    author-metadata, date/version furniture, and disclosure-topic checks.
    # 2. Whitespace-cleaned raw heading (cleaned_raw_headers[i]): preserves
    #    case, digits, and periods while stripping control characters and
    #    collapsing tracked single letters ("A B S T R A C T" -> "ABSTRACT").
    #    Fed to raw-heading models (v7) and LLM prompts.
    # 3. Normalized heading (clean_text): lowercased with digits/periods
    #    stripped for exact/substring alias lookup, alias_priors, and
    #    normalized-model bundles (v5/v6).
    cleaned_raw_headers = [clean_raw_heading(text) for text in header_texts]
    unknown_indices: list[int] = []
    unknown_clean_texts: list[str] = []
    unknown_raw_texts: list[str] = []
    unknown_bodies: list[str] = []
    unknown_scopes: list[str | None] = []
    # Whitespace-cleaned raw neighbor headers and relative position, one per
    # unknown — consumed by the trained-model path and its composite dedup key.
    unknown_prev: list[str] = []
    unknown_next: list[str] = []
    unknown_relpos: list[float] = []
    # Untrusted alias hits (generic alias inside a longer header): fallback
    # prior per normalized header text, applied only when model+LLM leave a
    # non-confident UNKNOWN.
    alias_priors: dict[str, CanonicalSection] = {}

    for i, text in enumerate(header_texts):
        clean_text = normalize_text(text)
        raw_text = cleaned_raw_headers[i]
        if is_author_metadata_heading(text):
            # A block of author metadata ("Correspondence to", "Author details",
            # "ORCID iDs") is a note about the authors: not body text and not an
            # acknowledgment. The heading alone decides it, like an alias hit.
            # Front matter still vetoes it as a title seed by the furniture list.
            results[i] = (CanonicalSection.FOOTNOTE, 1.0, None, "exact_alias")
            continue
        if (
            is_exact_front_matter_furniture(clean_text)
            or is_section_furniture_heading(text)
            or is_section_container_heading(clean_text)
        ):
            # Printed page furniture ("OPEN ACCESS", "SHORT COMMUNICATION",
            # "Check for updates"), cover-sheet labels ("Word count") and
            # container headings ("Declarations", "Research in context").
            # There is no vocabulary member for them, so the model/LLM tiers
            # are forced to guess and confidently answer TITLE or an IMRaD
            # type — which then seeds a false front-matter record or anchors
            # the body. UNKNOWN is the honest answer and still reaches front
            # matter, where ``_is_false_title_seed`` vetoes furniture by the
            # same list.
            results[i] = (CanonicalSection.UNKNOWN, 0.0, None, None)
            continue
        section, score, trusted = _classify_lookup_full(clean_text)
        if section != CanonicalSection.UNKNOWN and trusted:
            # Trusted alias — bypass both trained model and LLM. Score 1.0 is an
            # exact table hit; 0.95 is a trusted word-boundary substring match.
            source = "exact_alias" if score >= 1.0 else "substring_alias"
            results[i] = (section, float(score), None, source)
        else:
            if clean_text:
                if section != CanonicalSection.UNKNOWN:
                    alias_priors[clean_text] = section
                unknown_indices.append(i)
                unknown_clean_texts.append(clean_text)
                unknown_raw_texts.append(raw_text or clean_text)
                unknown_bodies.append(
                    body_snippets[i] if body_snippets and i < len(body_snippets) else ""
                )
                unknown_scopes.append(
                    scope_context[i] if scope_context and i < len(scope_context) else None
                )
                unknown_prev.append(cleaned_raw_headers[i - 1] if i > 0 else "")
                unknown_next.append(cleaned_raw_headers[i + 1] if i < n - 1 else "")
                unknown_relpos.append(i / max(n - 1, 1))
            else:
                results[i] = (CanonicalSection.UNKNOWN, 0.0, None, None)

    if unknown_indices:
        model: SectionClassifier | None = None
        trained_available = classifier_resources is not None
        if not trained_available:
            model = (
                await _get_trained_model_async(effective)
                if settings is not None
                else await _get_trained_model_async()
            )
            trained_available = model is not None
            if not trained_available and effective.ml.section_classifier_model_id:
                _note_section_classifier_degraded(degradation_warnings, llm_tier=llm_tier)
        if trained_available:
            if (
                classifier_resources is not None
                and not getattr(classifier_resources, "started", True)
                and callable(getattr(classifier_resources, "start", None))
            ):
                await classifier_resources.start()
            heading_form = _active_heading_form(
                model,
                classifier_resources=classifier_resources,
                settings=effective,
            )
            unknown_model_headings = (
                unknown_raw_texts if heading_form == "raw" else unknown_clean_texts
            )
            # Composite dedup key matching every field consumed by
            # _build_input_text (heading, prev/next heading, position bucket,
            # and the 1,500-char body slice) so identically worded headings with
            # distinct bodies or contexts never collapse onto one prediction.
            trained_keys = [
                (h, p, nx, _position_bucket(rp), body[:1500])
                for h, p, nx, rp, body in zip(
                    unknown_model_headings,
                    unknown_prev,
                    unknown_next,
                    unknown_relpos,
                    unknown_bodies,
                    strict=True,
                )
            ]
            first_idx_for_key: dict[tuple[str, str, str, str, str], int] = {}
            for local_idx, key in enumerate(trained_keys):
                first_idx_for_key.setdefault(key, local_idx)
            unique_keys = list(first_idx_for_key.keys())

            items = [
                HeaderContext(
                    heading=unknown_model_headings[li],
                    body=unknown_bodies[li],
                    relative_position=unknown_relpos[li],
                    prev_heading=unknown_prev[li],
                    next_heading=unknown_next[li],
                )
                for li in (first_idx_for_key[k] for k in unique_keys)
            ]
            try:
                if explicit_runtime:
                    trained_results = await _classify_trained_batch(
                        items,
                        classifier_resources=classifier_resources,
                        settings=effective,
                    )
                else:
                    trained_results = await _classify_trained_batch(items)
            except ModelOverrideError:
                raise  # an overridden classifier that cannot be used stops the run
            except Exception as exc:  # noqa: BLE001 - trained inference is an optional tier
                logger.warning(
                    "Trained section classifier inference failed (%s); "
                    "falling back to alias/LLM classification",
                    type(exc).__name__,
                )
                _note_section_classifier_degraded(degradation_warnings, llm_tier=llm_tier)
                # An overridden classifier's error is recorded on the paper too, and
                # several papers in a row stop the run (bibr.utils.model_overrides).
                override_warning = note_inference_failure(
                    effective, "ML_SECTION_CLASSIFIER_MODEL_ID", exc
                )
                if override_warning is not None:
                    _note_once(degradation_warnings, override_warning)
                trained_results = []
            else:
                note_inference_success(effective, "ML_SECTION_CLASSIFIER_MODEL_ID")
            if len(trained_results) != len(unique_keys):
                logger.warning(
                    "Trained section classifier returned %d predictions for %d headers; "
                    "falling back to the LLM tier",
                    len(trained_results),
                    len(unique_keys),
                )
                if effective.ml.section_classifier_model_id:
                    _note_section_classifier_degraded(degradation_warnings, llm_tier=llm_tier)
                trained_results = [(CanonicalSection.UNKNOWN, 0.0, None)] * len(unique_keys)
            trained_by_key: dict[
                tuple[str, str, str, str, str],
                tuple[CanonicalSection, float, bool | None, str | None],
            ] = {
                key: (
                    *trained_results[j],
                    "model" if trained_results[j][0] != CanonicalSection.UNKNOWN else None,
                )
                for j, key in enumerate(unique_keys)
            }
            per_unknown: list[tuple[CanonicalSection, float, bool | None, str | None]] = [
                trained_by_key[key] for key in trained_keys
            ]

            # Escalate uncertain UNKNOWN predictions (below-threshold collapses
            # or low-confidence unknown) to the LLM tier, while keeping trusted
            # high-confidence 'unknown' predictions intact.
            if effective.ml.section_classifier_llm_escalation and llm_tier:
                esc_indices = [
                    li
                    for li, (canon, score, is_top, _src) in enumerate(per_unknown)
                    if canon == CanonicalSection.UNKNOWN
                    and not _is_confident_unknown(canon, score, is_top)
                ]
                n_collapsed = sum(
                    1
                    for li in esc_indices
                    if _collapsed_below_threshold(per_unknown[li][0], per_unknown[li][2])
                )
                n_confident_unknown = sum(
                    1
                    for canon, score, is_top, _src in per_unknown
                    if _is_confident_unknown(canon, score, is_top)
                )
                logger.debug(
                    "Section LLM escalation: %d escalating (%d collapsed below threshold), "
                    "%d confident unknown kept",
                    len(esc_indices),
                    n_collapsed,
                    n_confident_unknown,
                )
                if esc_indices:
                    # Dedupe on the full LLM-visible context (raw heading,
                    # rendered body snippet, and study scope) so identically
                    # worded headings with different bodies/scopes stay distinct.
                    esc_key_for_li = {
                        li: (
                            unknown_raw_texts[li],
                            _llm_body_snippet_key(unknown_bodies[li]),
                            unknown_scopes[li],
                        )
                        for li in esc_indices
                    }
                    first_li_for_esc_key: dict[tuple[str, str, str | None], int] = {}
                    for li in esc_indices:
                        first_li_for_esc_key.setdefault(esc_key_for_li[li], li)
                    unique_esc_keys = list(first_li_for_esc_key.keys())
                    esc_texts = [
                        unknown_raw_texts[first_li_for_esc_key[k]] for k in unique_esc_keys
                    ]
                    esc_bodies = [unknown_bodies[first_li_for_esc_key[k]] for k in unique_esc_keys]
                    esc_scopes = [unknown_scopes[first_li_for_esc_key[k]] for k in unique_esc_keys]
                    scope_kwargs: dict = {"scope_context": esc_scopes} if any(esc_scopes) else {}
                    llm_kwargs = {
                        "body_snippets": esc_bodies if any(esc_bodies) else None,
                        "llm_client": llm_client,
                        **scope_kwargs,
                    }
                    if explicit_runtime:
                        llm_kwargs["settings"] = effective
                    if degradation_warnings is not None:
                        llm_kwargs["degradation_warnings"] = degradation_warnings
                    llm_results = await _classify_llm_batch(esc_texts, **llm_kwargs)
                    esc_result_map = dict(zip(unique_esc_keys, llm_results, strict=True))
                    for li in esc_indices:
                        canon, score = esc_result_map[esc_key_for_li[li]]
                        if canon != CanonicalSection.UNKNOWN:
                            # Preserve the model's hierarchy prediction (including
                            # explicit False) when the LLM replaces only the type.
                            existing_is_top = per_unknown[li][2]
                            per_unknown[li] = (canon, score, existing_is_top, "llm")

            # Last-resort fallback: model and LLM left a non-confident UNKNOWN,
            # and the normalized header contained an untrusted alias. Confident
            # 'unknown' verdicts are never overwritten by the 0.6 prior.
            for li in range(len(unknown_indices)):
                canon, score, existing_is_top, _src = per_unknown[li]
                if canon != CanonicalSection.UNKNOWN or _is_confident_unknown(
                    canon, score, existing_is_top
                ):
                    continue
                prior = alias_priors.get(unknown_clean_texts[li])
                if prior is not None:
                    per_unknown[li] = (prior, _ALIAS_PRIOR_SCORE, existing_is_top, "alias_prior")

            for idx, pred in zip(unknown_indices, per_unknown, strict=True):
                results[idx] = pred
        else:
            # Model-unavailable LLM path: preserve distinct body snippet and
            # study scope per heading so repeated headers in different contexts
            # do not collapse onto the first occurrence.
            llm_keys = [
                (raw_t, _llm_body_snippet_key(body), scope)
                for raw_t, body, scope in zip(
                    unknown_raw_texts, unknown_bodies, unknown_scopes, strict=True
                )
            ]
            first_li_for_llm_key: dict[tuple[str, str, str | None], int] = {}
            for li, llm_key in enumerate(llm_keys):
                first_li_for_llm_key.setdefault(llm_key, li)
            unique_llm_keys = list(first_li_for_llm_key.keys())
            unique_texts = [unknown_raw_texts[first_li_for_llm_key[k]] for k in unique_llm_keys]
            unique_bodies = [unknown_bodies[first_li_for_llm_key[k]] for k in unique_llm_keys]
            unique_scopes = [unknown_scopes[first_li_for_llm_key[k]] for k in unique_llm_keys]

            # scope_context is only passed when at least one header carries a
            # study-marker label — the no-marker call stays identical to the
            # scopeless one.
            scope_kwargs = {"scope_context": unique_scopes} if any(unique_scopes) else {}
            llm_kwargs = {
                "body_snippets": unique_bodies if any(unique_bodies) else None,
                "llm_client": llm_client,
                **scope_kwargs,
            }
            if explicit_runtime:
                llm_kwargs["settings"] = effective
            if degradation_warnings is not None:
                llm_kwargs["degradation_warnings"] = degradation_warnings
            if llm_tier:
                llm_results_unique = await _classify_llm_batch(unique_texts, **llm_kwargs)
            else:
                # No trained model and no LLM: the alias prior below is all there is.
                # A configured model that did not answer was recorded above.
                if not effective.ml.section_classifier_model_id:
                    _note_once(degradation_warnings, SECTION_CLASSIFIER_DEGRADED_STANDARD_WARNING)
                llm_results_unique = [(CanonicalSection.UNKNOWN, 0.0)] * len(unique_llm_keys)
            unique_map_by_key = {
                llm_key: (canon, score, None, "llm" if canon != CanonicalSection.UNKNOWN else None)
                for llm_key, (canon, score) in zip(unique_llm_keys, llm_results_unique, strict=True)
            }

            for li, (idx, llm_key) in enumerate(zip(unknown_indices, llm_keys, strict=True)):
                pred = unique_map_by_key[llm_key]
                if pred[0] == CanonicalSection.UNKNOWN:
                    prior = alias_priors.get(unknown_clean_texts[li])
                    if prior is not None:
                        pred = (prior, _ALIAS_PRIOR_SCORE, None, "alias_prior")
                results[idx] = pred

    for i, result in enumerate(results):
        if result is not None and result[0] == CanonicalSection.COI:
            header = header_texts[i]
            if _DISCLOSURE_TOPIC.search(header) and "interest" not in header.casefold():
                results[i] = (CanonicalSection.UNKNOWN, 0.0, None, None)

    # All slots are filled by this point — either by lookup, the trained model,
    # the LLM, or the empty-string short-circuit. mypy can't see that, so the
    # cast keeps the typed return clean.
    return [r if r is not None else (CanonicalSection.UNKNOWN, 0.0, None, None) for r in results]


def classify_headers_batch(
    header_texts: list[str],
) -> list[tuple[CanonicalSection, float]]:
    """Classify multiple headers (sync wrapper).

    Uses lookup only — no LLM fallback. For LLM fallback, use
    classify_headers_batch_async.
    """
    results = []
    for text in header_texts:
        clean_text = normalize_text(text)
        if is_author_metadata_heading(text):
            results.append((CanonicalSection.FOOTNOTE, 1.0))
            continue
        if is_section_furniture_heading(text) or is_section_container_heading(clean_text):
            results.append((CanonicalSection.UNKNOWN, 0.0))
            continue
        results.append(_classify_lookup(clean_text))
    return results

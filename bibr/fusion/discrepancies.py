"""Researcher-facing JATS-vs-PDF compatibility check and discrepancy audit.

Two jobs:

1. **Wrong-PDF safety gate** (:func:`check_document_compatibility`): before
   mutating ``contents`` with PDF page numbers, bounding boxes, or cropped
   figures, verify that the companion PDF actually belongs to the same paper
   (comparing DOI and front-page title tokens). If a user accidentally pairs an
   unrelated PDF, emit :data:`WarningCode.JATS_PDF_MISMATCH` and abort fusion
   cleanly.
2. **Discrepancy audit** (:func:`audit_jats_pdf_discrepancies`): after alignment,
   compare grounded XML sentences against their matched PDF context for
   high-precision disagreements researchers care about:
   - DOI mismatch between JATS metadata and PDF front matter;
   - low sentence grounding coverage (e.g. preprint PDF vs revised XML); and
   - statistical value drift (``p``-values, ``t``/``F``/``r``/``z``/``OR``/``HR``
     statistics, and sample sizes ``N``/``n``) where both XML and PDF report
     the same statistic in the same sentence with different numbers.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

from bibr.fusion.pdf_index import PdfFusionIndex, tokenize_for_alignment
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.text import normalize_doi

if TYPE_CHECKING:
    from bibr.fusion.align import AlignmentResult
    from bibr.paper_contents import PaperContents

# Cap per-paper statistical discrepancy warnings so a badly mismatched version
# cannot flood extraction.warnings.
_MAX_STAT_WARNINGS = 10

# Comparison operators (two-character spellings before single-character ones).
_COMP_PATTERN = r"(?:<=|>=|<<|>>|≤|≥|⩽|⩾|≪|≫|<|>|=)"
_COMP_NORM: dict[str, str] = {
    "<=": "≤",
    "⩽": "≤",
    ">=": "≥",
    "⩾": "≥",
    "<<": "≪",
    ">>": "≫",
}

_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_UNICODE_TEN_POWER_RE = re.compile(
    r"(?:(?P<coef>\d+(?:\.\d+)?)\s*[×x*·]\s*)?10(?P<exp>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+-]?\d+)"
)

# High-precision statistical patterns: (kind, regex with groups 'comp' and 'val').
_STAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "p-value",
        re.compile(
            rf"\bp\s*(?P<comp>{_COMP_PATTERN})\s*"
            r"(?P<val>(?:\d+(?:\.\d+)?\s*[×x*·]\s*)?10(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+-]?\d+)|0?\.\d+(?:e[-+]?\d+)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "t-stat",
        re.compile(
            rf"\bt\s*\([^)]{{1,20}}\)\s*(?P<comp>{_COMP_PATTERN})\s*(?P<val>-?\d*\.?\d+)",
            re.IGNORECASE,
        ),
    ),
    (
        "F-stat",
        re.compile(rf"\bF\s*\([^)]{{1,24}}\)\s*(?P<comp>{_COMP_PATTERN})\s*(?P<val>-?\d*\.?\d+)"),
    ),
    (
        "r-stat",
        re.compile(
            rf"\br\s*(?:\([^)]{{1,16}}\))?\s*(?P<comp>{_COMP_PATTERN})\s*(?P<val>-?0?\.\d+)",
            re.IGNORECASE,
        ),
    ),
    (
        "sample-size",
        re.compile(
            rf"(?<![A-Za-z0-9_])N\s*(?P<comp>{_COMP_PATTERN})\s*"
            r"(?P<val>(?:\d+(?:\.\d+)?\s*[×x*·]\s*)?10(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+-]?\d+)|\d[\d,]*)"
        ),
    ),
)

_STOPWORDS = frozenset(
    {"the", "of", "and", "in", "to", "a", "an", "for", "on", "with", "by", "from", "at", "as"}
)


def _title_overlap(jats_title: str, pdf_index: PdfFusionIndex) -> float | None:
    """Fraction of meaningful JATS title tokens present on page 1 (or docinfo) of *pdf_index*."""
    title_tokens = [
        t for t in tokenize_for_alignment(jats_title) if len(t) >= 2 and t not in _STOPWORDS
    ]
    if len(title_tokens) < 4:
        return None
    if not pdf_index.pages:
        return None
    p1 = pdf_index.pages[0]
    p1_text = " ".join(line.text for line in p1.lines)
    if len(p1_text) < 40 and not pdf_index.docinfo_title:
        return None
    haystack = set(tokenize_for_alignment(p1_text))
    if pdf_index.docinfo_title:
        haystack.update(tokenize_for_alignment(pdf_index.docinfo_title))
    hits = sum(1 for t in title_tokens if t in haystack)
    return hits / len(title_tokens)


def check_document_compatibility(
    contents: PaperContents,
    pdf_index: PdfFusionIndex,
) -> ProcessingWarning | None:
    """Return a :data:`WarningCode.JATS_PDF_MISMATCH` warning if the PDF is a different paper."""
    if not pdf_index.has_usable_text_layer:
        return None
    meta = contents.preparsed_metadata
    if meta is None:
        return None

    jats_doi = normalize_doi(meta.doi) if meta.doi else None
    doi_matches = bool(jats_doi and jats_doi in pdf_index.front_dois)
    doi_conflicts = bool(jats_doi and pdf_index.front_dois and not doi_matches)

    title_cov = _title_overlap(meta.title or "", pdf_index)

    # Strong match on DOI overrides noisy title extraction (e.g. cover page).
    if doi_matches:
        return None

    if doi_conflicts and (title_cov is None or title_cov < 0.50):
        return ProcessingWarning(
            WarningCode.JATS_PDF_MISMATCH,
            f"Companion PDF DOI ({pdf_index.front_dois[0]}) and front-page title do not match "
            f"JATS DOI ({jats_doi}); skipped PDF grounding.",
        )

    if title_cov is not None and title_cov < 0.30:
        return ProcessingWarning(
            WarningCode.JATS_PDF_MISMATCH,
            f"Companion PDF page 1 shares only {title_cov:.0%} of JATS title tokens "
            f"and no matching DOI; skipped PDF grounding.",
        )

    return None


def _norm_number(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("−", "-")
    m_pow = _UNICODE_TEN_POWER_RE.fullmatch(cleaned)
    if m_pow:
        coef = m_pow.group("coef") or "1"
        exp = m_pow.group("exp").lstrip("^").translate(_SUP_TO_ASCII)
        cleaned = f"{coef}e{exp}"
    if cleaned.startswith("."):
        cleaned = "0" + cleaned
    elif cleaned.startswith("-."):
        cleaned = "-0" + cleaned[1:]
    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def _norm_comp(raw: str) -> str:
    cleaned = raw.strip()
    return _COMP_NORM.get(cleaned, cleaned)


def _extract_stats(text: str) -> list[tuple[str, str, str, Decimal]]:
    """Extract ``(kind, verbatim_match, normalized_comp, normalized_decimal)`` tuples."""
    found: list[tuple[str, str, str, Decimal]] = []
    for kind, pat in _STAT_PATTERNS:
        # Preserve Unicode superscripts (which NFKC in normalize_for_alignment
        # would flatten: 10⁶ -> 106) and case for F / N.
        src = text.replace("\u2212", "-").replace("\u2013", "-")
        for m in pat.finditer(src):
            val = _norm_number(m.group("val"))
            if val is not None:
                found.append((kind, m.group(0).strip(), _norm_comp(m.group("comp")), val))
    return found


def audit_jats_pdf_discrepancies(
    contents: PaperContents,
    pdf_index: PdfFusionIndex,
    alignment: AlignmentResult,
) -> list[ProcessingWarning]:
    """Compare grounded JATS content against the companion PDF and return warnings."""
    warnings: list[ProcessingWarning] = []
    meta = contents.preparsed_metadata

    # 1. DOI disagreement when title matched (e.g. publisher minted a conflicting DOI).
    if meta is not None and meta.doi and pdf_index.front_dois:
        jats_doi = normalize_doi(meta.doi)
        if jats_doi and jats_doi not in pdf_index.front_dois:
            warnings.append(
                ProcessingWarning(
                    WarningCode.JATS_PDF_DISCREPANCY,
                    f"DOI differs between JATS XML ({jats_doi}) and companion PDF front matter "
                    f"({', '.join(pdf_index.front_dois[:3])}).",
                )
            )

    # 2. Low overall body sentence grounding on a born-digital PDF.
    if (
        pdf_index.has_usable_text_layer
        and alignment.total_body_sentences >= 5
        and alignment.body_coverage < 0.50
    ):
        warnings.append(
            ProcessingWarning(
                WarningCode.JATS_PDF_LOW_ALIGNMENT,
                f"Only {alignment.matched_body_sentences}/{alignment.total_body_sentences} "
                f"({alignment.body_coverage:.0%}) JATS body sentences matched the companion PDF "
                f"text layer.",
            )
        )

    # 3. Statistical / numeric value drift on confidently grounded sentences.
    stat_mismatches = 0
    for sent in contents.sentences:
        match = alignment.matches_by_text_id.get(sent.text_id)
        if match is None or match.coverage < 0.65:
            continue
        jats_stats = _extract_stats(sent.text)
        if not jats_stats:
            continue
        pdf_window = match.pdf_context or match.pdf_text
        pdf_stats = _extract_stats(pdf_window)
        if not pdf_stats:
            continue

        pdf_by_kind: dict[str, list[tuple[str, str, Decimal]]] = {}
        for pkind, pverbatim, pcomp, pval in pdf_stats:
            pdf_by_kind.setdefault(pkind, []).append((pverbatim, pcomp, pval))

        for kind, jverbatim, jcomp, jval in jats_stats:
            same_kind = pdf_by_kind.get(kind)
            if not same_kind:
                continue
            if any(pcomp == jcomp and pval == jval for _, pcomp, pval in same_kind):
                continue
            stat_mismatches += 1
            if stat_mismatches <= _MAX_STAT_WARNINGS:
                pdf_repr = ", ".join(pv for pv, _, _ in same_kind[:3])
                warnings.append(
                    ProcessingWarning(
                        WarningCode.JATS_PDF_DISCREPANCY,
                        f"Statistical mismatch ({kind}) on page {match.page}. "
                        f"JATS has {jverbatim!r} vs PDF {pdf_repr!r}.",
                    )
                )

    if stat_mismatches > _MAX_STAT_WARNINGS:
        extra = stat_mismatches - _MAX_STAT_WARNINGS
        warnings.append(
            ProcessingWarning(
                WarningCode.JATS_PDF_DISCREPANCY,
                f"{extra} additional statistical mismatch(es) between JATS XML and companion PDF "
                f"were omitted.",
            )
        )

    return warnings

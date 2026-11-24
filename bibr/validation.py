"""Shared typed validation issues emitted across pipeline stages."""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from rapidfuzz.distance import LCSseq

if TYPE_CHECKING:
    from bibr.models import PaperMetadata

_MAX_DIAGNOSTIC_LENGTH = 256
_GROUNDING_TOKEN_CONTAINMENT_MIN = 0.90
_SCRIPTIO_CONTINUA_RE = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f]"
)
_CONTINUA_CLASS = _SCRIPTIO_CONTINUA_RE.pattern
_CONTINUA_PIECE_RE = re.compile(rf"{_CONTINUA_CLASS}|(?:(?!{_CONTINUA_CLASS}).)+")
_LINEBREAK_HYPHEN_RE = re.compile(
    r"(?<=[^\W\d_])[-\u00ad\u2010\u2011][ \t]*[\r\n]+[ \t]*(?=[^\W\d_])"
)
ABSTRACT_SUSPICION_REASON_ORDER = (
    "ungrounded",
    "cross_boundary",
    "length_gt_2500",
    "non_reference_share_gt_20pct",
)


class IssueSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class ValidationIssue:
    """A semantic or replay-validation finding attached to an extraction."""

    code: str
    severity: IssueSeverity | str
    message: str
    origin_stage: str = "export"
    evidence_ids: tuple[str, ...] = ()
    count: int = 1
    blocking: bool = False


@functools.lru_cache(maxsize=4096)
def _is_latin(char: str) -> bool:
    return unicodedata.name(char, "").startswith("LATIN ")


def _normalize_validation_text(value: str) -> str:
    """NFKD-fold, dehyphenate line breaks, strip Latin marks, map punctuation to space."""
    cleaned = unicodedata.normalize("NFC", value).replace("\u200b", "")
    cleaned = _LINEBREAK_HYPHEN_RE.sub("", cleaned).replace("\u00ad", "")
    decomposed = unicodedata.normalize("NFKD", unicodedata.normalize("NFKD", cleaned).casefold())
    out: list[str] = []
    keep_marks = False
    for char in decomposed:
        if char < "\x80":
            keep_marks = False
            out.append(char if char.isalnum() else " ")
        elif unicodedata.category(char)[0] == "M":
            if keep_marks:
                out.append(char)
        elif char.isalnum():
            keep_marks = char.isalpha() and not _is_latin(char)
            out.append(char)
        else:
            keep_marks = False
            out.append(" ")
    return " ".join(unicodedata.normalize("NFC", "".join(out)).split())


def _validation_tokens(normalized: str) -> list[str]:
    if not normalized:
        return []
    tokens: list[str] = []
    for word in normalized.split():
        if _SCRIPTIO_CONTINUA_RE.search(word):
            tokens.extend(_CONTINUA_PIECE_RE.findall(word))
        else:
            tokens.append(word)
    return tokens


def _is_abstract_grounded(abstract: str, normalized_abstract: str, source_text: str) -> bool:
    normalized_source = _normalize_validation_text(source_text)
    if not normalized_source:
        return False
    if not abstract:
        return True
    if normalized_abstract and normalized_abstract in normalized_source:
        return True
    abstract_tokens = _validation_tokens(normalized_abstract)
    if not abstract_tokens:
        return False
    source_tokens = _validation_tokens(normalized_source)
    if not source_tokens:
        return False
    lcs_len = int(LCSseq.similarity(abstract_tokens, source_tokens))
    return (lcs_len / len(abstract_tokens)) >= _GROUNDING_TOKEN_CONTAINMENT_MIN


def abstract_suspicion_reasons(
    abstract_text: str,
    *,
    source_text: str | None,
    outside_texts: Iterable[str] = (),
    non_reference_prose: str = "",
) -> tuple[str, ...]:
    """Return canonical, strictly-thresholded abstract suspicion reasons."""

    abstract = abstract_text.strip()
    normalized_abstract = _normalize_validation_text(abstract)
    reasons: set[str] = set()
    if source_text is not None and not _is_abstract_grounded(
        abstract, normalized_abstract, source_text
    ):
        reasons.add("ungrounded")
        if any(
            len(normalized_outside) >= 16 and normalized_outside in normalized_abstract
            for outside_text in outside_texts
            if (normalized_outside := _normalize_validation_text(outside_text))
        ):
            reasons.add("cross_boundary")
    if len(abstract) > 2500:
        reasons.add("length_gt_2500")
    prose = non_reference_prose.strip()
    if prose and len(abstract) / len(prose) > 0.2:
        reasons.add("non_reference_share_gt_20pct")
    return tuple(reason for reason in ABSTRACT_SUSPICION_REASON_ORDER if reason in reasons)


def _bounded_exception_diagnostic(exc: BaseException) -> str:
    """Keep the exception type/message useful without exporting unbounded text."""

    detail = " ".join(str(exc).split())
    diagnostic = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return diagnostic[:_MAX_DIAGNOSTIC_LENGTH]


def mark_references_incomplete(metadata: PaperMetadata, exc: BaseException) -> None:
    """Mark a core extraction whose reference task failed in full."""

    metadata.references = []
    metadata.references_incomplete = True
    metadata._references_incomplete_diagnostic = _bounded_exception_diagnostic(exc)


def clear_reference_state(metadata: PaperMetadata) -> None:
    """Reset references when extraction is intentionally disabled."""

    metadata.references = []
    metadata.references_incomplete = False
    metadata._references_incomplete_diagnostic = ""


def references_incomplete_issue(metadata: PaperMetadata) -> ValidationIssue:
    diagnostic = metadata._references_incomplete_diagnostic
    message = "Reference extraction failed after core metadata succeeded; references are incomplete"
    if diagnostic:
        message = f"{message} ({diagnostic})"
    return ValidationIssue(
        code="VAL_REFERENCES_INCOMPLETE",
        severity=IssueSeverity.ERROR,
        message=message,
        origin_stage="extract",
        blocking=True,
    )


def payload_validation(payload: object) -> dict | None:
    """The output-validation block of an export payload, or ``None``.

    Schema 12 keeps it at ``extraction.validation``; exports up to 11.x kept
    it at the root. Readers that meet saved files of either vintage (batch
    ledgers, ``bibr inspect``, evaluation) go through here. The returned dict
    is the payload's own, so writers may mutate it in place.
    """
    if not isinstance(payload, dict):
        return None
    extraction = payload.get("extraction")
    if isinstance(extraction, dict) and isinstance(extraction.get("validation"), dict):
        return extraction["validation"]
    legacy = payload.get("validation")
    return legacy if isinstance(legacy, dict) else None

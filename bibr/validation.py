"""Shared typed validation issues emitted across pipeline stages."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bibr.models import PaperMetadata

_MAX_DIAGNOSTIC_LENGTH = 256
ABSTRACT_SUSPICION_REASON_ORDER = (
    "ungrounded",
    "other_text",
    "no_sentence_end",
    "length_gt_4000",
    "non_reference_share_gt_20pct",
)
# An abstract is looked up in the paper by its letters, in pieces of this length: spaces,
# hyphens and the order of the rows can differ. So much of it must be found.
_PIECE_LETTERS = 40
_MIN_PRINTED_SHARE = 0.8
# What a first page prints around an abstract: keywords, notes, dates, addresses, a licence.
# "Contact: name@university.edu" can close an abstract.
_OTHER_TEXT_RE = re.compile(
    r"\b(?:key[ -]?words?|index\s+terms|palabras?\s+clave|palavras?[- ]chave|mots[- ]cl[ée]s|"
    r"schl[üu]sselw[öo]rter)\s*[:：—–-]"
    r"|\bsupplementary\s+material\b|\bacademic\s+editor\b|\bcorrespondence\s*:"
    r"|\bdistribution,?\s+and\s+reproduction\b|\breceived:?\s+\d{1,2}\s+\w+\s+\d{4}\b"
    r"|(?:^|[\s(])(?<!contact:\s)[\w.+-]+@\w[\w-]*\.\w",
    re.IGNORECASE,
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


def abstract_suspicion_reasons(
    abstract_text: str,
    paper_text: str,
    *,
    opening_text: str = "",
    is_in_paper_text: bool = True,
) -> tuple[str, ...]:
    """Why the abstract may be wrong: not the paper's words, or cut short, or with other text.

    ``paper_text`` is what the paper prints except its references. With ``is_in_paper_text``
    the abstract is looked up there and in ``opening_text``, what the first pages print.
    """
    abstract, paper = abstract_text.strip(), paper_text.strip()
    if not abstract:
        return ()
    reasons = {
        "ungrounded": is_in_paper_text
        and bool(paper)
        and _printed_share(abstract, f"{paper} {opening_text}") < _MIN_PRINTED_SHARE,
        "other_text": _OTHER_TEXT_RE.search(abstract) is not None,
        "no_sentence_end": _stops_inside_a_sentence(abstract),
        "length_gt_4000": len(abstract) > 4000,
        "non_reference_share_gt_20pct": bool(paper) and len(abstract) / len(paper) > 0.2,
    }
    return tuple(reason for reason in ABSTRACT_SUSPICION_REASON_ORDER if reasons[reason])


def _printed_share(abstract: str, paper: str) -> float:
    letters, printed = _letters(abstract), _letters(paper)
    pieces = [
        letters[start : start + _PIECE_LETTERS]
        for start in range(0, max(1, len(letters) - _PIECE_LETTERS + 1), _PIECE_LETTERS)
    ]
    return sum(piece in printed for piece in pieces) / len(pieces)


def _letters(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKD", text).casefold() if char.isalnum()
    )


def _stops_inside_a_sentence(text: str) -> bool:
    """Whether the text ends in a bare word. A number or an address needs no full stop.

    Scripts without capital letters are left out: Thai has no full stop.
    """
    last = text.split()[-1]
    return not re.search(r"[./@]", last[:-1]) and (
        last[-1].upper() != last[-1].lower() or last[-1] in ",;:(-–"
    )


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
    if isinstance(extraction, dict):
        validation = extraction.get("validation")
        if isinstance(validation, dict):
            return validation
    legacy = payload.get("validation")
    return legacy if isinstance(legacy, dict) else None

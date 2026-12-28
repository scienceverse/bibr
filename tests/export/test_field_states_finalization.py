"""Tests for VAL_AUTHOR_UNGROUNDED field state, post-validation finalizer, and maturity alias."""

from __future__ import annotations

from unittest.mock import patch

from bibr.export import PaperExport
from bibr.export.json_export import export_paper_to_json
from bibr.field_states import TRACKED_FIELDS, FieldScope, FieldState, build_field_states
from bibr.maturity import CANONICAL_BIBR_MODULE_IDS, PUBLIC_VALIDATION_MODULE_IDS
from bibr.validation import IssueSeverity, ValidationIssue
from tests.export.conftest import _demo_paper, as_parsed


def test_val_author_ungrounded_qualifies_author_field_state():
    issue = ValidationIssue(
        code="VAL_AUTHOR_UNGROUNDED",
        severity=IssueSeverity.WARNING,
        message="Author not printed in byline",
        origin_stage="extract",
        evidence_ids=("author:2",),
        count=1,
    )
    records = build_field_states(
        present={field: field == "author" for field in TRACKED_FIELDS},
        sources={"author": "llm"},
        scope=FieldScope(),
        issues=[issue],
        warnings=(),
    )
    assert records["author"].state is FieldState.EXTRACTED
    assert records["author"].source == "llm"
    assert records["author"].issues == ("VAL_AUTHOR_UNGROUNDED",)


def test_export_post_validation_finalizer_reconciles_replay_issues_into_field_states():
    paper = _demo_paper(with_refs=True)
    as_parsed(paper)
    paper.field_scope = FieldScope()
    assert not paper.validation_issues

    replay_issue = ValidationIssue(
        code="VAL_AUTHOR_UNGROUNDED",
        severity=IssueSeverity.WARNING,
        message="Author not printed in selected byline",
        origin_stage="export",
        evidence_ids=("author:1",),
        count=1,
    )
    with patch("bibr.export.validation.validate_export", return_value=[replay_issue]):
        payload = export_paper_to_json(paper, validate=True)

    assert "VAL_AUTHOR_UNGROUNDED" in payload["extraction"]["fields"]["author"]["issues"]
    assert any(
        item["code"] == "VAL_AUTHOR_UNGROUNDED"
        for item in payload["extraction"]["validation"]["issues"]
    )
    PaperExport.model_validate(payload)


def test_canonical_bibr_module_ids_alias_exported_from_maturity():
    assert CANONICAL_BIBR_MODULE_IDS == PUBLIC_VALIDATION_MODULE_IDS
    assert "bibr.paper" in CANONICAL_BIBR_MODULE_IDS
    assert len(CANONICAL_BIBR_MODULE_IDS) == 12

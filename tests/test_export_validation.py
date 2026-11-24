"""Unit + regression-fixture tests for the output validation gate.

Covers every check in ``bibr.export.validation``: a seeded defect emits its
code, a clean payload emits nothing, per-check exceptions are isolated, and two
frozen fixture dicts trip the expected codes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bibr.export import validation
from bibr.export.validation import ValidationIssue, validate_export
from bibr.validation import IssueSeverity

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "export_validation"


def _base() -> dict:
    """A minimal, well-formed export dict that trips no check."""
    return {
        "paper_id": "p1",
        "metadata": {"title": "A Study of Real Things", "abstract": "An abstract."},
        "author": [{"given": "Ann", "family": "Lee"}],
        "text": [
            {
                "text_id": 1,
                "section_id": 1,
                "text": "Body text with enough ordinary prose for a realistic abstract share.",
            }
        ],
        "section": [
            {
                "section_id": 1,
                "header": "Introduction",
                "section_type": "intro",
                "parent_section_id": None,
            }
        ],
        "url": [],
        "bib": [],
        "xref": [],
        "figure": [],
        "table": [],
        "eq": [],
        "funding": [],
        "affiliation": [],
    }


def _codes(issues: list[ValidationIssue]) -> set[str]:
    return {i.code for i in issues}


# ── clean payload ──────────────────────────────────────────────────────


def test_clean_payload_has_no_issues():
    assert validate_export(_base()) == []


def test_validation_issue_is_shared_typed_contract():
    import bibr.validation as shared_validation

    issue = shared_validation.ValidationIssue(
        code="VAL_TEST",
        severity=shared_validation.IssueSeverity.ERROR,
        message="typed",
        origin_stage="extract",
        evidence_ids=("ref-task",),
        count=2,
        blocking=True,
    )

    assert ValidationIssue is shared_validation.ValidationIssue
    assert issue.severity == "error"
    assert issue.evidence_ids == ("ref-task",)
    assert issue.count == 2
    assert issue.blocking is True


def test_raw_ocr_region_diagnostics_do_not_affect_canonical_validation():
    payload = _base()
    payload["_regions"] = [
        {
            "page": 1,
            "index": 0,
            "label": "text",
            "bbox": [1.0, 2.0, 3.0, 4.0],
            "content": "Canonical text.",
            "raw_ocr_content": "Untruncated source diagnostic.",
        }
    ]

    assert validate_export(payload) == []


def test_private_use_in_canonical_identity_fields_is_nonblocking_warning():
    payload = _base()
    payload["metadata"].update(
        {
            "doi": "10.1000/927",
            "journal": "Journal of History",
            "volume": "29",
            "issue": "3",
            "pages": "319-345",
            "issn": "1234-5678",
            "publisher": "Birkhäuser",
            "published": "2021-09-07",
        }
    )
    payload["author"][0]["orcid"] = "0000-000-0002-0003"

    issues = [issue for issue in validate_export(payload) if issue.code == "VAL_UNICODE_CANONICAL"]

    assert len(issues) == 1
    assert issues[0].severity == "warning"
    assert issues[0].blocking is False
    assert issues[0].count == 2


def test_private_use_diagnostics_body_refs_expected_identity_and_enrichment_are_ignored():
    payload = _base()
    payload["text"][0]["text"] = "Body native numeral  is diagnostic, not identity."
    payload["bib"] = [{"bib_id": 1, "title": "Reference from 927"}]
    payload["_regions"] = [
        {
            "content": "Canonical body.",
            "native_text_candidate": "Native body .",
            "raw_ocr_content": "Raw body .",
        }
    ]
    payload["expected_identity"] = {"expected_title": "Expected  title"}
    payload["enrichment"] = {"publisher": "Enriched  publisher"}

    assert "VAL_UNICODE_CANONICAL" not in _codes(validate_export(payload))


def test_clean_non_ascii_identity_unicode_is_allowed():
    payload = _base()
    payload["metadata"].update(
        {
            "title": "Bühler’s α-study — 1927",
            "journal": "Zeitschrift für Pädagogik",
            "publisher": "Birkhäuser",
        }
    )
    payload["author"][0].update({"given": "Zoë", "family": "Łukaszewicz"})

    assert "VAL_UNICODE_CANONICAL" not in _codes(validate_export(payload))


def test_non_dict_input_is_safe():
    assert validate_export(None) == []
    assert validate_export("not a dict") == []
    assert validate_export([1, 2, 3]) == []


# ── ERROR-severity checks ──────────────────────────────────────────────


def test_placeholder_in_metadata():
    p = _base()
    p["metadata"]["abstract"] = "verbatim-string"
    assert "VAL_PLACEHOLDER" in _codes(validate_export(p))


def test_placeholder_in_author():
    p = _base()
    p["author"][0]["family"] = "STRING"  # case-insensitive
    assert "VAL_PLACEHOLDER" in _codes(validate_export(p))


def test_placeholder_in_affiliation():
    """Regression: ``_check_placeholder`` reads the root ``affiliation`` key
    (singular, v11) — it silently stopped checking anything the moment the
    key was renamed from ``affiliations`` until the reader was updated."""
    p = _base()
    p["affiliation"] = [{"affiliation_id": 1, "text": "verbatim-string"}]
    assert "VAL_PLACEHOLDER" in _codes(validate_export(p))


def test_author_blank():
    p = _base()
    p["author"].append({"given": "", "family": "  "})
    issues = validate_export(p)
    assert "VAL_AUTHOR_BLANK" in _codes(issues)


def test_group_author_with_only_a_literal_name_is_not_blank():
    p = _base()
    p["author"].append({"given": None, "family": None, "literal": "The Consortium"})
    assert "VAL_AUTHOR_BLANK" not in _codes(validate_export(p))


def test_author_outlier_repeated_group_author():
    p = _base()
    p["author"] = [{"given": None, "family": None, "literal": "The Consortium"} for _ in range(3)]
    assert "VAL_AUTHOR_OUTLIER" in _codes(validate_export(p))


def test_author_outlier_count():
    p = _base()
    p["author"] = [{"given": f"A{i}", "family": f"B{i}"} for i in range(65)]
    assert "VAL_AUTHOR_OUTLIER" in _codes(validate_export(p))


def test_author_outlier_repeated_pair():
    p = _base()
    p["author"] = [{"given": "Jo", "family": "Ng"} for _ in range(3)]
    assert "VAL_AUTHOR_OUTLIER" in _codes(validate_export(p))


def test_author_repeated_twice_is_ok():
    p = _base()
    p["author"] = [{"given": "Jo", "family": "Ng"} for _ in range(2)]
    assert "VAL_AUTHOR_OUTLIER" not in _codes(validate_export(p))


def test_bbox_space_violation():
    p = _base()
    p["extraction"] = {
        "pages": [{"page_number": 1, "width": 600, "height": 800}],
        "text_regions": [
            {
                "text_id": i,
                "page_number": 1,
                "bbox": [10, 10, 9999, 20],  # x2 > the page width
            }
            for i in range(5)
        ],
    }
    assert "VAL_BBOX_SPACE" in _codes(validate_export(p))


def test_bbox_space_within_bounds_ok():
    p = _base()
    p["extraction"] = {
        "pages": [{"page_number": 1, "width": 600, "height": 800}],
        "text_regions": [
            {
                "text_id": i,
                "page_number": 1,
                "bbox": [10, 10, 100, 20],
            }
            for i in range(5)
        ],
    }
    assert "VAL_BBOX_SPACE" not in _codes(validate_export(p))


def test_dangling_xref_target():
    p = _base()
    p["xref"] = [{"target_id": 999, "xref_type": "bib", "contents": "[9]", "text_id": 1}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_url_table_id():
    p = _base()
    p["url"] = [
        {
            "url_id": 1,
            "href": "https://osf.io/abcde",
            "link_text": None,
            "text_id": None,
            "table_id": 4,
        }
    ]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_text_section():
    p = _base()
    p["text"] = [{"text_id": 1, "section_id": 42, "text": "x"}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_bib_text_id():
    p = _base()
    p["bib"] = [{"bib_id": 1, "text_id": 777}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_empty_eq():
    p = _base()
    p["eq"] = [{"text_id": 1, "grp_id": 1, "lhs": "", "df": "", "comp": "", "rhs": ""}]
    assert "VAL_EMPTY_EQ" in _codes(validate_export(p))


def test_nonempty_eq_ok():
    p = _base()
    p["eq"] = [{"text_id": 1, "grp_id": 1, "lhs": "x", "df": "", "comp": "=", "rhs": "1"}]
    assert "VAL_EMPTY_EQ" not in _codes(validate_export(p))


def test_url_malformed():
    p = _base()
    p["url"] = [{"href": "http://localhost", "link_text": None, "text_id": 1}]
    assert "VAL_URL_MALFORMED" in _codes(validate_export(p))


def test_url_wellformed_ok():
    p = _base()
    p["url"] = [{"href": "https://example.com/x", "link_text": None, "text_id": 1}]
    assert "VAL_URL_MALFORMED" not in _codes(validate_export(p))


# ── WARNING-severity checks ────────────────────────────────────────────


def test_title_generic():
    p = _base()
    p["metadata"]["title"] = "PhD Dissertation"
    assert "VAL_TITLE_GENERIC" in _codes(validate_export(p))


def test_title_empty():
    p = _base()
    p["metadata"]["title"] = ""
    assert "VAL_TITLE_GENERIC" in _codes(validate_export(p))


def test_abstract_missing():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "Abstract",
            "section_type": "abstract",
            "parent_section_id": None,
        }
    ]
    p["text"] = [
        {"text_id": 1, "section_id": 1, "text": "one"},
        {"text_id": 2, "section_id": 1, "text": "two"},
    ]
    p["metadata"]["abstract"] = None
    assert "VAL_ABSTRACT_MISSING" in _codes(validate_export(p))


@pytest.mark.parametrize(
    ("rule", "header", "fires"),
    [
        ("explicitly_absent", "Abstract", False),
        ("none", "Abstract", True),
        ("explicitly_absent", "Summary box", True),
    ],
)
def test_abstract_missing_not_raised_when_the_model_found_no_abstract(rule, header, fires):
    """An essay without an abstract whose opening column the layout labelled "abstract"."""
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": header,
            "section_type": "abstract",
            "parent_section_id": None,
        }
    ]
    p["text"] = [
        {"text_id": 1, "section_id": 1, "text": "In this essay, we set out how it began."},
        {"text_id": 2, "section_id": 1, "text": "Then it went on."},
    ]
    p["metadata"]["abstract"] = None
    p["extraction"] = {
        "fields": {"abstract": {"state": "absent", "source": None, "issues": [], "rule": rule}}
    }
    assert ("VAL_ABSTRACT_MISSING" in _codes(validate_export(p))) is fires


def test_abstract_suspect_when_ungrounded_against_abstract_section():
    p = _base()
    p["section"].append(
        {
            "section_id": 2,
            "header": "Abstract",
            "section_type": "abstract",
            "parent_section_id": None,
        }
    )
    p["text"].append({"text_id": 2, "section_id": 2, "text": "Grounded source abstract."})
    p["metadata"]["abstract"] = "Invented abstract."

    issue = next(i for i in validate_export(p) if i.code == "VAL_ABSTRACT_SUSPECT")
    assert issue.blocking is False
    assert "ungrounded" in issue.message


def test_abstract_suspect_when_value_crosses_into_body_section():
    p = _base()
    p["section"].append(
        {
            "section_id": 2,
            "header": "Abstract",
            "section_type": "abstract",
            "parent_section_id": None,
        }
    )
    p["text"] = [
        {"text_id": 1, "section_id": 2, "text": "Grounded source abstract."},
        {"text_id": 2, "section_id": 1, "text": "Body sentence outside the abstract."},
    ]
    p["metadata"]["abstract"] = "Grounded source abstract. Body sentence outside the abstract."

    issue = next(i for i in validate_export(p) if i.code == "VAL_ABSTRACT_SUSPECT")
    assert "cross_boundary" in issue.message


@pytest.mark.parametrize(
    ("abstract", "body", "reason"),
    [
        ("A" * 2501, "Body " * 4000, "length_gt_2500"),
        ("A" * 250, "Body " * 100, "non_reference_share_gt_20pct"),
    ],
)
def test_abstract_length_and_share_are_nonblocking_warnings(abstract, body, reason):
    p = _base()
    p["metadata"]["abstract"] = abstract
    p["text"] = [{"text_id": 1, "section_id": 1, "text": body}]

    issue = next(i for i in validate_export(p) if i.code == "VAL_ABSTRACT_SUSPECT")

    assert issue.blocking is False
    assert reason in issue.message
    assert p["metadata"]["abstract"] == abstract


def test_abstract_thresholds_are_strict_and_references_are_excluded():
    p = _base()
    p["section"].append(
        {
            "section_id": 2,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    )
    p["metadata"]["abstract"] = "A" * 20
    p["text"] = [
        {"text_id": 1, "section_id": 1, "text": "B" * 100},
        {"text_id": 2, "section_id": 2, "text": "R" * 1000},
    ]
    assert "VAL_ABSTRACT_SUSPECT" not in _codes(validate_export(p))

    p["metadata"]["abstract"] = "A" * 21
    issues = [issue for issue in validate_export(p) if issue.code == "VAL_ABSTRACT_SUSPECT"]
    assert len(issues) == 1
    assert "non_reference_share_gt_20pct" in issues[0].message

    p["metadata"]["abstract"] = "A" * 2500
    p["text"][0]["text"] = "B" * 20000
    assert "VAL_ABSTRACT_SUSPECT" not in _codes(validate_export(p))

    p["metadata"]["abstract"] = "A" * 2501
    issue = next(i for i in validate_export(p) if i.code == "VAL_ABSTRACT_SUSPECT")
    assert "length_gt_2500" in issue.message


def test_abstract_share_zero_denominator_does_not_warn_or_mutate():
    p = _base()
    p["metadata"]["abstract"] = "No source denominator."
    p["text"] = []

    assert "VAL_ABSTRACT_SUSPECT" not in _codes(validate_export(p))
    assert p["metadata"]["abstract"] == "No source denominator."


def test_abstract_suspect_emits_once_with_bounded_source_ids():
    p = _base()
    p["section"].append(
        {
            "section_id": 2,
            "header": "Abstract",
            "section_type": "abstract",
            "parent_section_id": None,
        }
    )
    p["text"] = [
        {"text_id": index, "section_id": 2, "text": f"Source sentence {index}."}
        for index in range(1, 31)
    ]
    p["metadata"]["abstract"] = "A" * 2501

    issues = [issue for issue in validate_export(p) if issue.code == "VAL_ABSTRACT_SUSPECT"]

    assert len(issues) == 1
    assert len(issues[0].evidence_ids) == 20


def test_abstract_suspect_is_replay_fallback_when_payload_already_has_issue():
    p = _base()
    p["metadata"]["abstract"] = "A" * 2501
    # Stored exports up to 11.x kept the gate block at the root `validation`
    # (extraction.validation is null there), so the dedup guard reads it.
    p["validation"] = {
        "errors": 0,
        "warnings": 1,
        "blocking": 0,
        "promotable": True,
        "issues": [
            {
                "code": "VAL_ABSTRACT_SUSPECT",
                "severity": "warning",
                "message": "abstract suspicion: length_gt_2500",
                "origin_stage": "extract",
                "evidence_ids": ["text:1"],
                "count": 1,
                "blocking": False,
            }
        ],
    }

    assert "VAL_ABSTRACT_SUSPECT" not in _codes(validate_export(p))


def test_abstract_suspect_dedup_reads_extraction_validation():
    """Guard: the schema-12 block location suppresses a re-emit too."""
    p = _base()
    p["metadata"]["abstract"] = "A" * 2501
    p["extraction"] = {
        "validation": {
            "errors": 0,
            "warnings": 1,
            "blocking": 0,
            "promotable": True,
            "issues": [
                {
                    "code": "VAL_ABSTRACT_SUSPECT",
                    "severity": "warning",
                    "message": "abstract suspicion: length_gt_2500",
                    "origin_stage": "extract",
                    "evidence_ids": ["text:1"],
                    "count": 1,
                    "blocking": False,
                }
            ],
        }
    }

    assert "VAL_ABSTRACT_SUSPECT" not in _codes(validate_export(p))


def test_appendix_nested_under_references():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        },
        {
            "section_id": 2,
            "header": "A. Extra Proofs",
            "section_type": None,
            "parent_section_id": 1,
        },
    ]
    assert "VAL_APPENDIX_NESTING" in _codes(validate_export(p))


def test_appendix_nested_under_appendix():
    p = _base()
    p["section"] = [
        {"section_id": 1, "header": "Appendix", "section_type": None, "parent_section_id": None},
        {"section_id": 2, "header": "B. Details", "section_type": None, "parent_section_id": 1},
    ]
    assert "VAL_APPENDIX_NESTING" in _codes(validate_export(p))


def test_caption_missing_majority():
    p = _base()
    p["table"] = [
        {"table_id": 1, "caption": None, "contents": []},
        {"table_id": 2, "caption": "", "contents": []},
        {"table_id": 3, "caption": "Table 3. Real caption", "contents": []},
    ]
    assert "VAL_CAPTION_MISSING" in _codes(validate_export(p))


def test_caption_present_ok():
    p = _base()
    p["table"] = [{"table_id": 1, "caption": "Table 1. Caption", "contents": []}]
    assert "VAL_CAPTION_MISSING" not in _codes(validate_export(p))


def test_panel_caption():
    p = _base()
    p["figure"] = [
        {"figure_id": 1, "caption": "(a)", "page_number": 1},
        {"figure_id": 2, "caption": "b)", "page_number": 1},
    ]
    assert "VAL_PANEL_CAPTION" in _codes(validate_export(p))


def test_xref_zero():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 12)]
    p["xref"] = [{"target_id": 1, "xref_type": "figure", "contents": "Figure 1", "text_id": 1}]
    p["figure"] = [{"figure_id": 1, "caption": "Real", "page_number": 1}]
    assert "VAL_XREF_ZERO" in _codes(validate_export(p))


def test_xref_zero_ok_when_bib_target_present():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 12)]
    p["xref"] = [{"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 1}]
    assert "VAL_XREF_ZERO" not in _codes(validate_export(p))


def test_xref_low_coverage_counts_unique_valid_bib_targets_only():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 11)]
    p["xref"] = [
        {"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 1},
        {"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 2},
        {"target_id": 99, "xref_type": "bib", "contents": "[99]", "text_id": 3},
        {"target_id": 2, "xref_type": "figure", "contents": "Figure 2", "text_id": 4},
    ]

    issues = validate_export(p)

    low = [issue for issue in issues if issue.code == "VAL_XREF_LOW_COVERAGE"]
    assert len(low) == 1
    assert low[0].count == 1
    assert "1/10" in low[0].message
    assert "VAL_XREF_ZERO" not in _codes(issues)


def test_xref_low_coverage_uses_bibliography_row_count_denominator():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 10)] + [
        {"bib_id": 9, "text_id": None}
    ]
    p["xref"] = [
        {"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 1},
    ]

    issues = validate_export(p)

    low = [issue for issue in issues if issue.code == "VAL_XREF_LOW_COVERAGE"]
    assert len(low) == 1
    assert low[0].count == 1
    assert "1/10" in low[0].message


def test_xref_low_coverage_threshold_is_strictly_below_twenty_percent():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 11)]
    p["xref"] = [
        {"target_id": i, "xref_type": "bib", "contents": f"[{i}]", "text_id": i} for i in (1, 2)
    ]

    assert "VAL_XREF_LOW_COVERAGE" not in _codes(validate_export(p))


def test_xref_low_coverage_requires_at_least_ten_references():
    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 10)]

    assert "VAL_XREF_LOW_COVERAGE" not in _codes(validate_export(p))


def test_post_parse_xref_low_coverage_issue_suppresses_export_replay_duplicate():
    from bibr.export.json_export import _apply_output_validation

    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 11)]
    p["xref"] = [
        {"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 1},
    ]
    source_issue = ValidationIssue(
        "VAL_XREF_LOW_COVERAGE",
        IssueSeverity.WARNING,
        "1/10 bibliography entries have a resolved in-text citation xref (10.0%)",
        origin_stage="post_parse",
        evidence_ids=("bib:1",),
        count=1,
    )

    out = _apply_output_validation(p, [source_issue])
    survived = [
        issue
        for issue in out["extraction"]["validation"]["issues"]
        if issue["code"] == source_issue.code
    ]

    assert len(survived) == 1
    assert survived[0]["origin_stage"] == "post_parse"


def test_xref_low_coverage_export_replay_remains_available_without_source_issue():
    from bibr.export.json_export import _apply_output_validation

    p = _base()
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(1, 11)]
    p["xref"] = [
        {"target_id": 1, "xref_type": "bib", "contents": "[1]", "text_id": 1},
    ]

    out = _apply_output_validation(p)
    survived = [
        issue
        for issue in out["extraction"]["validation"]["issues"]
        if issue["code"] == "VAL_XREF_LOW_COVERAGE"
    ]

    assert len(survived) == 1
    assert survived[0]["origin_stage"] == "export"


def test_ref_count_mismatch():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    p["text"] = [{"text_id": i, "section_id": 1, "text": f"ref {i}"} for i in range(10)]
    p["bib"] = [{"bib_id": 1, "text_id": None}]
    assert "VAL_REF_COUNT_MISMATCH" in _codes(validate_export(p))


def test_ref_count_matched_ok():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    p["text"] = [{"text_id": i, "section_id": 1, "text": f"ref {i}"} for i in range(6)]
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(6)]
    assert "VAL_REF_COUNT_MISMATCH" not in _codes(validate_export(p))


def _references_section_without_rows(bib_state: str | None) -> dict:
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    p["text"] = [{"text_id": i, "section_id": 1, "text": f"ref {i}"} for i in range(10)]
    p["bib"] = []
    if bib_state is not None:
        p["extraction"] = {"fields": {"bib": {"state": bib_state}}}
    return p


def test_ref_count_mismatch_is_not_raised_when_references_were_not_attempted():
    """Refs off (or --no-llm) leaves the bib table empty on purpose; that is no finding."""
    p = _references_section_without_rows("not_attempted")
    assert "VAL_REF_COUNT_MISMATCH" not in _codes(validate_export(p))


@pytest.mark.parametrize("state", ["extracted", "absent", "abstained", "failed", None])
def test_ref_count_mismatch_still_fires_when_references_were_tried(state):
    p = _references_section_without_rows(state)
    assert "VAL_REF_COUNT_MISMATCH" in _codes(validate_export(p))


def test_statement_orphan():
    p = _base()
    p["text"] = [
        {"text_id": 1, "section_id": 1, "text": "The authors declare no conflict of interest."}
    ]
    p["metadata"]["coi_statement"] = None
    assert "VAL_STATEMENT_ORPHAN" in _codes(validate_export(p))


def test_statement_present_ok():
    p = _base()
    p["text"] = [
        {"text_id": 1, "section_id": 1, "text": "The authors declare no conflict of interest."}
    ]
    p["metadata"]["coi_statement"] = "The authors declare no conflict of interest."
    assert "VAL_STATEMENT_ORPHAN" not in _codes(validate_export(p))


# ── exception isolation ────────────────────────────────────────────────


def test_broken_check_is_isolated(monkeypatch):
    def _boom(_payload):
        raise RuntimeError("kaboom")

    def _good(_payload):
        return [ValidationIssue("VAL_TEST", "warning", "ok")]

    monkeypatch.setattr(validation, "_CHECKS", (_boom, _good))
    issues = validate_export(_base())
    codes = _codes(issues)
    assert "VAL_INTERNAL" in codes  # the broken check degraded, did not crash
    assert "VAL_TEST" in codes  # the other check still ran


# ── integration on real fixture dicts (read-only) ──────────────────────


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("author_bbox_panel.json", {"VAL_AUTHOR_OUTLIER", "VAL_BBOX_SPACE", "VAL_PANEL_CAPTION"}),
        ("placeholder_caption.json", {"VAL_PLACEHOLDER", "VAL_CAPTION_MISSING"}),
    ],
)
def test_real_fixture_defects(fixture, expected):
    path = _FIXTURES / fixture
    if not path.exists():
        pytest.skip(f"fixture {fixture} not present")
    payload = json.loads(path.read_text())
    codes = _codes(validate_export(payload))
    assert expected <= codes, f"{fixture}: missing {expected - codes}"


# ── audit export-3: VAL_EMPTY_EQ as blank lhs OR blank rhs ──────────────


def test_empty_eq_flags_blank_lhs():
    """The dossier's case: a null lhs coerced to '' ships as ('', '=', '.04').
    Fails on base (no issue)."""
    p = _base()
    p["eq"] = [{"text_id": 1, "grp_id": 1, "lhs": "", "df": "", "comp": "=", "rhs": ".04"}]
    assert "VAL_EMPTY_EQ" in _codes(validate_export(p))


def test_empty_eq_flags_blank_rhs():
    p = _base()
    p["eq"] = [{"text_id": 1, "grp_id": 1, "lhs": "x", "df": "", "comp": "<", "rhs": "  "}]
    assert "VAL_EMPTY_EQ" in _codes(validate_export(p))


def test_empty_eq_all_blank_still_flags():
    p = _base()
    p["eq"] = [{"text_id": 1, "grp_id": 1, "lhs": "", "df": "", "comp": "", "rhs": ""}]
    assert "VAL_EMPTY_EQ" in _codes(validate_export(p))


# ── audit export-8: dangling-reference coverage and duplicate keys ──────


def test_dangling_ref_flags_orphan_text_ids_and_author_ids():
    """The dossier's case: xref text_id=99 with no such sentence, and an
    affiliation naming author 7 of a one-author paper. Fails on base."""
    p = _base()
    p["author"] = [{"author_id": 1, "given": "A", "family": "B"}]
    p["affiliation"] = [{"affiliation_id": 1, "text": "Orphan Institute", "author_ids": [7]}]
    p["bib"] = [{"bib_id": 1, "text_id": 1}]
    p["xref"] = [{"xref_id": 1, "target_id": 1, "xref_type": "bib", "text_id": 99}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_ref_flags_orphan_match_rows():
    p = _base()
    p["author"] = [{"author_id": 1, "given": "A", "family": "B"}]
    p["affiliation"] = [{"affiliation_id": 1, "text": "X", "author_ids": [1]}]
    p["funding"] = [{"funding_id": 1, "funder": "Y", "award_ids": []}]
    p["affiliation_match"] = [{"affiliation_id": 9, "service": "ror"}]
    p["funding_match"] = [{"funding_id": 9, "service": "ror"}]
    p["bib_match"] = [{"bib_id": 9, "service": "crossref"}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_ref_flags_orphan_url_and_eq_text_ids():
    p = _base()
    p["url"] = [{"url_id": 1, "href": "https://example.com/x", "text_id": 77}]
    p["eq"] = [{"eq_id": 1, "text_id": 78, "lhs": "x", "comp": "=", "rhs": "1"}]
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


def test_dangling_ref_flags_orphan_extraction_rows():
    p = _base()
    p["extraction"] = {
        "text_regions": [{"text_id": 55, "page_number": 1}],
        "float_parts": [{"object_type": "figure", "object_id": 3, "part_index": 1}],
        "diagnostics": {
            "section_classification": [{"section_id": 44}],
            "xref_tier": [{"xref_id": 45, "tier": "direct"}],
        },
    }
    assert "VAL_DANGLING_REF" in _codes(validate_export(p))


@pytest.mark.parametrize(
    "case",
    [
        "xref_text_id",
        "url_text_id",
        "eq_text_id",
        "affiliation_author_ids",
        "affiliation_match",
        "funding_match",
        "bib_match",
        "text_regions",
        "float_parts",
        "section_classification",
        "xref_tier",
    ],
)
def test_dangling_ref_single_orphan_pins_each_foreign_key(case):
    """One orphan per new foreign key, each tripping exactly one dangling
    reference. The grouped tests above plant several orphans at once, so any
    single check satisfies them — a regression in one key would go unnoticed.
    Each case here asserts VAL_DANGLING_REF with count == 1."""
    p = _base()
    if case == "xref_text_id":
        p["xref"] = [{"xref_id": 1, "target_id": None, "xref_type": "bib", "text_id": 99}]
    elif case == "url_text_id":
        p["url"] = [{"url_id": 1, "href": "https://example.com/x", "text_id": 77}]
    elif case == "eq_text_id":
        p["eq"] = [{"eq_id": 1, "text_id": 78, "lhs": "x", "comp": "=", "rhs": "1"}]
    elif case == "affiliation_author_ids":
        p["author"] = [{"author_id": 1, "given": "A", "family": "B"}]
        p["affiliation"] = [{"affiliation_id": 1, "text": "X", "author_ids": [7]}]
    elif case == "affiliation_match":
        p["affiliation_match"] = [{"affiliation_id": 9, "service": "ror"}]
    elif case == "funding_match":
        p["funding_match"] = [{"funding_id": 9, "service": "ror"}]
    elif case == "bib_match":
        p["bib_match"] = [{"bib_id": 9, "service": "crossref"}]
    elif case == "text_regions":
        p["extraction"] = {"text_regions": [{"text_id": 55, "page_number": 1}]}
    elif case == "float_parts":
        p["extraction"] = {
            "float_parts": [{"object_type": "figure", "object_id": 3, "part_index": 1}]
        }
    elif case == "section_classification":
        p["extraction"] = {"diagnostics": {"section_classification": [{"section_id": 44}]}}
    elif case == "xref_tier":
        p["extraction"] = {"diagnostics": {"xref_tier": [{"xref_id": 45, "tier": "direct"}]}}
    else:  # pragma: no cover - parametrize list is exhaustive
        raise AssertionError(f"unknown dangling-ref case: {case}")

    issues = [issue for issue in validate_export(p) if issue.code == "VAL_DANGLING_REF"]
    assert len(issues) == 1
    assert issues[0].count == 1


def test_duplicate_pk_flags_repeated_ids():
    """Two author rows sharing an author_id. Fails on base (no such code)."""
    p = _base()
    p["author"] = [
        {"author_id": 1, "given": "A", "family": "B"},
        {"author_id": 1, "given": "C", "family": "D"},
    ]
    assert "VAL_DUPLICATE_PK" in _codes(validate_export(p))


def test_duplicate_pk_clean_tables_are_silent():
    p = _base()
    p["author"] = [
        {"author_id": 1, "given": "A", "family": "B"},
        {"author_id": 2, "given": "C", "family": "D"},
    ]
    assert "VAL_DUPLICATE_PK" not in _codes(validate_export(p))
    assert "VAL_DANGLING_REF" not in _codes(validate_export(p))


# ── Quick Win 5: VAL_AUTHOR_OUTLIER, VAL_STATEMENT_ORPHAN,
#    bidirectional VAL_REF_COUNT_MISMATCH, VAL_SELF_CITATION_DISAGREEMENT ──


def test_author_outlier_over_64_without_dupes_is_nonblocking_warning():
    p = _base()
    p["author"] = [{"given": f"Given{i}", "family": f"Family{i}"} for i in range(65)]
    issues = [i for i in validate_export(p) if i.code == "VAL_AUTHOR_OUTLIER"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.WARNING
    assert issues[0].blocking is False
    assert issues[0].count == 65


def test_author_outlier_2x_full_list_duplication_is_error():
    p = _base()
    unique = [{"given": f"Given{i}", "family": f"Family{i}"} for i in range(5)]
    p["author"] = unique + unique
    issues = [i for i in validate_export(p) if i.code == "VAL_AUTHOR_OUTLIER"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.ERROR
    assert issues[0].count == 2


def test_author_outlier_over_64_with_2x_duplication_is_error():
    p = _base()
    unique = [{"given": f"Given{i}", "family": f"Family{i}"} for i in range(35)]
    p["author"] = unique + unique
    issues = [i for i in validate_export(p) if i.code == "VAL_AUTHOR_OUTLIER"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.ERROR


def test_author_outlier_common_name_in_medium_or_large_team_not_flagged_as_dupes():
    # 30 authors with 3 sharing a common name -> 10% < 15%, no VAL_AUTHOR_OUTLIER
    p = _base()
    p["author"] = [{"given": "J.", "family": "Wang"} for _ in range(3)] + [
        {"given": f"G{i}", "family": f"F{i}"} for i in range(27)
    ]
    assert "VAL_AUTHOR_OUTLIER" not in _codes(validate_export(p))

    # 80 authors with 3 sharing a common name -> warning for >64, NOT error for dupes
    p80 = _base()
    p80["author"] = [{"given": "J.", "family": "Wang"} for _ in range(3)] + [
        {"given": f"G{i}", "family": f"F{i}"} for i in range(77)
    ]
    issues = [i for i in validate_export(p80) if i.code == "VAL_AUTHOR_OUTLIER"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.WARNING


def test_statement_orphan_excludes_references_and_endnote_sections():
    p = _base()
    p["section"].extend(
        [
            {
                "section_id": 2,
                "header": "References",
                "section_type": "references",
                "parent_section_id": None,
            },
            {
                "section_id": 3,
                "header": "Notes",
                "section_type": "endnote",
                "parent_section_id": None,
            },
        ]
    )
    p["text"].extend(
        [
            {
                "text_id": 2,
                "section_id": 2,
                "text": "Smith A. Conflict of interest and ethical approval in clinical trials. 2020.",
            },
            {
                "text_id": 3,
                "section_id": 3,
                "text": "See data are available in Smith et al.",
            },
        ]
    )
    p["metadata"]["coi_statement"] = None
    p["metadata"]["ethics_statement"] = None
    p["metadata"]["data_availability"] = None
    assert "VAL_STATEMENT_ORPHAN" not in _codes(validate_export(p))


@pytest.mark.parametrize(
    ("text", "field_name"),
    [
        ("Competing interests: The authors declare none.", "coi_statement"),
        ("Conflit d'intérêt : aucun.", "coi_statement"),
        ("Conflit d\u2019intérêt : aucun.", "coi_statement"),
        ("Conflits d\u2019intérêts : néant.", "coi_statement"),
        ("Interessenkonflikt: Keine.", "coi_statement"),
        ("Funding statement: Supported by grant XYZ.", "funding_statement"),
        ("Data availability statement: Available upon request.", "data_availability"),
        ("Ethics approval was granted by the institutional review board.", "ethics_statement"),
        ("Avis du comité d\u2019éthique favorable.", "ethics_statement"),
        ("Comite\u0301 d\u02bce\u0301thique : approuvé.", "ethics_statement"),
    ],
)
def test_statement_orphan_detects_variant_and_multilingual_anchors(text, field_name):
    p = _base()
    p["text"].append({"text_id": 2, "section_id": 1, "text": text})
    p["metadata"][field_name] = None
    assert "VAL_STATEMENT_ORPHAN" in _codes(validate_export(p))


def test_statement_orphan_ignores_generic_single_words():
    p = _base()
    p["text"].append(
        {
            "text_id": 2,
            "section_id": 1,
            "text": "We discuss ethics, funding, and data in modern research.",
        }
    )
    p["metadata"]["ethics_statement"] = None
    p["metadata"]["funding_statement"] = None
    p["metadata"]["data_availability"] = None
    assert "VAL_STATEMENT_ORPHAN" not in _codes(validate_export(p))


def test_ref_count_mismatch_detects_oversplitting_via_visual_lines():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    p["text"] = [{"text_id": i, "section_id": 1, "text": f"ref {i}"} for i in range(10)]
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(20)]
    issues = [i for i in validate_export(p) if i.code == "VAL_REF_COUNT_MISMATCH"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.WARNING
    assert issues[0].blocking is False


def test_ref_count_mismatch_does_not_false_fire_on_multi_entry_blocks():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    # 6 multi-entry layout blocks (needs_segmentation=False style), 10 lines each = 60 visual lines
    p["text"] = [
        {
            "text_id": block_id,
            "section_id": 1,
            "text": "\n".join(f"[{block_id * 10 + j}] Author. Title. 2020." for j in range(10)),
        }
        for block_id in range(6)
    ]
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(60)]
    assert "VAL_REF_COUNT_MISMATCH" not in _codes(validate_export(p))


def test_ref_count_mismatch_uses_credible_source_starts_both_directions():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    # Single block with 30 visual lines (e.g. 10 3-line refs)
    p["text"] = [
        {
            "text_id": 1,
            "section_id": 1,
            "text": "\n".join(f"line {i}" for i in range(30)),
        }
    ]
    p["extraction"] = {"diagnostics": {"reference_yield": {"credible_source_starts": 10}}}
    # Over-splitting: 20 parsed entries > 10 * 1.5
    p["bib"] = [{"bib_id": i, "text_id": 1} for i in range(20)]
    assert "VAL_REF_COUNT_MISMATCH" in _codes(validate_export(p))

    # Under-extraction: 5 parsed entries, 10 > 5 * 1.3
    p["bib"] = [{"bib_id": i, "text_id": 1} for i in range(5)]
    assert "VAL_REF_COUNT_MISMATCH" in _codes(validate_export(p))

    # Balanced: 10 parsed entries vs 10 credible starts
    p["bib"] = [{"bib_id": i, "text_id": 1} for i in range(10)]
    assert "VAL_REF_COUNT_MISMATCH" not in _codes(validate_export(p))


def test_ref_count_mismatch_oversplit_suppressed_when_not_attempted():
    p = _base()
    p["section"] = [
        {
            "section_id": 1,
            "header": "References",
            "section_type": "references",
            "parent_section_id": None,
        }
    ]
    p["text"] = [{"text_id": i, "section_id": 1, "text": f"ref {i}"} for i in range(6)]
    p["bib"] = [{"bib_id": i, "text_id": None} for i in range(20)]
    p["extraction"] = {"fields": {"bib": {"state": "not_attempted"}}}
    assert "VAL_REF_COUNT_MISMATCH" not in _codes(validate_export(p))


def test_self_citation_disagreement_accepted_emits_warning_with_evidence():
    p = _base()
    p["extraction"] = {
        "diagnostics": {
            "self_citation": {
                "text_ids": [4, 5],
                "cue": "strong",
                "check": "doi_match",
                "accepted": True,
                "filled": [],
                "agreement": {"doi": "agree", "year": "disagree", "volume": "disagree"},
            }
        }
    }
    issues = [i for i in validate_export(p) if i.code == "VAL_SELF_CITATION_DISAGREEMENT"]
    assert len(issues) == 1
    assert issues[0].severity == IssueSeverity.WARNING
    assert issues[0].blocking is False
    assert issues[0].count == 2
    assert issues[0].evidence_ids == ("text:4", "text:5")
    assert "volume" in issues[0].message
    assert "year" in issues[0].message


def test_self_citation_disagreement_strong_cue_doi_or_title_mismatch_emits_warning():
    p = _base()
    p["extraction"] = {
        "diagnostics": {
            "self_citation": {
                "text_ids": [7],
                "cue": "strong",
                "check": "title_mismatch",
                "accepted": False,
                "filled": [],
                "agreement": {"title": "disagree"},
            }
        }
    }
    issues = [i for i in validate_export(p) if i.code == "VAL_SELF_CITATION_DISAGREEMENT"]
    assert len(issues) == 1
    assert issues[0].evidence_ids == ("text:7",)


def test_self_citation_disagreement_weak_unaccepted_or_all_agree_is_silent():
    p = _base()
    p["extraction"] = {
        "diagnostics": {
            "self_citation": {
                "text_ids": [7],
                "cue": "weak",
                "check": "doi_mismatch",
                "accepted": False,
                "filled": [],
                "agreement": {"doi": "disagree"},
            }
        }
    }
    assert "VAL_SELF_CITATION_DISAGREEMENT" not in _codes(validate_export(p))

    p["extraction"]["diagnostics"]["self_citation"] = {
        "text_ids": [7],
        "cue": "strong",
        "check": "doi_match",
        "accepted": True,
        "filled": [],
        "agreement": {"doi": "agree", "title": "agree"},
    }
    assert "VAL_SELF_CITATION_DISAGREEMENT" not in _codes(validate_export(p))

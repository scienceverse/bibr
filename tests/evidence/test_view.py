"""Tests for ``bibr.evidence.view`` and ``bibr view``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bibr.evidence.view import compute_paper_checks, content_blocks, render_view


def _rich_export() -> dict[str, Any]:
    return {
        "paper_id": "study_view",
        "schema_version": "13.0",
        "source": {
            "file_name": "study_view.pdf",
            "sha256": "c" * 64,
            "input_format": "pdf",
        },
        "metadata": {
            "title": "Testing Power at 10−10 Thresholds",
            "title_formatted": "Testing Power at 10<sup>−10</sup> Thresholds",
            "doi": "10.1234/view.2026.01",
            "paper_type": "empirical",
            "data_availability": "Data are on OSF at https://osf.io/abcde.",
            "coi_statement": "No conflicts declared.",
            "funding_statement": None,
            "ethics_statement": "Approved by IRB #42.",
        },
        "author": [
            {"author_id": 1, "given": "Ada", "family": "Vole", "literal": None},
            {"author_id": 2, "given": "Boris", "family": "Capybarov", "literal": None},
        ],
        "section": [
            {
                "section_id": 1,
                "header": "Abstract",
                "level": 1,
                "parent_section_id": None,
                "section_type": "abstract",
            },
            {
                "section_id": 2,
                "header": "1. Methods",
                "level": 1,
                "parent_section_id": None,
                "section_type": "method",
            },
            {
                "section_id": 3,
                "header": "2. Results",
                "level": 1,
                "parent_section_id": None,
                "section_type": "results",
            },
        ],
        "text": [
            {
                "text_id": 1,
                "paragraph_id": 1,
                "section_id": 1,
                "page_number": 1,
                "kind": "abstract",
                "text": "We found p < 10−10 across groups.",
                "formatted": "We found <i>p</i> &lt; 10<sup>−10</sup> across groups.",
            },
            {
                "text_id": 2,
                "paragraph_id": 2,
                "section_id": 2,
                "page_number": 2,
                "kind": "body",
                "text": "Following Ghost (2024) and Smith (2020), we recruited 80 people.",
                "formatted": None,
            },
            {
                "text_id": 3,
                "paragraph_id": 2,
                "section_id": 2,
                "page_number": 2,
                "kind": "body",
                "text": "All sessions used standardized hardware.",
                "formatted": None,
            },
            {
                "text_id": 4,
                "paragraph_id": 3,
                "section_id": 3,
                "page_number": 3,
                "kind": "body",
                "text": "Effect size was large (η2p = 0.42, p < .001).",
                "formatted": "Effect size was large (η<sup>2</sup><sub>p</sub> = 0.42, <i>p</i> &lt; .001).",
            },
            {
                "text_id": 5,
                "paragraph_id": 4,
                "section_id": None,
                "page_number": 3,
                "kind": "caption",
                "text": "Table 1. Group scores.",
                "formatted": None,
            },
            {
                "text_id": 6,
                "paragraph_id": 5,
                "section_id": None,
                "page_number": 3,
                "kind": "footnote",
                "text": "* Adjusted at 10−5.",
                "formatted": "* Adjusted at 10<sup>−5</sup>.",
            },
            {
                "text_id": 7,
                "paragraph_id": 6,
                "section_id": None,
                "page_number": 5,
                "kind": "reference",
                "text": "Smith, J. (2021). Real reference title. Journal, 10, 1-9.",
                "formatted": None,
            },
            {
                "text_id": 8,
                "paragraph_id": 7,
                "section_id": None,
                "page_number": 5,
                "kind": "reference",
                "text": "Orphan, A. (2019). Never cited in text. Archive, 4, 22-30.",
                "formatted": None,
            },
        ],
        "bib": [
            {
                "bib_id": 1,
                "text_id": 7,
                "authors": "Smith, J.",
                "year": 2021,
                "title": "Real reference title",
                "container": "Journal",
            },
            {
                "bib_id": 2,
                "text_id": 8,
                "authors": "Orphan, A.",
                "year": 2019,
                "title": "Never cited in text",
                "container": "Archive",
            },
        ],
        "xref": [
            {
                "xref_id": 1,
                "target_id": None,
                "xref_type": "bib",
                "contents": "Ghost (2024)",
                "text_id": 2,
                "start": 10,
                "end": 22,
            },
            {
                "xref_id": 2,
                "target_id": 1,
                "xref_type": "bib",
                "contents": "Smith (2020)",
                "text_id": 2,
                "start": 27,
                "end": 39,
            },
        ],
        "table": [
            {
                "table_id": 1,
                "label": "1",
                "section_id": 3,
                "text_id": 5,
                "page_number": 3,
                "caption": "Table 1. Group scores.",
                "html": "<table></table>",
                "contents": [["Group", "Mean | SD"], ["A", "1.20 | 0.30"]],
                "header_rows": 1,
            }
        ],
        "figure": [
            {
                "figure_id": 1,
                "label": "1",
                "section_id": 3,
                "text_id": None,
                "page_number": 4,
                "caption": "Figure 1. Accuracy plot.",
                "image": None,
            }
        ],
        "footnote": [{"footnote_id": 1, "label": "*", "text_id": 6}],
        "equation": [
            {
                "equation_id": 1,
                "label": "1",
                "latex": r"d = \frac{\mu_1 - \mu_2}{\sigma}",
                "section_id": 2,
                "paragraph_id": 2,
                "text_id": None,
                "page_number": 2,
            }
        ],
        "stat": [
            {
                "stat_id": 1,
                "text_id": 4,
                "start": 35,
                "end": 43,
                "grp_id": 1,
                "verbatim": "p < .001",
                "lhs": "p",
                "df": None,
                "comp": "<",
                "rhs": ".001",
            }
        ],
        "url": [
            {
                "url_id": 1,
                "href": "https://osf.io/abcde",
                "link_text": None,
                "text_id": None,
                "table_id": None,
                "where": "body",
            }
        ],
        "review_text": [
            {
                "review_text_id": 1,
                "review_id": 1,
                "paragraph_id": 1,
                "text": "Peer review comment that must stay excluded by default.",
            }
        ],
        "extraction": {
            "producer": {"name": "bibr", "version": "0.10.0", "build_sha": None},
            "completed_at": "2027-01-01T00:00:00Z",
            "settings": {"mode": "standard"},
            "ocr": {"backend": "text-layer", "model": None, "profile": None},
            "validation": {
                "errors": 0,
                "warnings": 1,
                "blocking": 0,
                "promotable": True,
                "issues": [
                    {
                        "code": "VAL_TABLE_SUSPECT",
                        "severity": "warning",
                        "message": "Table 1 has uneven row widths",
                        "origin_stage": "export",
                        "evidence_ids": ["table:1"],
                        "count": 1,
                        "blocking": False,
                    }
                ],
            },
            "warnings": [
                {"code": "REF_SEG_GEOM_CASCADE", "message": "routine cascade"},
                {
                    "code": "TEXT_LAYER_GLYPHS_UNMAPPED",
                    "message": "2 unmapped glyphs on page 3",
                },
            ],
        },
    }


def test_compute_paper_checks_detects_missing_uncited_year_mismatch_suspect_table_and_caveats():
    checks = compute_paper_checks(_rich_export())
    assert checks.has_findings
    assert len(checks.unmatched_citations) == 1
    assert checks.unmatched_citations[0]["contents"] == "Ghost (2024)"
    assert len(checks.uncited_references) == 1
    assert checks.uncited_references[0]["bib_id"] == 2
    assert len(checks.year_mismatches) == 1
    assert checks.year_mismatches[0]["bib_id"] == 1
    assert checks.year_mismatches[0]["bib_year"] == 2021
    assert checks.year_mismatches[0]["cited_years"] == [2020]
    assert 1 in checks.suspect_tables
    # High-signal warning kept; routine cascade filtered out.
    codes = [c["code"] for c in checks.caveats]
    assert "TEXT_LAYER_GLYPHS_UNMAPPED" in codes
    assert "REF_SEG_GEOM_CASCADE" not in codes


def test_render_view_preserves_scripts_interleaves_equations_and_excludes_reviews():
    text = render_view(_rich_export())
    assert "source_sha256: " + "c" * 64 in text
    assert "bibr_version: 0.10.0" in text
    assert "Testing Power at 10<sup>−10</sup> Thresholds" in text
    # Formatted sub/sup preserved while <i> stripped.
    assert "We found p < 10<sup>−10</sup> across groups." in text
    assert "<i>" not in text
    assert "η<sup>2</sup><sub>p</sub> = 0.42" in text
    # Checks block comes up front.
    assert "## Missing or Doubtful" in text
    assert "'Ghost (2024)'" in text
    assert "B2 Orphan, A." in text
    assert "reference year 2021" in text
    assert "TBL1" in text
    # Paragraph-level anchor spans sentences 2 and 3.
    assert "[P2 T2-3 p.2]" in text
    # Equation interleaved after paragraph 2, before results.
    assert text.index("[P2 T2-3 p.2]") < text.index("[EQ1 p.2]") < text.index("## [S3 results]")
    # Table marks suspect and escapes pipe inside cells.
    assert r"Mean \| SD" in text
    assert "[! suspect" in text
    # Peer review excluded by default.
    assert "Peer review comment" not in text

    with_reviews = render_view(_rich_export(), include_reviews=True)
    assert "Peer review comment" in with_reviews


def test_content_blocks_filter_and_anthropic_format():
    paper = _rich_export()
    blocks = content_blocks(paper, include=["method", "tables", "statements", "urls", "stats"])
    kinds = [b.kind for b in blocks]
    assert kinds[0] == "header"
    assert kinds[1] == "checks"
    assert "table" in kinds
    assert "statements" in kinds
    assert "urls" in kinds
    assert "stats" in kinds
    assert "figure" not in kinds
    assert "references" not in kinds
    # Only Methods section included (no Abstract or Results narrative paragraphs).
    para_sections = [b.section_type for b in blocks if b.kind == "paragraph"]
    assert para_sections == ["method"]

    # Anthropic Citations API shape.
    anth = blocks[0].to_anthropic_block()
    assert anth["type"] == "text"
    assert "study_view" in anth["text"]

    # Invalid filter raises ValueError.
    with pytest.raises(ValueError, match="unknown include filter"):
        content_blocks(paper, include=["not_a_real_filter"])


def test_formatted_invariant_falls_back_on_corrupted_formatted():
    paper = _rich_export()
    paper["text"][0]["formatted"] = "<script>alert(1)</script>We found p < 10−10 across groups."
    view = render_view(paper, include=["abstract"], include_checks=False)
    assert "<script>" not in view
    assert "We found p < 10−10 across groups." in view


def test_cli_view_markdown_and_blocks(tmp_path: Path):
    from bibr.local.cli.evidence import run_view
    from bibr.local.cli.parser import _build_parser

    export_path = tmp_path / "study.json"
    export_path.write_text(json.dumps(_rich_export()), encoding="utf-8")
    md_out = tmp_path / "view.md"
    blocks_out = tmp_path / "blocks.json"

    parser = _build_parser()
    assert run_view(parser.parse_args(["view", str(export_path), "-o", str(md_out)])) == 0
    assert "We found p < 10<sup>−10</sup> across groups." in md_out.read_text(encoding="utf-8")

    assert (
        run_view(
            parser.parse_args(
                [
                    "view",
                    str(export_path),
                    "--include",
                    "results,tables",
                    "--blocks",
                    "-o",
                    str(blocks_out),
                ]
            )
        )
        == 0
    )
    loaded_blocks = json.loads(blocks_out.read_text(encoding="utf-8"))
    assert loaded_blocks[0]["block_id"] == "header"
    assert any(b["kind"] == "table" for b in loaded_blocks)


def test_block_ids_are_unique_across_sections_and_stable_under_filters():
    paper = _rich_export()
    paper["text"][3]["paragraph_id"] = paper["text"][2]["paragraph_id"]
    paper["extraction"]["producer"]["build_sha"] = "a" * 40
    blocks = content_blocks(paper)
    assert len({block.block_id for block in blocks}) == len(blocks)
    assert all(block.to_dict()["build_sha"] == "a" * 40 for block in blocks)
    assert all(block.to_dict()["source_sha256"] == "c" * 64 for block in blocks)
    selected = content_blocks(paper, include=["results"])
    assert {block.block_id for block in selected} <= {block.block_id for block in blocks}


def test_caption_scripts_table_addresses_and_standalone_equation_order():
    paper = _rich_export()
    paper["text"][4].update(text="Error near 10−2", formatted="Error near 10<sup>−2</sup>")
    paper["text"][3]["paragraph_id"] = 4
    paper["equation"][0]["paragraph_id"] = 3
    blocks = content_blocks(paper)
    table = next(b for b in blocks if b.kind == "table")
    assert table.text_ids == (5,) and "10<sup>−2</sup>" in table.text
    ids = [b.block_id for b in blocks]
    assert ids.index("P2-T2") < ids.index("EQ1") < ids.index("S3")


def test_checks_are_export_observations_and_unbalanced_markup_is_discarded():
    paper = _rich_export()
    paper["text"][0]["formatted"] = "We found p &lt; 10<sup>−10 across groups."
    paper["xref"] = []
    paper["extraction"] = {}
    view = render_view(paper)
    assert "We found p < 10−10 across groups." in view
    assert "No flags in the available export" in view
    assert "0 uncited" not in view
    assert "crop unavailable" not in view

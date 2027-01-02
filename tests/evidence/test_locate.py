"""Tests for ``bibr.evidence.locate`` and ``bibr locate``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bibr.evidence.locate import (
    LOCATED_SCHEMA_VERSION,
    PaperLocator,
    locate_findings,
    locate_quote,
    write_located_findings,
)


def _sample_export(*, paper_id: str = "study_01", sha256: str = "a" * 64) -> dict[str, Any]:
    return {
        "paper_id": paper_id,
        "schema_version": "13.0",
        "source": {
            "file_name": f"{paper_id}.pdf",
            "sha256": sha256,
            "input_format": "pdf",
        },
        "metadata": {
            "title": "Effects of Sleep Deprivation on Working Memory",
            "abstract": "We tested 100 participants across two conditions.",
            "doi": "10.1234/example.2026.001",
            "paper_type": "empirical",
        },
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
                "text": "We tested N = 100 participants across two conditions.",
                "formatted": None,
            },
            {
                "text_id": 2,
                "paragraph_id": 2,
                "section_id": 2,
                "page_number": 3,
                "kind": "body",
                "text": "Sleep deprivation reduced accuracy (t(98) = 3.42, p < .001, r = −0.82).",
                "formatted": "Sleep deprivation reduced accuracy (<i>t</i>(98) = 3.42, <i>p</i> &lt; .001, <i>r</i> = −0.82).",
            },
            {
                "text_id": 3,
                "paragraph_id": 2,
                "section_id": 2,
                "page_number": 3,
                "kind": "body",
                "text": "Mean reaction time was 412.5 ms (p = 0.052) with an outlier threshold of 10−10.",
                "formatted": "Mean reaction time was 412.5 ms (<i>p</i> = 0.052) with an outlier threshold of 10<sup>−10</sup>.",
            },
            {
                "text_id": 4,
                "paragraph_id": 3,
                "section_id": 2,
                "page_number": 4,
                "kind": "body",
                "text": "Replication confirmed the primary effect size (p < .001) in group B.",
                "formatted": None,
            },
            {
                "text_id": 5,
                "paragraph_id": 4,
                "section_id": None,
                "page_number": 4,
                "kind": "caption",
                "text": "Table 1. Summary statistics by experimental group.",
                "formatted": None,
            },
            {
                "text_id": 6,
                "paragraph_id": 5,
                "section_id": None,
                "page_number": 4,
                "kind": "footnote",
                "text": "* Denotes p < .05 after Bonferroni correction.",
                "formatted": None,
            },
        ],
        "table": [
            {
                "table_id": 1,
                "label": "1",
                "section_id": 2,
                "text_id": 5,
                "page_number": 4,
                "caption": "Table 1. Summary statistics by experimental group.",
                "html": "<table><tr><th>Group</th><th>Mean</th><th>SD</th></tr><tr><td>Sleep</td><td>78.4</td><td>6.1</td></tr></table>",
                "contents": [
                    ["Group", "Mean", "SD"],
                    ["Sleep", "78.4", "6.1"],
                    ["Control", "89.2", "5.3"],
                ],
                "header_rows": 1,
            }
        ],
        "figure": [
            {
                "figure_id": 1,
                "label": "1",
                "section_id": 2,
                "text_id": None,
                "page_number": 5,
                "caption": "Figure 1. Reaction time distributions across trials.",
                "image": None,
            }
        ],
        "footnote": [{"footnote_id": 1, "label": "*", "text_id": 6}],
        "equation": [
            {
                "equation_id": 1,
                "label": "1",
                "latex": r"\alpha = \frac{k}{k - 1}",
                "section_id": 2,
                "paragraph_id": 2,
                "text_id": None,
                "page_number": 3,
            }
        ],
        "bib": [
            {
                "bib_id": 1,
                "text_id": None,
                "authors": "Smith, J.",
                "year": 2021,
                "title": "Memory under fatigue",
                "container": "Sleep Journal",
            }
        ],
        "review_text": [
            {
                "review_text_id": 1,
                "review_id": 1,
                "paragraph_id": 1,
                "text": "Reviewer 2 believes the control sample size was underpowered.",
            }
        ],
        "extraction": {
            "producer": {"name": "bibr", "version": "0.10.0", "build_sha": None},
            "completed_at": "2027-01-01T00:00:00Z",
        },
    }


def test_exact_quote_returns_exact_unicode_offsets_and_provenance():
    paper = _sample_export()
    res = locate_quote(paper, "reduced accuracy (t(98) = 3.42, p < .001, r = -0.82)")
    assert res.status == "found"
    assert res.paper_id == "study_01"
    assert res.source_sha256 == "a" * 64
    assert res.bibr_version == "0.10.0"
    assert not res.sign_or_operator_diff
    assert len(res.matches) == 1
    m = res.matches[0]
    assert m.where == "text"
    assert m.text_id == 2
    assert m.end_text_id == 2
    assert m.page == 3
    assert m.section_id == 2
    sentence = paper["text"][1]["text"]
    assert m.start is not None and m.end is not None
    assert sentence[m.start : m.end] == m.matched_text
    assert m.matched_text == "reduced accuracy (t(98) = 3.42, p < .001, r = −0.82)"


def test_spans_multiple_adjacent_sentences():
    paper = _sample_export()
    res = locate_quote(
        paper,
        "r = -0.82). Mean reaction time was 412.5 ms",
    )
    assert res.status == "found"
    assert len(res.matches) == 1
    m = res.matches[0]
    assert m.text_id == 2
    assert m.end_text_id == 3
    assert m.page == 3
    assert m.end_page == 3


def test_never_accepts_altered_digits_even_when_one_digit_differs():
    paper = _sample_export()
    # One digit changed: 3.42 -> 3.43; must NOT match.
    res = locate_quote(
        paper,
        "Sleep deprivation reduced accuracy (t(98) = 3.43, p < .001, r = -0.82).",
    )
    assert res.status == "not_found"
    assert res.matches == ()


def test_rejects_mid_number_substring_matches():
    paper = _sample_export()
    # N = 10 must not match inside "N = 100"; p = 0.05 must not match inside "p = 0.052".
    assert locate_quote(paper, "We tested N = 10").status == "not_found"
    assert locate_quote(paper, "p = 0.05").status == "not_found"


def test_flags_sign_and_operator_differences_explicitly():
    paper = _sample_export()

    # "<" flipped to ">" -> alnum matches, but MUST flag found_punctuation_diff + sign diff!
    flipped = locate_quote(paper, "t(98) = 3.42, p > .001, r = -0.82")
    assert flipped.status == "found_punctuation_diff"
    assert flipped.sign_or_operator_diff is True
    assert flipped.matches[0].sign_or_operator_diff is True

    # Dropped minus sign: r = 0.82 vs r = -0.82.
    unsigned = locate_quote(paper, "p < .001, r = 0.82")
    assert unsigned.status == "found_punctuation_diff"
    assert unsigned.sign_or_operator_diff is True

    # Shifted decimal point: 41.25 vs 412.5.
    decimal_shift = locate_quote(paper, "Mean reaction time was 41.25 ms")
    assert decimal_shift.status == "found_punctuation_diff"
    assert decimal_shift.sign_or_operator_diff is True

    # Benign punctuation diff (semicolon instead of comma): sign_or_operator_diff stays False.
    benign = locate_quote(paper, "t(98) = 3.42; p < .001; r = -0.82")
    assert benign.status == "found_punctuation_diff"
    assert benign.sign_or_operator_diff is False


def test_detached_leading_minus_is_never_exact():
    paper = _sample_export()
    # Bare "0.82" inside "−0.82" must not claim exact match.
    res = locate_quote(paper, "0.82")
    assert res.status == "found_punctuation_diff"
    assert res.sign_or_operator_diff is True


@pytest.mark.parametrize(
    ("printed", "equivalent", "changed"),
    [
        ("∼", "~", "≈"),
        ("∼", r"\sim", "="),
        ("≦", "≤", "≧"),
        ("≧", "≥", "≦"),
        ("≦", r"\leqq", "≥"),
        ("≧", r"\geqq", "≤"),
        ("≦", "<=", "<"),
        ("≧", ">=", ">"),
        ("∓", r"\mp", "±"),
    ],
)
def test_equivalent_signs_locate_the_printed_text_but_changed_or_missing_ones_differ(
    printed, equivalent, changed
):
    source = f"Result x {printed} 0.05"
    paper = {"text": [{"text": source}]}
    same = locate_quote(paper, f"x {equivalent} 0.05")
    assert same.status == "found" and not same.sign_or_operator_diff
    (hit,) = same.matches
    assert source[hit.start : hit.end] == hit.matched_text == f"x {printed} 0.05"
    for sign in ("", changed):
        different = locate_quote(paper, f"x {sign} 0.05")
        assert different.status == "found_punctuation_diff" and different.sign_or_operator_diff
    assert locate_quote(paper, f"x {equivalent} 0.06").status == "not_found"


def test_delatex_and_unicode_exponents_locate_cleanly():
    paper = _sample_export()
    # LaTeX wrapped statistic matches plain text.
    r1 = locate_quote(paper, r"$\mathrm{t}(98) = 3.42, p \lt .001$")
    assert r1.status == "found"
    assert r1.matches[0].text_id == 2

    # Unicode superscript 10⁻¹⁰ and LaTeX $10^{-10}$ match flattened "10−10".
    r2 = locate_quote(paper, "outlier threshold of 10⁻¹⁰")
    assert r2.status == "found"
    assert r2.matches[0].text_id == 3

    r3 = locate_quote(paper, r"outlier threshold of $10^{-10}$")
    assert r3.status == "found"
    assert r3.matches[0].text_id == 3


def test_multiple_occurrences_are_all_listed():
    paper = _sample_export()
    res = locate_quote(paper, "p < .001")
    assert res.status == "found"
    assert [m.text_id for m in res.matches] == [2, 4]


def test_spliced_and_partial_quotes():
    paper = _sample_export()
    spliced = locate_quote(
        paper,
        "Sleep deprivation reduced accuracy ... Replication confirmed the primary effect size",
    )
    assert spliced.status == "found_in_pieces"
    assert len(spliced.pieces) == 2
    assert spliced.unmatched_pieces == ()
    assert spliced.pieces[0].matches[0].text_id == 2
    assert spliced.pieces[1].matches[0].text_id == 4

    partial = locate_quote(
        paper,
        "Sleep deprivation reduced accuracy ... This second sentence was invented by a model",
    )
    assert partial.status == "partly_found"
    assert len(partial.pieces) == 2
    assert len(partial.unmatched_pieces) == 1
    assert "invented" in partial.unmatched_pieces[0]


def test_locates_table_cells_captions_footnotes_figures_equations_and_excludes_reviews():
    paper = _sample_export()
    loc = PaperLocator(paper)

    # Table cell match.
    tbl_res = loc.locate("Sleep | 78.4 | 6.1")
    assert tbl_res.status == "found"
    assert tbl_res.matches[0].where == "table"
    assert tbl_res.matches[0].table_id == 1
    assert tbl_res.matches[0].page == 4

    # Caption match in text[] carries table_id link.
    cap_res = loc.locate("Summary statistics by experimental group.")
    assert cap_res.status == "found"
    assert cap_res.matches[0].text_id == 5
    assert cap_res.matches[0].table_id == 1

    # Footnote match carries footnote_id link.
    fn_res = loc.locate("Bonferroni correction")
    assert fn_res.status == "found"
    assert fn_res.matches[0].text_id == 6
    assert fn_res.matches[0].footnote_id == 1

    # Unlinked figure caption.
    fig_res = loc.locate("Reaction time distributions across trials.")
    assert fig_res.status == "found"
    assert fig_res.matches[0].where == "figure"
    assert fig_res.matches[0].figure_id == 1

    # Equation match (verbatim and plain).
    eq_res = loc.locate(r"\alpha = \frac{k}{k - 1}")
    assert eq_res.status == "found"
    assert eq_res.matches[0].where == "equation"
    assert eq_res.matches[0].equation_id == 1
    assert eq_res.matches[0].start == 0

    # Peer-review text excluded by default, found only when opt-in.
    assert loc.locate("Reviewer 2 believes the control sample size was underpowered.").status == (
        "not_found"
    )
    opt_in = locate_quote(
        paper,
        "Reviewer 2 believes the control sample size was underpowered.",
        include_reviews=True,
    )
    assert opt_in.status == "found"
    assert opt_in.matches[0].where == "review"


def test_barrier_prevents_matching_across_unrelated_captions_and_footnotes():
    paper = _sample_export()
    # End of caption text_id=5 immediately followed by start of footnote text_id=6 must NOT bridge.
    res = locate_quote(paper, "experimental group. * Denotes p < .05")
    assert res.status == "not_found"


def test_locate_findings_checks_source_sha256_and_missing_paper():
    paper = _sample_export(paper_id="study_01", sha256="a" * 64)
    findings = [
        {"paper_id": "study_01", "quote": "reduced accuracy", "note": "ok"},
        {
            "paper_id": "study_01",
            "source_sha256": "b" * 64,
            "quote": "reduced accuracy",
        },
        {"paper_id": "missing_paper", "quote": "anything"},
        {"quote": "N = 100 participants"},  # single-paper default
    ]
    rows = list(locate_findings({"study_01": paper}, findings))
    assert [r["status"] for r in rows] == [
        "found",
        "source_mismatch",
        "paper_not_found",
        "found",
    ]
    assert rows[0]["schema_version"] == LOCATED_SCHEMA_VERSION
    assert rows[0]["finding"]["note"] == "ok"
    assert rows[1]["error"] is not None
    assert rows[3]["matches"][0]["text_id"] == 1


def test_cli_locate_end_to_end(tmp_path: Path):
    from bibr.local.cli.evidence import run_locate
    from bibr.local.cli.parser import _build_parser

    paper = _sample_export()
    export_path = tmp_path / "study_01.json"
    export_path.write_text(json.dumps(paper), encoding="utf-8")

    findings_path = tmp_path / "findings.jsonl"
    findings_path.write_text(
        "\n".join(
            [
                json.dumps({"paper_id": "study_01", "quote": "t(98) = 3.42, p < .001"}),
                json.dumps({"paper_id": "study_01", "quote": "t(98) = 3.42, p > .001"}),
                json.dumps({"paper_id": "study_01", "quote": "completely invented claim"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "located.jsonl"

    parser = _build_parser()
    args = parser.parse_args(["locate", str(export_path), str(findings_path), "-o", str(out_path)])
    assert run_locate(args) == 0

    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [row["status"] for row in lines] == [
        "found",
        "found_punctuation_diff",
        "not_found",
    ]
    assert lines[1]["sign_or_operator_diff"] is True


def test_write_located_findings_summary(tmp_path: Path):
    paper = _sample_export()
    out = tmp_path / "out.jsonl"
    summary = write_located_findings(
        {"study_01": paper},
        [
            {"paper_id": "study_01", "quote": "reduced accuracy"},
            {"paper_id": "study_01", "quote": ""},
        ],
        out,
    )
    assert summary.total == 2
    assert summary.by_status == {"found": 1, "empty": 1}
    assert summary.papers_used == 1
    assert summary.sign_or_operator_diffs == 0


def test_empty_quote_and_invalid_paper_type():
    paper = _sample_export()
    assert locate_quote(paper, "   ").status == "empty"
    with pytest.raises(TypeError):
        locate_quote(12345, "hello")


def test_source_and_build_pins_fail_closed_and_ambiguous_hash_requires_id():
    paper = _sample_export()
    paper["extraction"]["producer"]["build_sha"] = "b" * 40
    quote = {"quote": "reduced accuracy", "source_sha256": "a" * 64}
    pins = [
        {"build_sha": "b" * 40},
        {"build_sha": "c" * 40},
        {"bibr_version": "0.9.9"},
        {"producer_name": "other"},
    ]
    rows = list(locate_findings({"study_01": paper}, [quote | pin for pin in pins]))
    assert rows[0]["build_sha"] == "b" * 40
    assert rows[0]["export_schema_version"] == "13.0"
    assert rows[0]["status"] == "found"
    assert all(r["status"] == "source_mismatch" and not r["matches"] for r in rows[1:])
    other = _sample_export(paper_id="other")
    ambiguous = next(locate_findings({"study_01": paper, "other": other}, [quote]))
    assert ambiguous["status"] == "paper_not_found"
    other["source"]["sha256"] = None
    assert next(locate_findings({"other": other}, [quote]))["status"] == "source_mismatch"
    with pytest.raises(ValueError, match="paper_id"):
        list(locate_findings({"wrong": paper}, [quote]))


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        ("N = 1,000", "N = 1"),
        ("rate = 3e-4", "rate = 3"),
        ("rate = − 0.82", "0.82"),
        ("value = 12%", "value = 12"),
        ("days 1 2", "days 12"),
        ("rate = 10²", "rate = 102"),
        ("rate = 102", "rate = 10²"),
        ("rate = 10−2", "rate = 10^{-2}"),
        ("p < .05", "p > .05"),
        ("p ≦ 0.052", "p ≤ 0.05"),
        ("p ≧ 10⁻⁵", "p ≥ 10"),
        ("p ≦ 10−5", "p ≤ 10"),
        ("p ∼ 1.5 × 10⁻⁵", "p ~ 1.5"),
        ("p ≦ 1.5e−5", "p ≤ 1.5"),
        ("p ≧ 1.5 %", "p ≥ 1.5"),
        ("p ∼ 10⁻⁵", "p ~ 10⁵"),
        ("p ∼ 0.05", "p ~ 00.5"),
        ("r = ∓0.82", "0.82"),
        ("∼0.05", "0.05"),
        ("≦0.05", "0.05"),
        ("≧0.05", "0.05"),
    ],
)
def test_numeric_changes_never_match_cleanly(source, quote):
    result = locate_quote({"text": [{"text": source}]}, quote)
    assert result.status == "not_found" or (
        result.status == "found_punctuation_diff" and result.sign_or_operator_diff
    )


def test_script_marks_from_view_map_back_to_plain_offsets():
    paper = _sample_export()
    text = paper["text"][2]["text"]
    for quote in ("threshold of 10<sup>−10</sup>", "threshold of 10⁻¹⁰", "threshold of 10^{-10}"):
        result = locate_quote(paper, quote)
        assert result.status == "found"
        hit = result.matches[0]
        assert text[hit.start : hit.end] == hit.matched_text == "threshold of 10−10"
    assert locate_quote(paper, "threshold of 10−10").sign_or_operator_diff
    assert locate_quote(paper, "threshold of 10").status == "not_found"


def test_legacy_provenance_row_addresses_and_truncation():
    paper = _sample_export()
    paper["extraction"] = {"bibr_version": "0.9.6", "build_sha": "c" * 40}
    locator = PaperLocator(paper)
    result = locator.locate("78.4 | 6.1")
    assert result.build_sha == "c" * 40 and result.bibr_version == "0.9.6"
    hit = result.matches[0]
    assert hit.row_index == 1 and hit.field_name == "contents"
    cells = paper["table"][0]["contents"][hit.row_index]
    assert " | ".join(cells)[hit.start : hit.end] == hit.matched_text
    assert locator.locate("6.1 Control").status == "not_found"
    assert locator.locate("p < .001", max_matches=1).truncated
    with pytest.raises(ValueError, match="max_matches"):
        locator.locate("p < .001", max_matches=0)
    assert locator.locate("Sleep deprivation reduced accuracy … p = .0007").status == "partly_found"
    assert locator.locate("two conditions. Sleep deprivation").status == "not_found"


def test_a_row_cannot_be_assembled_from_other_rows():
    paper = _sample_export()
    paper["table"][0]["contents"] = [
        ["Treatment cohort", "74.500", "8.112"],
        ["Comparison cohort", "74.501", "8.112"],
    ]
    assert locate_quote(paper, "Treatment cohort | 74.501 | 8.112").status == "not_found"


def test_merged_table_rows_show_extent_and_review_ids_stay_separate():
    from bibr.evidence.view import content_blocks

    paper = _sample_export()
    paper["extraction"]["float_parts"] = [
        {"object_type": "table", "object_id": 1, "page_number": page, "part_index": i}
        for i, page in enumerate([4, 5], 1)
    ]
    block = next(b for b in content_blocks(paper) if b.kind == "table")
    assert block.end_page == 5 and "[TBL1 p.4-5]" in block.text
    result = locate_quote(paper, block.text.splitlines()[-1])
    assert result.status == "found"
    (hit,) = result.matches
    assert (hit.page, hit.end_page, hit.row_index) == (4, 5, 2)
    (review,) = locate_quote(paper, "Reviewer 2 believes", include_reviews=True).matches
    assert review.review_text_id == 1 and review.text_id is None
    assert locate_quote(paper, "2. Results").matches[0].page is None

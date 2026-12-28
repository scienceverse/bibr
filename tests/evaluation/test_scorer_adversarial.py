"""Adversarial unit tests proving the Phase 0 evaluators catch 100% of audited loopholes
with zero false alarms on valid controls.

Covers every defect reproduced in the R2 / Challenger 2 / GPT Astra 6.3 max / Opus 5.6 Xhigh audits:
1. Missing prediction papers (``missing_pred``), explicit ``planned_ids`` manifests, invalid JSON
   predictions, and unambiguous ``teds`` (matched) vs ``teds_e2e`` / ``teds_e2e_macro``
2. Duplicated / hallucinated extra tables (even on papers with a picture or headerless table),
   permutation-invariant duplicates, cross-table value/power leakage prevention, and mixed
   headed/unheaded grids
3. Shifted columns, wrong col-0 numeric values, impossible placement count invariants (``Dose: 5``
   vs ``5 mg`` / ``Group 5``), and stub-label exclusions
4. Reversed / altered p-value comparators (``p < .05`` vs ``p > .05`` inline and in tables) and
   table-owned scientific-notation powers
5. European decimal commas (``0,019``, ``p = 0,04``, ``t(28) = 3,42``) vs thousands separators
   (``1,234``, ``0,05 (n=1,234)``, ``1,000,000``), list/interval syntax (``[1,2]``, ``1, 2, 3``),
   unspaced decimal dfs (``F(1,97.5) = 3,42``, ``F(1.5,45.2) = 3.10``), glued citation p-values
   (``p < .001.12``), and malformed numeric tokens (never raising ``ValueError``)
6. Shape-only zero-content-overlap table matching rejection, atomic numeric tokens (``0.12`` vs
   ``0.56``), bare generic caption rejection (``Table 1``), hierarchical caption numbers
   (``Table 3.1`` != ``Table 3.2``), and twin-table non-swapping (``Table 2`` vs ``Table 3``)
7. Unheaded (``header_rows=0``), flattened ``contents`` with ``header_rows=2``, and multi-grid
   tables without reusing exhausted predicted pieces
8. 0-statement JATS papers: true hallucinations caught, printed-but-untagged-in-XML non-FP control,
   filler-padded untagged statements caught, cross-section ``after_heading()`` blocked, weak
   ``Disclosure`` isolation, and body hallucination/duplication precision
9. ``cluster_bootstrap_ci`` / ``summarize_metric`` with ``n_clusters < 2`` (both continuous and
   binary ``[1]`` return ``ci_95=None`` and ``ci_status="insufficient_clusters"``)
10. Furniture URL drop detection & preservation in ``aspect_metrics.score_urls``
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from bibr.input.xml_entities import parse_xml
from evaluation.aspect_metrics import score_urls
from evaluation.evaluate import METRICS_VERSION
from evaluation.jats_metrics import (
    JATS_METRICS_VERSION,
    Answers,
    read_key,
    read_prediction,
    score,
    summarise,
)
from evaluation.jats_statements import after_heading, holds_little_else
from evaluation.jats_tables import make_grid, score_places
from evaluation.jats_text import number_relations, numbers, p_values, statistics
from evaluation.stats import cluster_bootstrap_ci, paired_bootstrap_delta_ci, summarize_metric
from evaluation.table_metrics import (
    TABLE_METRICS_VERSION,
    _table_match_affinity,
    evaluate_table_exports,
    parse_table,
    score_paper_tables,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _jats(body: str = "", back: str = "", front: str = "") -> bytes:
    return (
        f'<article xmlns:mml="http://www.w3.org/1998/Math/MathML">'
        f"<front><article-meta>{front}</article-meta></front>"
        f"<body>{body}</body><back>{back}</back></article>"
    ).encode()


def _key(page: str = "", **parts: str) -> Answers:
    return read_key(parse_xml(_jats(**parts)), page)


def _export(*texts: str, **more) -> dict:
    sections, rows = [], []
    for i, s in enumerate(texts, 1):
        heading, _, content = s.partition(":: ")
        if content:
            sections.append({"section_id": i, "header": heading, "section_type": "unknown"})
        rows.append({"text_id": i, "text": content or s, "section_id": i if content else None})
    return {"text": rows, "section": sections, "metadata": {}, **more}


def _score(asked: Answers, given: dict) -> dict[str, list[int]]:
    return score(asked, read_prediction(given, None, asked))


def _grid(text: str, head: int | None = 1):
    def cell(s: str) -> tuple[int, int, str]:
        s, _, cols = s.strip().partition(">")
        s, _, rows = s.partition("^")
        return int(rows or 1), int(cols or 1), s

    return make_grid(
        [[cell(s) for s in line.split("|")] for line in text.strip().split("\n")], head
    )


HTML_T1 = (
    "<table><thead><tr><th>Group</th><th>Mean</th><th>p</th></tr></thead>"
    "<tbody><tr><td>Control</td><td>12.4</td><td>0.03</td></tr>"
    "<tr><td>Treated</td><td>18.1</td><td>0.001</td></tr></tbody></table>"
)
HTML_T2 = (
    "<table><thead><tr><th>Factor</th><th>Beta</th><th>SE</th></tr></thead>"
    "<tbody><tr><td>Age</td><td>0.42</td><td>0.11</td></tr>"
    "<tr><td>Income</td><td>-0.19</td><td>0.08</td></tr></tbody></table>"
)


# ---------------------------------------------------------------------------
# 1. Missing prediction papers, planned_ids manifest, and unambiguous TEDS keys
# ---------------------------------------------------------------------------


def test_missing_prediction_paper_penalizes_recall_f1_and_end_to_end_teds(tmp_path):
    assert METRICS_VERSION >= 9
    assert TABLE_METRICS_VERSION >= 3
    gold_dir = tmp_path / "gold"
    pred_dir = tmp_path / "pred"
    gold_dir.mkdir()
    pred_dir.mkdir()

    # Planned cohort: 2 papers with 1 and 2 gold tables respectively.
    (gold_dir / "p1.json").write_text(json.dumps({"table": [{"html": HTML_T1}]}), encoding="utf-8")
    (gold_dir / "p2.json").write_text(
        json.dumps({"table": [{"html": HTML_T1}, {"html": HTML_T2}]}), encoding="utf-8"
    )
    # Candidate only emits p1.json; p2.json is completely missing!
    (pred_dir / "p1.json").write_text(json.dumps({"table": [{"html": HTML_T1}]}), encoding="utf-8")

    rep = evaluate_table_exports(pred_dir, gold_dir, planned_ids=["p1", "p2"])
    assert rep["papers_planned"] == 2
    assert rep["papers_present"] == 1
    assert rep["papers_missing"] == 1
    assert rep["missing_ids"] == ["p2"]
    assert rep["missing_rate"] == pytest.approx(0.5)

    # Full-cohort gold denominator includes p2's 2 missed tables (total 3, matched 1).
    summary = rep["simple_summary"]
    assert summary["gold_tables"] == 3
    assert summary["pred_tables"] == 1
    assert summary["matched_tables"] == 1
    assert summary["tables_found_recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["tables_found_f1"] == pytest.approx(0.5, abs=1e-4)

    # metrics["teds"] stays matched-only (compare_release.py compatibility) with
    # insufficient_clusters=True (only 1 matched paper), while explicit end-to-end keys drop to 0.5!
    assert rep["metrics"]["teds"]["mean"] == pytest.approx(1.0)
    assert rep["metrics"]["teds"]["insufficient_clusters"] is True
    assert rep["metrics"]["teds"]["ci_95"] is None
    assert rep["metrics"]["teds_e2e_macro"]["mean"] == pytest.approx(0.5)
    assert rep["metrics"]["teds_e2e_macro"]["n"] == 2
    assert rep["corpus_metrics"]["teds_conditional"] == pytest.approx(1.0)
    assert rep["corpus_metrics"]["teds_e2e"] == pytest.approx(0.5)
    assert rep["corpus_metrics"]["teds_e2e_corpus"] == pytest.approx(0.5)
    assert rep["corpus_metrics"]["teds_e2e_macro"] == pytest.approx(0.5)
    assert summary["teds"] == pytest.approx(1.0)
    assert summary["teds_e2e"] == pytest.approx(0.5)
    assert summary["teds_e2e_corpus"] == pytest.approx(0.5)
    assert summary["teds_e2e_macro"] == pytest.approx(0.5)
    assert summary["grits_top_e2e"] == pytest.approx(0.5)
    assert summary["grits_con_e2e"] == pytest.approx(0.5)

    by_id = {row["paper_id"]: row for row in rep["per_paper"]}
    assert by_id["p2"]["missing_pred"] is True
    assert by_id["p2"]["teds_e2e"] == 0.0
    assert by_id["p2"]["teds_matched"] is None


def test_planned_ids_rejects_missing_gold_and_handles_corrupt_or_unexpected_preds(tmp_path):
    gold_dir = tmp_path / "gold"
    pred_dir = tmp_path / "pred"
    gold_dir.mkdir()
    pred_dir.mkdir()
    (gold_dir / "p1.json").write_text(json.dumps({"table": [{"html": HTML_T1}]}), encoding="utf-8")

    # Missing gold file in planned_ids must fail loudly instead of silently disappearing.
    with pytest.raises(FileNotFoundError, match="p_missing_gold"):
        evaluate_table_exports(pred_dir, gold_dir, planned_ids=["p1", "p_missing_gold"])

    # Corrupt prediction JSON is scored as an empty failed export, and unexpected pred files recorded.
    (pred_dir / "p1.json").write_text("{not valid json", encoding="utf-8")
    (pred_dir / "rogue_extra.json").write_text(json.dumps({"table": []}), encoding="utf-8")
    rep = evaluate_table_exports(pred_dir, gold_dir, planned_ids=["p1"])
    assert rep["papers_missing"] == 1
    assert rep["invalid_pred_ids"] == ["p1"]
    assert rep["unexpected_pred_ids"] == ["rogue_extra"]
    assert rep["per_paper"][0]["invalid_pred"] is True
    assert rep["simple_summary"]["tables_found_f1"] == 0.0
    assert rep["simple_summary"]["teds_e2e"] == 0.0


def test_teds_e2e_corpus_vs_teds_e2e_macro_are_distinct_when_table_counts_differ(tmp_path):
    gold_dir = tmp_path / "gold"
    pred_dir = tmp_path / "pred"
    gold_dir.mkdir()
    pred_dir.mkdir()

    # p1: 1 gold table, 1 exact pred (paper e2e = 1.0)
    (gold_dir / "p1.json").write_text(json.dumps({"table": [{"html": HTML_T1}]}), encoding="utf-8")
    (pred_dir / "p1.json").write_text(json.dumps({"table": [{"html": HTML_T1}]}), encoding="utf-8")
    # p2: 3 gold tables, 0 pred tables (paper e2e = 0.0)
    (gold_dir / "p2.json").write_text(
        json.dumps({"table": [{"html": HTML_T1}, {"html": HTML_T2}, {"html": HTML_T1}]}),
        encoding="utf-8",
    )
    (pred_dir / "p2.json").write_text(json.dumps({"table": []}), encoding="utf-8")

    rep = evaluate_table_exports(pred_dir, gold_dir, planned_ids=["p1", "p2"])
    # Corpus micro: 2 * 1.0 / (4 + 1) = 0.4; Paper macro: mean([1.0, 0.0]) = 0.5
    assert rep["corpus_metrics"]["teds_e2e_corpus"] == pytest.approx(0.4)
    assert rep["corpus_metrics"]["teds_e2e_macro"] == pytest.approx(0.5)
    assert rep["simple_summary"]["teds_e2e"] == pytest.approx(0.4)
    assert rep["simple_summary"]["teds_e2e_macro"] == pytest.approx(0.5)
    assert rep["metrics"]["teds_e2e_macro"]["mean"] == pytest.approx(0.5)
    assert rep["metrics"]["teds"]["mean"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Per-table exclusions, permutation-invariant duplicates, cross-table leakage,
#    mixed headed/unheaded grids, and table-owned powers
# ---------------------------------------------------------------------------


def test_picture_table_does_not_mask_hallucinated_extra_table():
    assert JATS_METRICS_VERSION >= 2
    body = """
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>
      <tbody><tr><td>A</td><td>12.4</td><td>0.03</td></tr></tbody>
    </table></table-wrap>
    <table-wrap><label>Table 2</label><table>
      <thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>
      <tbody><tr><td>B</td><td>15.8</td><td>0.02</td></tr></tbody>
    </table></table-wrap>
    <table-wrap><label>Table 3</label><table>
      <thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>
      <tbody><tr><td>C</td><td>19.1</td><td>0.01</td></tr></tbody>
    </table></table-wrap>
    <table-wrap><label>Table 4</label><graphic href="t4.png"/></table-wrap>
    """
    asked = _key(body=body)
    pred_tables = [
        {
            "label": "Table 1",
            "html": "<table><thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>"
            "<tbody><tr><td>A</td><td>12.4</td><td>0.03</td></tr></tbody></table>",
        },
        {
            "label": "Table 2",
            "html": "<table><thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>"
            "<tbody><tr><td>B</td><td>15.8</td><td>0.02</td></tr></tbody></table>",
        },
        {
            "label": "Table 3",
            "html": "<table><thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>"
            "<tbody><tr><td>C</td><td>19.1</td><td>0.01</td></tr></tbody></table>",
        },
        {
            "label": "Table 99",
            "html": "<table><thead><tr><th>Fake</th><th>Val</th><th>p</th></tr></thead>"
            "<tbody><tr><td>X</td><td>999.1</td><td>0.999</td></tr>"
            "<tr><td>Y</td><td>888.2</td><td>0.888</td></tr></tbody></table>",
        },
    ]
    out = _score(asked, _export(table=pred_tables))
    assert out["tab_found"] == [3, 4, 4, 3]
    assert out["tab_num"] == [6, 10, 6, 6]
    assert out["tab_val"] == [6, 10, 6, 6]
    assert out["tab_p"] == [3, 5, 3, 3]
    assert out["cell_place"] == [6, 10, 6, 6]
    assert out["cell_named"] == [6, 10, 6, 6]

    summary = summarise({"p1": out})
    for m in ("tab_num", "tab_val", "tab_p", "cell_place", "cell_named"):
        assert summary[m]["precision"] == pytest.approx(0.6)
        assert summary[m]["recall"] == pytest.approx(1.0)


def test_headerless_table_and_mixed_headed_unheaded_grids_scoped_per_grid():
    # Two separate tables: Table 1 headed, Table 2 headerless + hallucinated Table 99
    body = """
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>
      <tbody><tr><td>A</td><td>12.4</td><td>0.03</td></tr></tbody>
    </table></table-wrap>
    <table-wrap><label>Table 2</label><table>
      <tbody><tr><td>Row1</td><td>7.1</td></tr></tbody>
    </table></table-wrap>
    """
    asked = _key(body=body)
    pred_tables = [
        {
            "label": "Table 1",
            "html": "<table><thead><tr><th>Gene</th><th>Mean</th><th>p</th></tr></thead>"
            "<tbody><tr><td>A</td><td>12.4</td><td>0.03</td></tr></tbody></table>",
        },
        {
            "label": "Table 2",
            "header_rows": 0,
            "html": "<table><tbody><tr><td>Row1</td><td>7.1</td></tr></tbody></table>",
        },
        {
            "label": "Table 99",
            "html": "<table><thead><tr><th>Fake</th><th>Val</th><th>p</th></tr></thead>"
            "<tbody><tr><td>Z</td><td>999</td><td>0.01</td></tr></tbody></table>",
        },
    ]
    out = _score(asked, _export(table=pred_tables))
    assert out["tab_found"] == [2, 3, 2, 2]
    assert out["tab_num"] == [3, 5, 3, 3]
    assert out["cell_place"] == [3, 5, 3, 3]
    assert out["tab_val"] == [2, 4, 2, 2]
    assert out["tab_p"] == [1, 2, 1, 1]
    assert out["cell_named"] == [2, 4, 2, 2]

    # GPT Astra probe 2B: appending an unheaded continuation grid inside the SAME table must NOT
    # wipe out asked_named=1 -> 0 for the preceding headed grid!
    g_headed = _grid("Item | Score\nA | 12.4", head=1)
    g_unheaded = _grid("B | 15.8", head=0)
    places = score_places([[g_headed, g_unheaded]], [(0, g_headed), (0, g_unheaded)])
    assert places.asked == 2
    assert places.placed == 2
    assert places.asked_named == 1
    assert places.given_named == 1
    assert places.named == 1


def test_duplicated_table_labels_are_permutation_invariant_and_preserve_continuations():
    body = """
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Item</th><th>Val</th></tr></thead>
      <tbody>
        <tr><td>One</td><td>1</td></tr>
        <tr><td>Two</td><td>2</td></tr>
        <tr><td>Three</td><td>3</td></tr>
        <tr><td>Four</td><td>4</td></tr>
      </tbody>
    </table></table-wrap>
    """
    asked = _key(body=body)
    small = (
        "<table><thead><tr><th>Item</th><th>Val</th></tr></thead>"
        "<tbody><tr><td>One</td><td>1</td></tr></tbody></table>"
    )
    big = (
        "<table><thead><tr><th>Item</th><th>Val</th></tr></thead>"
        "<tbody><tr><td>One</td><td>1</td></tr><tr><td>Two</td><td>2</td></tr>"
        "<tr><td>Three</td><td>3</td></tr><tr><td>Four</td><td>4</td></tr></tbody></table>"
    )
    # GPT Astra probe 2D: reversing [small, big] vs [big, small] MUST give identical tab_found!
    out_ab = _score(
        asked,
        _export(table=[{"label": "Table 1", "html": small}, {"label": "Table 1", "html": big}]),
    )
    out_ba = _score(
        asked,
        _export(table=[{"label": "Table 1", "html": big}, {"label": "Table 1", "html": small}]),
    )
    assert out_ab["tab_found"] == [1, 2, 1, 1]
    assert out_ba["tab_found"] == [1, 2, 1, 1]

    # Disjoint continuation stays tab_found=[1, 1, 1, 1] in either order.
    part2 = (
        "<table><thead><tr><th>Item</th><th>Val</th></tr></thead>"
        "<tbody><tr><td>Two</td><td>2</td></tr><tr><td>Three</td><td>3</td></tr>"
        "<tr><td>Four</td><td>4</td></tr></tbody></table>"
    )
    cont_ab = _score(
        asked,
        _export(table=[{"label": "Table 1", "html": small}, {"label": "Table 1", "html": part2}]),
    )
    cont_ba = _score(
        asked,
        _export(table=[{"label": "Table 1", "html": part2}, {"label": "Table 1", "html": small}]),
    )
    assert cont_ab["tab_found"] == [1, 1, 1, 1]
    assert cont_ba["tab_found"] == [1, 1, 1, 1]

    # In table_metrics, duplicating a table cuts teds_e2e from 1.0 to 2/3 while teds_matched=1.0.
    paper_res = score_paper_tables([big, big], [big])
    assert paper_res["tables_found_precision"] == pytest.approx(0.5)
    assert paper_res["teds_matched"] == pytest.approx(1.0)
    assert paper_res["teds_e2e"] == pytest.approx(2 / 3)


def test_no_cross_table_value_or_power_leakage():
    body = """
    <p>No powers in running text.</p>
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Item</th><th>Val</th><th>p</th></tr></thead>
      <tbody>
        <tr><td>A1</td><td>10.5</td><td>2 × 10<sup>−6</sup></td></tr>
        <tr><td>A2</td><td>11.5</td><td>0.04</td></tr>
      </tbody>
    </table></table-wrap>
    <table-wrap><label>Table 2</label><table>
      <thead><tr><th>Item</th><th>Val</th><th>p</th></tr></thead>
      <tbody>
        <tr><td>B1</td><td>20.5</td><td>0.05</td></tr>
        <tr><td>B2</td><td>21.5</td><td>0.06</td></tr>
      </tbody>
    </table></table-wrap>
    """
    asked = _key(body=body)
    # Table 1 misses 10.5 and 2 × 10^-6; Table 2 hallucinates them, AND running text hallucinates 2 × 10^-6!
    t1_missing = (
        "<table><thead><tr><th>Item</th><th>Val</th><th>p</th></tr></thead>"
        "<tbody><tr><td>A2</td><td>11.5</td><td>0.04</td></tr></tbody></table>"
    )
    t2_extra = (
        "<table><thead><tr><th>Item</th><th>Val</th><th>p</th></tr></thead>"
        "<tbody><tr><td>B1</td><td>20.5</td><td>0.05</td></tr>"
        "<tr><td>B2</td><td>21.5</td><td>0.06</td></tr>"
        "<tr><td>B3</td><td>10.5</td><td>2 × 10<sup>−6</sup></td></tr></tbody></table>"
    )
    out = _score(
        asked,
        _export(
            "Hallucinated in text p = 2 × 10^-6.",
            table=[
                {"label": "Table 1", "html": t1_missing},
                {"label": "Table 2", "html": t2_extra},
            ],
        ),
    )
    # 10.5 and 2 × 10^-6 in Table 2 / running text must NEVER satisfy missing items in Table 1!
    assert out["tab_num"][0] < out["tab_num"][2]
    assert out["tab_val"][0] < out["tab_val"][2]
    assert out["p_power"] == [0, 2, 1, 0]


# ---------------------------------------------------------------------------
# 3. Col-0 numeric cells, placement invariants (Dose 5 vs 5 mg / Group 5), shifted cols
# ---------------------------------------------------------------------------


def test_col0_numeric_invariants_and_stub_exclusions():
    # GPT Astra probe 2A: 1-column Dose table, gold "5" vs pred "Group 5" and "5 mg"
    dose_gold = _grid("Dose\n5", head=1)
    dose_group = _grid("Dose\nGroup 5", head=1)
    p_group = score_places([[dose_gold]], [(0, dose_group)])
    # "Group 5" is an ineligible stub label -> BOTH given and placed are 0, given_named >= 0!
    assert (p_group.asked, p_group.given, p_group.placed) == (1, 0, 0)
    assert (p_group.asked_named, p_group.given_named, p_group.named) == (0, 0, 0)

    dose_mg = _grid("Dose\n5 mg", head=1)
    p_mg = score_places([[dose_gold]], [(0, dose_mg)])
    # "5 mg" is a unit-bearing numeric measurement -> BOTH given and placed are 1, given_named == 0!
    assert (p_mg.asked, p_mg.given, p_mg.placed) == (1, 1, 1)
    assert (p_mg.asked_named, p_mg.given_named, p_mg.named) == (0, 0, 0)

    # Corrupting col-0 numeric values 1, 2 -> 999, 888 is caught!
    asked = _grid("Block | Mean\n1 | 12.4\n2 | 15.8")
    corrupted = _grid("Block | Mean\n999 | 12.4\n888 | 15.8")
    out = score_places([[asked]], [(0, corrupted)])
    assert (out.asked, out.given, out.placed) == (4, 4, 2)
    assert out.named == 0

    # Text stub labels containing digits ("Item 1", "1. Age") remain excluded from col-0 scoring
    stub_asked = _grid("Item | Value\nItem 1 | 12.4\n1. Age | 15.8")
    stub_out = score_places([[stub_asked]], [(0, stub_asked)])
    assert (stub_out.asked, stub_out.given, stub_out.placed) == (2, 2, 2)


def test_shifted_columns_caught_by_both_jats_and_table_metrics():
    body = """
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Group</th><th>Mean</th><th>SD</th><th>p</th></tr></thead>
      <tbody>
        <tr><td>Control</td><td>12.4</td><td>1.2</td><td>0.03</td></tr>
        <tr><td>Treated</td><td>18.1</td><td>2.1</td><td>0.001</td></tr>
      </tbody>
    </table></table-wrap>
    """
    asked = _key(body=body)
    shifted_html = (
        "<table><thead><tr><th>Group</th><th>Mean</th><th>SD</th><th>p</th></tr></thead>"
        "<tbody>"
        "<tr><td>Control</td><td></td><td>12.4</td><td>1.2</td></tr>"
        "<tr><td>Treated</td><td></td><td>18.1</td><td>2.1</td></tr>"
        "</tbody></table>"
    )
    out = _score(asked, _export(table=[{"label": "Table 1", "html": shifted_html}]))
    assert out["tab_val"][0] == 0
    assert out["tab_p"][0] == 0
    assert out["cell_named"][0] == 0

    gold_html = (
        "<table><thead><tr><th>Group</th><th>Mean</th><th>SD</th><th>p</th></tr></thead>"
        "<tbody>"
        "<tr><td>Control</td><td>12.4</td><td>1.2</td><td>0.03</td></tr>"
        "<tr><td>Treated</td><td>18.1</td><td>2.1</td><td>0.001</td></tr>"
        "</tbody></table>"
    )
    tm = score_paper_tables([shifted_html], [gold_html])
    assert tm["teds"] < 0.85
    assert tm["grits_con"] < 0.85


# ---------------------------------------------------------------------------
# 4. Reversed / altered p-value comparators (inline and in tables)
# ---------------------------------------------------------------------------


def test_reversed_p_value_comparators_fail_inline_and_in_tables():
    body = """
    <p>Effect was significant (p &lt; .05, p ≤ .01).</p>
    <table-wrap><label>Table 1</label><table>
      <thead><tr><th>Gene</th><th>p</th></tr></thead>
      <tbody>
        <tr><td>A</td><td>&lt;.05</td></tr>
        <tr><td>B</td><td>≤.01</td></tr>
        <tr><td>C</td><td>0.04</td></tr>
      </tbody>
    </table></table-wrap>
    """
    asked = _key(body=body)

    good_html = (
        "<table><thead><tr><th>Gene</th><th>p</th></tr></thead>"
        "<tbody>"
        "<tr><td>A</td><td>&lt; 0.05</td></tr>"
        "<tr><td>B</td><td>&lt;= 0.01</td></tr>"
        "<tr><td>C</td><td>= 0.04</td></tr>"
        "</tbody></table>"
    )
    good = _score(
        asked,
        _export(
            "Effect was significant (p < 0.05, p <= 0.01).",
            table=[{"label": "Table 1", "html": good_html}],
        ),
    )
    assert good["p_text"] == [2, 2, 2, 2]
    assert good["tab_p"] == [3, 3, 3, 3]
    assert good["tab_val"] == [3, 3, 3, 3]
    assert good["cell_place"] == [3, 3, 3, 3]
    assert good["cell_named"] == [3, 3, 3, 3]

    flipped_html = (
        "<table><thead><tr><th>Gene</th><th>p</th></tr></thead>"
        "<tbody>"
        "<tr><td>A</td><td>&gt;.05</td></tr>"
        "<tr><td>B</td><td>&gt;=.01</td></tr>"
        "<tr><td>C</td><td>0.04</td></tr>"
        "</tbody></table>"
    )
    flipped = _score(
        asked,
        _export(
            "Effect was significant (p > .05, p >= .01).",
            table=[{"label": "Table 1", "html": flipped_html}],
        ),
    )
    assert flipped["p_text"] == [0, 2, 2, 0]
    assert flipped["tab_p"] == [1, 3, 3, 1]
    assert flipped["tab_val"] == [1, 3, 3, 1]
    assert flipped["cell_place"] == [1, 3, 3, 1]
    assert flipped["cell_named"] == [1, 3, 3, 1]

    dropped_html = (
        "<table><thead><tr><th>Gene</th><th>p</th></tr></thead>"
        "<tbody>"
        "<tr><td>A</td><td>.05</td></tr>"
        "<tr><td>B</td><td>.01</td></tr>"
        "<tr><td>C</td><td>0.04</td></tr>"
        "</tbody></table>"
    )
    dropped = _score(asked, _export(table=[{"label": "Table 1", "html": dropped_html}]))
    assert dropped["tab_p"] == [1, 3, 3, 1]
    assert dropped["cell_named"] == [1, 3, 3, 1]


# ---------------------------------------------------------------------------
# 5. European decimal commas, thousands, intervals, unspaced decimal df,
#    glued citation p-values, and malformed token safety
# ---------------------------------------------------------------------------


def test_european_decimal_commas_thousands_intervals_and_malformed_safety():
    # European decimal commas
    assert numbers("0,019") == [0.019]
    assert numbers("−0,019") == [-0.019]
    assert numbers("3,42") == [3.42]
    assert numbers("12,5%") == [12.5]
    assert numbers("1.234,56") == [1234.56]
    assert numbers("< 0,001") == [0.001]
    assert numbers("< ,001") == [0.001]
    assert numbers("0,05–0,10") == [0.05, 0.1]
    assert number_relations("< 0,001") == [("<", 0.001)]
    assert number_relations("<= 0,05") == [("≤", 0.05)]

    # GPT Astra probe #1: NO string-wide locale bleed & protect [1,2] interval syntax!
    assert numbers("0,05 (n=1,234)") == [0.05, 1234.0]
    assert numbers("[1,2]") == [1.0, 2.0]
    assert numbers("[0,1]") == [0.0, 1.0]

    # English thousands & existing fixtures stay intact
    assert numbers("1,234") == [1234.0]
    assert numbers("1,000,000") == [1000000.0]
    assert numbers("1,234,567") == [1234567.0]
    assert numbers("1,234.56") == [1234.56]
    assert numbers("1,136 (52.8)") == [1136.0, 52.8]
    assert numbers("2–7") == [2.0, 7.0]
    assert numbers("16 −7.8") == [16.0, -7.8]

    # Comma-separated lists stay separate numbers
    assert numbers("1, 2, 3") == [1.0, 2.0, 3.0]
    assert numbers("1,2,3") == [1.0, 2.0, 3.0]
    assert numbers("0, 1, 2") == [0.0, 1.0, 2.0]

    # European p-values + Opus probe #4 glued citation control ("p < .001.12")
    assert p_values("p = 0,04") == (Counter({("=", 0.04): 1}), Counter())
    assert p_values("p < 0,001") == (Counter({("<", 0.001): 1}), Counter())
    assert p_values("p < ,001") == (Counter({("<", 0.001): 1}), Counter())
    assert p_values("p = 1,2 × 10^-4") == (Counter(), Counter({("=", 1.2e-4, True): 1}))
    assert p_values("Effect was significant, p < .001.12") == (
        Counter({("<", 0.001): 1}),
        Counter(),
    )

    # Statistics: European commas + GPT Astra & Opus unspaced decimal dfs + malformed safety
    assert statistics("t(28) = 3,42") == Counter({("t", 28.0, None, "=", 3.42): 1})
    assert statistics("t(28,5) = -3,42") == Counter({("t", 28.5, None, "=", -3.42): 1})
    assert statistics("F(1, 97) = 3,9") == Counter({("F", 1.0, 97.0, "=", 3.9): 1})
    assert statistics("F(1,97) = 3,9") == Counter({("F", 1.0, 97.0, "=", 3.9): 1})
    assert statistics("F(1,97.5) = 3,42") == Counter({("F", 1.0, 97.5, "=", 3.42): 1})
    assert statistics("F(1.5,45.2) = 3.10") == Counter({("F", 1.5, 45.2, "=", 3.1): 1})
    assert statistics("F(1.5, 45.2) = 3.10") == Counter({("F", 1.5, 45.2, "=", 3.1): 1})
    assert statistics("t(1,234) = 2.45") == Counter({("t", 1234.0, None, "=", 2.45): 1})
    assert statistics("χ²(2, N = 1,234) = 8,1") == Counter({("chi2", 2.0, 1234.0, "=", 8.1): 1})

    # Malformed numeric/df tokens MUST reject gracefully without raising ValueError!
    assert statistics("F(1, 2,3,4) = 2.0") == Counter()
    assert statistics("F(1, 2.5.4) = 2.0") == Counter()


# ---------------------------------------------------------------------------
# 6. Shape-only, atomic decimal tokens, bare/hierarchical captions & twin tables
# ---------------------------------------------------------------------------


def test_shape_only_atomic_decimals_captions_and_twin_table_non_swapping():
    # Disjoint 2x2 vs 2x3 -> 0.0
    gold = parse_table(
        "<table><thead><tr><th>X</th><th>Y</th><th>Z</th></tr></thead>"
        "<tbody><tr><td>10</td><td>20</td><td>30</td></tr></tbody></table>"
    )
    halluc = parse_table(
        "<table><thead><tr><th>H1</th><th>H2</th></tr></thead>"
        "<tbody><tr><td>999</td><td>888</td></tr></tbody></table>"
    )
    assert _table_match_affinity(halluc, gold) == 0.0

    # GPT Astra probe #3a: atomic decimal tokens (0.12, 0.34 vs 0.56, 0.78 MUST NOT match on "0"!)
    dec_a = parse_table({"contents": [["Alpha", "Beta"], ["0.12", "0.34"]], "header_rows": 1})
    dec_b = parse_table({"contents": [["Gamma", "Delta"], ["0.56", "0.78"]], "header_rows": 1})
    assert _table_match_affinity(dec_a, dec_b) == 0.0

    # GPT Astra probe #3b: bare generic caption "Table 1" on disjoint grids MUST NOT match!
    bare_a = parse_table(
        {"caption": "Table 1", "contents": [["Alpha", "Beta"], ["0.12", "0.34"]], "header_rows": 1}
    )
    bare_b = parse_table(
        {"caption": "Table 1", "contents": [["Gamma", "Delta"], ["0.56", "0.78"]], "header_rows": 1}
    )
    assert _table_match_affinity(bare_a, bare_b) == 0.0

    # GPT Astra probe #3c: hierarchical labels "Table 3.1" vs "Table 3.2" stay distinct!
    hier_a = parse_table(
        {
            "caption": "Table 3.1. Primary summary outcomes for cohort",
            "contents": [["Alpha", "Beta"], ["0.12", "0.34"]],
            "header_rows": 1,
        }
    )
    hier_b = parse_table(
        {
            "caption": "Table 3.2. Primary summary outcomes for cohort",
            "contents": [["Gamma", "Delta"], ["0.56", "0.78"]],
            "header_rows": 1,
        }
    )
    assert _table_match_affinity(hier_a, hier_b) == 0.0

    # Opus probe #2: twin identical tables labeled "Table 2" and "Table 3" MUST NEVER SWAP!
    twin_cells = [["Group", "Mean"], ["Control", "12.4"], ["Treated", "18.1"]]
    gold_t2 = {"caption": "Table 2. Baseline results", "contents": twin_cells, "header_rows": 1}
    gold_t3 = {"caption": "Table 3. Follow-up results", "contents": twin_cells, "header_rows": 1}
    pred_t2 = {"caption": "Table 2. Baseline", "contents": twin_cells, "header_rows": 1}
    pred_t3 = {"caption": "Table 3. Follow-up", "contents": twin_cells, "header_rows": 1}
    assert _table_match_affinity(
        parse_table(pred_t2), parse_table(gold_t2)
    ) > _table_match_affinity(parse_table(pred_t3), parse_table(gold_t2))
    twin_res = score_paper_tables([pred_t2, pred_t3], [gold_t2, gold_t3])
    matched_indices = [(p["gold_idx"], p["pred_idx"]) for p in twin_res["matched_pairs"]]
    assert matched_indices == [(0, 0), (1, 1)]


# ---------------------------------------------------------------------------
# 7. Unheaded (header_rows=0), flattened contents header_rows=2, multi-grid tables
# ---------------------------------------------------------------------------


def test_unheaded_flattened_contents_and_multi_grid_without_reuse():
    # Unheaded table (header_rows=0)
    unheaded_xml = """
    <table-wrap><label>Table 1</label><table>
      <tbody><tr><td>Alpha</td><td>1.5</td></tr><tr><td>Beta</td><td>2.5</td></tr></tbody>
    </table></table-wrap>
    """
    asked_unheaded = _key(body=unheaded_xml)
    pred_zero = _export(
        table=[
            {"label": "Table 1", "header_rows": 0, "contents": [["Alpha", "1.5"], ["Beta", "2.5"]]}
        ]
    )
    out_zero = _score(asked_unheaded, pred_zero)
    assert out_zero["tab_head"] == [1, 1, 1, 1]
    assert out_zero["tab_num"] == [2, 2, 2, 2]
    assert out_zero["cell_place"] == [2, 2, 2, 2]

    # Omitting html AND header_rows must NOT hardcode header_rows=1
    pred_omitted = _export(
        table=[{"label": "Table 1", "contents": [["Alpha", "1.5"], ["Beta", "2.5"]]}]
    )
    assert read_prediction(pred_omitted, None, asked_unheaded).tables[0].grids[0].head == 0

    # GPT Astra probe 2C: flattened contents with header_rows=2 MUST NOT consume data row 1!
    two_hdr_xml = """
    <table-wrap><label>Table 1</label><table>
      <thead>
        <tr><th>A</th><th>B</th></tr>
        <tr><th>C</th><th>D</th></tr>
      </thead>
      <tbody><tr><td>X</td><td>17</td></tr></tbody>
    </table></table-wrap>
    """
    asked_h2 = _key(body=two_hdr_xml)
    flattened_pred = _export(
        table=[
            {
                "label": "Table 1",
                "header_rows": 2,
                "contents": [["A / C", "B / D"], ["X", "17"]],
            }
        ]
    )
    out_flat = _score(asked_h2, flattened_pred)
    assert out_flat["tab_head"] == [1, 1, 1, 1]
    assert out_flat["tab_num"] == [1, 1, 1, 1]
    assert out_flat["tab_val"] == [1, 1, 1, 1]
    assert out_flat["cell_place"] == [1, 1, 1, 1]
    assert out_flat["cell_named"] == [1, 1, 1, 1]

    # GPT Astra probe 2D: 1 predicted grid against 2 gold grids MUST NOT reuse piece -> [1, 1, 2, 1]!
    multi_grid_xml = """
    <table-wrap><label>Table 1</label>
      <table>
        <thead><tr><th colspan="2">Panel A</th></tr><tr><th>Var</th><th>Val</th></tr></thead>
        <tbody><tr><td>X</td><td>10</td></tr></tbody>
      </table>
      <table>
        <thead><tr><th colspan="2">Panel B</th></tr><tr><th>Metric</th><th>Score</th></tr></thead>
        <tbody><tr><td>Y</td><td>20</td></tr></tbody>
      </table>
    </table-wrap>
    """
    asked_multi = _key(body=multi_grid_xml)
    single_pred_html = (
        "<table><thead><tr><th colspan='2'>Panel A</th></tr><tr><th>Var</th><th>Val</th></tr></thead>"
        "<tbody><tr><td>X</td><td>10</td></tr></tbody></table>"
    )
    out_single = _score(
        asked_multi, _export(table=[{"label": "Table 1", "html": single_pred_html}])
    )
    assert out_single["tab_head"] == [1, 1, 2, 1]


# ---------------------------------------------------------------------------
# 8. Statements: true hallucinations, untagged-in-XML non-FP control, filler
#    padding, cross-section after_heading(), weak Disclosure, body precision
# ---------------------------------------------------------------------------


def test_statements_hallucination_vs_untagged_printed_control_and_filler():
    # Case A: True hallucinations NOT printed in XML or PDF -> FP [0, 1, 0, 0]
    asked_clean = _key(
        body="<p>Sixty participants completed a simple behavioral task without issues.</p>"
    )
    halluc_pred = {
        "text": [
            {
                "text_id": 1,
                "section_id": 1,
                "text": "Sixty participants completed a simple behavioral task without issues.",
            },
            {"text_id": 2, "section_id": 2, "text": "The authors declare no conflicts."},
        ],
        "section": [
            {"section_id": 1, "header": "Methods", "section_type": "methods"},
            {"section_id": 2, "header": "Conflict of Interest", "section_type": "coi"},
        ],
        "metadata": {
            "coi_statement": "The authors declare no conflicts.",
            "funding_statement": "Funded by Imaginary Grant 123.",
            "ethics_statement": "Approved by Fake IRB.",
            "data_availability": "Data are on fake.example.org.",
        },
    }
    out_halluc = _score(asked_clean, halluc_pred)
    for name in ("coi", "funding", "ethics", "data"):
        assert out_halluc[f"st_{name}"] == [0, 1, 0, 0]
        assert out_halluc[f"stf_{name}"] == [0, 1, 0, 0]
    summary = summarise({"p1": out_halluc})
    for name in ("coi", "funding", "ethics", "data"):
        assert summary[f"st_{name}"]["precision"] == 0.0
        assert summary[f"stf_{name}"]["precision"] == 0.0

    # Case B (Opus empirical control): real ethics/funding text printed in JATS XML inside
    # untagged <sec><title>Participants</title> and <ack> MUST NOT be penalized as FP!
    ethics_txt = "This study was approved by the Institutional Review Board of Placeholder University (no. 42)."
    funding_txt = "This research was supported by National Science Foundation grant DMS-9988776."
    asked_untagged = _key(
        body=f"<sec><title>Participants</title><p>{ethics_txt}</p></sec>",
        back=f"<ack><title>Acknowledgements</title><p>{funding_txt}</p></ack>",
    )
    assert asked_untagged.statements["ethics"] == []
    assert asked_untagged.statements["funding"] == []
    real_pred = _export(
        f"Participants:: {ethics_txt}",
        f"Acknowledgements:: {funding_txt}",
        metadata={"ethics_statement": ethics_txt, "funding_statement": funding_txt},
    )
    out_real = _score(asked_untagged, real_pred)
    assert "st_ethics" not in out_real
    assert "stf_ethics" not in out_real
    assert "st_funding" not in out_real
    assert "stf_funding" not in out_real

    # Case C: filler-padded version of untagged XML statement IS caught as FP!
    padded_untagged = _export(
        f"Participants:: {ethics_txt}",
        metadata={"ethics_statement": ethics_txt + " " + "foo " * 50},
    )
    out_padded_untagged = _score(asked_untagged, padded_untagged)
    assert out_padded_untagged["stf_ethics"] == [0, 1, 0, 0]

    # Case D: weak generic "Disclosure" (section_type="unknown") on a 0-COI paper does not cause FP
    weak_pred = _export("Disclosure:: General transparency information for readers.")
    out_weak = _score(asked_clean, weak_pred)
    assert "st_coi" not in out_weak


def test_after_heading_section_boundaries_filler_padding_and_body_precision():
    ethics = (
        "The study was approved by the ethics committee of Placeholder University (no. 12/2026)."
    )
    asked = _key(back=f"<sec><title>Ethics approval</title><p>{ethics}</p></sec>")

    # Cross-section leak blocked
    cross_section = _export(
        "Introduction:: We considered Ethics approval", f"Participants:: {ethics}"
    )
    assert _score(asked, cross_section)["st_ethics"] == [0, 0, 1, 0]
    assert after_heading([("Ethics approval", ethics)], cross_section["text"]) == []

    # Same-section heading turned into text still succeeds
    same_section = {
        "section": [{"section_id": 1, "header": "Declarations", "section_type": "unknown"}],
        "text": [
            {"text_id": 1, "section_id": 1, "text": "Ethics approval"},
            {"text_id": 2, "section_id": 1, "text": ethics},
        ],
        "metadata": {},
    }
    assert _score(asked, same_section)["st_ethics"] == [1, 1, 1, 1]

    # Repetitive filler padding fails holds_little_else and stf_coi
    coi = "The authors declare that they have no competing interests in this made-up study."
    padded = coi + " Plus 200 extra garbage words " + "foo " * 50
    assert not holds_little_else([coi], [padded])
    asked_coi = _key(back=f"<sec><title>Competing interests</title><p>{coi}</p></sec>")
    assert _score(
        asked_coi, _export(f"Competing interests:: {coi}", metadata={"coi_statement": padded})
    )["stf_coi"] == [0, 1, 1, 0]

    # Body precision catches both hallucinations and paragraph duplication
    para = (
        "Sixty healthy volunteers completed the visual memory experiment under controlled lighting."
    )
    asked_body = _key(body=f"<p>{para}</p>")
    clean = _score(asked_body, _export(para))
    assert clean["body"][0] == clean["body"][2] == clean["body"][1] == clean["body"][3]

    halluc = _score(
        asked_body,
        _export(para, "Completely fabricated boilerplate text invented by a broken parser here."),
    )
    assert summarise({"p1": halluc})["body"]["precision"] < 1.0

    dup = _score(asked_body, _export(para, para))
    assert summarise({"p1": dup})["body"]["precision"] < 1.0


# ---------------------------------------------------------------------------
# 9. cluster_bootstrap_ci / summarize_metric with n_clusters < 2 (ALL types)
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_ci_insufficient_clusters_for_both_continuous_and_binary():
    # Continuous single-cluster ([1.0, 0.4545], mean=0.7273) -> NEVER [1.0, 1.0]
    vals = [1.0, 0.4545]
    cids = ["p1", "p1"]
    assert cluster_bootstrap_ci(vals, cluster_ids=cids) is None
    summary = summarize_metric(vals, cluster_ids=cids)
    assert summary["mean"] == pytest.approx(0.7273, abs=1e-4)
    assert summary["ci_95"] is None
    assert summary["insufficient_clusters"] is True
    assert summary["ci_status"] == "insufficient_clusters"
    assert summary["n_clusters"] == 1

    # GPT Astra probe #4: single binary observation [1] MUST ALSO report insufficient_clusters!
    assert cluster_bootstrap_ci([1.0]) is None
    assert cluster_bootstrap_ci([1.0], binary=True) is None
    assert cluster_bootstrap_ci([0.0], binary=True) is None
    bin_one = summarize_metric([1.0])
    assert bin_one["mean"] == 1.0
    assert bin_one["ci_95"] is None
    assert bin_one["insufficient_clusters"] is True
    assert bin_one["ci_status"] == "insufficient_clusters"
    assert bin_one["n_clusters"] == 1

    # Single continuous observation
    assert cluster_bootstrap_ci([0.7273]) is None
    assert summarize_metric([0.7273])["ci_status"] == "insufficient_clusters"

    # Single cluster with multiple correlated binary items
    assert cluster_bootstrap_ci([1.0, 0.0, 1.0], cluster_ids=["p1", "p1", "p1"]) is None

    # Paired bootstrap with n=1 must not claim statistical significance
    paired = paired_bootstrap_delta_ci([0.5], [0.9])
    assert paired["ci_lo"] is None
    assert paired["ci_hi"] is None
    assert paired["significant"] is False
    assert paired["insufficient_clusters"] is True


# ---------------------------------------------------------------------------
# 10. Furniture URL drop detection / preservation in aspect_metrics.py
# ---------------------------------------------------------------------------


def test_furniture_url_drop_detected_by_score_urls():
    gold_urls = [
        {"url": "https://github.com/org/analysis-code", "where": "body", "text_id": 12},
        {"url": "https://osf.io/furn9", "where": "furniture", "text_id": None},
        {"url": "https://zenodo.org/records/12345", "where": "table", "table_id": 1},
    ]

    preserved = score_urls(gold_urls, gold_urls)
    assert preserved["url_norm_recall"] == 1.0
    assert preserved["url_norm_f1"] == 1.0
    assert preserved["url_table_f1"] == 1.0
    assert preserved["url_furniture_recall"] == 1.0
    assert preserved["url_furniture_f1"] == 1.0

    dropped_pred = [u for u in gold_urls if u["where"] != "furniture"]
    dropped = score_urls(dropped_pred, gold_urls)
    assert dropped["url_norm_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert dropped["url_furniture_recall"] == 0.0
    assert dropped["url_furniture_f1"] == 0.0


# ---------------------------------------------------------------------------
# 11. Unprinted accessibility descriptions in JATS XML (Exp-B bonus bug)
# ---------------------------------------------------------------------------


def test_jats_metrics_excludes_unprinted_accessibility_blocks_but_keeps_printed_appendix():
    assert JATS_METRICS_VERSION >= 3
    body = """
    <sec>
      <title>Results</title>
      <p>Participants completed the behavioral memory task with high accuracy across blocks.</p>
      <long-desc><p>Screen reader only description of a hidden plot with p = 0.041.</p></long-desc>
      <alt-text><p>Alternative text only description never printed in the PDF body.</p></alt-text>
    </sec>
    """
    back = """
    <app-group>
      <app id="app1" content-type="Appendix">
        <title>Appendix A</title>
        <p>Printed appendix derivation verifying the primary regression model assumptions cleanly.</p>
      </app>
      <app id="app2" content-type="long-desc-mach-gen">
        <label>Figure 1.</label>
        <title>Long description</title>
        <p>A blue sphere labeled l P C U N stands beside a red bar chart with t(253) = 0.444 and p = 0.658.</p>
      </app>
    </app-group>
    """
    asked = _key(body=body, back=back)
    # Neither the machine-generated long-desc appendix nor <long-desc>/<alt-text> may leak
    # into asked headings, body runs, p-values, or statistics.
    assert "longdescription" not in asked.headings
    assert "appendixa" in asked.headings
    assert "results" in asked.headings
    assert not asked.p
    assert not asked.statistics

    # A prediction containing the printed body + printed Appendix A (and NO screen-reader text)
    # achieves 100% body recall and 100% heading recall!
    pred_clean = _export(
        "Results:: Participants completed the behavioral memory task with high accuracy across blocks.",
        "Appendix A:: Printed appendix derivation verifying the primary regression model assumptions cleanly.",
    )
    sc_clean = _score(asked, pred_clean)
    assert sc_clean["body"][0] == sc_clean["body"][2] > 0
    assert sc_clean["heading"] == [2, 2, 2, 2]

    # Control: dropping the real printed Appendix A MUST still be caught as missing body/heading!
    pred_missing_app = _export(
        "Results:: Participants completed the behavioral memory task with high accuracy across blocks.",
    )
    sc_missing = _score(asked, pred_missing_app)
    assert sc_missing["body"][0] < sc_missing["body"][2]
    assert sc_missing["heading"][0] == 1 and sc_missing["heading"][2] == 2


def test_jats_metrics_excludes_nested_table_wrap_caption_inside_long_desc_app():
    assert JATS_METRICS_VERSION >= 4
    body = (
        "<sec><title>Results</title><p>Printed main body paragraph with no test values.</p></sec>"
    )
    back = """
    <app-group>
      <app id="app_ld" content-type="long-desc-mach-gen">
        <title>Long description</title>
        <table-wrap id="tw_ld">
          <label>Table 99</label>
          <caption><p>Unprinted screen-reader table caption reporting p = 0.041 for hidden chart.</p></caption>
          <table>
            <thead><tr><th>Group</th><th>p</th></tr></thead>
            <tbody><tr><td>Hidden</td><td>0.041</td></tr></tbody>
          </table>
        </table-wrap>
      </app>
    </app-group>
    """
    asked = _key(body=body, back=back)
    assert not asked.tables
    assert not asked.p
    assert not asked.p_free
    assert "screen-reader table caption" not in asked.printed_text
    assert "0.041" not in asked.printed_text

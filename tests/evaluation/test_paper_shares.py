"""The share of papers without any mistake."""

from __future__ import annotations

import json

from evaluation.paper_shares import count_papers, main, read_scores


def test_papers_are_counted_by_kind_of_mistake():
    rows = [
        [10, 10, 10, 10],  # all right
        [9, 9, 10, 9],  # one missing
        [10, 11, 10, 10],  # one false
        [9, 10, 10, 9],  # both
        [0, 0, 0, 0],  # nothing to find and nothing given: not a paper for this measure
        [0, 2, 0, 0],  # nothing to find, but something given
    ]
    assert count_papers(rows) == {
        "papers": 5,
        "without_mistake": 1,
        "with_missing": 2,
        "with_false": 3,
        "with_both": 1,
    }


def test_recall_only_does_not_look_at_what_else_is_given():
    rows = [[2, 5, 2, 2], [1, 5, 2, 1], [0, 3, 0, 0]]
    out = count_papers(rows, recall_only=True)
    assert (out["papers"], out["without_mistake"], out["with_false"]) == (2, 1, 0)


def test_the_three_kinds_of_rows():
    evaluated = {"per_paper": [{"title_soft": 1.0, "doi": "10.1/x"}, {"title_soft": 0.0}]}
    assert read_scores(evaluated) == {"title_soft": {"papers": 2, "without_mistake": 1}}

    links = {
        "per_paper": [
            {"cite_tp": 97, "cite_pred": 99, "cite_gold": 100},
            {"cite_tp": 40, "cite_pred": 40, "cite_gold": 40},
        ]
    }
    # 137 of 140 citations are right, but only one paper of two is.
    cite = read_scores(links)["cite"]
    assert (cite["papers"], cite["without_mistake"], cite["with_both"]) == (2, 1, 1)

    jats = {"recall_only": ["body"], "per_paper": {"a": {"body": [5, 9, 5, 5]}}}
    assert read_scores(jats)["body"]["without_mistake"] == 1


def test_command_line(tmp_path, capsys):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"per_paper": {"a": {"p_text": [1, 2, 2, 1]}}}), encoding="utf-8")
    assert main([str(path)]) == 0
    assert "p_text" in capsys.readouterr().out

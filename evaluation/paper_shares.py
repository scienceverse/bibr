"""The share of papers without any mistake, for every measure of a scored run.

An average hides whether the mistakes stand in a few papers or in most of
them: 97% of all citations linked can mean that every second paper lacks one.
This module reads the files that the scorers write and counts papers::

    uv run python -m evaluation.paper_shares scores.json links.json jats.json

It reads three kinds of rows under ``per_paper``:

- a score between 0 and 1 (``evaluation.evaluate``): without a mistake is 1;
- ``[found, given, asked, right]`` (``evaluation.jats_metrics``);
- ``<name>_tp``, ``<name>_pred`` and ``<name>_gold``, as scorers of links and
  citations write them.

For the last two it also counts the papers with something missing (found less
than asked), with something false (right less than given), and with both. A
paper counts only where there is something to find or something was given.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

COLUMNS = ("without_mistake", "with_missing", "with_false", "with_both")


def count_papers(rows: Iterable[Sequence[int]], *, recall_only: bool = False) -> dict[str, int]:
    """Papers by kind of mistake, from [found, given, asked, right] of each. With *recall_only*, what
    a reader gives beyond the question is not looked at."""
    out = dict.fromkeys(("papers", *COLUMNS), 0)
    for found, given, asked, right in rows:
        if not asked and (recall_only or not given):
            continue
        missing, false = found < asked, right < given and not recall_only
        out["papers"] += 1
        out["without_mistake"] += not missing and not false
        out["with_missing"] += missing
        out["with_false"] += false
        out["with_both"] += missing and false
    return out


def read_scores(report: dict[str, Any]) -> dict[str, dict[str, int]]:
    """{measure: papers by kind of mistake} for one file of scores."""
    per_paper = report["per_paper"]
    papers = per_paper.values() if isinstance(per_paper, dict) else per_paper
    scores: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, list[Sequence[int]]] = defaultdict(list)
    for paper in papers:
        for name, value in paper.items():
            if name.endswith("_tp") and {f"{name[:-3]}_pred", f"{name[:-3]}_gold"} <= paper.keys():
                stem = name[:-3]
                counts[stem].append([value, paper[f"{stem}_pred"], paper[f"{stem}_gold"], value])
            elif isinstance(value, list) and len(value) == 4:
                counts[name].append(value)
            elif isinstance(value, float) and 0 <= value <= 1:
                scores[name].append(value)
    out = {
        name: {"papers": len(values), "without_mistake": sum(v > 1 - 1e-9 for v in values)}
        for name, values in scores.items()
    }
    recall_only = report.get("recall_only", ())
    for name, rows in counts.items():
        out[name] = count_papers(rows, recall_only=name in recall_only)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("scores", type=Path, nargs="+", help="Files that the scorers wrote")
    args = parser.parse_args(argv)
    print(
        f"{'measure':24} {'papers':>7} {'no mistake':>11} {'missing':>9} {'false':>9} {'both':>9}"
    )
    for path in args.scores:
        for measure, n in read_scores(json.loads(path.read_text(encoding="utf-8"))).items():
            if n["papers"]:
                cells = [f"{n[c] / n['papers']:.1%}" if c in n else "-" for c in COLUMNS]
                print("{:24} {:>7} {:>11} {:>9} {:>9} {:>9}".format(measure, n["papers"], *cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

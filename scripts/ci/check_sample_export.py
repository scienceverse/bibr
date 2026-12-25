"""Check the export that ``bibr chew --sample`` writes on a fresh install.

An install that resolves the newest dependencies can break without a change in
this repository, so the workflows read the sample paper with it and pass the
result here. Uses the standard library only: it runs next to an installed bibr,
not in the development environment.

Usage: python3 scripts/ci/check_sample_export.py sample.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TITLE = "The Coefficient of Rodential Efficiency: A Synthetic Benchmark"
# The sample has 2 authors, 10 references and 1 table. The other numbers are well
# below what bibr finds, so that a small change in the sentences does not fail.
LEAST_ROWS = {"author": 2, "section": 5, "text": 20, "bib": 10, "xref": 10, "stat": 5, "table": 1}


def problems(export: dict[str, Any]) -> list[str]:
    """What is missing from the export of the sample paper."""
    found = []
    title = (export.get("metadata") or {}).get("title")
    if title != TITLE:
        found.append(f"the title is {title!r}, not {TITLE!r}")
    for table, least in LEAST_ROWS.items():
        rows = len(export.get(table) or [])
        if rows < least:
            found.append(f"{table} has {rows} rows, not at least {least}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    export = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    found = problems(export)
    for problem in found:
        print(problem, file=sys.stderr)
    if not found:
        print("the sample paper was read as expected")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

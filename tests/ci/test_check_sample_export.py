"""The check that the workflows run on the sample paper of a fresh install."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
MODULE_PATH = ROOT / "scripts" / "ci" / "check_sample_export.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_sample_export", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample() -> dict[str, Any]:
    """The rows bibr 0.10.0 finds in its sample paper."""
    rows = {"author": 2, "section": 7, "text": 32, "bib": 10, "xref": 23, "stat": 12, "table": 1}
    return {
        "metadata": {
            "title": "The Coefficient of Rodential Efficiency: A Synthetic Benchmark",
        },
        **{table: [{}] * count for table, count in rows.items()},
    }


def run(tmp_path: Path, export: dict[str, Any]) -> int:
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(export), encoding="utf-8")
    return load().main(["check_sample_export.py", str(path)])


def test_the_sample_paper_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(tmp_path, sample()) == 0
    assert "read as expected" in capsys.readouterr().out


@pytest.mark.parametrize("table", ["author", "section", "text", "bib", "xref", "stat", "table"])
def test_an_empty_table_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], table: str
) -> None:
    assert run(tmp_path, sample() | {table: []}) == 1
    assert f"{table} has 0 rows" in capsys.readouterr().err


def test_a_wrong_or_missing_title_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(tmp_path, sample() | {"metadata": {"title": None}}) == 1
    assert "the title is None" in capsys.readouterr().err
    assert run(tmp_path, {}) == 1


def test_the_title_is_the_one_in_the_sample_generator() -> None:
    generator = (ROOT / "scripts" / "gen_sample_paper.py").read_text(encoding="utf-8")
    assert load().TITLE in generator

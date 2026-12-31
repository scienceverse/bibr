"""``bibr.write_tables`` and ``bibr.write_references`` take one result, one file or one folder as it is."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import bibr
from bibr.api import Result
from bibr.export.citations import write_references
from bibr.export.json_export import _export_paper_payload
from bibr.export.tables import write_tables
from tests.export.conftest import _demo_paper


def _export(pid: str = "a") -> dict:
    return {**_export_paper_payload(_demo_paper(with_refs=True)), "paper_id": pid}


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "a.json"
    path.write_text(json.dumps(_export()), encoding="utf-8")
    return path


@pytest.mark.parametrize("kind", ["name", "path", "dict", "result"])
def test_one_result_needs_no_list(kind, file, tmp_path):
    source = {"name": str(file), "path": file, "dict": _export(), "result": Result(_export())}[kind]
    report = write_tables(source, tmp_path / "tables")
    assert (report.papers, report.skipped) == (1, ())
    assert write_references(source, tmp_path / "references.bib", format="bibtex").papers == 1


def test_a_folder_stands_for_the_results_in_it(file, tmp_path):
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "b.json").write_text(json.dumps(_export("b")), encoding="utf-8")
    # What a run writes beside its results is not a result.
    (tmp_path / "a.json.receipt.json").write_text("{}", encoding="utf-8")
    for source in (tmp_path, str(tmp_path), [tmp_path]):
        report = bibr.write_tables(source, tmp_path.parent / f"{tmp_path.name}-tables")
        assert (report.papers, report.skipped) == (2, ())


def test_a_folder_without_results_says_so(tmp_path):
    (tmp_path / "notes").mkdir()
    report = write_tables(tmp_path / "notes", tmp_path / "tables")
    assert report.papers == 0
    assert report.skipped == ((str(tmp_path / "notes"), "no bibr results in this folder"),)


def test_a_name_that_is_no_file_is_named_in_the_report(tmp_path):
    report = write_tables(str(tmp_path / "missing.json"), tmp_path / "tables")
    ((source, reason),) = report.skipped
    assert source == str(tmp_path / "missing.json")
    assert "No such file" in reason

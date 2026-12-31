"""Tests for ``bibr inspect`` — a human-readable summary of a bibr JSON export.

Fixtures:
  - ``fixtures/inspect_full_export.json``: a hand-built, schema-faithful v11.0
    export (verified against ``bibr.export.json_export.PaperExport`` in this
    test module's own setup) covering every block ``bibr inspect`` reports on.
  - ``fixtures/inspect_degraded_export.json``: only ``info`` + ``author`` —
    every other block is entirely absent, exercising the degrade contract
    (missing block -> placeholder, exit 0).

Two more contracts are covered without dedicated fixture files: a file that
isn't JSON, and JSON that is clearly not a bibr export — one carrying neither a
root ``schema_version`` nor any of the bibr-only blocks
``_looks_like_bibr_export`` falls back on (``author``, ``bib``, ``xref``,
``text``, ``section``, ``validation``, ``extraction``). Both must exit 1 with a
clear one-line message, never a traceback.
"""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
FULL = FIXTURES / "inspect_full_export.json"
DEGRADED = FIXTURES / "inspect_degraded_export.json"


def test_full_fixture_validates_against_export_schema():
    """Guard against the fixture silently drifting from the real schema."""
    import json

    from bibr.export.json_export import PaperExport

    data = json.loads(FULL.read_text())
    PaperExport.model_validate(data)  # raises on drift


# --- full export: report contents -------------------------------------------


def test_full_export_exits_zero(capsys):
    from bibr.local.inspect import run_inspect

    code = run_inspect(str(FULL))

    assert code == 0
    capsys.readouterr()


def test_full_export_title_doi_paper_type(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "Deep Learning for Something Great" in out
    assert "10.1234/example.5678" in out
    assert "empirical" in out


def test_group_author_is_named_by_its_literal():
    from bibr.local.inspect import _authors_line

    data = {"author": [{"given": None, "family": None, "literal": "The Consortium"}]}
    assert _authors_line(data) == "1 (The Consortium)"


def test_every_author_of_an_ordinary_paper_is_named(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "Authors: 4 (Jane Doe, John Smith, Alice Wong, Bob Lee)" in out


def test_a_long_path_and_title_stay_on_one_line(tmp_path, capsys):
    import json

    from bibr.local.inspect import run_inspect

    data = json.loads(FULL.read_text())
    data["metadata"]["title"] = "A long title " * 12
    path = tmp_path / f"{'long-name-' * 12}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    run_inspect(str(path))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"bibr inspect — {path}"
    assert f"Title: {'A long title ' * 12}".rstrip() in [line.rstrip() for line in lines]


def test_a_long_author_list_is_cut_after_ten():
    from bibr.local.inspect import _authors_line

    authors = [{"given": "A.", "family": f"Vole{n}"} for n in range(1, 13)]
    line = _authors_line({"author": authors})
    assert line.startswith("12 (A. Vole1, ")
    assert line.endswith("A. Vole10, … +2 more)")


def test_the_publication_date_is_shown(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    assert "Published: 2026\n" in capsys.readouterr().out


def test_the_first_and_the_last_reference_are_shown(capsys):
    """Whether a reference list is complete shows at its ends."""
    from bibr.local.inspect import _reference_ends

    bib = [
        {"authors": "Vole, A., & Capybarov, B.", "year": 2019, "title": "Burrows"},
        {"authors": "Lemming, C.", "year": 2020, "title": "Cliffs"},
        {"authors": None, "year": None, "title": "T" * 200},
    ]
    assert _reference_ends({"bib": bib}) == [
        "  First: Vole, A., & Capybarov, B. (2019). Burrows",
        f"  Last: {'T' * 99}…",
    ]
    assert _reference_ends({"bib": bib[:1]}) == [
        "  First: Vole, A., & Capybarov, B. (2019). Burrows"
    ]
    assert _reference_ends({"bib": []}) == []
    assert _reference_ends({"bib": ["not a row"]}) == []


def _with_notes(tmp_path, notes: list[dict]):
    import json

    data = json.loads(FULL.read_text())
    data["extraction"]["validation"] = {"errors": 0, "warnings": 0, "issues": []}
    data["extraction"]["warnings"] = notes
    path = tmp_path / "paper.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_result_that_lost_a_table_is_not_called_clean(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    path = _with_notes(
        tmp_path,
        [
            {"code": "STATEMENT_TAGGER", "message": "funding_statement filled"},
            {"code": "OCR_TABLE_DROPPED", "message": "1 table region(s) were dropped"},
            {"code": "REF_UNDER_EXTRACTION_SUSPECTED", "message": "0 references vs 49 citations"},
        ],
    )
    assert run_inspect(str(path)) == 0
    out = capsys.readouterr().out

    assert "clean" not in out
    assert "tables and references may be incomplete" in out
    notes = out.split("Processing notes")[1]
    # What may be missing comes first and is marked like a warning.
    assert notes.index("! 1 table region(s)") < notes.index("! 0 references vs 49 citations")
    assert notes.index("! 0 references vs 49 citations") < notes.index("· funding_statement filled")


def test_an_ordinary_note_leaves_a_result_clean(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    path = _with_notes(
        tmp_path, [{"code": "TEXT_LAYER_REGION_UNREAD", "message": "page 1: 1 region (header)"}]
    )
    run_inspect(str(path))
    assert "clean (0 errors, 0 warnings)" in capsys.readouterr().out


def test_full_export_structure_counts(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "Sections: 3" in out
    assert "Sentences: 5" in out
    assert "Tables: 1" in out
    assert "Figures: 1" in out
    assert "Equations: 1" in out
    assert "Stats: 1" in out


def test_full_export_references_block(capsys):
    """Bib count from ``bib``; in-text citation coverage from ``xref``
    (xref_type == "bib": N = count of such entries, M = count of distinct
    non-null target_id values among them, K = ``len(bib)``) — this is the
    truthful replacement for the old "matched/total over the xref list"
    metric, which read ~100% on every real export because the production
    citation linker never stores an xref with a null target_id (unresolved
    candidates are dropped before an xref entry is ever created, see
    bibr/structure/citation_linker.py). Enrichment state from the dedicated
    ``enrichment`` block — see bibr/export/json_export.py:467-474 (xref),
    :223-257 (bib), :426-435 (enrichment)."""
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "Bibliography entries: 2" in out
    # Fixture: 2 xref entries of type "bib", both non-null target_id=1 (bib_id 2
    # is never cited in text) -> N=2 linked, M=1 of K=2 references cited.
    assert "In-text citations: 2 linked → 1 of 2 references cited (50%)" in out
    assert "complete" in out
    assert "1/2 refs enriched" in out


def test_full_export_validation_block(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "! in-text citations: low xref count  [VAL_XREF_ZERO]" in out
    assert "1 warning to review (in-text citations) · 1 processing note" in out
    # ``extraction.warnings`` is its own section, each entry with its code.
    assert "Processing notes" in out
    assert (
        "· funding_statement found by its wording, not under a heading  [STATEMENT_LEXICAL_FALLBACK]"
        in out
    )


def test_full_export_llm_usage_table(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(FULL))
    out = capsys.readouterr().out

    assert "gemini-2.5-flash" in out
    assert "in=12,345" in out
    assert "out=678" in out
    assert "total=13,023" in out
    # No price table exists in the codebase — tokens only, never a $ figure.
    assert "$" not in out


# --- degraded export: placeholders, still exit 0 -----------------------------


def test_degraded_export_exits_zero(capsys):
    from bibr.local.inspect import run_inspect

    code = run_inspect(str(DEGRADED))

    assert code == 0
    capsys.readouterr()


def test_degraded_export_renders_info_and_author(capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(DEGRADED))
    out = capsys.readouterr().out

    assert "Authors: 1" in out
    assert "Only Author" in out


def test_degraded_export_missing_blocks_are_placeholders(capsys):
    """Every block absent from the degraded fixture (text, section, table,
    figure, eq, bib, xref, bib_match, validation, and the ``extraction``
    sub-blocks ``enrichment``/``usage``) must render as a placeholder, never a
    crash and never a bare 0 that would be indistinguishable from "present but
    empty"."""
    from bibr.local.inspect import run_inspect

    run_inspect(str(DEGRADED))
    out = capsys.readouterr().out

    assert "—" in out or "not present" in out
    assert "Title: —" in out
    assert "DOI: —" in out
    assert "Paper type: —" in out
    assert "Sections: —" in out
    assert "Sentences: —" in out
    assert "Tables: —" in out
    assert "Figures: —" in out
    assert "Equations: —" in out
    assert "Bibliography entries: —" in out


# --- error paths: exit 1, no traceback ---------------------------------------


def test_missing_file_exits_one(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    missing = tmp_path / "nope.json"
    code = run_inspect(str(missing))

    assert code == 1
    err = capsys.readouterr().err
    assert "nope.json" in err


def test_invalid_json_exits_one(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    bad = tmp_path / "bad.json"
    bad.write_text("{ this is not valid json ][")
    code = run_inspect(str(bad))

    assert code == 1
    err = capsys.readouterr().err
    assert "not valid JSON" in err or "JSON" in err


def test_non_bibr_json_object_exits_one(tmp_path, capsys):
    """Valid JSON, but clearly not a bibr export (no top-level ``info``)."""
    import json

    from bibr.local.inspect import run_inspect

    other = tmp_path / "package.json"
    other.write_text(json.dumps({"name": "not-bibr", "version": "1.0.0"}))
    code = run_inspect(str(other))

    assert code == 1
    err = capsys.readouterr().err
    assert "bibr export" in err.lower()


def test_non_bibr_json_array_exits_one(tmp_path, capsys):
    import json

    from bibr.local.inspect import run_inspect

    other = tmp_path / "list.json"
    other.write_text(json.dumps([1, 2, 3]))
    code = run_inspect(str(other))

    assert code == 1
    capsys.readouterr()


def test_binary_file_exits_one_no_traceback(tmp_path, capsys):
    """A non-UTF-8/binary file (e.g. the user pointed ``bibr inspect`` at the
    wrong file entirely) must degrade the same as any other invalid input:
    exit 1, a single clear stderr line, never a raw ``UnicodeDecodeError``
    traceback."""
    from bibr.local.inspect import run_inspect

    binary = tmp_path / "binary_garbage.bin"
    binary.write_bytes(b"\x80\x81\xfe")

    code = run_inspect(str(binary))

    assert code == 1
    out, err = capsys.readouterr()
    assert out == ""
    err_lines = [line for line in err.splitlines() if line.strip()]
    assert len(err_lines) == 1
    assert "binary_garbage.bin" in err_lines[0]
    assert "valid" in err_lines[0].lower()
    assert "Traceback" not in err


def test_openapi_shaped_json_exits_one(tmp_path, capsys):
    """A JSON object with a top-level ``info`` dict is not automatically a
    bibr export — an OpenAPI spec is the canonical example of unrelated JSON
    that happens to use the same top-level key."""
    import json

    from bibr.local.inspect import run_inspect

    openapi = tmp_path / "openapi.json"
    openapi.write_text(
        json.dumps({"info": {"title": "x", "version": "1"}, "openapi": "3.0", "paths": {}})
    )

    code = run_inspect(str(openapi))

    assert code == 1
    err = capsys.readouterr().err
    assert "bibr export" in err.lower()


def test_ledger_record_with_only_paper_id_exits_one(tmp_path, capsys):
    """An unversioned JSON record carrying only ``paper_id`` (such as a batch
    ledger event) must not be misidentified as a bibr paper export."""
    import json

    from bibr.local.inspect import run_inspect

    ledger = tmp_path / "event.json"
    ledger.write_text(json.dumps({"paper_id": "p1", "status": "started"}))

    code = run_inspect(str(ledger))

    assert code == 1
    err = capsys.readouterr().err
    assert "bibr export" in err.lower()


def test_legacy_export_without_a_root_schema_version_exits_zero(tmp_path, capsys):
    """Fixture-free, always-running regression coverage for pre-v10.3 exports
    that predate a root ``schema_version``. v11 dispatches on
    a root ``schema_version``, but a file that predates it must still be
    recognized as a bibr export by ``_looks_like_bibr_export`` and render its
    ``info`` metadata (title, DOI, paper type) instead of dashes.

    Built by deep-copying the redistributable, schema-validated
    ``inspect_full_export.json`` fixture and reverting it to the v10 root shape
    — no copyrighted paper text involved."""
    import copy
    import json

    from bibr.local.inspect import run_inspect

    data = copy.deepcopy(json.loads(FULL.read_text()))
    assert "schema_version" in data  # sanity: fixture actually has it to remove
    del data["schema_version"]
    data["info"] = {**data.pop("metadata"), **data.pop("source")}
    # The gate must fire on the bibr-only blocks, not on anything version-ish.
    assert {"author", "bib", "text", "section"} <= set(data)

    legacy = tmp_path / "legacy_export.json"
    legacy.write_text(json.dumps(data))

    code = run_inspect(str(legacy))
    out = capsys.readouterr().out

    assert code == 0
    assert "Title: Deep Learning for Something Great" in out
    assert "DOI: 10.1234/example.5678" in out
    assert "Paper type: empirical" in out


def test_versioned_preset_json_is_rejected(tmp_path, capsys):
    """A versioned bibr preset has ``schema_version`` (int) + ``settings`` but
    is not a paper export and must be rejected with exit 1."""
    import json

    from bibr.local.inspect import run_inspect

    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"schema_version": 1, "settings": {"PIPELINE_MODE": "xl"}}))

    code = run_inspect(str(preset))

    assert code == 1
    assert "bibr export" in capsys.readouterr().err.lower()


# --- crash-safety: malformed-but-parseable payloads must not traceback ------


def test_malformed_validation_and_llm_usage_do_not_crash(tmp_path, capsys):
    """Non-dict issues, non-int counts, wrong-typed usage rows — the report
    must degrade gracefully (inherits Task 5's hardened validation helpers),
    never raise, and still exit 0 for an otherwise-parseable export."""
    import json

    from bibr.local.inspect import run_inspect

    payload = {
        "metadata": {"title": "x"},
        "author": "not-a-list",
        "validation": {"errors": "bad", "warnings": None, "issues": "nope"},
        "extraction": {
            "usage": {"totals": "nope", "breakdown": ["not-a-dict", {"input_tokens": "x"}]}
        },
    }
    path = tmp_path / "weird.json"
    path.write_text(json.dumps(payload))

    code = run_inspect(str(path))

    assert code == 0
    capsys.readouterr()


def test_inspect_keeps_findings_with_unhashable_severity_and_note_code(tmp_path, capsys):
    import json

    from bibr.local.inspect import run_inspect

    payload = {
        "metadata": {"title": "x"},
        "validation": {
            "errors": 1,
            "warnings": 1,
            "issues": [
                {"severity": [], "message": "unknown severity"},
                {"severity": "warning", "message": "warn second"},
                {"severity": "error", "message": "error first"},
            ],
        },
        "extraction": {"warnings": [{"code": {}, "message": "unknown note"}]},
    }
    path = tmp_path / "findings.json"
    path.write_text(json.dumps(payload))

    assert run_inspect(str(path)) == 0
    report = capsys.readouterr().out
    assert (
        report.index("error first") < report.index("warn second") < report.index("unknown severity")
    )
    assert "1 processing note" in report
    assert "unknown note" in report


# --- CLI wiring ---------------------------------------------------------------


def test_cli_parses_inspect_subcommand_with_positional():
    from bibr.local.cli import _build_parser

    args = _build_parser().parse_args(["inspect", str(FULL)])

    assert args.command == "inspect"
    assert args.json_file == str(FULL)


def test_cli_dispatch_calls_run_inspect(monkeypatch):
    """``bibr inspect <file>`` dispatches to ``run_inspect`` and exits with
    its return code."""
    import sys

    from bibr.local import cli

    called = {}

    def _fake_run_inspect(path):
        called["path"] = path
        return 0

    monkeypatch.setattr("bibr.local.inspect.run_inspect", _fake_run_inspect)
    monkeypatch.setattr(sys, "argv", ["bibr", "inspect", str(FULL)])

    try:
        cli.main()
    except SystemExit as e:
        assert e.code == 0
    else:
        raise AssertionError("main() should have called sys.exit(0)")

    assert called["path"] == str(FULL)


# --- every finding and every processing note is listed --------------------------


def _write_export(tmp_path, **blocks):
    import json

    path = tmp_path / "export.json"
    path.write_text(
        json.dumps({"schema_version": "11", "metadata": {"title": "T"}, **blocks}), encoding="utf-8"
    )
    return path


def test_every_validation_issue_is_listed_errors_first(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    issues = [
        {"code": "VAL_TITLE_GENERIC", "severity": "warning", "message": "generic title"},
        {"code": "VAL_UNKNOWN_FUTURE", "severity": "warning", "message": "something new"},
        {"code": "VAL_AUTHOR_EMPTY", "severity": "error", "message": "no authors found"},
        {"code": "VAL_REF_NONE", "severity": "warning", "message": "no references"},
    ]
    path = _write_export(tmp_path, validation={"errors": 1, "warnings": 3, "issues": issues})

    assert run_inspect(str(path)) == 0
    out = capsys.readouterr().out

    lines = [line.strip() for line in out.splitlines()]
    # More than the two the run summary names: all four, the error first with ✗.
    assert lines.index("✗ authors: no authors found  [VAL_AUTHOR_EMPTY]") < lines.index(
        "! title: generic title  [VAL_TITLE_GENERIC]"
    )
    assert "! references: no references  [VAL_REF_NONE]" in lines
    # A code outside every known family is still listed, without a subject prefix.
    assert "! something new  [VAL_UNKNOWN_FUTURE]" in lines


def test_processing_notes_section_lists_every_entry_including_routine_ones(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    notes = [
        {"code": "LLM_SKIPPED", "message": "lite mode: no LLM call"},
        {"code": "REF_FALLBACK", "message": "references read by the fallback parser"},
    ]
    path = _write_export(tmp_path, extraction={"warnings": notes})

    run_inspect(str(path))
    out = capsys.readouterr().out

    section = out.split("Processing notes", 1)[1].split("LLM usage", 1)[0]
    # The run summary leaves LLM_SKIPPED out as routine; inspect is the full record.
    assert "· lite mode: no LLM call  [LLM_SKIPPED]  (routine)" in section
    assert "· references read by the fallback parser  [REF_FALLBACK]" in section
    assert "[REF_FALLBACK]  (routine)" not in section


def test_processing_notes_section_says_none_when_there_are_none(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    run_inspect(str(_write_export(tmp_path)))
    out = capsys.readouterr().out

    assert out.split("Processing notes", 1)[1].split("LLM usage", 1)[0].strip() == "none"


# --- a folder of results -----------------------------------------------------------


def _results_folder(tmp_path, ids=("adams-2024", "brown-2025"), *, as_json=False):
    """What ``bibr batch --out results`` leaves behind, with one export for each id."""
    import json

    from bibr.export.tables import write_tables

    results = tmp_path / "results"
    results.mkdir()
    papers = []
    for number, paper_id in enumerate(ids, start=1):
        paper = json.loads(FULL.read_text(encoding="utf-8"))
        paper["schema_version"] = _current_schema()
        paper["paper_id"] = paper_id
        paper["metadata"]["title"] = f"Study number {number}"
        papers.append(paper)
    if as_json:
        for paper in papers:
            (results / f"{paper['paper_id']}.json").write_text(json.dumps(paper), encoding="utf-8")
    else:
        write_tables(papers, results / "tables")
    (results / "outcomes.jsonl").write_text("{}\n", encoding="utf-8")
    (results / "run_info.json").write_text("{}", encoding="utf-8")
    return results


def _current_schema() -> str:
    from bibr.export.models import _SCHEMA_VERSION

    return _SCHEMA_VERSION


@pytest.mark.parametrize("as_json", [False, True])
def test_a_folder_of_results_lists_its_papers(tmp_path, capsys, as_json):
    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path, as_json=as_json)

    assert run_inspect(str(results)) == 0
    out = capsys.readouterr().out

    assert "2 papers" in out
    assert "adams-2024" in out and "Study number 1" in out
    assert "brown-2025" in out and "Study number 2" in out
    # The command to go on with, ready to copy.
    assert f"bibr inspect {results} --paper-id adams-2024" in out.replace("\n", "")


@pytest.mark.parametrize("as_json", [False, True])
def test_one_paper_of_a_folder_of_results(tmp_path, capsys, as_json):
    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path, as_json=as_json)

    assert run_inspect(str(results), paper_id="brown-2025") == 0
    out = capsys.readouterr().out

    assert "Title: Study number 2" in out
    assert "Study number 1" not in out
    assert "Processing notes" in out


def test_a_folder_with_one_paper_shows_that_paper(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    assert run_inspect(str(_results_folder(tmp_path, ids=("adams-2024",)))) == 0
    out = capsys.readouterr().out

    assert "Title: Study number 1" in out
    assert "Processing notes" in out


def test_a_paper_that_the_folder_does_not_hold(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path)

    assert run_inspect(str(results), paper_id="clark-2026") == 1
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "clark-2026" in captured.err
    assert f"bibr inspect {results}" in captured.err
    assert "Traceback" not in captured.err


def test_the_name_of_a_result_that_is_in_the_tables(tmp_path, capsys):
    """After a batch, ``results/<paper>.json`` is the first thing to try. By default there is none."""
    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path)

    assert run_inspect(str(results / "brown-2025.json")) == 1
    captured = capsys.readouterr()

    assert f"bibr inspect {results} --paper-id brown-2025" in captured.err


@pytest.mark.parametrize("ids", [("adams-2024", "brown-2025"), ("adams-2024",)])
def test_the_papers_that_failed_are_not_forgotten(tmp_path, capsys, ids):
    """The list holds what was read. Who only looks here would miss the others."""
    import json

    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path, ids=ids)
    rows = [{"paper_id": paper_id, "status": "ok"} for paper_id in ids]
    rows += [
        {"paper_id": "clark-2026", "status": "failed", "error_code": "encrypted_file"},
        {"paper_id": "davis-2026", "status": "failed", "error_code": "interrupted"},
    ]
    (results / "outcomes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    assert run_inspect(str(results)) == 0
    out = capsys.readouterr().out.replace("\n", " ")

    # An interrupted paper has no verdict yet, and the next run reads it.
    assert "1 paper failed: clark-2026." in out
    assert f"bibr batch report {results}" in out

    assert run_inspect(str(results), paper_id="adams-2024") == 0
    assert "clark-2026" not in capsys.readouterr().out


def test_a_long_folder_of_results_shows_the_first_papers(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    ids = tuple(f"paper-{n:02}" for n in range(1, 26))

    assert run_inspect(str(_results_folder(tmp_path, ids=ids))) == 0
    out = capsys.readouterr().out

    assert "25 papers" in out
    assert "paper-20" in out
    assert "paper-21" not in out
    assert "5 more" in out


def test_a_paper_with_a_gap_is_marked_in_the_list(tmp_path, capsys):
    import json

    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path, as_json=True)
    path = results / "brown-2025.json"
    paper = json.loads(path.read_text(encoding="utf-8"))
    paper["extraction"]["warnings"] = [
        {"code": "OCR_TABLE_DROPPED", "message": "Table 2 was not read"}
    ]
    path.write_text(json.dumps(paper), encoding="utf-8")

    assert run_inspect(str(results)) == 0
    lines = capsys.readouterr().out.splitlines()

    marked = [line for line in lines if "may be incomplete" in line]
    assert len(marked) == 1
    assert "tables" in marked[0]


def test_a_paper_with_warnings_is_marked_in_the_list(tmp_path, capsys):
    """``bibr chew`` counts such papers, so the list of the folder says which ones they are."""
    import json

    from bibr.local.inspect import run_inspect

    results = _results_folder(tmp_path, as_json=True)
    issue = {"code": "VAL_AUTHOR_SUSPECT", "severity": "warning", "message": "check"}
    for name, issues in (("adams-2024", []), ("brown-2025", [issue])):
        path = results / f"{name}.json"
        paper = json.loads(path.read_text(encoding="utf-8"))
        paper["extraction"]["validation"] = {
            "errors": 0,
            "warnings": len(issues),
            "issues": issues,
        }
        path.write_text(json.dumps(paper), encoding="utf-8")

    assert run_inspect(str(results)) == 0
    marked = [line for line in capsys.readouterr().out.splitlines() if "to review" in line]

    assert len(marked) == 1
    assert "brown-2025" in marked[0]
    assert marked[0].endswith("1 warning to review (authors)")


def test_a_folder_without_results_is_a_one_line_error(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    assert run_inspect(str(tmp_path)) == 1
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "holds no results of bibr" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_inspect_escapes_rich_markup_in_title_and_path(tmp_path, capsys):
    from bibr.local.inspect import run_inspect

    bracket_dir = tmp_path / "study_[bold]_dir"
    bracket_dir.mkdir(parents=True)
    path = _write_export(
        bracket_dir,
        metadata={"title": "Study of [/i] and [red] brackets"},
    )
    assert run_inspect(str(path)) == 0
    captured = capsys.readouterr()
    unwrapped = "".join(line.strip() for line in captured.out.splitlines())
    assert "Study of [/i] and [red] brackets" in captured.out
    assert "study_[bold]_dir" in unwrapped
    assert captured.err == ""


def test_coverage_counts_unresolved_occurrences_separately():
    from bibr.local.inspect import _citation_coverage

    data = {
        "xref": [{"xref_type": "bib", "target_id": target} for target in [1, 1, None]],
        "bib": [{}, {}],
    }
    assert _citation_coverage(data) == "2 linked, 1 unresolved → 1 of 2 references cited (50%)"


# --- who extracted it ------------------------------------------------------------------


def _inspected(tmp_path, capsys, **blocks) -> str:
    import json

    from bibr.local.inspect import run_inspect

    path = tmp_path / "paper.json"
    path.write_text(json.dumps({"schema_version": "14.0", "author": [], **blocks}))
    assert run_inspect(str(path)) == 0
    return capsys.readouterr().out


def test_inspect_names_the_version_that_extracted_the_paper(tmp_path, capsys):
    producer = {"name": "bibr", "version": "0.9.6", "build_sha": None}

    out = _inspected(tmp_path, capsys, extraction={"producer": producer})

    assert "Extracted by: bibr 0.9.6\n" in out


def test_inspect_names_the_converter_too(tmp_path, capsys):
    extraction = {
        "producer": {"name": "grobid", "version": "0.9.1"},
        "converter": {"name": "metacheck", "version": "0.6.2"},
    }

    out = _inspected(tmp_path, capsys, extraction=extraction)

    assert "Extracted by: grobid 0.9.1, converted by metacheck 0.6.2\n" in out


def test_inspect_reads_the_version_of_older_exports(tmp_path, capsys):
    assert "bibr 0.8.1" in _inspected(tmp_path, capsys, extraction={"bibr_version": "0.8.1"})
    assert "Extracted by: —" in _inspected(tmp_path, capsys)
    assert "Extracted by: —" in _inspected(tmp_path, capsys, extraction={"producer": "bibr"})


def test_citations_without_a_reference_list_are_not_called_absent():
    """The text can cite works by number while the file ends before its list."""
    from bibr.local.inspect import _citation_coverage

    assert (
        _citation_coverage({"xref": [], "bib": []}) == "none linked, as there is no reference list"
    )
    assert _citation_coverage({"xref": [], "bib": [{"bib_id": 1}]}) == "none linked"
    assert _citation_coverage({}) == "not present"

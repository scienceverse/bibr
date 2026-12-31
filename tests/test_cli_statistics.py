"""``bibr statistics``: the statistics of saved exports, each with its sentence, as a CSV file."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from bibr.local.cli.parser import _build_parser

INSPECT = Path(__file__).parent / "fixtures" / "inspect_full_export.json"


def _run(*argv: str) -> int:
    from bibr.local.cli.statistics_csv import run_statistics

    return run_statistics(_build_parser().parse_args(["statistics", *argv]))


def _paper(paper_id: str, sentences: list[dict], stats: list[dict], **extra) -> dict:
    data = json.loads(INSPECT.read_text())
    data["paper_id"] = paper_id
    data["source"]["file_name"] = f"{paper_id}.pdf"
    data["table"] = []
    data["text"] = [
        {
            "text_id": position,
            "paragraph_id": position,
            "section_id": 3,
            "page_number": 7,
            "kind": "body",
            "formatted": None,
            **sentence,
        }
        for position, sentence in enumerate(sentences, start=1)
    ]
    data["stat"] = [
        {
            "stat_id": position,
            "text_id": 1,
            "grp_id": 1,
            "verbatim": None,
            "df": None,
            "comp": "=",
            **stat,
        }
        for position, stat in enumerate(stats, start=1)
    ]
    data.update(extra)
    return data


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Two papers, one of them without a statistic, as ``bibr chew -o`` leaves them."""
    folder = tmp_path / "results"
    folder.mkdir()
    voles = _paper(
        "voles",
        [
            {"text": "Trust was higher after grooming, t(28) = 2.10, p = .045, χ² ≤ 3."},
            {"text": "* p < .05, two-tailed.", "section_id": None, "kind": "footnote"},
        ],
        [
            {"lhs": "t", "df": "28", "rhs": "2.10", "verbatim": "t(28) = 2.10"},
            {"lhs": "p", "rhs": ".045", "verbatim": "p = .045"},
            {"lhs": "χ²", "comp": "≤", "rhs": "3", "grp_id": 2},
            {"lhs": "p", "comp": "<", "rhs": ".05", "text_id": 2, "grp_id": 3},
        ],
        table=json.loads(INSPECT.read_text())["table"],
    )
    (folder / "voles.json").write_text(json.dumps(voles), encoding="utf-8")
    (folder / "voles.json.receipt.json").write_text(json.dumps({"paper_id": "voles"}))
    review = _paper("review", [{"text": "We review the literature."}], [])
    (folder / "review.json").write_text(json.dumps(review), encoding="utf-8")
    return folder


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig"))))


def test_each_statistic_is_a_row_with_its_paper_page_and_sentence(results, tmp_path, capsys):
    out = tmp_path / "statistics.csv"
    assert _run(str(results), "-o", str(out)) == 0
    rows = _rows(out)
    assert rows[0] == {
        "paper_id": "voles",
        "file": "voles.pdf",
        "doi": "10.1234/example.5678",
        "page": "7",
        "section": "Discussion",
        "place": "body",
        "group": "1",
        "statistic": "t",
        "df": "28",
        "comparator": "=",
        "value": "2.10",
        "printed": "t(28) = 2.10",
        "sentence": "Trust was higher after grooming, t(28) = 2.10, p = .045, χ² ≤ 3.",
    }
    assert [row["statistic"] for row in rows] == ["t", "p", "χ²", "p"]
    # A note under a table is told apart from a result.
    assert (rows[3]["place"], rows[3]["section"]) == ("footnote", "")
    assert "4 statistics from 2 papers" in capsys.readouterr().err


def test_a_statistic_without_its_printed_form_is_put_together(results, tmp_path):
    out = tmp_path / "statistics.csv"
    _run(str(results), "-o", str(out))
    assert _rows(out)[2]["printed"] == "χ² ≤ 3"


def test_excel_reads_the_file_as_utf_8(results, tmp_path):
    out = tmp_path / "statistics.csv"
    _run(str(results), "-o", str(out))
    # Without this mark, Excel takes the letters for the old code page of the computer.
    assert out.read_bytes().startswith(b"\xef\xbb\xbfpaper_id,file,")


def test_p_values_alone(results, tmp_path, capsys):
    out = tmp_path / "p-values.csv"
    assert _run(str(results), "-o", str(out), "--p-values") == 0
    assert [row["printed"] for row in _rows(out)] == ["p = .045", "p < .05"]
    assert "2 p-values from 2 papers" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "value", "is_one"),
    [
        ("p", ".045", True),
        ("P", "5 × 10⁻⁸", True),
        ("ps", ".05", True),
        ("p-values", "0.05", True),
        ("P value", "5%", True),
        ("p_FDR", ".025", True),
        ("Pfor trend", "0.569", True),
        ("PΔM", "1.3E−05", True),
        ("PHQ", "10", False),
        ("PSQI", "8", False),
        ("t", ".045", False),
        ("Poisson", "~3 per 30 min", False),
        ("PT-EXT", "63.4%", False),
        ("padj", "0.006", True),
        ("PCLOSE", ".990", True),
        ("Pembryo-weight", "0.002", True),
        ("PABAK", "0.37", False),
        ("PRE", ".051", False),
        ("PP4", "0.9", False),
        ("pseudo-R2", ".21", False),
        ("Pearson correlation coefficient", "0.8", False),
        ("posterior probability", "0.56", False),
    ],
)
def test_what_counts_as_a_p_value(name, value, is_one):
    from bibr.export.spreadsheet import is_p_value

    assert is_p_value({"lhs": name, "rhs": value}) is is_one


def test_papers_without_a_statistic_are_named(results, tmp_path, capsys):
    _run(str(results), "-o", str(tmp_path / "statistics.csv"))
    assert "None found in review" in " ".join(capsys.readouterr().err.split())


def test_it_says_what_the_list_leaves_out(results, tmp_path, capsys):
    """Without this, a count of alphas or p-values looks complete."""
    _run(str(results / "review.json"), "-o", str(tmp_path / "review.csv"))
    err = " ".join(capsys.readouterr().err.split())
    assert 'Not in this list: values in words, such as "α was .94", and numbers' in err
    assert "only in a table or a formula" in err


def test_standard_output_is_plain_csv(results, capsysbinary):
    assert _run(str(results)) == 0
    out = capsysbinary.readouterr().out
    assert out.startswith(b"paper_id,file,")
    assert "χ²".encode() in out
    assert b"\r\r\n" not in out


def test_the_file_name_ends_in_csv(results, tmp_path, capsys):
    out = tmp_path / "statistics.xlsx"
    assert _run(str(results), "-o", str(out)) == 2
    assert not out.exists()
    err = " ".join(capsys.readouterr().err.split())
    assert "statistics.csv" in err
    assert "Excel" in err


def test_without_a_result_it_says_what_to_pass(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _run(str(empty), "-o", str(tmp_path / "statistics.csv")) == 2
    err = capsys.readouterr().err
    assert "No JSON exports found" in err
    assert "bibr statistics results/ -o statistics.csv" in err


def test_a_paper_instead_of_a_result_is_explained(tmp_path, capsys):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    assert _run(str(pdf), "-o", str(tmp_path / "statistics.csv")) == 1
    assert "bibr chew" in capsys.readouterr().err


def test_a_file_that_is_open_elsewhere_is_one_line(results, tmp_path, monkeypatch, capsys):
    """Excel on Windows keeps an open file from being replaced."""
    from bibr.export import spreadsheet

    def refuse(*_args, **_kwargs):
        raise PermissionError(13, "The process cannot access the file", "statistics.csv")

    monkeypatch.setattr(spreadsheet.os, "replace", refuse)
    assert _run(str(results), "-o", str(tmp_path / "statistics.csv")) == 1
    err = " ".join(capsys.readouterr().err.split())
    assert "Close it in Excel" in err
    assert list(tmp_path.glob(".*tmp*")) == []


@pytest.mark.parametrize(
    ("cell", "written"),
    [
        ('=HYPERLINK("http://example.org")', '\'=HYPERLINK("http://example.org")'),
        ("@SUM(A1)", "'@SUM(A1)"),
        ("+cmd|' /C calc'!A0", "'+cmd|' /C calc'!A0"),
        ("-2+3+cmd|' /C calc'!A0", "'-2+3+cmd|' /C calc'!A0"),
        ("=", "="),
        ("-0.12*", "-0.12*"),
        ("-.25 (0.05)", "-.25 (0.05)"),
        ("−.25", "−.25"),
        ("--", "--"),
        ("+", "+"),
        (None, ""),
        (3, "3"),
    ],
)
def test_text_of_a_paper_never_runs_as_a_formula(cell, written):
    """A PDF can come from anyone, and a spreadsheet runs a cell that starts with "="."""
    from bibr.export.spreadsheet import csv_cell

    assert csv_cell(cell) == written


def test_the_command_is_on_the_help_screen():
    from bibr.local.cli import ui

    assert "statistics" in ui._COMMAND_ORDER
    args = _build_parser().parse_args(["statistics", "results/"])
    assert (args.inputs, args.out, args.p_values) == (["results/"], None, False)

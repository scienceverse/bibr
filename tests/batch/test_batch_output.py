"""What ``bibr batch`` prints while it works and at the end, for a reader who does not know bibr's insides."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from bibr.batch.report import compute_report, render_report
from bibr.batch.runner import BatchOptions, LocalOptions, WarmChewMany, run_batch
from bibr.pipeline.progress import RichProgress, files_detail


def _states(*names):
    return [SimpleNamespace(path=Path(name)) for name in names]


def _progress(**kwargs) -> tuple[RichProgress, io.StringIO]:
    progress = RichProgress(**kwargs)
    out = io.StringIO()
    progress._console = Console(file=out, width=200, color_system=None)
    return progress, out


def test_a_step_says_which_papers_it_works_on():
    assert files_detail(_states("a.pdf")) == "a.pdf"
    assert files_detail(_states("a.pdf", "b.pdf", "c.docx")) == "3 files"
    assert files_detail([]) == ""


def test_only_a_run_over_several_papers_names_them():
    progress, out = _progress(stages=["layout"], name_files=True)
    progress.stage_start("layout", "a [1].pdf")
    assert out.getvalue().strip() == "[1/1] Analyzing layout... a [1].pdf"

    progress, out = _progress(stages=["layout"])
    progress.stage_start("layout", "a.pdf")
    assert out.getvalue().strip() == "[1/1] Analyzing layout..."


def _warm(**local) -> WarmChewMany:
    warm = WarmChewMany.__new__(WarmChewMany)
    options = LocalOptions(**local)
    warm._stages, warm._stage_labels = options.stages, options.stage_labels
    return warm


def test_the_steps_of_a_batch_count_only_what_its_files_need():
    from bibr.pipeline.progress import STAGES

    warm = _warm(
        stages=[stage for stage in STAGES if stage != "enrich"],
        stage_labels={"ocr": "Reading the PDF text layer"},
    )
    progress = warm._progress([Path("a.pdf"), Path("b.pdf")])
    progress._console = Console(file=(out := io.StringIO()), width=200, color_system=None)
    for stage in ("validate", "layout", "ocr"):
        progress.stage_start(stage, "a.pdf")
    assert [line.strip() for line in out.getvalue().splitlines()] == [
        "[1/6] Checking file... a.pdf",
        "[2/6] Analyzing layout... a.pdf",
        "[3/6] Reading the PDF text layer... a.pdf",
    ]


def _row(paper_id, **fields):
    base = {
        "paper_id": paper_id,
        "stem": paper_id,
        "status": "ok",
        "started_at": "2026-12-31T02:44:38+00:00",
        "finished_at": "2026-12-31T02:45:21+00:00",
        "duration_s": 7.0,
        "run_id": "r1",
        "n_refs": 40,
        "n_matched": 0,
        "llm_tokens": 0,
        "stage_times": {"layout": 2.0, "extract": 3.0},
    }
    return {**base, **fields}


def _line(text: str, label: str) -> str | None:
    return next((x.strip() for x in text.splitlines() if x.strip().startswith(label)), None)


def test_the_report_counts_matches_only_when_references_were_looked_up():
    text = render_report(compute_report([_row("a")]))
    assert _line(text, "references") == "references   40 refs · 40.0 / paper"

    looked_up = {"stage_times": {"layout": 2.0, "enrich": 1.0}}
    text = render_report(compute_report([_row("a", **looked_up)]))
    assert _line(text, "references") == "references   40 refs · 0 matched (0%) · 40.0 / paper"


def test_the_report_leaves_out_the_tokens_of_a_run_without_a_language_model():
    assert _line(render_report(compute_report([_row("a")])), "llm tokens") is None
    text = render_report(compute_report([_row("a", llm_tokens=1200)]))
    assert _line(text, "llm tokens") == "llm tokens   1,200 total · 1,200 / paper"


@pytest.mark.parametrize(
    ("finished", "length"),
    [
        ("2026-12-31T02:45:21+00:00", "43 s"),
        ("2026-12-31T02:57:08+00:00", "12 min 30 s"),
        ("2026-12-31T20:56:38+00:00", "18 h 12 min"),
    ],
)
def test_the_report_gives_the_length_of_a_run_in_units_that_fit(finished, length):
    text = render_report(compute_report([_row("a", finished_at=finished)]))
    assert _line(text, "window").endswith(f"({length})")


def test_the_report_names_the_papers_that_may_be_incomplete():
    rows = [
        _row("a", warnings={"count": 1, "codes": {"OCR_TABLE_DROPPED": 1}}),
        _row("b", warnings={"count": 3, "codes": {"OCR_TABLE_DROPPED": 2, "REF_PARSE_LOST": 1}}),
        _row("c", warnings={"count": 1, "codes": {"STATEMENT_TAGGER": 1}}),
    ]
    report = compute_report(rows)
    assert report["warnings"]["incomplete"] == {
        "papers": 2,
        "parts": {"tables": ["a", "b"], "references": ["b"]},
    }
    text = render_report(report)
    assert _line(text, "gaps") == (
        "gaps         2 papers may lack content · tables: a, b · references: b"
    )


def test_a_note_on_how_a_paper_was_read_is_no_gap():
    text = render_report(
        compute_report([_row("c", warnings={"count": 4, "codes": {"STATEMENT_TAGGER": 4}})])
    )
    assert _line(text, "gaps") is None
    assert _line(text, "warnings") is None
    assert _line(text, "notes") == "notes        1 paper · statement found by its content ×4"


def test_the_report_names_five_papers_and_counts_the_others():
    rows = [_row(f"p{i}", warnings={"count": 1, "codes": {"REF_SEG_FAILED": 1}}) for i in range(7)]
    text = render_report(compute_report(rows))
    assert _line(text, "gaps").endswith("references: p0, p1, p2, p3, p4 and 2 more")


def test_the_shares_of_the_steps_use_words_that_fit_every_run():
    """Without an OCR model, "ocr 11%" is wrong, and "parse_segment" is a name from the code."""
    row = _row(
        "a", stage_times={"layout": 40.0, "ocr": 10.0, "parse_segment": 20.0, "extract": 30.0}
    )
    printed = render_report(compute_report([row]))
    line = next(line for line in printed.splitlines() if "stage share" in line)
    assert line.split("stage share")[1].strip() == (
        "layout 40% · extract 30% · parsing 20% · reading 10%"
    )


class _Result:
    ok = True

    def __init__(self, stem: str):
        self.data = {"paper_id": stem, "text": [{"id": 1}], "bib": [], "processing_warnings": []}


class _FakeChewMany:
    def __call__(self, paths, batch_size):
        return [_Result(path.stem) for path in paths]

    def close(self):
        pass


def _run(monkeypatch, inputs, out) -> tuple[int, str]:
    monkeypatch.setattr("bibr.batch.runner.local_build_sha", lambda: "deadbeef")
    monkeypatch.setattr("bibr.batch.runner.open_chew_many", lambda local: _FakeChewMany())
    buffer = io.StringIO()
    options = BatchOptions(
        inputs=[str(inputs)],
        out=out,
        local=LocalOptions(chew_options={"memory_mode": "balanced"}, batch_size=2),
        cli_options={},
        tables=False,
    )
    code = run_batch(options, console=Console(file=buffer, width=200, color_system=None))
    return code, buffer.getvalue()


def test_a_batch_says_when_two_files_are_the_same_paper(monkeypatch, tmp_path):
    papers = tmp_path / "papers"
    papers.mkdir()
    for name, content in (("a", b"one"), ("b", b"two"), ("copy of a", b"one")):
        (papers / f"{name}.pdf").write_bytes(b"%PDF-1.4\n" + content)
    code, printed = _run(monkeypatch, papers, tmp_path / "out")
    assert code == 0
    assert "the same file under 2 names, read twice: a.pdf, copy of a.pdf" in printed
    assert "b.pdf, " not in printed


def test_an_output_folder_that_cannot_be_made_is_one_line(monkeypatch, tmp_path):
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "a.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "file").write_text("not a folder")
    code, printed = _run(monkeypatch, papers, tmp_path / "file" / "out")
    assert code == 2
    assert "Cannot write to" in printed and str(tmp_path / "file" / "out") in printed.replace(
        "\n", ""
    )

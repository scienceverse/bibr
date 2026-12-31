"""Report computations over a synthetic ledger."""

from __future__ import annotations

import json

from bibr.batch.report import compute_report, render_report


def _row(paper_id, status="ok", **fields):
    base = {
        "paper_id": paper_id,
        "status": status,
        "started_at": "2026-09-02T10:00:00+00:00",
        "finished_at": "2026-09-02T10:01:00+00:00",
        "run_id": "r1",
    }
    base.update(fields)
    return base


def _ledger():
    return [
        _row(
            "a",
            duration_s=10.0,
            stage_times={"ocr": 6.0, "extract": 3.0, "enrich": 1.0},
            llm_tokens=1000,
            n_refs=10,
            n_matched=8,
            warnings={"count": 2, "codes": {"VALIDATION:warning:X": 2}},
        ),
        _row(
            "b",
            duration_s=20.0,
            stage_times={"ocr": 12.0, "extract": 6.0, "enrich": 2.0},
            llm_tokens=3000,
            n_refs=30,
            n_matched=22,
            warnings={"count": 1, "codes": {"VALIDATION:warning:X": 1, "OTHER": 1}},
            finished_at="2026-09-02T12:00:00+00:00",
        ),
        # c failed first, then succeeded in a later attempt: counts as ok.
        _row("c", status="failed", error_code="http_503", failed_stage=None, duration_s=5.0),
        _row(
            "c",
            duration_s=30.0,
            stage_times={"ocr": 30.0},
            llm_tokens=500,
            n_refs=0,
            n_matched=0,
            warnings={"count": 0, "codes": {}},
            run_id="r2",
        ),
        # d failed and stayed failed.
        _row("d", status="failed", error_code="poll_timeout", failed_stage="ocr"),
        _row("e", status="failed", error_code="REF_PARSE", failed_stage="extract", run_id="r2"),
    ]


def test_compute_report_counts_latest_attempt_per_paper():
    report = compute_report(_ledger())
    assert report["papers"] == {
        "total": 5,
        "ok": 3,
        "failed": 2,
        "interrupted": 0,
        "stopped_on_model_override": 0,
        "fell_back_on_model_override": 0,
        "fell_back_capped": 0,
        "attempts": 6,
    }


def test_compute_report_window_and_throughput():
    report = compute_report(_ledger())
    assert report["window"]["started_at"] == "2026-09-02T10:00:00+00:00"
    assert report["window"]["finished_at"] == "2026-09-02T12:00:00+00:00"
    assert report["window"]["hours"] == 2.0
    assert report["throughput_per_hour"] == 1.5  # 3 ok / 2 h


def test_compute_report_latency_percentiles():
    latency = compute_report(_ledger())["latency_s"]
    assert latency["n"] == 3
    assert latency["p50"] == 20.0
    assert latency["p90"] == 28.0
    assert latency["max"] == 30.0
    assert latency["mean"] == 20.0


def test_compute_report_stage_shares_sum_to_100_and_sort_desc():
    shares = compute_report(_ledger())["stage_shares_pct"]
    assert list(shares) == ["ocr", "extract", "enrich"]
    assert shares == {"ocr": 80.0, "extract": 15.0, "enrich": 5.0}


def test_compute_report_excludes_overlapped_prefetch_from_stage_shares():
    # enrich_prefetch runs under extract and is already inside its wall
    # clock (like extraction.timings.total_seconds excludes it): it must
    # not appear as a phantom stage or deflate the real shares.
    rows = [
        _row(
            "p",
            duration_s=42.0,
            stage_times={"ocr": 30.0, "extract": 10.0, "enrich": 2.0, "enrich_prefetch": 8.0},
        ),
    ]
    shares = compute_report(rows)["stage_shares_pct"]
    assert "enrich_prefetch" not in shares
    assert shares == {"ocr": 71.4, "extract": 23.8, "enrich": 4.8}


def test_compute_report_stage_shares_all_overlapped_is_empty():
    rows = [_row("p", duration_s=8.0, stage_times={"enrich_prefetch": 8.0})]
    assert compute_report(rows)["stage_shares_pct"] == {}


def test_compute_report_tokens_and_references():
    report = compute_report(_ledger())
    assert report["llm_tokens"] == {"total": 4500, "papers": 3, "mean_per_paper": 1500.0}
    refs = report["references"]
    assert refs["total"] == 40 and refs["matched"] == 30
    assert refs["match_rate"] == 0.75
    assert refs["mean_per_paper"] == round(40 / 3, 3)


def test_compute_report_failure_breakdown_and_warning_top():
    report = compute_report(_ledger())
    assert report["failures"]["by_error_code"] == {"REF_PARSE": 1, "poll_timeout": 1}
    assert report["failures"]["by_failed_stage"] == {"extract": 1, "ocr": 1}
    assert report["warnings"]["papers_with_warnings"] == 2
    assert report["warnings"]["top"] == [
        {"warning": "VALIDATION:warning:X", "count": 3},
        {"warning": "OTHER", "count": 1},
    ]


def test_compute_report_filters_by_run_id():
    report = compute_report(_ledger(), run_id="r2")
    assert report["run_id"] == "r2"
    assert report["papers"] == {
        "total": 2,
        "ok": 1,
        "failed": 1,
        "interrupted": 0,
        "stopped_on_model_override": 0,
        "fell_back_on_model_override": 0,
        "fell_back_capped": 0,
        "attempts": 2,
    }


def test_compute_report_on_empty_ledger():
    report = compute_report([])
    assert report["papers"]["total"] == 0
    assert report["throughput_per_hour"] is None
    assert report["latency_s"]["p50"] is None
    assert report["stage_shares_pct"] == {}
    text = render_report(report)
    assert "0 ok · 0 failed" in text


def test_render_report_is_compact_and_json_roundtrips():
    report = compute_report(_ledger())
    text = render_report(report, title="bibr batch report · x")
    lines = text.splitlines()
    assert lines[0] == "bibr batch report · x"
    assert any(line.strip().startswith("papers") and "3 ok · 2 failed" in line for line in lines)
    assert any("1.5 papers/h" in line for line in lines)
    assert any(
        line.split()
        == [
            "per",
            "paper",
            "half",
            "within",
            "20.0s",
            "·",
            "9",
            "in",
            "10",
            "within",
            "28.0s",
            "·",
            "longest",
            "30.0s",
        ]
        for line in lines
    )
    assert any("reading 80% · extract 15% · enrich 5%" in line for line in lines)
    assert any("4,500 total · 1,500 / paper" in line for line in lines)
    assert any("40 refs · 30 matched (75%)" in line for line in lines)
    assert any(
        "REF_PARSE ×1: e · poll_timeout ×1: d | stage: extract ×1 · ocr ×1" in line
        for line in lines
    )
    assert any("VALIDATION:warning:X ×3" in line for line in lines)
    assert json.loads(json.dumps(report)) == report


def test_papers_a_model_override_stopped_are_not_counted_as_failed():
    rows = [
        _row("a", warnings={"count": 1, "codes": {"MODEL_OVERRIDE_INFERENCE_FAILED": 1}}),
        _row("b", status="failed", error_code="model_override_failed"),
        _row("c", status="failed", error_code="model_override_failed"),
        _row("d", status="failed", error_code="REF_PARSE"),
    ]
    report = compute_report(rows)
    assert report["papers"] == {
        "total": 4,
        "ok": 1,
        "failed": 1,
        "interrupted": 0,
        "stopped_on_model_override": 2,
        "fell_back_on_model_override": 1,
        "fell_back_capped": 0,
        "attempts": 4,
    }
    assert report["failures"]["by_error_code"] == {"REF_PARSE": 1}
    lines = render_report(report).splitlines()
    assert any("1 ok · 1 failed · 2 not finished · 4 total" in line for line in lines)
    (override,) = [line for line in lines if line.strip().startswith("override")]
    assert "the run stopped on a model override: 2 papers not finished" in override
    assert "1 paper fell back from an overridden model" in override
    assert "a resumed run processes them again" in override


def test_a_report_without_model_overrides_reads_as_before():
    lines = render_report(compute_report(_ledger())).splitlines()
    assert not any(line.strip().startswith("override") for line in lines)
    assert not any("not finished" in line for line in lines)


def test_a_paper_that_fell_back_three_times_in_a_row_is_reported_as_capped():
    fell_back = {"count": 1, "codes": {"MODEL_OVERRIDE_INFERENCE_FAILED": 1}}
    rows = [_row("a", warnings=fell_back) for _ in range(3)]
    rows += [_row("b", warnings=fell_back), _row("b", warnings=fell_back)]
    papers = compute_report(rows)["papers"]
    assert papers["fell_back_on_model_override"] == 2 and papers["fell_back_capped"] == 1
    lines = render_report(compute_report(rows)).splitlines()
    override = [line for line in lines if line.strip().startswith("override")]
    assert len(override) == 2
    assert "1 paper fell back from an overridden model" in override[0]
    assert "until each has fallen back 3 times in a row" in override[0]
    assert "1 paper fell back on a model override 3 times in a row" in override[1]
    assert "rerun with --retry-failed after fixing the model" in override[1]
    # A paper the candidate answered in between starts counting again.
    rows.insert(1, _row("a"))
    assert compute_report(rows)["papers"]["fell_back_capped"] == 0


def test_the_report_names_the_version_that_read_the_papers():
    report = compute_report([_row("a", bibr_version="0.10.0"), _row("b", bibr_version="0.10.0")])

    assert report["bibr_versions"] == {"0.10.0": 2}
    (line,) = [x for x in render_report(report).splitlines() if x.strip().startswith("version")]
    assert line.split() == ["version", "0.10.0"]


def test_a_report_says_when_different_versions_read_the_papers():
    """A batch that is resumed after an update keeps what the old version read."""
    rows = [
        _row("a", bibr_version="0.9.6"),
        _row("b", bibr_version="0.9.6"),
        _row("c", bibr_version="0.9.6"),
        _row("a", bibr_version="0.10.0"),  # read again: the later attempt counts
    ]
    report = compute_report(rows)

    assert report["bibr_versions"] == {"0.9.6": 2, "0.10.0": 1}
    (line,) = [x for x in render_report(report).splitlines() if x.strip().startswith("versions")]
    assert "0.9.6 ×2 · 0.10.0 ×1" in line
    assert "bibr batch --force reads every paper again" in line


def test_the_table_of_a_resumed_run_says_what_the_old_version_has_read():
    """Its own papers have one version. The folder that people count over has two."""
    rows = [
        _row("a", run_id="r1", bibr_version="0.9.6"),
        _row("b", run_id="r1", bibr_version="0.9.6"),
        _row("c", run_id="r2", bibr_version="0.10.0"),
    ]
    report = compute_report(rows, run_id="r2")

    assert report["papers"]["total"] == 1
    assert report["bibr_versions"] == {"0.10.0": 1}
    assert report["bibr_versions_in_folder"] == {"0.9.6": 2, "0.10.0": 1}
    (line,) = [x for x in render_report(report).splitlines() if x.strip().startswith("version")]
    assert " ".join(line.split()) == (
        "versions 0.9.6 ×2 · 0.10.0 ×1 in this folder: their results can differ; "
        "bibr batch --force reads every paper again"
    )


def test_a_run_in_a_folder_of_one_version_names_it_once():
    rows = [
        _row("a", run_id="r1", bibr_version="0.10.0"),
        _row("b", run_id="r2", bibr_version="0.10.0"),
    ]
    text = render_report(compute_report(rows, run_id="r2"))

    (line,) = [x for x in text.splitlines() if x.strip().startswith("version")]
    assert line.split() == ["version", "0.10.0"]


def test_a_report_of_an_old_ledger_has_no_version_line():
    report = compute_report(_ledger())

    assert report["bibr_versions"] == {}
    assert "version" not in render_report(report)


def test_the_report_names_the_papers_that_failed():
    """Whoever has to ask for an unlocked copy needs the name, not the count."""
    rows = [
        _row("notes", status="failed", error_code="corrupted_file"),
        _row("empty", status="failed", error_code="corrupted_file"),
        _row("locked", status="failed", error_code="encrypted_file"),
        _row("fine"),
    ]
    report = compute_report(rows)
    assert report["failures"]["papers"] == {
        "corrupted_file": ["notes", "empty"],
        "encrypted_file": ["locked"],
    }
    assert "corrupted_file ×2: notes, empty · encrypted_file ×1: locked" in render_report(report)


def test_a_long_list_of_failed_papers_is_cut_in_the_table():
    rows = [_row(f"p{n}", status="failed", error_code="timeout") for n in range(1, 9)]
    report = compute_report(rows)
    assert len(report["failures"]["papers"]["timeout"]) == 8
    assert "timeout ×8: p1, p2, p3, p4, p5 and 3 more" in render_report(report)


def test_one_file_under_two_names_is_not_two_papers():
    rows = [
        _row("smith-2024", sha256="aa"),
        _row("copy-of-smith", sha256="aa"),
        _row("jones-2025", sha256="bb"),
        _row("old-ledger"),
        _row("older-ledger"),
        _row("locked", status="failed", error_code="encrypted_file", sha256="bb"),
    ]
    report = compute_report(rows)
    assert report["papers"]["ok"] == 5
    assert report["same_file"] == [["smith-2024", "copy-of-smith"]]
    assert "same file    smith-2024 = copy-of-smith (counted as separate papers)" in render_report(
        report
    )
    assert "same file" not in render_report(compute_report(rows[2:]))

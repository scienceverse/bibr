"""Tests for bibr/pipeline/progress.py — progress reporting helpers."""

from io import StringIO

import pytest

from bibr.pipeline.progress import (
    STAGES,
    NullProgress,
    ProgressTracker,
    RichProgress,
    _stage_label,
)


def _drawn(progress: RichProgress) -> str:
    """The bar as it stands on the screen."""
    from rich.console import Console

    screen = Console(file=StringIO(), force_terminal=False, no_color=True, width=100)
    screen.print(progress._ocr_progress.get_renderable())
    return screen.file.getvalue()


class TestStageLabel:
    def test_known_stages_have_humanized_labels(self):
        assert _stage_label("validate") == "Checking file"
        assert _stage_label("ocr") == "Reading text (OCR)"
        assert _stage_label("export") == "Writing output"

    def test_unknown_stage_falls_back_to_titlecase(self):
        assert _stage_label("custom_stage") == "Custom_Stage"


class TestNullProgress:
    def test_implements_protocol(self):
        np = NullProgress()
        assert isinstance(np, ProgressTracker)

    def test_all_methods_no_op(self):
        np = NullProgress()
        # None of these should raise or return anything meaningful
        assert np.stage_start("validate") is None
        assert np.stage_end("validate") is None
        assert np.ocr_start(10) is None
        assert np.ocr_region_done() is None
        assert np.ocr_end() is None


class TestRichProgress:
    def _make(self, stages=None, **options):
        # Direct stderr-bound Console output to a buffer for inspection
        from rich.console import Console

        rp = RichProgress(stages=stages, **options)
        rp._console = Console(file=StringIO(), force_terminal=False, no_color=True)
        return rp

    def test_uses_default_stages_when_none(self):
        rp = self._make()
        assert rp._stages == STAGES
        assert rp._total_stages == len(STAGES)

    def test_filtered_stages_renumbered(self):
        rp = self._make(stages=["validate", "ocr", "export"])
        assert rp._total_stages == 3
        assert rp._stage_index["ocr"] == 1
        assert rp._stage_index["export"] == 2

    @pytest.mark.parametrize(
        ("stage", "label"),
        [("docx", "Reading DOCX"), ("jats", "Reading JATS XML"), ("html", "Reading HTML/ePub")],
    )
    def test_native_reading_stage_is_reported(self, stage, label):
        rp = self._make(stages=["validate", stage, "parse", "export"])
        rp.stage_start(stage)
        output = rp._console.file.getvalue()
        assert "[2/4]" in output
        assert label in output

    def test_explicit_empty_stage_list_stays_empty(self):
        rp = self._make(stages=[])
        rp.stage_start("docx")
        assert rp._console.file.getvalue() == ""

    def test_stage_start_logs_position(self):
        rp = self._make(stages=["validate", "ocr"], name_files=True)
        rp.stage_start("ocr", detail="paper [1].pdf")
        out = rp._console.file.getvalue()
        assert "[2/2]" in out
        assert "Reading text (OCR)" in out
        assert "paper [1].pdf" in out

    def test_a_run_over_one_paper_does_not_repeat_its_name(self):
        rp = self._make(stages=["validate", "ocr"])
        rp.stage_start("ocr", detail="paper.pdf")
        assert "paper.pdf" not in rp._console.file.getvalue()

    def test_stage_start_unknown_stage_silent(self):
        rp = self._make(stages=["validate"])
        rp.stage_start("nonexistent")
        assert rp._console.file.getvalue() == ""

    def test_stage_end_clears_timer(self):
        rp = self._make()
        rp.stage_start("validate")
        rp.stage_end("validate")
        assert rp._stage_start_time is None

    def test_stage_end_without_start_is_safe(self):
        rp = self._make()
        rp.stage_end("validate")  # no start — should not raise

    def test_ocr_lifecycle(self):
        rp = self._make()
        rp.ocr_start(5)
        assert rp._ocr_total == 5
        assert rp._ocr_done == 0
        for _ in range(5):
            rp.ocr_region_done()
        assert rp._ocr_done == 5
        rp.ocr_end()
        assert rp._ocr_progress is None

    @pytest.mark.parametrize(
        ("seconds_each", "done", "words"),
        [
            (15.0, 2, ""),  # two regions say too little
            (15.0, 20, "about 13 min left"),
            (15.0, 69, "less than a minute left"),
            (15.0, 72, ""),
            (0.2, 40, ""),  # over in a few seconds: no need to say
        ],
    )
    def test_a_long_scan_says_how_long_it_still_takes(self, monkeypatch, seconds_each, done, words):
        clock = [100.0]
        monkeypatch.setattr("bibr.pipeline.progress.time.monotonic", lambda: clock[0])
        rp = self._make()
        rp.ocr_start(72)
        for _ in range(done):
            clock[0] += seconds_each
            rp.ocr_region_done()

        assert rp._ocr_time_left() == words
        assert words in _drawn(rp)
        rp.ocr_end()

    def test_the_minutes_left_follow_pages_that_take_longer(self, monkeypatch):
        """The last pages of a paper are often dense: tables, and references in small print."""
        clock = [100.0]
        monkeypatch.setattr("bibr.pipeline.progress.time.monotonic", lambda: clock[0])
        rp = self._make()
        rp.ocr_start(72)
        for seconds in [5.0] * 34 + [15.0] * 17:
            clock[0] += seconds
            rp.ocr_region_done()

        # 21 regions at 15 seconds each. The pace of the whole run would say 3 minutes.
        assert rp._ocr_time_left() == "about 5 min left"
        rp.ocr_end()

    def test_the_minutes_left_do_not_drop_when_a_few_regions_are_quick(self, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr("bibr.pipeline.progress.time.monotonic", lambda: clock[0])
        rp = self._make()
        rp.ocr_start(72)
        for seconds in [15.0] * 34 + [1.0] * 18:
            clock[0] += seconds
            rp.ocr_region_done()

        # 20 regions at the 10 seconds of the whole run, not at the last second each.
        assert rp._ocr_time_left() == "about 3 min left"
        rp.ocr_end()

    def test_ocr_region_done_without_start_is_safe(self):
        rp = self._make()
        rp.ocr_region_done()  # no start — should not raise

    def test_ocr_end_without_start_is_safe(self):
        rp = self._make()
        rp.ocr_end()  # no start — should not raise


class TestProtocolCompliance:
    @pytest.mark.parametrize("cls", [NullProgress, RichProgress])
    def test_implements_protocol(self, cls):
        instance = cls()
        assert isinstance(instance, ProgressTracker)

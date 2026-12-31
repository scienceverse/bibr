"""The line that says bibr is starting, while its modules load."""

from __future__ import annotations

import io
import sys

import pytest
from rich.console import Console

from bibr.local.cli import ui


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _on_a_terminal(monkeypatch) -> _Terminal:
    """Not a fixture: pytest puts its own stderr back between a fixture and the test."""
    stream = _Terminal()
    monkeypatch.setattr(sys, "stderr", stream)
    return stream


def _seen(text: str) -> str:
    """What stays on the screen: a carriage return goes back to the start of the line."""
    lines = []
    for line in text.split("\n"):
        shown: list[str] = []
        for part in line.split("\r"):
            shown[: len(part)] = part
        lines.append("".join(shown).rstrip())
    return "\n".join(lines).strip("\n")


def test_the_line_is_gone_once_there_is_something_to_say(monkeypatch):
    terminal = _on_a_terminal(monkeypatch)
    ui.starting()
    assert _seen(terminal.getvalue()) == "  Starting..."
    ui.started()
    ui.started()
    print("the plan", file=sys.stderr)
    assert _seen(terminal.getvalue()) == "the plan"


@pytest.mark.parametrize("say", [ui.error, ui.warn, ui.ok])
def test_a_message_takes_its_place(monkeypatch, say):
    terminal = _on_a_terminal(monkeypatch)
    ui.starting()
    say(Console(file=terminal), "No such file")
    assert "Starting" not in _seen(terminal.getvalue())
    assert "No such file" in _seen(terminal.getvalue())


def test_a_log_file_gets_no_such_line(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    ui.starting()
    ui.started()
    assert stream.getvalue() == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["chew", "missing.pdf"],
        ["chew", "--sample", "--dry-run"],
        ["batch", "missing-folder", "--out", "out"],
        ["batch", ".", "--out", "out", "--dry-run"],
    ],
)
def test_chew_and_batch_say_it_first_and_leave_nothing_behind(monkeypatch, tmp_path, argv):
    from bibr.local.cli import main

    terminal = _on_a_terminal(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["bibr", *argv])
    with pytest.raises(SystemExit) as ended:
        main()
        sys.exit(0)
    assert ended.value.code in (0, 1, 2)
    assert terminal.getvalue().startswith("  Starting...\r")
    assert "Starting" not in _seen(terminal.getvalue())


def test_a_batch_report_starts_on_a_clean_line(monkeypatch, tmp_path):
    """The report goes to standard output, which shares the screen with the line."""
    from bibr.batch.ledger import LEDGER_FILENAME
    from bibr.local.cli import main

    (tmp_path / LEDGER_FILENAME).write_text("", encoding="utf-8")
    terminal = _on_a_terminal(monkeypatch)
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setattr(sys, "argv", ["bibr", "batch", "report", str(tmp_path)])
    with pytest.raises(SystemExit) as ended:
        main()
        sys.exit(0)
    assert ended.value.code == 0
    assert _seen(terminal.getvalue()).startswith("bibr batch report")

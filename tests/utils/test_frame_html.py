"""Tables keep their cells in full when several threads render them."""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import bibr
from bibr.utils.frame_html import frame_html


def test_long_cells_are_written_in_full():
    cell = "word " * 40
    html = frame_html(pd.DataFrame({"Measure": [cell.strip()]}))
    assert cell.strip() in html
    assert "<th>Measure</th>" in html


def test_two_threads_never_render_at_the_same_time(monkeypatch):
    """pandas keeps the length of a cell in a global option, so renders must not overlap."""
    running = 0
    most = 0
    count = threading.Lock()

    def slow_to_html(self, **kwargs):
        nonlocal running, most
        with count:
            running += 1
            most = max(most, running)
        time.sleep(0.005)
        with count:
            running -= 1
        return "<table></table>"

    monkeypatch.setattr(pd.DataFrame, "to_html", slow_to_html)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: frame_html(pd.DataFrame()), range(12)))
    assert most == 1


def test_no_module_renders_a_table_past_the_lock():
    package = Path(bibr.__file__).parent
    direct = [
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if re.search(r"\.to_html\(", path.read_text(encoding="utf-8"))
    ]
    assert direct == [str(Path("utils") / "frame_html.py")]

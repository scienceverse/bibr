"""A message of a run over several papers names its paper; what only a developer can read is for ``-v``."""

from __future__ import annotations

import asyncio
import logging

import pytest

from bibr.local.cli import _QuietFormatter
from bibr.processing_warnings import WarningCode
from bibr.utils import current_paper


@pytest.fixture(autouse=True)
def _fresh():
    yield
    current_paper.several_papers(False)
    current_paper.note_paper(None)


def _shown(message: str, *args) -> str:
    record = logging.LogRecord("bibr.x", logging.WARNING, __file__, 1, message, args, None)
    return _QuietFormatter().format(record).strip()


def test_a_message_names_its_paper_when_the_run_has_several():
    current_paper.several_papers()
    current_paper.note_paper("a.pdf")
    assert _shown("Table on page %d was dropped", 8) == "! a.pdf: Table on page 8 was dropped"
    # Not twice, where the message has the name already.
    assert _shown("Parse failed for %s", "a.pdf") == "! Parse failed for a.pdf"


def test_a_message_names_no_paper_when_there_is_only_one():
    current_paper.note_paper("a.pdf")
    assert _shown("Table on page %d was dropped", 8) == "! Table on page 8 was dropped"


def test_papers_read_at_the_same_time_keep_their_names():
    current_paper.several_papers()

    async def read(name: str) -> str:
        current_paper.note_paper(name)
        await asyncio.sleep(0)
        return await asyncio.to_thread(_shown, "dropped")

    async def both():
        return await asyncio.gather(read("a.pdf"), read("b.pdf"))

    assert asyncio.run(both()) == ["! a.pdf: dropped", "! b.pdf: dropped"]


def _extractor():
    from types import SimpleNamespace

    from bibr.extract.core_metadata import CoreMetadataExtractor

    extractor = CoreMetadataExtractor.__new__(CoreMetadataExtractor)
    extractor.contents = SimpleNamespace(processing_warnings=[])
    return extractor


@pytest.mark.parametrize(
    ("code", "level"),
    [
        (WarningCode.AUTHORS_EMPTY, logging.WARNING),
        (WarningCode.PAPER_CLASSIFICATION_FAILED, logging.WARNING),
        (WarningCode.FRONT_TAGGER_FLAGGED, logging.INFO),
        (WarningCode.LLM_RESPONSE_REPAIRED, logging.INFO),
    ],
)
def test_a_remark_on_how_the_title_page_was_read_is_no_warning(caplog, code, level):
    extractor = _extractor()
    with caplog.at_level(logging.INFO, logger="bibr"):
        extractor._record_metadata_warning(code, "what happened")
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (level, f"what happened ({code})")
    ]
    # The result keeps both.
    assert [w.code for w in extractor.contents.processing_warnings] == [code]

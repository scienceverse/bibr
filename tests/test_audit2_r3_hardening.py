"""Regression tests for R3 pre-declan hardening fixes (batcher, tables, consolidate, JATS, DOCX, remote)."""

from __future__ import annotations

import asyncio
import errno
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from bibr.batch.remote import RemoteExecutor, RemoteOptions
from bibr.enrich.consolidate import _doi_match_corroborates
from bibr.export.corpus import PublishedFileSyncError
from bibr.export.tables import StreamingTablesWriter, write_tables
from bibr.input.docx_native import DocxParser
from bibr.input.jats_native import JatsParser
from bibr.local.cli.tables import export_files
from bibr.serve.batching import GpuBatcher


def _minimal_export(paper_id: str = "p1") -> dict:
    return {
        "schema_version": "13.0",
        "paper_id": paper_id,
        "source": {"format": "pdf"},
        "metadata": {"title": "T", "doi": None},
        "text": [],
        "section": [],
        "author": [],
        "affiliation": [],
        "funding": [],
        "bib": [],
        "bib_author": [],
        "table": [],
        "figure": [],
        "stat": [],
        "url": [],
        "footnote": [],
        "equation": [],
        "xref": [],
        "supplement": [],
        "subject": [],
        "contributor": [],
        "review": [],
        "review_text": [],
        "metadata_match": [],
        "affiliation_match": [],
        "funding_match": [],
        "bib_match": [],
        "extraction": {},
    }


def test_batcher_close_cleans_up_queue_when_caller_cancelled():
    """Cancelling GpuBatcher.close() must still detach the dead collector so later submit() works."""

    async def _run():
        started = asyncio.Event()
        release = asyncio.Event()

        def worker(batch: list[int]) -> list[int]:
            return [x * 2 for x in batch]

        batcher: GpuBatcher[int, int] = GpuBatcher(
            worker, max_batch_size=4, batch_timeout=0.05, name="r3-test"
        )

        # Start a collector task that stays blocked on cancel until released.
        async def stubborn_collector() -> None:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                raise

        batcher._queue = asyncio.Queue()
        batcher._collector = asyncio.create_task(stubborn_collector())
        await started.wait()

        close_task = asyncio.create_task(batcher.close())
        await asyncio.sleep(0.01)
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task

        assert batcher._collector is None
        assert batcher._queue is None
        assert await batcher.submit(21) == 42
        await batcher.close()

    asyncio.run(_run())


def test_tables_cli_discovery_ignores_batch_logs_when_finding_tables(tmp_path: Path):
    """outcomes.jsonl and runs.jsonl at batch root must not hide tables/ during discovery."""
    tables_dir = tmp_path / "tables"
    write_tables([_minimal_export("p1")], tables_dir, validate=False)
    (tmp_path / "outcomes.jsonl").write_text('{"status":"ok"}\n', encoding="utf-8")
    (tmp_path / "runs.jsonl").write_text('{"run_id":"r1"}\n', encoding="utf-8")

    files, missing = export_files([str(tmp_path)], allow_tables_dir=True)
    assert missing == []
    assert files == [tables_dir]


def test_commit_shard_raises_published_file_sync_error_after_paper_rename(tmp_path: Path):
    """An EIO syncing paper/ after os.replace must raise PublishedFileSyncError, not plain OSError."""
    writer = StreamingTablesWriter(tmp_path, papers_per_shard=10, validate=False)
    writer.add(_minimal_export("p1"))

    real_fsync_dir = __import__(
        "bibr.local.artifacts", fromlist=["_fsync_directory"]
    )._fsync_directory

    def fail_on_paper(directory: Path) -> None:
        if directory.name == "paper":
            raise OSError(errno.EIO, "simulated disk sync error")
        real_fsync_dir(directory)

    with patch("bibr.local.artifacts._fsync_directory", side_effect=fail_on_paper):
        with pytest.raises(PublishedFileSyncError):
            writer.commit_shard()
    # Published paper shard remains visible for resume verification (1-based shard index).
    assert (tmp_path / "paper" / "part-00001.parquet").is_file()


def test_consolidate_ignores_prior_filled_bib_type_for_year_conflict_guard():
    """A previously consolidated bib_type='book' must not bypass the >2-year conflict guard."""
    bib = {
        "title": "Empirical Study of Cognition",
        "authors": "Smith J",
        "year": 2010,
        "bib_type": "book",
    }
    match = {
        "title": "Empirical Study of Cognition",
        "authors": "Smith J",
        "year": 2022,
        "bib_type": "journal-article",
    }
    # When bib_type was originally printed as "book", edition exception allows the match.
    assert _doi_match_corroborates(bib, match, consolidated_fields=()) is True
    # When bib_type came from a prior consolidation fill, the year conflict must reject it.
    assert _doi_match_corroborates(bib, match, consolidated_fields=("bib_type",)) is False


def test_jats_cals_implicit_colspec_advances_after_explicit_colnum():
    """An implicit <colspec> after <colspec colnum='3'/> must resolve to column 4, not column 2."""
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
  <body>
    <sec><title>Results</title>
      <table-wrap id="t1"><label>Table 1</label>
        <table>
          <tgroup cols="4">
            <colspec colnum="3" colname="c3"/>
            <colspec colname="c4"/>
            <tbody>
              <row>
                <entry colname="c3">Third</entry>
                <entry colname="c4">Fourth</entry>
              </row>
            </tbody>
          </tgroup>
        </table>
      </table-wrap>
    </sec>
  </body>
</article>"""
    parsed = JatsParser(xml).parse()
    assert parsed.tables
    df = parsed.tables[0].df
    assert df is not None
    # Single-row CALS table exposes columns in df.columns / values.
    vals = list(df.iloc[0]) if len(df) > 0 else list(df.columns)
    assert len(vals) == 4
    assert vals[2] == "Third"
    assert vals[3] == "Fourth"


def test_expand_row_cals_start_col_never_exceeds_max_width():
    """Draining an open rowspan ahead of CALS start_col must never push the row past max_width."""
    from bibr.structure.html_table import TableSpans

    spans = TableSpans(max_width=5)
    # Place a rowspan at column 3 (0-based).
    row1 = spans.expand_row([("a", 1, 1, 0), ("R", 2, 1, 3)], lambda c: c)
    assert row1 == ["a", "", "", "R"]
    # Row 2 has 3 cells with cell 0 asking for start_col=4 and 1 pending rowspan at col 3:
    # total cells + pending = 4 <= max_width=5, so row must fit within max_width=5.
    row2 = spans.expand_row([("x", 1, 1, 4), ("y", 1, 1, None), ("z", 1, 1, None)], lambda c: c)
    assert row2 is not None
    assert len(row2) <= 5


def test_docx_table_caption_below_queues_footnotes_after_cell_footnotes():
    """When a table caption sits below the table, cell footnotes must be queued before caption footnotes."""
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    doc_rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>
</Relationships>"""
    document_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Results</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Value</w:t><w:footnoteReference w:id="1"/></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Score</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>42</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:t>Table 1. Summary below table.</w:t><w:footnoteReference w:id="2"/></w:r></w:p>
  </w:body>
</w:document>"""
    footnotes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:footnote w:id="1"><w:p><w:r><w:t>Cell note first.</w:t></w:r></w:p></w:footnote>
  <w:footnote w:id="2"><w:p><w:r><w:t>Caption note second.</w:t></w:r></w:p></w:footnote>
</w:footnotes>"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/footnotes.xml", footnotes_xml)

    parser = DocxParser(buf.getvalue())
    parser.parse()
    fn_texts = [text for text, _kind, _styled in parser._pending_footnotes]
    assert fn_texts == ["Cell note first.", "Caption note second."]


def test_remote_await_or_stop_cancels_coro_task_on_caller_cancellation():
    """Caller cancellation of _await_or_stop must cancel and await the underlying probe task."""

    async def _run():
        probe_cancelled = False
        probe_started = asyncio.Event()

        async def slow_probe() -> dict[str, str]:
            nonlocal probe_cancelled
            probe_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                probe_cancelled = True
                raise
            return {"status": "ok"}

        ex = RemoteExecutor(
            RemoteOptions(serve_url="http://127.0.0.1:8000", allow_insecure_http=True)
        )
        stop = asyncio.Event()
        outer = asyncio.create_task(ex._await_or_stop(slow_probe(), stop))
        await probe_started.wait()
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        assert probe_cancelled is True

    asyncio.run(_run())

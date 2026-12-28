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


def test_remote_await_or_stop_cleans_stop_task_when_probe_raises_on_cancel():
    """If probe raises a non-CancelledError on cancellation, stop_task must still be cancelled and caller CancelledError preserved."""

    async def _run():
        probe_started = asyncio.Event()

        async def raising_probe() -> dict[str, str]:
            probe_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup boom") from None
            return {}

        ex = RemoteExecutor(
            RemoteOptions(serve_url="http://127.0.0.1:8000", allow_insecure_http=True)
        )
        stop = asyncio.Event()
        outer = asyncio.create_task(ex._await_or_stop(raising_probe(), stop))
        await probe_started.wait()
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        assert len(stop._waiters) == 0

    asyncio.run(_run())


def test_r3b_scientific_notation_and_style_edge_cases(monkeypatch, tmp_path: Path):
    """Verify all Astra R3b & Opus R3b edge cases: implicit product, citation boundary, atomicity, SUP scope, spans, corpus logs."""
    import pypdfium2

    from bibr.export.corpus import iter_latest_jsonl_zst
    from bibr.export.spans import equation_pattern
    from bibr.extract.equation_extractor import EquationExtractor
    from bibr.input.consolidate_text import fix_ocr_artifacts
    from bibr.ocr.char_styles import SUP, styled_text_in_box
    from bibr.ocr.native_text import _build_page_char_records, _reconstruct_text_from_records
    from bibr.paper_contents import PaperSentence
    from tests.test_native_text import _BoxTextPage

    ext = EquationExtractor()

    def mk(s: str) -> list[PaperSentence]:
        return [PaperSentence(text_id=1, text=s, section_id=1, paragraph_id=1, from_ocr=False)]

    # 1. _IMPLICIT_PRODUCT accepts Unicode superscript negative powers.
    eqs = ext.extract_from_sentences(
        mk("Effect held (p = 4.7 10\u207b\u2075)."), [], repair_glitches=True
    )
    assert any(e.lhs == "p" and e.rhs == "4.7 10\u207b\u2075" for e in eqs)

    # 2. _CUT_POWER_RE rejects "10−n"/"10-n"/"10–n" while keeping "10-minute"/"10-m sprints"/"10-s trials".
    for cut_phrase in (
        "The rate was p = 4.7 \u00d7 10\u2212n here.",
        "The rate was p = 4.7 \u00d7 10-n here.",
        "Effect held (p = 4.7 x 10-n).",
        "Effect held (p = 4.7 \u00d7 10\u2013n).",
    ):
        assert ext.extract_from_sentences(mk(cut_phrase), [], repair_glitches=True) == [], (
            cut_phrase
        )
    for phrase in (
        "Participants ran n = 20 x 10-minute trials.",
        "Participants ran n = 20 x 10-m sprints.",
        "Participants ran n = 20 \u00d7 10-m sprints.",
        "Participants ran n = 20 x 10-s trials.",
    ):
        eqs_unit = ext.extract_from_sentences(mk(phrase), [], repair_glitches=True)
        assert any(e.lhs == "n" and e.rhs == "20" for e in eqs_unit), phrase

    # 3. consolidate_text mixed-exponent soft-hyphen fallback keeps "p = 6×10-²0".
    assert fix_ocr_artifacts("p = 6\u00d7\u00ad10-\u00b20") == "p = 6\u00d710-\u00b20"

    # 4. spans.py rejects superscript digit continuation after Unicode superscript rhs ("6×10⁻¹" in "6×10⁻¹²").
    pat = equation_pattern("p", None, "=", "6\u00d710\u207b\u00b9")
    assert pat is not None
    txt = "p = 6\u00d710\u207b\u00b9\u00b2 and p = 6\u00d710\u207b\u00b9"
    m = pat.search(txt)
    assert m is not None and m.start() == txt.index("and ") + 4

    # 5a. Trailing citation superscript "10−5 ¹,²" with generated space keeps boundary ("10⁻⁵ ¹,²").
    cite_chars = [
        ("1", (100.0, 290.8, 105.0, 297.2), (100.0, 289.2, 105.0, 298.2)),
        ("0", (105.5, 290.8, 110.5, 297.2), (105.5, 289.2, 110.5, 298.2)),
        ("\u2212", (111.0, 295.5, 114.5, 296.5), (111.0, 293.9, 114.5, 299.5)),
        ("5", (115.0, 294.5, 118.0, 299.0), (114.8, 293.5, 118.2, 299.8)),
        (" ", (118.2, 293.9, 119.5, 299.5), (118.2, 293.9, 119.5, 299.5)),
        ("\u00b9", (119.8, 294.5, 122.5, 299.0), (119.6, 289.2, 122.7, 299.8)),
        (",", (122.8, 294.5, 124.2, 296.0), (122.7, 293.5, 124.4, 299.8)),
        ("\u00b2", (124.5, 294.5, 127.2, 299.0), (124.4, 289.2, 127.4, 299.8)),
    ]
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetUnicode", lambda _r, i: ord(cite_chars[i][0]))
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _r, i: 1 if i == 4 else 0)
    recs = _build_page_char_records(_BoxTextPage(cite_chars))
    assert (
        _reconstruct_text_from_records(recs, 95.0, 285.0, 135.0, 305.0)
        == "10\u207b\u2075 \u00b9,\u00b2"
    )

    # 5b. Unspaced trailing citation "10−5¹,²" stays ASCII "10−5¹,²" so exponent never fuses to -51.
    unspaced_cite = [c for i, c in enumerate(cite_chars) if i != 4]
    monkeypatch.setattr(
        pypdfium2.raw, "FPDFText_GetUnicode", lambda _r, i: ord(unspaced_cite[i][0])
    )
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _r, _i: 0)
    unspaced_recs = _build_page_char_records(_BoxTextPage(unspaced_cite))
    unspaced_txt = _reconstruct_text_from_records(unspaced_recs, 95.0, 285.0, 135.0, 305.0)
    assert unspaced_txt == "10\u22125\u00b9,\u00b2"
    eqs_unspaced = ext.extract_from_sentences(
        mk(f"Effect held (p = 3 \u00d7 {unspaced_txt})."), [], repair_glitches=True
    )
    assert any(e.lhs == "p" and e.rhs == "3 \u00d7 10\u22125" for e in eqs_unspaced)

    # 5c. Generated space between raised ASCII digits ("10−5 0") stays joined as "10⁻⁵⁰".
    spaced_dig = [
        ("1", (100.0, 290.8, 105.0, 297.2), (100.0, 289.2, 105.0, 298.2)),
        ("0", (105.5, 290.8, 110.5, 297.2), (105.5, 289.2, 110.5, 298.2)),
        ("\u2212", (111.0, 295.5, 114.5, 296.5), (111.0, 293.9, 114.5, 299.5)),
        ("5", (115.0, 294.5, 118.0, 299.0), (114.8, 293.5, 118.2, 299.8)),
        (" ", (118.2, 293.9, 119.2, 299.5), (118.2, 293.9, 119.2, 299.5)),
        ("0", (119.3, 294.5, 122.3, 299.0), (119.2, 293.5, 122.5, 299.8)),
    ]
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetUnicode", lambda _r, i: ord(spaced_dig[i][0]))
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _r, i: 1 if i == 4 else 0)
    sd_recs = _build_page_char_records(_BoxTextPage(spaced_dig))
    assert (
        _reconstruct_text_from_records(sd_recs, 95.0, 285.0, 135.0, 305.0) == "10\u207b\u2075\u2070"
    )

    # 5d. Implicit product across a generated space ("4.7 10-5") still rewrites to "4.7 10⁻⁵".
    imp_chars = [
        ("4", (78.0, 290.8, 82.5, 297.2), (78.0, 289.2, 82.5, 298.2)),
        (".", (83.0, 290.8, 85.0, 292.0), (83.0, 289.2, 85.0, 298.2)),
        ("7", (85.5, 290.8, 90.0, 297.2), (85.5, 289.2, 90.0, 298.2)),
        (" ", (90.0, 289.2, 99.5, 298.2), (90.0, 289.2, 99.5, 298.2)),
        ("1", (100.0, 290.8, 105.0, 297.2), (100.0, 289.2, 105.0, 298.2)),
        ("0", (105.5, 290.8, 110.5, 297.2), (105.5, 289.2, 110.5, 298.2)),
        ("-", (111.0, 295.5, 114.5, 296.5), (111.0, 293.9, 114.5, 299.5)),
        ("5", (115.0, 294.5, 118.0, 299.0), (114.8, 293.5, 118.2, 299.8)),
    ]
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetUnicode", lambda _r, i: ord(imp_chars[i][0]))
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _r, i: 1 if i == 3 else 0)
    imp_recs = _build_page_char_records(_BoxTextPage(imp_chars))
    imp_txt = _reconstruct_text_from_records(imp_recs, 70.0, 285.0, 125.0, 305.0)
    assert imp_txt == "4.7 10\u207b\u2075"
    eqs_imp = ext.extract_from_sentences(
        mk(f"Effect held (p = {imp_txt})."), [], repair_glitches=True
    )
    assert any(e.lhs == "p" and e.rhs == "4.7 10\u207b\u2075" for e in eqs_imp)

    # 6. Atomic multi-digit rewrite: missing loose box on trailing digit leaves "10−20" intact (not "10⁻²0").
    torn_chars = [
        ("1", (100.0, 290.8, 105.0, 297.2), (100.0, 289.2, 105.0, 298.2)),
        ("0", (105.5, 290.8, 110.5, 297.2), (105.5, 289.2, 110.5, 298.2)),
        ("\u2212", (111.0, 295.5, 114.5, 296.5), (111.0, 293.9, 114.5, 299.5)),
        ("2", (115.0, 294.5, 118.0, 299.0), (114.8, 293.5, 118.2, 299.8)),
        ("0", (118.4, 294.5, 121.4, 299.0), None),
    ]
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetUnicode", lambda _r, i: ord(torn_chars[i][0]))
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_IsGenerated", lambda _r, _i: 0)
    torn_recs = _build_page_char_records(_BoxTextPage(torn_chars))
    assert _reconstruct_text_from_records(torn_recs, 95.0, 285.0, 135.0, 305.0) == "10\u221220"

    # 7. char_styles.py strips SUP only on complete 10[⁺⁻]digits; keeps <sup> on "Ann Lee¹", "10⁺", "10⁻n".
    byline_recs = [("A", 1.0, 1.0, False), ("n", 2.0, 1.0, False), ("\u00b9", 3.0, 1.5, False)]
    byline_styles = {(3.0, 1.5): SUP}
    assert (
        styled_text_in_box(byline_recs, byline_styles, 0.0, 0.0, 10.0, 5.0) == "An<sup>\u00b9</sup>"
    )
    bare_plus = [("1", 1.0, 1.0, False), ("0", 2.0, 1.0, False), ("\u207a", 3.0, 1.5, False)]
    assert (
        styled_text_in_box(bare_plus, {(3.0, 1.5): SUP}, 0.0, 0.0, 10.0, 5.0)
        == "10<sup>\u207a</sup>"
    )
    var_exp = [
        ("1", 1.0, 1.0, False),
        ("0", 2.0, 1.0, False),
        ("\u207b", 3.0, 1.5, False),
        ("n", 4.0, 1.5, False),
    ]
    assert (
        styled_text_in_box(var_exp, {(3.0, 1.5): SUP, (4.0, 1.5): SUP}, 0.0, 0.0, 10.0, 5.0)
        == "10<sup>\u207bn</sup>"
    )
    ten_recs = [
        ("1", 1.0, 1.0, False),
        ("0", 2.0, 1.0, False),
        ("\u207b", 3.0, 1.5, False),
        ("\u2076", 4.0, 1.5, False),
    ]
    ten_styles = {(3.0, 1.5): SUP, (4.0, 1.5): SUP}
    assert styled_text_in_box(ten_recs, ten_styles, 0.0, 0.0, 10.0, 5.0) is None

    # 8. iter_latest_jsonl_zst(dir) skips batch log files outcomes.jsonl / runs.jsonl.
    (tmp_path / "part-00001.jsonl").write_text('{"paper_id":"p1","v":1}\n', encoding="utf-8")
    (tmp_path / "outcomes.jsonl").write_text('{"paper_id":"p1","status":"ok"}\n', encoding="utf-8")
    rows = list(iter_latest_jsonl_zst(tmp_path))
    assert len(rows) == 1 and rows[0][1]["v"] == 1

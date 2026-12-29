"""Regression tests for pre-release extraction, provider, serve, and CLI fixes."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bibr.config import GlobalSettings

# ── Step 5A: Text repair, citations, references, harvesters, integrity ──


def test_repair_study_marker_preserves_experiments_heading():
    from bibr.structure.text_repair import _repair_study_marker_spacing

    assert _repair_study_marker_spacing("Experiments") == "Experiments"
    assert _repair_study_marker_spacing("Experiments and Results") == "Experiments and Results"
    assert _repair_study_marker_spacing("Expt. 1") == "Expt. 1"
    assert _repair_study_marker_spacing("Experiment1") == "Experiment 1"
    assert _repair_study_marker_spacing("Study2a") == "Study 2a"


def test_citation_matcher_supports_non_ascii_surnames_and_pre_1900_narrative():
    from bibr.structure.citation_matcher import _find_candidates

    c1 = _find_candidates("Earlier findings (Öztürk et al., 2020) support this.", text_id=1)
    assert any("Öztürk" in c.raw and c.year == 2020 for c in c1)

    c2 = _find_candidates("As Álvarez (2019) demonstrated, effects vary.", text_id=2)
    assert any("Álvarez" in c.raw and c.year == 2019 for c in c2)

    c3 = _find_candidates("Natural selection was proposed by Darwin (1859).", text_id=3)
    assert any("Darwin" in c.raw and c.year == 1859 for c in c3)


@pytest.mark.parametrize(
    ("container", "raw", "expected"),
    [
        (
            "Proceedings of NeurIPS",
            "Doe (2022). Paper. Proceedings of NeurIPS.",
            "conference_paper",
        ),
        ("arXiv", "Doe (2023). Paper. arXiv:2301.00001.", "preprint"),
        ("Stanford University", "Doe (2020). Title. PhD thesis, Stanford University.", "thesis"),
        ("RAND Corporation", "Doe (2021). Title. Technical Report TR-12.", "report"),
        (
            "Handbook of Psychology",
            "Doe (2019). Title. In: Handbook of Psychology.",
            "book_chapter",
        ),
        ("Nature", "Doe (2022). Title. Nature 600: 1-5.", "journal_article"),
    ],
)
def test_infer_bibtype_prioritizes_specific_types_over_journal(container, raw, expected):
    from bibr.extract.ref_extractor import _infer_bibtype

    assert _infer_bibtype(container, None, raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("doi: 10.1234/foo", "10.1234/foo"),
        ("urn:doi:10.1234/bar", "10.1234/bar"),
        ("https://www.doi.org/10.1234/baz", "10.1234/baz"),
        ("10.1234/a\u2010b\u2011c", "10.1234/a-b-c"),
        ("10.1000/foo(bar)", "10.1000/foo(bar)"),
        ("10.1000/foo(bar))", "10.1000/foo(bar)"),
        ("10.1000/foo).", "10.1000/foo"),
    ],
)
def test_normalize_doi_edge_cases(raw, expected):
    from bibr.utils.text import normalize_doi

    assert normalize_doi(raw) == expected


def test_email_harvester_does_not_mangle_french_prose_after_tld_or_midline_pg():
    from bibr.extract.author_email_harvester import (
        _CORRESPONDING_MARKER_RE,
        _repair_wrapped_emails,
    )

    repaired = _repair_wrapped_emails("Contact foo@uni.fr. il est possible de contacter.")
    assert "foo@uni.fr..il" not in repaired
    assert "foo@uni.fr" in repaired

    assert _CORRESPONDING_MARKER_RE.search("Samples contained 10 pg IFN-gamma per mL.") is None
    assert _CORRESPONDING_MARKER_RE.search("pg Jane Doe") is not None


def test_research_integrity_disambiguates_shared_surnames_and_diacritics():
    from bibr.extract.research_integrity import _match_author
    from bibr.paper import PaperAuthor

    authors = [
        PaperAuthor(author_id=1, given="Alice", family="Smith", affiliation=""),
        PaperAuthor(author_id=2, given="Bob", family="Smith", affiliation=""),
        PaperAuthor(author_id=3, given="Hans", family="Müller", affiliation=""),
        PaperAuthor(author_id=4, given="Özgür", family="Yılmaz", affiliation=""),
    ]
    assert _match_author("Alice Smith", authors).author_id == 1
    assert _match_author("B. Smith", authors).author_id == 2
    assert _match_author("Hans Muller", authors).author_id == 3
    assert _match_author("Ö.Y.", authors).author_id == 4


# ── Step 5B-1: Native JATS, HTML, DOCX parsers ──


def test_jats_native_colspan_rowspan_graphical_abstract_and_corresp():
    from bibr.input.jats_native import JatsParser

    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <article>
      <front>
        <article-meta>
          <article-id pub-id-type="DOI">10.1234/jats.test</article-id>
          <title-group><article-title>A JATS Study</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author" corresp="yes">
              <contrib-id contrib-id-type="ORCID">0000-0002-1825-0097</contrib-id>
              <string-name><given-names>Jane</given-names> <surname>Doe</surname></string-name>
              <xref ref-type="corresp" rid="cor1">*</xref>
            </contrib>
          </contrib-group>
          <author-notes>
            <corresp id="cor1">Correspondence: <email>jane.doe@example.org</email></corresp>
          </author-notes>
          <abstract abstract-type="graphical"><p>Graphical summary caption.</p></abstract>
          <abstract><p>Real textual abstract for the study.</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec>
          <title>Results</title>
          <table-wrap id="t1">
            <label>Table 1</label>
            <caption><p>Span test</p></caption>
            <table>
              <tr><th colspan="2" rowspan="2">Header</th><th>Col3</th></tr>
              <tr><th>Sub3</th></tr>
              <tr><td>A</td><td>B</td><td>C</td></tr>
            </table>
          </table-wrap>
        </sec>
      </body>
    </article>
    """
    parser = JatsParser(xml)
    contents = parser.parse()
    meta = contents.preparsed_metadata
    assert meta is not None
    assert meta.doi == "10.1234/jats.test"
    assert meta.abstract == "Real textual abstract for the study."
    assert len(meta.authors) == 1
    assert (meta.authors[0].given, meta.authors[0].family) == ("Jane", "Doe")
    assert meta.authors[0].orcid == "https://orcid.org/0000-0002-1825-0097"
    assert meta.authors[0].email == "jane.doe@example.org"
    assert len(contents.tables) == 1
    df = contents.tables[0].df
    assert list(df.columns) == ["Header", "Header", "Col3"]
    assert list(df.iloc[0]) == ["Header", "Header", "Sub3"]
    assert list(df.iloc[1]) == ["A", "B", "C"]


def test_html_native_dedups_meta_validates_doi_and_filters_fragment_urls():
    from bibr.input.html_native import HtmlParser

    html = b"""<!DOCTYPE html>
    <html>
      <head>
        <title>HTML Paper</title>
        <meta name="citation_author" content="Ada Lovelace">
        <meta name="dc.creator" content="Ada Lovelace">
        <meta name="citation_keywords" content="computing, algorithms">
        <meta name="keywords" content="computing, algorithms">
        <meta name="dc.identifier" content="ISBN 978-0-12-345678-9">
      </head>
      <body>
        <article>
          <h1>HTML Paper</h1>
          <p>Jump to <a href="#sec2">section 2</a> or visit
             <a href="https://example.org/data">the archive</a> and
             <a href="mailto:ada@example.org">email</a>.</p>
        </article>
      </body>
    </html>
    """
    parser = HtmlParser(html)
    contents = parser.parse()
    parser.apply_segmentation(contents, [[t[0]] for t in parser._deferred_texts])
    meta = contents.preparsed_metadata
    assert meta is not None
    assert len(meta.authors) == 1
    assert meta.keywords == ["computing", "algorithms"]
    assert not meta.doi
    urls = [link.url for link in contents.links]
    assert urls == ["https://example.org/data"]


def test_docx_native_preserves_nobreak_hyphen_and_filters_mailto_links():
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    from bibr.input.docx_native import DocxParser

    doc = Document()
    doc.add_heading("Introduction", level=1)
    p = doc.add_paragraph()
    r = p.add_run("meta")
    r._r.append(OxmlElement("w:noBreakHyphen"))
    t = OxmlElement("w:t")
    t.text = "analysis"
    r._r.append(t)

    # Add a mailto hyperlink and an https hyperlink
    for href, label in (("mailto:a@b.org", "email"), ("https://example.org/code", "code")):
        rel_id = doc.part.relate_to(
            href,
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
            is_external=True,
        )
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("r:id"), rel_id)
        hr = OxmlElement("w:r")
        ht = OxmlElement("w:t")
        ht.text = f" {label}"
        hr.append(ht)
        hl.append(hr)
        p._p.append(hl)

    buf = io.BytesIO()
    doc.save(buf)
    parser = DocxParser(buf.getvalue())
    contents = parser.parse()
    parser.apply_segmentation(contents, [[t[0]] for t in parser._deferred_texts])
    joined = " ".join(s.text for s in contents.sentences)
    assert "meta-analysis" in joined
    assert [link.url for link in contents.links] == ["https://example.org/code"]


# ── Step 5B-2: Providers, LLM client, validation, caption_matcher, verify ──


@pytest.mark.parametrize("model", ["gpt-5-nano", "gpt-5-mini", "gpt-5", "o1", "o3-mini", "o4-mini"])
def test_openai_provider_omits_temperature_for_reasoning_models(model):
    from bibr.clients import providers

    settings = GlobalSettings(llm={"provider": "openai", "model": model})
    kwargs = providers.get("openai", settings=settings).call_kwargs(None)
    assert "temperature" not in kwargs


def test_openai_provider_maps_minimal_to_none_for_gpt_6_luna():
    from bibr.clients import providers

    settings = GlobalSettings(llm={"provider": "openai", "model": "gpt-6-luna"})
    kwargs = providers.get("openai", settings=settings).call_kwargs(None)
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["temperature"] == 0.0

    reasoning_kwargs = providers.get("openai", settings=settings).call_kwargs("low")
    assert reasoning_kwargs["reasoning_effort"] == "low"
    assert "temperature" not in reasoning_kwargs


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-5-chat-latest"])
def test_openai_provider_keeps_temperature_for_sampling_models(model):
    from bibr.clients import providers

    settings = GlobalSettings(llm={"provider": "openai", "model": model})
    kwargs = providers.get("openai", settings=settings).call_kwargs(None)
    assert kwargs["temperature"] == 0.0


def test_openai_provider_keeps_temperature_for_custom_base_url():
    from bibr.clients import providers

    settings = GlobalSettings(
        llm={"provider": "openai", "model": "gpt-5-nano", "base_url": "http://localhost:8000/v1"}
    )
    kwargs = providers.get("openai", settings=settings).call_kwargs(None)
    assert kwargs["temperature"] == 0.0


def test_google_provider_clamps_pro_thinking_budgets():
    from bibr.clients.providers.google import _resolve_thinking_budget

    assert _resolve_thinking_budget("gemini-2.5-pro", 0) == 128
    assert _resolve_thinking_budget("gemini-2.5-pro", 64) == 128
    assert _resolve_thinking_budget("gemini-2.5-pro-001", 0) == 128
    assert _resolve_thinking_budget("gemini-3-pro-preview", 0) == 1
    assert _resolve_thinking_budget("gemini-3.1-pro-preview", 0) == 1


def test_anthropic_batch_unpacks_nested_error_and_uses_llm_api_key():
    from bibr.clients.batch import AnthropicBatchAdapter, BatchError, BatchRequest

    nested_err = SimpleNamespace(
        type="error",
        error=SimpleNamespace(type="rate_limit_error", message="too many requests"),
    )
    rows = [
        SimpleNamespace(
            custom_id="p1",
            result=SimpleNamespace(type="errored", error=nested_err),
        )
    ]
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(batches=SimpleNamespace(results=lambda _bid: iter(rows)))
    )
    adapter = AnthropicBatchAdapter(client=fake_client)
    reqs = [BatchRequest.from_spec("p1", "paper_type_label", title="T", abstract="A")]
    out = adapter.retrieve("b1", reqs)
    assert isinstance(out["p1"], BatchError)
    assert out["p1"].error_type == "rate_limit_error"
    assert out["p1"].message == "too many requests"


@pytest.mark.asyncio
async def test_llm_client_does_not_retry_non_retryable_llm_errors():
    from bibr.clients.llm import LLMClient
    from bibr.exceptions import LlmInvalidOutputError, LlmRejectedError, LlmTruncatedError
    from bibr.schemas import TitleKeywordsLLM

    for exc_cls in (LlmRejectedError, LlmInvalidOutputError, LlmTruncatedError):
        calls = 0

        class _Backend:
            def __init__(self, error_cls):
                self._error_cls = error_cls

            async def create(self, **_kwargs):
                nonlocal calls
                calls += 1
                raise self._error_cls("boom", cause="test")

        client = LLMClient(
            settings=GlobalSettings(llm={"track_usage": False}),
            backend=_Backend(exc_cls),
        )
        client._acquire_rate_limit = AsyncMock()
        with pytest.raises(exc_cls):
            await client._invoke_structured(
                TitleKeywordsLLM, [{"role": "user", "content": "x"}], "sys"
            )
        assert calls == 1


@pytest.mark.asyncio
async def test_extract_equations_drops_out_of_range_and_empty_items():
    from bibr.clients.llm import LLMClient

    fake_result = SimpleNamespace(
        equations=[
            SimpleNamespace(sentence_index=0, lhs="t", df="28", comp="=", rhs="3.42"),
            SimpleNamespace(sentence_index=99, lhs="p", df="", comp="<", rhs=".01"),
            SimpleNamespace(sentence_index=0, lhs="", df="", comp="=", rhs="5"),
            SimpleNamespace(sentence_index=0, lhs="F", df="", comp="=", rhs="  "),
        ]
    )
    client = LLMClient(settings=GlobalSettings(llm={"track_usage": False}))
    client._invoke_structured = AsyncMock(return_value=fake_result)

    eqs = await client.extract_equations([(42, "t(28) = 3.42")], file_hash="h")
    assert len(eqs) == 1
    assert (eqs[0].text_id, eqs[0].lhs, eqs[0].rhs) == (42, "t", "3.42")


def test_appendix_nesting_does_not_false_fire_on_roman_i_or_article_a():
    from bibr.export.validation import validate_export

    payload = {
        "schema_version": "12.7",
        "metadata": {"title": "A Study", "language": "en"},
        "section": [
            {
                "section_id": 1,
                "header": "I. Introduction",
                "section_type": "introduction",
                "parent_section_id": None,
            },
            {
                "section_id": 2,
                "header": "A Brief History",
                "section_type": "background",
                "parent_section_id": 1,
            },
        ],
        "text": [],
        "author": [],
    }
    codes = {issue.code for issue in validate_export(payload)}
    assert "VAL_APPENDIX_NESTING" not in codes


def test_caption_matcher_supports_s_numbers_and_rejects_english_words_as_roman():
    from bibr.structure.caption_matcher import _NUMBERED_CAPTION_RE, _roman_value

    assert _NUMBERED_CAPTION_RE.match("Table S1: Robustness checks") is not None
    assert _NUMBERED_CAPTION_RE.match("Figure IV. Overview") is not None
    assert _NUMBERED_CAPTION_RE.match("Table mid values") is None
    assert _NUMBERED_CAPTION_RE.match("Table did not converge") is None
    assert _roman_value("IV") == 4
    assert _roman_value("mid") is None
    assert _roman_value("did") is None
    assert _roman_value("dim") is None


def test_verify_printed_last_page_rejects_length_mismatched_digit_elision():
    from bibr.enrich.verify import _printed_last_page

    assert _printed_last_page("J. 2020;10:12-8.", "12", "128") is None
    assert _printed_last_page("J. 2020;10:1267-89.", "1267", "1289") == "89"
    assert _printed_last_page("J. 2020;10:S98-104.", "S98", "S104") == "104"


# ── Step 5C: Serve auth, RedisJobStore, setup wizard, remote drain, VRAM ──


def test_keyless_host_rejects_userinfo_and_paths():
    pytest.importorskip("fastapi")
    from bibr.serve.auth import _keyless_host

    assert _keyless_host("localhost:8000") is True
    assert _keyless_host("127.0.0.1:8000") is True
    assert _keyless_host("[::1]:8000") is True
    assert _keyless_host("evil.com@localhost") is False
    assert _keyless_host("localhost/evil") is False
    assert _keyless_host("localhost?x=1") is False
    assert _keyless_host("http://127.0.0.1:8000", origin=True) is True
    assert _keyless_host("http://evil.com@127.0.0.1:8000", origin=True) is False
    assert _keyless_host("http://localhost/path", origin=True) is False


def test_setup_wizard_reload_preserves_model_fields_set():
    import copy

    from bibr.config import Settings
    from bibr.setup_wizard import _reload_settings_in_place

    target = Settings._get() if hasattr(Settings, "_get") else Settings
    saved_vars = copy.deepcopy(vars(target))
    saved_fields_set = set(target.model_fields_set)
    try:
        before_len = len(Settings.model_fields)
        _reload_settings_in_place()
        # Must NOT have marked every field on Settings as explicitly set.
        assert len(Settings.model_fields_set) < before_len
    finally:
        vars(target).clear()
        vars(target).update(saved_vars)
        object.__setattr__(target, "__pydantic_fields_set__", saved_fields_set)


@pytest.mark.asyncio
async def test_remote_executor_drain_keeps_already_completed_outcomes():
    from pathlib import Path

    from bibr.batch.ledger import Outcome
    from bibr.batch.manifest import BatchItem
    from bibr.batch.remote import RemoteExecutor

    ex = RemoteExecutor.__new__(RemoteExecutor)
    ex.options = SimpleNamespace(grace=0.05)

    done_outcome = Outcome("ok", finished_at="2026-12-09T00:00:00Z")

    async def fast_task():
        return done_outcome

    async def slow_task():
        await asyncio.sleep(5)
        return done_outcome

    t_fast = asyncio.create_task(fast_task())
    t_slow = asyncio.create_task(slow_task())
    await asyncio.sleep(0)  # let fast_task finish

    item_fast = BatchItem(paper_id="p1", path=Path("a.pdf"), stem="a")
    item_slow = BatchItem(paper_id="p2", path=Path("b.pdf"), stem="b")
    recorded: dict[str, Outcome] = {}

    await ex._drain(
        {t_fast: item_fast, t_slow: item_slow},
        lambda item, outcome: recorded.__setitem__(item.paper_id, outcome),
    )
    assert recorded["p1"].status == "ok"
    assert recorded["p2"].status == "failed"
    assert recorded["p2"].error_code == "interrupted"


def test_nvidia_vram_gb_respects_cuda_visible_devices(monkeypatch):
    from bibr.local.llm_models import _nvidia_vram_gb
    from bibr.ocr import registry

    monkeypatch.setattr(
        registry,
        "_nvidia_gpu_inventory",
        lambda: (("GPU-aaa", 24.0), ("GPU-bbb", 8.0)),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbb")
    assert _nvidia_vram_gb() == 8.0
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _nvidia_vram_gb() == 8.0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _nvidia_vram_gb() == 24.0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _nvidia_vram_gb() is None


@pytest.mark.asyncio
async def test_redis_job_store_get_reaps_expired_lease():
    pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")
    from tests.serve.test_jobs import _RedisHarness

    harness = _RedisHarness()
    try:
        store = harness.make()
        job = await store.create(filename="stuck.pdf")
        # Simulate replica crash + lease expiration with no new POST /papers/jobs.
        await store._redis.delete(store.lease_key(job.job_id))

        got = await store.get(job.job_id, include_result=False)
        assert got is not None
        assert got.status == "failed"
        assert got.http_status == 503
        assert got.error and got.error.get("error_code") == "job_lost"
    finally:
        await harness.close()


def test_script_style_handles_90_and_180_degree_rotated_glyphs():
    import math

    from bibr.ocr.char_styles import _script_style
    from bibr.utils.inline_markup import SUB, SUP

    # 90° CCW rotated text (reads upwards along +y; superscript is to the left = -x)
    # glyph tuple: (cx, cy, style, size, char_idx, right, alnum)
    glyphs_90 = [
        (100.0, 100.0, 0, 10.0, 0, 105.0, True),  # host "H" at (100, 100)
        (95.0, 106.0, 0, 6.0, 1, 98.0, True),  # sup "2" shifted -x (rise = +5)
        (104.0, 106.0, 0, 6.0, 2, 107.0, True),  # sub "2" shifted +x (rise = -4)
    ]
    origins_90 = {0: (100.0, 100.0), 1: (95.0, 106.0), 2: (104.0, 106.0)}
    assert _script_style(glyphs_90, 1, origins_90.get, lambda _: math.pi / 2) == SUP
    assert _script_style(glyphs_90, 2, origins_90.get, lambda _: math.pi / 2) == SUB

    # 180° inverted text (reads right-to-left along -x; superscript is down = -y)
    glyphs_180 = [
        (100.0, 100.0, 0, 10.0, 0, 105.0, True),
        (93.0, 95.0, 0, 6.0, 1, 96.0, True),  # rise = -(95 - 100) = +5 → SUP
        (93.0, 103.5, 0, 6.0, 2, 96.0, True),  # rise = -(103.5 - 100) = -3.5 → SUB
    ]
    origins_180 = {0: (100.0, 100.0), 1: (93.0, 95.0), 2: (93.0, 103.5)}
    assert _script_style(glyphs_180, 1, origins_180.get, lambda _: math.pi) == SUP
    assert _script_style(glyphs_180, 2, origins_180.get, lambda _: math.pi) == SUB


def test_export_arxiv_id_reads_first_processed_or_pageless_page(tmp_path):
    from bibr.export.json_export import export_paper_to_json
    from bibr.input.file import InputFile, InputFormat
    from bibr.models import PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import PaperContents, PaperSection, PaperSentence

    for page_num in (5, None):
        contents = PaperContents(
            sentences=[
                PaperSentence(
                    text_id=1,
                    text="arXiv:2401.12345v2 [cs.CL] 22 Jan 2024",
                    section_id=1,
                    paragraph_id=1,
                    page_number=page_num,
                )
            ],
            sections=[PaperSection(section_id=1, header="Intro", level=1, parent_section_id=0)],
            tables=[],
            links=[],
            sections_text={1: "arXiv:2401.12345v2 [cs.CL] 22 Jan 2024"},
        )
        f = tmp_path / "p.pdf"
        f.write_bytes(b"%PDF-1.4")
        paper = Paper(
            input_file=InputFile(
                path=f,
                file_hash="b" * 16,
                sha256="b" * 64,
                input_format=InputFormat(
                    file_extension=".pdf", detected_mime_type="application/pdf", file_type="pdf"
                ),
            ),
            contents=contents,
            metadata=PaperMetadata(doi="", title="Test"),
        )
        payload = export_paper_to_json(paper)
        assert payload["metadata"]["arxiv"] == "2401.12345"


def test_defer_arena_shrink_suppresses_intermediate_chunks():
    from bibr.utils.onnx_providers import _ArenaShrinkingSession, defer_arena_shrink

    seen: list[object] = []

    class _FakeSession:
        def run(self, output_names, input_feed, run_options=None):
            seen.append(run_options)
            return ["ok"]

    sentinel_opts = object()
    wrapped = _ArenaShrinkingSession(_FakeSession(), sentinel_opts)
    with defer_arena_shrink(wrapped):
        wrapped.run(["y"], {"x": 1})
    wrapped.run(["y"], {"x": 2})
    assert seen == [None, sentinel_opts]


def test_preparsed_text_layer_table_rows_skip_html_parser(monkeypatch):
    from bibr.ocr.text_layer_tables import build_table_grid
    from bibr.structure import parse_media
    from bibr.structure.pdf_parser import PDFParser

    def _boom(*_a, **_kw):
        raise AssertionError("HTML parser should not be invoked when preparsed_rows is supplied")

    monkeypatch.setattr(parse_media, "html_table_frame", _boom)

    # Minimal 2x2 synthetic grid
    chars = []
    for r, row in enumerate((("Group", "Mean"), ("A", "0.91"))):
        y0, y1 = 100.0 + r * 20.0, 110.0 + r * 20.0
        for c, word in enumerate(row):
            x = 100.0 + c * 200.0
            for ch in word:
                chars.append((ch, x, y0, x + 8.0, y1))
                x += 8.5
    rebuilt = build_table_grid(chars)
    assert rebuilt is not None
    html_str, grid = rebuilt

    parser = PDFParser(
        [
            [
                {
                    "label": "table",
                    "content": html_str,
                    "_text_layer_table_rows": grid,
                    "bbox_2d": [0, 0, 500, 500],
                }
            ]
        ]
    )
    contents = parser.parse()
    assert len(contents.tables) == 1
    assert contents.tables[0].df.columns.tolist() == ["Group", "Mean"]
    assert contents.tables[0].df.values.tolist() == [["A", "0.91"]]
    assert contents.tables[0].tbl_html == html_str


def test_lazy_cli_import_does_not_pull_rich():
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bibr.local.cli; assert not any(m == 'rich' or m.startswith('rich.') for m in sys.modules); assert callable(bibr.local.cli._build_parser)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

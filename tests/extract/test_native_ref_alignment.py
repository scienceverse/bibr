"""JATS source positions survive partial parsing, recovery and dense export."""

from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from bibr.clients.skipped import SkippedLlmClient
from bibr.config import snapshot_settings
from bibr.export.json_export import export_paper_to_json
from bibr.extract.ref_extractor import ReferenceExtractor
from bibr.models import PaperReference
from bibr.pipeline.stages.post_parse import post_parse
from bibr.processing_warnings import WarningCode
from bibr.schemas import PaperReferenceLLM
from bibr.structure.citation_linker import detect_bib_xrefs_with_receipt
from tests.test_jats_native import _parse, _segment

_TITLES = ["Coastal Winds", "Seasonal Rain", "Cloud Cover", "Ocean Currents", "Annual Snow"]


def _article(*, structured=(), body=None):
    rows = []
    for pos, title in enumerate(_TITLES, 1):
        if pos in structured:
            row = f"<element-citation><article-title>{title}</article-title><year>2020</year></element-citation>"
        else:
            row = f"<mixed-citation>Smith, J. (2020). {title}. Press.</mixed-citation>"
        rows.append(f'<ref id="r{pos}">{row}</ref>')
    body = body or " and ".join(f'<xref ref-type="bibr" rid="r{i}">{i}</xref>' for i in range(1, 6))
    xml = f"""<article>
    <front><article-meta><title-group><article-title>Weather</article-title></title-group></article-meta></front>
    <body><sec><title>Results</title><p>See {body}.</p></sec></body>
    <back><ref-list>{"".join(rows)}</ref-list></back></article>"""
    return _segment(_parse(xml.encode()))


def _record(title):
    return {
        "title": title,
        "authors": "Smith, J.",
        "year": 2020,
        "container": "Press",
        "volume": None,
        "first_page": None,
    }


def _ner(monkeypatch, missing):
    parser = MagicMock()

    def predict(entries):
        return [
            {"year": "2020"} if pos in missing else _record(title)
            for entry in entries
            for pos, title in enumerate(_TITLES, 1)
            if title in entry
        ]

    parser.parse_batch.side_effect = predict
    monkeypatch.setattr("bibr.extract.ref_extractor._get_ner_parser", lambda *_: parser)
    return parser


async def _link(contents, refs, **kwargs):
    return await detect_bib_xrefs_with_receipt(
        contents.sentences,
        contents.sections,
        refs,
        existing_bib_xrefs=contents.native_bib_xrefs,
        **kwargs,
    )


@pytest.mark.parametrize("structured", [(), (2, 4)], ids=["plain", "hybrid"])
@pytest.mark.parametrize("missing", [1, 3, 5], ids=["first", "middle", "last"])
@pytest.mark.parametrize("strategy", ["ner", "review", "ref-llm", "llm", "llm-chunked"])
async def test_native_target_is_the_original_work(monkeypatch, strategy, missing, structured):
    contents = _article(structured=structured)
    settings = snapshot_settings()
    settings.REF_NER_LLM_FALLBACK = strategy == "review"
    settings.REF_LLM_MODEL = "test"
    settings.REF_LLM_BASE_URL = "http://localhost:9000"
    _ner(monkeypatch, {missing})
    indexed = [(pos, title) for pos, title in enumerate(_TITLES, 1) if pos not in structured]
    if strategy == "ref-llm":
        output = [None if pos == missing else _record(title) for pos, title in indexed]
        parse = AsyncMock(return_value=output)
    else:
        parse = AsyncMock(side_effect=lambda entries, *_args, **_kw: [None] * len(entries))
    monkeypatch.setattr("bibr.clients.ref_llm.parse_batch", parse)
    llm = MagicMock()
    llm.extract_references = AsyncMock(
        return_value=[
            PaperReferenceLLM(index=i, **_record(title))
            for i, (pos, title) in enumerate(indexed, 1)
            if pos != missing
        ]
    )
    extractor = ReferenceExtractor(
        contents,
        llm_client=llm,
        parse_strategy="ner" if strategy == "review" else strategy,
        settings=settings,
    )
    refs = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    assert [r.bib_id for r in refs] == [1, 2, 3, 4]
    assert any(w.code == WarningCode.REF_PARSE_LOST for w in contents.processing_warnings)
    if strategy in ("llm", "llm-chunked"):
        llm.extract_references.assert_awaited_once()
        llm.extract_references_chunk.assert_not_called()
    if strategy in ("review", "ref-llm"):
        parse.assert_awaited_once()
    links, receipt = await _link(contents, refs)
    actual = [(link.contents, refs[link.xref_id - 1].title) for link in links]
    assert actual == [(str(i), title) for i, title in enumerate(_TITLES, 1) if i != missing]
    assert all(link.tier == "native" for link in links)
    assert [(c.raw, c.bib_ids) for c in receipt.candidates if c.style == "native"] == [
        (link.contents, (link.xref_id,)) for link in links
    ]
    assert [x.xref_id for x in contents.native_bib_xrefs] == [1, 2, 3, 4, 5]


async def test_dense_export_remaps_tagged_and_untagged_citations(monkeypatch):
    contents = _article(
        structured=(3,),
        body='[<xref ref-type="bibr" rid="r2">2</xref>], <xref ref-type="bibr" rid="r3">3</xref>, '
        '[4] and <xref ref-type="bibr" rid="r5">5</xref>',
    )
    _ner(monkeypatch, {1, 2})
    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    paper = await post_parse(
        contents, "weather.xml", "weather", llm_client=SkippedLlmClient(), settings=settings
    )
    payload = export_paper_to_json(paper, include_diagnostics=True)
    by_id = {row["bib_id"]: row["title"] for row in payload["bib"]}
    assert by_id == {1: "Cloud Cover", 2: "Ocean Currents", 3: "Annual Snow"}
    assert {
        row["contents"]: by_id[row["target_id"]]
        for row in payload["xref"]
        if row["xref_type"] == "bib"
    } == {"3": "Cloud Cover", "[4]": "Ocean Currents", "5": "Annual Snow"}
    assert payload["extraction"]["validation"]["errors"] == 0
    assert any(w["code"] == "REF_PARSE_LOST" for w in payload["extraction"]["warnings"])


async def test_untrusted_or_missing_llm_slot_uses_aligned_ner(monkeypatch):
    contents = _article(structured=(2, 4))
    parser = _ner(monkeypatch, {3})
    wrong = PaperReferenceLLM(index=1, **_record("A different work"))
    wrong.mark_index_untrusted()
    llm = MagicMock()
    llm.extract_references = AsyncMock(
        return_value=[wrong, PaperReferenceLLM(index=3, **_record(_TITLES[4]))]
    )
    extractor = ReferenceExtractor(contents, llm_client=llm, parse_strategy="llm")
    refs = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    assert parser.parse_batch.call_args.args[0] == [contents.native_ref_strings[i] for i in (0, 2)]
    links, _ = await _link(contents, refs)
    assert [(link.contents, refs[link.xref_id - 1].title) for link in links] == [
        ("1", "Coastal Winds"),
        ("2", "Seasonal Rain"),
        ("4", "Ocean Currents"),
        ("5", "Annual Snow"),
    ]


async def test_appended_notes_never_acquire_native_targets(monkeypatch):
    contents = _article()
    _ner(monkeypatch, {1, 2, 3, 4, 5})
    extractor = ReferenceExtractor(contents, llm_client=SkippedLlmClient(), parse_strategy="ner")
    listed = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    assert listed == []

    note = PaperReference(bib_id=1, **_record("Only cited in notes"))
    links, _ = await _link(contents, [note], references_from_notes=True)
    assert not links


async def test_tagged_range_recovers_only_the_surviving_interior(monkeypatch):
    contents = _article(
        body='[<xref ref-type="bibr" rid="r2">2</xref>–<xref ref-type="bibr" rid="r5">5</xref>]'
    )
    _ner(monkeypatch, {1, 3})
    extractor = ReferenceExtractor(contents, llm_client=SkippedLlmClient(), parse_strategy="ner")
    refs = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    links, receipt = await _link(contents, refs)
    assert [(link.tier, refs[link.xref_id - 1].title) for link in links] == [
        ("native", "Seasonal Rain"),
        ("native", "Annual Snow"),
        ("numeric", "Ocean Currents"),
    ]
    assert [c.bib_ids for c in receipt.candidates if c.style == "numeric"] == [(2,)]


async def test_duplicate_titles_and_ditto_byline_after_a_gap(monkeypatch):
    contents = _article()
    # Make the second and third entries identical. Only the third parses.
    rows = contents.sentences[-5:]
    rows[1].text = rows[2].text
    contents.native_ref_strings[1] = contents.native_ref_strings[2]
    parser = MagicMock()
    parser.parse_batch.return_value = [
        _record(_TITLES[0]),
        {"year": "2020"},
        {**_record(_TITLES[2]), "authors": "———"},
        _record(_TITLES[3]),
        _record(_TITLES[4]),
    ]
    monkeypatch.setattr("bibr.extract.ref_extractor._get_ner_parser", lambda *_: parser)
    extractor = ReferenceExtractor(contents, llm_client=SkippedLlmClient(), parse_strategy="ner")
    # The locator returned one copy. XML still proves two distinct entries.
    refs = await extractor.extract(
        pd.DataFrame({"text": list(dict.fromkeys(contents.native_ref_strings))})
    )
    assert refs[1].title == "Cloud Cover"
    assert refs[1].text_id == rows[2].text_id
    assert refs[1].authors == "———"
    links, _ = await _link(contents, refs)
    assert [x.contents for x in links] == ["1", "3", "4", "5"]


@pytest.mark.parametrize("structured", [(), (2, 4)], ids=["plain", "hybrid"])
async def test_empty_llm_reply_keeps_structured_and_recovered_targets(monkeypatch, structured):
    contents = _article(structured=structured)
    _ner(monkeypatch, {1, 5})
    llm = MagicMock()
    llm.extract_references = AsyncMock(return_value=[])
    extractor = ReferenceExtractor(contents, llm_client=llm, parse_strategy="llm")
    refs = await extractor.extract(pd.DataFrame({"text": contents.native_ref_strings}))
    links, _ = await _link(contents, refs)
    assert [(link.contents, refs[link.xref_id - 1].title) for link in links] == [
        ("2", "Seasonal Rain"),
        ("3", "Cloud Cover"),
        ("4", "Ocean Currents"),
    ]


@pytest.mark.parametrize("reply", ["error", "untrusted", "stub"])
async def test_complete_native_llm_and_recovery_failure_blocks_validation(monkeypatch, reply):
    contents = _article()
    llm = MagicMock()
    if reply == "error":
        llm.extract_references = AsyncMock(side_effect=RuntimeError("unavailable"))
    else:
        row = PaperReferenceLLM(index=1, **_record("Unreliable"))
        if reply == "untrusted":
            row.mark_index_untrusted()
        else:
            row.title = row.authors = ""
            contents.native_ref_strings[0] = "2020."
        llm.extract_references = AsyncMock(return_value=[row])
    ner = _ner(monkeypatch, set())
    ner.parse_batch.side_effect = RuntimeError("unavailable")
    settings = snapshot_settings()
    settings.EQUATION_EXTRACTION = False
    paper = await post_parse(
        contents,
        "weather.xml",
        "weather",
        llm_client=llm,
        ref_parse_strategy="llm",
        settings=settings,
    )
    payload = export_paper_to_json(paper, include_diagnostics=True)
    ner.parse_batch.assert_called_once()
    assert payload["bib"] == []
    assert payload["extraction"]["diagnostics"]["references_complete"] is False
    assert any(
        issue["code"] == "VAL_REFERENCES_INCOMPLETE" and issue["blocking"]
        for issue in payload["extraction"]["validation"]["issues"]
    )

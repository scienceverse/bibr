"""ParseSegmentStage hands the front-matter tagger the run's settings, its scans and Word files."""

from __future__ import annotations

import asyncio
import io
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bibr.config import GlobalSettings
from bibr.front_tagger.assemble import TaggedFrontMatter
from bibr.pipeline.context import PipelineContext, RunConfig
from bibr.pipeline.progress import NullProgress
from bibr.pipeline.stages.parse_segment import ParseSegmentStage
from bibr.pipeline.state import FileState
from bibr.run_mode import standard_settings
from tests.front_tagger.helpers import label

ABSTRACT = (
    "We studied handedness in 400 families from three countries over two decades. Left "
    "handedness was more common in sons than in daughters, ran in families, and was rarer "
    "among older participants. Twin pairs agreed more often than siblings. It is heritable."
)


class _Tagger:
    """Tags whichever of its phrases a window prints, and counts the windows."""

    def __init__(self, confidence: float = 1.0):
        self.windows = 0
        self.confidence = confidence

    def tag(self, inp):
        self.windows += 1
        spans = (
            ("TITLE", "Handedness in families"),
            ("GIVEN", "Ana"),
            ("FAMILY", "Ruiz"),
            ("ABSTRACT", ABSTRACT),
        )
        present = [(field, phrase) for field, phrase in spans if phrase in inp.text]
        tags = label(inp, *present) if present else ["O"] * len(inp.words)
        return tags, [self.confidence] * len(tags)


def _page(*rows: tuple[str, str]) -> list[dict]:
    step = 900 // (len(rows) + 1)
    return [
        {
            "index": i,
            "label": kind,
            "content": text,
            "bbox_2d": [100, 50 + i * step, 900, 50 + i * step + int(step * 0.8)],
        }
        for i, (kind, text) in enumerate(rows)
    ]


def _manuscript(abstract_page: int = 0) -> list[list[dict]]:
    pages = [
        _page(("doc_title", "Handedness in families"), ("text", "Ana Ruiz")),
        _page(("text", "Author note and contact details")),
        _page(("text", "Header only")),
    ]
    pages[abstract_page] += _page(("text", "Abstract"), ("abstract", ABSTRACT))
    return pages


def _run(settings: GlobalSettings, rm, *, pages, page_kinds=None):
    fs = FileState(path=Path("x.pdf"))
    fs.ocr_regions = pages
    if page_kinds is not None:
        fs.page_kinds = page_kinds
    contents = MagicMock()
    parser = MagicMock()
    parser.parse.return_value = contents
    parser._deferred_texts = []
    parser.assembler = MagicMock(__len__=lambda self: 0)
    ctx = PipelineContext(
        file_states=[fs],
        progress=NullProgress(),
        resources=rm,
        config=RunConfig(),
        settings=settings,
    )
    with patch("bibr.structure.pdf_parser.PDFParser", return_value=parser):
        asyncio.run(ParseSegmentStage().run(ctx))
    return fs, contents, ctx


def _rm(tagger):
    rm = MagicMock()
    rm.segmenter = MagicMock(segment_batch=MagicMock(return_value=[]))
    rm.ensure_front_role = MagicMock(return_value=None)
    rm.ensure_front_tagger = MagicMock(return_value=tagger)
    return rm


def _standard() -> GlobalSettings:
    return standard_settings(GlobalSettings())


def _primary() -> GlobalSettings:
    return GlobalSettings(ml={"front_tagger_mode": "primary"})


def test_the_tagger_is_given_the_runs_settings():
    rm = _rm(_Tagger())
    settings = _standard()
    fs, contents, _ = _run(settings, rm, pages=_manuscript())
    rm.ensure_front_tagger.assert_called_once_with(settings)
    assert settings.ml.front_tagger_mode == "only"
    assert contents.front_tagger_result.title_keywords.title == "Handedness in families"
    assert fs.error is None


def test_the_tagger_is_loaded_off_the_event_loop():
    loop_thread = threading.get_ident()
    loaded_on: list[int] = []
    tagger = _Tagger()
    rm = _rm(tagger)

    def ensure(settings):
        loaded_on.append(threading.get_ident())
        return tagger

    rm.ensure_front_tagger = MagicMock(side_effect=ensure)
    _, contents, _ = _run(_standard(), rm, pages=_manuscript())
    assert loaded_on and loop_thread not in loaded_on
    assert contents.front_tagger_result.title_keywords.title == "Handedness in families"


def test_an_xl_run_hands_over_its_own_settings_too():
    rm = _rm(_Tagger())
    settings = _primary()
    _, contents, _ = _run(settings, rm, pages=_manuscript())
    rm.ensure_front_tagger.assert_called_once_with(settings)
    assert contents.front_tagger_result.title_keywords.title == "Handedness in families"


def test_an_llm_asked_in_every_doubt_reads_a_scanned_front_page():
    rm = _rm(_Tagger())
    _, contents, _ = _run(_primary(), rm, pages=_manuscript(), page_kinds={0: "scan"})
    rm.ensure_front_tagger.assert_not_called()
    assert not isinstance(contents.front_tagger_result, TaggedFrontMatter)


def test_a_broken_text_layer_stays_with_the_llm_when_there_is_one():
    rm = _rm(_Tagger())
    _run(_primary(), rm, pages=_manuscript(), page_kinds={0: "broken_text_layer"})
    rm.ensure_front_tagger.assert_not_called()


def test_where_the_tagger_goes_first_it_reads_the_title_of_a_scan_and_the_llm_the_authors():
    settings = GlobalSettings(ml={"front_tagger_mode": "first"})
    _, contents, _ = _run(settings, _rm(_Tagger()), pages=_manuscript(), page_kinds={0: "scan"})
    result = contents.front_tagger_result
    assert result.title_keywords.title == "Handedness in families"
    assert result.title_reasons(0.5) == []
    assert result.byline_reasons(0.5) == ["scanned_front_page"]


def test_with_the_tagger_alone_a_scanned_front_page_is_read_and_noted():
    rm = _rm(_Tagger())
    _, contents, _ = _run(_standard(), rm, pages=_manuscript(), page_kinds={0: "scan"})
    result = contents.front_tagger_result
    assert result.title_keywords.title == "Handedness in families"
    assert "scanned_front_page" in result.problems
    # The note rides on the problems, so the extractor reports it with the rest.
    assert "scanned_front_page" in result.rejection_reasons(0.9)


def test_with_the_tagger_alone_a_broken_text_layer_is_noted_the_same_way():
    rm = _rm(_Tagger())
    _, contents, _ = _run(_standard(), rm, pages=_manuscript(), page_kinds={0: "broken_text_layer"})
    assert "scanned_front_page" in contents.front_tagger_result.problems


def test_a_born_digital_front_page_carries_no_scan_note():
    for kinds in (None, {0: "born_digital"}):
        rm = _rm(_Tagger())
        _, contents, _ = _run(_standard(), rm, pages=_manuscript(), page_kinds=kinds)
        assert "scanned_front_page" not in contents.front_tagger_result.problems


def test_an_unloadable_tagger_leaves_no_answer_and_never_fails_the_paper():
    rm = _rm(None)
    fs, contents, _ = _run(_standard(), rm, pages=_manuscript(), page_kinds={0: "scan"})
    assert contents.front_tagger_result is None
    assert fs.error is None


def test_a_tagger_that_raises_never_fails_the_paper():
    rm = _rm(None)
    rm.ensure_front_tagger.side_effect = RuntimeError("boom")
    fs, contents, _ = _run(_standard(), rm, pages=_manuscript())
    assert contents.front_tagger_result is None
    assert fs.error is None


def test_rule_w_reads_an_abstract_from_a_later_window_with_the_tagger_alone():
    tagger = _Tagger()
    _, contents, _ = _run(_standard(), _rm(tagger), pages=_manuscript(abstract_page=2))
    result = contents.front_tagger_result
    assert result.title_keywords.abstract == ABSTRACT
    assert "no_abstract" not in result.problems
    assert tagger.windows == 2


def test_a_scanned_front_page_keeps_rule_w_and_its_note():
    tagger = _Tagger()
    _, contents, _ = _run(
        _standard(), _rm(tagger), pages=_manuscript(abstract_page=2), page_kinds={0: "scan"}
    )
    result = contents.front_tagger_result
    assert result.title_keywords.abstract == ABSTRACT
    assert result.problems.count("scanned_front_page") == 1


def _word_page(*rows: tuple[str, str]) -> bytes:
    """A Word file printing the rows of :func:`_page`."""
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    for kind, text in rows:
        if kind == "doc_title":
            doc.add_heading(text, level=0)
        else:
            doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _run_native(settings: GlobalSettings, rm, parser, *, path="x.docx", config=None):
    """The stage over a file a native parser read, as DocxHandlingStage leaves it."""
    fs = FileState(path=Path(path))
    fs._native_parser = parser
    fs.contents = parser.parse()
    rm.segmenter.segment_batch = AsyncMock(side_effect=lambda texts: [[text] for text in texts])
    ctx = PipelineContext(
        file_states=[fs],
        progress=NullProgress(),
        resources=rm,
        config=config or RunConfig(),
        settings=settings,
    )
    asyncio.run(ParseSegmentStage().run(ctx))
    return fs


def _word_parser(above: str = "Abstract"):
    from bibr.input.docx_native import DocxParser

    return DocxParser(
        _word_page(
            ("doc_title", "Handedness in families"),
            ("text", "Ana Ruiz"),
            ("text", above),
            ("abstract", ABSTRACT),
        )
    )


def test_a_standard_run_reads_the_title_page_of_a_word_file():
    rm = _rm(_Tagger())
    settings = _standard()
    # The pages of --pages are a PDF's: a Word file is always read from its start.
    fs = _run_native(settings, rm, _word_parser(), config=RunConfig(start_page=3))
    rm.ensure_front_tagger.assert_called_once_with(settings)
    result = fs.contents.front_tagger_result
    assert result.title_keywords.title == "Handedness in families"
    assert result.title_keywords.abstract == ABSTRACT
    assert [(a.given, a.family) for a in result.byline.authors] == [("Ana", "Ruiz")]
    assert result.opening_text.split("\n") == [
        "Handedness in families",
        "Ana Ruiz",
        "Abstract",
        ABSTRACT,
    ]
    assert fs.contents.front_tagger_asked
    assert [s.text for s in fs.contents.sentences][-1] == ABSTRACT  # the text is read as before
    assert fs.error is None


@pytest.mark.parametrize(
    ("above", "confidence", "abstract"),
    [
        ("Abstract", 0.7, ABSTRACT),
        ("Dear colleague,", 0.95, ABSTRACT),
        ("Dear colleague,", 0.7, None),
    ],
    ids=["named", "sure", "neither"],
)
def test_the_abstract_of_a_word_file_is_named_or_the_tagger_is_sure(above, confidence, abstract):
    fs = _run_native(_standard(), _rm(_Tagger(confidence)), _word_parser(above))
    result = fs.contents.front_tagger_result
    assert result.title_keywords.abstract == abstract
    assert result.title_keywords.title == "Handedness in families"
    assert ("no_abstract" in result.problems) is (abstract is None)
    assert ("abstract" in result.confidence) is (abstract is not None)


def test_a_pdf_keeps_an_abstract_the_tagger_is_unsure_of():
    page = _page(("doc_title", "Handedness in families"), ("text", "Ana Ruiz"), ("text", ABSTRACT))
    _, contents, _ = _run(_standard(), _rm(_Tagger(0.7)), pages=[page])
    assert contents.front_tagger_result.title_keywords.abstract == ABSTRACT
    assert contents.front_tagger_result.opening_text == ""


@pytest.mark.parametrize("settings", [GlobalSettings, _primary], ids=["off", "primary"])
def test_a_run_with_an_llm_leaves_a_word_file_to_it(settings):
    rm = _rm(_Tagger())
    parser = _word_parser()
    parser.front_regions = MagicMock(side_effect=AssertionError("built the rows"))
    fs = _run_native(settings(), rm, parser)
    rm.ensure_front_tagger.assert_not_called()
    assert fs.contents.front_tagger_result is None
    assert not fs.contents.front_tagger_asked
    assert fs.error is None


def test_a_native_input_without_pages_is_not_tagged():
    from bibr.input.html_native import HtmlParser

    html = (
        f"<html><body><h1>Handedness in families</h1><p>Ana Ruiz</p><p>{ABSTRACT}</p></body></html>"
    )
    rm = _rm(_Tagger())
    fs = _run_native(_standard(), rm, HtmlParser(html.encode()), path="x.html")
    rm.ensure_front_tagger.assert_not_called()
    assert fs.contents.front_tagger_result is None
    assert not fs.contents.front_tagger_asked


@pytest.mark.parametrize("broken", ["model", "rows"])
def test_a_word_file_whose_title_page_cannot_be_read_goes_on_without(broken):
    tagger = _Tagger()
    parser = _word_parser()
    failing = MagicMock(side_effect=RuntimeError("boom"))
    if broken == "model":
        tagger.tag = failing
    else:
        parser.front_regions = failing
    fs = _run_native(_standard(), _rm(tagger), parser)
    failing.assert_called_once()
    assert fs.contents.front_tagger_result is None
    assert fs.contents.front_tagger_asked  # so the export says the tagger failed
    assert fs.contents.sentences
    assert fs.error is None

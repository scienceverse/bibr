"""Phase 2.5 regression tests: reference boundaries, 2-column reading order,
CJK/Korean onset handling, NER slot preservation & truncation recovery, year
validation, nested-paren citations, protein/dosage guards, partial OOB range
linking, and bare Unicode superscript citations.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bibr.config import GlobalSettings
from bibr.extract import ref_extractor as ex
from bibr.extract.ref_line_stream import (
    _line_onset,
    build_line_stream,
    segment_line_stream,
    segmentation_quality,
)
from bibr.extract.ref_locator import (
    RefLocator,
    _looks_like_complete_entry_start,
    _looks_like_terminal_reference_start,
    _opens_first_numbered_entry,
)
from bibr.models import PaperReference
from bibr.ner.decode import map_fields_to_paper_ref
from bibr.ocr.ref_geometry import (
    LineRecord,
    group_chars_into_lines,
    reference_lines_from_pages,
)
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    Provenance,
    RegionSummary,
)
from bibr.processing_warnings import WarningCode
from bibr.structure.citation_linker import (
    cited_reference_numbers,
    detect_bib_xrefs,
    detect_bib_xrefs_with_receipt,
    strip_citation_superscripts,
)
from bibr.structure.citation_matcher import detect_author_year_xrefs

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _contents(sections, rows) -> PaperContents:
    paper_sections = [PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN)]
    for section_id, (header, section_type) in enumerate(sections, start=1):
        paper_sections.append(PaperSection(section_id, header, 1, 0, section_type))
    sentences = [
        PaperSentence(
            text_id=text_id,
            text=text,
            section_id=section_id,
            paragraph_id=text_id,
            page_number=page,
        )
        for text_id, (section_id, page, text) in enumerate(rows, start=1)
    ]
    return PaperContents(
        sentences=sentences,
        sections=paper_sections,
        tables=[],
        links=[],
        sections_text={s.section_id: "" for s in paper_sections},
        layout_hints=[],
    )


def _chars(text: str, y: float, x0: float, dx: float = 5.0, height: float = 10.0) -> list:
    out = []
    x = x0
    for ch in text:
        out.append((ch, (x, y, x + dx, y + height)))
        x += dx
    return out


def _ref(
    bib_id: int,
    authors: str | None = "Smith, A.",
    year: int | None = 2020,
    title: str | None = None,
    text_id: int | None = None,
) -> PaperReference:
    return PaperReference(
        bib_id=bib_id,
        title=title if title is not None else f"Study {bib_id}",
        first_page=None,
        volume=None,
        authors=authors,
        year=year,
        container=None,
        text_id=text_id,
    )


def _sent(text_id: int, text: str, section_id: int = 1) -> PaperSentence:
    return PaperSentence(text_id=text_id, text=text, section_id=section_id, paragraph_id=1)


def _body_and_ref_sections() -> list[PaperSection]:
    return [
        PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
        PaperSection(1, "Introduction", 1, 0, CanonicalSection.INTRODUCTION),
        PaperSection(2, "References", 1, 0, CanonicalSection.REFERENCES),
    ]


def _stream_line(text: str, page: int, x0: float, top: float, width: float = 400.0) -> dict:
    height = 10.0
    return {
        "text": text,
        "page": page,
        "x0": x0,
        "y_top": 1000.0 - top,
        "x1": x0 + width,
        "y_bottom": 1000.0 - top - height,
        "font_size": height,
        "bbox": [x0, top, x0 + width, top + height],
    }


# ---------------------------------------------------------------------------
# 1A. RefLocator._trim_terminal_boundary composition
# ---------------------------------------------------------------------------


def test_terminal_boundary_trim_still_runs_appended_numbered_list_trim():
    own = [
        (1, 4, f"{n}. Author{n} A. Main study {n}. J Exampl. 20{10 + n};{n}:1-9.")
        for n in range(1, 7)
    ]
    appended = [
        (1, 5, f"{n}. Screened{n} B. Supplement study {n}. Supp Rev. 2019;{n}:10-19.")
        for n in range(1, 5)
    ]
    footer = [
        (1, 5, "TO CITE THIS ARTICLE:"),
        (1, 5, "Writer C. The paper itself. J Exampl. 2024;10:1-12."),
    ]
    contents = _contents(
        [
            ("References", CanonicalSection.REFERENCES),
            ("SI References", CanonicalSection.APPENDIX),
        ],
        [*own, *appended, *footer],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert ref_df["text"].tolist() == [row[2] for row in own]
    assert "terminal_boundary_trimmed" in contents.reference_boundary_reason_flags
    assert "appended_numbered_list_trimmed" in contents.reference_boundary_reason_flags


def test_terminal_boundary_trim_still_runs_after_complete_numbered_list_trim():
    own = [f"{n}. Author{n} A. Study {n}. Food Control 4;18{n}-20{n}." for n in range(1, 6)]
    trailing = [
        "Author Biography: Jane Doe is professor of linguistics.",
        "She received her PhD from Example University.",
        "TO CITE THIS ARTICLE:",
        "Doe J. Our article. J Exampl. 2024;9:1-10.",
    ]
    contents = _contents(
        [("References", CanonicalSection.REFERENCES)],
        [(1, 4, text) for text in [*own, *trailing]],
    )
    for idx, sent in enumerate(contents.sentences):
        if idx < len(own):
            sent.region_meta = {
                "region_type": "reference_content",
                "region_page": 4,
                "region_index": idx + 1,
            }
        else:
            sent.region_meta = {"region_type": "text", "region_page": 4, "region_index": 20}

    ref_df = RefLocator(contents).collect_reference_rows()

    assert ref_df["text"].tolist() == own
    assert "terminal_boundary_trimmed" in contents.reference_boundary_reason_flags
    assert "numbered_list_end_trimmed" in contents.reference_boundary_reason_flags


# ---------------------------------------------------------------------------
# 1B. Two-column reading-order sorting (ref_geometry + ref_line_stream)
# ---------------------------------------------------------------------------


def test_ref_geometry_sorts_interleaved_two_column_page_in_column_then_y_order():
    # Pdfium emitted left and right column lines interleaved by row.
    chars = (
        _chars("Left 1: Adams (2020).", y=700.0, x0=50.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Right 1: Clark (2022).", y=700.0, x0=330.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Left 2: Baker (2021).", y=680.0, x0=50.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Right 2: Davis (2023).", y=680.0, x0=330.0)
    )
    lines = group_chars_into_lines(chars, page=3)
    assert [ln.text for ln in lines] == [
        "Left 1: Adams (2020).",
        "Left 2: Baker (2021).",
        "Right 1: Clark (2022).",
        "Right 2: Davis (2023).",
    ]


def test_ref_geometry_two_column_preserves_spanning_header_and_footer_bands():
    chars = (
        _chars("Journal of Examples Vol. 12 (2024) Running Head Title", y=760.0, x0=50.0, dx=9.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Right 1: Clark (2022).", y=700.0, x0=330.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Left 1: Adams (2020).", y=700.0, x0=50.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Right 2: Davis (2023).", y=680.0, x0=330.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars("Left 2: Baker (2021).", y=680.0, x0=50.0)
        + [("\n", (0, 0, 0, 0))]
        + _chars(
            "Copyright 2024 Example Society All Rights Reserved Footer", y=40.0, x0=50.0, dx=8.5
        )
    )
    lines = group_chars_into_lines(chars, page=1)
    assert [ln.text for ln in lines] == [
        "Journal of Examples Vol. 12 (2024) Running Head Title",
        "Left 1: Adams (2020).",
        "Left 2: Baker (2021).",
        "Right 1: Clark (2022).",
        "Right 2: Davis (2023).",
        "Copyright 2024 Example Society All Rights Reserved Footer",
    ]


def test_ref_geometry_single_column_with_margin_numbers_is_not_reordered():
    chars = []
    for i, text in enumerate(["First line of text.", "Second line of text.", "Third line."]):
        y = 700.0 - 20.0 * i
        chars += _chars(str(i + 1), y=y, x0=30.0, dx=5.0) + [("\n", (0, 0, 0, 0))]
        chars += _chars(text, y=y, x0=72.0, dx=18.0) + [("\n", (0, 0, 0, 0))]
    lines = group_chars_into_lines(chars, page=0)
    # Margin numbers (x0=30..35) stay outside the central 50% gutter band.
    assert [ln.text for ln in lines] == [
        "1",
        "First line of text.",
        "2",
        "Second line of text.",
        "3",
        "Third line.",
    ]


def test_reference_lines_from_pages_respects_two_column_header_in_right_column():
    page_lines = {
        0: [
            LineRecord("Discussion text 1.", 0, 50.0, 700.0, 260.0, 690.0, 10.0),
            LineRecord("References", 0, 320.0, 700.0, 420.0, 690.0, 10.0),
            LineRecord("Discussion text 2.", 0, 50.0, 680.0, 260.0, 670.0, 10.0),
            LineRecord("Adams, A. (2020). First.", 0, 320.0, 680.0, 540.0, 670.0, 10.0),
            LineRecord("Baker, B. (2021). Second.", 0, 320.0, 660.0, 540.0, 650.0, 10.0),
        ]
    }
    lines = reference_lines_from_pages(page_lines, header_page=0)
    assert [ln.text for ln in lines] == [
        "Adams, A. (2020). First.",
        "Baker, B. (2021). Second.",
    ]


def test_ref_line_stream_sorts_interleaved_two_column_aggregate_box():
    # Single aggregate box spanning both columns, with interleaved text-layer lines.
    raw_lines = [
        _stream_line("Adams, A. (2020). First study in left column.", 1, 50.0, 100.0, 400.0),
        _stream_line("Clark, C. (2022). First study in right column.", 1, 530.0, 100.0, 400.0),
        _stream_line("Journal of Left, 1, 1-10.", 1, 70.0, 115.0, 360.0),
        _stream_line("Journal of Right, 3, 20-30.", 1, 550.0, 115.0, 360.0),
        _stream_line("Baker, B. (2021). Second study in left column.", 1, 50.0, 135.0, 400.0),
        _stream_line("Davis, D. (2023). Second study in right column.", 1, 530.0, 135.0, 400.0),
    ]
    bbox = (40.0, 90.0, 950.0, 200.0)
    row_text = "\r\n".join(line["text"] for line in raw_lines)
    sent = PaperSentence(
        text_id=0,
        text=row_text,
        section_id=1,
        paragraph_id=0,
        page_number=1,
        provenance=[Provenance(page_no=1, bbox=bbox)],
        region_meta={"region_type": "reference_content", "region_page": 1, "region_index": 0},
    )
    contents = PaperContents(
        sentences=[sent],
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "References", 1, 0, CanonicalSection.REFERENCES),
        ],
        tables=[],
        links=[],
        sections_text={},
        region_summaries=[RegionSummary(page=1, index=0, label="reference_content", bbox=bbox)],
        ref_page_lines=raw_lines,
    )
    ref_df = contents.sentences_df[contents.sentences_df["section_id"] == 1]

    stream = build_line_stream(contents, ref_df)
    assert stream is not None
    assert [ln.text for ln in stream.lines] == [
        "Adams, A. (2020). First study in left column.",
        "Journal of Left, 1, 1-10.",
        "Baker, B. (2021). Second study in left column.",
        "Clark, C. (2022). First study in right column.",
        "Journal of Right, 3, 20-30.",
        "Davis, D. (2023). Second study in right column.",
    ]
    assert [ln.column for ln in stream.lines] == [0, 0, 0, 1, 1, 1]

    seg = segment_line_stream(stream)
    assert seg is not None
    assert list(seg.entries) == [
        "Adams, A. (2020). First study in left column. Journal of Left, 1, 1-10.",
        "Baker, B. (2021). Second study in left column.",
        "Clark, C. (2022). First study in right column. Journal of Right, 3, 20-30.",
        "Davis, D. (2023). Second study in right column.",
    ]


def test_ref_line_stream_sorts_interleaved_two_column_separate_regions():
    # Separate entry regions emitted interleaved across left and right columns.
    region_specs = [
        (1, (50.0, 100.0, 450.0, 130.0), "Adams, A. (2020). First left."),
        (1, (530.0, 100.0, 930.0, 130.0), "Clark, C. (2022). First right."),
        (1, (50.0, 150.0, 450.0, 180.0), "Baker, B. (2021). Second left."),
        (1, (530.0, 150.0, 930.0, 180.0), "Davis, D. (2023). Second right."),
    ]
    sentences = [
        PaperSentence(
            text_id=idx,
            text=text,
            section_id=1,
            paragraph_id=idx,
            page_number=page,
            provenance=[Provenance(page_no=page, bbox=bbox)],
            region_meta={
                "region_type": "reference_content",
                "region_page": page,
                "region_index": idx,
            },
        )
        for idx, (page, bbox, text) in enumerate(region_specs)
    ]
    summaries = [
        RegionSummary(page=page, index=idx, label="reference_content", bbox=bbox)
        for idx, (page, bbox, _text) in enumerate(region_specs)
    ]
    contents = PaperContents(
        sentences=sentences,
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "References", 1, 0, CanonicalSection.REFERENCES),
        ],
        tables=[],
        links=[],
        sections_text={},
        region_summaries=summaries,
        ref_page_lines=[],
    )
    ref_df = contents.sentences_df[contents.sentences_df["section_id"] == 1]

    stream = build_line_stream(contents, ref_df)
    assert stream is not None
    assert [ln.text for ln in stream.lines] == [
        "Adams, A. (2020). First left.",
        "Baker, B. (2021). Second left.",
        "Clark, C. (2022). First right.",
        "Davis, D. (2023). Second right.",
    ]
    assert [ln.column for ln in stream.lines] == [0, 0, 1, 1]


def test_ref_geometry_keeps_the_order_of_a_three_column_page():
    # Pdfium emitted the columns one after the other. A sort that knows two
    # columns would weave two of them together.
    texts = [
        f"{column} {n}: Author ({2000 + n})."
        for column in ("One", "Two", "Three")
        for n in (1, 2, 3)
    ]
    chars: list = []
    for i, text in enumerate(texts):
        chars += _chars(text, y=700.0 - 20.0 * (i % 3), x0=50.0 + 180.0 * (i // 3))
        chars.append(("\n", (0, 0, 0, 0)))
    assert [ln.text for ln in group_chars_into_lines(chars, page=3)] == texts


def test_ref_line_stream_keeps_the_order_of_a_three_column_page():
    # The columns of a page of JACC: Advances, with a box per entry.
    texts = [
        f"{n}. {name}, {name[0]}. ({2000 + n}). Study {n}."
        for n, name in enumerate(("Adams", "Baker", "Clark", "Davis", "Evans", "Flynn"), start=1)
    ]
    boxes = [
        (left, top, left + 280.0, top + 90.0)
        for left in (70.0, 360.0, 650.0)
        for top in (64.0, 206.0)
    ]
    contents = PaperContents(
        sentences=[
            PaperSentence(
                text_id=idx,
                text=text,
                section_id=1,
                paragraph_id=idx,
                page_number=1,
                provenance=[Provenance(page_no=1, bbox=box)],
                region_meta={
                    "region_type": "reference_content",
                    "region_page": 1,
                    "region_index": idx,
                },
            )
            for idx, (box, text) in enumerate(zip(boxes, texts, strict=True))
        ],
        sections=[
            PaperSection(0, "Root", 0, None, CanonicalSection.UNKNOWN),
            PaperSection(1, "References", 1, 0, CanonicalSection.REFERENCES),
        ],
        tables=[],
        links=[],
        sections_text={},
        region_summaries=[
            RegionSummary(page=1, index=idx, label="reference_content", bbox=box)
            for idx, box in enumerate(boxes)
        ],
        ref_page_lines=[],
    )
    ref_df = contents.sentences_df[contents.sentences_df["section_id"] == 1]

    stream = build_line_stream(contents, ref_df)
    assert stream is not None
    assert [ln.text for ln in stream.lines] == texts
    assert [ln.column for ln in stream.lines] == [0, 0, 1, 1, 2, 2]
    # The rows behind the entries keep the same order.
    assert ex._in_column_order(ref_df, contents)["text"].tolist() == texts


# ---------------------------------------------------------------------------
# 1C. Unnumbered CJK & Korean (Hangul) reference segmentation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        "김철수 (2020). 한국어 통사론 연구. 국어학, 94, 1-25.",
        "张三, 李四 (2021). 现代汉语语法分析. 中国语文, 3, 12-20.",
        "山田太郎 (2019). 日本語の形態素解析. 言語研究, 155, 1-18.",
        "たなか はなこ (2022). 音声学入門. 東京: 学術出版.",
    ],
)
def test_cjk_and_korean_unnumbered_entries_not_penalized_for_missing_uppercase(entry):
    assert _looks_like_complete_entry_start(entry)
    assert _looks_like_terminal_reference_start(entry)
    assert _line_onset(entry)


def test_cjk_and_korean_numbered_first_entries_recognized():
    assert _opens_first_numbered_entry("[1] 김철수. 한국어 연구. 2020.")
    assert _opens_first_numbered_entry("1. 张三. 中文研究. 2021.")
    assert _opens_first_numbered_entry("1 山田太郎. 日本語研究. 2019.")


def test_korean_unnumbered_bibliography_trims_terminal_spill_and_keeps_clean_head():
    korean_refs = [
        "김철수 (2020). 한국어 통사론 연구. 국어학, 94, 1-25.",
        "이영희 (2021). 음운 변동의 통계적 분석. 음성음운형태론연구, 27(2), 45-68.",
        "박민수 (2022). 코퍼스 기반 의미 분석. 한국어학, 95, 101-130.",
    ]
    contents = _contents(
        [
            ("감사의 글", CanonicalSection.ACKNOWLEDGMENT),
            ("참고문헌", CanonicalSection.REFERENCES),
        ],
        [
            (1, 8, "이 연구는 한국연구재단의 지원을 받아 수행되었습니다."),
            (2, 8, korean_refs[0]),
            (2, 8, korean_refs[1]),
            (2, 8, korean_refs[2]),
            (2, 8, "TO CITE THIS ARTICLE:"),
            (2, 8, "Kim C. Example paper. J Korean Ling. 2024;10:1-10."),
        ],
    )

    ref_df = RefLocator(contents).collect_reference_rows()

    assert ref_df["text"].tolist() == korean_refs
    assert "terminal_boundary_trimmed" in contents.reference_boundary_reason_flags


def test_short_dated_cjk_korean_entries_score_well_in_segmentation_quality():
    entries = [
        "김철수(2020). 한국어 연구.",
        "이영희(2021). 음운 분석.",
        "박민수(2022). 의미 연구.",
    ]
    section_key = "".join(ch for e in entries for ch in e.lower() if ch.isalnum())
    assert segmentation_quality(entries, section_key) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. NER slot preservation, truncation tail recovery & decode year guard
# ---------------------------------------------------------------------------


def test_ner_aligned_rescues_lone_container_before_dropping_empty_title_and_authors(monkeypatch):
    class _Parser:
        def parse_batch(self, texts, batch_size=32):
            return [
                {
                    "container": "European Chemicals Agency Registration Dossier",
                    "year": 2021,
                    "url": "https://echa.europa.eu/dossier/123",
                }
            ]

    monkeypatch.setattr(ex, "_get_ner_parser", lambda *_a: _Parser())
    extractor = ex.ReferenceExtractor(contents=None, file_hash="x", settings=GlobalSettings())
    seg = "European Chemicals Agency Registration Dossier. 2021. https://echa.europa.eu/dossier/123"

    aligned = extractor._parse_references_ner_aligned([seg])

    assert aligned[0] is not None
    assert aligned[0].title == "European Chemicals Agency Registration Dossier"
    assert aligned[0].container is None
    assert aligned[0].year == 2021


async def test_ner_aligned_preserves_unresolved_numbered_slot_without_off_by_one_shift(monkeypatch):
    segments = [
        "[1] Smith A. First study on memory. Nature. 2019;570:10-15.",
        "[2] Garbled OCR entry without recognizable fields 2020.",
        "[3] Jones B. Third study on attention. Science. 2021;372:20-25.",
    ]

    class _Parser:
        def parse_batch(self, texts, batch_size=32):
            return [
                {"authors": "Smith A", "title": "First study on memory", "year": 2019},
                {},  # NER returned nothing for numbered entry [2]
                {"authors": "Jones B", "title": "Third study on attention", "year": 2021},
            ]

    monkeypatch.setattr(ex, "_get_ner_parser", lambda *_a: _Parser())
    extractor = ex.ReferenceExtractor(contents=None, file_hash="x", settings=GlobalSettings())

    aligned = extractor._parse_references_ner_aligned(segments)
    assert all(ref is not None for ref in aligned)
    assert [ref.bib_id for ref in aligned] == [1, 2, 3]
    assert aligned[1].title == ""
    assert aligned[1].note is not None
    assert "unresolved_ner_slot #2" in aligned[1].note
    assert "Garbled OCR entry" in aligned[1].note

    # A tiny bare page-range fragment ("6. C. 4-15.") must NOT become a fake unresolved slot
    # (repro 10.24833_2071-8160-2017-1-52-36-56).
    frag_aligned = extractor._parse_references_ner_aligned(
        [
            "5. Smith A. First study on memory. Nature. 2019;570:10-15.",
            "6. C. 4-15.",
            "7. Jones B. Third study on attention. Science. 2021;372:20-25.",
        ]
    )
    assert frag_aligned[1] is None

    sequenced = extractor._parse_references_ner(segments)
    assert [ref.bib_id for ref in sequenced] == [1, 2, 3]
    assert sequenced[2].title == "Third study on attention"

    # Downstream numeric citation [3] links to Jones (bib_id=3), NOT shifted to 2!
    contents = PaperContents(
        sentences=[
            _sent(0, "Prior work [1] and later work [3] support this; see also [2].", section_id=1),
            *[
                PaperSentence(text_id=10 + i, text=seg, section_id=2, paragraph_id=10 + i)
                for i, seg in enumerate(segments)
            ],
        ],
        sections=_body_and_ref_sections(),
        tables=[],
        links=[],
        sections_text={},
    )
    ex._map_bib_text_ids(sequenced, contents)
    assert [ref.text_id for ref in sequenced] == [10, 11, 12]

    xrefs = await detect_bib_xrefs(contents.sentences, contents.sections, sequenced)
    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [(0, 1), (0, 2), (0, 3)]


def test_ner_truncation_recovers_tail_title_year_and_bare_doi(monkeypatch):
    long_authors = ", ".join(f"Author{i} AB" for i in range(1, 120))
    long_ref = (
        f"[1] {long_authors}. Genome-wide association study of complex human traits. "
        "Nature Genetics. 2021;53(4):412-425. 10.1038/s41588-021-00800-1"
    )

    class _TruncatingParser:
        max_seq_len = 256
        last_truncated_count = 0

        def parse_batch(self, texts, batch_size=32):
            out = []
            truncated = 0
            for text in texts:
                if len(text) > 900:
                    truncated += 1
                    # Simulate 256-token head truncation: only authors parsed.
                    out.append({"authors": "Author1 AB, Author2 AB"})
                else:
                    # Tail-window pass sees title, container, year, pages, DOI.
                    out.append(
                        {
                            "title": "Genome-wide association study of complex human traits",
                            "container": "Nature Genetics",
                            "year": 2021,
                            "volume": "53",
                            "issue": "4",
                            "first_page": "412",
                            "last_page": "425",
                        }
                    )
            self.last_truncated_count = truncated
            return out

    monkeypatch.setattr(ex, "_get_ner_parser", lambda *_a: _TruncatingParser())
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ex.ReferenceExtractor(contents=contents, file_hash="x", settings=GlobalSettings())

    refs = extractor._parse_references_ner([long_ref])

    assert len(refs) == 1
    assert refs[0].authors == "Author1 AB, Author2 AB"
    assert refs[0].title == "Genome-wide association study of complex human traits"
    assert refs[0].year == 2021
    assert refs[0].doi == "10.1038/s41588-021-00800-1"
    assert any(w.code == WarningCode.REF_PARSE_TRUNCATED for w in contents.processing_warnings)


def test_ner_truncation_deterministic_tail_rescue_without_second_pass(monkeypatch):
    # Even when the parser has no max_seq_len (e.g. tail pass unavailable) or
    # returns a prefix-truncated DOI, deterministic tail rescue recovers year & DOI.
    long_authors = ", ".join(f"ConsortiumMember{i} X" for i in range(1, 140))
    long_ref = (
        f"{long_authors} (2022). Large consortium discovery paper. "
        "Nature. 10.1038/s41586-022-09999-z"
    )

    class _HeadOnlyParser:
        last_truncated_count = 1

        def parse_batch(self, texts, batch_size=32):
            return [{"authors": "ConsortiumMember1 X", "doi": "10.1038/s41586"}]

    monkeypatch.setattr(ex, "_get_ner_parser", lambda *_a: _HeadOnlyParser())
    contents = PaperContents(sentences=[], sections=[], tables=[], links=[], sections_text={})
    extractor = ex.ReferenceExtractor(contents=contents, file_hash="x", settings=GlobalSettings())

    refs = extractor._parse_references_ner([long_ref])

    assert len(refs) == 1
    assert refs[0].year == 2022
    assert refs[0].doi == "10.1038/s41586-022-09999-z"


@pytest.mark.parametrize(
    "bad_year",
    ["23", "145", "202", "18.11", "3/14", "0001", "1234", "1299", "2100", "9999", "n.d."],
)
def test_decode_rejects_non_year_digit_fragments(bad_year):
    assert map_fields_to_paper_ref({"YEAR": bad_year}) == {}


@pytest.mark.parametrize(
    ("raw_year", "expected"),
    [
        ("1403", 1403),
        ("1455", 1455),
        ("1859", 1859),
        ("2024", 2024),
        ("2099", 2099),
        ("18.11.2011", 2011),
    ],
)
def test_decode_accepts_plausible_four_digit_years(raw_year, expected):
    assert map_fields_to_paper_ref({"YEAR": raw_year}) == {"year": expected}


# ---------------------------------------------------------------------------
# 3A. Citation matching: nested parens with non-year digits vs 4-digit years
# ---------------------------------------------------------------------------


def test_paren_chunk_allows_nested_non_year_digits():
    refs = [
        _ref(1, "Smith, A.", year=2020),
        _ref(2, "Jones, B.", year=2021),
    ]
    sents = [
        _sent(1, "Effects replicated (see Study 1 (N = 45); Smith, 2020)."),
        _sent(2, "Effects replicated (see Study 1 (N = 45), Smith, 2020)."),
        _sent(3, "Design differed (Experiment 2 (N = 120); Smith, 2020; Jones, 2021)."),
        _sent(4, "Results held (Smith (Experiment 2), 2020)."),
        _sent(5, "See derivation (e.g., Eq. (1); Jones, 2021)."),
    ]
    xrefs = detect_author_year_xrefs(sents, refs)
    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [
        (1, 1),
        (2, 1),
        (3, 1),
        (3, 2),
        (4, 1),
        (5, 2),
    ]


def test_nested_parens_with_four_digit_year_still_link_narratively():
    refs = [
        _ref(1, "Smith, A.", year=2010),
        _ref(2, "Jones, B.", year=2012),
    ]
    sents = [
        _sent(1, "The mechanism (as Smith (2010) and Jones (2012) showed) is robust."),
    ]
    xrefs = detect_author_year_xrefs(sents, refs)
    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [(1, 1), (1, 2)]


# ---------------------------------------------------------------------------
# 3B. Citation linker: protein/dosage bracket guards
# ---------------------------------------------------------------------------


async def test_protein_and_dosage_bracket_guards_block_fps_but_keep_valid_citations():
    refs = [_ref(i, text_id=100 + i) for i in range(1, 10)]
    ref_rows = [
        PaperSentence(
            text_id=100 + i, text=f"[{i}] Smith A. Study {i}.", section_id=2, paragraph_id=2
        )
        for i in range(1, 10)
    ]
    body = [
        # False positives — MUST BE BLOCKED
        _sent(0, "Cytokine IL-[1-2] signaling was inhibited."),
        _sent(1, "Mice received [1-3] mg/kg daily."),
        _sent(2, "Cells were treated with [2-4] mg/mL extract and [1-3] μM drug."),
        _sent(3, "Purified β-[1,3]-glucan induced a [1-2]-fold change."),
        # Valid citations — MUST BE ACCEPTED (per Opus)
        _sent(4, "Cytokine IL-6 [1-2] levels increased significantly."),
        _sent(5, "Doses were reported in mg/kg [1-3]."),
        _sent(6, "Patients received 10 mg/kg [1-3] in prior trials."),
        _sent(7, "IL-6[1-2] and prior studies [4-5] in mice agreed."),
    ]

    xrefs, receipt = await detect_bib_xrefs_with_receipt(
        body + ref_rows, _body_and_ref_sections(), refs
    )

    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [
        (4, 1),
        (4, 2),
        (5, 1),
        (5, 2),
        (5, 3),
        (6, 1),
        (6, 2),
        (6, 3),
        (7, 1),
        (7, 2),
        (7, 4),
        (7, 5),
    ]
    rejected_by_text = {
        c.text_id: c.rejection_reasons for c in receipt.candidates if not c.accepted
    }
    assert "entity_label_context" in rejected_by_text[0]
    assert "measurement_interval" in rejected_by_text[1]


# ---------------------------------------------------------------------------
# 3C. Citation linker: partial out-of-bounds range preservation
# ---------------------------------------------------------------------------


async def test_partial_oob_bracket_range_links_in_bounds_and_preserves_unresolved_targets():
    refs = [_ref(i, text_id=100 + i) for i in range(1, 15)]  # 14 entries
    ref_rows = [
        PaperSentence(
            text_id=100 + i, text=f"[{i}] Smith A. Study {i}.", section_id=2, paragraph_id=2
        )
        for i in range(1, 15)
    ]
    body = [
        _sent(0, "Multiple reviews [12-16] examined this effect."),
        _sent(1, "Wholly out of bounds [15-18] must stay unlinked."),
        _sent(2, "Wide non-citation scale [1-50] must stay unlinked."),
        _sent(3, "Wide comma CI [1, 99] must stay unlinked."),
        _sent(4, "Heavily out-of-bounds interval [12-25] must stay unlinked."),
    ]

    xrefs, receipt = await detect_bib_xrefs_with_receipt(
        body + ref_rows, _body_and_ref_sections(), refs
    )

    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [(0, 12), (0, 13), (0, 14)]
    [partial] = [c for c in receipt.candidates if c.text_id == 0 and c.raw == "[12-16]"]
    assert partial.accepted is True
    assert partial.bib_ids == (12, 13, 14)
    assert "partial_out_of_bounds" in partial.evidence
    assert "unresolved_printed_targets:15,16" in partial.evidence
    # Both linked (12..14) and unresolved printed targets (15..16) are preserved.
    assert {12, 13, 14, 15, 16} <= cited_reference_numbers(receipt)


# ---------------------------------------------------------------------------
# 3D. Citation linker: bare Unicode superscript citations & math exponent guards
# ---------------------------------------------------------------------------


async def test_bare_unicode_superscript_citations_link_cleanly_and_block_math_exponents():
    refs = [_ref(i, text_id=100 + i) for i in range(1, 10)]
    ref_rows = [
        PaperSentence(
            text_id=100 + i, text=f"{i}. Smith A. Study {i}.", section_id=2, paragraph_id=2
        )
        for i in range(1, 10)
    ]
    body = [
        # Valid bare Unicode superscript citations
        _sent(0, "Several longitudinal studies¹⁻³ support this conclusion."),
        _sent(1, "Previous work¹,² and a recent trial⁴ confirmed the finding."),
        _sent(2, "The mechanism was established earlier.⁵"),
        # Math / unit / statistical / chemical exponents — MUST BE BLOCKED
        _sent(
            3,
            "Each plot covered 10 m² and 25 cm³ at 10⁻³ M with χ²(2) = 5.4, "
            "R² = 0.85, ΔR² = 0.04, ∆R² = 0.02, ηp² = 0.12, and x² + y³ = 2³.",
        ),
        _sent(
            4,
            "Samples contained Ca²⁺ and SO₄²⁻ measured by ¹H NMR at 5 kg·m⁻² s⁻¹ "
            "with (x + y)² scaling.",
        ),
        _sent(5, "¹Department of Biology, Example University."),
    ]

    xrefs, receipt = await detect_bib_xrefs_with_receipt(
        body + ref_rows, _body_and_ref_sections(), refs
    )

    assert sorted((x.text_id, x.xref_id) for x in xrefs) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 1),
        (1, 2),
        (1, 4),
        (2, 5),
    ]
    assert cited_reference_numbers(receipt) == {1, 2, 3, 4, 5}
    # Unicode superscripts are kept in text (not stripped like LaTeX ^{N}).
    strip_citation_superscripts(body + ref_rows, _body_and_ref_sections(), receipt, xrefs)
    assert body[0].text == "Several longitudinal studies¹⁻³ support this conclusion."
    assert body[3].text.startswith("Each plot covered 10 m² and 25 cm³ at 10⁻³ M")


async def _raised_links(*texts, entries=9, numbered=True):
    """The works that the raised digits of *texts* are linked to, one row for each text."""
    refs = [_ref(i, text_id=100 + i) for i in range(1, entries + 1)]
    ref_rows = [
        PaperSentence(
            text_id=100 + i,
            text=f"{i}. Smith A. Study {i}." if numbered else f"Smith A. Study {i}.",
            section_id=2,
            paragraph_id=2,
        )
        for i in range(1, entries + 1)
    ]
    body = [_sent(i, text) for i, text in enumerate(texts)]
    xrefs, _receipt = await detect_bib_xrefs_with_receipt(
        body + ref_rows, _body_and_ref_sections(), refs
    )
    raised = "\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
    return [
        [x.xref_id for x in xrefs if x.text_id == i and set(x.contents) & set(raised)]
        for i in range(len(texts))
    ]


async def test_a_square_is_no_citation_in_a_paper_that_cites_in_brackets():
    texts = [
        "To test linearity, we added a quadratic term (age²) to the full model.",
        "The formula was: α = (K / (K-1)) * ((Sy² - ΣSi²) / Sy²).",
        "A live-cell 3D-SIM³ picture of the formation is shown.",
        "Others report the same [1].",
        "It was found before [2, 3].",
        "The scale is from earlier work [4].",
    ]

    assert await _raised_links(*texts) == [[], [], [], [], [], []]


async def test_marks_of_addresses_and_single_squares_are_no_citations():
    texts = [
        "Institute of Attention, Barcelona, Spain ² College of Psychology ³ University",
        "We added the semi-partial R-square (Rsp²) when an effect was found.",
    ]

    assert await _raised_links(*texts, numbered=False) == [[], []]


@pytest.mark.parametrize(
    ("texts", "entries", "links"),
    [
        # Marks for most of a short list, without a group.
        (["It is known.¹", "Others agree.²", "It holds for children.³"], 5, [[1], [2], [3]]),
        # The same marks in a long list can be the notes of a page.
        (["It is known.¹", "Others agree.²", "It holds for children.³"], 9, [[], [], []]),
        # OCR writes the marks of one paper in two ways.
        (
            ["It is known $ ^{1,4} $.", "Others agree $ ^{5} $.", "It holds for children.³"],
            9,
            [[], [], [3]],
        ),
    ],
)
async def test_a_paper_has_to_cite_with_raised_digits_more_than_once(texts, entries, links):
    assert await _raised_links(*texts, entries=entries) == links


async def test_the_note_of_an_unread_entry_is_its_print_without_the_internal_mark(monkeypatch):
    entries = [
        "1. Smith A. First study on memory. Nature. 2019;570:10-15.",
        "2. http://en.example.org/wiki/Dar_es_salaam. Accessed on 18th December, 2015.",
        "3. Jones B. Third study on attention. Science. 2021;372:20-25.",
    ]

    class _Parser:
        def parse_batch(self, texts, batch_size=32):
            return [
                {"authors": "Smith A", "title": "First study on memory", "year": 2019}
                if "Smith" in text
                else {"authors": "Jones B", "title": "Third study on attention", "year": 2021}
                if "Jones" in text
                else {}
                for text in texts
            ]

    async def segments(_text, _strategy):
        return entries

    monkeypatch.setattr(ex, "_get_ner_parser", lambda *_a: _Parser())
    contents = _contents(
        [("References", CanonicalSection.REFERENCES)], [(1, 9, text) for text in entries]
    )
    extractor = ex.ReferenceExtractor(
        contents=contents,
        file_hash="x",
        settings=GlobalSettings(),
        seg_strategy="geom",
        parse_strategy="ner",
    )
    monkeypatch.setattr(extractor, "_segment_references", segments)

    refs = await extractor.extract(pd.DataFrame({"text": entries, "page_number": [9] * 3}))

    assert [ref.bib_id for ref in refs] == [1, 2, 3]
    assert refs[1].title == ""
    assert refs[1].note == entries[1].removeprefix("2. ")
    assert refs[1].text_id == 2


def test_merged_numbered_gap_detects_swallowed_entry_and_dash_list_rejoins_tail():
    from bibr.extract.ref_extractor import _has_merged_numbered_gap, _split_numbered_entry_works

    # Repro 10.1093_jacamr_dlae158: entries 6 and 17 swallowed inside 5 and 16.
    gapped = [
        "1 Central Drugs Standard Control Organization. Draft Rules. 2018.",
        "2 Savant PB, Kareppa MS. A review. 2022.",
        "3 Food and Drugs Administration. BeSafeRx. 2020.",
        "4 Khanna P. Online pharmacies in India. Vit Law Review.",
        (
            "5 Inc42. How the Evolving Regulatory Landscape is Shaping E-Pharmacy.\n"
            "https://inc42.com/resources/e-pharmacy/\n"
            "6 Porco TC, Gao D, Scott JC et al. When does overuse become a tragedy? PLoS One 2012."
        ),
        "7 World Health Organization. AWaRe classification. 2023.",
    ]
    assert _has_merged_numbered_gap(gapped) is True

    clean = [
        "1 Central Drugs Standard Control Organization. Draft Rules. 2018.",
        "2 Savant PB, Kareppa MS. A review. 2022.",
        "3 Food and Drugs Administration. BeSafeRx. 2020.",
        "4 Khanna P. Online pharmacies in India. Vit Law Review.",
    ]
    assert _has_merged_numbered_gap(clean) is False

    # Bracketed numbered list [1] ... [2] ... with merged gap inside [1].
    bracketed_gapped = [
        "[1] Smith A. First study on memory. Nature. 2019. [2] Jones B. Second study on attention. Science. 2020.",
        "[3] Clark C. Third study on perception. Cell. 2021.",
        "[4] Davis D. Fourth study on cognition. Neuron. 2022.",
        "[5] Evans E. Fifth study on language. Brain. 2023.",
    ]
    assert _has_merged_numbered_gap(bracketed_gapped) is True

    bracketed_newline = [
        "[1] Smith A. First study. 2019.\n[2] Jones B. Second study. 2020.",
        "[3] Clark C. Third study. 2021.",
        "[4] Davis D. Fourth study. 2022.",
        "[5] Evans E. Fifth study. 2023.",
    ]
    assert _has_merged_numbered_gap(bracketed_newline) is True

    bracketed_clean = [
        "[1] Smith A. First study. 2019.",
        "[2] Jones B. Second study. 2020.",
        "[3] Clark C. Third study. 2021.",
        "[4] Davis D. Fourth study. 2022.",
    ]
    assert _has_merged_numbered_gap(bracketed_clean) is False

    # Repro 10.37651_aujlps.2024.151911.1311: dash-delimited numbered list with split tail.
    dash_entries = [
        "1- Birnie, Patricia. International law and environment. Oxford Press. (2020). P. 4.",
        "2- Crawford, James. Brownlie's Principles of Public International Law.",
        "Oxford Public International Law. 9th edition (2019).",
        "3- Dupuy, Pierre Marie. L'affaire des essais nucleaires. (1977).",
    ]
    merged, _dois, joined, later = _split_numbered_entry_works(dash_entries, None)
    assert joined == 1
    assert later == 0
    assert len(merged) == 3
    assert "Oxford Public International Law. 9th edition (2019)." in merged[1]

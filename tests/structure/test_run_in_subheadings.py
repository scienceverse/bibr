"""Tests for inline formatted run-in subheadings (e.g. '<b>Participants.</b> We recruited...')."""

from __future__ import annotations

from bibr.ocr.types import OcrRegionResult
from bibr.structure.pdf_parser import PDFParser


def _region(
    idx: int,
    label: str,
    content: str,
    *,
    bbox: list[float] | None = None,
    styled: str | None = None,
) -> OcrRegionResult:
    return OcrRegionResult(
        index=idx,
        label=label,
        bbox_2d=bbox or [100.0, 100.0 + idx * 60.0, 900.0, 150.0 + idx * 60.0],
        content=content,
        native_label=label,
        styled=styled,
        native_text_used=styled is not None,
    )


def test_bold_and_italic_run_in_subheadings_open_sibling_subsections() -> None:
    page = [
        _region(0, "doc_title", "A Study of Attention"),
        _region(1, "paragraph_title", "Methods"),
        _region(
            2,
            "text",
            "Participants. We recruited 240 adult volunteers through an online panel.",
            styled="<b>Participants.</b> We recruited 240 adult volunteers through an online panel.",
        ),
        _region(
            3,
            "text",
            "Procedure: Every volunteer completed three timed cognitive tasks in random order.",
            styled="<i>Procedure</i>: Every volunteer completed three timed cognitive tasks in random order.",
        ),
        _region(
            4,
            "text",
            "Statistical analysis. All primary outcomes were modeled with linear mixed effects.",
            styled="<b><i>Statistical analysis.</i></b> All primary outcomes were modeled with linear mixed effects.",
        ),
    ]
    parser = PDFParser([page])
    contents = parser.parse()
    headers = [(s.header, s.level, s.parent_section_id) for s in contents.sections]

    methods = next(s for s in contents.sections if s.header == "Methods")
    participants = next(s for s in contents.sections if s.header == "Participants")
    procedure = next(s for s in contents.sections if s.header == "Procedure")
    stats = next(s for s in contents.sections if s.header == "Statistical analysis")

    # All three run-in subheadings are sibling children of Methods.
    assert participants.parent_section_id == methods.section_id
    assert procedure.parent_section_id == methods.section_id
    assert stats.parent_section_id == methods.section_id
    assert participants.level == procedure.level == stats.level == methods.level + 1
    assert len(headers) >= 4

    # Each body paragraph belongs to its run-in section without repeating the heading label.
    text_by_sec = {e.section_id: e.text for e in parser.assembler.entries}
    assert text_by_sec[participants.section_id].startswith("We recruited 240 adult volunteers")
    assert text_by_sec[procedure.section_id].startswith("Every volunteer completed three timed")
    assert text_by_sec[stats.section_id].startswith("All primary outcomes were modeled")


def test_structured_abstract_and_non_heading_bold_leads_are_not_split() -> None:
    page = [
        _region(0, "doc_title", "A Study of Attention"),
        _region(1, "paragraph_title", "Abstract"),
        _region(
            2,
            "text",
            "Methods. We recruited 240 adult volunteers through an online research panel.",
            styled="<b>Methods.</b> We recruited 240 adult volunteers through an online research panel.",
        ),
        _region(3, "paragraph_title", "Methods"),
        # Bold opening phrase without '.' or ':' must not split.
        _region(
            4,
            "text",
            "Participants in the treatment condition completed two extra practice trials.",
            styled="<b>Participants</b> in the treatment condition completed two extra practice trials.",
        ),
        # Bold non-subheading label ("Note.") must not split.
        _region(
            5,
            "text",
            "Note. All monetary values were adjusted for inflation using 2025 consumer prices.",
            styled="<b>Note.</b> All monetary values were adjusted for inflation using 2025 consumer prices.",
        ),
        # Unstyled plain text ("Participants. We...") must not split.
        _region(
            6,
            "text",
            "Participants. We recruited an additional replication cohort of 120 adults.",
            styled=None,
        ),
    ]
    contents = PDFParser([page]).parse()
    headers = [s.header for s in contents.sections]
    assert headers.count("Methods") == 1
    assert "Participants" not in headers
    assert "Note" not in headers


def test_plos_margin_statements_and_headingless_structured_abstract_never_split() -> None:
    page1 = [
        _region(0, "doc_title", "A Longitudinal Study of Sleep"),
        # Headingless structured abstract directly under doc_title.
        _region(
            1,
            "text",
            "Participants: We followed 310 adults across four waves of assessment.",
            styled="<b>Participants:</b> We followed 310 adults across four waves of assessment.",
        ),
        _region(
            2,
            "text",
            "Conclusions: Sleep regularity predicted better next-day attention across all groups.",
            styled="<b>Conclusions:</b> Sleep regularity predicted better next-day attention across all groups.",
        ),
        _region(3, "paragraph_title", "Introduction"),
        _region(
            4,
            "text",
            "Sleep regularity has emerged as an important correlate of daytime cognition.",
        ),
        # PLOS page-2 style margin statements inside Introduction must NOT open sections
        # that swallow the rest of the Introduction.
        _region(
            5,
            "text",
            "Funding: This work was supported by National Science Grant 12345 to the first author.",
            styled="<b>Funding:</b> This work was supported by National Science Grant 12345 to the first author.",
        ),
        _region(
            6,
            "text",
            "Competing interests: The authors have declared that no competing interests exist.",
            styled="<b>Competing interests:</b> The authors have declared that no competing interests exist.",
        ),
        _region(
            7,
            "text",
            "The remainder of the Introduction continues here with full theoretical motivation.",
        ),
    ]
    parser = PDFParser([page1])
    contents = parser.parse()
    headers = [s.header for s in contents.sections if s.level > 0]
    assert headers == ["A Longitudinal Study of Sleep", "Introduction"]
    intro = next(s for s in contents.sections if s.header == "Introduction")
    intro_texts = [e.text for e in parser.assembler.entries if e.section_id == intro.section_id]
    assert any("remainder of the Introduction" in t for t in intro_texts)


def test_structured_abstract_methods_subsection_never_splits() -> None:
    page = [
        _region(0, "doc_title", "Clinical Trial Report"),
        _region(1, "paragraph_title", "Abstract"),
        _region(2, "paragraph_title", "Methods"),
        _region(
            3,
            "text",
            "Participants: We enrolled 120 patients across three regional clinics.",
            styled="<b>Participants:</b> We enrolled 120 patients across three regional clinics.",
        ),
    ]
    contents = PDFParser([page]).parse()
    assert "Participants" not in [s.header for s in contents.sections]


def test_run_in_split_uses_repaired_text_not_raw_styled_with_control_chars() -> None:
    page = [
        _region(0, "doc_title", "A Behavioral Experiment"),
        _region(1, "paragraph_title", "Methods"),
        _region(
            2,
            "text",
            (
                "Participants. Thirty-two rats participated in this experiment, "
                "and online volunteers were recruited via www.prolific.com for replication."
            ),
            styled=(
                "<b>Partici\x02pants.</b> Thirty-two rats partici\x02pated in this experiment, "
                "and online volunteers were recruited via www.prolific.\x02com for replication."
            ),
        ),
    ]
    parser = PDFParser([page])
    contents = parser.parse()
    participants = next(s for s in contents.sections if s.header == "Participants")
    body = next(e.text for e in parser.assembler.entries if e.section_id == participants.section_id)
    assert "\x02" not in body
    assert "participated in this experiment" in body
    assert "www.prolific.com" in body


def test_run_in_split_skips_when_repaired_text_diverges_from_styled_label() -> None:
    page = [
        _region(0, "doc_title", "A Behavioral Experiment"),
        _region(1, "paragraph_title", "Methods"),
        _region(
            2,
            "text",
            "Completely different repaired opening text with plenty of words here.",
            styled="<b>Participants.</b> Completely different repaired opening text with plenty of words here.",
        ),
    ]
    contents = PDFParser([page]).parse()
    assert "Participants" not in [s.header for s in contents.sections]

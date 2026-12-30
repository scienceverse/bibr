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


def _sections(regions: list[OcrRegionResult]) -> dict[str, str]:
    """Each heading with the text that stands under it."""
    parser = PDFParser([regions])
    contents = parser.parse()
    texts: dict[int, list[str]] = {}
    for entry in parser.assembler.entries:
        texts.setdefault(entry.section_id, []).append(entry.text)
    return {s.header: " ".join(texts.get(s.section_id, [])) for s in contents.sections}


def _paragraph(
    idx: int, tags: str, label: str, body: str, styled_body: str = ""
) -> OcrRegionResult:
    opening = "".join(f"<{tag}>" for tag in tags)
    closing = "".join(f"</{tag}>" for tag in reversed(tags))
    styled = f"{opening}{label}{closing} {styled_body or body}"
    return _region(idx, "text", f"{label} {body}", styled=styled)


def test_words_come_from_the_repaired_text_not_from_the_marked_up_copy() -> None:
    body = "All clinicians rated their self-rated depth of understanding twice."
    raw = "All clini\x02cians rated their self\x02rated depth of under\x02standing twice."
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "Methods"),
            _paragraph(2, "b", "Participants.", body, raw),
            _paragraph(3, "b", "2.1.1 Ratings (self\x02rated).", body, raw),
        ]
    )
    assert sections["Participants"] == body
    assert not any("\x02" in header for header in sections)


def test_a_label_in_the_same_type_opens_the_next_subsection() -> None:
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "Methods"),
            _paragraph(2, "b", "Participants.", "We recruited 240 adult volunteers online."),
            _paragraph(3, "bi", "Adults.", "They were between 18 and 60 years old."),
            _paragraph(4, "b", "Note.", "All ages are given in completed years."),
            _paragraph(5, "b", "Task and Procedure.", "Everyone completed three timed tasks."),
            _paragraph(6, "b", "Word Recall Task.", "Everyone then recalled twenty words."),
        ]
    )
    assert list(sections)[-3:] == ["Participants", "Task and Procedure", "Word Recall Task"]
    assert "between 18 and 60" in sections["Participants"]
    assert "completed years" in sections["Participants"]
    assert sections["Task and Procedure"] == "Everyone completed three timed tasks."


def test_a_label_outside_such_a_series_opens_no_subsection() -> None:
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "Methods"),
            _paragraph(2, "b", "Task and Procedure.", "Everyone completed three timed tasks."),
        ]
    )
    assert list(sections)[-1] == "Methods"


def test_a_long_numbered_label_opens_a_subsection() -> None:
    label = "3.1.3 H3 (willingness to seek help if information were publicly known)"
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "3 Results"),
            _paragraph(2, "b", f"{label}.", "Clinicians reported a slightly higher willingness."),
        ]
    )
    assert sections[label] == "Clinicians reported a slightly higher willingness."


def test_a_label_is_seen_after_a_paragraph_put_together_from_two_parts() -> None:
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "Methods"),
            _region(2, "text", "The whole session took about one hour, and all participants"),
            _region(3, "text", "were tested alone in a quiet room."),
            _paragraph(4, "b", "Apparatus.", "Everyone used a browser on their own computer."),
        ]
    )
    assert sections["Methods"].endswith("all participants were tested alone in a quiet room.")
    assert sections["Apparatus"] == "Everyone used a browser on their own computer."


def test_ocr_text_keeps_its_formulas_for_the_later_steps() -> None:
    region = _region(
        2, "text", "**Participants.** We tested *N* = 40 adults, as others did $^{12}$ before us."
    )
    sections = _sections(
        [
            _region(0, "doc_title", "A Study of Attention"),
            _region(1, "paragraph_title", "Methods"),
            region,
        ]
    )
    assert sections["Participants"].startswith("We tested *N* = 40 adults")
    assert "$^{12}$" in sections["Participants"]


async def test_a_label_lies_below_the_heading_it_stands_under() -> None:
    from bibr.pipeline.stages.post_parse import post_parse

    def heading(idx: int, text: str, size: float) -> OcrRegionResult:
        region = _region(idx, "paragraph_title", text)
        region.print_style = (size, 7, True, False)
        return region

    contents = PDFParser(
        [
            [
                heading(0, "Introduction", 14.0),
                heading(1, "Methods", 14.0),
                heading(2, "Participants", 12.0),
                _region(3, "text", "We recruited 240 adult volunteers online."),
                heading(4, "Measures", 12.0),
                _paragraph(5, "b", "Covariates.", "All covariates were reported by the adults."),
                _paragraph(6, "b", "Length of Stay.", "This was taken from the medical records."),
                heading(7, "Statistical analyses", 12.0),
                heading(8, "Results", 14.0),
                _paragraph(9, "b", "Manipulation check.", "The manipulation was successful again."),
            ]
        ]
    ).parse()
    await post_parse(contents=contents, file_name="x.pdf", file_hash="0" * 8, no_llm=True)
    headers = {section.section_id: section.header for section in contents.sections}
    places = {s.header: (s.level, headers.get(s.parent_section_id or 0)) for s in contents.sections}
    assert places["Measures"] == (2, "Methods")
    assert places["Covariates"] == (3, "Measures")
    assert places["Length of Stay"] == (3, "Measures")
    assert places["Statistical analyses"] == (2, "Methods")
    assert places["Manipulation check"] == (2, "Results")

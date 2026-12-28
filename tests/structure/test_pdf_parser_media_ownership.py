"""Frozen-layout regressions for caption ownership and multipart media."""

from __future__ import annotations

import time
from dataclasses import fields

import pytest


def _region(index, label, content="", bbox=None, image_b64=None):
    value = {
        "index": index,
        "label": label,
        "content": content,
        "bbox_2d": bbox,
    }
    if image_b64 is not None:
        value["image_b64"] = image_b64
    return value


def _parse(pages):
    from bibr.structure.pdf_parser import PDFParser

    return PDFParser(pages).parse()


def test_part_models_are_trailing_and_preserve_physical_payloads():
    from bibr.paper_contents import PaperFigure, PaperFigurePart, PaperTable, PaperTablePart

    assert [item.name for item in fields(PaperFigurePart)] == [
        "page_number",
        "bbox",
        "image_b64",
        "provenance",
    ]
    assert [item.name for item in fields(PaperTablePart)] == [
        "page_number",
        "bbox",
        "tbl_html",
        "df",
        "provenance",
        "doubtful",
    ]
    # Fields added later trail the positional ones, so positional construction
    # keeps working.
    assert [item.name for item in fields(PaperFigure)][-2:] == ["parts", "label"]
    assert [item.name for item in fields(PaperTable)][-2:] == ["parts", "label"]


def test_ord29_page_one_decoration_does_not_become_a_tenth_scholarly_figure():
    pages = [[] for _ in range(11)]
    pages[0] = [_region(2, "image", bbox=[82, 150, 205, 165])]
    pages[8] = [_region(0, "chart", bbox=[50, 100, 950, 800], image_b64="p9")]
    pages[9] = [
        _region(
            i,
            "chart",
            bbox=[
                50 + 450 * (i % 2),
                50 + 450 * (i // 2),
                480 + 450 * (i % 2),
                440 + 450 * (i // 2),
            ],
            image_b64=f"p10-{i}",
        )
        for i in range(4)
    ]
    pages[10] = [
        _region(
            i,
            "chart",
            bbox=[
                50 + 450 * (i % 2),
                50 + 450 * (i // 2),
                480 + 450 * (i % 2),
                440 + 450 * (i // 2),
            ],
            image_b64=f"p11-{i}",
        )
        for i in range(4)
    ]

    contents = _parse(pages)

    assert len(contents.figures) == 9
    assert [figure.figure_id for figure in contents.figures] == list(range(1, 10))
    assert [figure.parts[0].image_b64 for figure in contents.figures] == [
        "p9",
        "p10-0",
        "p10-1",
        "p10-2",
        "p10-3",
        "p11-0",
        "p11-1",
        "p11-2",
        "p11-3",
    ]


def test_ord121_containment_caption_variants_are_evidence_not_next_ownership():
    pages = [[] for _ in range(19)]
    pages[18] = [
        _region(1, "image", bbox=[325, 97, 835, 243], image_b64="figure-4"),
        _region(
            2,
            "figure_title",
            "Fig 4. Improved topology of full-bridge LLC converter. "
            "This is the improved equivalent main circuit.",
            bbox=[322, 253, 861, 266],
        ),
        _region(
            3,
            "figure_title",
            "Fig 4. Improved topology of full-bridge LLC converter. "
            "This is the improved equivalent main circuit.\n"
            "https://doi.org/10.1371/journal.pone.0205904.g004",
            bbox=[320, 252, 868, 286],
        ),
        _region(
            4,
            "figure_title",
            "https://doi.org/10.1371/journal.pone.0205904.g004",
            bbox=[322, 271, 579, 285],
        ),
        _region(7, "paragraph_title", "5. 1 Analysis on the steady state", [322, 405, 582, 422]),
        _region(10, "image", bbox=[323, 562, 835, 852], image_b64="figure-5"),
        _region(
            11,
            "figure_title",
            "Fig 5. Simplified equivalent model of MOSFET. This is the illustration of MOSFET.",
            bbox=[322, 864, 771, 878],
        ),
    ]

    contents = _parse(pages)

    assert len(contents.figures) == 2
    assert contents.figures[0].caption == (
        "Fig 4. Improved topology of full-bridge LLC converter. "
        "This is the improved equivalent main circuit."
    )
    assert contents.figures[1].caption == (
        "Fig 5. Simplified equivalent model of MOSFET. This is the illustration of MOSFET."
    )
    receipt = contents.caption_assignment_receipt
    assert receipt is not None
    assert [candidate.text for candidate in receipt.candidates] == [
        "Fig 4. Improved topology of full-bridge LLC converter. "
        "This is the improved equivalent main circuit.",
        "Fig 4. Improved topology of full-bridge LLC converter. "
        "This is the improved equivalent main circuit.\n"
        "https://doi.org/10.1371/journal.pone.0205904.g004",
        "https://doi.org/10.1371/journal.pone.0205904.g004",
        "Fig 5. Simplified equivalent model of MOSFET. This is the illustration of MOSFET.",
    ]
    duplicates = [item for item in receipt.assignments if item.object_id is None]
    assert len(duplicates) == 2
    assert all(
        any(reason.startswith("duplicate_of:") for reason in item.reasons) for item in duplicates
    )
    assert {issue.code for issue in contents.structure_validation_issues} == {
        "VAL_CAPTION_DUPLICATE"
    }
    duplicate_issue = contents.structure_validation_issues[0]
    assert duplicate_issue.message == "2 duplicate caption region(s) retained as evidence"
    assert duplicate_issue.count == 2
    assert len(duplicate_issue.evidence_ids) == 2

    from pathlib import Path

    from bibr.export import export_paper_to_json
    from bibr.input.file import InputFile, InputFormat
    from bibr.models import PaperMetadata
    from bibr.paper import Paper

    paper = Paper(
        input_file=InputFile(
            path=Path("/tmp/ord121.pdf"),
            file_hash="ord121",
            input_format=InputFormat(
                file_extension=".pdf",
                detected_mime_type="application/pdf",
                file_type="pdf",
            ),
        ),
        metadata=PaperMetadata(title="ord121", doi=""),
        contents=contents,
    )
    assert "VAL_CAPTION_DUPLICATE" in {issue.code for issue in paper.validation_issues}
    exported = export_paper_to_json(paper)
    assert "VAL_CAPTION_DUPLICATE" in {
        issue["code"] for issue in exported["extraction"]["validation"]["issues"]
    }


@pytest.mark.parametrize("conflict", [False, True])
def test_owned_caption_keeps_a_unique_printed_permalink_without_an_inline_span(conflict):
    from bibr.structure.pdf_parser import PDFParser

    caption = "Figure 1. Mean reaction times by condition."
    doi = "https://doi.org/10.1234/Results.F1"
    other = "https://doi.org/10.1234/Results.F2" if conflict else doi
    parser = PDFParser(
        [
            [
                _region(0, "chart", bbox=[100, 100, 900, 400], image_b64="fig"),
                _region(1, "figure_title", caption, bbox=[100, 410, 900, 440]),
                _region(2, "figure_title", caption + "\n" + doi, bbox=[100, 410, 900, 468]),
                _region(3, "figure_title", caption + "\n" + other, bbox=[100, 410, 900, 469]),
                _region(4, "figure_title", doi, bbox=[100, 444, 410, 468]),
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [])
    parser.create_content_sections(contents)
    assert contents.figures[0].caption == caption
    assert [s.text for s in contents.sentences] == [caption]
    assert [link.url for link in contents.links] == ([] if conflict else [doi])
    for link in contents.links:
        assert link.text_id == contents.sentences[0].text_id
        assert link.link_text is link.start is link.end is None


@pytest.mark.parametrize(
    ("left", "top", "keep"),
    [(100, 449, True), (100, 700, False), (615, 449, False)],
)
def test_standalone_permalink_requires_adjacent_aligned_caption(left, top, keep):
    from bibr.structure.pdf_parser import PDFParser

    caption = "Fig 2. Temperature measurements."
    doi = "https://doi.org/10.1234/Results.F2"
    parser = PDFParser(
        [
            [
                _region(0, "chart", bbox=[100, 100, 500, 400], image_b64="fig"),
                _region(1, "figure_title", caption, bbox=[100, 410, 500, 440]),
                _region(2, "figure_title", doi, bbox=[left, top, left + 300, top + 16]),
            ]
        ]
    )
    contents = parser.parse()
    parser.apply_segmentation(contents, [])
    parser.create_content_sections(contents)
    assert [s.text for s in contents.sentences] == [caption]
    assert [link.url for link in contents.links] == ([doi] if keep else [])


def test_caption_with_many_addresses_in_a_row_is_read_at_once():
    from bibr.structure.pdf_parser import PDFParser

    def seconds(repeats):
        caption = f"Figure 1. Boats, {'https://doi.org/10.1' * repeats} and rivers."
        parser = PDFParser(
            [
                [
                    _region(0, "chart", bbox=[100, 100, 500, 400], image_b64="fig"),
                    _region(1, "figure_title", caption, bbox=[100, 410, 500, 440]),
                ]
            ]
        )
        start = time.process_time()
        contents = parser.parse()
        parser.apply_segmentation(contents, [])
        parser.create_content_sections(contents)
        assert len(contents.figures) == 1
        return time.process_time() - start

    seconds(1)  # loads what the parser needs
    assert seconds(40) < 1


def test_doi_only_caption_does_not_bridge_different_explicit_figure_numbers():
    doi = "https://doi.org/10.1000/shared"
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 200], image_b64="alpha"),
                _region(1, "chart", bbox=[0, 220, 500, 320], image_b64="beta"),
                _region(
                    2,
                    "figure_title",
                    f"Figure 1. Alpha\n{doi}",
                    bbox=[0, 325, 500, 365],
                ),
                _region(3, "figure_title", doi, bbox=[0, 325, 500, 365]),
                _region(
                    4,
                    "figure_title",
                    f"Figure 2. Beta\n{doi}",
                    bbox=[0, 325, 500, 365],
                ),
            ]
        ]
    )

    assert contents.figures[0].caption == "Figure 1. Alpha"
    assert contents.figures[1].caption.startswith("Figure 2. Beta")
    receipt = contents.caption_assignment_receipt
    assignments = list(zip(receipt.candidates, receipt.assignments, strict=True))
    alpha_assignment = next(
        assignment for candidate, assignment in assignments if candidate.text.startswith("Figure 1")
    )
    beta_assignment = next(
        assignment for candidate, assignment in assignments if candidate.text.startswith("Figure 2")
    )
    doi_assignment = next(
        assignment for candidate, assignment in assignments if candidate.text == doi
    )
    assert alpha_assignment.object_id == "figure:1"
    assert beta_assignment.object_id == "figure:2"
    assert not any(reason.startswith("duplicate_of:") for reason in beta_assignment.reasons)
    assert doi_assignment.object_id is None
    assert any(reason.startswith("duplicate_of:") for reason in doi_assignment.reasons)
    duplicate_issue = next(
        issue
        for issue in contents.structure_validation_issues
        if issue.code == "VAL_CAPTION_DUPLICATE"
    )
    assert duplicate_issue.count == 1


def test_same_number_overlapping_prefix_caption_is_duplicate_evidence():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 300], image_b64="figure"),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Base caption",
                    bbox=[0, 305, 500, 345],
                ),
                _region(
                    2,
                    "figure_title",
                    "Figure 1. Base caption with additional detail",
                    bbox=[0, 305, 500, 345],
                ),
            ]
        ]
    )

    assert contents.figures[0].caption == "Figure 1. Base caption with additional detail"
    receipt = contents.caption_assignment_receipt
    assignments = {
        candidate.text: assignment
        for candidate, assignment in zip(receipt.candidates, receipt.assignments, strict=True)
    }
    canonical = assignments["Figure 1. Base caption with additional detail"]
    duplicate = assignments["Figure 1. Base caption"]
    assert canonical.object_id == "figure:1"
    assert duplicate.object_id is None
    assert f"duplicate_of:{canonical.caption_id}" in duplicate.reasons
    assert "target_contention" not in duplicate.reasons


def test_ord237_rotated_continued_table_groups_before_caption_contention():
    pages = [[] for _ in range(5)]
    pages[3] = [
        _region(
            2,
            "figure_title",
            "Table 1 | Overview of subdomains showing the number of academic studies and "
            "grey literature sources reviewed",
            bbox=[70, 334, 90, 936],
        ),
        _region(
            3,
            "table",
            "| Domain | Sub-domain | Definition | Academic indicators |\n"
            "|---|---|---|---|\n| Monitoring | Governance | First | 10 |",
            bbox=[73, 56, 930, 932],
        ),
    ]
    pages[4] = [
        _region(
            2,
            "figure_title",
            "Table 1 (continued) | Overview of subdomains showing the number of academic "
            "studies and grey literature sources reviewed",
            bbox=[70, 273, 90, 937],
        ),
        _region(
            3,
            "table",
            "| Domain | Sub-domain | Definition | Academic indicators |\n"
            "|---|---|---|---|\n| Action | Equity | Second | 20 |",
            bbox=[73, 59, 720, 933],
        ),
    ]

    contents = _parse(pages)

    assert len(contents.tables) == 1
    table = contents.tables[0]
    assert table.caption == (
        "Table 1 | Overview of subdomains showing the number of academic studies and "
        "grey literature sources reviewed"
    )
    assert len(table.parts) == 2
    assert table.contents == [
        ["Domain", "Sub-domain", "Definition", "Academic indicators"],
        ["Monitoring", "Governance", "First", "10"],
        ["Action", "Equity", "Second", "20"],
    ]
    assert [part.page_number for part in table.parts] == [4, 5]
    continued = next(
        item
        for item in contents.caption_assignment_receipt.assignments
        if "(continued)"
        in next(
            candidate.text
            for candidate in contents.caption_assignment_receipt.candidates
            if candidate.caption_id == item.caption_id
        )
    )
    assert continued.object_id == "table:1"
    assert "continuation_evidence" in continued.reasons


def test_continued_html_table_keeps_each_pages_source_markup():
    """A table continued across pages exports the printed HTML of each piece,
    not a re-render of the merged frame, which drops rowspans and adds
    ``class="dataframe"`` noise."""
    first = (
        "<table><tr><th>Domain</th><th>Score</th></tr>"
        '<tr><td rowspan="2">Monitoring</td><td>10</td></tr><tr><td>11</td></tr></table>'
    )
    second = (
        "<table><tr><th>Domain</th><th>Score</th></tr><tr><td>Action</td><td>20</td></tr></table>"
    )
    pages = [[] for _ in range(2)]
    pages[0] = [
        _region(1, "figure_title", "Table 1 | Scores", bbox=[70, 60, 900, 80]),
        _region(2, "table", first, bbox=[70, 100, 930, 900]),
    ]
    pages[1] = [
        _region(1, "figure_title", "Table 1 (continued) | Scores", bbox=[70, 60, 900, 80]),
        _region(2, "table", second, bbox=[70, 100, 930, 600]),
    ]

    (table,) = _parse(pages).tables

    assert len(table.parts) == 2
    assert table.parts[0].tbl_html == first
    assert table.parts[1].tbl_html == second
    assert table.tbl_html == f"{first}\n{second}"
    assert table.tbl_html.count("<table") == 2
    assert 'rowspan="2"' in table.tbl_html
    assert "Action" in table.tbl_html and "20" in table.tbl_html
    assert table.contents == [
        ["Domain", "Score"],
        ["Monitoring", "10"],
        ["Monitoring", "11"],
        ["Action", "20"],
    ]
    assert "dataframe" not in table.tbl_html


def test_unlabelled_explicit_continuation_groups_only_with_compatible_previous_table():
    contents = _parse(
        [
            [
                _region(0, "figure_title", "Table 7. Values", bbox=[0, 10, 500, 40]),
                _region(1, "table", "| A | B |\n|---|---|\n| 1 | 2 |", bbox=[0, 50, 500, 900]),
            ],
            [
                _region(0, "figure_title", "Table continued", bbox=[0, 10, 500, 40]),
                _region(1, "table", "| A | B |\n|---|---|\n| 3 | 4 |", bbox=[0, 50, 500, 900]),
            ],
        ]
    )

    assert len(contents.tables) == 1
    assert len(contents.tables[0].parts) == 2
    assert contents.tables[0].caption == "Table 7. Values"


@pytest.mark.parametrize(
    "second_caption",
    ["Table 7. Values", "Table 7 (continued). Values", "Table continued"],
)
def test_table_continuation_evidence_does_not_cross_section_heading(second_caption):
    contents = _parse(
        [
            [
                _region(0, "figure_title", "Table 7. Values", bbox=[0, 10, 500, 40]),
                _region(1, "table", "| A | B |\n|---|---|\n| 1 | 2 |", bbox=[0, 50, 500, 900]),
            ],
            [
                _region(0, "paragraph_title", "Results", bbox=[0, 10, 500, 40]),
                _region(1, "figure_title", second_caption, bbox=[0, 50, 500, 80]),
                _region(2, "table", "| A | B |\n|---|---|\n| 3 | 4 |", bbox=[0, 90, 500, 900]),
            ],
        ]
    )

    assert len(contents.tables) == 2
    assert [[part.page_number for part in table.parts] for table in contents.tables] == [
        [1],
        [2],
    ]


def test_short_figure_title_near_one_figure_is_a_receipted_caption():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[100, 100, 900, 600], image_b64="figure"),
                _region(
                    1,
                    "figure_title",
                    "Mean values by group",
                    bbox=[150, 620, 850, 650],
                ),
            ]
        ]
    )

    assert contents.figures[0].caption == "Mean values by group"
    receipt = contents.caption_assignment_receipt
    assert [candidate.text for candidate in receipt.candidates] == ["Mean values by group"]
    assert receipt.assignments[0].object_id == "figure:1"


def test_ord337_bounded_panel_sequence_groups_seven_parts_and_receipts_every_title():
    pages = [[] for _ in range(17)]
    pages[13] = [
        _region(1, "chart", bbox=[268, 82, 830, 349], image_b64="part-1"),
        _region(2, "figure_title", "Overall", bbox=[303, 366, 353, 380]),
        _region(3, "chart", bbox=[271, 406, 823, 678], image_b64="part-2"),
        _region(4, "figure_title", "All, by race", bbox=[303, 699, 377, 714]),
    ]
    pages[14] = [
        _region(1, "chart", bbox=[297, 83, 834, 346], image_b64="part-3"),
        _region(
            2,
            "figure_title",
            "All by College Degree",
            bbox=[292, 367, 434, 384],
        ),
        _region(3, "chart", bbox=[265, 400, 829, 683], image_b64="part-4"),
        _region(
            4,
            "figure_title",
            "Whites, by college graduation",
            bbox=[292, 697, 482, 714],
        ),
    ]
    pages[15] = [
        _region(1, "chart", bbox=[264, 79, 823, 355], image_b64="part-5"),
        _region(
            2,
            "figure_title",
            "Blacks, by college graduation",
            bbox=[283, 369, 471, 385],
        ),
        _region(3, "chart", bbox=[264, 402, 832, 683], image_b64="part-6"),
        _region(
            4,
            "figure_title",
            "No college degree, by race",
            bbox=[283, 697, 453, 713],
        ),
    ]
    pages[16] = [
        _region(
            1,
            "figure_title",
            "One Minus Survival Functions",
            bbox=[468, 77, 716, 96],
        ),
        _region(2, "chart", bbox=[156, 91, 949, 468], image_b64="part-7"),
        _region(
            4,
            "figure_title",
            "Figure 1.\nTime to Retire Over the Course of Follow Up (30 Years) by Race and "
            "College Graduation",
            bbox=[239, 539, 834, 573],
        ),
    ]

    contents = _parse(pages)

    assert len(contents.figures) == 1
    figure = contents.figures[0]
    assert figure.caption == (
        "Figure 1.\nTime to Retire Over the Course of Follow Up (30 Years) by Race and "
        "College Graduation"
    )
    assert len(figure.parts) == 7
    assert [part.image_b64 for part in figure.parts] == [f"part-{index}" for index in range(1, 8)]
    receipt = contents.caption_assignment_receipt
    assert [candidate.text for candidate in receipt.candidates] == [
        "Overall",
        "All, by race",
        "All by College Degree",
        "Whites, by college graduation",
        "Blacks, by college graduation",
        "No college degree, by race",
        "One Minus Survival Functions",
        "Figure 1.\nTime to Retire Over the Course of Follow Up (30 Years) by Race and "
        "College Graduation",
    ]
    panel_assignments = [item for item in receipt.assignments if "panel_evidence" in item.reasons]
    assert len(panel_assignments) == 7
    assert {item.object_id for item in panel_assignments} == {"figure:1"}
    assignment = next(
        item
        for item in receipt.assignments
        if item.object_id == "figure:1" and "panel_evidence" not in item.reasons
    )
    assert "panel_evidence:7" in assignment.reasons


def test_subsequent_explicit_figure_caption_fences_panel_group():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 200], image_b64="p1"),
                _region(1, "figure_title", "(a)", bbox=[0, 205, 500, 225]),
                _region(2, "chart", bbox=[0, 230, 500, 330], image_b64="p2"),
                _region(3, "figure_title", "(b)", bbox=[0, 335, 500, 355]),
                _region(4, "chart", bbox=[0, 360, 500, 460], image_b64="next"),
                _region(5, "figure_title", "Next plot", bbox=[0, 465, 500, 485]),
                _region(6, "figure_title", "Figure 1. Combined", bbox=[0, 490, 500, 510]),
                _region(7, "figure_title", "Figure 2. Separate", bbox=[0, 515, 500, 535]),
            ]
        ]
    )

    assert len(contents.figures) == 2
    assert [[part.image_b64 for part in figure.parts] for figure in contents.figures] == [
        ["p1", "p2"],
        ["next"],
    ]
    assert [figure.caption for figure in contents.figures] == [
        "Figure 1. Combined",
        "Figure 2. Separate",
    ]
    receipt = contents.caption_assignment_receipt
    assignments = {
        candidate.text: assignment
        for candidate, assignment in zip(receipt.candidates, receipt.assignments, strict=True)
    }
    assert assignments["(a)"].object_id == "figure:1"
    assert assignments["(b)"].object_id == "figure:1"
    assert "panel_evidence" in assignments["(a)"].reasons
    assert "panel_evidence" in assignments["(b)"].reasons
    assert assignments["Next plot"].object_id == "figure:2"
    assert "panel_evidence" not in assignments["Next plot"].reasons
    assert assignments["Figure 1. Combined"].object_id == "figure:1"
    assert assignments["Figure 2. Separate"].object_id == "figure:2"


def test_future_explicit_owner_skips_panel_group_when_only_one_member_would_remain():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 200], image_b64="p1"),
                _region(1, "figure_title", "First plot", bbox=[0, 205, 500, 225]),
                _region(2, "chart", bbox=[0, 230, 500, 330], image_b64="next"),
                _region(3, "figure_title", "Next plot", bbox=[0, 335, 500, 355]),
                _region(4, "figure_title", "Figure 1. First", bbox=[0, 360, 500, 380]),
                _region(5, "figure_title", "Figure 2. Separate", bbox=[0, 385, 500, 405]),
            ]
        ]
    )

    assert len(contents.figures) == 2
    assert [[part.image_b64 for part in figure.parts] for figure in contents.figures] == [
        ["p1"],
        ["next"],
    ]
    assert [figure.caption for figure in contents.figures] == [
        "Figure 1. First",
        "Figure 2. Separate",
    ]
    assignments = {
        candidate.text: assignment
        for candidate, assignment in zip(
            contents.caption_assignment_receipt.candidates,
            contents.caption_assignment_receipt.assignments,
            strict=True,
        )
    }
    assert assignments["Figure 1. First"].object_id == "figure:1"
    assert assignments["Figure 2. Separate"].object_id == "figure:2"


def test_future_explicit_owner_on_adjacent_page_fences_panel_group():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 300], image_b64="p1"),
                _region(1, "figure_title", "(a)", bbox=[0, 305, 500, 325]),
            ],
            [
                _region(0, "chart", bbox=[0, 100, 500, 300], image_b64="p2"),
                _region(1, "figure_title", "(b)", bbox=[0, 305, 500, 325]),
            ],
            [
                _region(0, "chart", bbox=[0, 100, 500, 300], image_b64="next"),
                _region(1, "figure_title", "Next plot", bbox=[0, 305, 500, 325]),
                _region(2, "figure_title", "Figure 1. Combined", bbox=[0, 330, 500, 350]),
            ],
            [
                _region(0, "figure_title", "Figure 2. Separate", bbox=[0, 10, 500, 30]),
            ],
        ]
    )

    assert len(contents.figures) == 2
    assert [[part.image_b64 for part in figure.parts] for figure in contents.figures] == [
        ["p1", "p2"],
        ["next"],
    ]
    assert [figure.caption for figure in contents.figures] == [
        "Figure 1. Combined",
        "Figure 2. Separate",
    ]


@pytest.mark.parametrize("decoration_count", [2, 4], ids=["ord121-shape", "ord343-shape"])
def test_printed_figure_id_reconciles_receipt_xref_and_content_section(decoration_count):
    from bibr.paper_contents import PaperSentence
    from bibr.structure.pdf_parser import PDFParser
    from bibr.structure.xref_utils import detect_xrefs

    decorations = [
        _region(
            index,
            "chart",
            bbox=[0, 50 + index * 100, 500, 130 + index * 100],
            image_b64=f"decoration-{index}",
        )
        for index in range(decoration_count)
    ]
    parser = PDFParser(
        [
            decorations,
            [
                _region(0, "chart", bbox=[0, 100, 500, 300], image_b64="printed-figure-1"),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Actual result",
                    bbox=[0, 305, 500, 345],
                ),
            ],
        ]
    )
    contents = parser.parse()

    # Floats stay in document order (not resorted by printed id): the
    # uncaptioned decorations precede the printed figure.
    assert [figure.figure_id for figure in contents.figures] == list(
        range(2, decoration_count + 2)
    ) + [1]
    printed_figure = next(figure for figure in contents.figures if figure.figure_id == 1)
    assert printed_figure.figure_id == 1
    assert printed_figure.image_b64 == "printed-figure-1"
    assert printed_figure.parts[0].image_b64 == "printed-figure-1"
    assignment = next(
        item
        for item in contents.caption_assignment_receipt.assignments
        if item.caption_id == contents.caption_assignment_receipt.candidates[-1].caption_id
    )
    assert assignment.object_id == "figure:1"

    sentence = PaperSentence(
        text_id=1,
        text="See Figure 1.",
        section_id=0,
        paragraph_id=1,
    )
    assert [
        (xref.xref_type, xref.xref_id) for xref in detect_xrefs([sentence], [], contents.figures)
    ] == [("figure", 1)]

    parser.create_content_sections(contents)
    printed_section = next(
        section for section in contents.sections if section.section_id == printed_figure.section_id
    )
    assert printed_section.header == "Figure 1"


def test_printed_roman_table_id_reconciles_receipt_xref_and_content_section():
    from bibr.paper_contents import PaperSentence
    from bibr.structure.pdf_parser import PDFParser
    from bibr.structure.xref_utils import detect_xrefs

    table = "| A |\n|---|\n| 1 |"
    parser = PDFParser(
        [
            [
                _region(0, "table", table, bbox=[0, 100, 500, 300]),
                _region(1, "table", table, bbox=[0, 400, 500, 600]),
            ],
            [
                _region(0, "figure_title", "TABLE I. Values", bbox=[0, 10, 500, 40]),
                _region(1, "table", table, bbox=[0, 50, 500, 500]),
            ],
        ]
    )
    contents = parser.parse()

    # Floats stay in document order (not resorted by printed id): the two
    # uncaptioned tables precede the printed TABLE I.
    assert [item.table_id for item in contents.tables] == [2, 3, 1]
    printed_table = next(item for item in contents.tables if item.table_id == 1)
    assert printed_table.caption == "TABLE I. Values"
    assert printed_table.parts[0].page_number == 2
    assignment = next(
        item
        for item in contents.caption_assignment_receipt.assignments
        if item.caption_id == contents.caption_assignment_receipt.candidates[-1].caption_id
    )
    assert assignment.object_id == "table:1"

    # Mentions resolve by the printed label, which is a string: "Table I"
    # finds it, an arabic "Table 1" names no printed table.
    assert printed_table.label == "I"
    sentence = PaperSentence(
        text_id=1, text="See Table I, not Table 1.", section_id=0, paragraph_id=1
    )
    assert [
        (xref.xref_type, xref.xref_id) for xref in detect_xrefs([sentence], contents.tables, [])
    ] == [("table", 1), ("table", 0)]

    parser.create_content_sections(contents)
    printed_section = next(
        section for section in contents.sections if section.section_id == printed_table.section_id
    )
    assert printed_section.header == "Table 1"


def test_duplicate_printed_figure_ids_warn_without_colliding():
    contents = _parse(
        [
            [
                _region(0, "chart", bbox=[0, 100, 500, 200], image_b64="alpha"),
                _region(1, "figure_title", "Figure 1. Alpha", bbox=[0, 205, 500, 225]),
                _region(2, "chart", bbox=[0, 300, 500, 400], image_b64="beta"),
                _region(3, "figure_title", "Figure 1. Beta", bbox=[0, 405, 500, 425]),
            ]
        ]
    )

    assert [figure.figure_id for figure in contents.figures] == [2, 3]
    assert len({figure.figure_id for figure in contents.figures}) == 2
    assert {
        assignment.object_id
        for assignment in contents.caption_assignment_receipt.assignments
        if assignment.object_id is not None
    } == {"figure:2", "figure:3"}
    conflict = next(
        issue
        for issue in contents.structure_validation_issues
        if issue.code == "VAL_MEDIA_ID_CONFLICT"
    )
    assert conflict.count == 2


def test_panel_grouping_does_not_merge_unrelated_distant_pages():
    pages = [[] for _ in range(30)]
    pages[0] = [
        _region(0, "chart", bbox=[100, 100, 900, 600], image_b64="unrelated"),
        _region(1, "figure_title", "Mean values by group", bbox=[150, 620, 850, 650]),
    ]
    pages[29] = [
        _region(0, "chart", bbox=[100, 100, 900, 600], image_b64="target"),
        _region(1, "figure_title", "Overall", bbox=[150, 620, 850, 650]),
        _region(2, "figure_title", "Figure 1. Target", bbox=[150, 670, 850, 700]),
    ]

    contents = _parse(pages)

    assert len(contents.figures) == 2
    # Floats stay in document order (not resorted by printed id): the
    # unrelated page-1 figure precedes the printed Figure 1.
    assert [figure.figure_id for figure in contents.figures] == [2, 1]
    by_id = {figure.figure_id: figure for figure in contents.figures}
    assert [part.image_b64 for part in by_id[2].parts] == ["unrelated"]
    assert [part.image_b64 for part in by_id[1].parts] == ["target"]
    assert by_id[1].caption == "Figure 1. Target"


def test_ord343_exact_split_labels_and_bare_continuations_form_three_tables():
    pages = [[] for _ in range(25)]
    pages[20] = [
        _region(1, "vision_footnote", "TABLE I.", bbox=[90, 440, 107, 491]),
        _region(
            2,
            "figure_title",
            "The Social Determinants of Health Factors Used in the Study",
            bbox=[119, 543, 139, 857],
        ),
        _region(
            3,
            "table",
            "| Variable | Frequency | Percentage |\n|---|---|---|\n| Sex | 29 | 100% |",
            bbox=[155, 245, 844, 857],
        ),
    ]
    pages[21] = [
        _region(
            1,
            "table",
            "| Variable | Frequency | Percentage |\n|---|---|---|\n| Internet | 11 | 37.9% |",
            bbox=[90, 74, 289, 683],
        ),
    ]
    pages[22] = [
        _region(1, "vision_footnote", "TABLE II.", bbox=[90, 439, 107, 492]),
        _region(
            2,
            "figure_title",
            "The Correlational Relationship of Social Determinants of Health on Psychological "
            "Distress of Students in Online Learning",
            bbox=[118, 233, 141, 858],
        ),
        _region(
            3,
            "table",
            "| Variable | Readiness for Online Learning | Psychological Distress |\n"
            "|---|---|---|\n| Sex | -.13 | .17 |",
            bbox=[155, 419, 456, 856],
        ),
        _region(4, "figure_title", "p < .05", bbox=[469, 820, 488, 854]),
    ]
    pages[23] = [
        _region(1, "figure_title", "Table III.", bbox=[91, 440, 107, 490]),
        _region(
            2,
            "figure_title",
            "Sample Curriculum Elements of Health Psychology",
            bbox=[119, 590, 139, 857],
        ),
        _region(
            3,
            "table",
            "| Subject Courses | Expected Student Outcomes | Teacher |\n"
            "|---|---|---|\n| A. Bio-Behavioral Science | Knowledge Base | Refresher |",
            bbox=[155, 76, 828, 856],
        ),
    ]
    pages[24] = [
        _region(1, "figure_title", "Author Manuscript", bbox=[31, 345, 52, 474]),
        _region(2, "figure_title", "Author Manuscript", bbox=[31, 559, 53, 687]),
        _region(
            3,
            "table",
            "| Subject Courses | Expected Student Outcomes | Teacher |\n"
            "|---|---|---|\n| D. Research | Scholarship | Thesis |",
            bbox=[87, 76, 267, 853],
        ),
    ]

    contents = _parse(pages)

    assert len(contents.tables) == 3
    assert [len(table.parts) for table in contents.tables] == [2, 1, 2]
    assert [[part.page_number for part in table.parts] for table in contents.tables] == [
        [21, 22],
        [23],
        [24, 25],
    ]
    assert [table.caption for table in contents.tables] == [
        "TABLE I. The Social Determinants of Health Factors Used in the Study",
        "TABLE II. The Correlational Relationship of Social Determinants of Health on "
        "Psychological Distress of Students in Online Learning",
        "Table III. Sample Curriculum Elements of Health Psychology",
    ]
    assert all("Author Manuscript" not in (table.caption or "") for table in contents.tables)
    receipt = contents.caption_assignment_receipt
    assert [candidate.text for candidate in receipt.candidates] == [
        "TABLE I.",
        "The Social Determinants of Health Factors Used in the Study",
        "TABLE II.",
        "The Correlational Relationship of Social Determinants of Health on Psychological "
        "Distress of Students in Online Learning",
        "p < .05",
        "Table III.",
        "Sample Curriculum Elements of Health Psychology",
        "Author Manuscript",
        "Author Manuscript",
    ]
    manuscript_assignments = [
        assignment
        for assignment, candidate in zip(receipt.assignments, receipt.candidates, strict=True)
        if candidate.text == "Author Manuscript"
    ]
    assert all(
        item.object_id is None and "publisher_noise" in item.reasons
        for item in manuscript_assignments
    )


def test_missing_bbox_caption_abstains_in_parser_and_emits_typed_issue():
    contents = _parse(
        [
            [
                _region(0, "image", bbox=None, image_b64="one"),
                _region(1, "image", bbox=None, image_b64="two"),
                _region(2, "figure_title", "Figure 1. Ambiguous", bbox=None),
            ]
        ]
    )

    assert len(contents.figures) == 2
    assert all(figure.caption is None for figure in contents.figures)
    assert {issue.code for issue in contents.structure_validation_issues} == {
        "VAL_CAPTION_OWNERSHIP"
    }


def test_paper_post_init_deduplicates_repeated_internal_structure_issues():
    from pathlib import Path

    from bibr.input.file import InputFile, InputFormat
    from bibr.models import PaperMetadata
    from bibr.paper import Paper

    contents = _parse(
        [[_region(0, "figure_title", "Figure 1. Missing target", bbox=[0, 0, 500, 30])]]
    )
    issue = contents.structure_validation_issues[0]
    contents.structure_validation_issues.append(issue)

    paper = Paper(
        input_file=InputFile(
            path=Path("/tmp/repeated-issue.pdf"),
            file_hash="repeated-issue",
            input_format=InputFormat(
                file_extension=".pdf",
                detected_mime_type="application/pdf",
                file_type="pdf",
            ),
        ),
        metadata=PaperMetadata(title="Repeated issue", doi=""),
        contents=contents,
    )

    assert paper.validation_issues == [issue]


def test_bare_table_label_exemption_does_not_cross_multiple_heading_boundaries():
    contents = _parse(
        [
            [
                _region(0, "paragraph_title", "Table 1", bbox=[0, 10, 500, 40]),
                _region(1, "paragraph_title", "Methods", bbox=[0, 50, 500, 80]),
                _region(2, "paragraph_title", "Results", bbox=[0, 90, 500, 120]),
                _region(3, "table", "| A |\n|---|\n| 1 |", bbox=[0, 130, 500, 800]),
            ]
        ]
    )

    assert contents.tables[0].caption is None


def test_confirmed_table_caption_deduplicated_away_does_not_raise():
    """The confirmed owner id is recorded at parse time.

    De-duplication elects a canonical purely by text length and source index,
    with no awareness of which cluster member holds the confirmed bare-table
    label, so the recorded id can be absent from the post-dedup candidates.
    Indexing the lookup with it raised KeyError, which ParseSegmentStage
    reported as parse_failed — dropping the whole paper.
    """
    import pandas as pd

    from bibr.paper_contents import PaperTable
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(json_result=[])
    table = PaperTable(table_id=1, df=pd.DataFrame({"a": [1]}), tbl_html="<table/>", section_id=1)
    parser.tables = [table]
    parser._table_source_indices[id(table)] = 0
    parser._confirmed_table_caption_owners["caption:2"] = id(table)

    # "caption:2" lost the canonical vote, so it is not among the actives.
    parser._group_continuation_tables([])

    assert table.caption is None


def _body_sentence_texts(parser, contents):
    """Segment with identity splits and return non-float body sentence texts."""
    parser.apply_segmentation(
        contents,
        [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation],
    )
    parser.create_content_sections(contents)
    float_sections = {
        section.section_id
        for section in contents.sections
        if getattr(section, "synthetic_kind", None) in {"figure", "table"}
    }
    return [s.text for s in contents.sentences if s.section_id not in float_sections]


def test_duplicate_caption_copy_is_not_replayed_as_body():
    """An owned canonical's near-duplicate (trailing period) stays out of the body."""
    from bibr.structure.pdf_parser import PDFParser

    bbox = [100, 500, 900, 560]
    parser = PDFParser(
        [
            [
                _region(0, "chart", bbox=[100, 100, 900, 400], image_b64="fig"),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=bbox,
                ),
                _region(
                    2,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition",
                    bbox=bbox,
                ),
                _region(3, "text", "The effect was large.", bbox=[100, 600, 900, 650]),
            ]
        ]
    )
    contents = parser.parse()

    assert contents.figures[0].caption == "Figure 1. Mean reaction times by condition."
    body = _body_sentence_texts(parser, contents)
    assert "The effect was large." in body
    assert not [text for text in body if "Mean reaction times" in text]


def test_unowned_duplicate_caption_replays_exactly_once():
    """With no figure to own either copy, the canonical replays once, not twice."""
    from bibr.structure.pdf_parser import PDFParser

    bbox = [100, 500, 900, 560]
    parser = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=bbox,
                ),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=bbox,
                ),
                _region(2, "text", "The effect was large.", bbox=[100, 600, 900, 650]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert body.count("Figure 1. Mean reaction times by condition.") == 1


def test_unowned_canonical_caption_still_replays():
    """Guard: a single unowned caption is still rescued as body text."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=[100, 500, 900, 560],
                ),
                _region(1, "text", "The effect was large.", bbox=[100, 600, 900, 650]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert "Figure 1. Mean reaction times by condition." in body


def test_replayed_caption_keeps_reading_order():
    """An unowned caption replays where printed, not after the References."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "paragraph_title", "Results", bbox=[100, 80, 900, 110]),
                _region(1, "text", "The effect was large.", bbox=[100, 200, 900, 250]),
                _region(2, "text", "We then examined moderators.", bbox=[100, 260, 900, 310]),
            ],
            [
                _region(0, "paragraph_title", "Discussion", bbox=[100, 80, 900, 110]),
                _region(
                    1,
                    "text",
                    "These findings replicate prior work.",
                    bbox=[100, 200, 900, 250],
                ),
            ],
            [
                _region(
                    0,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=[100, 200, 900, 260],
                ),
                _region(
                    1,
                    "reference_content",
                    "Smith, J. (2020). A paper.",
                    bbox=[100, 300, 900, 350],
                ),
            ],
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    caption_pos = body.index("Figure 1. Mean reaction times by condition.")
    refs_pos = body.index("Smith, J. (2020). A paper.")
    assert caption_pos < refs_pos
    caption_sent = next(s for s in contents.sentences if "Mean reaction times" in s.text)
    refs_sent = next(s for s in contents.sentences if "Smith, J." in s.text)
    assert caption_sent.text_id < refs_sent.text_id


def test_replay_ahead_of_footnote_shifts_its_anchor():
    """A replay inserted before a footnote moves the footnote's deferred index."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "text", "First sentence here.", bbox=[100, 200, 900, 250]),
                _region(
                    0,
                    "figure_title",
                    "Figure 1. Something unowned.",
                    bbox=[100, 300, 900, 340],
                ),
                _region(0, "footnote", "1 A note.", bbox=[100, 850, 900, 900]),
            ],
        ]
    )
    contents = parser.parse()

    (record,) = list(parser._footnotes)
    assert record[3] == 2
    parser.apply_segmentation(
        contents,
        [[entry.text] for entry in parser.assembler.entries if entry.needs_segmentation],
    )
    parser.create_content_sections(contents)
    caption_sent = next(s for s in contents.sentences if "Something unowned" in s.text)
    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    assert len(foot_xrefs) == 1
    assert foot_xrefs[0].text_id == caption_sent.text_id


def test_footnote_captured_before_a_next_page_caption_keeps_its_anchor():
    """A page-bottom note and a caption replayed from the next page can share
    a deferred position (both after a pending paragraph). The note was
    captured first, so the replay must not shift it past the caption: its
    anchor stays on the note's page instead of the next page's caption."""
    import re

    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "doc_title", "A Study of Things", bbox=[100, 60, 900, 90]),
                _region(1, "paragraph_title", "Method", bbox=[100, 300, 900, 320]),
                _region(
                    2,
                    "text",
                    "We sampled students. Participants were recruited from the local "
                    "university and they",
                    bbox=[100, 330, 900, 860],
                ),
                _region(3, "footnote", "1 Data source: survey office.", bbox=[100, 880, 900, 920]),
            ],
            [
                _region(
                    0,
                    "figure_title",
                    "Summary statistics for the sample by wave and group.",
                    bbox=[100, 60, 900, 90],
                ),
                _region(
                    1,
                    "text",
                    "Results were robust. We report them next.",
                    bbox=[100, 420, 900, 700],
                ),
            ],
        ]
    )
    contents = parser.parse()
    split = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    parser.apply_segmentation(
        contents, [split.split(text) for text in parser.assembler.segmentable_texts]
    )
    parser.create_content_sections(contents)

    caption = next(s for s in contents.sentences if s.text.startswith("Summary statistics"))
    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    assert len(foot_xrefs) == 1
    anchor = next(s for s in contents.sentences if s.text_id == foot_xrefs[0].text_id)
    assert anchor.text_id < caption.text_id
    assert anchor.page_number == 1
    assert anchor.text.startswith("Participants were recruited")


def test_footnote_captured_before_a_same_page_caption_keeps_its_anchor():
    """The tie also arises on one page (note, then caption, below a paragraph
    that continues overleaf); the page limit cannot tell them apart there,
    so capture order must."""
    import re

    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "paragraph_title", "Method", bbox=[100, 100, 900, 130]),
                _region(
                    1,
                    "text",
                    "We sampled students. Participants were recruited from the local "
                    "university and they",
                    bbox=[100, 200, 900, 700],
                ),
                _region(2, "footnote", "1 Data source: survey office.", bbox=[100, 800, 900, 830]),
                _region(
                    3,
                    "figure_title",
                    "Summary statistics for the sample by wave and group.",
                    bbox=[100, 850, 900, 880],
                ),
            ],
            [
                _region(
                    0,
                    "text",
                    "completed the survey online. Data were cleaned.",
                    bbox=[100, 100, 900, 300],
                ),
                _region(
                    1,
                    "text",
                    "Results were robust. We report them next.",
                    bbox=[100, 400, 900, 600],
                ),
            ],
        ]
    )
    contents = parser.parse()
    split = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    parser.apply_segmentation(
        contents, [split.split(text) for text in parser.assembler.segmentable_texts]
    )
    parser.create_content_sections(contents)

    foot_xrefs = [x for x in contents.xrefs if x.xref_type == "foot"]
    assert len(foot_xrefs) == 1
    anchor = next(s for s in contents.sentences if s.text_id == foot_xrefs[0].text_id)
    assert anchor.page_number == 1
    assert anchor.text.startswith("Participants were recruited")


def test_duplicated_bare_table_label_still_composes_with_fragment():
    """Two overlapping 'Table 2' regions plus a fragment compose one caption.

    The confirmed label is the non-canonical duplicate, so ownership keyed
    by the parse-time id must be re-keyed through the dedup canonical.
    """
    table = "| Group | Mean |\n|---|---|\n| A | 1.0 |"
    contents = _parse(
        [
            [
                _region(0, "figure_title", "Table 2", bbox=[100, 100, 900, 120]),
                _region(1, "figure_title", "Table 2", bbox=[100, 100, 900, 121]),
                _region(
                    2,
                    "text",
                    "Descriptive statistics by group",
                    bbox=[100, 140, 900, 170],
                ),
                _region(3, "table", table, bbox=[100, 200, 900, 500]),
            ]
        ]
    )

    assert len(contents.tables) == 1
    assert contents.tables[0].caption == "Table 2 Descriptive statistics by group"
    fragment_assignment = next(
        item
        for item in contents.caption_assignment_receipt.assignments
        if item.caption_id == "caption:3"
    )
    assert fragment_assignment.object_id == "table:2"


def test_single_bare_table_label_composes_with_fragment():
    """Guard: the unduplicated label/fragment composition still works."""
    table = "| Group | Mean |\n|---|---|\n| A | 1.0 |"
    contents = _parse(
        [
            [
                _region(0, "figure_title", "Table 2", bbox=[100, 100, 900, 120]),
                _region(
                    1,
                    "text",
                    "Descriptive statistics by group",
                    bbox=[100, 140, 900, 170],
                ),
                _region(2, "table", table, bbox=[100, 200, 900, 500]),
            ]
        ]
    )

    assert len(contents.tables) == 1
    assert contents.tables[0].caption == "Table 2 Descriptive statistics by group"


def test_dotted_table_labels_do_not_conflict_and_keep_document_order():
    """'Table 3.1'/'Table 3.2' reserve no id, warn nothing, and stay in order."""
    from bibr.structure.pdf_parser import PDFParser

    table = "| Group | Mean |\n|---|---|\n| A | 1.0 |"
    pages = [
        [
            _region(0, "figure_title", "Table 3.1: Descriptives", bbox=[100, 100, 900, 130]),
            _region(1, "table", table, bbox=[100, 150, 900, 700]),
        ],
        [
            _region(0, "figure_title", "Table 3.2: Correlations", bbox=[100, 100, 900, 130]),
            _region(1, "table", table, bbox=[100, 150, 900, 700]),
        ],
        [
            _region(0, "figure_title", "Table 4: Summary", bbox=[100, 100, 900, 130]),
            _region(1, "table", table, bbox=[100, 150, 900, 700]),
        ],
    ]
    parser = PDFParser(pages)
    contents = parser.parse()

    assert [table.caption for table in contents.tables] == [
        "Table 3.1: Descriptives",
        "Table 3.2: Correlations",
        "Table 4: Summary",
    ]
    # The plain label keeps its printed id; dotted siblings take unclaimed
    # ids without moving ahead of it.
    assert [table.table_id for table in contents.tables] == [5, 6, 4]
    assert [
        issue
        for issue in parser._structure_validation_issues
        if issue.code == "VAL_MEDIA_ID_CONFLICT"
    ] == []


def test_continuation_page_does_not_raise_id_conflict():
    """'Table 2' plus a header-less '(continued)' page merges without warning."""
    from bibr.structure.pdf_parser import PDFParser

    first = "| Group | Mean |\n|---|---|\n| A | 1.0 |"
    continued = "| A | 2.0 |\n| B | 3.0 |"
    pages = [
        [
            _region(0, "figure_title", "Table 2. Item statistics", bbox=[100, 100, 900, 130]),
            _region(1, "table", first, bbox=[100, 150, 900, 800]),
        ],
        [
            _region(
                0,
                "figure_title",
                "Table 2. Item statistics (continued)",
                bbox=[100, 60, 900, 90],
            ),
            _region(1, "table", continued, bbox=[100, 100, 900, 700]),
        ],
    ]
    parser = PDFParser(pages)
    contents = parser.parse()

    assert len(contents.tables) == 1
    assert contents.tables[0].table_id == 2
    assert contents.tables[0].caption == "Table 2. Item statistics"
    assert len(contents.tables[0].df) == 3
    assert [
        issue
        for issue in parser._structure_validation_issues
        if issue.code == "VAL_MEDIA_ID_CONFLICT"
    ] == []


def test_two_unowned_captions_each_replay_where_printed():
    """Several replays keep their own positions (each insert shifts the next)."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "text", "First paragraph here.", bbox=[100, 100, 900, 150]),
                _region(1, "figure_title", "Figure 1. Unowned one.", bbox=[100, 200, 900, 240]),
                _region(2, "text", "Second paragraph here.", bbox=[100, 300, 900, 350]),
            ],
            [
                _region(0, "figure_title", "Figure 2. Unowned two.", bbox=[100, 100, 900, 140]),
                _region(1, "text", "Third paragraph here.", bbox=[100, 200, 900, 250]),
            ],
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert body == [
        "First paragraph here.",
        "Figure 1. Unowned one.",
        "Second paragraph here.",
        "Figure 2. Unowned two.",
        "Third paragraph here.",
    ]


def test_caption_printed_inside_a_pending_paragraph_replays_after_it():
    """A caption captured while a paragraph is still buffered follows it."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "text", "The effect was", bbox=[100, 100, 900, 150]),
                _region(1, "figure_title", "Figure 1. Unowned.", bbox=[100, 200, 900, 240]),
                _region(2, "text", "large and robust.", bbox=[100, 300, 900, 350]),
                _region(3, "text", "Next paragraph.", bbox=[100, 400, 900, 450]),
            ],
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert body == ["The effect was large and robust.", "Figure 1. Unowned.", "Next paragraph."]


def test_owned_caption_copy_with_a_trailing_doi_is_not_replayed():
    """A second copy of an owned caption that only adds a DOI stays out of the body."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "chart", bbox=[100, 100, 900, 400], image_b64="fig"),
                _region(
                    1,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition.",
                    bbox=[100, 410, 900, 440],
                ),
                _region(2, "text", "The effect was large.", bbox=[100, 500, 900, 550]),
                _region(
                    3,
                    "figure_title",
                    "Figure 1. Mean reaction times by condition. https://doi.org/10.1234/abc",
                    bbox=[100, 850, 900, 880],
                ),
            ]
        ]
    )
    contents = parser.parse()

    assert contents.figures[0].caption == "Figure 1. Mean reaction times by condition."
    assert [e.text for e in parser.assembler.entries] == ["The effect was large."]


def test_unowned_side_caption_recovers_empty_table_as_figure():
    """An empty `table` region (raster diagram mislabeled by layout) next to an
    unowned explicit figure caption promotes to a PaperFigure instead of replaying."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Fig. 4 Overview of geographical regions.",
                    bbox=[47, 412, 158, 444],
                ),
                _region(1, "table", "", bbox=[176, 412, 545, 710]),
                _region(2, "text", "See Fig. 4 for details.", bbox=[47, 740, 545, 780]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert len(contents.figures) == 1
    assert contents.figures[0].figure_id == 4
    assert contents.figures[0].label == "4"
    assert contents.figures[0].caption == "Fig. 4 Overview of geographical regions."
    assert not any("Overview of geographical regions" in s for s in body)


def test_unowned_table_caption_recovers_adjacent_footnote_rows_as_table():
    """A table whose rows were labeled `footnote` beside an unowned explicit
    table caption materializes a PaperTable and leaves those rows out of footnotes."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Table 1 Strengths and limitations of wearables",
                    bbox=[46, 588, 163, 610],
                ),
                _region(
                    1,
                    "footnote",
                    "+ - Measurement of individual exposure",
                    bbox=[176, 595, 324, 608],
                ),
                _region(2, "footnote", "- Low price", bbox=[190, 612, 240, 625]),
                _region(3, "footnote", "- Battery limits", bbox=[190, 629, 345, 642]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert len(contents.tables) == 1
    assert contents.tables[0].table_id == 1
    assert contents.tables[0].label == "1"
    assert contents.tables[0].caption == "Table 1 Strengths and limitations of wearables"
    assert len(contents.tables[0].contents) == 3
    assert list(parser._footnotes) == []
    assert not any("Strengths and limitations" in s for s in body)


def test_unowned_wide_side_margin_caption_binds_to_uncaptioned_same_page_figure():
    """A 2-column side caption wider than caption_matcher's narrow margin limit
    binds to the uncaptioned figure directly beside it instead of replaying."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Figure 5: Diverse CTC subtypes possess variable sensitivities.",
                    bbox=[88, 500, 475, 725],
                ),
                _region(1, "chart", bbox=[535, 520, 890, 725], image_b64="fig5"),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert len(contents.figures) == 1
    assert contents.figures[0].figure_id == 5
    assert contents.figures[0].label == "5"
    assert contents.figures[0].caption.startswith("Figure 5:")
    assert body == []


def test_competing_figure_captions_do_not_consume_each_others_empty_table_regions():
    """Two stacked empty `table` regions each followed by its own explicit figure
    caption within 60 units must become two independent single-part figures."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "table", "", bbox=[100, 100, 500, 220]),
                _region(1, "figure_title", "Fig. 1 First diagram.", bbox=[100, 230, 480, 250]),
                _region(2, "table", "", bbox=[100, 270, 500, 390]),
                _region(3, "figure_title", "Fig. 2 Second diagram.", bbox=[100, 400, 480, 420]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert len(contents.figures) == 2
    assert [f.label for f in contents.figures] == ["1", "2"]
    assert contents.figures[0].caption == "Fig. 1 First diagram."
    assert contents.figures[1].caption == "Fig. 2 Second diagram."
    assert [len(f.parts) for f in contents.figures] == [1, 1]
    assert body == []


def test_competing_table_captions_do_not_double_claim_one_footnote_stack():
    """Two unowned table captions sharing a page with one footnote stack must not
    both materialize a table from the same stack; only the closer caption claims it."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "figure_title", "Table 1 First summary.", bbox=[100, 100, 450, 120]),
                _region(1, "footnote", "+ - Metric A", bbox=[100, 130, 450, 145]),
                _region(2, "footnote", "- Metric B", bbox=[100, 150, 450, 165]),
                _region(3, "figure_title", "Table 2 Second summary.", bbox=[100, 90, 450, 108]),
            ]
        ]
    )
    contents = parser.parse()

    assert len(contents.tables) == 1
    assert contents.tables[0].label == "1"
    assert contents.tables[0].caption == "Table 1 First summary."
    assert list(parser._footnotes) == []


def test_numbered_prose_footnotes_are_not_recovered_as_table():
    """Adjacent numbered prose footnotes must not be turned into a table just because
    they sit near an unowned table caption."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0, "figure_title", "Table 1 Summary of outcomes.", bbox=[100, 100, 450, 120]
                ),
                _region(
                    1,
                    "footnote",
                    "1 The full set of variables is reported in the supplementary appendix.",
                    bbox=[100, 135, 500, 152],
                ),
                _region(
                    2,
                    "footnote",
                    "2 The survey included patients across three outpatient clinics.",
                    bbox=[100, 158, 500, 175],
                ),
            ]
        ]
    )
    contents = parser.parse()

    assert contents.tables == []
    assert len(list(parser._footnotes)) == 2


def test_recovered_footnote_table_uses_full_text_over_200_chars_and_clears_footnote():
    """Rows longer than RegionSummary.content[:200] must keep full text in the
    recovered table and be removed cleanly from the footnote buffer."""
    from bibr.structure.pdf_parser import PDFParser

    long_row = (
        "+ - Detailed wearable protocol covering continuous ambulatory accelerometry, "
        "electrodermal monitoring, heart-rate variability telemetry, GPS geolocation, "
        "ambient light logging, and multi-day participant compliance verification "
        "TAIL_MARKER_BEYOND_200"
    )
    assert len(long_row) > 200
    parser = PDFParser(
        [
            [
                _region(0, "figure_title", "Table 1 Protocol items.", bbox=[46, 588, 163, 610]),
                _region(1, "footnote", long_row, bbox=[176, 595, 500, 620]),
                _region(2, "footnote", "- Short row", bbox=[176, 625, 320, 640]),
            ]
        ]
    )
    contents = parser.parse()

    assert len(contents.tables) == 1
    assert "TAIL_MARKER_BEYOND_200" in contents.tables[0].tbl_html
    assert "TAIL_MARKER_BEYOND_200" in str(contents.tables[0].df.columns[0])
    assert list(parser._footnotes) == []


def test_recovered_figures_and_tables_preserve_source_reading_order():
    """Recovered figures and tables must be inserted in source reading order rather
    than appended after later normally detected floats."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0, "figure_title", "Fig. 1 Early raster diagram.", bbox=[50, 100, 160, 130]
                ),
                _region(1, "table", "", bbox=[180, 100, 500, 220]),
                _region(2, "chart", bbox=[180, 260, 500, 380], image_b64="fig2"),
                _region(3, "figure_title", "Fig. 2 Later chart.", bbox=[180, 390, 500, 410]),
                _region(4, "figure_title", "Table 1 Early summary.", bbox=[50, 450, 160, 475]),
                _region(5, "footnote", "+ - Early item A", bbox=[180, 450, 380, 465]),
                _region(6, "footnote", "- Early item B", bbox=[180, 470, 380, 485]),
                _region(7, "figure_title", "Table 2 Later table.", bbox=[180, 520, 500, 540]),
                _region(
                    8,
                    "table",
                    "<table><thead><tr><th>Col</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>",
                    bbox=[180, 545, 500, 620],
                ),
            ]
        ]
    )
    contents = parser.parse()

    assert [f.label for f in contents.figures] == ["1", "2"]
    assert [f.figure_id for f in contents.figures] == [1, 2]
    assert [t.label for t in contents.tables] == ["1", "2"]
    assert [t.table_id for t in contents.tables] == [1, 2]


def test_recovering_footnote_table_preserves_replay_footnote_offsets():
    """Removing footnote rows for a recovered table must update saved capture
    ordinals so later unowned-caption replay shifts following footnotes cleanly."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "figure_title", "Table 1 Summary list.", bbox=[46, 100, 160, 120]),
                _region(1, "footnote", "+ - Item A", bbox=[180, 100, 340, 115]),
                _region(2, "footnote", "- Item B", bbox=[180, 120, 340, 135]),
                _region(3, "text", "Opening body sentence.", bbox=[50, 200, 500, 220]),
                _region(4, "figure_title", "Fig. 9 Isolated caption.", bbox=[50, 230, 500, 250]),
                _region(5, "footnote", "1 Later note after Fig. 9.", bbox=[50, 700, 500, 720]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert len(contents.tables) == 1
    assert "Fig. 9 Isolated caption." in body
    later = [rec for rec in parser._footnotes if "Later note after Fig. 9." in rec[0]]
    assert len(later) == 1
    # Body has "Opening body sentence." (0) and replayed "Fig. 9 Isolated caption." (1);
    # because Fig. 9 was captured before the note at the same deferred index,
    # replaying Fig. 9 at index 1 must shift the later note's deferred index from 1 to 2.
    assert later[0][3] == 2


def test_short_prose_declaration_footnotes_are_not_recovered_as_table():
    """Unmarked prose sentences shorter than 8 words ending in periods must not
    be mistaken for a 1-column table under an unowned table caption."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(
                    0, "figure_title", "Table 1. Summary of outcomes.", bbox=[100, 100, 450, 120]
                ),
                _region(
                    1,
                    "footnote",
                    "The authors declare no competing interests.",
                    bbox=[100, 135, 500, 152],
                ),
                _region(
                    2,
                    "footnote",
                    "Funding was provided by NIH.",
                    bbox=[100, 158, 500, 175],
                ),
            ]
        ]
    )
    contents = parser.parse()

    assert contents.tables == []
    assert len(list(parser._footnotes)) == 2


def test_continued_td_only_spanner_header_table_strips_all_repeated_header_rows():
    """When a <td>-only HTML continuation table infers a multi-row spanner header
    (e.g., Score over Mean/SD), merging must strip all repeated header rows."""
    from bibr.structure.pdf_parser import PDFParser

    page1_html = (
        "<table><tbody>"
        '<tr><td rowspan="2">Group</td><td colspan="2">Score</td></tr>'
        "<tr><td>Mean</td><td>SD</td></tr>"
        "<tr><td>Alpha</td><td>1.2</td><td>0.3</td></tr>"
        "</tbody></table>"
    )
    page2_html = (
        "<table><tbody>"
        '<tr><td rowspan="2">Group</td><td colspan="2">Score</td></tr>'
        "<tr><td>Mean</td><td>SD</td></tr>"
        "<tr><td>Beta</td><td>4.5</td><td>0.6</td></tr>"
        "</tbody></table>"
    )
    parser = PDFParser(
        [
            [
                _region(0, "figure_title", "Table 1. Group scores.", bbox=[100, 80, 500, 100]),
                _region(1, "table", page1_html, bbox=[100, 110, 500, 260]),
            ],
            [
                _region(0, "figure_title", "Table 1. (continued)", bbox=[100, 80, 500, 100]),
                _region(1, "table", page2_html, bbox=[100, 110, 500, 260]),
            ],
        ]
    )
    contents = parser.parse()

    assert len(contents.tables) == 1
    table = contents.tables[0]
    assert table.header_rows == 2
    assert table.contents == [
        ["Group", "Score / Mean", "Score / SD"],
        ["Alpha", "1.2", "0.3"],
        ["Beta", "4.5", "0.6"],
    ]
    # Per Schema v13 TableExport.html, each printed piece keeps its own <table>
    # element joined by newlines while logical contents strips repeated headers.
    assert table.tbl_html == f"{page1_html}\n{page2_html}"
    assert table.tbl_html.count("<table") == 2
    assert "Alpha" in table.tbl_html
    assert "Beta" in table.tbl_html


def test_a_legend_list_below_the_figures_captions_each_of_them():
    from bibr.structure.pdf_parser import PDFParser

    pages = [
        [
            _region(0, "image", bbox=[100, 60, 900, 220], image_b64="fig1"),
            _region(1, "image", bbox=[100, 240, 900, 400], image_b64="fig2"),
            _region(2, "image", bbox=[100, 420, 900, 580], image_b64="fig3"),
            _region(3, "figure_title", "Figure 1. First condition.", bbox=[100, 600, 900, 630]),
            _region(4, "figure_title", "Figure 2. Second condition.", bbox=[100, 640, 900, 670]),
            _region(5, "figure_title", "Figure 3. Third condition.", bbox=[100, 680, 900, 710]),
        ]
    ]

    figures = PDFParser(pages).parse().figures

    assert [(figure.caption, figure.image_b64) for figure in figures] == [
        ("Figure 1. First condition.", "fig1"),
        ("Figure 2. Second condition.", "fig2"),
        ("Figure 3. Third condition.", "fig3"),
    ]


@pytest.mark.parametrize(
    ("label", "figure_box", "caption_box"),
    [
        ("image", [290, 110, 700, 869], [100, 867, 311, 881]),
        ("table", [70, 700, 440, 810], [740, 700, 920, 800]),
    ],
    ids=["a short line under a centred figure", "in the margin, far from the figure"],
)
def test_the_last_figure_and_the_last_caption_of_a_page_belong_together(
    label, figure_box, caption_box
):
    from bibr.structure.pdf_parser import PDFParser

    caption = "Figure 1. Example stimuli of both experiments."
    page = [
        _region(0, label, bbox=figure_box),
        _region(1, "figure_title", caption, bbox=caption_box),
    ]

    (figure,) = PDFParser([page]).parse().figures

    assert (figure.label, figure.caption) == ("1", caption)


_PROSE = "Outcomes were recorded at every scheduled visit by staff unaware of the allocation. "


@pytest.mark.parametrize(
    "between",
    [
        [("text", _PROSE * 4, [520, 220, 900, 900])],
        [("table", "| A | B |\n|---|---|\n| 1 | 2 |", [520, 400, 900, 700])],
        [
            ("image", "", [520, 350, 900, 550]),
            ("figure_title", "Figure 3. Hazard ratios.", [520, 560, 900, 580]),
        ],
    ],
    ids=["text", "table", "another figure and its caption"],
)
def test_a_caption_takes_no_figure_across_what_is_printed_between_them(between):
    """The one figure without a caption is a portrait in the other column."""
    from bibr.structure.pdf_parser import PDFParser

    caption = "Figure 2. Yield of wheat by treatment."
    page = [
        _region(0, "figure_title", caption, bbox=[100, 820, 480, 840]),
        _region(1, "image", bbox=[600, 60, 800, 200], image_b64="portrait"),
        *(
            _region(i, label, text, bbox=box, image_b64="other" if label == "image" else None)
            for i, (label, text, box) in enumerate(between, start=2)
        ),
    ]

    figures = PDFParser([page]).parse().figures

    assert {figure.image_b64: figure.caption for figure in figures}.get("portrait") is None


@pytest.mark.parametrize(
    ("figure_box", "captions"),
    [
        ([600, 700, 660, 760], ["Figure 2. Yield of wheat by treatment."]),
        (
            [560, 600, 900, 900],
            ["Figure 2. Yield of wheat by treatment.", "Figure 3. Yield of rye by treatment."],
        ),
    ],
    ids=["an icon", "one figure for two captions"],
)
def test_a_caption_takes_no_figure_far_from_it_that_may_not_be_its_own(figure_box, captions):
    """Layout did not find the figure of a caption, and nothing stands between."""
    from bibr.structure.pdf_parser import PDFParser

    pages = [
        [_region(0, "text", _PROSE, bbox=[100, 60, 900, 90])],
        [
            *(
                _region(i, "figure_title", caption, bbox=[100, 100 + 40 * i, 480, 130 + 40 * i])
                for i, caption in enumerate(captions)
            ),
            _region(len(captions), "image", bbox=figure_box, image_b64="other"),
        ],
    ]

    assert not any(figure.caption for figure in PDFParser(pages).parse().figures)


_GRID = "| Outcome | Mean |\n|---|---|\n| Speed | 1.2 |"


def _label_and_title(*regions):
    """Table 6 with its label and its title boxed apart, and the regions under it."""
    return [
        [
            _region(0, "figure_title", "Table 6", bbox=[59, 68, 107, 78]),
            _region(1, "figure_title", "Early reactions", bbox=[58, 79, 421, 90]),
            _region(2, "table", _GRID, bbox=[59, 91, 937, 320]),
            *regions,
        ]
    ]


def test_a_label_boxed_alone_and_once_more_with_its_title_is_one_caption():
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        _label_and_title(
            _region(3, "figure_title", "Table 7", bbox=[59, 361, 107, 372]),
            _region(4, "figure_title", "Table 7\nLate reactions", bbox=[58, 366, 322, 385]),
            _region(5, "table", _GRID, bbox=[60, 382, 937, 735]),
        )
    )
    contents = parser.parse()

    assert [table.caption for table in contents.tables] == [
        "Table 6 Early reactions",
        "Table 7\nLate reactions",
    ]
    assert _body_sentence_texts(parser, contents) == []


def test_a_table_with_its_label_keeps_it_when_the_next_table_is_not_found():
    contents = _parse(
        _label_and_title(
            _region(3, "figure_title", "Table 7. Late reactions", bbox=[58, 340, 322, 352])
        )
    )

    assert [table.label for table in contents.tables] == ["6"]


def test_the_second_block_of_a_table_does_not_take_its_label():
    contents = _parse(
        _label_and_title(
            _region(
                3, "table", "| Memory | 1.4 |\n|---|---|\n| Sleep | 1.3 |", bbox=[59, 326, 937, 500]
            ),
            _region(4, "figure_title", "Table 7.", bbox=[59, 540, 107, 552]),
            _region(5, "figure_title", "Late reactions", bbox=[58, 554, 322, 566]),
            _region(6, "table", _GRID, bbox=[60, 570, 937, 735]),
        )
    )

    assert [(table.label, len(table.contents)) for table in contents.tables] == [("6", 4), ("7", 2)]


@pytest.mark.parametrize(
    ("heading", "label"),
    [([67, 553, 174, 570], "S1"), ([67, 582, 174, 587], None)],
    ids=["level with the caption", "between the caption and the table"],
)
def test_a_heading_beside_a_margin_caption_does_not_cut_it_off(heading, label):
    contents = _parse(
        [
            [
                _region(
                    0,
                    "figure_title",
                    "Supplementary Table 1\nLabels entered by individual participants.",
                    bbox=[735, 217, 931, 580],
                ),
                _region(1, "text", "The last paragraph of the paper.", bbox=[67, 217, 700, 500]),
                _region(2, "paragraph_title", "Appendix", bbox=heading),
                _region(3, "table", _GRID, bbox=[67, 589, 929, 933]),
            ]
        ]
    )

    assert [table.label for table in contents.tables] == [label]


@pytest.mark.parametrize(
    ("text", "row", "replayed"),
    [
        ("N-Back 1: Error", "| N-Back 1: | Error |", False),
        ("Outcome", "| N-Back 2 | 1.4 |", False),
        ("N-Back 1: Error", "| N-Back 2 | 1.4 |", True),
        ("Table 9. Other results", "| Table 9. | Other results |", True),
    ],
    ids=["in the cells", "in the names", "not in the table", "a printed label"],
)
def test_a_heading_inside_a_table_is_not_repeated_in_the_body(text, row, replayed):
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "figure_title", "Table 1. Results by task.", bbox=[100, 120, 900, 145]),
                _region(1, "table", f"{_GRID}\n{row}", bbox=[100, 150, 900, 500]),
                _region(2, "figure_title", text, bbox=[110, 300, 260, 312]),
            ]
        ]
    )
    contents = parser.parse()

    assert (text in _body_sentence_texts(parser, contents)) is replayed


@pytest.mark.parametrize("label", ["header", "footer"])
def test_a_table_label_boxed_as_page_furniture_is_the_tables(label):
    contents = _parse(
        [
            [
                _region(0, label, "TABLE 4.", bbox=[95, 58, 144, 69]),
                _region(1, "header", "Original Research Article", bbox=[758, 32, 932, 46]),
                _region(2, "figure_title", "Global improvement", bbox=[95, 69, 486, 90]),
                _region(3, "table", _GRID, bbox=[94, 93, 633, 330]),
            ]
        ]
    )

    assert [(table.label, table.caption) for table in contents.tables] == [
        ("4", "TABLE 4. Global improvement")
    ]


def _panels_with_a_table(table_box, caption="Figure 3. Electrolytes in the three arms."):
    """Four panels of one figure, and a box the layout model called a table."""
    boxes = [[90, 80, 480, 250], [520, 80, 900, 250], [90, 310, 480, 500], [520, 310, 900, 500]]
    return [
        [
            *(_region(k, "chart", bbox=box, image_b64=f"p{k}") for k, box in enumerate(boxes)),
            _region(4, "table", "| T1 | 2 |\n|---|---|\n| BL | HR |", bbox=table_box),
            _region(5, "figure_title", caption, bbox=[90, 510, 900, 540]),
        ]
    ]


@pytest.mark.parametrize(
    "box", [[680, 258, 860, 301], [85, 75, 905, 505]], ids=["between panels", "frame of the figure"]
)
def test_a_table_box_that_is_a_piece_of_a_figure_is_no_table(box):
    contents = _parse(_panels_with_a_table(box))

    assert contents.tables == []
    assert [figure.label for figure in contents.figures] == ["3"]


def test_a_table_under_a_figure_stays():
    contents = _parse(_panels_with_a_table([90, 600, 900, 800]))

    assert len(contents.tables) == 1


def test_a_table_with_a_caption_inside_a_figure_stays():
    (page,) = _panels_with_a_table([90, 270, 900, 301])
    page.insert(4, _region(6, "figure_title", "Table 2. Doses.", bbox=[90, 255, 300, 267]))

    assert [table.label for table in _parse([page]).tables] == ["2"]


def test_a_table_in_the_same_place_on_the_next_page_stays():
    (page,) = _panels_with_a_table([680, 258, 860, 301])
    table = page.pop(4)

    assert len(_parse([page, [table]]).tables) == 1


_PLATE = _region(1, "image", bbox=[500, 200, 700, 400], image_b64="plate")
_LID = _region(2, "image", bbox=[500, 430, 700, 575], image_b64="lid")


@pytest.mark.parametrize(
    ("pictures", "captions"),
    [
        ([_PLATE, _LID], []),
        ([_PLATE, _LID], [_region(3, "figure_title", "Figure 1. Plate.", [500, 405, 700, 420])]),
        ([_PLATE], [_region(3, "figure_title", "Figure 1. Plate.", [90, 605, 900, 620])]),
    ],
    ids=["no caption", "caption in the cell", "one picture"],
)
def test_a_table_with_pictures_in_its_cells_stays(pictures, captions):
    table = _region(0, "table", _GRID, bbox=[90, 100, 900, 600])

    assert len(_parse([[table, *pictures, *captions]]).tables) == 1


def _framed_words(*others):
    """A figure drawn like a table, over its caption, and the other regions of its page."""
    return [
        [
            _region(
                0, "table", "| Cue | red |\n|---|---|\n| Task | parity |", bbox=[250, 85, 762, 264]
            ),
            _region(1, "figure_title", "Figure 12: The points model.", bbox=[140, 275, 870, 328]),
            *others,
        ]
    ]


_FIGURE_13 = [
    _region(2, "image", bbox=[195, 348, 816, 644], image_b64="fig13"),
    _region(3, "figure_title", "Figure 13: The priming model.", bbox=[140, 655, 870, 710]),
]


def test_a_figure_drawn_like_a_table_takes_its_caption():
    contents = _parse(_framed_words(*_FIGURE_13))

    assert contents.tables == []
    assert [(figure.label, figure.parts[0].bbox[1]) for figure in contents.figures] == [
        ("12", 85),
        ("13", 348),
    ]


@pytest.mark.parametrize(
    "others",
    [
        # The caption may be printed over its figure.
        _FIGURE_13[:1],
        # So may both captions, with the second figure on the next page.
        [_FIGURE_13[0], _region(3, "figure_title", "Figure 13: Times.", [140, 800, 870, 830])],
        # The caption of the picture in the next column is not right under it.
        [
            _region(2, "image", bbox=[880, 85, 990, 264], image_b64="fig13"),
            _region(3, "figure_title", "Figure 13: Times.", bbox=[880, 300, 990, 330]),
        ],
        # The caption is that of the table and the picture beside it.
        [_region(2, "image", bbox=[770, 85, 868, 264], image_b64="fig12")],
        # A manuscript has its figures on the next pages.
        [],
        [_region(2, "figure_title", "Figure 13: The priming model.", bbox=[140, 340, 870, 370])],
        # The table has a caption, but it starts further left than the table.
        [*_FIGURE_13, _region(4, "figure_title", "Table 4. Cues", bbox=[100, 60, 230, 74])],
    ],
    ids=[
        "one figure",
        "far caption",
        "next column",
        "beside",
        "no figure",
        "list of captions",
        "table caption",
    ],
)
def test_a_table_over_a_figure_caption_stays_a_table(others):
    contents = _parse(_framed_words(*others))

    assert [table.contents[1] for table in contents.tables] == [["Task", "parity"]]


def test_a_table_with_its_caption_in_its_own_text_is_no_figure():
    pages = _framed_words(*_FIGURE_13)
    pages[0][0]["content"] = (
        "<table><caption>Table 4. Cues</caption><tr><th>Cue</th><th>red</th></tr>"
        "<tr><td>Task</td><td>parity</td></tr></table>"
    )

    assert [table.label for table in _parse(pages).tables] == ["4"]


def test_stacked_legend_list_below_multiple_figures_captions_each_figure():
    """A page of three figures, one above the other, with their three legends below them."""
    from bibr.structure.pdf_parser import PDFParser

    parser = PDFParser(
        [
            [
                _region(0, "image", bbox=[100, 60, 900, 220], image_b64="fig1"),
                _region(1, "image", bbox=[100, 240, 900, 400], image_b64="fig2"),
                _region(2, "image", bbox=[100, 420, 900, 580], image_b64="fig3"),
                _region(3, "figure_title", "Figure 1. First condition.", bbox=[100, 600, 900, 630]),
                _region(
                    4, "figure_title", "Figure 2. Second condition.", bbox=[100, 640, 900, 670]
                ),
                _region(5, "figure_title", "Figure 3. Third condition.", bbox=[100, 680, 900, 710]),
            ]
        ]
    )
    contents = parser.parse()
    body = _body_sentence_texts(parser, contents)

    assert [(fig.label, fig.caption, len(fig.parts)) for fig in contents.figures] == [
        ("1", "Figure 1. First condition.", 1),
        ("2", "Figure 2. Second condition.", 1),
        ("3", "Figure 3. Third condition.", 1),
    ]
    assert body == []


def test_unlabelled_caption_inside_table_box_is_not_replayed_as_body():
    from tests.layout_pages import parse_pages, region

    # The table's reading has the column name, so nothing is lost without the caption's text.
    table_html = "<table><tr><th>Group</th><th>Mean change</th></tr><tr><td>Light</td><td>2.1</td></tr></table>"
    contents = parse_pages(
        [
            [
                region("doc_title", "Test Paper", (50, 20, 950, 60)),
                region("paragraph_title", "Introduction", (50, 65, 950, 85)),
                region("text", "Introductory paragraph of the paper.", (50, 90, 950, 115)),
                region("figure_title", "Table 1. Summary statistics.", (100, 120, 900, 145)),
                region("table", table_html, (100, 150, 900, 500)),
                region("figure_title", "Mean change", (520, 160, 560, 290)),
            ]
        ]
    )

    assert [table.caption for table in contents.tables] == ["Table 1. Summary statistics."]
    assert "Mean change" not in [sentence.text for sentence in contents.sentences]


def test_table_region_inside_figure_area_is_not_standalone_table():
    table_html = "<table><tr><th>X</th><th>Y</th></tr><tr><td>1</td><td>2</td></tr></table>"
    contents = _parse(
        [
            [
                _region(0, "image", "", bbox=[100, 100, 480, 300], image_b64="a"),
                _region(1, "table", table_html, bbox=[520, 100, 900, 300]),
                _region(2, "image", "", bbox=[100, 320, 900, 500], image_b64="b"),
                _region(
                    3,
                    "figure_title",
                    "Figure 1. Workflow with the numbers of cases in each step.",
                    bbox=[100, 510, 900, 550],
                ),
            ]
        ]
    )

    assert [figure.label for figure in contents.figures] == ["1"]
    assert contents.tables == []

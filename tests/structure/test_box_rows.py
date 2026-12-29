"""Items of a title page or a list end with the box they are printed in.

The parser joins the text boxes of a page while none ends with a full stop. A sentence
model that sees only the joined text then returns byline, addresses and contact line as
one row, and the reader of the title page loses who works where and whom to write to.
"""

from __future__ import annotations

import re
import time

import pytest

from bibr.pipeline.stages.ocr import _postprocess_ocr_regions, _to_typed_regions
from bibr.structure.assembler import DocumentAssembler
from bibr.structure.box_rows import end_rows_with_boxes
from bibr.structure.pdf_parser import PDFParser


def _region(label: str, content: str, top: int, *, left: int = 100, right: int = 900) -> dict:
    return {
        "native_label": label,
        "label": label,
        "content": content,
        "bbox_2d": [left, top, right, top + 30],
        "_native_text_used": True,
    }


def _rows(*pages: list[dict]) -> list[str]:
    """The rows of *pages* when the sentence model cuts behind full stops and nowhere else."""
    for page in pages:
        for slot, region in enumerate(page):
            region["index"] = slot
    parser = PDFParser(_to_typed_regions(_postprocess_ocr_regions(list(pages))))
    contents = parser.parse()
    parser.apply_segmentation(
        contents,
        [re.split(r"(?<=[.!?])\s+", text) for text in parser.assembler.segmentable_texts],
    )
    parser.create_content_sections(contents)
    return [re.sub(r"\s+", " ", sentence.text) for sentence in contents.sentences]


def _column(*boxes: str) -> list[dict]:
    return [_region("text", box, 100 + 40 * i) for i, box in enumerate(boxes)]


def test_byline_addresses_and_contact_line_are_rows_of_their_own():
    rows = _rows(
        [
            _region("doc_title", "Memory for faces in later life", 40),
            *_column(
                "Jane Doe1*, John Roe2 and Ada Kell1",
                "1 Department of Psychology, West University, Perth, Australia",
                "2 Institute of Education, East University, Oslo, Norway",
                "* jane.doe@west.edu",
            ),
        ]
    )

    assert rows == [
        "Jane Doe1*, John Roe2 and Ada Kell1",
        "1 Department of Psychology, West University, Perth, Australia",
        "2 Institute of Education, East University, Oslo, Norway",
        "* jane.doe@west.edu",
    ]


def test_authors_and_addresses_listed_at_the_end():
    rows = _rows(
        _column(
            "Jane Doe orcid.org/0000-0002-1825-0097",
            "Department of Psychology, West University, Australia",
            "John Roe orcid.org/0000-0001-5109-3700",
            "Institute of Education, East University, Norway",
        )
    )

    assert rows == [
        "Jane Doe orcid.org/0000-0002-1825-0097",
        "Department of Psychology, West University, Australia",
        "John Roe orcid.org/0000-0001-5109-3700",
        "Institute of Education, East University, Norway",
    ]


@pytest.mark.parametrize(
    "addresses",
    [
        ("1 West University, Perth, Australia,", "2 East Institute, Oslo, Norway"),
        (
            "1West University, Perth, Australia;",
            "2East Institute, Oslo, Norway;",
            "3MRC Unit, York, UK",
        ),
        ("a West University, Perth, Australia", "b East Institute, Oslo, Norway"),
    ],
)
def test_addresses_that_share_a_box(addresses):
    listed = [re.sub(r"\s+", " ", address) for address in addresses]

    assert _rows(_column("Jane Doe and John Roe", " ".join(addresses))) == [
        "Jane Doe and John Roe",
        *listed,
    ]


def _cuts_in_one_box(text: str) -> list[str]:
    assembler = DocumentAssembler()
    assembler.append(text, 1, 0, needs_segmentation=True)
    return end_rows_with_boxes(assembler, [[text]])[0]


def test_people_with_an_orcid_id_that_share_a_box():
    first = "Jane Doe orcid.org/0000-0002-1825-0097\r\nWest University, AU\r\n"
    # "Norway" is the end of an address: that line doesn't begin with a name.
    second = (
        "John de Roe https://orcid.org/0000-0001-5109-3700\r\nEast Institute, Oslo,\r\n"
        "Norway Ada Kell orcid.org/0000-0002-1694-233X"
    )

    assert _cuts_in_one_box(first + second) == [first, second]


def test_a_country_code_at_the_end_of_an_address_is_no_particle():
    """ "Stuttgart, DE" is complete; "Maria de" goes on in the next box."""
    people = [
        "Jane Doe orcid.org/0000-0002-1825-0097 West University, DE",
        "John Roe orcid.org/0000-0001-5109-3700 East Institute, NL",
    ]

    assert _rows(_column(*people)) == people
    assert _rows(_column("Interviews were done by Maria de", "Santos in May")) == [
        "Interviews were done by Maria de Santos in May"
    ]


def test_a_number_on_a_line_of_its_own():
    """The number of an address is often printed raised, and the PDF gives it its own line."""
    first = "1\r\nWest University, Perth, Australia "
    second = "2\r\n3rd Medical Department, East Clinic, Oslo, Norway"

    assert _cuts_in_one_box(first + second) == [first, second]


def test_invisible_characters_between_two_addresses():
    rows = _rows(
        _column(
            "Jane Doe1, John Roe2",
            "1 West University, Perth, Australia,\u200c\u200c2 East Institute, Oslo, Norway",
        )
    )

    assert rows == [
        "Jane Doe1, John Roe2",
        "1 West University, Perth, Australia,",
        "2 East Institute, Oslo, Norway",
    ]


def test_a_contact_line_in_the_margin_beside_the_addresses():
    rows = _rows(
        [
            _region("text", "1 West University, Perth, Australia", 200, left=300),
            _region("text", "*For correspondence: jane.doe@west.edu (JD)", 180, right=280),
        ]
    )

    assert rows == [
        "1 West University, Perth, Australia",
        "*For correspondence: jane.doe@west.edu (JD)",
    ]


@pytest.mark.parametrize(
    "boxes",
    [
        # The sentence goes on in small letters, or its last word calls for more.
        ("Participants read each of the words", "aloud and then wrote them down"),
        ("Participants came from the clinics of", "Perth and Oslo"),
        ("We thank Jane Doe, John Roe,", "Ada Kell and the students"),
        # A link or an address that the sentence asks for.
        ("All data and materials are available at", "https://osf.io/ab1cd."),
        ("The scripts can be downloaded from", "www.west.edu/scripts"),
        ("Please write to Jane Doe,", "jane.doe@west.edu, or John Roe, john.roe@east.edu"),
        # A name goes on in the next box.
        ("Jane Doe 1,2, John Roe 3, Ada", "Kell 1, Max Webb 2"),
        ("Interviews: Jane Doe, John Roe, Max Webb, Ada", "Kell, Lea Orth and Tim Moss"),
        # "a" is an article, not the letter of an address.
        ("They were asked to draw", "a Venn diagram with three circles"),
    ],
)
def test_text_that_goes_on_in_the_next_box_stays_one_row(boxes):
    assert _rows(_column(*boxes)) == [" ".join(boxes)]


def test_links_and_addresses_below_a_name_or_a_place_are_rows_of_their_own():
    boxes = (
        "Jane Doe",
        "https://orcid.org/0000-0002-1825-0097",
        "Department of Psychology, West University, Perth, Australia",
        "jane.doe@west.edu",
    )

    assert _rows(_column(*boxes)) == list(boxes)


def test_a_sentence_that_goes_on_in_the_next_column_stays_one_row():
    rows = _rows(
        [
            _region("text", "The patients were seen by", 800, left=80, right=480),
            _region("text", "Dr Kell and two nurses", 100, left=520, right=920),
        ]
    )

    assert rows == ["The patients were seen by Dr Kell and two nurses"]


def test_a_capitalised_name_at_the_top_of_the_next_column_stays_in_its_sentence():
    rows = _rows(
        [
            _region("text", "The study was carried out at West", 800, left=80, right=480),
            _region("text", "University in the autumn", 100, left=520, right=920),
        ]
    )

    assert rows == ["The study was carried out at West University in the autumn"]


def test_numbers_that_count_no_addresses_change_nothing():
    text = "The scores of group 1 Were lower, those of group 2 Were higher"

    assert _rows(_column(text)) == [text]


def test_items_of_a_list_are_rows_of_their_own():
    rows = _rows(_column("- Younger than 18", "- 18 to 24", "- Older than 24"))

    assert rows == ["- Younger than 18", "- 18 to 24", "- Older than 24"]


def test_the_letters_of_a_peptide_take_no_long_time():
    """They have the form of a name with many hyphens."""
    peptide = "H-G-E-G-T-F-T-S-D-L-S-K-Q-M-E-E-E-A-V-R-L-F-I-E-W-L"

    started = time.perf_counter()
    _rows(_column(f"The sequence is that of exendin, {peptide}", "Trimers form at pH 4"))

    assert time.perf_counter() - started < 3


def test_the_paragraph_stays_whole():
    """Only rows end with their boxes: the paragraph is what the page layout made of it."""
    page = _column("Jane Doe and John Roe", "Department of Psychology, West University, Perth")
    for slot, region in enumerate(page):
        region["index"] = slot
    parser = PDFParser(_to_typed_regions(_postprocess_ocr_regions([page])))
    contents = parser.parse()
    parser.apply_segmentation(contents, [[text] for text in parser.assembler.segmentable_texts])

    assert len(contents.sentences) == 2
    assert len({sentence.paragraph_id for sentence in contents.sentences}) == 1

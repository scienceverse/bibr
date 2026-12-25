"""Use printed edges of a single tagged abstract, keeping surrounding material out."""

import pytest

from bibr.structure.abstract_lines import complete_abstract

PROSE = (
    "Crews weighed the samples and recorded the water temperature at noon every week for a year. "
    "The change in growth varied by season and location. Water depth did not explain "
    "the difference across sites, even after we accounted for the weather."
)
START = "Methods: We collected samples of algae in fifty lakes."
END = "Our results show a strong relationship between"
TAIL = "summer rainfall and the number of algal blooms."


def _row(text, y, x=100, page=1):
    return {"text": text, "bbox": [x, y, x + 350, y + 10], "page": page}


@pytest.mark.parametrize("heading", ["Methods", "Objectives"])
def test_missing_lead_is_anchored_to_heading_and_next_paragraph(heading):
    lead = "Background. The effect of rainfall on algal blooms remains unclear."
    heading_and_line = START.replace("Methods", heading)
    tagged = f"{heading_and_line} {PROSE}"
    lines = [_row("Abstract", 300), _row(lead, 315), _row(heading_and_line, 330)]
    assert complete_abstract(tagged, lines) == f"{lead}\n{tagged}"
    assert complete_abstract(tagged, lines[1:]) == tagged
    assert complete_abstract(tagged, [*lines, _row("Abstract", 510)]) == tagged


@pytest.mark.parametrize(
    "bad",
    [
        _row("Background. Slope and rainfall.", 315, x=530),
        _row("Background. Slope and rainfall.", 480),
        _row("Background. Slope and rainfall", 315),
        _row("Language and history.", 315),
    ],
)
def test_do_not_mix_in_an_unconnected_paragraph(bad):
    tagged = f"{START} {PROSE}"
    assert complete_abstract(tagged, [_row("Abstract", 300), bad, _row(START, 330)]) == tagged


def test_missing_first_lines_end_where_the_tagged_fragment_begins():
    lead = "Background. We measured the impact of low rainfall"
    fragment = "using records from the same five lakes."
    tagged = f"{fragment} {START} {PROSE}"
    lines = [_row("Abstract", 300), _row(lead, 330), _row(fragment, 343)]
    assert complete_abstract(tagged, lines) == f"{lead}\n{tagged}"
    lines[1]["text"] += "."
    assert complete_abstract(tagged, lines) == tagged


@pytest.mark.parametrize("x,y,page", [(100, 712, 1), (530, 450, 1), (100, 100, 2)])
def test_cut_sentence_can_run_down_the_column_across_or_onto_the_next_page(x, y, page):
    tagged = f"{PROSE} {END}"
    lines = [
        _row(END, 700),
        _row(TAIL, y, x, page),
        _row("Keywords: water, lakes, algae", y + 15, x, page),
    ]
    assert complete_abstract(tagged, lines) == f"{tagged}\n{TAIL}"
    assert complete_abstract(tagged, lines[:-1]) == tagged
    assert complete_abstract(tagged, [*lines, _row(END, 820)]) == tagged


def test_complete_sentence_requires_a_structured_closing_label():
    tagged = f"Background: {PROSE}"
    closing = "Conclusions: We need longer records."
    lines = [
        _row(PROSE.split(". ")[-1], 690),
        _row(closing, 100, page=2),
        _row("Introduction", 140, page=2),
    ]
    assert complete_abstract(tagged, lines) == f"{tagged}\n{closing}"
    assert complete_abstract(PROSE, lines) == PROSE
    lines[1]["text"] = TAIL
    assert complete_abstract(tagged, lines) == tagged


def test_an_unfinished_companion_summary_does_not_get_extended():
    tagged = f"{PROSE} Significance {END}"
    lines = [
        _row(PROSE.split(". ")[-1], 650),
        _row("Significance", 675),
        _row(END, 700),
        _row(TAIL, 100, page=2),
        _row("Introduction", 140, page=2),
    ]
    assert complete_abstract(tagged, lines) == tagged


def test_an_explicit_end_on_page_one_rules_out_a_page_two_continuation():
    tagged = f"{PROSE} {END}"
    lines = [
        _row(END, 730),
        _row("Keywords: water, lakes, algae", 760),
        _row(TAIL, 100, page=2),
        _row("Introduction", 140, page=2),
    ]
    assert complete_abstract(tagged, lines) == tagged


def test_a_reprinted_line_in_the_next_column_is_not_duplicated():
    tagged = f"{PROSE} {TAIL} {END}"
    lines = [_row(END, 730), _row(TAIL, 100, page=2), _row("Introduction", 140, page=2)]
    assert complete_abstract(tagged, lines) == tagged


def test_a_structured_continuation_can_include_multiple_labelled_paragraphs():
    tagged = f"Introduction: {PROSE} {END}"
    lines = [
        _row(END, 710),
        _row(TAIL, 100, page=2),
        _row("Results: Algal density doubled.", 115, page=2),
        _row("Discussion: Depth cannot explain the difference.", 130, page=2),
        _row("© 2025 The authors", 145, page=2),
    ]
    assert complete_abstract(tagged, lines) == "\n".join(
        [tagged, *(r["text"] for r in lines[1:-1])]
    )
    assert complete_abstract(f"{PROSE} {END}", lines) == f"{PROSE} {END}"


def test_an_aligned_paragraph_is_insufficient_without_a_local_match_and_boundary():
    tagged = f"{PROSE} {END}"
    lines = [_row(END, 400), _row(TAIL, 412), _row("Introduction", 920)]
    assert complete_abstract(tagged, lines) == tagged
    lines[2] = _row("Introduction", 440)
    lines[0]["text"] = "Another relationship between"
    assert complete_abstract(tagged, lines) == tagged

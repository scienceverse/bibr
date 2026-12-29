"""Numbers of a table in the right row and column, on small made-up tables."""

from __future__ import annotations

from evaluation.jats_tables import (
    column_name,
    find_owners,
    make_grid,
    named_hits,
    score_places,
    table_numbers,
)


def grid(text: str, head: int | None = 1):
    """A table from lines of cells between "|". "x^2" spans two rows, "x>3" three columns."""

    def cell(s: str) -> tuple[int, int, str]:
        s, _, cols = s.strip().partition(">")
        s, _, rows = s.partition("^")
        return int(rows or 1), int(cols or 1), s

    return make_grid(
        [[cell(s) for s in line.split("|")] for line in text.strip().split("\n")], head
    )


def places(asked, *given):
    return score_places([[asked]], [(0, piece) for piece in given])


GROUPS = """
          | Treated>2     | Control>2
Outcome   | Mean  | SD    | Mean  | SD
Pain      | 4.1   | 1.2   | 5.3   | 1.4
Sleep     | 7.0   | 0.9   | 6.2   | 1.1
"""


def test_a_merged_header_cell_names_every_column_it_covers():
    table = grid(GROUPS, head=2)
    assert column_name(table, 2, 2) == ["Treated", "SD"]
    assert column_name(table, 2, 4) == ["Control", "SD"]
    assert column_name(table, 2, 0) == ["Outcome"]


def test_the_same_table_has_every_number_in_its_place():
    out = places(grid(GROUPS, 2), grid(GROUPS, 2))
    assert (out.asked, out.given, out.placed) == (8, 8, 8)
    assert (out.asked_named, out.given_named, out.named) == (8, 8, 8)
    assert out.wrong == []


def test_numbers_in_the_wrong_row_are_found_but_not_placed():
    swapped = GROUPS.replace("4.1", "X").replace("7.0", "4.1").replace("X", "7.0")
    asked, given = grid(GROUPS, 2), grid(swapped, 2)
    numbers = [table_numbers(g, 2, lambda _name: False) for g in (asked, given)]
    assert numbers[0].plain == numbers[1].plain
    assert named_hits(numbers[0].named, numbers[1].named) == 8
    out = places(asked, given)
    assert out.placed == 6
    assert [(w[0], w[1], w[3]) for w in out.wrong] == [
        ("place", "Pain", "4.1"),
        ("place", "Sleep", "7.0"),
    ]


def test_a_lost_group_name_and_a_glued_label_are_wrong_names():
    given = grid(GROUPS.replace("Treated>2     | Control>2", "Treated Control>4"), 2)
    out = places(grid(GROUPS, 2), given)
    assert (out.placed, out.named) == (8, 0)
    assert {w[0] for w in out.wrong} == {"name"}
    out = places(grid(GROUPS, 2), grid(GROUPS.replace("Sleep ", "Sleep Secondary outcomes"), 2))
    assert (out.placed, out.named) == (8, 4)
    assert {w[:2] for w in out.wrong} == {("label", "Sleep")}


def test_a_merged_label_counts_for_all_its_rows():
    asked = grid("Group | Sex | N\nOld^2 | Women | 31\nMen | 28\nYoung^2 | Women | 45\nMen | 52")
    once = grid("Group | Sex | N\nOld | Women | 31\n | Men | 28\nYoung | Women | 45\n | Men | 52")
    assert places(asked, once).named == 4
    # Printed in the middle, the label is missing from the first row.
    middle = grid("Group | Sex | N\n | Women | 31\nOld | Men | 28\nYoung | Women | 45\n | Men | 52")
    out = places(asked, middle)
    assert out.wrong == [("label", "Old / Women", "N", "31")]


def test_a_merged_number_cell_is_asked_once():
    asked = grid("Dye | T | E\nBlue^2 | 25 | 13.3^2\n40\nRed | 25 | 9.9")
    given = grid("Dye | T | E\nBlue | 25 | \n | 40 | 13.3\nRed | 25 | 9.9")
    out = places(asked, given)
    assert (out.asked, out.given, out.placed) == (5, 5, 5)


def test_a_given_cell_answers_for_one_cell_only():
    asked = grid("Item | A | B\nFirst | 5 | 5\nSecond | 7 | 8")
    merged = grid("Item | A | B\nFirst | 5>2\nSecond | 7 | 8")
    out = places(asked, merged)
    assert (out.asked, out.given, out.placed) == (4, 3, 3)


def test_a_table_given_in_two_pieces_is_whole():
    asked = grid("Item | A | B\nOne | 11 | 12\nTwo | 21 | 22\nThree | 31 | 32")
    first = grid("Item | A | B\nOne | 11 | 12")
    second = grid("Item | A | B\nTwo | 21 | 22\nThree | 31 | 32")
    out = places(asked, first, second)
    assert (out.placed, out.given, out.named) == (6, 6, 6)
    # The second page without the repeated header: its first row is taken for one.
    out = places(asked, first, grid("Two | 21 | 22\nThree | 31 | 32"))
    assert (out.placed, out.given, out.named) == (4, 4, 2)


def test_a_page_may_end_inside_a_merged_cell_that_is_printed_again_on_the_next():
    asked = grid(
        "Dye | T | k | E | H\nMV^4 | 25 | 0.022 | 17.2^4 | 12.01^4\n40 | 0.034\n50 | 0.039\n70 | 0.046"
    )
    first = grid("Dye | T | k | E | H\nMV^2 | 25 | 0.022 | 17.2^2 | 12.01^2\n40 | 0.034")
    second = grid("Dye | T | k | E | H\nMV^2 | 50 | 0.039 | 17.2^2 | 12.01^2\n70 | 0.046")
    out = places(asked, first, second)
    assert (out.asked, out.placed, out.named, out.given) == (10, 10, 10, 12)


def test_a_table_that_the_xml_splits_can_be_given_as_one():
    top = grid("Patient | Age | BMI\nP1 | 80 | 21\nP2 | 53 | 26")
    bottom = grid("Patient | Rate | Volume\nP1 | 15 | 456\nP2 | 14 | 447")
    whole = grid(
        "Patient | Age | BMI\nP1 | 80 | 21\nP2 | 53 | 26\nPatient | Rate | Volume\nP1 | 15 | 456\nP2 | 14 | 447"
    )
    out = score_places([[top, bottom]], [(0, whole)])
    assert (out.asked, out.given, out.placed) == (8, 8, 8)
    # In the given table, 15 stands under "Age".
    assert out.named == 4


def test_an_unread_unit_does_not_hide_the_place():
    asked = grid("Strain | Dose (µg)\nE. coli | 40 µg\nL. mono | 20 µg")
    given = grid("Strain | Dose (mg)\nE. coli | 40 mg\nL. mono | 20 mg")
    assert places(asked, given).placed == 2


def test_where_no_header_is_marked_it_has_the_length_that_suits_the_names_best():
    out = places(grid(GROUPS, 2), grid(GROUPS, None))
    assert (out.given, out.placed, out.named) == (8, 8, 8)
    # The second line of the header stands where the XML has an empty row.
    asked = grid("Variable | Convex hull | Total area\n | |\nDensity | .139 | .574")
    given = grid("Variable | Convex | Total\n | hull | area\nDensity | .139 | .574", None)
    assert places(asked, given).named == 2
    # The first two body rows are read as one. They are no part of the header.
    asked = grid("Characteristic | Value\nAge | 38.5\nIncome | 1,136\nWeight | 71.2\nHeight | 170")
    given = grid(
        "Characteristic | Value\nAge Income | 38.5 1,136\nWeight | 71.2\nHeight | 170", None
    )
    out = places(asked, given)
    assert (out.asked, out.given, out.placed, out.named) == (4, 3, 2, 2)


def test_a_cell_without_label_or_name_is_only_asked_for_its_place():
    asked = grid(" | A\nOne | 11\nTwo | 21", head=0)
    out = places(asked, grid(" | A\nOne | 11\nTwo | 21"))
    assert (out.asked, out.placed, out.asked_named, out.given_named) == (2, 2, 0, 0)


def test_owner_by_content_first_and_by_number_where_the_content_does_not_tell():
    one, two = grid("I | A\nx1 | 11\ny1 | 12"), grid("I | B\nx2 | 21\ny2 | 22")
    tables = [("1", [one]), ("2", [two])]
    assert find_owners([("1", one), ("2", two)], tables) == [0, 1]
    assert find_owners([("1", two), (None, one)], tables) == [1, 0]
    other = grid("Q | R\nz | 99")
    assert find_owners([("2", other), (None, other)], tables) == [1, None]


def test_a_misread_header_that_is_printed_again_on_the_next_page_does_not_hide_the_rows():
    head = "Characteristic | Cases (n = 34) | Controls (n = 60) | Men (n = 45) | Women (n = 49)"
    misread = "Charakteristic | Gases (n = 84) | Gontrols (n = 66) | Mon (n = 46) | Woman (n = 40)"
    rows = [f"Item {i} | {i}.5 | NA | NA | NA" for i in range(1, 13)]
    asked = grid("\n".join([head, *rows]))
    # The second header is the better match for the header of the XML, but the rows above it are right.
    for first_page in (2, 10):
        pages = [misread, *rows[:first_page], head, *rows[first_page:]]
        out = places(asked, grid("\n".join(pages)))
        assert (out.asked, out.placed, out.given) == (12, 12, 16), first_page


def test_an_exact_copy_is_right_also_where_a_column_holds_only_zeros():
    sums = " | ".join(["Total", *["0"] * 8, "4", *["0"] * 7])
    table = grid(f"Measure | Site>16\n{sums}\nVisits{' | ' * 9}7{' | ' * 7}")
    out = places(table, table)
    assert (out.asked, out.placed, out.named) == (17, 17, 17)


def test_the_name_inside_a_group_is_asked_for_too():
    asked = grid("Group | Time | Mean\nDrug^2 | Before | 12.1\nAfter | 14.7")
    swapped = grid("Group | Time | Mean\nDrug^2 | After | 12.1\nBefore | 14.7")
    assert places(asked, asked).named == 2
    out = places(asked, swapped)
    assert (out.placed, out.named) == (2, 0)
    assert out.wrong[0] == ("label", "Drug / Before", "Mean", "12.1")
    # A merged label of the reader counts once: "Before" is the third name in its row.
    wide = grid(
        "Task | Group | | Time | Mean\nRecall | Drug>2 | Before | 12.1\nRecall | Drug>2 | After | 14.7"
    )
    assert places(asked, wide).named == 2
    # A number is no name, and a cell is not its own.
    asked = grid("Dye | T | E\nBlue^2 | 25 | 13.3\n40 | 9.9")
    given = grid("Dye | T | E\nBlue | 25 | 13.3\n | 41 | 9.9")
    assert places(asked, given).wrong == [("place", "Blue", "T", "40")]


def test_a_number_in_a_table_that_belongs_nowhere_counts_against_precision():
    asked, other = grid("I | A\nx1 | 11"), grid("Q | R\nz | 99")
    out = score_places([[asked]], [(0, asked), (None, other)])
    assert (out.asked, out.placed, out.given) == (1, 1, 2)


def test_headerless_continuation_grid_inherits_column_names_preserving_physical_head():
    asked = grid("Var | p\nA | 0.01\nB | 0.02", head=1)
    first = grid("Var | p\nA | 0.01", head=1)
    second = grid("B | 0.02", head=0)
    out = places(asked, first, second)
    assert (out.asked, out.given, out.placed) == (2, 2, 2)
    assert (out.asked_named, out.given_named, out.named) == (2, 2, 2)
    assert second.head == 0  # physical header depth untouched

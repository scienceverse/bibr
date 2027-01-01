"""Deterministic document-wide caption ownership tests."""

from __future__ import annotations

import pytest


def _caption(
    caption_id: str,
    text: str,
    object_type: str,
    page: int | None,
    bbox: tuple[float, float, float, float] | None,
    source_index: int,
):
    from bibr.paper_contents import CaptionCandidate

    return CaptionCandidate(caption_id, text, object_type, page, bbox, source_index)


def _target(
    object_id: str,
    object_type: str,
    page: int | None,
    bbox: tuple[float, float, float, float] | None,
    source_index: int,
):
    from bibr.structure.caption_matcher import CaptionTarget

    return CaptionTarget(object_id, object_type, page, bbox, source_index)


def _assigned(captions, targets, **kwargs):
    from bibr.structure.caption_matcher import assign_captions

    return {item.caption_id: item for item in assign_captions(captions, targets, **kwargs)}


def test_required_caption_models_are_frozen_and_trailing_receipt_is_typed():
    from dataclasses import fields, is_dataclass

    from bibr.paper_contents import (
        CaptionAssignment,
        CaptionAssignmentReceipt,
        CaptionCandidate,
        PaperContents,
    )

    assert is_dataclass(CaptionAssignment)
    assert [field.name for field in fields(CaptionAssignment)] == [
        "caption_id",
        "object_id",
        "score",
        "reasons",
        "ambiguous",
    ]
    assignment = CaptionAssignment("caption:1", None, 0.0, ("unmatched",))
    candidate = CaptionCandidate("caption:1", "Figure 1. Result", "figure", 1, None, 0)
    receipt = CaptionAssignmentReceipt((candidate,), (assignment,))

    assert assignment.__dataclass_params__.frozen is True
    assert candidate.__dataclass_params__.frozen is True
    assert receipt.__dataclass_params__.frozen is True
    assert fields(PaperContents)[-1].name == "caption_assignment_receipt"


def test_crossing_reading_order_uses_global_geometry_not_fifo():
    captions = [
        _caption("c2", "Figure 2. Lower", "figure", 1, (500, 300, 900, 330), 0),
        _caption("c1", "Figure 1. Upper", "figure", 1, (100, 110, 480, 140), 1),
    ]
    targets = [
        _target("figure:1", "figure", 1, (100, 150, 480, 280), 3),
        _target("figure:2", "figure", 1, (500, 340, 900, 470), 2),
    ]

    assignments = _assigned(captions, targets)

    assert assignments["c1"].object_id == "figure:1"
    assert assignments["c2"].object_id == "figure:2"


def test_caption_type_is_strict_and_each_target_is_used_once():
    captions = [
        _caption("table", "Table 1. Values", "table", 2, (0, 100, 400, 130), 0),
        _caption("figure", "Figure 1. Plot", "figure", 2, (0, 105, 400, 135), 1),
    ]
    targets = [
        _target("figure:1", "figure", 2, (0, 150, 400, 300), 2),
        _target("table:1", "table", 2, (0, 155, 400, 305), 3),
    ]

    assignments = _assigned(captions, targets)

    assert assignments["table"].object_id == "table:1"
    assert assignments["figure"].object_id == "figure:1"
    assert len({item.object_id for item in assignments.values() if item.object_id}) == 2


def test_horizontal_overlap_and_intervening_object_affect_score():
    caption = _caption("c", "Figure 1. Plot", "figure", 1, (20, 100, 420, 130), 0)
    targets = [
        _target("figure:near", "figure", 1, (25, 145, 425, 260), 1),
        _target("figure:wrong-column", "figure", 1, (550, 135, 950, 250), 2),
        _target("figure:past-intervening", "figure", 1, (20, 270, 420, 390), 3),
    ]

    assignment = _assigned([caption], targets)["c"]

    assert assignment.object_id == "figure:near"
    assert "horizontal_overlap" in assignment.reasons
    assert "intervening_object:0" in assignment.reasons


def test_adjacent_page_is_bounded_and_missing_geometry_abstains():
    captions = [
        _caption("adjacent", "Figure 1. Plot", "figure", 1, (0, 900, 500, 940), 0),
        _caption("missing", "Figure 2. Plot", "figure", 4, None, 5),
    ]
    targets = [
        _target("figure:1", "figure", 2, (0, 20, 500, 300), 1),
        _target("figure:2", "figure", 4, None, 6),
        _target("figure:3", "figure", 4, None, 7),
        _target("figure:far", "figure", 4, (0, 20, 500, 300), 8),
    ]

    assignments = _assigned(captions, targets)

    assert assignments["adjacent"].object_id == "figure:1"
    assert assignments["missing"].object_id is None
    assert "missing_geometry" in assignments["missing"].reasons


def test_adjacent_page_edge_cannot_cross_an_unrelated_same_type_object():
    captions = [
        _caption("c1", "Figure 1. First", "figure", 1, (0, 840, 500, 870), 0),
        _caption("c2", "Figure 2. Next page", "figure", 1, (0, 800, 500, 830), 1),
    ]
    targets = [
        _target("figure:1", "figure", 1, (0, 880, 500, 990), 2),
        _target("figure:2", "figure", 2, (0, 10, 500, 400), 3),
    ]

    assignments = _assigned(captions, targets)

    assert assignments["c1"].object_id == "figure:1"
    assert assignments["c2"].object_id is None


def test_unique_explicit_number_with_missing_geometry_abstains():
    caption = _caption("c", "Figure 7. Plot", "figure", None, None, 0)
    target = _target("figure:physical", "figure", None, None, 1)

    assignment = _assigned([caption], [target])["c"]

    assert assignment.object_id is None
    assert "missing_geometry" in assignment.reasons


def test_unique_explicit_number_does_not_override_contradictory_complete_geometry():
    caption = _caption("c", "Figure 7. Plot", "figure", 1, (0, 20, 200, 60), 0)
    target = _target("figure:physical", "figure", 1, (800, 800, 990, 990), 1)

    assignment = _assigned([caption], [target])["c"]

    assert assignment.object_id is None
    assert "unique_explicit_number" not in assignment.reasons


def test_ambiguity_margin_preserves_candidate_as_unassigned():
    caption = _caption("c", "Figure 1. Plot", "figure", 1, (0, 100, 500, 130), 0)
    targets = [
        _target("figure:left", "figure", 1, (0, 150, 500, 300), 1),
        _target("figure:right", "figure", 1, (0, 150, 500, 300), 2),
    ]

    assignment = _assigned([caption], targets, ambiguity_margin=0.1)["c"]

    assert assignment.object_id is None
    assert assignment.ambiguous is True
    assert "ambiguous" in assignment.reasons


def test_losing_caption_retains_target_contention_evidence():
    captions = [
        _caption("winner", "Figure 1. Full caption", "figure", 1, (0, 310, 500, 340), 1),
        _caption("loser", "Figure 1. Alternate caption", "figure", 1, (0, 300, 500, 330), 2),
    ]
    target = _target("figure:1", "figure", 1, (0, 100, 500, 290), 0)

    assignments = _assigned(captions, [target])
    unassigned = next(item for item in assignments.values() if item.object_id is None)

    assert unassigned.ambiguous is True
    assert "target_contention" in unassigned.reasons


def _split_panel_page_then_numbered_caption():
    """A page of ten split panels (one large box around them, second in
    reading order), then "Figure 2" at the top of the next page above its own
    figure (a preprint's figure pages; issue #133)."""
    captions = [
        _caption(
            "fig2", "Figure 2 Hazard ratios (log scale)", "figure", 2, (80, 152, 894, 219), 20
        ),
    ]
    panels = [
        (121, 156, 473, 316),
        (112, 148, 806, 893),
        (478, 155, 805, 307),
        (108, 333, 474, 485),
        (478, 339, 804, 476),
        (109, 496, 474, 654),
        (479, 520, 803, 641),
        (122, 670, 805, 863),
        (124, 673, 476, 860),
        (477, 670, 803, 854),
    ]
    targets = [
        _target(f"figure:{index}", "figure", 1, box, index) for index, box in enumerate(panels, 1)
    ]
    targets.append(_target("figure:11", "figure", 2, (87, 227, 787, 854), 21))
    return captions, targets


def test_the_page_offset_keeps_a_cross_page_id_match_from_winning():
    """The #133 defect: the previous page's panel that happens to carry id 2
    won on the number bonus. The number is now compared with ids shifted by the
    caption page's offset (read off its clear geometric owner, id 11), so even
    without the option the same-page figure wins."""
    captions, targets = _split_panel_page_then_numbered_caption()

    assert _assigned(captions, targets)["fig2"].object_id == "figure:11"


def test_a_leftover_offset_of_one_does_not_swap_stacked_captions():
    """Two stacked figures, each captioned directly below, whose provisional
    ids run one ahead of the printed numbers (an uncaptioned figure earlier in
    the paper). A raw number bonus pulled each caption onto the figure above."""
    captions = [
        _caption("fig9", "Fig. 9. First example", "figure", 6, (70, 400, 926, 440), 2),
        _caption("fig10", "Fig. 10. Second example", "figure", 6, (70, 717, 926, 757), 4),
    ]
    targets = [
        _target("figure:10", "figure", 6, (71, 284, 925, 397), 1),
        _target("figure:11", "figure", 6, (70, 599, 926, 714), 3),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["fig9"].object_id == "figure:10"
    assert assigned["fig10"].object_id == "figure:11"


def test_same_page_only_leaves_the_same_page_figure_to_its_caption():
    captions, targets = _split_panel_page_then_numbered_caption()

    assignment = _assigned(captions, targets, same_page_only=True)["fig2"]

    assert assignment.object_id == "figure:11"
    assert "same_page" in assignment.reasons


def test_margin_side_caption_right_sidebar_attaches_for_wide_and_narrow_tables():
    """Ubiquity-style right-margin captions (wide and narrow tables, top- or
    bottom-aligned) attach to their horizontally adjacent table."""
    captions = [
        _caption(
            "t2", "Table 2 Attentional engagement (Q6).", "table", 12, (739, 109, 925, 137), 9
        ),
        _caption("t4", "Table 4 Experience (Q2).", "table", 12, (739, 553, 889, 595), 10),
        _caption("t8", "Table 8 Layered profiles.", "table", 13, (738, 467, 905, 521), 22),
    ]
    targets = [
        _target("table:1", "table", 12, (69, 51, 465, 132), 0),
        _target("table:2", "table", 12, (70, 559, 595, 684), 4),
        _target("table:3", "table", 13, (70, 471, 705, 563), 16),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t2"].object_id == "table:1"
    assert "margin_side_caption" in assigned["t2"].reasons
    assert "vertical_overlap" in assigned["t2"].reasons
    assert assigned["t4"].object_id == "table:2"
    assert assigned["t8"].object_id == "table:3"


def test_margin_side_caption_left_sidebar_attaches_to_main_column_float():
    """Springer-style left-margin captions attach to the main-column table beside them."""
    caption = _caption("t3", "Table 3 Binary probit model", "table", 12, (80, 71, 271, 137), 0)
    target = _target("table:3", "table", 12, (288, 72, 918, 863), 1)

    assignment = _assigned([caption], [target], same_page_only=True)["t3"]

    assert assignment.object_id == "table:3"
    assert "margin_side_caption" in assignment.reasons


def test_margin_side_caption_rejects_cross_column_unnumbered_and_intervening_cases():
    """Side-margin matching does not jump across 2-column splits, unnumbered margin
    notes, or horizontally intervening floats of the same type."""
    two_col_caption = _caption("c1", "Table 1. Short title.", "table", 1, (50, 360, 220, 380), 0)
    right_col_table = _target("table:1", "table", 1, (520, 355, 950, 500), 1)
    assert _assigned([two_col_caption], [right_col_table])["c1"].object_id is None

    unnumbered = _caption("c2", "Margin summary note", "table", 2, (740, 200, 920, 260), 0)
    main_table = _target("table:2", "table", 2, (70, 200, 700, 380), 1)
    assert _assigned([unnumbered], [main_table])["c2"].object_id is None

    right_margin = _caption("c3", "Table 3. Overview", "table", 3, (740, 200, 920, 260), 0)
    left_table = _target("table:3", "table", 3, (60, 200, 360, 360), 1)
    middle_table = _target("table:4", "table", 3, (400, 200, 700, 360), 2)
    assigned = _assigned([right_margin], [left_table, middle_table])["c3"]
    assert assigned.object_id == "table:4"


def test_near_contact_bonus_disambiguates_stacked_tables_while_preserving_equidistant_abstention():
    """Stacked tables whose captions directly abut their own table disambiguate cleanly,
    including letter-prefixed appendix labels (A1-A3), while genuinely equidistant
    captions still abstain as ambiguous."""
    captions = [
        _caption("a1", "Table A1 Participants", "table", 10, (54, 108, 480, 121), 0),
        _caption("a2", "Table A2 Time x condition", "table", 10, (54, 608, 480, 621), 2),
        _caption("a3", "Table A3 Cognitive responses", "table", 10, (54, 767, 480, 780), 4),
    ]
    targets = [
        _target("table:1", "table", 10, (54, 121, 945, 551), 1),
        _target("table:2", "table", 10, (54, 621, 945, 723), 3),
        _target("table:3", "table", 10, (54, 780, 945, 920), 5),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["a1"].object_id == "table:1"
    assert assigned["a2"].object_id == "table:2"
    assert assigned["a3"].object_id == "table:3"
    assert "explicit_number" in assigned["a2"].reasons

    equidistant = _caption("eq", "Table 1. Ambiguous", "table", 11, (100, 300, 800, 320), 0)
    above = _target("table:10", "table", 11, (100, 150, 800, 290), 1)
    below = _target("table:11", "table", 11, (100, 335, 800, 480), 2)
    eq_assigned = _assigned([equidistant], [above, below], same_page_only=True)["eq"]
    assert eq_assigned.object_id is None
    assert eq_assigned.ambiguous is True


def test_complete_alternating_table_stack_resolves_only_strictly_preferred_edges():
    from dataclasses import replace

    captions = [
        _caption(f"c{i}", f"Table S{i + 2}. Results", "table", 4, (60, y, 560, y + 15), 2 * i)
        for i, y in enumerate((80, 320, 560))
    ]
    targets = [
        _target(f"table:{i + 9}", "table", 4, (55, y, 930, y + 200), 2 * i + 1)
        for i, y in enumerate((102, 342, 582))
    ]
    assignments = _assigned(captions, targets)
    assert [assignments[c.caption_id].object_id for c in captions] == [t.object_id for t in targets]
    assert "stacked_table_sequence" in assignments["c1"].reasons

    # Genuine ties and incomplete, gapped or differently numbered sequences
    # retain the geometry abstention, even with one clear endpoint.
    for changed in (
        replace(captions[1], bbox=(60, 314.5, 560, 329.5)),
        replace(captions[1], source_index=1),
        replace(captions[1], text="Table S4. Repeated"),
        replace(captions[1], text="Table A3. Other family"),
        replace(captions[1], text="Table S3.2. Different subtable"),
    ):
        assigned = _assigned([captions[0], changed, captions[2]], targets)
        assert assigned["c1"].ambiguous and assigned["c1"].object_id is None
    assert _assigned(captions[:2], targets)["c1"].ambiguous


def test_near_contact_bonus_triggers_offset_vote_past_continuation_table():
    """When a multi-page continuation table shifts provisional ids ahead of printed
    numbers, a caption directly abutting its own table votes the page offset rather
    than getting pulled upward onto the continuation table by a stale id match."""
    captions = [
        _caption("t1", "Table 1. Baseline", "table", 7, (66, 263, 407, 276), 7),
        _caption("t2", "Table 2. Primary outcomes", "table", 8, (66, 659, 932, 700), 22),
    ]
    targets = [
        _target("table:1", "table", 7, (67, 277, 926, 908), 8),
        _target("table:2", "table", 8, (67, 64, 929, 445), 12),
        _target("table:3", "table", 8, (69, 701, 929, 895), 23),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t1"].object_id == "table:1"
    assert assigned["t2"].object_id == "table:3"
    assert "explicit_number_match" in assigned["t2"].reasons


def test_margin_side_caption_attaches_two_column_side_by_side_figures():
    """Two-column layouts where a caption column sits beside a figure (wider than
    the narrow right-margin threshold) attach via margin_side_caption while keeping
    far cross-column abstention intact."""
    right_col_caption = _caption(
        "f5", "Fig. 5 Kaplan-Meier survival curves.", "figure", 6, (500, 120, 880, 220), 4
    )
    left_col_figure = _target("figure:5", "figure", 6, (70, 110, 470, 340), 3)

    left_col_caption = _caption(
        "f4", "Fig. 4 Confocal microscopy panel.", "figure", 5, (70, 420, 440, 520), 2
    )
    right_col_figure = _target("figure:4", "figure", 5, (480, 410, 920, 620), 1)

    assigned = _assigned(
        [right_col_caption, left_col_caption],
        [left_col_figure, right_col_figure],
        same_page_only=True,
    )
    assert assigned["f5"].object_id == "figure:5"
    assert "margin_side_caption" in assigned["f5"].reasons
    assert assigned["f4"].object_id == "figure:4"
    assert "margin_side_caption" in assigned["f4"].reasons


def test_captions_below_their_figures_skip_a_figure_without_a_caption():
    """The number would match the second figure, the place says the third."""
    captions = [
        _caption("c1", "Figure 1. First plot.", "figure", 1, (100, 210, 900, 240), 1),
        _caption("c2", "Figure 2. Second plot.", "figure", 1, (100, 810, 900, 840), 4),
    ]
    targets = [
        _target("figure:1", "figure", 1, (100, 50, 900, 200), 0),
        _target("figure:2", "figure", 1, (100, 450, 900, 550), 2),
        _target("figure:3", "figure", 1, (100, 650, 900, 800), 3),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["c1"].object_id == "figure:1"
    assert assigned["c2"].object_id == "figure:3"


def _paper_with_a_caption_between_two_figures(sides: list[str]):
    """One caption and one figure on each page of *sides*, then a page with two figures."""
    boxes = {"above": (100, 100, 900, 380), "below": (100, 440, 900, 720)}
    captions = [
        _caption(
            f"c{page}", f"Figure {page}. Plot.", "figure", page, (100, 400, 900, 420), 3 * page
        )
        for page in range(1, len(sides) + 2)
    ]
    targets = [
        _target(f"figure:{page}", "figure", page, boxes[side], 3 * page + 1)
        for page, side in enumerate(sides, start=1)
    ]
    last = len(sides) + 1
    targets += [
        _target("figure:98", "figure", last, boxes["above"], 3 * last - 1),
        _target("figure:99", "figure", last, boxes["below"], 3 * last + 1),
    ]
    return _assigned(captions, targets, same_page_only=True)[f"c{last}"].object_id


def test_a_caption_between_two_figures_has_the_one_on_the_papers_usual_side():
    assert _paper_with_a_caption_between_two_figures(["above", "above"]) == "figure:98"
    assert _paper_with_a_caption_between_two_figures(["below", "below"]) == "figure:99"


def test_a_caption_between_two_figures_abstains_without_a_usual_side():
    assert _paper_with_a_caption_between_two_figures(["above"]) is None
    assert _paper_with_a_caption_between_two_figures(["above", "below", "above"]) is None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#146: a caption joined to the right figure is still marked "
        '"explicit_number_mismatch" when the figure\'s running number is another one '
        "than the printed number"
    ),
)
def test_correct_assignment_with_shifted_provisional_id_records_pair_not_mismatch():
    captions = [
        _caption("c1", "Figure 1. First plot.", "figure", 1, (50, 210, 450, 240), 1),
        _caption("c2", "Figure 2. Second plot.", "figure", 1, (550, 760, 950, 790), 4),
    ]
    targets = [
        _target("figure:1", "figure", 1, (50, 50, 450, 200), 0),
        _target("figure:2", "figure", 1, (50, 450, 450, 600), 2),
        _target("figure:3", "figure", 1, (550, 550, 950, 750), 3),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["c2"].object_id == "figure:3"
    assert "explicit_number_mismatch" not in assigned["c2"].reasons


def test_order_consistent_alignment_handles_intervening_uncaptioned_figure():
    captions = [
        _caption("c1", "Figure 1. First plot.", "figure", 1, (100, 210, 900, 240), 1),
        _caption("c2", "Figure 2. Second plot.", "figure", 1, (100, 810, 900, 840), 4),
    ]
    targets = [
        _target("figure:1", "figure", 1, (100, 50, 900, 200), 0),
        _target("figure:2", "figure", 1, (100, 450, 900, 550), 2),
        _target("figure:3", "figure", 1, (100, 650, 900, 800), 3),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["c1"].object_id == "figure:1"
    assert assigned["c2"].object_id == "figure:3"


def test_a_table_caption_does_not_pass_over_a_table_to_one_whose_id_is_its_number():
    """10.1186_s40359-025-03952-x page 7: Tables 3 and 4 fill the right-hand
    column and Table 2 spans the foot of the page, so reading order numbers
    the three tables 2, 3 and 4. "Table 3" sits on the first of them and took
    the second, whose provisional id is 3; the two tables swapped labels."""
    captions = [
        _caption("t3", "Table 3 Standardized factor loadings", "table", 7, (506, 106, 900, 132), 5),
        _caption("t4", "Table 4 The parameter estimates", "table", 7, (507, 305, 874, 318), 8),
        _caption("t2", "Table 2 The model indices", "table", 7, (91, 835, 449, 849), 15),
    ]
    targets = [
        _target("table:2", "table", 7, (506, 131, 905, 265), 6),
        _target("table:3", "table", 7, (506, 316, 905, 436), 9),
        _target("table:4", "table", 7, (91, 848, 905, 924), 16),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t3"].object_id == "table:2"
    assert assigned["t4"].object_id == "table:3"
    assert assigned["t2"].object_id == "table:4"


def test_a_table_caption_under_a_table_set_in_blocks_keeps_the_table_below_it():
    """10.3390_diagnostics16233950 page 20: Table 10 is set in three blocks,
    which take the provisional ids 10, 11 and 12. "Table 11", printed under
    the third block and on its own table, took the second block."""
    captions = [
        _caption(
            "t10", "Table 10. Image-level classification", "table", 20, (272, 88, 942, 143), 1
        ),
        _caption(
            "t11", "Table 11. Segmentation before and after", "table", 20, (272, 725, 942, 765), 6
        ),
    ]
    targets = [
        _target("table:10", "table", 20, (274, 147, 942, 333), 2),
        _target("table:11", "table", 20, (275, 346, 939, 512), 3),
        _target("table:12", "table", 20, (275, 513, 939, 690), 4),
        _target("table:13", "table", 20, (275, 774, 941, 911), 7),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t10"].object_id == "table:10"
    assert assigned["t11"].object_id == "table:13"
    assert "explicit_number_match" not in assigned["t11"].reasons


def test_a_figure_caption_still_reaches_past_a_panel_to_the_one_with_its_number():
    captions = [
        _caption("f3", "Figure 3. Two panels", "figure", 4, (100, 500, 480, 530), 3),
        _caption("f5", "Figure 5. Another", "figure", 4, (520, 500, 900, 530), 5),
    ]
    targets = [
        _target("figure:3", "figure", 4, (100, 100, 480, 290), 1),
        _target("figure:4", "figure", 4, (100, 300, 480, 490), 2),
        _target("figure:5", "figure", 4, (520, 300, 900, 490), 4),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["f5"].object_id == "figure:5"
    assert assigned["f3"].object_id == "figure:3"
    assert "explicit_number_match" in assigned["f3"].reasons


def test_missing_final_table_body_uses_documents_usual_caption_side_not_closer_wrong_side():
    """Tables XI and XII establish captions-above-table; on page 3, Table XIV's body
    disappeared so Table XIV sits 3 units below Table XIII's body while Table XIII sits
    15 units above it. Table XIII must keep its table and Table XIV must abstain."""
    captions = [
        _caption("t11", "Table XI. First", "table", 1, (100, 100, 800, 125), 0),
        _caption("t12", "Table XII. Second", "table", 2, (100, 100, 800, 125), 2),
        _caption("t13", "Table XIII. Scores for treatment", "table", 3, (100, 100, 800, 125), 4),
        _caption("t14", "Table XIV. Scores for controls", "table", 3, (100, 368, 800, 393), 6),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 1),
        _target("table:2", "table", 2, (100, 140, 800, 365), 3),
        _target("table:3", "table", 3, (100, 140, 800, 365), 5),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t11"].object_id == "table:1"
    assert assigned["t12"].object_id == "table:2"
    assert assigned["t13"].object_id == "table:3"
    assert assigned["t14"].object_id is None


def test_missing_first_table_body_with_captions_below_tables_assigns_usual_side():
    """Mirror image with captions below tables: Tables XI and XII establish caption_after;
    on page 3, Table XIII's body above its caption disappeared, leaving Table XIV's body
    between Table XIII (gap 3 above) and Table XIV (gap 15 below)."""
    captions = [
        _caption("t11", "Table XI. First", "table", 1, (100, 380, 800, 405), 1),
        _caption("t12", "Table XII. Second", "table", 2, (100, 380, 800, 405), 3),
        _caption("t13", "Table XIII. Scores for treatment", "table", 3, (100, 100, 800, 125), 4),
        _caption("t14", "Table XIV. Scores for controls", "table", 3, (100, 368, 800, 393), 6),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 0),
        _target("table:2", "table", 2, (100, 140, 800, 365), 2),
        _target("table:3", "table", 3, (100, 128, 800, 353), 5),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t11"].object_id == "table:1"
    assert assigned["t12"].object_id == "table:2"
    assert assigned["t13"].object_id is None
    assert assigned["t14"].object_id == "table:3"


@pytest.mark.parametrize(
    "preceding_sides",
    [
        [],
        ["above"],
        ["above", "below", "above"],
    ],
    ids=["no preceding pages", "one preceding page", "mixed preceding sides"],
)
def test_opposite_side_table_contention_abstains_without_established_usual_side(preceding_sides):
    """Without two unanimous preceding captions establishing caption position, two
    differently numbered captions straddling one table body must both abstain rather
    than awarding the table to whichever caption sits slightly closer."""
    captions = []
    targets = []
    for idx, side in enumerate(preceding_sides, start=1):
        cap_box = (100, 100, 800, 125) if side == "above" else (100, 380, 800, 405)
        tbl_box = (100, 140, 800, 365)
        captions.append(
            _caption(f"pre{idx}", f"Table {idx}. Prior", "table", idx, cap_box, 2 * idx)
        )
        targets.append(_target(f"table:{idx}", "table", idx, tbl_box, 2 * idx + 1))
    page = len(preceding_sides) + 1
    base = 2 * page + 2
    captions.extend(
        [
            _caption(
                "t13", "Table XIII. Scores for treatment", "table", page, (100, 100, 800, 125), base
            ),
            _caption(
                "t14",
                "Table XIV. Scores for controls",
                "table",
                page,
                (100, 368, 800, 393),
                base + 2,
            ),
        ]
    )
    targets.append(_target(f"table:{page}", "table", page, (100, 140, 800, 365), base + 1))

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t13"].object_id is None
    assert assigned["t13"].ambiguous is True
    assert assigned["t14"].object_id is None
    assert assigned["t14"].ambiguous is True


def test_uncaptioned_continuation_with_tight_next_table_caption_follows_usual_side():
    """An uncaptioned continuation of Table 2 ends just 3 units above Table 3's caption
    and shares provisional id 3; usual side (caption_before) must still give Table 3 its
    own body below it rather than stealing the continuation above it."""
    captions = [
        _caption("t1", "Table 1. First", "table", 1, (100, 100, 800, 125), 0),
        _caption("t2", "Table 2. Second", "table", 2, (100, 100, 800, 125), 2),
        _caption("t3", "Table 3. Third", "table", 3, (100, 368, 800, 393), 5),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 1),
        _target("table:2", "table", 2, (100, 140, 800, 880), 3),
        _target("table:3", "table", 3, (100, 64, 800, 365), 4),
        _target("table:4", "table", 3, (100, 408, 800, 633), 6),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t1"].object_id == "table:1"
    assert assigned["t2"].object_id == "table:2"
    assert assigned["t3"].object_id == "table:4"


def test_touching_caption_box_with_one_pixel_vertical_overlap_still_counts_as_above():
    """Layout boxes of captions directly above a table often overlap its top edge by
    1-2 pixels (recording vertical_overlap instead of caption_before). An earlier
    orphaned caption must still not jump over a touching caption to claim its table."""
    captions = [
        _caption("t6", "Table 6. Missing body", "table", 6, (115, 117, 458, 130), 0),
        _caption("t7", "Table 7. Surviving table", "table", 6, (117, 509, 487, 521), 1),
    ]
    targets = [
        _target("table:6", "table", 6, (117, 520, 881, 737), 2),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t6"].object_id is None
    assert assigned["t7"].object_id == "table:6"


def test_arabic_numbering_with_missing_first_body_does_not_jump_over_intervening_caption():
    """When Table 3's body disappears above Table 4 and Table 4's body takes provisional
    id table:3, Table 3 must not jump over Table 4 to claim table:3 via provisional id."""
    captions = [
        _caption("t1", "Table 1. First", "table", 1, (100, 100, 800, 125), 0),
        _caption("t2", "Table 2. Second", "table", 2, (100, 100, 800, 125), 2),
        _caption("t3", "Table 3. Scores for treatment", "table", 3, (100, 100, 800, 125), 4),
        _caption("t4", "Table 4. Scores for controls", "table", 3, (100, 368, 800, 393), 5),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 1),
        _target("table:2", "table", 2, (100, 140, 800, 365), 3),
        _target("table:3", "table", 3, (100, 408, 800, 633), 6),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t3"].object_id is None
    assert assigned["t4"].object_id == "table:3"


def test_arabic_captions_below_with_missing_first_body_does_not_let_provisional_id_override_usual_side():
    """Captions below tables with Arabic numbering: Table 3's body is missing so Table 4's
    body gets provisional table:3. Usual side (caption_after) must still assign Table 4."""
    captions = [
        _caption("t1", "Table 1. First", "table", 1, (100, 380, 800, 405), 1),
        _caption("t2", "Table 2. Second", "table", 2, (100, 380, 800, 405), 3),
        _caption("t3", "Table 3. Scores for treatment", "table", 3, (100, 100, 800, 125), 4),
        _caption("t4", "Table 4. Scores for controls", "table", 3, (100, 368, 800, 393), 6),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 0),
        _target("table:2", "table", 2, (100, 140, 800, 365), 2),
        _target("table:3", "table", 3, (100, 128, 800, 353), 5),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t3"].object_id is None
    assert assigned["t4"].object_id == "table:3"


def test_orphan_caption_at_bottom_of_three_table_page_does_not_poison_usual_side():
    """On a page with Tables XIII, XIV and an orphan Table XV whose body disappeared,
    Table XIV sits between table:3 and table:4; Table XV must not vote caption_after
    and steal table:4 from Table XIV."""
    captions = [
        _caption("t11", "Table XI. First", "table", 1, (100, 100, 800, 125), 0),
        _caption("t12", "Table XII. Second", "table", 2, (100, 100, 800, 125), 2),
        _caption("t13", "Table XIII. Third", "table", 3, (100, 100, 800, 125), 4),
        _caption("t14", "Table XIV. Fourth", "table", 3, (100, 303, 800, 328), 6),
        _caption("t15", "Table XV. Fifth", "table", 3, (100, 503, 800, 528), 8),
    ]
    targets = [
        _target("table:1", "table", 1, (100, 140, 800, 365), 1),
        _target("table:2", "table", 2, (100, 140, 800, 365), 3),
        _target("table:3", "table", 3, (100, 140, 800, 300), 5),
        _target("table:4", "table", 3, (100, 343, 800, 500), 7),
    ]

    assigned = _assigned(captions, targets, same_page_only=True)

    assert assigned["t13"].object_id == "table:3"
    assert assigned["t14"].object_id == "table:4"
    assert assigned["t15"].object_id is None

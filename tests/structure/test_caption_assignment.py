"""Deterministic document-wide caption ownership tests."""

from __future__ import annotations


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


def test_alphanumeric_and_supplement_labels_get_explicit_number_without_mismatch():
    from bibr.structure.caption_matcher import _NUMBERED_CAPTION_RE

    cases = [
        ("Table S1. Sensitivity checks", "table", "table:3"),
        ("Figure A1: Appendix traces", "figure", "figure:4"),
        ("Table 2.1. Stratified cohort", "table", "table:7"),
        ("Fig. 1a. Dose response", "figure", "figure:5"),
        ("Supplementary Table 4: Extra outcomes", "table", "table:9"),
    ]
    for text, kind, object_id in cases:
        assert _NUMBERED_CAPTION_RE.match(text) is not None
        caption = _caption("c", text, kind, 1, (100, 100, 500, 130), 0)
        unnumbered = _caption("u", "Panel summary", kind, 1, (100, 140, 500, 170), 2)
        target = _target(object_id, kind, 1, (100, 200, 500, 400), 1)

        assigned = _assigned([caption, unnumbered], [target])
        assert assigned["c"].object_id == object_id, text
        assert "explicit_number" in assigned["c"].reasons
        assert "explicit_number_mismatch" not in assigned["c"].reasons
        assert "explicit_number_match" not in assigned["c"].reasons

    # eLife-style figure supplement caption must not match parent label "1".
    sup_caption = _caption(
        "sup", "Figure 1—figure supplement 1. Extra", "figure", 1, (100, 410, 500, 440), 1
    )
    fig_target = _target("figure:1", "figure", 1, (100, 100, 500, 400), 0)
    sup_assigned = _assigned([sup_caption], [fig_target])["sup"]
    assert sup_assigned.object_id == "figure:1"
    assert "explicit_number" not in sup_assigned.reasons
    assert sup_assigned.score > 0


def test_wide_margin_horizontal_side_caption_matches_without_breaking_rotated():
    # Wide-margin Nature/PNAS/PLOS side caption (width=220 > 80, gap=40 <= 150)
    side_cap = _caption("side", "Figure 1. Side legend", "figure", 1, (720, 140, 940, 320), 1)
    fig = _target("figure:1", "figure", 1, (80, 100, 680, 420), 0)

    assigned = _assigned([side_cap], [fig])["side"]
    assert assigned.object_id == "figure:1"
    assert "side_caption" in assigned.reasons
    assert "vertical_overlap" in assigned.reasons

    # Rotated thin vertical caption still reports rotated_side_caption.
    rot_cap = _caption("rot", "Figure 1. Rotated", "figure", 1, (20, 150, 70, 350), 1)
    rot_assigned = _assigned([rot_cap], [fig])["rot"]
    assert rot_assigned.object_id == "figure:1"
    assert "rotated_side_caption" in rot_assigned.reasons

    # Beyond horizontal_gap > 150 or insufficient vertical overlap does not match.
    far_cap = _caption("far", "Figure 1. Too far", "figure", 1, (860, 140, 980, 320), 1)
    assert _assigned([far_cap], [fig])["far"].object_id is None


def test_directional_prior_breaks_symmetric_ties_but_remains_soft():
    # Equidistant table caption sits symmetrically between two tables -> prefers caption_before (below table).
    tbl_cap = _caption("tc", "Table summary", "table", 1, (100, 300, 500, 330), 1)
    tbl_above = _target("table:above", "table", 1, (100, 100, 500, 280), 0)
    tbl_below = _target("table:below", "table", 1, (100, 350, 500, 530), 2)

    tbl_assigned = _assigned([tbl_cap], [tbl_above, tbl_below])["tc"]
    assert tbl_assigned.object_id == "table:below"
    assert "directional_prior" in tbl_assigned.reasons

    # Equidistant figure caption sits symmetrically between two figures -> prefers caption_after (above caption).
    fig_cap = _caption("fc", "Figure summary", "figure", 1, (100, 300, 500, 330), 1)
    fig_above = _target("figure:above", "figure", 1, (100, 100, 500, 280), 0)
    fig_below = _target("figure:below", "figure", 1, (100, 350, 500, 530), 2)

    fig_assigned = _assigned([fig_cap], [fig_above, fig_below])["fc"]
    assert fig_assigned.object_id == "figure:above"
    assert "directional_prior" in fig_assigned.reasons

    # Soft prior does NOT override strong proximity (gap 10 above vs gap 200 below for a table).
    near_above = _target("table:near", "table", 1, (100, 100, 500, 290), 0)
    far_below = _target("table:far", "table", 1, (100, 530, 500, 720), 2)
    assert _assigned([tbl_cap], [near_above, far_below])["tc"].object_id == "table:near"


def test_post_hungarian_ambiguity_resolves_contention_via_other_captions():
    # Caption c1 is equidistant between figure:1 and figure:2 (local margin = 0.0),
    # while caption c2 strongly owns figure:2. Global Hungarian resolves contention
    # so c1 matches figure:1 instead of being discarded pre-solve as ambiguous.
    c1 = _caption("c1", "Figure summary", "figure", 1, (100, 300, 500, 330), 1)
    c2 = _caption("c2", "Figure 2. Specific", "figure", 1, (100, 540, 500, 570), 3)
    t1 = _target("figure:1", "figure", 1, (100, 100, 500, 280), 0)
    t2 = _target("figure:2", "figure", 1, (100, 350, 500, 530), 2)

    assigned = _assigned([c1, c2], [t1, t2], ambiguity_margin=0.25)
    assert assigned["c1"].object_id == "figure:1"
    assert assigned["c1"].ambiguous is False
    assert assigned["c2"].object_id == "figure:2"
    assert assigned["c2"].ambiguous is False

    # If an extra equidistant free target t3 remains unassigned, c1 is still ambiguous.
    t3 = _target("figure:3", "figure", 1, (100, 100, 500, 280), 4)
    assigned_with_free = _assigned([c1, c2], [t1, t2, t3], ambiguity_margin=0.25)
    assert assigned_with_free["c2"].object_id == "figure:2"
    assert assigned_with_free["c1"].object_id is None
    assert assigned_with_free["c1"].ambiguous is True
    assert "ambiguous" in assigned_with_free["c1"].reasons

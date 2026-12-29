"""Post-assembly figure-panel merging and table continuation normalization.

Synthetic cases cover panels with uppercase, numeric, or empty captions and a separate numbered caption, plus repeated captions across table pages. Normalization must preserve physical float parts and their provenance."""

from __future__ import annotations

import pandas as pd
import pytest

from bibr.paper_contents import PaperFigure, PaperTable, Provenance
from bibr.structure.floats_normalize import (
    merge_figure_panels_with_remap,
    merge_table_continuations_with_remap,
)


def merge_figure_panels(figures):
    return merge_figure_panels_with_remap(figures)[0]


def merge_table_continuations(tables):
    return merge_table_continuations_with_remap(tables)[0]


def _fig(fid: int, page: int, caption: str | None, image: str | None = None) -> PaperFigure:
    return PaperFigure(
        figure_id=fid,
        section_id=0,
        image_b64=image,
        caption=caption,
        page_number=page,
    )


def _fig_at(
    fid: int, page: int, caption: str | None, bbox: tuple[float, float, float, float]
) -> PaperFigure:
    fig = _fig(fid, page, caption)
    fig.provenance = [Provenance(page_no=page, bbox=bbox)]
    return fig


def _tbl(tid: int, page: int, caption: str | None, df: pd.DataFrame | None = None) -> PaperTable:
    if df is None:
        df = pd.DataFrame([["x", "y"]], columns=["c1", "c2"])
    return PaperTable(
        table_id=tid,
        df=df,
        tbl_html=df.to_html(index=False),
        section_id=0,
        caption=caption,
        page_number=page,
    )


class TestMergeFigurePanels:
    def test_uppercase_panel_letters_collapse_into_labeled_figure(self):
        """10.1002_mco2.132 page-4 pattern: A..F panels then 'FIGURE 1 …'."""
        figures = [
            *(_fig(i + 1, 4, letter, image=f"img{i}") for i, letter in enumerate("ABCDEF")),
            _fig(7, 4, "FIGURE 1 Identification and phenotype analysis"),
        ]
        out = merge_figure_panels(figures)
        assert len(out) == 1
        assert out[0].caption == "FIGURE 1 Identification and phenotype analysis"
        assert out[0].figure_id == 1
        # The labeled figure had no crop of its own — adopt one from a panel.
        assert out[0].image_b64 == "img0"

    def test_bare_digit_and_empty_captions_merge_too(self):
        """mco2.132 page-6 pattern: A..H panels + a bare '1' + empty caption."""
        figures = [
            _fig(1, 6, "A"),
            _fig(2, 6, None),
            _fig(3, 6, "1"),
            _fig(4, 6, "FIGURE 2 Preparation and selection"),
        ]
        out = merge_figure_panels(figures)
        assert len(out) == 1
        assert out[0].caption == "FIGURE 2 Preparation and selection"

    def test_two_groups_on_same_page_bind_to_nearest_following_label(self):
        figures = [
            _fig(1, 12, "A"),
            _fig(2, 12, "FIGURE 4 First group"),
            _fig(3, 12, "B"),
            _fig(4, 12, "FIGURE 5 Second group"),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == ["FIGURE 4 First group", "FIGURE 5 Second group"]
        # The printed label is the id: renumbering positionally from 1 made a
        # body mention of "Figure 4" resolve to whatever landed in slot 4.
        assert [f.figure_id for f in out] == [4, 5]

    def test_panels_after_label_fall_back_to_preceding_target(self):
        figures = [
            _fig(1, 3, "Figure 2: Flow diagram"),
            _fig(2, 3, "(a)"),
            _fig(3, 3, "b"),
        ]
        out = merge_figure_panels(figures)
        assert len(out) == 1
        assert out[0].caption == "Figure 2: Flow diagram"

    def test_panels_do_not_merge_across_pages(self):
        figures = [
            _fig(1, 4, "A"),
            _fig(2, 5, "FIGURE 1 On the next page"),
        ]
        out = merge_figure_panels(figures)
        assert len(out) == 2

    def test_bare_panel_joins_spatially_adjacent_figure(self):
        """Two labelled figures on one page, each with its own co-located
        panel: geometry beats list order, so neither panel is stolen."""
        figures = [
            _fig_at(1, 3, "Figure 1. Response curves.", (100, 80, 480, 300)),
            _fig_at(2, 3, "B", (520, 80, 900, 300)),
            _fig_at(3, 3, "Figure 2. Dose effects.", (100, 560, 480, 800)),
            _fig_at(4, 3, "B", (520, 560, 900, 800)),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == [
            "Figure 1. Response curves.",
            "Figure 2. Dose effects.",
        ]
        assert [p.bbox for p in out[0].provenance] == [
            (100, 80, 480, 300),
            (520, 80, 900, 300),
        ]
        assert [p.bbox for p in out[1].provenance] == [
            (100, 560, 480, 800),
            (520, 560, 900, 800),
        ]

    def test_tall_panel_stack_far_from_its_caption_still_merges(self):
        """No near group (the captioned panel sits low on the page): the order
        rule still absorbs the bare markers, as without geometry."""
        figures = [
            _fig_at(1, 3, "A", (100, 60, 900, 300)),
            _fig_at(2, 3, "B", (100, 320, 900, 560)),
            _fig_at(3, 3, "Figure 1. Three conditions.", (100, 580, 900, 820)),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == ["Figure 1. Three conditions."]
        assert sorted(p.bbox for p in out[0].provenance) == [
            (100, 60, 900, 300),
            (100, 320, 900, 560),
            (100, 580, 900, 820),
        ]

    def test_bare_panel_far_from_every_group_keeps_the_order_rule(self):
        """Geometry only decides among near groups: a panel near none of them
        goes to the following figure, not merely the closest one."""
        figures = [
            _fig_at(1, 3, "Figure 1. Early.", (100, 60, 900, 200)),
            _fig_at(2, 3, "B", (100, 450, 900, 550)),
            _fig_at(3, 3, "Figure 2. Late.", (100, 850, 900, 950)),
        ]
        out = merge_figure_panels(figures)
        assert [len(f.provenance) for f in out] == [1, 2]
        assert (100, 450, 900, 550) in [p.bbox for p in out[1].provenance]

    def test_caption_less_image_keeps_the_id_order_rule(self):
        """A caption-less image printed just above the next figure is not
        absorbed by it: pass 2 reads list order by id, as before, and the
        survivors keep document order."""
        figures = [
            _fig_at(12, 13, None, (283, 168, 635, 312)),
            _fig_at(10, 13, "Figure 10. Cracked specimen.", (280, 409, 483, 505)),
            _fig_at(11, 13, "Figure 11. Relative sides.", (282, 617, 464, 824)),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == [
            None,
            "Figure 10. Cracked specimen.",
            "Figure 11. Relative sides.",
        ]
        assert [len(f.provenance) for f in out] == [1, 1, 1]

    def test_merged_survivors_keep_document_order(self):
        """After a merge, survivors come back in the caller's order, not by id."""
        figures = [
            _fig_at(9, 3, None, (100, 850, 900, 950)),
            _fig_at(1, 3, "Figure 1. Early.", (100, 60, 480, 300)),
            _fig_at(2, 3, "B", (520, 60, 900, 300)),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == [None, "Figure 1. Early."]

    def test_bare_panel_without_geometry_keeps_order_rule(self):
        """Guard: with no bboxes the following-then-preceding order rule
        still applies."""
        figures = [
            _fig(1, 12, "A"),
            _fig(2, 12, "FIGURE 4 First group"),
            _fig(3, 12, "B"),
            _fig(4, 12, "FIGURE 5 Second group"),
        ]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == ["FIGURE 4 First group", "FIGURE 5 Second group"]

    def test_page1_uncaptioned_masthead_logo_is_kept(self):
        """A page-1 header-strip crop looks like a journal logo, but dropping
        it here would contradict the ownership layer's printed-id
        reconciliation (see test_pdf_parser_media_ownership). Merging never
        deletes; furniture suppression belongs upstream."""
        from bibr.paper_contents import Provenance

        logo = _fig(1, 1, None)
        logo.provenance = [Provenance(page_no=1, bbox=(700, 20, 950, 90))]  # header strip
        figures = [logo, _fig(2, 3, "Figure 1: Real figure")]
        out = merge_figure_panels(figures)
        assert [f.caption for f in out] == [None, "Figure 1: Real figure"]

    def test_page1_uncaptioned_body_image_kept(self):
        """A large mid-page uncaptioned image (e.g. graphical abstract) is
        content, not masthead furniture — only the top strip is dropped."""
        from bibr.paper_contents import Provenance

        art = _fig(1, 1, None)
        art.provenance = [Provenance(page_no=1, bbox=(100, 400, 900, 800))]
        figures = [art, _fig(2, 3, "Figure 1: Real figure")]
        out = merge_figure_panels(figures)
        assert len(out) == 2

    def test_page1_uncaptioned_without_bbox_kept(self):
        """No spatial info → cannot tell furniture from content; keep it."""
        figures = [_fig(1, 1, None), _fig(2, 3, "Figure 1: Real figure")]
        out = merge_figure_panels(figures)
        assert len(out) == 2

    def test_empty_caption_far_from_labeled_figure_not_absorbed(self):
        """Mirrors the parser contract: an uncaptioned figure far from the
        labeled figure on the same page is its own figure."""
        from bibr.paper_contents import Provenance

        far = _fig(1, 2, None)
        far.provenance = [Provenance(page_no=2, bbox=(100, 700, 500, 900))]
        target = _fig(2, 2, "Figure 1: Correct")
        target.provenance = [Provenance(page_no=2, bbox=(100, 85, 500, 300))]
        out = merge_figure_panels([far, target])
        assert len(out) == 2

    @pytest.mark.parametrize("caption", [None, "A"])
    @pytest.mark.parametrize(("label", "left"), [(None, 1), ("2", 2)])
    def test_a_figure_that_got_its_label_from_the_page_is_no_panel(self, caption, label, left):
        """Layout can miss the caption of a figure that stands next to another."""
        near = _fig_at(1, 4, caption, (100, 100, 500, 300))
        near.label = label
        target = _fig_at(2, 4, "Figure 3: Correct", (100, 320, 500, 500))
        assert len(merge_figure_panels([near, target])) == left

    def test_uncaptioned_figure_beyond_page1_is_kept(self):
        figures = [_fig(1, 5, None)]
        out = merge_figure_panels(figures)
        assert len(out) == 1

    def test_page1_uncaptioned_kept_when_doc_has_no_labeled_figures(self):
        """An uncaptioned image may be the document's actual content (and is
        the contract of many existing parser tests); only treat it as journal
        furniture when the paper otherwise captions its figures."""
        figures = [_fig(1, 1, None)]
        out = merge_figure_panels(figures)
        assert len(out) == 1

    def test_panel_markers_without_target_are_kept(self):
        """No same-page labeled figure → nothing to merge into; keep as-is."""
        figures = [_fig(1, 7, "A"), _fig(2, 7, "B")]
        out = merge_figure_panels(figures)
        assert len(out) == 2

    def test_descriptive_captions_are_never_treated_as_panels(self):
        """'A randomized trial …' starts with a bare letter but is a caption."""
        figures = [
            _fig(1, 2, "A randomized trial of something"),
            _fig(2, 2, "Figure 1: The real one"),
        ]
        out = merge_figure_panels(figures)
        assert len(out) == 2

    def test_provenance_accumulates_on_merge(self):
        from bibr.paper_contents import Provenance

        panel = _fig(1, 4, "A")
        panel.provenance = [Provenance(page_no=4, bbox=(0, 0, 10, 10))]
        target = _fig(2, 4, "FIGURE 1 Cap")
        target.provenance = [Provenance(page_no=4, bbox=(0, 20, 10, 30))]
        out = merge_figure_panels([panel, target])
        assert len(out) == 1
        assert len(out[0].provenance) == 2

    def test_absorbed_panel_parts_are_conserved(self):
        """``parts`` records every physical crop that fed a logical figure.
        Absorbing a panel must carry its parts across, exactly as the inline
        ownership merge in ``parse_media`` does — otherwise the panel's
        page/bbox/image payload is destroyed."""
        from bibr.paper_contents import PaperFigurePart

        panel = _fig(1, 4, "A", image="img-a")
        panel.parts = [PaperFigurePart(page_number=4, bbox=(0, 0, 10, 10), image_b64="img-a")]
        target = _fig(2, 4, "FIGURE 1 Cap", image="img-main")
        target.parts = [PaperFigurePart(page_number=4, bbox=(0, 20, 10, 30), image_b64="img-main")]

        out = merge_figure_panels([panel, target])

        assert len(out) == 1
        assert len(out[0].parts) == 2
        assert [p.image_b64 for p in out[0].parts] == ["img-main", "img-a"]

    def test_absorbed_panels_composite_into_the_whole_figure_image(self):
        import base64
        import io

        from PIL import Image

        from bibr.paper_contents import PaperFigurePart

        def crop(color):
            out = io.BytesIO()
            Image.new("RGB", (10, 10), color).save(out, format="PNG")
            return base64.b64encode(out.getvalue()).decode("ascii")

        panel = _fig(1, 4, "A", image=crop("red"))
        panel.parts = [
            PaperFigurePart(page_number=4, bbox=(0, 0, 10, 10), image_b64=panel.image_b64)
        ]
        target = _fig(2, 4, "FIGURE 1 Cap", image=crop("blue"))
        target.parts = [
            PaperFigurePart(page_number=4, bbox=(0, 20, 10, 30), image_b64=target.image_b64)
        ]

        (figure,) = merge_figure_panels([panel, target])

        image = Image.open(io.BytesIO(base64.b64decode(figure.image_b64 or "")))
        assert image.size == (10, 30)


class TestMergeTableContinuations:
    def test_continued_pages_concatenate_into_first_table(self):
        """10.1186_s13002-018-0260-5 pattern: Table 1 once per page 4..6."""
        caption = "Table 1 Inventory of medicinal plants traded in the market"
        df1 = pd.DataFrame([["a", "1"]], columns=["Species", "Uses"])
        df2 = pd.DataFrame([["b", "2"]], columns=["Species", "Uses"])
        df3 = pd.DataFrame([["c", "3"]], columns=["Species", "Uses"])
        tables = [
            _tbl(1, 4, caption, df1),
            _tbl(2, 5, f"{caption} (Continued)", df2),
            _tbl(3, 6, f"{caption} (Continued)", df3),
            _tbl(4, 20, "Table 2 The used parts of medicinal plants"),
        ]
        out = merge_table_continuations(tables)
        assert len(out) == 2
        assert out[0].caption == caption
        assert out[0].df["Species"].tolist() == ["a", "b", "c"]
        assert out[0].page_number == 4
        assert [t.table_id for t in out] == [1, 2]

    def test_continued_marker_alone_suffices_with_matching_label(self):
        tables = [
            _tbl(1, 4, "Table 3 Full caption text"),
            _tbl(2, 5, "Table 3 (Continued)"),
        ]
        out = merge_table_continuations(tables)
        assert len(out) == 1
        assert len(out[0].df) == 2

    def test_a_different_dotted_label_is_not_a_continuation(self):
        """Table 3.2 shares the number 3 with Table 3.1, not the label."""
        tables = [
            _tbl(1, 4, "Table 3.1 Participants"),
            _tbl(2, 5, "Table 3.2 Participants (Continued)"),
        ]
        out = merge_table_continuations(tables)
        assert [t.caption for t in out] == [
            "Table 3.1 Participants",
            "Table 3.2 Participants (Continued)",
        ]

    def test_same_label_without_marker_not_merged(self):
        """Two genuinely different tables that happen to share a label."""
        tables = [
            _tbl(1, 4, "Table 1 First thing"),
            _tbl(2, 9, "Table 1 A completely different thing"),
        ]
        out = merge_table_continuations(tables)
        assert len(out) == 2

    def test_repeated_caption_without_marker_not_merged(self):
        """A verbatim-repeated caption is not sufficient evidence: the inline
        ownership layer refuses to merge across an intervening section
        heading, and this pass cannot see that."""
        tables = [
            _tbl(1, 4, "Table 7. Values"),
            _tbl(2, 5, "Table 7. Values"),
        ]
        out = merge_table_continuations(tables)
        assert len(out) == 2

    @pytest.mark.parametrize(
        "caption",
        [
            "Table 2. Cont.",
            "Table 2 continued",
            "TABLE 2 Continued",
            "Table 2. Continued.",
            "Table 2 | Contd",
            "Table 2 (Cont.)",
            "Table 2 Uses (cont'd)",
            "Table 2 Uses (continued )",
        ],
    )
    def test_a_caption_that_says_continued_joins_the_first_page(self, caption):
        """The label and the word and nothing else, or the word in brackets
        at the end: 10.3390_nano16231606 prints "Table 2. Cont." over every
        later page of Table 2."""
        tables = [_tbl(1, 4, "Table 2. Plant-mediated gold systems"), _tbl(2, 5, caption)]
        out = merge_table_continuations(tables)
        assert [t.caption for t in out] == ["Table 2. Plant-mediated gold systems"]
        assert len(out[0].df) == 2

    @pytest.mark.parametrize(
        "caption",
        [
            "Table 2. Continued use of the drug by group",
            "Table 2 Trials that were continued",
            "Table 2. Cont. rates by site",
            "Table 2. Contact details",
            "Table 2. Uses, continued",
            "Table 2 (continued). Uses",
        ],
    )
    def test_the_word_among_other_words_is_not_a_continuation(self, caption):
        tables = [_tbl(1, 4, "Table 2. Plant-mediated gold systems"), _tbl(2, 5, caption)]
        assert len(merge_table_continuations(tables)) == 2

    @pytest.mark.parametrize(
        ("first", "page"),
        [
            # The second half of a correlation matrix: other variables as columns.
            (["", "M", "SD", "1", "2"], ["", "3", "4"]),
            # Two further studies as columns.
            (["Item", "Doe [1]", "Roe [2]", "Poe [3]"], ["Item", "Loe [4]", "Moe [5]"]),
            # Two columns read as one, and one read as two.
            (["Study", "Country", "Sample", "Setting"], ["Study", "Country", "Sample Setting"]),
            (["Study", "Sample"], ["Study", "", "Sample"]),
            # One group's columns, and nothing says whose they are.
            (["Item", "M", "SD", "M", "SD"], ["Item", "M", "SD"]),
            # The same names in another order.
            (["Item", "M", "SD", "p"], ["Item", "p", "M"]),
            # No names.
            (["Item", "M", "SD"], [0, 1]),
            (["Item", "M", "SD"], ["", ""]),
        ],
    )
    def test_a_page_with_other_columns_stays_a_table_of_its_own(self, first, page):
        """Joined by position, its values would stand under the names of other columns."""
        above = pd.DataFrame([[f"a{i}" for i in range(len(first))]], columns=first)
        below = pd.DataFrame([[f"b{i}" for i in range(len(page))]], columns=page)
        tables = [_tbl(1, 4, "Table 2. Ponds", above), _tbl(2, 5, "Table 2. Cont.", below)]
        out = merge_table_continuations(tables)
        assert [list(table.df.columns) for table in out] == [first, page]
        assert [table.df.values.tolist() for table in out] == [
            above.values.tolist(),
            below.values.tolist(),
        ]
        assert [table.table_id for table in out] == [1, 2]

    @pytest.mark.parametrize(
        ("first", "page", "row"),
        [
            # The page lacks the first column, or the last, or one in between.
            (["", "Question", "N", "%"], ["Question", "N", "%"], ["", "b0", "b1", "b2"]),
            (["Item", "M", "SD", "Note"], ["Item", "M", "SD"], ["b0", "b1", "b2", ""]),
            (["Item", "M", "SD", "p"], ["item", "SD", "P"], ["b0", "", "b1", "b2"]),
            # One name printed over two columns.
            (["Study", "Group", "Group", "N"], ["Study", "Group", "N"], ["b0", "b1", "", "b2"]),
            (["Item", "Boys / M", "Boys / SD"], ["M", "SD"], ["", "b0", "b1"]),
        ],
    )
    def test_a_page_with_fewer_columns_is_joined_by_their_names(self, first, page, row):
        above = pd.DataFrame([[f"a{i}" for i in range(len(first))]], columns=first)
        below = pd.DataFrame([[f"b{i}" for i in range(len(page))]], columns=page)
        tables = [_tbl(1, 4, "Table 2. Ponds", above), _tbl(2, 5, "Table 2. Cont.", below)]
        (table,) = merge_table_continuations(tables)
        assert list(table.df.columns) == first
        assert table.df.values.tolist() == [*above.values.tolist(), row]
        assert table.tbl_html.count("<table") == 2

    def test_a_page_joins_the_last_part_with_its_columns(self):
        """The rest of each half of a correlation matrix goes to that half."""
        left, right = ["", "M", "1"], ["", "2"]
        pages = [(left, "a"), (right, "b"), (left, "c"), (right, "d")]
        tables = [
            _tbl(
                n,
                n + 3,
                "Table 1. Ponds" if n == 1 else "Table 1 (continued)",
                pd.DataFrame([[f"{row}{i}" for i in range(len(names))]], columns=names),
            )
            for n, (names, row) in enumerate(pages, 1)
        ]
        out, remap = merge_table_continuations_with_remap(tables)
        assert [table.df.values.tolist() for table in out] == [
            [["a0", "a1", "a2"], ["c0", "c1", "c2"]],
            [["b0", "b1"], ["d0", "d1"]],
        ]
        assert remap == {
            "table:1": "table:1",
            "table:2": "table:2",
            "table:3": "table:1",
            "table:4": "table:2",
        }

    def test_headerless_continuation_recovers_promoted_header_row(self):
        """A continuation page with no header row has its first data row
        promoted to column names by the HTML parser; positional concat must
        restore that row as data."""
        df1 = pd.DataFrame([["a", "1"]], columns=["Species", "Uses"])
        df2 = pd.DataFrame([["e", "5"]], columns=["d", "4"])  # promoted data row
        tables = [
            _tbl(1, 4, "Table 1 Inventory of plants", df1),
            _tbl(2, 5, "Table 1 Inventory of plants (Continued)", df2),
        ]
        # Preserve the actual headerless source. df.to_html() would invent <th>
        # cells and make this indistinguishable from a changed explicit header.
        tables[
            1
        ].tbl_html = "<table><tr><td>d</td><td>4</td></tr><tr><td>e</td><td>5</td></tr></table>"
        out = merge_table_continuations(tables)
        assert len(out) == 1
        assert out[0].df["Species"].tolist() == ["a", "d", "e"]
        assert out[0].df["Uses"].tolist() == ["1", "4", "5"]

    @pytest.mark.parametrize(
        ("header", "repeated"),
        [
            pytest.param(["Variable", "Mean (SD)"], ["VARIABLE", "Mean(SD)"], id="spacing-case"),
            pytest.param(
                ["Variable", "Mean (SD)"], ["Ｖａｒｉａｂｌｅ", "Ｍｅａｎ (SD)"], id="full-width"
            ),
            pytest.param(["Variable", "Range 1\u20135"], ["Variable", "Range 1-5"], id="en-dash"),
            pytest.param(
                ["Variable", "\u0394 score (\u22121 to 1)"],
                ["Variable", "\u0394 score (-1 to 1)"],
                id="minus-sign",
            ),
            pytest.param(["Variable", "p-value"], ["Variable", "p value"], id="hyphen-space"),
            pytest.param(["No.", "Cases"], ["No", "Cases"], id="dropped-period"),
        ],
    )
    def test_repeated_header_read_differently_is_not_a_data_row(self, header, repeated):
        """Each page is read on its own, so the header a continuation page
        repeats comes back with other spacing, case, width, dashes or
        punctuation; the exact comparison took it for a promoted data row and
        inserted it mid-table."""
        df1 = pd.DataFrame([["Age", "34.1 (5.2)"]], columns=header)
        df2 = pd.DataFrame([["BMI", "24.3 (3.1)"]], columns=repeated)
        tables = [
            _tbl(1, 4, "Table 1. Sample", df1),
            _tbl(2, 5, "Table 1. Sample (continued)", df2),
        ]

        out = merge_table_continuations(tables)

        assert len(out) == 1
        assert out[0].contents == [header, ["Age", "34.1 (5.2)"], ["BMI", "24.3 (3.1)"]]

    def test_unlabeled_tables_are_untouched(self):
        tables = [_tbl(1, 4, None), _tbl(2, 5, None)]
        out = merge_table_continuations(tables)
        assert len(out) == 2


class TestPrintedLabelsSurviveMerging:
    """``_reconcile_object_ids`` reserves the printed number as the object id
    and runs before these mergers, so a positional renumber from 1 silently
    repointed every body mention: with a caption-less panel absorbed into
    FIGURE 2, a mention of "Figure 2" resolved to the figure captioned
    FIGURE 3."""

    def test_absorbed_leading_panel_does_not_shift_the_survivors(self):
        figures = [
            _fig(1, 4, "A", image="panel"),
            _fig(2, 4, "FIGURE 2 Second"),
            _fig(3, 5, "FIGURE 3 Third"),
        ]

        out = merge_figure_panels(figures)

        assert [f.caption for f in out] == ["FIGURE 2 Second", "FIGURE 3 Third"]
        assert [f.figure_id for f in out] == [2, 3]

    def test_unlabelled_survivors_take_the_unclaimed_numbers(self):
        figures = [
            _fig(1, 4, None, image="orphan"),
            _fig(2, 9, "FIGURE 1 First"),
            _fig(3, 9, "A", image="panel"),
        ]

        out = merge_figure_panels(figures)

        assert [f.figure_id for f in out] == [2, 1]

    def test_continuation_merge_keeps_the_printed_table_numbers(self):
        caption = "Table 3 Inventory"
        df1 = pd.DataFrame([["a", "1"]], columns=["Species", "Uses"])
        df2 = pd.DataFrame([["b", "2"]], columns=["Species", "Uses"])
        tables = [
            _tbl(3, 4, caption, df1),
            _tbl(4, 5, f"{caption} (Continued)", df2),
            _tbl(5, 20, "Table 4 Other"),
        ]

        out = merge_table_continuations(tables)

        assert [t.table_id for t in out] == [3, 4]

    def test_continuation_parts_are_conserved(self):
        """Each continuation page is a physical table region of its own. The
        concat keeps its rows, so ``parts`` must keep its page/bbox/HTML too."""
        from bibr.paper_contents import PaperTablePart

        caption = "Table 1 Inventory"
        df1 = pd.DataFrame([["a", "1"]], columns=["Species", "Uses"])
        df2 = pd.DataFrame([["b", "2"]], columns=["Species", "Uses"])
        first = _tbl(1, 4, caption, df1)
        first.parts = [
            PaperTablePart(page_number=4, bbox=(0, 0, 10, 10), tbl_html=first.tbl_html, df=df1)
        ]
        second = _tbl(2, 5, f"{caption} (Continued)", df2)
        second.parts = [
            PaperTablePart(page_number=5, bbox=(0, 0, 10, 10), tbl_html=second.tbl_html, df=df2)
        ]

        out = merge_table_continuations([first, second])

        assert len(out) == 1
        assert [p.page_number for p in out[0].parts] == [4, 5]

    def test_captionless_editorial_colophon_and_backmatter_boxes_are_dropped(self):
        real_df = pd.DataFrame([["1", "0.02"]], columns=["Group", "p"])
        colophon_df = pd.DataFrame(
            [
                [
                    "Edited by J Torous; submitted 12.Jun.2026; peer-reviewed by A Smith; accepted 11.Jul.2026; published 01.Sep.2026",
                    "Please cite as: Example JMIR Ment Health 2026;13:e104316 doi: 10.2196/104316",
                ]
            ],
            columns=["Col1", "Col2"],
        )
        decl_df = pd.DataFrame(
            [
                [
                    "Authors’ Contributions: AB conceptualized.",
                    "Conflicts of Interest: None declared.",
                ]
            ],
            columns=["Col1", "Col2"],
        )
        captioned_colophon = _tbl(4, 15, "Table 2 Editorial timeline", colophon_df)
        tables = [
            _tbl(1, 5, "Table 1 Results", real_df),
            _tbl(2, 12, None, decl_df),
            _tbl(3, 15, None, colophon_df),
            captioned_colophon,
        ]
        out, remap = merge_table_continuations_with_remap(tables)
        assert [t.caption for t in out] == ["Table 1 Results", "Table 2 Editorial timeline"]
        assert [t.table_id for t in out] == [1, 2]
        assert remap["table:4"] == "table:2"

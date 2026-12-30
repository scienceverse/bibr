"""Unified float-label authority (Tab./Table) and continuation table normalization tests.

Covers the shared lexical fixtures across float_labels, caption_matcher,
caption_continuations, xref_utils, pdf_parser._is_table_caption_header,
floats_normalize, and parse_media, plus MultiIndex/synthetic-int/year/ragged
continuation table normalization and v13 HTML/contents contract parity.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bibr.ocr.types import OcrRegionResult
from bibr.paper_contents import CaptionCandidate, PaperSentence, PaperTable
from bibr.structure.caption_continuations import find_caption_continuations
from bibr.structure.caption_matcher import CaptionTarget, assign_captions
from bibr.structure.float_labels import (
    caption_label,
    is_bare_label,
    is_continuation_caption,
    opening_label,
    opens_caption,
    reserved_numeric_id,
)
from bibr.structure.floats_normalize import (
    _continuation_pieces,
    _stack_frames,
    merge_table_continuations_with_remap,
)
from bibr.structure.pdf_parser import PDFParser
from bibr.structure.xref_utils import detect_xrefs
from evaluation.table_metrics import check_html_contents_consistency


def _region(index: int, label: str, content: str = "", bbox: list[int] | None = None) -> dict:
    return {
        "index": index,
        "label": label,
        "native_label": label,
        "content": content,
        "bbox_2d": bbox,
    }


def _tbl(
    tid: int,
    page: int,
    caption: str | None,
    df: pd.DataFrame,
    tbl_html: str | None = None,
) -> PaperTable:
    return PaperTable(
        table_id=tid,
        df=df,
        tbl_html=tbl_html if tbl_html is not None else df.to_html(index=False),
        section_id=0,
        caption=caption,
        page_number=page,
        label=caption_label(caption, "table"),
    )


class TestCanonicalFloatLabelAuthority:
    @pytest.mark.parametrize(
        ("text", "expected_label"),
        [
            ("Tab. 2", "2"),
            ("Tab.2", "2"),
            ("Tab. 2: Second", "2"),
            ("Tab.2: Second", "2"),
            ("Tab 2", "2"),
            ("Tab2", "2"),
            ("Table IV", "IV"),
            ("Table IV. Demographics", "IV"),
            ("Supplementary Table 4", "S4"),
            ("Supplementary Table 4: Extra outcomes", "S4"),
            ("Table 3.1", "3.1"),
            ("Table 3.2", "3.2"),
            ("Tab. 2. Cont.", "2"),
            ("Table 2 (Cont.)", "2"),
            ("Table 2 (continued)", "2"),
            ("Table 2. Continued use of the drug", "2"),
            # Non-table words must never match.
            ("Tablet 2", None),
            ("TABLET 2", None),
            ("Tablet2", None),
            ("Tabs 2", None),
            ("Tab A", None),
            ("Tab separated values", None),
        ],
    )
    def test_caption_label_extraction(self, text: str, expected_label: str | None) -> None:
        assert caption_label(text, "table") == expected_label

    def test_hierarchical_subtables_retain_distinct_identities(self) -> None:
        assert caption_label("Table 3.1", "table") == "3.1"
        assert caption_label("Table 3.2", "table") == "3.2"
        assert caption_label("Table 3.1", "table") != caption_label("Table 3.2", "table")
        # Hierarchical labels do not collapse onto a single reserved integer ID.
        assert reserved_numeric_id("Table 3.1", "table") is None
        assert reserved_numeric_id("Table 3.2", "table") is None

    @pytest.mark.parametrize(
        ("text", "expected_opens", "expected_label"),
        [
            ("Tab. 2: Second", True, "2"),
            ("Tab.2: Second", True, "2"),
            ("Tab. 2", True, "2"),
            ("Tab.2", True, "2"),
            ("Table IV", True, "IV"),
            ("Table IV. Characteristics", True, "IV"),
            ("Supplementary Table 4: Sensitivity", True, "S4"),
            ("Table 3.1. Baseline", True, "3.1"),
            ("Table 3.2. Follow-up", True, "3.2"),
            ("Tab. 2. Cont.", True, "2"),
            ("Table 2 (Cont.)", True, "2"),
            ("Table 2 (continued)", True, "2"),
            ("Table 2. Continued use of the drug", True, "2"),
            # Prose mentions and non-tables do not open captions.
            ("Tab. 2 shows the results.", False, None),
            ("Tab.2 shows the results.", False, None),
            ("Table 2 shows the results.", False, None),
            ("Table 2 (continued) shows the results.", False, None),
            ("Table IV shows the results.", False, None),
            ("Tablet 2: Dosage schedule", False, None),
            ("TABLET 2: Dosage schedule", False, None),
            ("Tabs 2: UI settings", False, None),
        ],
    )
    def test_opens_caption_and_opening_label(
        self, text: str, expected_opens: bool, expected_label: str | None
    ) -> None:
        assert opens_caption(text, "table") is expected_opens
        assert opening_label(text, "table") == expected_label

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Tab. 2. Cont.", True),
            ("Tab.2. Cont.", True),
            ("Tab. 2 (Cont.)", True),
            ("Table 2 (Cont.)", True),
            ("Table 2 (continued)", True),
            ("Table 2 (Continued)", True),
            ("Table 2 continued", True),
            ("TABLE 2 | (Continued)", True),
            ("Table 2. Continued use of the drug", False),
            ("Table 2. Continued use of the drug by group", False),
            ("Tab. 2: Second", False),
            ("Tablet 2. Cont.", False),
        ],
    )
    def test_continuation_recognition(self, text: str, expected: bool) -> None:
        assert is_continuation_caption(text, "table") is expected

    @pytest.mark.parametrize(
        ("text", "expected_id"),
        [
            ("Tab. 2: Second", 2),
            ("Tab.2: Second", 2),
            ("Tab. 2. Cont.", 2),
            ("Table 2", 2),
            ("Table IV", 4),
            ("TABLE IV. Characteristics", 4),
            ("Supplementary Table 4", None),
            ("Table S2", None),
            ("Table 3.1", None),
            ("Table 3.2", None),
            ("Table A1", None),
            ("Tablet 2", None),
            ("TABLET 2", None),
        ],
    )
    def test_reserved_numeric_id(self, text: str, expected_id: int | None) -> None:
        assert reserved_numeric_id(text, "table") == expected_id

    def test_bare_label_recognition(self) -> None:
        assert is_bare_label("Table 1", "table")
        assert is_bare_label("Tab. 1", "table")
        assert is_bare_label("Tab.1", "table")
        assert is_bare_label("Table IV", "table")
        assert is_bare_label("Table 3.1", "table")
        assert not is_bare_label("Tab. 2. Cont.", "table")
        assert not is_bare_label("Tab. 2: Second", "table")
        assert not is_bare_label("Tablet 1", "table")


class TestConsumerMigration:
    @pytest.mark.parametrize("caption_text", ["Tab. 2: Second", "Tab.2: Second", "Tab. 2. Cont."])
    def test_caption_matcher_does_not_reject_tab_abbreviations_as_ambiguous(
        self, caption_text: str
    ) -> None:
        # Caption equidistant between table:1 above and table:2 below: explicit
        # printed number 2 must disambiguate cleanly onto table:2.
        caption = CaptionCandidate("c2", caption_text, "table", 1, (100, 300, 800, 320), 1)
        targets = [
            CaptionTarget("table:1", "table", 1, (100, 140, 800, 285), 0),
            CaptionTarget("table:2", "table", 1, (100, 335, 800, 480), 2),
        ]
        (assignment,) = assign_captions([caption], targets, same_page_only=True)
        assert assignment.object_id == "table:2"
        assert assignment.ambiguous is False
        assert "explicit_number_match" in assignment.reasons

    def test_caption_continuations_respects_tab_and_continuation_captions(self) -> None:
        # 1) "Tab. 2: Second ..." in left column joins right-column continuation over one table.
        pages_join = [
            [
                OcrRegionResult(
                    index=0,
                    label="figure_title",
                    native_label="figure_title",
                    content="Tab. 2: Variables analyzed at each center, with glucose,",
                    bbox_2d=[90, 70, 488, 108],
                ),
                OcrRegionResult(
                    index=1,
                    label="text",
                    native_label="text",
                    content="Glasgow coma scale, and mortality in children",
                    bbox_2d=[509, 70, 910, 98],
                ),
                OcrRegionResult(
                    index=2,
                    label="table",
                    native_label="table",
                    content="<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
                    bbox_2d=[90, 112, 910, 280],
                ),
            ]
        ]
        joined = find_caption_continuations(
            pages_join,
            lambda key: pages_join[key[0]][key[1]].content or "",
            lambda r: r.label,
            set(),
            lambda _t: False,
        )
        assert joined == {(0, 0): [(0, 1)]}

        # 2) "Table 2 (continued)" and "Tab. 2. Cont." are complete continuations
        #    and must NOT swallow lowercase lines below them.
        for cont_text in ("Table 2 (continued)", "Tab. 2. Cont.", "Table 2 (Cont.)"):
            pages_cont = [
                [
                    OcrRegionResult(
                        index=0,
                        label="figure_title",
                        native_label="figure_title",
                        content=cont_text,
                        bbox_2d=[90, 70, 488, 90],
                    ),
                    OcrRegionResult(
                        index=1,
                        label="vision_footnote",
                        native_label="vision_footnote",
                        content="values are means and standard deviations across sites.",
                        bbox_2d=[90, 94, 488, 115],
                    ),
                ]
            ]
            assert (
                find_caption_continuations(
                    pages_cont,
                    lambda key, pages=pages_cont: pages[key[0]][key[1]].content or "",
                    lambda r: r.label,
                    set(),
                    lambda _t: False,
                )
                == {}
            )

    @pytest.mark.parametrize(
        "cont_caption",
        ["Tab. 2. Cont.", "Tab.2. Cont.", "Table 2 (Cont.)", "Table 2 (continued)"],
    )
    def test_xref_prefers_uncontinued_piece_for_tab_and_table_continuations(
        self, cont_caption: str
    ) -> None:
        first = _tbl(1, 1, "Tab. 2: Baseline", pd.DataFrame([["a", "1"]], columns=["X", "Y"]))
        piece = _tbl(2, 2, cont_caption, pd.DataFrame([["b", "2"]], columns=["X", "Y"]))
        sent = [
            PaperSentence(text_id=1, text="See Tab. 2 and Table 2.", section_id=1, paragraph_id=1)
        ]
        xrefs = detect_xrefs(sent, [first, piece], [])
        assert [(x.xref_type, x.xref_id, x.tier) for x in xrefs] == [
            ("table", 1, "label"),
            ("table", 1, "label"),
        ]

    def test_xref_rejects_tablet_and_does_not_treat_continued_prose_as_continuation(self) -> None:
        first = _tbl(1, 1, "Table 2. Baseline", pd.DataFrame([["a"]], columns=["X"]))
        second = _tbl(
            2, 2, "Table 2. Continued use of the drug", pd.DataFrame([["b"]], columns=["X"])
        )
        sent = [
            PaperSentence(
                text_id=1,
                text="Tablet 2, TABLET 2, Tablet2, and Tabs 2 are not tables; see Table 2.",
                section_id=1,
                paragraph_id=1,
            )
        ]
        xrefs = detect_xrefs(sent, [first, second], [])
        # Only "Table 2" produces an xref, and it is ambiguous (0) because
        # "Table 2. Continued use of the drug" is NOT a continuation.
        assert [(x.contents, x.xref_id, x.tier) for x in xrefs] == [("Table 2", 0, "label")]

    @pytest.mark.parametrize(
        ("header_text", "expected"),
        [
            ("Table 1 (Cont.)", True),
            ("Tab. 1 (Cont.)", True),
            ("Tab. 1. Cont.", True),
            ("Table 1 (continued)", True),
            ("Table 1", True),
            ("Tab. 1", True),
            ("Tab.1", True),
            ("Table IV", True),
            ("Supplementary Table 4: Extra data", True),
            ("Table 3.1: Cohort A", True),
            # Must NOT catch "Tablet", unlabelled "(Continued)", or prose mentions.
            ("Tablet 1", False),
            ("TABLET 1", False),
            ("Tablet 1: Dosage", False),
            ("Tab. 2 shows the results.", False),
            ("Table 1 shows the results.", False),
            ("Table 3 of the report on traits", False),
            ("(Continued)", False),
        ],
    )
    def test_pdf_parser_is_table_caption_header(self, header_text: str, expected: bool) -> None:
        table_html = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        parser = PDFParser(
            [
                [
                    _region(0, "header", header_text, [70, 40, 600, 55]),
                    _region(1, "table", table_html, [70, 65, 900, 500]),
                ]
            ]
        )
        assert parser._is_table_caption_header(0, 0, header_text) is expected

    def test_tab_continuation_preserves_reserved_id_and_label_in_floats_normalize(self) -> None:
        df1 = pd.DataFrame([["a", "1"]], columns=["Item", "Val"])
        df2 = pd.DataFrame([["b", "2"]], columns=["Item", "Val"])
        tables = [
            _tbl(1, 1, None, df1),
            _tbl(2, 2, "Tab. 2: Second", df1),
            _tbl(3, 3, "Tab. 2. Cont.", df2),
            _tbl(4, 4, "Table 3.1: Sub A", df1),
            _tbl(5, 5, "Table 3.2: Sub B", df2),
            _tbl(6, 6, "Supplementary Table 4: Extra", df1),
            _tbl(7, 7, "Table 4: Main fourth", df2),
        ]
        merged, _remap = merge_table_continuations_with_remap(tables)
        assert len(merged) == 6
        by_cap = {t.caption: t for t in merged}
        # "Tab. 2: Second" absorbed "Tab. 2. Cont." and kept reserved table_id=2 & label="2".
        assert by_cap["Tab. 2: Second"].table_id == 2
        assert by_cap["Tab. 2: Second"].label == "2"
        assert by_cap["Tab. 2: Second"].df["Item"].tolist() == ["a", "b"]
        # "Table 3.1" and "Table 3.2" keep distinct labels and distinct ids.
        assert by_cap["Table 3.1: Sub A"].label == "3.1"
        assert by_cap["Table 3.2: Sub B"].label == "3.2"
        assert by_cap["Table 3.1: Sub A"].table_id != by_cap["Table 3.2: Sub B"].table_id
        # "Supplementary Table 4" keeps label="S4" without stealing table_id=4 from "Table 4".
        assert by_cap["Supplementary Table 4: Extra"].label == "S4"
        assert by_cap["Table 4: Main fourth"].table_id == 4
        assert by_cap["Supplementary Table 4: Extra"].table_id != 4


class TestContinuationTableNormalization:
    @pytest.mark.parametrize(
        "cols",
        [pd.RangeIndex(2), pd.Index([0, 1], dtype="int64")],
        ids=["RangeIndex", "int-Index"],
    )
    def test_equal_width_headerless_continuation_never_emits_zero_one_row(
        self, cols: pd.Index
    ) -> None:
        first = pd.DataFrame([["a", "1"]], columns=["Species", "Uses"])
        cont = pd.DataFrame([["b", "2"]], columns=cols)
        pieces = _continuation_pieces(first.columns, cont)
        assert pieces is not None
        assert len(pieces) == 1
        assert pieces[0].values.tolist() == [["b", "2"]]

        tables = [
            _tbl(1, 1, "Table 1. Species", first),
            _tbl(2, 2, "Table 1 (continued)", cont),
        ]
        (merged,) = merge_table_continuations_with_remap(tables)[0]
        assert merged.contents == [["Species", "Uses"], ["a", "1"], ["b", "2"]]
        assert ["0", "1"] not in merged.contents

    def test_multiindex_continuation_flattens_both_sides_and_never_emits_tuple_strings(
        self,
    ) -> None:
        # 1) Matching MultiIndex on both sides (including Unnamed stub level):
        mi1 = pd.MultiIndex.from_tuples([("Var", "Unnamed: 0_level_1"), ("X", "1"), ("X", "2")])
        mi2 = pd.MultiIndex.from_tuples([("Var", "Unnamed: 0_level_1"), ("X", "1"), ("X", "2")])
        df1 = pd.DataFrame([["Age", "10", "2"]], columns=mi1)
        df2 = pd.DataFrame([["BMI", "24", "3"]], columns=mi2)
        tables = [_tbl(1, 1, "Table 1. Multi", df1), _tbl(2, 2, "Table 1. Cont.", df2)]
        (merged,) = merge_table_continuations_with_remap(tables)[0]
        assert merged.contents == [
            ["Var", "X / 1", "X / 2"],
            ["Age", "10", "2"],
            ["BMI", "24", "3"],
        ]
        assert not any("('X', '1')" in cell for row in merged.contents for cell in row)

        # 2) Non-matching MultiIndex continuation restored as data row uses
        #    clean flattened strings, never Python tuple repr.
        mi_other = pd.MultiIndex.from_tuples([("Y", "3"), ("Z", "4")])
        s_cols = pd.Index(["A", "B"])
        c_df = pd.DataFrame([["v1", "v2"]], columns=mi_other)
        pieces = _continuation_pieces(s_cols, c_df)
        assert pieces is not None
        stacked = _stack_frames([pd.DataFrame([["u1", "u2"]], columns=s_cols), *pieces])
        assert stacked.values.tolist() == [["u1", "u2"], ["Y / 3", "Z / 4"], ["v1", "v2"]]
        assert not any("(" in str(v) for row in stacked.values.tolist() for v in row)

    def test_real_year_integer_columns_are_distinguished_from_synthetic_indices(self) -> None:
        # 1) Equal-width: non-matching year integer headers [2020, 2021] are NOT dropped.
        s_cols = pd.Index(["Metric", "Value"])
        year_df = pd.DataFrame([["10", "20"]], columns=pd.Index([2020, 2021], dtype="int64"))
        pieces = _continuation_pieces(s_cols, year_df)
        assert pieces is not None
        assert len(pieces) == 2
        assert pieces[0].values.tolist() == [["2020", "2021"]]

        # 2) Equal-width: matching year headers ["2020", "2021"] vs int Index([2020, 2021]) drop cleanly.
        s_years = pd.Index(["2020", "2021"])
        pieces_match = _continuation_pieces(s_years, year_df)
        assert pieces_match is not None
        assert len(pieces_match) == 1
        assert pieces_match[0].values.tolist() == [["10", "20"]]

        # 3) Fewer columns: years that are no names of the first page make another table.
        assert _continuation_pieces(pd.Index(["A", "B", "C"]), year_df) is None

        # 4) Fewer columns: matching year columns [2020, 2021] under ["Item", "2020", "2021"]
        #    align to columns [1, 2] instead of shifting left into "Item".
        first_year = pd.DataFrame([["GDP", "1.1", "1.2"]], columns=["Item", "2020", "2021"])
        tables = [
            _tbl(1, 1, "Table 1. Yearly", first_year),
            _tbl(2, 2, "Table 1 (Cont.)", year_df),
        ]
        (merged,) = merge_table_continuations_with_remap(tables)[0]
        assert merged.contents == [
            ["Item", "2020", "2021"],
            ["GDP", "1.1", "1.2"],
            ["", "10", "20"],
        ]

    def test_ragged_stub_missing_continuation_does_not_shift_values_left(self) -> None:
        first = pd.DataFrame(
            [["Age", "34.1", "5.2"], ["BMI", "24.3", "3.1"]],
            columns=["Variable", "Mean", "SD"],
        )

        # Case A: Headered continuation missing left stub ("Mean", "SD").
        narrow_headed = pd.DataFrame([["28.0", "4.0"]], columns=["Mean", "SD"])
        (merged_a,) = merge_table_continuations_with_remap(
            [
                _tbl(1, 1, "Table 1. Descriptives", first),
                _tbl(2, 2, "Table 1. Cont.", narrow_headed),
            ]
        )[0]
        assert merged_a.contents == [
            ["Variable", "Mean", "SD"],
            ["Age", "34.1", "5.2"],
            ["BMI", "24.3", "3.1"],
            ["", "28.0", "4.0"],
        ]

        # Case B: without names, nothing says which columns these are.
        narrow_headerless = pd.DataFrame(
            [["28.0", "4.0"], ["19.5", "2.8"]],
            columns=pd.Index([0, 1], dtype="int64"),
        )
        first_page, second_page = merge_table_continuations_with_remap(
            [
                _tbl(1, 1, "Table 1. Descriptives", first),
                _tbl(2, 2, "Table 1. Cont.", narrow_headerless),
            ]
        )[0]
        assert first_page.contents == [
            ["Variable", "Mean", "SD"],
            ["Age", "34.1", "5.2"],
            ["BMI", "24.3", "3.1"],
        ]
        assert second_page.df.values.tolist() == [["28.0", "4.0"], ["19.5", "2.8"]]

    def test_parse_media_and_floats_normalize_match_v13_html_and_contents_contract(self) -> None:
        first_html = (
            "<table><thead><tr><th>Var</th><th>Mean</th><th>SD</th></tr></thead>"
            "<tbody><tr><td>Age</td><td>34.1</td><td>5.2</td></tr></tbody></table>"
        )
        second_html = (
            "<table><thead><tr><th>Var</th><th>Mean</th><th>SD</th></tr></thead>"
            "<tbody><tr><td>BMI</td><td>24.3</td><td>3.1</td></tr></tbody></table>"
        )
        # 1) Inline parse_media grouping:
        pages = [
            [
                _region(0, "figure_title", "Tab. 2: Sample", [80, 100, 900, 125]),
                _region(1, "table", first_html, [80, 130, 900, 880]),
            ],
            [
                _region(0, "header", "Tab. 2 (Cont.)", [80, 40, 300, 55]),
                _region(1, "table", second_html, [80, 65, 900, 400]),
            ],
        ]
        (inline_tbl,) = PDFParser(pages).parse().tables
        assert inline_tbl.label == "2"
        assert inline_tbl.table_id == 2
        assert inline_tbl.tbl_html == f"{first_html}\n{second_html}"
        assert inline_tbl.tbl_html.count("<table") == 2
        assert inline_tbl.contents == [
            ["Var", "Mean", "SD"],
            ["Age", "34.1", "5.2"],
            ["BMI", "24.3", "3.1"],
        ]

        # 2) Post-assembly floats_normalize merging produces the exact same v13 contract:
        df1 = pd.DataFrame([["Age", "34.1", "5.2"]], columns=["Var", "Mean", "SD"])
        df2 = pd.DataFrame([["BMI", "24.3", "3.1"]], columns=["Var", "Mean", "SD"])
        (norm_tbl,) = merge_table_continuations_with_remap(
            [
                _tbl(1, 1, "Tab. 2: Sample", df1, first_html),
                _tbl(2, 2, "Tab. 2 (Cont.)", df2, second_html),
            ]
        )[0]
        assert norm_tbl.tbl_html == inline_tbl.tbl_html
        assert norm_tbl.contents == inline_tbl.contents

        # 3) Evaluator HTML/contents consistency check passes cleanly on both.
        for tbl in (inline_tbl, norm_tbl):
            chk = check_html_contents_consistency(
                {"html": tbl.tbl_html, "contents": tbl.contents, "header_rows": 1}
            )
            assert chk is not None and chk["consistent"] == 1.0

    def test_headerless_continuation_demotes_page_local_thead_in_both_mergers(self) -> None:
        # Continuation piece is headerless (first row is data "Calcium", not a repeated header),
        # but page-local HTML wrapped its first row in <thead><tr><th>...</th></tr></thead>
        # (repro 10.4236_jwarp.2022.142009 Table 1 & 10.5539_ijbm.v13n4p127 Table 1).
        first_html = (
            "<table><thead><tr><th>Element</th><th>Conc</th><th>Ref</th></tr></thead>"
            "<tbody><tr><td>Antimony</td><td>N/A</td><td></td></tr></tbody></table>"
        )
        second_html_bogus_thead = (
            "<table><thead><tr><th>Calcium</th><th>ND - 74,185</th><th>USGS</th></tr></thead>"
            "<tbody><tr><td>Chloride</td><td>2 - 254,923</td><td>USGS</td></tr></tbody></table>"
        )
        # 1) Inline parse_media grouping:
        pages = [
            [
                _region(0, "figure_title", "Table 1. Elements", [80, 100, 900, 125]),
                _region(1, "table", first_html, [80, 130, 900, 880]),
            ],
            [
                _region(0, "header", "Table 1 (Continued)", [80, 40, 300, 55]),
                _region(1, "table", second_html_bogus_thead, [80, 65, 900, 400]),
            ],
        ]
        (inline_tbl,) = PDFParser(pages).parse().tables
        assert inline_tbl.tbl_html.count("<table") == 2
        assert inline_tbl.contents == [
            ["Element", "Conc", "Ref"],
            ["Antimony", "N/A", ""],
            ["Calcium", "ND - 74,185", "USGS"],
            ["Chloride", "2 - 254,923", "USGS"],
        ]

        # 2) Post-assembly floats_normalize merging:
        df1 = pd.DataFrame([["Antimony", "N/A", ""]], columns=["Element", "Conc", "Ref"])
        df2 = pd.DataFrame(
            [["Chloride", "2 - 254,923", "USGS"]],
            columns=["Calcium", "ND - 74,185", "USGS"],
        )
        (norm_tbl,) = merge_table_continuations_with_remap(
            [
                _tbl(1, 1, "Table 1. Elements", df1, first_html),
                _tbl(2, 2, "Table 1 (Continued)", df2, second_html_bogus_thead),
            ]
        )[0]
        assert norm_tbl.tbl_html.count("<table") == 2
        assert norm_tbl.contents == inline_tbl.contents

        # 3) Both pieces pass html/contents consistency AND parse_table keeps "Calcium".
        from evaluation.table_metrics import parse_table

        for tbl in (inline_tbl, norm_tbl):
            assert tbl.tbl_html.lower().count("<thead") == 1
            chk = check_html_contents_consistency(
                {"html": tbl.tbl_html, "contents": tbl.contents, "header_rows": 1}
            )
            assert chk is not None and chk["consistent"] == 1.0
            parsed = parse_table({"html": tbl.tbl_html, "contents": tbl.contents, "header_rows": 1})
            assert (parsed.n_rows, parsed.n_cols, parsed.header_rows) == (4, 3, 1)
            assert [c.text for c in parsed.grid[2]] == ["Calcium", "ND - 74,185", "USGS"]

    def test_reordered_same_width_continuation_headers_stay_separate_tables(self) -> None:
        """A continuation page that swaps column order (Item|M|p -> Item|p|M) must not merge."""
        first_html = (
            "<table><thead><tr><th>Item</th><th>M</th><th>p</th></tr></thead>"
            "<tbody><tr><td>A</td><td>10</td><td>0.01</td></tr></tbody></table>"
        )
        second_html = (
            "<table><thead><tr><th>Item</th><th>p</th><th>M</th></tr></thead>"
            "<tbody><tr><td>B</td><td>0.03</td><td>12</td></tr></tbody></table>"
        )
        # 1) Inline parse_media grouping must keep the two parts as separate tables.
        parser = PDFParser(
            [
                [
                    _region(0, "table_title", "Table 1. Scores", [80, 100, 900, 130]),
                    _region(1, "table", first_html, [80, 150, 900, 880]),
                ],
                [
                    _region(0, "table_title", "Table 1 (Continued)", [80, 80, 900, 110]),
                    _region(1, "table", second_html, [80, 130, 900, 420]),
                ],
            ]
        )
        contents = parser.parse()
        assert len(contents.tables) == 2
        assert contents.tables[0].contents == [["Item", "M", "p"], ["A", "10", "0.01"]]
        assert contents.tables[1].contents == [["Item", "p", "M"], ["B", "0.03", "12"]]

        # 2) Post-assembly floats_normalize must also keep them separate.
        df1 = pd.DataFrame([["A", "10", "0.01"]], columns=["Item", "M", "p"])
        df2 = pd.DataFrame([["B", "0.03", "12"]], columns=["Item", "p", "M"])
        out, _remap = merge_table_continuations_with_remap(
            [
                _tbl(1, 1, "Table 1. Scores", df1, first_html),
                _tbl(2, 2, "Table 1 (Continued)", df2, second_html),
            ]
        )
        assert len(out) == 2
        assert out[0].contents == [["Item", "M", "p"], ["A", "10", "0.01"]]
        assert out[1].contents == [["Item", "p", "M"], ["B", "0.03", "12"]]

"""Regression tests for GT audit scorer fixes (DOI, ref year, numeric cells, URL normalization)."""

from __future__ import annotations

from bibr.utils.text import normalize_doi as normalize_doi_runtime
from evaluation.aspect_metrics import normalize_url, score_urls
from evaluation.table_metrics import is_numeric_cell
from evaluation.validation_metrics import (
    _get_ref_year,
    match_references,
    normalize_doi,
    ref_field_scores,
)


class TestNormalizeDoiAuditFixes:
    def test_nested_resolver_prefixes(self):
        raw = "https://doi.org/https://doi.org/10.1000/nested.1"
        assert normalize_doi(raw) == "10.1000/nested.1"
        assert normalize_doi_runtime(raw) == "10.1000/nested.1"

        raw2 = "doi: https://dx.doi.org/10.1000/nested.2"
        assert normalize_doi(raw2) == "10.1000/nested.2"
        assert normalize_doi_runtime(raw2) == "10.1000/nested.2"

    def test_malformed_resolver_prefixes(self):
        cases = [
            ("https://doi.org./10.1000/dot.1", "10.1000/dot.1"),
            ("http://dx.doi.org./10.1000/dot.2", "10.1000/dot.2"),
            ("ttp://dx.doi.org/10.1000/trunc.1", "10.1000/trunc.1"),
            ("ttps://doi.org/10.1000/trunc.2", "10.1000/trunc.2"),
            ("dx.doi.org/10.1000/bare.1", "10.1000/bare.1"),
        ]
        for raw, expected in cases:
            assert normalize_doi(raw) == expected
            assert normalize_doi_runtime(raw) == expected

    def test_stray_unbalanced_trailing_quote(self):
        raw = '10.1111/efp.12303"'
        assert normalize_doi(raw) == "10.1111/efp.12303"
        assert normalize_doi_runtime(raw) == "10.1111/efp.12303"
        # Balanced parentheses in ASHA-style DOIs stay intact.
        asha = "10.1044/1092-4388(2007/071)"
        assert normalize_doi(asha) == asha
        assert normalize_doi_runtime(asha) == asha


class TestRefYearAuditFixes:
    def test_non_year_placeholders_return_empty(self):
        for val in ("n.d.", "N.D.", "(n.d.)", "n. d.", "in press", "Forthcoming", "s.d."):
            assert _get_ref_year({"year": val}) == ""

    def test_year_disambiguation_suffix_stripped(self):
        assert _get_ref_year({"year": "2018a"}) == "2018"
        assert _get_ref_year({"year": "1999B"}) == "1999"
        assert _get_ref_year({"year": 2020}) == "2020"
        assert _get_ref_year({"year": "1403"}) == "1403"

    def test_ref_field_scores_handles_nd_and_suffix(self):
        gold = [
            {"title": "Undated manuscript on cognition", "year": "n.d."},
            {"title": "Disambiguated yearly paper", "year": "2018a"},
        ]
        pred = [
            {"title": "Undated manuscript on cognition", "year": None},
            {"title": "Disambiguated yearly paper", "year": 2018},
        ]
        match = match_references(pred, gold)
        assert match.gold_has_field["year"] == (False, True)
        scores = ref_field_scores(pred, gold, match=match)
        assert scores["ref_year_acc"] == 1.0


class TestNumericCellAuditFixes:
    def test_grouped_thousands_and_leading_decimals(self):
        for cell in (
            "17,043,250",
            "75,802.85",
            "-1,234.5",
            "1.234,56",
            ".85",
            "-.13",
            "(.05)",
            "< .001*",
            "1,234 ± 56.7",
            "1.2E-4",
        ):
            assert is_numeric_cell(cell), f"expected numeric: {cell!r}"

        for non_num in ("Control group", "1.2.3", "2020-2024", "12/34", "p = 0.05"):
            assert not is_numeric_cell(non_num), f"expected non-numeric: {non_num!r}"


class TestUrlNormalizationAuditFixes:
    def test_strips_invisible_zero_width_and_soft_hyphen(self):
        dirty = "https://example.org/\u200bdata/\u00adset\ufeff"
        assert normalize_url(dirty) == "https://example.org/data/set"
        res = score_urls([dirty], ["https://example.org/data/set"])
        assert res["url_norm_f1"] == 1.0

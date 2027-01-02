"""Phase 2.6 tests: EquationExtractor, export/spans, host-aware wrapped URLs,
comparator-aware fusion discrepancies, native HTML/JATS/DOCX OMML recovery,
and Mendeley/Dataverse repository DOI identity.
"""

from __future__ import annotations

import codecs
import io
from pathlib import Path

import pytest
from defusedxml import ElementTree as ET

from bibr.export import export_paper_to_json
from bibr.export.models import PaperExport
from bibr.export.spans import SpanLocator, equation_span, url_span
from bibr.extract.doi_identity import collect_doi_candidates, select_doi_candidates
from bibr.extract.equation_extractor import EquationExtractor
from bibr.fusion.align import AlignmentMatch, AlignmentResult
from bibr.fusion.discrepancies import audit_jats_pdf_discrepancies
from bibr.fusion.pdf_index import PdfFusionIndex
from bibr.input.docx_omml import OMML_NAMESPACE, omml_to_text
from bibr.input.file import InputFile, InputFormat
from bibr.input.html_native import HtmlParser, inspect_html
from bibr.input.jats_native import JatsParser
from bibr.input.validate import validate_input_file
from bibr.models import PaperMetadata
from bibr.paper import Paper
from bibr.paper_contents import (
    CanonicalSection,
    PaperContents,
    PaperSection,
    PaperSentence,
    PaperURLLink,
)
from bibr.processing_warnings import WarningCode
from bibr.utils.text import find_text_links, join_link_across_sentences

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sections() -> list[PaperSection]:
    return [
        PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
        PaperSection(
            section_id=1,
            header="Results",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.RESULTS,
        ),
    ]


def _extract(text: str, *, is_display_formula: bool = False):
    sent = PaperSentence(
        text_id=1,
        text=text,
        section_id=1,
        paragraph_id=1,
        is_display_formula=is_display_formula,
    )
    return EquationExtractor().extract_from_sentences([sent], _sections())


def _components(eqs) -> list[tuple[str, str, str, str]]:
    return [(eq.lhs, eq.df, eq.comp, eq.rhs) for eq in eqs]


def _export_stats(sentence_text: str) -> tuple[dict, str]:
    sections = _sections()
    sent = PaperSentence(text_id=1, text=sentence_text, section_id=1, paragraph_id=1)
    eqs = EquationExtractor().extract_from_sentences([sent], sections)
    contents = PaperContents(
        sentences=[sent],
        sections=sections,
        tables=[],
        links=[],
        sections_text={1: sentence_text},
        figures=[],
        xrefs=[],
        equations=eqs,
    )
    paper = Paper(
        input_file=InputFile(
            path=Path("paper.pdf"),
            file_hash="phase26",
            input_format=InputFormat(".pdf", "application/pdf", "pdf"),
        ),
        metadata=PaperMetadata(title="Phase 2.6 Test", doi=""),
        contents=contents,
    )
    payload = export_paper_to_json(paper, validate=True)
    PaperExport.model_validate(payload)
    return payload, payload["text"][0]["text"]


# ---------------------------------------------------------------------------
# 1. EquationExtractor & export/spans.py
# ---------------------------------------------------------------------------


class TestPhase26EquationExtractorAndSpans:
    @pytest.mark.parametrize(("printed", "comp"), [("∼", "~"), ("≦", "≤"), ("≧", "≥")])
    @pytest.mark.parametrize("lhs", ["p", "BF10"])
    def test_comparison_variants_keep_their_printed_span(self, printed, comp, lhs):
        expression = f"{lhs} {printed} 0.05"
        payload, text = _export_stats(f"We found {expression}.")
        (row,) = payload["stat"]
        assert (row["lhs"], row["comp"], row["rhs"]) == (lhs, comp, "0.05")
        assert text[row["start"] : row["end"]] == row["verbatim"] == expression

    def test_minus_or_plus_is_not_a_comparison(self):
        payload, text = _export_stats("We measured 46 ∓ 12 μg.")
        assert text == "We measured 46 ∓ 12 μg."
        assert payload["stat"] == []

    def test_grouped_aor_ci_without_comparator_and_pfwe(self):
        text = "Treatment reduced risk (aOR = 1.4, 95% CI [1.1, 1.9], pFWE < .05)."
        eqs = _extract(text)

        assert _components(eqs) == [
            ("aOR", "", "=", "1.4"),
            ("95% CI", "", "=", "[1.1, 1.9]"),
            ("pFWE", "", "<", ".05"),
        ]
        # Shared grp_id across the entire parenthesized group.
        assert len({eq.grp_id for eq in eqs}) == 1
        # pFWE is preserved under its own name, never silently renamed to "p".
        assert eqs[2].lhs == "pFWE"

        # End-to-end schema-valid StatExport with exact verbatim == source[start:end].
        payload, exported_text = _export_stats(text)
        stats = payload["stat"]
        assert len(stats) == 3
        assert len({row["grp_id"] for row in stats}) == 1
        assert [row["lhs"] for row in stats] == ["aOR", "95% CI", "pFWE"]
        assert [row["comp"] for row in stats] == ["=", "=", "<"]
        assert [row["rhs"] for row in stats] == ["1.4", "[1.1, 1.9]", ".05"]
        assert [row["verbatim"] for row in stats] == [
            "aOR = 1.4",
            "95% CI [1.1, 1.9]",
            "pFWE < .05",
        ]
        for row in stats:
            assert row["start"] is not None and row["end"] is not None
            assert row["verbatim"] == exported_text[row["start"] : row["end"]]

    def test_bare_aor_ci_and_pfwe_share_group_and_locate(self):
        text = "Effect: aOR = 1.4, 95% CI [1.1, 1.9], pFWE < .05."
        payload, exported_text = _export_stats(text)
        stats = payload["stat"]
        assert [(r["lhs"], r["comp"], r["rhs"]) for r in stats] == [
            ("aOR", "=", "1.4"),
            ("95% CI", "=", "[1.1, 1.9]"),
            ("pFWE", "<", ".05"),
        ]
        assert len({r["grp_id"] for r in stats}) == 1
        for row in stats:
            assert row["verbatim"] == exported_text[row["start"] : row["end"]]

    def test_standalone_bracketed_ci_and_citation_guard(self):
        # Standalone APA 7 bracketed CI (no "=" anywhere in the sentence).
        payload, exported_text = _export_stats("The mean difference (95% CI [1.1, 1.9]) held.")
        (row,) = payload["stat"]
        assert (row["lhs"], row["comp"], row["rhs"]) == ("95% CI", "=", "[1.1, 1.9]")
        assert row["verbatim"] == "95% CI [1.1, 1.9]" == exported_text[row["start"] : row["end"]]

        # European decimal-comma CI with semicolon separator.
        eqs_eu = _extract("Interval (95% CI [0,12; 0,45]).")
        assert _components(eqs_eu) == [("95% CI", "", "=", "[0,12; 0,45]")]

        # Citation brackets after bare "CI" must NOT be mistaken for intervals.
        assert _extract("We computed the CI [1] as recommended.") == []
        assert _extract("We computed the CI [1, 2] as recommended.") == []

    def test_adjusted_p_ahr_compact_f_unicode_and_scientific_notation(self):
        text = (
            "ANOVA held (F1,97 = 7.80, p adj = .034, p_adj <= .05, aHR = 0.72, pFWE = 2.3 × 10⁻⁵)."
        )
        payload, exported_text = _export_stats(text)
        stats = payload["stat"]
        assert [(r["lhs"], r["df"], r["comp"], r["rhs"]) for r in stats] == [
            ("F", "1,97", "=", "7.80"),
            ("p adj", None, "=", ".034"),
            ("p_adj", None, "≤", ".05"),
            ("aHR", None, "=", "0.72"),
            ("pFWE", None, "=", "2.3 × 10⁻⁵"),
        ]
        assert len({r["grp_id"] for r in stats}) == 1
        for row in stats:
            assert row["start"] is not None and row["end"] is not None
            assert row["verbatim"] == exported_text[row["start"] : row["end"]]

    def test_part_whole_sample_counts_vs_rejected_ratios_and_times(self):
        # Genuine part/whole counts (n/N with 0 <= num <= den) keep full "num/den".
        payload, exported_text = _export_stats("Responders (n = 12/30) and cohort (N = 12/30).")
        stats = payload["stat"]
        assert [(r["lhs"], r["comp"], r["rhs"]) for r in stats] == [
            ("n", "=", "12/30"),
            ("N", "=", "12/30"),
        ]
        for row in stats:
            assert row["verbatim"] == exported_text[row["start"] : row["end"]]

        # Bare part/whole small numerator is not dropped as a small bare integer.
        assert _components(_extract("Observed n = 5/30 cases overall.")) == [("n", "", "=", "5/30")]

        # Two-group count (num > den or slash-paired label WT/KO) does NOT become a fraction.
        assert _components(_extract("It fell (p = .01; n = 150/123 WT/KO).")) == [
            ("p", "", "=", ".01"),
            ("n", "", "=", "150"),
        ]
        assert _components(_extract("Group sizes (n = 12/20 WT/KO).")) == [("n", "", "=", "12")]

        # Dates, times, and non-count fractions stay safe.
        assert _components(_extract("Recorded (n = 12/20/2024).")) == [("n", "", "=", "12")]
        assert _components(_extract("It was measured (t = 12:30, p = .05).")) == [
            ("p", "", "=", ".05")
        ]
        assert _extract("Since b <= 1/3 and η <= 1/50 hold.") == []

    @pytest.mark.parametrize(
        "text",
        [
            r"The ratio $\frac{a}{b} = 0.5$ was constant.",
            r"Matrix $\mathbf{X} = 10$ represents inputs.",
            r"Here $p = \frac{1}{2}$ holds exactly.",
            r"The sum $\sum_{i=1}^{n} x_i = 42$ converged.",
            r"We set $$\mathbf{W} = \frac{1}{n}$$ in prose.",
            r"In text \frac a b = 0.5 and \mathbf p = 0.05 appear.",
            r"The norm $\sqrt{x} = 4$ and $\mathcal{L} = 0$ vanished.",
        ],
    )
    def test_raw_latex_commands_do_not_leak_into_stat(self, text):
        payload, _ = _export_stats(text)
        assert payload["stat"] == []

    def test_inline_greek_and_scientific_latex_still_preserved(self):
        assert _components(_extract(r"We used $\alpha = 0.05$ throughout.")) == [
            (r"\alpha", "", "=", "0.05")
        ]
        assert _components(_extract(r"It held ($p = 2.3 \times 10^{-5}$).")) == [
            ("p", "", "=", r"2.3 \times 10^{-5}")
        ]


# ---------------------------------------------------------------------------
# 2. Comparator-Aware Fusion Discrepancies (bibr/fusion/discrepancies.py)
# ---------------------------------------------------------------------------


def _discrepancy_warnings(jats_text: str, pdf_text: str) -> list:
    sent = PaperSentence(text_id=1, text=jats_text, section_id=1, paragraph_id=1)
    contents = PaperContents(
        sentences=[sent],
        sections=_sections(),
        tables=[],
        links=[],
        sections_text={1: jats_text},
        figures=[],
        xrefs=[],
    )
    pdf_index = PdfFusionIndex(pages=[], page_sizes={1: (612.0, 792.0)})
    alignment = AlignmentResult(
        matches_by_text_id={
            1: AlignmentMatch(
                page=2,
                bbox=[72.0, 100.0, 540.0, 120.0],
                token_start=0,
                token_end=5,
                coverage=0.95,
                pdf_text=pdf_text,
                pdf_context=pdf_text,
            )
        },
        total_body_sentences=1,
        matched_body_sentences=1,
    )
    return audit_jats_pdf_discrepancies(contents, pdf_index, alignment)


class TestPhase26FusionDiscrepancyComparators:
    @pytest.mark.parametrize(
        ("jats_text", "pdf_text"),
        [
            ("Effect was significant (p < 0.05).", "Effect was significant (p > 0.05)."),
            ("Effect was significant (p <= 0.05).", "Effect was significant (p >= 0.05)."),
            ("Effect was significant (p ≤ 0.05).", "Effect was significant (p ≥ 0.05)."),
            ("Effect was significant (p < 0.05).", "Effect was significant (p = 0.05)."),
            ("Effect was significant (p < 0.05).", "Effect was significant (p <= 0.05)."),
            ("Sample was large (N >= 100).", "Sample was large (N <= 100)."),
        ],
    )
    def test_flipped_or_changed_comparators_emit_discrepancy(self, jats_text, pdf_text):
        warnings = _discrepancy_warnings(jats_text, pdf_text)
        disc = [w for w in warnings if w.code == WarningCode.JATS_PDF_DISCREPANCY]
        assert len(disc) == 1
        assert "page 2" in disc[0].message

    @pytest.mark.parametrize(
        ("jats_text", "pdf_text"),
        [
            ("Effect was significant (p <= 0.05).", "Effect was significant (p ≤ 0.05)."),
            ("Effect was significant (p >= 0.05).", "Effect was significant (p ≥ 0.05)."),
            ("Effect was significant (p ⩽ 0.05).", "Effect was significant (p ≤ 0.05)."),
            ("Effect was significant (p < .05).", "Effect was significant (p < 0.05)."),
        ],
    )
    def test_equivalent_comparator_spellings_do_not_false_positive(self, jats_text, pdf_text):
        warnings = _discrepancy_warnings(jats_text, pdf_text)
        assert not [w for w in warnings if w.code == WarningCode.JATS_PDF_DISCREPANCY]


# ---------------------------------------------------------------------------
# 3. Host-Aware Wrapped URL Continuation (bibr/utils/text.py)
# ---------------------------------------------------------------------------


class TestPhase26HostAwareWrappedUrls:
    @pytest.mark.parametrize(
        ("text", "expected_url", "expected_span"),
        [
            (
                "Registered at https://clinicaltrials.gov/study/ NCT01234567 today.",
                "https://clinicaltrials.gov/study/NCT01234567",
                "https://clinicaltrials.gov/study/ NCT01234567",
            ),
            (
                "Trial https://clinicaltrials.gov/ct2/show/ NCT04321992 details.",
                "https://clinicaltrials.gov/ct2/show/NCT04321992",
                "https://clinicaltrials.gov/ct2/show/ NCT04321992",
            ),
            (
                "Data at https://osf.io/ abcde for reproduction.",
                "https://osf.io/abcde",
                "https://osf.io/ abcde",
            ),
            (
                "Preprint https://osf.io/ 4S8KV/ is public.",
                "https://osf.io/4S8KV/",
                "https://osf.io/ 4S8KV/",
            ),
            (
                "Archive https://zenodo.org/records/ 842105 deposited.",
                "https://zenodo.org/records/842105",
                "https://zenodo.org/records/ 842105",
            ),
            (
                "Archive https://zenodo.org/record/ 842105 deposited.",
                "https://zenodo.org/record/842105",
                "https://zenodo.org/record/ 842105",
            ),
            (
                "Code at https://github.com/org/ MyRepo. Results follow.",
                "https://github.com/org/MyRepo",
                "https://github.com/org/ MyRepo",
            ),
            (
                "Tool https://github.com/org/ DeepLabCut is open.",
                "https://github.com/org/DeepLabCut",
                "https://github.com/org/ DeepLabCut",
            ),
            (
                "Repo https://github.com/org/ RStudio is used.",
                "https://github.com/org/RStudio",
                "https://github.com/org/ RStudio",
            ),
            (
                "Schemeless clinicaltrials.gov/study/ NCT01234567 works.",
                "https://clinicaltrials.gov/study/NCT01234567",
                "clinicaltrials.gov/study/ NCT01234567",
            ),
            (
                "Schemeless osf.io/ abcde works.",
                "https://osf.io/abcde",
                "osf.io/ abcde",
            ),
            (
                "Schemeless zenodo.org/records/ 842105 works.",
                "https://zenodo.org/records/842105",
                "zenodo.org/records/ 842105",
            ),
            (
                "Schemeless github.com/org/ MyRepo works.",
                "https://github.com/org/MyRepo",
                "github.com/org/ MyRepo",
            ),
        ],
    )
    def test_host_aware_wrapped_urls_join_and_preserve_case_and_spans(
        self, text, expected_url, expected_span
    ):
        (link,) = find_text_links(text)
        assert link.url == expected_url
        assert text[link.start : link.end] == expected_span
        locator = SpanLocator({1: text}, shared=False)
        paper_link = PaperURLLink(
            url=link.url,
            section_id=1,
            text_id=1,
            link_text=link.link_text,
            start=link.start,
            end=link.end,
        )
        span = url_span(locator, paper_link, link.url)
        assert span == (link.start, link.end)

    @pytest.mark.parametrize(
        ("text", "expected_urls"),
        [
            ("See https://example.org/ COVID19 data.", ["https://example.org/"]),
            ("See https://example.org/ Figure2 shows.", ["https://example.org/"]),
            ("See https://example.org/ and/or more.", ["https://example.org/"]),
            ("See https://example.org/ n=200 cases.", ["https://example.org/"]),
            ("See https://example.org/ p=.03 overall.", ["https://example.org/"]),
            ("See https://example.org/ 2024 report.", ["https://example.org/"]),
            ("See https://example.org/ Results section.", ["https://example.org/"]),
            ("See https://example.org/ MyRepo here.", ["https://example.org/"]),
            ("See https://example.org/data/ 842105 rows.", ["https://example.org/data/"]),
            # OSF English 5-letter prose-word blocklist & TitleCase rejection.
            ("Data on https://osf.io/ where we stored scripts.", ["https://osf.io/"]),
            ("Data on https://osf.io/ under CC-BY license.", ["https://osf.io/"]),
            ("Data on https://osf.io/ Study 1 was run.", ["https://osf.io/"]),
            ("Data on https://osf.io/ Table 1 shows.", ["https://osf.io/"]),
            ("Data on https://osf.io/ COVID19 data.", ["https://osf.io/"]),
            # Zenodo rejects 4-digit years and prose.
            ("On https://zenodo.org/records/ 2024 cohort.", ["https://zenodo.org/records/"]),
            ("On https://zenodo.org/records/ Results show.", ["https://zenodo.org/records/"]),
            # GitHub rejects generic prose, COVID19, Figure2, 2024, and 2-segment paths.
            ("On https://github.com/org/ Results show.", ["https://github.com/org/"]),
            ("On https://github.com/org/ COVID19 data.", ["https://github.com/org/"]),
            ("On https://github.com/org/ Figure2 shows.", ["https://github.com/org/"]),
            ("On https://github.com/org/ 2024 study.", ["https://github.com/org/"]),
            ("On https://github.com/org/ and/or code.", ["https://github.com/org/"]),
            ("On https://github.com/org/ n=200 trials.", ["https://github.com/org/"]),
            ("On https://github.com/org/ p=.03 held.", ["https://github.com/org/"]),
            ("On https://github.com/org/repo/ MyWord here.", ["https://github.com/org/repo/"]),
            # Adjacent URLs stay separate.
            (
                "Links: https://github.com/org/ https://osf.io/abcde",
                ["https://github.com/org/", "https://osf.io/abcde"],
            ),
            (
                "Links: https://example.org/ github.com/org/MyRepo",
                ["https://example.org/", "https://github.com/org/MyRepo"],
            ),
        ],
    )
    def test_prose_and_adjacent_urls_are_never_swallowed(self, text, expected_urls):
        assert [link.url for link in find_text_links(text)] == expected_urls

    def test_cross_sentence_host_aware_wrap(self):
        s1 = "Registered at https://clinicaltrials.gov/study/"
        s2 = "NCT01234567 in January."
        link = find_text_links(s1)[-1]
        assert join_link_across_sentences(s1, link, s2) == (
            "https://clinicaltrials.gov/study/NCT01234567",
            11,
        )


# ---------------------------------------------------------------------------
# 4. Native Input Recovery: HTML, JATS, DOCX OMML/Tables, DOI Identity
# ---------------------------------------------------------------------------


class TestPhase26HtmlNative:
    def test_metaless_html_leaves_preparsed_metadata_none_for_fallback(self):
        html = b"""<!doctype html>
        <html>
          <head>
            <title>Plain Academic HTML Paper</title>
            <meta name="description" content="Generic journal SEO tagline.">
          </head>
          <body>
            <article>
              <h1>Plain Academic HTML Paper</h1>
              <p>Jane Smith, John Doe</p>
              <h2>Abstract</h2>
              <p>We measured working memory across 120 adults.</p>
              <h2>Results</h2>
              <p>Recall improved significantly.</p>
            </article>
          </body>
        </html>"""
        contents = HtmlParser(html).parse()
        assert contents.preparsed_metadata is None
        assert contents.detected_title == "Plain Academic HTML Paper"

    def test_structured_citation_meta_keeps_preparsed_metadata(self):
        html = b"""<!doctype html>
        <html>
          <head>
            <meta name="citation_title" content="Structured Paper">
            <meta name="citation_author" content="Ada Lovelace">
          </head>
          <body><article><h1>Structured Paper</h1><p>Body text.</p></article></body>
        </html>"""
        contents = HtmlParser(html).parse()
        assert contents.preparsed_metadata is not None
        assert contents.preparsed_metadata.title == "Structured Paper"
        assert [a.family for a in contents.preparsed_metadata.authors] == ["Lovelace"]

    @pytest.mark.parametrize("parser_name", ["lxml", "html5lib"])
    @pytest.mark.parametrize(
        "raw_bytes",
        [
            (
                "<html><head><title>UTF16</title></head>"
                "<body><article><h1>Título</h1><p>37°C bei München.</p></article></body></html>"
            ).encode("utf-16"),
            codecs.BOM_UTF16_LE
            + (
                "<html><body><article><h1>Título</h1><p>37°C bei München.</p></article></body></html>"
            ).encode("utf-16-le"),
            codecs.BOM_UTF16_BE
            + (
                "<html><body><article><h1>Título</h1><p>37°C bei München.</p></article></body></html>"
            ).encode("utf-16-be"),
            (
                "<html><body><article><h1>Título</h1><p>37°C bei München.</p></article></body></html>"
            ).encode("utf-16-le"),
            (
                "<html><body><article><h1>Título</h1><p>37°C bei München.</p></article></body></html>"
            ).encode("utf-16-be"),
        ],
        ids=["utf-16", "utf-16-le-bom", "utf-16-be-bom", "utf-16-le-nobom", "utf-16-be-nobom"],
    )
    def test_utf16_html_decodes_cleanly(self, parser_name, raw_bytes):
        ok, soup = inspect_html(raw_bytes, parser=parser_name)
        assert ok and soup is not None
        assert validate_input_file("paper.html", raw_bytes, html_parser=parser_name).is_valid
        parser = HtmlParser(raw_bytes, parser=parser_name)
        parser.parse()
        assert "37°C bei München." in " ".join(e.text for e in parser.assembler.entries)


class TestPhase26JatsNative:
    def test_multi_row_thead_preserved_as_multiindex_and_flattened_contents(self):
        xml = b"""<?xml version="1.0"?>
        <article>
          <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
          <body><sec><title>Results</title>
            <table-wrap id="t1"><label>Table 1</label><caption><p>Arm summary.</p></caption>
              <table>
                <thead>
                  <tr>
                    <th rowspan="2">Metric</th>
                    <th colspan="2">Treatment A</th>
                    <th colspan="2">Treatment B</th>
                  </tr>
                  <tr>
                    <th>Mean</th><th>SD</th><th>Mean</th><th>SD</th>
                  </tr>
                </thead>
                <tbody>
                  <tr><td>Accuracy</td><td>0.92</td><td>0.04</td><td>0.85</td><td>0.06</td></tr>
                  <tr><td>Latency</td><td>410</td><td>32</td><td>445</td><td>41</td></tr>
                </tbody>
              </table>
            </table-wrap>
          </sec></body>
        </article>"""
        contents = JatsParser(xml).parse()
        (tbl,) = contents.tables
        assert tbl.header_rows == 2
        assert tbl.df.columns.nlevels == 2
        assert tbl.contents == [
            [
                "Metric",
                "Treatment A / Mean",
                "Treatment A / SD",
                "Treatment B / Mean",
                "Treatment B / SD",
            ],
            ["Accuracy", "0.92", "0.04", "0.85", "0.06"],
            ["Latency", "410", "32", "445", "41"],
        ]

    def test_build_reference_preserves_all_ten_previously_dropped_fields(self):
        xml = b"""<?xml version="1.0"?>
        <article xmlns:xlink="http://www.w3.org/1999/xlink">
          <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
          <body><sec><title>Intro</title><p>Body.</p></sec></body>
          <back><ref-list>
            <ref id="r1">
              <element-citation publication-type="book">
                <person-group person-group-type="author">
                  <name><surname>Smith</surname><given-names>J</given-names></name>
                </person-group>
                <article-title>Statistical Methods</article-title>
                <source>Applied Stats</source>
                <publisher-name>Academic Press</publisher-name>
                <year>2020a</year>
                <month>May</month>
                <day>14</day>
                <edition>3rd ed.</edition>
                <version>v2.1</version>
                <series>Lecture Notes in Statistics</series>
                <pub-id pub-id-type="pmid">31234567</pub-id>
                <pub-id pub-id-type="arxiv">2005.01234</pub-id>
                <date-in-citation content-type="access-date">Accessed 12 March 2021</date-in-citation>
                <comment>Advance online publication</comment>
              </element-citation>
            </ref>
          </ref-list></back>
        </article>"""
        contents = JatsParser(xml).parse()
        assert contents.native_references is not None
        (ref,) = contents.native_references
        assert ref.year == 2020
        assert ref.year_suffix == "a"
        assert ref.date == "2020-05-14"
        assert ref.edition == "3rd ed."
        assert ref.version == "v2.1"
        assert ref.series == "Lecture Notes in Statistics"
        assert ref.pmid == "31234567"
        assert ref.arxiv == "2005.01234"
        assert ref.access_date == "Accessed 12 March 2021"
        assert ref.note == "Advance online publication"
        assert ref.is_in_press is True
        assert ref.publisher == "Academic Press"

    @pytest.mark.parametrize(
        ("comments", "note"),
        [
            # Some publishers print the names of their links as comments of the entry.
            ("<comment>doi</comment><comment>Medline</comment>", None),
            ("<comment>doi: 10.1000/abc</comment>", None),
            ("<comment>https://doi.org/10.1000/ABC</comment>", None),
            ("<comment>Available from: https://example.org/report</comment>", None),
            ("<comment>Accessed</comment>", None),
            # Another link and words of its own stay.
            ("<comment>doi: 10.1000/other</comment>", "doi: 10.1000/other"),
            ("<comment>doi</comment><comment>Epub 2020 May 1</comment>", "Epub 2020 May 1"),
            ("<comment>Accessed May 1, 2020</comment>", "Accessed May 1, 2020"),
        ],
    )
    def test_a_comment_that_only_names_the_link_is_no_note(self, comments, note):
        xml = f"""<?xml version="1.0"?>
        <article xmlns:xlink="http://www.w3.org/1999/xlink">
          <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
          <body><sec><title>Intro</title><p>Body.</p></sec></body>
          <back><ref-list><ref id="r1"><element-citation publication-type="journal">
            <article-title>Statistical Methods</article-title><source>Stats</source><year>2020</year>
            <pub-id pub-id-type="doi">10.1000/abc</pub-id>
            <ext-link ext-link-type="uri" xlink:href="https://example.org/report">Report</ext-link>
            {comments}
          </element-citation></ref></ref-list></back>
        </article>"""
        contents = JatsParser(xml.encode()).parse()
        assert contents.native_references is not None
        assert contents.native_references[0].note == note


class TestPhase26DocxOmmlAndTables:
    def test_recursive_omml_structures_and_unicode_superscripts(self):
        m = OMML_NAMESPACE
        cases = [
            # Fraction (simple & compound)
            (
                f'<m:oMath xmlns:m="{m}"><m:f><m:num><m:r><m:t>1</m:t></m:r></m:num>'
                f"<m:den><m:r><m:t>2</m:t></m:r></m:den></m:f></m:oMath>",
                "1/2",
            ),
            (
                f'<m:oMath xmlns:m="{m}"><m:f><m:num><m:r><m:t>a+b</m:t></m:r></m:num>'
                f"<m:den><m:r><m:t>n-1</m:t></m:r></m:den></m:f></m:oMath>",
                "(a+b)/(n-1)",
            ),
            # Roots (square & cube)
            (
                f'<m:oMath xmlns:m="{m}"><m:rad><m:radPr><m:degHide m:val="1"/></m:radPr>'
                f"<m:deg/><m:e><m:r><m:t>n</m:t></m:r></m:e></m:rad></m:oMath>",
                "√n",
            ),
            (
                f'<m:oMath xmlns:m="{m}"><m:rad><m:deg><m:r><m:t>3</m:t></m:r></m:deg>'
                f"<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:rad></m:oMath>",
                "³√(a+b)",
            ),
            # Superscripts (Unicode!)
            (
                f'<m:oMath xmlns:m="{m}">'
                f"<m:sSup><m:e><m:r><m:t>χ</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>"
                f"<m:d><m:e><m:r><m:t>2</m:t></m:r></m:e></m:d>"
                f"<m:r><m:t> = 9.45, p &lt; </m:t></m:r>"
                f"<m:sSup><m:e><m:r><m:t>10</m:t></m:r></m:e><m:sup><m:r><m:t>−5</m:t></m:r></m:sup></m:sSup>"
                f"</m:oMath>",
                "χ²(2) = 9.45, p < 10⁻⁵",
            ),
            # Subscript
            (
                f'<m:oMath xmlns:m="{m}"><m:sSub><m:e><m:r><m:t>x</m:t></m:r></m:e>'
                f"<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub></m:oMath>",
                "x_i",
            ),
            # Sub-superscript (partial eta squared!)
            (
                f'<m:oMath xmlns:m="{m}"><m:sSubSup><m:e><m:r><m:t>η</m:t></m:r></m:e>'
                f"<m:sub><m:r><m:t>p</m:t></m:r></m:sub><m:sup><m:r><m:t>2</m:t></m:r></m:sup>"
                f"</m:sSubSup><m:r><m:t> = 0.14</m:t></m:r></m:oMath>",
                "η_p² = 0.14",
            ),
        ]
        for xml_str, expected in cases:
            assert omml_to_text(ET.fromstring(xml_str)) == expected

    def test_docx_inline_omml_statistics_extract_and_locate_end_to_end(self):
        docx = pytest.importorskip("docx")
        from lxml import etree

        from bibr.input.docx_native import DocxParser

        m = OMML_NAMESPACE
        doc = docx.Document()
        doc.add_heading("Results", level=1)
        p = doc.add_paragraph("Effect (")
        om1 = etree.fromstring(
            f'<m:oMath xmlns:m="{m}">'
            f"<m:sSup><m:e><m:r><m:t>χ</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>"
            f"<m:d><m:e><m:r><m:t>2</m:t></m:r></m:e></m:d>"
            f"<m:r><m:t> = 9.45, </m:t></m:r>"
            f"<m:sSubSup><m:e><m:r><m:t>η</m:t></m:r></m:e>"
            f"<m:sub><m:r><m:t>p</m:t></m:r></m:sub><m:sup><m:r><m:t>2</m:t></m:r></m:sup>"
            f"</m:sSubSup><m:r><m:t> = 0.14, p &lt; </m:t></m:r>"
            f"<m:sSup><m:e><m:r><m:t>10</m:t></m:r></m:e><m:sup><m:r><m:t>-5</m:t></m:r></m:sup></m:sSup>"
            f"</m:oMath>"
        )
        p._p.append(om1)
        p.add_run(").")

        buf = io.BytesIO()
        doc.save(buf)
        parser = DocxParser(buf.getvalue())
        contents = parser.parse()
        parser.apply_segmentation(
            contents,
            [[e.text] for e in parser.assembler.entries if e.needs_segmentation],
        )
        contents.equations = EquationExtractor().extract_from_sentences(
            contents.sentences, contents.sections
        )
        contents.finalize_text()

        assert _components(contents.equations) == [
            ("χ²", "2", "=", "9.45"),
            ("η_p²", "", "=", "0.14"),
            ("p", "", "<", "10⁻⁵"),
        ]
        sent = contents.sentences[0]
        locator = SpanLocator({sent.text_id: sent.text}, shared=False)
        spans = [equation_span(locator, eq) for eq in contents.equations]
        assert all(s is not None for s in spans)
        assert [sent.text[a:b] for a, b in spans if a is not None and b is not None] == [
            "χ²(2) = 9.45",
            "ηp² = 0.14",
            "p < 10⁻⁵",
        ]

    def test_docx_grid_before_and_multirow_tbl_header(self):
        docx = pytest.importorskip("docx")
        from lxml import etree

        from bibr.input.docx_native import _NS, DocxParser

        w = _NS["w"]
        tbl_xml = f"""
        <w:tbl xmlns:w="{w}">
          <w:tblPr/><w:tblGrid/>
          <w:tr>
            <w:trPr><w:tblHeader/></w:trPr>
            <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>
            <w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Arm A</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:trPr><w:tblHeader/></w:trPr>
            <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
            <w:tc><w:p><w:r><w:t>Mean</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>SD</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:trPr><w:gridBefore w:val="1"/></w:trPr>
            <w:tc><w:p><w:r><w:t>1.25</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>0.15</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
        """
        doc = docx.Document()
        doc.add_heading("Results", level=1)
        doc.element.body.insert(1, etree.fromstring(tbl_xml))
        buf = io.BytesIO()
        doc.save(buf)

        contents = DocxParser(buf.getvalue()).parse()
        (tbl,) = contents.tables
        assert tbl.header_rows == 2
        assert tbl.df.columns.nlevels == 2
        assert tbl.contents == [
            ["Metric", "Arm A / Mean", "Arm A / SD"],
            ["", "1.25", "0.15"],
        ]

    def test_docx_table_with_every_row_marked_as_header_keeps_its_rows(self):
        docx = pytest.importorskip("docx")
        from docx.oxml import OxmlElement

        from bibr.input.docx_native import DocxParser

        rows = [["", "M", "SD"], ["Men", "1.2", "0.3"], ["Women", "1.4", "0.5"]]
        doc = docx.Document()
        table = doc.add_table(rows=3, cols=3)
        for cells, row in zip(rows, table.rows, strict=True):
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for text, cell in zip(cells, row.cells, strict=True):
                cell.text = text
        buf = io.BytesIO()
        doc.save(buf)

        (tbl,) = DocxParser(buf.getvalue()).parse().tables
        assert tbl.contents == rows
        assert tbl.header_rows == 1


class TestPhase26DoiIdentityRepositories:
    @pytest.mark.parametrize(
        "repo_doi",
        [
            "10.17632/abc123def4.1",
            "10.7910/DVN/ABC123",
        ],
    )
    def test_mendeley_and_dataverse_dois_rejected_as_data_or_code(self, repo_doi):
        contents = PaperContents(
            sentences=[
                PaperSentence(
                    text_id=1,
                    text=f"DOI: {repo_doi}",
                    section_id=1,
                    paragraph_id=1,
                    page_number=1,
                ),
                PaperSentence(
                    text_id=2,
                    text="Article DOI: 10.1037/xge0001234",
                    section_id=1,
                    paragraph_id=2,
                    page_number=1,
                ),
            ],
            sections=[
                PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
                PaperSection(
                    section_id=1,
                    header="Abstract",
                    level=1,
                    parent_section_id=0,
                    section_type=CanonicalSection.ABSTRACT,
                ),
            ],
            tables=[],
            links=[],
            sections_text={},
            figures=[],
            xrefs=[],
        )
        candidates = collect_doi_candidates(contents)
        by_norm = {c.normalized.casefold(): c for c in candidates}
        repo_cand = by_norm[repo_doi.casefold()]
        assert repo_cand.semantic_context == "data_or_code"
        assert repo_cand.rejection_reason == "data_or_code_candidate"
        assert repo_cand.selection_tier == 0

        selection = select_doi_candidates(candidates)
        assert selection.selected is not None
        assert selection.selected.normalized == "10.1037/xge0001234"

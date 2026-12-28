"""Context guards on the numeric tiers and constraints on the Tier-3 LLM step."""

import pytest

from bibr.exceptions import ProcessingError
from bibr.paper import PaperReference
from bibr.paper_contents import CanonicalSection, PaperSection, PaperSentence
from bibr.schemas import CitationMatch
from bibr.structure.citation_linker import (
    _citation_number_to_bib_id,
    _numbered_pieces,
    cited_reference_numbers,
    detect_bib_xrefs_with_receipt,
    reanchor_xrefs,
    strip_citation_superscripts,
)
from bibr.utils.inline_markup import parse


def _ref(bib_id, authors=None, year=2020, text_id=None):
    return PaperReference(
        bib_id=bib_id,
        title=f"Title {bib_id}",
        first_page=None,
        volume=None,
        authors=authors,
        year=year,
        container=None,
        text_id=text_id,
    )


def _sections():
    return [
        PaperSection(section_id=0, header="Root", level=0, parent_section_id=None),
        PaperSection(
            section_id=1,
            header="Body",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.INTRODUCTION,
        ),
        PaperSection(
            section_id=2,
            header="References",
            level=1,
            parent_section_id=0,
            section_type=CanonicalSection.REFERENCES,
        ),
    ]


def _body(texts):
    return [
        PaperSentence(text_id=index, text=text, section_id=1, paragraph_id=1)
        for index, text in enumerate(texts)
    ]


async def _link_numbered(
    texts, count, *, missing=(), row="{n}. ", styled=False, front=(), formulas=()
):
    """Link *texts* against a printed, numbered reference list of *count* rows."""
    numbers = [n for n in range(1, count + 1) if n not in missing]
    refs = [_ref(n, authors="Smith AB", text_id=10_000 + n) for n in numbers]
    rows = [
        PaperSentence(
            text_id=10_000 + n,
            text=f"{row.format(n=n)}Smith AB. Printed reference {n}.",
            section_id=2,
            paragraph_id=2,
        )
        for n in numbers
    ]
    body = _body(texts)
    if styled:
        source = " ".join(texts)
        for sent in body:
            sent.styled_source = source
            sent.text, _ = parse(sent.text)
    for index in front:
        body[index].section_id = 0
        body[index].page_number = 1
    for index in formulas:
        body[index].is_display_formula = True
    sentences = body + rows
    xrefs, receipt = await detect_bib_xrefs_with_receipt(sentences, _sections(), refs)
    return xrefs, receipt, sentences


def _links(xrefs, tier=None):
    return sorted(
        (xref.text_id, xref.xref_id) for xref in xrefs if tier is None or xref.tier == tier
    )


class RecordingLLM:
    """Fake Tier-3 client: records each request and answers from a script."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def resolve_citations(self, ambiguous_citations, reference_summary, file_hash="x"):
        self.calls.append(list(ambiguous_citations))
        return self.answer(list(ambiguous_citations))


def _every(bib_ids):
    """Answer every offered citation with each of *bib_ids*."""

    def answer(batch):
        return [
            CitationMatch(text_id=text_id, citation_text=text, bib_id=bib_id)
            for text_id, text in batch
            for bib_id in bib_ids
        ]

    return answer


async def _link_author_year(texts, refs, llm):
    return await detect_bib_xrefs_with_receipt(_body(texts), _sections()[:2], refs, llm_client=llm)


# ---------------------------------------------------------------------------
# Statistics, equation references and intervals
# ---------------------------------------------------------------------------


async def test_measurement_intervals_do_not_expand_into_bibliographies():
    xrefs, receipt, _ = await _link_numbered(
        [
            "The median delay was 13 (3–27) days.",
            "County totals [22 (8–43)] were summarized.",
            "The sample included adults aged (21–34).",
            "Responses spanned the full range from (5–35).",
            "The task lasted (15-20) minutes.",
            "We substituted formula (6) in the model.",
            "A clinical trial (1) supports this.",
            "Further trials (2) agree.",
            "Prior work on COVID-19 (3–5) suggested this.",
        ],
        60,
    )
    assert _links(xrefs) == [(6, 1), (7, 2), (8, 3), (8, 4), (8, 5)]
    assert all(
        "measurement_interval" in c.rejection_reasons
        for c in receipt.candidates
        if c.text_id < 5 and c.style == "paren-numeric"
    )


async def test_interval_context_preserves_studies_citing_age_or_percentages():
    xrefs, _, _ = await _link_numbered(
        [
            "The age groups were young adults [18–25] vs. adults [26–40].",
            "Median [range]: 9 [3–15].",
            "The response increased with age [3–5].",
            "We confirmed prior results (RCT) in older adults [6–8].",
            "The average score was 7 [9–11].",
            "They reported 16% (12).",
            "This held for the second group (13).",
            "The last estimate was 22% (14, 15).",
        ],
        60,
    )
    assert _links(xrefs) == [
        (2, 3),
        (2, 4),
        (2, 5),
        (3, 6),
        (3, 7),
        (3, 8),
        (4, 9),
        (4, 10),
        (4, 11),
        (5, 12),
        (6, 13),
        (7, 14),
        (7, 15),
    ]


async def test_counts_scales_and_repeated_entity_ranges_do_not_establish_a_style():
    xrefs, _, _ = await _link_numbered(
        [
            "The students were under the age of (18).",
            "The (8)-item scale had (4)-point responses.",
            "The ratings were ranging from (1) at one end to (4) at the other.",
            "The first column (2) reports the results.",
            "The peptide Pro (3–8) was prepared.",
            "Purified Pro-(3–8) was quantified.",
            "Plasma Pro (3–8) levels increased.",
            "An earlier study [10] reported this.",
        ],
        20,
    )
    assert _links(xrefs) == [(7, 10)]


async def test_repeated_numeric_ranges_named_for_a_cited_author_are_narrative_citations():
    xrefs, _, _ = await _link_numbered(
        [
            "The experiments of Smith (1–3) suggested a trend.",
            "As Smith (1–3) reported, the responses varied.",
            "We confirmed the results of Smith (1–3).",
        ],
        10,
    )
    assert _links(xrefs) == [(i, n) for i in range(3) for n in (1, 2, 3)]


@pytest.mark.parametrize("dash", ["-", "\u2010", "\u2011", "\u2012", "–", "\u2212"])
async def test_a_citation_range_can_be_printed_with_any_dash(dash):
    xrefs, _, _ = await _link_numbered(
        [
            f"Resistance is common (3{dash}5).",
            f"Several mechanisms are known (1,6{dash}8).",
            "One trial confirmed this (2).",
        ],
        10,
    )
    assert _links(xrefs) == [(0, 3), (0, 4), (0, 5), (1, 1), (1, 6), (1, 7), (1, 8), (2, 2)]
    xrefs, receipt, sentences = await _link_numbered(
        [f"In brackets [3{dash}5, 7].", f"Raised by the OCR model.^{{6{dash}8}}"], 10
    )
    assert _links(xrefs) == [(0, 3), (0, 4), (0, 5), (0, 7), (1, 6), (1, 7), (1, 8)]
    strip_citation_superscripts(sentences, _sections(), receipt)
    assert sentences[1].text == "Raised by the OCR model."


@pytest.mark.parametrize("dash", ["-", "\u2011", "–", "\u2212"])
async def test_an_interval_is_no_citation_whatever_its_dash(dash):
    xrefs, _, _ = await _link_numbered(
        [
            "Earlier trials (3) agree.",
            "A cohort study (4) found the same.",
            "Later work (5,6) did not.",
            f"The median stay was 14 (4{dash}9) days.",
            f"Participants were adolescents aged (12{dash}15).",
        ],
        20,
    )
    assert _links(xrefs) == [(0, 3), (1, 4), (2, 5), (2, 6)]


async def test_a_list_of_cited_work_that_opens_with_ranging_from_is_no_scale():
    xrefs, _, _ = await _link_numbered(
        [
            "Earlier trials (3) agree.",
            "A cohort study (4) found the same.",
            "Strategies are emerging, ranging from natural compounds (37) and imaging (38) to vaccines.",
            "Answers ranged from never (1) to always (5).",
            "Severity varied from mild (2) to extreme (8).",
            "Pain was rated from none (12) to severe (15).",
        ],
        40,
    )
    assert _links(xrefs) == [(0, 3), (1, 4), (2, 37), (2, 38)]


async def test_statistic_degrees_of_freedom_are_not_parenthetical_citations():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior work [1] and [2] exists.",
            "Deficiency of vitamin D (12) is common.",
            "Earlier trials (13, 14) agree.",
            "A cohort study (15) found the same.",
            "The main effect of Group was significant, F(3, 84) = 4.49, p < .01.",
            "Scores differed between conditions, t(45) = 2.10, p = .04.",
            "The association was weak, r(58) = .21.",
            "The interaction was not, F (1, 35) = 2.85.",
            "Substituting Eq. (5) into the bound gives the rate.",
            "Equation (6) then follows.",
            "Both effects were small, Fs(1, 44) and more.",
            "The model had df(12) there.",
            "The estimates (13) \u2264 0.5 held.",
            "Using Eqs. (7) and (8) we bound it.",
            "Equations (9)-(10) give it.",
            "Prior trials(16) agree.",
            "It is HIV(17) related.",
            "The path gave \u03b2(18) and more.",
        ],
        100,
    )

    assert _links(xrefs, "paren-numeric") == [
        (1, 12),
        (2, 13),
        (2, 14),
        (3, 15),
        (15, 16),
        (16, 17),
    ]
    rejected = {
        (candidate.text_id, candidate.raw): candidate.rejection_reasons
        for candidate in receipt.candidates
        if candidate.style == "paren-numeric"
        and candidate.text_id >= 4
        and candidate.text_id not in (15, 16)
    }
    assert rejected == {
        (4, "(3, 84)"): ("statistic_context",),
        (5, "(45)"): ("statistic_context",),
        (6, "(58)"): ("statistic_context",),
        (7, "(1, 35)"): ("statistic_context",),
        (8, "(5)"): ("equation_tag",),
        (9, "(6)"): ("equation_tag",),
        (10, "(1, 44)"): ("statistic_context",),
        (11, "(12)"): ("statistic_context",),
        (12, "(13)"): ("statistic_context",),
        (13, "(7)"): ("equation_tag",),
        (13, "(8)"): ("equation_tag",),
        (14, "(9)"): ("equation_tag",),
        (14, "(10)"): ("equation_tag",),
        (17, "(18)"): ("statistic_context",),
    }


async def test_bracketed_statistic_needs_symbol_and_comparison():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior work [1] exists.",
            "Later work [2] agrees.",
            "Reviews [3] summarise it.",
            "Data were analysed by ANOVA (F[2, 9] = 5.20, p < .01).",
            "Thiamin 1.26 a[5]; b[6] were reported.",
            "An omega statistic [7, 8] \u2265 0.70 was reached.",
        ],
        40,
        row="[{n}] ",
    )

    assert _links(xrefs) == [(0, 1), (1, 2), (2, 3), (4, 5), (4, 6), (5, 7), (5, 8)]
    [statistic] = [c for c in receipt.candidates if c.raw == "[2, 9]"]
    assert statistic.rejection_reasons == ("statistic_context",)


async def test_wide_two_number_bracket_is_a_citation_in_a_bracket_citing_paper():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior work [1] exists.",
            "Later work [2] agrees.",
            "Reviews [3] summarise it.",
            "They had comparable risk perception [11, 33].",
            "The 95% CI [12, 45] excluded zero.",
            "Participants were adults (range [18, 45]).",
            "The effect held, F[1, 44] = 5.92.",
        ],
        58,
        row="[{n}] ",
    )

    assert _links(xrefs) == [(0, 1), (1, 2), (2, 3), (3, 11), (3, 33)]
    [lifted] = [c for c in receipt.candidates if c.raw == "[11, 33]"]
    assert (lifted.accepted, lifted.bib_ids, lifted.confidence) == (True, (11, 33), 1.0)
    assert "bracket_citation_style" in lifted.evidence
    rejected = {c.raw: c.rejection_reasons for c in receipt.candidates if c.text_id in (4, 5, 6)}
    assert rejected == {
        "[12, 45]": ("numeric_interval_guard",),
        "[18, 45]": ("numeric_interval_guard",),
        "[1, 44]": ("numeric_interval_guard", "statistic_context"),
    }
    assert cited_reference_numbers(receipt) == {1, 2, 3, 11, 33}


async def test_wide_two_number_bracket_stays_an_interval_without_bracket_citations():
    xrefs, receipt, _ = await _link_numbered(
        ["The estimate was [4, 37] in the first wave.", "Prior work [1] exists."],
        40,
        row="[{n}] ",
    )

    assert _links(xrefs) == [(1, 1)]
    [interval] = [c for c in receipt.candidates if c.raw == "[4, 37]"]
    assert interval.rejection_reasons == ("numeric_interval_guard",)


async def test_bracket_style_counts_sentences_with_accepted_markers():
    # Three accepted markers in one sentence, and three sentences whose only
    # brackets are wide pairs, do not make a bracket-citing paper.
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior work [1], [2] and [3] exists.",
            "The estimate was [4, 37] early.",
            "It was [5, 38] later.",
            "It ended at [6, 39].",
        ],
        40,
        row="[{n}] ",
    )

    assert _links(xrefs) == [(0, 1), (0, 2), (0, 3)]
    assert [c.rejection_reasons for c in receipt.candidates if c.text_id > 0] == [
        ("numeric_interval_guard",)
    ] * 3


# ---------------------------------------------------------------------------
# Superscript markers
# ---------------------------------------------------------------------------


async def test_superscript_group_with_a_dropped_reference_links_like_a_bracket():
    xrefs, receipt, sentences = await _link_numbered(
        [
            "Bracket form [3-5] here.",
            "Superscript form^{3-5} here.",
            "Beyond the list^{41} here.",
            "Across the end^{39-41} here.",
            "From zero^{0-2} here.",
        ],
        40,
        missing=(4,),
        row="[{n}] ",
    )

    assert _links(xrefs) == [(0, 3), (0, 5), (1, 3), (1, 5)]
    rejected = {c.raw: c.rejection_reasons for c in receipt.candidates if c.text_id >= 2}
    assert rejected == {
        "^{41}": ("unknown_bib_id",),
        "^{39-41}": ("unknown_bib_id",),
        "^{0-2}": ("unknown_bib_id",),
    }
    assert cited_reference_numbers(receipt) == {3, 4, 5, 39, 40, 41}

    strip_citation_superscripts(sentences, _sections(), receipt)
    assert [s.text for s in sentences[:5]] == [
        "Bracket form [3-5] here.",
        "Superscript form here.",
        "Beyond the list^{41} here.",
        "Across the end^{39-41} here.",
        "From zero^{0-2} here.",
    ]


async def test_unit_exponents_are_not_citations_and_stay_in_the_text():
    xrefs, receipt, sentences = await _link_numbered(
        [
            "Each plot measured 25 cm^{2} in area.",
            "Density was 3 g cm $ ^{3} $ overall.",
            "Prior work^{4} agrees.",
            "Flow was 75 beats/min^{5} at rest.",
        ],
        10,
    )

    assert _links(xrefs) == [(2, 4), (3, 5)]
    reasons = {c.raw: c.rejection_reasons for c in receipt.candidates if c.text_id in (0, 1)}
    assert reasons == {"^{2}": ("math_superscript",), "$ ^{3} $": ("math_superscript",)}

    strip_citation_superscripts(sentences, _sections(), receipt)
    assert [s.text for s in sentences[:4]] == [
        "Each plot measured 25 cm^{2} in area.",
        "Density was 3 g cm $ ^{3} $ overall.",
        "Prior work agrees.",
        "Flow was 75 beats/min at rest.",
    ]


# ---------------------------------------------------------------------------
# Flattened superscripts
# ---------------------------------------------------------------------------


async def test_units_and_wide_entity_ranges_are_not_flattened_citations():
    xrefs, _, _ = await _link_numbered(
        [
            "A repeated dataset label Series4–48.",
            "The Series4–48 dataset was used for testing.",
            "The samples measured 4 cm3 and 7 mm2.",
            "Earlier studies.1,2 provided data.",
            "Later work.3 replicated this.",
            "The units were cm.4",
        ],
        60,
    )
    assert _links(xrefs) == [(3, 1), (3, 2), (4, 3), (5, 4)]


async def test_all_targets_share_the_moved_print_of_a_flattened_range():
    xrefs, _, _ = await _link_numbered(["An   earlier study.1–3", "Other work.4 agreed."], 10)
    assert _links(xrefs) == [(0, 1), (0, 2), (0, 3), (1, 4)]
    clean = "An earlier study.1–3"
    reanchor_xrefs(xrefs, {0: clean})
    for xref in xrefs[:3]:
        assert clean[xref.start : xref.end] == "1–3"


async def test_visible_raised_citations_recover_boundaries_and_keep_the_print():
    xrefs, receipt, sents = await _link_numbered(
        [
            "The CD4<sup>2</sup> response was measured.",
            "As reported (Fig. 1)<sup>3−5,8</sup>.",
            "<sup>10–</sup> <sup>12</sup>",
            "Compare the WHO.<sup>13</sup> <sup>14</sup>",
            "Using this assay<sup>15</sup>, 20 patients were recruited.",
            "Earlier evidence<sup>101,102</sup> supported this.",
        ],
        105,
        styled=True,
    )
    assert _links(xrefs) == [
        (0, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 8),
        (2, 10),
        (2, 11),
        (2, 12),
        (3, 13),
        (3, 14),
        (4, 15),
        (5, 101),
        (5, 102),
    ]
    assert all("styled_superscript" in c.evidence for c in receipt.candidates if c.accepted)
    strip_citation_superscripts(sents, _sections(), receipt, xrefs)
    for xref in xrefs:
        assert sents[xref.text_id].text[xref.start : xref.end] == xref.contents
    assert sents[0].text.startswith("The CD42 response")


async def test_raised_markers_require_printed_labels_and_distinct_cited_works():
    xrefs, _, _ = await _link_numbered(
        ["Clinical trials (RCTs)<sup>1–3</sup>.", "MRI<sup>4</sup>.", "WHO<sup>5</sup>."],
        6,
        row="",
        styled=True,
    )
    assert xrefs == []
    xrefs, _, _ = await _link_numbered(
        ["Assume (x+y)<sup>2</sup>.", "Compare (a+b)<sup>2</sup>.", "Thus (b+c)<sup>2</sup>."],
        5,
        styled=True,
    )
    assert xrefs == []


async def test_independent_powers_do_not_establish_a_raised_citation_style():
    xrefs, _, _ = await _link_numbered(
        [
            "We computed (x + y)<sup>2</sup>.",
            "The volume is (n−1)<sup>3</sup>.",
            "This scales as (2 * a)<sup>4</sup>.",
            "The other term is (x+y)<sup>5</sup>.",
        ],
        5,
        styled=True,
    )
    assert xrefs == []


async def test_raised_markers_after_identifiers_require_an_independent_citation_style():
    cases = [
        "We used the archive at https://doi.org/10.1234/records.245<sup>12</sup>.",
        "Code is at https://example.org/items/12345<sup>6</sup>.",
        "The samples were processed with Tool v2.4.0<sup>14</sup>.",
        "Processing used TestTool 2.3<sup>15,16</sup>.",
        "The report on NaNO<sub>3</sub><sup>17,18</sup> describes the mechanism.",
        "The assay took 7 h<sup>19</sup> at 38 °C<sup>20,21</sup>.",
        "The estimates reached 10<sup>12</sup> or 3x10<sup>13</sup>.",
        "Here x<sup>12</sup> is the leading term.",
        "The samples contained SO<sub>4</sub><sup>2−</sup>.",
        "The area spanned 10 m<sup>2</sup>.",
        "We computed x<sub>2</sub><sup>12</sup>.",
    ]
    xrefs, _, _ = await _link_numbered(cases, 30, styled=True)
    assert xrefs == []
    xrefs, _, sents = await _link_numbered(
        [
            "The original studies<sup>1–3</sup>.",
            "Earlier reports<sup>7</sup> agreed.",
            "A later trial<sup>8</sup> confirmed this.",
            *cases,
        ],
        30,
        styled=True,
    )
    assert _links(xrefs) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 7),
        (2, 8),
        (3, 12),
        (4, 6),
        (5, 14),
        (6, 15),
        (6, 16),
        (7, 17),
        (7, 18),
        (8, 19),
        (8, 20),
        (8, 21),
    ]
    for xref in xrefs:
        assert sents[xref.text_id].text[xref.start : xref.end] == xref.contents


async def test_raised_markers_split_across_rows_stay_local_to_their_paragraph():
    xrefs, _, _ = await _link_numbered(
        [
            "<sup>1</sup> Department of Clinical Psychology, University of Somewhere.",
            "The original studies<sup>2–4</sup>.",
            "Other authors<sup>6</sup> agreed.",
            "As in earlier studies<sup>7</sup>,15 participants were included.",
            "Previous experiments have replicated these results.",
            "<sup>8,9</sup> The groups were compared by age.",
            "<sup>10</sup> This made the comparisons possible.",
            "<sup>1</sup> H NMR was performed in the lab.",
            "<sup>2</sup> Department of Chemistry, New York.",
        ],
        20,
        styled=True,
    )
    assert _links(xrefs) == [(1, 2), (1, 3), (1, 4), (2, 6), (3, 7), (5, 8), (5, 9), (6, 10)]


async def test_raised_terms_and_acronym_powers_in_a_superscript_citing_paper():
    xrefs, _, _ = await _link_numbered(
        [
            "Prior studies<sup>1–3</sup> reported this.",
            "This feature of ALS<sup>2</sup> was present.",
            "We also tested the other groups (2019–2022)<sup>3</sup>.",
            "Measurements were given in W/Km<sup>2</sup>.",
            "The variance was CV<sup>2</sup> = 0.1.",
            "Thanks to the International Computing Centre (IC<sup>2</sup> ).",
            "Results at the computing centre (IC)<sup>2</sup> agreed.",
            "We collected 3D-XYZ<sup>2</sup> images.",
            "Repeated 3DXYZ<sup>2</sup> scans were taken.",
            "We used 3D-XYZ<sup>2</sup> for processing.",
            "We acquired XYZ<sup>2</sup> images again.",
            "XYZ<sup>4</sup> was reported elsewhere.",
            "The <sup>aa</sup> <sup>2</sup> term was dropped.",
            "The plan<sup>1</sup>-year period lasted for 12 months.",
            "We confirmed an earlier finding (p = 1.1 × 10−13)<sup>5</sup>.",
            "The same parameter (Q = 300)<sup>6</sup> was used.",
        ],
        10,
        styled=True,
    )
    assert _links(xrefs) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (2, 3),
        (6, 2),
        (11, 4),
        (14, 5),
        (15, 6),
    ]


async def test_raised_footnotes_do_not_piggyback_on_bracket_citations():
    xrefs, _, _ = await _link_numbered(
        [
            "The first trial [1]<sup>1</sup> was large.",
            "The replication [2]<sup>2</sup> agreed.",
            "The last trial [3]<sup>3</sup> differed.",
        ],
        4,
        styled=True,
    )
    assert [(x.text_id, x.contents) for x in xrefs] == [(0, "[1]"), (1, "[2]"), (2, "[3]")]


async def test_raised_citations_exclude_affiliations_and_exponents_in_a_numbered_paper():
    xrefs, _, _ = await _link_numbered(
        [
            "Ava Stone<sup>1,2</sup> and Ben Lake<sup>3</sup>",
            "The estimate was 4 cm<sup>3</sup> at 10<sup>4</sup> Hz.",
            "We modeled X<sup>2</sup> and χ<sup>2</sup>.",
            "The samples included Ca<sup>2+</sup> ions and <sup>14</sup>C.",
            "A report (2020)<sup>1,2</sup>.",
            "The first cohort (RCT)<sup>3</sup>.",
            "Among 4   samples (RCT)<sup>4</sup>.",
            "The <sup>1</sup> H NMR spectrum showed <sup>13</sup> C-labelled products.",
            "The coupling was reported as <sup>3</sup> JHH = 4.2 Hz.",
            "The power scales as <sub>sum</sub>I<sup>2</sup> <sub>850</sub>.",
            "Mia Dean,<sup>5,6</sup> Leo Yu,<sup>6</sup> Eva Shah,<sup>7</sup>",
            "Mia Dean, PhD<sup>5,6</sup>, Leo Yu, MD<sup>6</sup>, Eva Shah, MD<sup>7</sup>",
        ],
        20,
        styled=True,
        front=(0,),
    )
    assert _links(xrefs) == [(4, 1), (4, 2), (5, 3), (6, 4)]
    clean = "Among 4 samples (RCT)4."
    reanchor_xrefs(xrefs, {6: clean})
    assert xrefs[-1].start == clean.rindex("4")


async def test_subscripts_are_not_flattened_citation_anchors():
    xrefs, receipt, _ = await _link_numbered(
        [
            "The first rate was k<sub>app,1</sub>.",
            "The second rate was k<sub>app,2</sub>.",
            "The third rate was k<sub>app,3</sub>.",
            "This followed earlier reports.4,5",
            "New work.6 confirmed it.",
        ],
        10,
        styled=True,
    )
    assert _links(xrefs) == [(3, 4), (3, 5), (4, 6)]
    assert sum("subscript" in c.rejection_reasons for c in receipt.candidates) == 3


async def test_float_and_equation_abbreviations_do_not_switch_on_flattened_style():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior work [1] and [2] exists.",
            "As shown in Fig.3 the curve saturates.",
            "The bound follows from Eq.5 directly.",
        ],
        30,
        row="[{n}] ",
    )

    assert sorted((x.text_id, x.xref_id, x.tier) for x in xrefs) == [
        (0, 1, "numeric"),
        (0, 2, "numeric"),
    ]
    locators = [c for c in receipt.candidates if c.style == "flattened-superscript"]
    assert [(c.raw, "locator_abbreviation" in c.rejection_reasons) for c in locators] == [
        ("3", True),
        ("5", True),
    ]


async def test_locator_abbreviations_are_not_flattened_citations():
    xrefs, _receipt, _ = await _link_numbered(
        [
            "Prior evidence.1,2 established this.",
            "Later reports3,4 confirmed it.",
            "Results are listed in Tab.2 and Exp.1 of the report.",
            "The value in Vol.12 was reported on pp.14-16 of it.",
            "It is the state of the art.5 today.",
            "Clone No.6 was used.",
        ],
        30,
    )

    assert _links(xrefs, "flattened-superscript") == [(0, 1), (0, 2), (1, 3), (1, 4), (4, 5)]


async def test_numeric_extensions_and_url_identifiers_do_not_link_to_references():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior evidence.1,2 established this.",
            "Later reports3,4 confirmed it.",
            "See Movie_S1.mp4, Control.MP3 and the .nd2 files in the supplement.",
            "This is archived at https://osf.io/aemq2.",
            "See http://www.scid5.org and doi:10.1000/rs.3.rs-1234/v1.",
            "Data were processed with merge.sh7 and scan.pl8 using default settings.",
            "The repository (https://example.org/data).9",
        ],
        30,
    )

    assert _links(xrefs, "flattened-superscript") == [
        (0, 1),
        (0, 2),
        (1, 3),
        (1, 4),
        (5, 7),
        (5, 8),
        (6, 9),
    ]
    assert sum("filename_extension" in c.rejection_reasons for c in receipt.candidates) == 3
    blocked = {
        (c.text_id, c.raw) for c in receipt.candidates if "link_identifier" in c.rejection_reasons
    }
    assert {(3, "2"), (4, "5"), (4, "3")} <= blocked


async def test_labelled_references_use_printed_numbers_and_skip_codes_and_supplements():
    xrefs, _, sentences = await _link_numbered(
        [
            "Data are at https://doi.org/10.1000/a3 (ref. 7).",
            "See refs. 2–4 and 6.",
            "We used the method described in reference 9.",
            "The protocol (REC ref. 3/NE/001) received approval.",
            "See Supplementary References 1–3 and Supplementary Ref. 7.",
            "We used pipettes (Reference 2, supplied by the manufacturer).",
            "See refs. 5, 6 for details.",
            "We used ref. 3.14 as a version number.",
            "We obtained approval (Ref. 4-2022).",
            "Approval was obtained (Ref. 3-EC/2021).",
            "The antibody (Ref. 6-A) was diluted.",
            "The ethics committee (Ref. 4) reviewed the project.",
            "Approval was obtained (Ref. 4 – 2022).",
        ],
        10,
        missing=(5,),
    )
    assert _links(xrefs) == [(0, 7), (1, 2), (1, 3), (1, 4), (1, 6), (2, 9)]
    for xref in xrefs:
        assert xref.contents == sentences[xref.text_id].text[xref.start : xref.end]


# ---------------------------------------------------------------------------
# Tier 3: what is offered, and what may be accepted
# ---------------------------------------------------------------------------


async def test_citation_linked_by_the_matcher_is_not_offered_again():
    llm = RecordingLLM(_every([2]))
    xrefs, _receipt = await _link_author_year(
        [
            "In Smith (2020), the effect was large.",
            "Following Brown (2020) we test this.",
            "Sanchez, Mayo, and Rodriguez (2012) found it too.",
            "Indeed, De Vos (2019) agreed.",
            "The effect was large (see [Smith, 2020] for details).",
        ],
        [
            _ref(1, "Smith, J.", 2020),
            _ref(2, "Brown, K.", 2020),
            _ref(3, "Sanchez, A.; Mayo, B.; Rodriguez, C.", 2012),
            _ref(4, "De Vos, D.", 2019),
            _ref(5, "Rodriguez, E.", 2012),
        ],
        llm,
    )

    assert llm.calls == []
    assert sorted((x.text_id, x.xref_id, x.tier) for x in xrefs) == [
        (0, 1, "author-year"),
        (1, 2, "author-year"),
        (2, 3, "author-year"),
        (3, 4, "author-year"),
        (4, 1, "author-year"),
    ]


@pytest.mark.parametrize("hill_year", [1938, 1966])
async def test_works_inside_a_linked_multi_work_parenthetical_are_offered(hill_year):
    # The matcher links the whole parenthetical to Gordon; it names another
    # year, so it holds another work, even when that work shares the year.
    llm = RecordingLLM(
        lambda batch: [
            CitationMatch(text_id=text_id, citation_text=text, bib_id=2 if "Hill" in text else 1)
            for text_id, text in batch
        ]
    )
    xrefs, _receipt = await _link_author_year(
        [
            f"Force (per the length [Gordon et al., 1966] and velocity [Hill, {hill_year}] curves) fell."
        ],
        [_ref(1, "Gordon, A.; Huxley, A.; Julian, F.", 1966), _ref(2, None, hill_year)],
        llm,
    )

    assert llm.calls == [[(0, "[Gordon et al., 1966]"), (0, f"[Hill, {hill_year}]")]]
    assert sorted((x.text_id, x.xref_id, x.tier) for x in xrefs) == [
        (0, 1, "author-year"),
        (0, 2, "llm"),
    ]


_TIED_REFS = [
    _ref(1, "Smith, J., & Jones, K.", 2020),
    _ref(2, "Smith, J., & Williams, L.", 2020),
    _ref(3, "Taylor, M.", 2015),
]


@pytest.mark.parametrize(
    "pick",
    [_ref(3, "Taylor, M.", 2015), _ref(3, "Smith, M.", 2015), _ref(3, "Taylor, M.", 2020)],
    ids=["other-surname-other-year", "same-surname-other-year", "other-surname-same-year"],
)
async def test_llm_pick_outside_a_same_surname_tie_is_rejected(pick):
    llm = RecordingLLM(_every([3]))
    xrefs, receipt = await _link_author_year(
        ["As shown (Smith, 2020) this works."], [*_TIED_REFS[:2], pick], llm
    )

    assert xrefs == []
    [candidate] = receipt.candidates
    assert (candidate.accepted, candidate.bib_ids, candidate.rejection_reasons) == (
        False,
        (1, 2),
        ("ambiguous_same_surname_year", "llm_outside_shortlist"),
    )
    assert candidate.evidence == ("family_match", "year_match")


async def test_llm_hedge_between_tied_references_links_nothing():
    llm = RecordingLLM(_every([1, 2]))
    xrefs, receipt = await _link_author_year(
        ["As shown (Smith, 2020) this works."], _TIED_REFS, llm
    )

    assert xrefs == []
    [candidate] = receipt.candidates
    assert (candidate.accepted, candidate.rejection_reasons) == (
        False,
        ("ambiguous_same_surname_year", "llm_ambiguous"),
    )


async def test_llm_hedge_on_one_unmatched_work_links_nothing():
    # The parsed years are wrong, so the matcher finds no reference for Kim 2017.
    llm = RecordingLLM(_every([1, 2]))
    xrefs, receipt = await _link_author_year(
        ["Prior work (Kim, 2017) agrees."],
        [_ref(1, "Kim, J.", 2015), _ref(2, "Kim, S.", 2016)],
        llm,
    )

    assert xrefs == []
    [candidate] = receipt.candidates
    assert candidate.rejection_reasons == ("no_reference_match", "llm_ambiguous")


async def test_llm_picks_off_the_shortlist_are_dropped_from_the_link():
    llm = RecordingLLM(_every([2, 4]))
    xrefs, receipt = await _link_author_year(
        ["As shown (Smith, 2020) this works."], [*_TIED_REFS, _ref(4, "Taylor, M.", 2020)], llm
    )

    assert [(x.xref_id, x.tier) for x in xrefs] == [(2, "llm")]
    assert [(c.accepted, c.bib_ids) for c in receipt.candidates] == [(True, (2,))]


async def test_llm_pick_inside_a_same_surname_tie_is_accepted():
    llm = RecordingLLM(_every([2]))
    xrefs, receipt = await _link_author_year(
        ["As shown (Smith, 2020) this works."], _TIED_REFS, llm
    )

    assert [(x.text_id, x.xref_id, x.tier) for x in xrefs] == [(0, 2, "llm")]
    [candidate] = receipt.candidates
    assert (candidate.accepted, candidate.bib_ids, candidate.evidence) == (
        True,
        (2,),
        (
            "family_match",
            "year_match",
            "llm_overrode:ambiguous_same_surname_year",
            "llm_resolution",
        ),
    )


async def test_llm_may_pick_a_same_surname_year_entry_the_tie_left_out():
    # Parsed references without their year suffix tie on author counts, which
    # leaves the cited "2011b" entry (bib 2) off the shortlist.
    refs = [
        _ref(1, "Oddo, C.; Controzzi, M.; Beccai, L.; Cipriani, C.; Carrozza, M.", 2011),
        _ref(
            2, "Oddo, C.; Beccai, L.; Wessberg, J.; Wasling, H.; Mattioli, F.; Carrozza, M.", 2011
        ),
        _ref(3, "Oddo, C.; Controzzi, M.; Beccai, L.; Cipriani, C.; Carrozza, M.", 2011),
    ]
    llm = RecordingLLM(_every([2]))
    xrefs, receipt = await _link_author_year(
        ["Recordings were made in humans (Oddo et al., 2011b)."], refs, llm
    )

    assert [(x.text_id, x.xref_id, x.tier) for x in xrefs] == [(0, 2, "llm")]
    assert [(c.accepted, c.bib_ids) for c in receipt.candidates] == [(True, (2,))]


async def test_unresolved_works_of_a_group_are_offered_and_linked_one_by_one():
    llm = RecordingLLM(
        lambda batch: [
            CitationMatch(text_id=text_id, citation_text=text, bib_id=2 if "Jones" in text else 3)
            for text_id, text in batch
        ]
    )
    xrefs, _receipt = await _link_author_year(
        ["Prior work (Smith, 2020; Jones, 2019; Brown, 2016) agrees."],
        # The parsed years of Jones and Brown are wrong, so the matcher links Smith only.
        [_ref(1, "Smith, J.", 2020), _ref(2, "Jones, K.", 2018), _ref(3, "Brown, L.", 2017)],
        llm,
    )

    assert llm.calls == [[(0, "Jones, 2019"), (0, "Brown, 2016")]]
    assert sorted((x.xref_id, x.tier, x.contents) for x in xrefs) == [
        (1, "author-year", "Smith, 2020"),
        (2, "llm", "Jones, 2019"),
        (3, "llm", "Brown, 2016"),
    ]


@pytest.mark.parametrize(
    "citation",
    ["[Jones 2019; Brown 2016]", "[Jones 2019; Brown, in press]", "[Jones et al., 2019a, b]"],
)
async def test_every_llm_match_for_one_citation_text_is_kept(citation):
    llm = RecordingLLM(_every([2, 3]))
    xrefs, receipt = await _link_author_year(
        [f"Both were shown before {citation}."],
        [_ref(1, "Smith, J.", 2020), _ref(2, "Jones, K.", 2019), _ref(3, "Brown, L.", 2016)],
        llm,
    )

    assert llm.calls == [[(0, citation)]]
    assert sorted((x.text_id, x.xref_id, x.tier) for x in xrefs) == [(0, 2, "llm"), (0, 3, "llm")]
    assert [(c.style, c.bib_ids, c.accepted) for c in receipt.candidates] == [("llm", (2, 3), True)]


def _many_unresolved(count):
    names = [f"Na{chr(97 + index // 26)}{chr(97 + index % 26)}" for index in range(count)]
    texts = [f"Prior work ({name}, 2001) agrees." for name in names]
    # Mis-parsed years: the matcher finds no reference, so each citation goes to Tier 3.
    refs = [_ref(index + 1, f"{name}, A.", 1999) for index, name in enumerate(names)]
    return texts, refs


async def test_tier3_requests_are_batched_and_a_failed_batch_loses_only_itself():
    texts, refs = _many_unresolved(100)

    def answer(batch):
        if any(text_id == 0 for text_id, _text in batch):
            raise RuntimeError("truncated structured output")
        return [
            CitationMatch(text_id=text_id, citation_text=text, bib_id=text_id + 1)
            for text_id, text in batch
        ]

    llm = RecordingLLM(answer)
    xrefs, _receipt = await _link_author_year(texts, refs, llm)

    assert [len(call) for call in llm.calls] == [40, 40, 20]
    assert _links(xrefs, "llm") == [(text_id, text_id + 1) for text_id in range(40, 100)]


async def test_processing_error_in_one_tier3_batch_still_propagates():
    texts, refs = _many_unresolved(50)

    def answer(batch):
        if any(text_id == 45 for text_id, _text in batch):
            raise ProcessingError("rate limit exhausted")
        return []

    with pytest.raises(ProcessingError, match="rate limit exhausted"):
        await _link_author_year(texts, refs, RecordingLLM(answer))


async def test_gene_isoforms_unit_ranges_icc_and_cardinal_repeats_are_not_citations():
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior evidence.1,2 established the pathway.",
            "Subsequent reports.3,4 replicated the result.",
            "Expression of Sh3gl2 and P2ry2 remained stable.",
            "Isoforms (Iqgap1-3) and (Gabra1–5) were assayed.",
            "Samples received five10 – 15 s heating cycles.",
            "We evaluated permuted annot1 values across folds.",
            "Reliability was high (ICC [2,1] = 0.91).",
            "Twelve [12] participants completed the session.",
            "Depression was scored from mild lethargy (1) to marked lethargy (3).",
            "Control groups showed DJ (2 [1 –3]) and CON-BS (3 [2 –4]).",
            "Prevalence among adolescent girls (15–19) rose from 1.7% (6) to 76.6% (19).",
        ],
        15,
    )
    assert _links(xrefs) == [(0, 1), (0, 2), (1, 3), (1, 4)]
    assert all(
        candidate.raw not in {"(1)", "(3)", "(6)", "[1 –3]", "[2 –4]", "[2,1]", "[12]", "(15–19)"}
        or not candidate.accepted
        for candidate in receipt.candidates
    )


async def test_stray_parenthetical_counts_suppressed_in_strongly_bracketed_paper():
    bracket_sents = [f"Prior study {i} confirmed the finding [{i}]." for i in range(1, 11)]
    count_sents = [
        "Subgroup A included males (6) and Subgroup B included females (9).",
        "Follow-up losses occurred in clinic X (7) and clinic Y (5).",
        "Dropout occurred in arm 1 (3) and arm 2 (2).",
        "An unreferenced large hospital cohort (45) was excluded.",
    ]
    xrefs, _, _ = await _link_numbered(bracket_sents + count_sents, 25)
    assert all(xref.tier == "numeric" for xref in xrefs)
    assert _links(xrefs) == [(i - 1, i) for i in range(1, 11)]


def test_caption_self_xref_filter_drops_unowned_captions_but_keeps_prose():
    from bibr.paper_contents import (
        CaptionAssignment,
        CaptionAssignmentReceipt,
        CaptionCandidate,
        PaperXref,
    )
    from bibr.structure.pdf_parser import _filter_caption_self_xrefs

    sents = [
        PaperSentence(1, "Fig. 7 Overview of wearable sensors used in clinical studies.", 1, 1),
        PaperSentence(2, "Table 1 Strengths and limitations of the use of wearables.", 1, 2),
        PaperSentence(3, "Figure 1 shows the experimental workflow.", 1, 3),
        PaperSentence(4, "Figure 2 A plots patient age against income.", 1, 4),
        PaperSentence(5, "As shown in Fig. 7, sensor accuracy improved.", 1, 5),
    ]
    xrefs = [
        PaperXref(xref_id=7, xref_type="figure", contents="Fig. 7", text_id=1, start=0, end=6),
        PaperXref(xref_id=1, xref_type="table", contents="Table 1", text_id=2, start=0, end=7),
        PaperXref(xref_id=1, xref_type="figure", contents="Figure 1", text_id=3, start=0, end=8),
        PaperXref(xref_id=2, xref_type="figure", contents="Figure 2", text_id=4, start=0, end=8),
        PaperXref(xref_id=7, xref_type="figure", contents="Fig. 7", text_id=5, start=12, end=18),
    ]
    receipt = CaptionAssignmentReceipt(
        candidates=(
            CaptionCandidate(
                caption_id="caption:1",
                text="Fig. 7 Overview of wearable sensors used in clinical studies.",
                object_type="figure",
                page_number=1,
                bbox=None,
                source_index=1,
            ),
            CaptionCandidate(
                caption_id="caption:2",
                text="Table 1 Strengths and limitations of the use of wearables.",
                object_type="table",
                page_number=1,
                bbox=None,
                source_index=2,
            ),
        ),
        assignments=(
            CaptionAssignment(
                caption_id="caption:1", object_id=None, score=0.0, reasons=("unmatched",)
            ),
            CaptionAssignment(
                caption_id="caption:2", object_id=None, score=0.0, reasons=("unmatched",)
            ),
        ),
    )
    kept = _filter_caption_self_xrefs(sents, xrefs, receipt=receipt)
    assert [x.text_id for x in kept] == [3, 4, 5]


async def test_sentence_initial_gene_ranges_cardinal_with_wide_pairs_and_et_al_mixed_cue():
    # Sentence-initial gene ranges require grounding; cardinal [12] is not re-accepted by wide_pairs.
    xrefs, receipt, _ = await _link_numbered(
        [
            "Prior evidence.1,2 established this.",
            "Subsequent reports.3,4 confirmed it.",
            "Iqgap1-3 were upregulated across tissues.",
            "Brca1-3 mutations were frequently observed.",
            "Twelve [12] participants completed follow-up.",
            "Wide comparison [1, 14] was reported earlier.",
            "Third study [5] agreed.",
        ],
        20,
    )
    assert _links(xrefs) == [(0, 1), (0, 2), (1, 3), (1, 4), (5, 1), (5, 14), (6, 5)]
    twelve = next(c for c in receipt.candidates if c.text_id == 4 and c.raw == "[12]")
    assert not twelve.accepted and "spelled_cardinal_repeat" in twelve.rejection_reasons

    # "et al. (13)" matches mixed-style cue in a paper with >= 8 bracket citations.
    bracket_sents = [f"Earlier study {i} established the link [{i}]." for i in range(1, 9)]
    paren_sents = [
        "Smith et al. (13) found comparable effect sizes.",
        "Jones et al. (14) replicated this cohort.",
        "Brown et al. (15) reported consistent results.",
    ]
    mixed_xrefs, _, _ = await _link_numbered(bracket_sents + paren_sents, 20)
    assert (8, 13) in _links(mixed_xrefs, "paren-numeric")
    assert (9, 14) in _links(mixed_xrefs, "paren-numeric")
    assert (10, 15) in _links(mixed_xrefs, "paren-numeric")

    # An unrelated out-of-range count elsewhere in the paper does not drop
    # citation-backed parentheticals, while still suppressing un-cued counts.
    twelve_bracket_sents = [f"Earlier study {i} established the link [{i}]." for i in range(1, 13)]
    unrelated_count_sents = [
        "We excluded young adults (48).",
        "Subgroup A included males (6).",
        "Smith et al. (13) found comparable effect sizes.",
        "Earlier work cited (14) agreed closely.",
        "Consistent evidence in Ref. (15) supported this.",
    ]
    mixed_with_noise, _, _ = await _link_numbered(twelve_bracket_sents + unrelated_count_sents, 20)
    paren_links = _links(mixed_with_noise, "paren-numeric")
    assert (14, 13) in paren_links
    assert (15, 14) in paren_links
    assert (16, 15) in paren_links
    assert all(bib != 6 for _, bib in paren_links)


def test_pct_paren_pair_scan_is_linear_on_long_digit_runs():
    import time

    from bibr.structure.citation_linker import _PCT_PAREN_PAIR_RE

    long_digits = "1" * 20_000 + " 1.7% (6)"
    started = time.perf_counter()
    matches = list(_PCT_PAREN_PAIR_RE.finditer(long_digits))
    elapsed = time.perf_counter() - started
    assert [m.group(1) for m in matches] == ["6"]
    assert elapsed < 0.05


def test_many_equation_numbers_before_a_citation_are_read_at_once():
    import time

    from bibr.structure.citation_linker import _EQUATION_LABEL_BEFORE_RE

    assert _EQUATION_LABEL_BEFORE_RE.search("as in Eqs. (1), or (2) and ")
    started = time.process_time()
    # The linker looks at the 160 characters before a number.
    assert not _EQUATION_LABEL_BEFORE_RE.search(f"eq {'(1) or' * 26}!")
    assert time.process_time() - started < 1


# ---------------------------------------------------------------------------
# Numbers that are no citations, and citations printed in two places
# ---------------------------------------------------------------------------

_BRACKET_STYLE = [f"Prior study {i} confirmed the finding [{i}]." for i in range(1, 11)]


async def test_a_raised_bracket_with_a_number_read_as_unraised_is_linked():
    xrefs, _, _ = await _link_numbered(
        [
            *_BRACKET_STYLE,
            "The scan took half the time.<sup>[17-</sup>19]",
            "It needs no expert on site.<sup>[14</sup>,15]",
        ],
        20,
        styled=True,
    )
    assert [link for link in _links(xrefs) if link[0] >= 10] == [
        (10, 17),
        (10, 18),
        (10, 19),
        (11, 14),
        (11, 15),
    ]


async def test_powers_of_ten_in_brackets_are_no_citations():
    xrefs, _, _ = await _link_numbered(
        [
            *_BRACKET_STYLE,
            "The rate was drawn from [10−4, 10−1] in log space.",
            "The dose was in [10<sup>−12</sup>, 10<sup>−15</sup>] in every run.",
            "The whole marker is raised here<sup>[11, 12]</sup>.",
        ],
        20,
        styled=True,
    )
    assert _links(xrefs) == [*((i - 1, i) for i in range(1, 11)), (12, 11), (12, 12)]


@pytest.mark.parametrize(
    "text",
    [
        "The mask was dilated with SE = [3, 3, 3] and then eroded.",
        "There are four major groups: [1] FTLD-tau, [2] FTLD-TDP, [3] FTLD-FET, and [4] FTLD-UPS.",
    ],
)
async def test_sizes_and_list_labels_in_brackets_are_no_citations(text):
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 20)
    assert _links(xrefs) == [(i - 1, i) for i in range(1, 11)]


@pytest.mark.parametrize(
    ("text", "bib_ids"),
    [
        ("This was shown by Smith [1], Jones [2], and Lee [3].", [1, 2, 3]),
        ("In earlier work, [1] used edges, and [2] used regions.", [1, 2]),
        ("Three trials agree: [12] in mice, [4] in rats, and [7] in people.", [4, 7, 12]),
    ],
)
async def test_brackets_that_cite_works_in_a_list_are_no_labels(text, bib_ids):
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 20)
    assert [link for link in _links(xrefs) if link[0] == 10] == [(10, n) for n in bib_ids]


async def test_a_list_that_cites_the_first_works_of_a_paper_has_no_labels():
    texts = [
        "Three families of detectors exist: [1] uses edges, [2] uses regions, and [3] uses neither.",
        "The method of [4] combines them.",
        "It was extended in [5].",
        "A survey is given in [6].",
        "Our steps are: [1] cropping, [2] scaling, and [3] training.",
    ]
    xrefs, _, _ = await _link_numbered(texts, 20)
    assert _links(xrefs) == [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)]
    # Nothing else in the paper cites in brackets.
    xrefs, _, _ = await _link_numbered([texts[0]], 20)
    assert _links(xrefs) == []


async def test_a_number_printed_twice_and_one_after_an_equals_sign_are_cited():
    texts = [*_BRACKET_STYLE, "This was shown before [12, 12].", "Sources: a = [13] and b = [14]."]
    xrefs, _, _ = await _link_numbered(texts, 20)
    assert _links(xrefs)[10:] == [(10, 12), (11, 13), (11, 14)]


async def test_positions_in_a_compound_name_are_no_citations():
    xrefs, _, _ = await _link_numbered(
        [
            "Fungi carry β-(1,3) bonds in their walls.",
            "Oral treatment with (1,3)-β-glucan helped.",
            "The trial supports this (1).",
            "Later trials agree (2, 3).",
            "A review came to the same view (4).",
        ],
        20,
    )
    assert _links(xrefs) == [(2, 1), (3, 2), (3, 3), (4, 4)]


async def test_compound_numbers_beyond_the_list_are_no_second_citation_style():
    compounds = [
        "Four sesquiterpene glycosides (9–12) were isolated [15].",
        "An abietane-type diterpenoid (15) was obtained from the plant [15].",
        "Seven diterpenoid glycosides (16–19) were isolated [17, 18].",
        "Forty-three triterpenoid saponins (34–77) have been isolated.",
        "Eight saponins (78–85) were isolated from the aerial parts.",
        "The aglycones comprise three flavones (86–88) and one flavonol (110).",
    ]
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, *compounds], 20)
    assert {xref.tier for xref in xrefs} == {"numeric"}


async def test_head_counts_beyond_the_list_leave_grouped_citations_alone():
    texts = [
        "The enzyme is active in liver (12, 13).",
        "It is absent from muscle (14–16).",
        "It is induced by fasting (17, 18).",
        "Most were women (45).",
        "Some were lost (63).",
        "The rest stayed (120).",
    ]
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, *texts], 20)
    assert [bib_id for _text_id, bib_id in _links(xrefs, "paren-numeric")] == [*range(12, 19)]


async def test_a_numbered_series_of_names_is_no_run_of_raised_citations():
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 21)]
    for ref in refs:
        ref.title = "Safety of the IPV vaccine"
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 21)]
    texts = [
        "Polio returned in several countries.4",
        "Vaccines are needed there.5,6",
        "Coverage has fallen since then.7",
        "Outbreaks were seen in cities.8",
        "It contained IPV1 (15 units), IPV2 (45 units), and IPV3 (45 units) in water.",
        # Two citations after one name do not count from 1.
        "Cases fell after IPV12 in Asia, and later trials supported IPV18,19.",
    ]
    xrefs, _ = await detect_bib_xrefs_with_receipt(_body(texts) + rows, _sections(), refs)
    assert _links(xrefs) == [
        *[(0, 4), (1, 5), (1, 6), (2, 7), (3, 8)],
        *[(5, 12), (5, 18), (5, 19)],
    ]


async def test_a_bracket_cut_by_a_page_break_is_linked_on_both_sides():
    texts = [
        "The main effects include increased uptake and trafficking [15,",
        "16].",
        "They differ from hearing people in this [2–",
        "4] and in other things.",
        "The interval was wide [3,",
        "Nothing closes it here.",
    ]
    xrefs, _, sentences = await _link_numbered(texts, 20)
    assert _links(xrefs) == [(0, 15), (1, 16), (2, 2), (3, 3), (3, 4)]
    text = {sent.text_id: sent.text for sent in sentences}
    assert all(text[x.text_id][x.start : x.end] == x.contents for x in xrefs)
    # Not across two sections, nor where the list prints no numbers.
    assert (await _link_numbered(texts[:2], 20, front=(1,)))[0] == []
    assert (await _link_numbered(texts[:2], 20, row=""))[0] == []


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("The median stay was 13 [3–", "17] days in both groups."),
        ("Median follow-up was 13 (IQR [3–", "17]) months."),
        ("Agreement was good, ICC [2,", "1] = 0.91."),
        ("The median was 4, 95% CI [2,", "7] in both groups."),
    ],
)
async def test_an_interval_cut_by_a_page_break_is_no_citation(left, right):
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, left, right], 20)
    assert _links(xrefs) == [(i - 1, i) for i in range(1, 11)]


async def test_an_unread_label_takes_the_number_between_its_neighbours():
    # The list printed its preamble as entry 1, and lost the label of one entry
    # and misread that of two others.
    labels = {1: "Keywords ", 5: "", 8: "9. ", 9: "9. "}
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 13)]
    rows = [
        PaperSentence(100 + n, f"{labels.get(n, f'{n - 1}. ')}Smith AB. Work {n}.", 2, 2)
        for n in range(1, 13)
    ]
    texts = ["This is known [4].", "That is new [7].", "So is this [8].", "And that [11]."]
    xrefs, _ = await detect_bib_xrefs_with_receipt(_body(texts) + rows, _sections(), refs)
    assert _links(xrefs) == [(0, 5), (1, 8), (2, 9), (3, 12)]


@pytest.mark.parametrize(
    ("labels", "number", "bib_id"),
    [
        # One entry is missing, so the row without a label may be 3 or 4.
        (["", "1. ", "2. ", "", "5. ", "6. ", "7. "], 3, None),
        (["1. ", "2. ", "", "5. ", "6. ", "7. "], 4, None),
        # Entry 3 is printed, only later.
        (["1. ", "2. ", "", "4. ", "3. ", "5. "], 3, 5),
        # The fourth row is 6 and does not stand for 4 as well.
        (["1. ", "2. ", "5. ", "", "7. "], 6, 4),
        (["1. ", "2. ", "5. ", "", "7. "], 4, None),
    ],
)
def test_an_unread_label_takes_no_other_number(labels, number, bib_id):
    rows = {n: f"{label}Smith AB. Work." for n, label in enumerate(labels, start=1)}
    assert _citation_number_to_bib_id(rows).get(number) == bib_id


def _with_notes(texts, notes, section_type):
    """Body rows, then rows of a caption or note section (text ids from 500)."""
    sections = _sections()
    sections.append(
        PaperSection(
            section_id=3, header="", level=1, parent_section_id=0, section_type=section_type
        )
    )
    rows = [
        PaperSentence(text_id=500 + n, text=text, section_id=3, paragraph_id=9 + n)
        for n, text in enumerate(notes)
    ]
    return _body(texts) + rows, sections


@pytest.mark.parametrize("section_type", [CanonicalSection.FIGURE, CanonicalSection.FOOTNOTE])
async def test_captions_and_notes_cite_in_the_style_of_the_body(section_type):
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 21)]
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 21)]
    notes = [
        "Fig. 7. Formation of the adduct (green line) as in [12, 14–16].",
        "Reproduced with permission from ref. 17. Copyright 2021 Nature.",
        # A note's own label, and forms the body does not use, are no citations.
        "[3] We thank the staff.",
        "Panel (3) shows group B2 after 5 days.",
        "The setup. [1] laser, [2] mirror, [3] lens, and [4] camera.",
        "[1] laser, [2] mirror.",
        "Slices at MNI coordinates [12, 14, 18].",
        "Slices at the published coordinates [12].",
        "Adapted from Lee et al. [1] and [2] with permission.",
        "a = b [12]",
    ]
    sentences, sections = _with_notes(_BRACKET_STYLE, notes, section_type)
    sentences[-1].is_display_formula = True
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    linked = [link for link in _links(xrefs) if link[0] >= 500]
    assert linked == [
        (500, 12),
        (500, 14),
        (500, 15),
        (500, 16),
        (501, 17),
        (507, 12),
        (508, 1),
        (508, 2),
    ]

    # A body without brackets: "[12]" in a caption may be anything.
    sentences, sections = _with_notes(["Nothing is cited here."], notes[:1], section_type)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    assert xrefs == []


async def test_captions_cite_in_parentheses_where_the_body_does_only_that():
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 31)]
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 31)]
    notes = [
        "Fig. 1. Range of each sensor. Optical (6) and thermal (7, 8) ones do not suffice.",
        "The three steps: (1) sensing, (2) connecting, and (3) responding.",
        "(4) Scale bar, 5 mm.",
        "Higher in the first group [19 (18, 21), n = 53] than in the second.",
    ]
    sentences, sections = _with_notes(_CITES_IN_PARENTHESES, notes, CanonicalSection.FIGURE)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    assert [link for link in _links(xrefs) if link[0] >= 500] == [(500, 6), (500, 7), (500, 8)]

    # Next to brackets the parentheses can mean anything.
    texts = [*_BRACKET_STYLE, *_CITES_IN_PARENTHESES]
    sentences, sections = _with_notes(texts, notes, CanonicalSection.FIGURE)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    assert [link for link in _links(xrefs) if link[0] >= 500] == []


async def test_captions_and_notes_carry_raised_and_author_year_citations():
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 21)]
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 21)]
    texts = [f"The finding was confirmed in study<sup>{n},{n + 1}</sup>." for n in range(1, 9, 2)]
    notes = [
        "<sup>1</sup>We thank the staff.",
        "Adapted from earlier work<sup>12</sup>.",
        "<sup>1</sup> School of Medicine, Haifa, Israel. <sup>2</sup> Brain Institute, Jena, Germany.",
    ]
    sentences, sections = _with_notes(texts, notes, CanonicalSection.FOOTNOTE)
    for sent in sentences:
        sent.styled_source = sent.text
        sent.text, _ = parse(sent.text)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    assert [link for link in _links(xrefs) if link[0] >= 500] == [(501, 12)]

    refs = [_ref(1, authors="Heck, D., & Moshagen, M.", year=2018), _ref(2, authors="Klauer, K.")]
    notes = ["Note that the model has a second form (Heck & Moshagen, 2018; Klauer, 2010)."]
    sentences, sections = _with_notes(
        ["It is known (Klauer, 2020)."], notes, CanonicalSection.FOOTNOTE
    )
    xrefs, receipt = await detect_bib_xrefs_with_receipt(sentences, sections, refs)
    assert _links(xrefs) == [(0, 2), (500, 1)]
    # The references are the notes themselves: they do not cite each other.
    xrefs, _ = await detect_bib_xrefs_with_receipt(
        sentences, sections, refs, references_from_notes=True
    )
    assert _links(xrefs) == [(0, 2)]


@pytest.mark.parametrize(
    ("note", "linked"),
    [
        ("2 I. Kant, Kritik der reinen Vernunft (Berlin, 1969).", False),
        ("2 Kritik der reinen Vernunft (Berlin, 1969), p. 5.", False),
        ("2 Two kinds of freedom are told apart (Berlin, 1969).", True),
    ],
)
async def test_the_place_and_year_of_a_book_in_a_note_are_no_citation(note, linked):
    refs = [_ref(1, authors="Berlin, I.", year=1969), _ref(2, authors="Smith, J.", year=2010)]
    sentences, sections = _with_notes(["Smith (2010) says so."], [note], CanonicalSection.FOOTNOTE)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences, sections, refs)
    assert _links(xrefs) == [(0, 2), *([(500, 1)] if linked else [])]


async def test_a_caption_links_to_a_work_in_each_sentence_that_cites_it():
    refs = [_ref(1, authors="Bailey, P.", year=2018)]
    caption = (
        "Fig. 1 Mapping. D Tree of the first domain (Bailey et al. 2018). E Tree of the second "
        "domain (Bailey et al. 2018), as drawn by Bailey et al. (2018)."
    )
    sentences, sections = _with_notes(["No citation."], [caption], CanonicalSection.FIGURE)
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences, sections, refs)
    starts = [
        caption.index("(Bailey"),
        caption.index("(Bailey", 70),
        caption.index("Bailey et al. ("),
    ]
    assert [(x.text_id, x.xref_id, x.start) for x in xrefs] == [(500, 1, start) for start in starts]


@pytest.mark.parametrize("brackets", ["()", "[]"])
async def test_digits_of_names_are_no_citations_in_a_paper_that_cites_in_brackets(brackets):
    opening, closing = brackets
    cited = [f"Earlier work {opening}{n}, {n + 1}{closing} agrees." for n in range(1, 14, 2)]
    names = [
        "Plants without aao1,2,3 wilt early.",
        "Leaves of aao2,3 stayed green.",
        "The mutant aao1 did not differ.",
        "Lines of aba2 were grown in soil.",
    ]
    glued = "flattened-superscript"
    xrefs, receipt, _ = await _link_numbered(cited + names, 20)
    assert {x.xref_id for x in xrefs} == set(range(1, 15))
    assert _links(xrefs, glued) == []
    assert receipt.style_scores[glued] == 0.0

    # Brackets that cite a small part of the list settle nothing.
    xrefs, _, _ = await _link_numbered(cited[:3] + names, 20)
    assert _links(xrefs, glued)


async def test_each_marker_of_a_sentence_is_a_citation():
    text = "Use was high in Oslo [1], Rome [2] and Bern [1, 3], and in Oslo again [1]."
    xrefs, _, _ = await _link_numbered([text], 3)
    assert sorted((x.start, x.xref_id, text[x.start : x.end]) for x in xrefs) == [
        (21, 1, "[1]"),
        (31, 2, "[2]"),
        (44, 1, "[1, 3]"),
        (44, 3, "[1, 3]"),
        (70, 1, "[1]"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "As shown in [1] by Smith (2020), it holds.",
        "As shown (Smith, 2020; Smith, 2020), it holds.",
        "As shown [1][1], it holds.",
    ],
)
async def test_two_prints_of_one_citation_are_one_link(text):
    refs = [_ref(1, authors="Smith, A.", year=2020), _ref(2, authors="Jones, B.", year=2019)]
    xrefs, _ = await detect_bib_xrefs_with_receipt(_body([text]), _sections(), refs)
    assert [x.xref_id for x in xrefs] == [1]


# Four sentences that prove a paper cites as "(21)".
_CITES_IN_PARENTHESES = [f"Earlier work agrees on this ({n})." for n in range(21, 25)]


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("The disease spreads fast (2).", [2]),
        ("Fusion improves the forecast (2, 3), as it did before (1–3).", [1, 2, 2, 3, 3]),
        ("Dong et al. (3) proposed another fusion.", [3]),
        ("The older models (1), and the newer ones, agree.", [1]),
        # The number of an equation.
        ("Plugging (3) into (1) gives the result.", []),
        ("The gain follows from (2).", []),
        ("At each step we minimise (2), as the others do.", []),
        ("Solving it for the gain yields (2).", []),
        ("The same sample was obtained (2).", [2]),
        ("The additive formulation (2) does not change it.", []),
        ("The loss is y = a + b (2).", []),
        ("As equation (2) shows, both agree.", []),
        ("The weights in (1) and (2), respectively, sum to one.", []),
    ],
)
async def test_a_number_that_an_equation_has_too_is_cited(text, cited):
    formulas = [f"y = a + b , \\quad ({n})" for n in range(1, 4)]
    texts = [*formulas, *_CITES_IN_PARENTHESES, text]
    xrefs, _, _ = await _link_numbered(texts, 30, formulas=range(3))
    assert sorted(x.xref_id for x in xrefs if x.text_id == len(texts) - 1) == cited

    # A paper that does not cite this way elsewhere: only equations.
    xrefs, _, _ = await _link_numbered([*formulas, text], 30, formulas=range(3))
    assert xrefs == []


async def test_equations_close_no_gap_in_the_numbering():
    formulas = ["y = a + b , \\quad (4)", "y = c + d , \\quad (5)"]
    cited = [f"Earlier work agrees on this ({n})." for n in (1, 2, 3)]
    here = "The loss in (4) and the bound (5) hold."
    later = [f"Later work agrees on this ({n})." for n in range(6, 12)]
    xrefs, _, _ = await _link_numbered(
        [*formulas, *cited, here, *later], 30, formulas=range(len(formulas))
    )
    assert [bib for _, bib in _links(xrefs)] == [1, 2, 3, *range(6, 12)]


async def test_a_number_behind_a_name_that_ends_in_a_digit_is_cited():
    text = "We used CRISPR-Cas9 (24) and the promoters KST1 (25) and SIG6 (12, 26)."
    xrefs, _, _ = await _link_numbered([*_CITES_IN_PARENTHESES, text], 30)
    here = len(_CITES_IN_PARENTHESES)
    assert [bib for row, bib in _links(xrefs) if row == here] == [12, 24, 25, 26]

    # A paper that cites in brackets: the parentheses count something.
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 30)
    assert [bib for row, bib in _links(xrefs) if row == len(_BRACKET_STYLE)] == []


@pytest.mark.parametrize(
    ("before", "text", "after", "cited"),
    [
        # What the paper would skip between 20 and 25, and behind 28.
        (
            20,
            "Rates vary from 76.6% (21) and 86% (22) to 40% (23) and 59.7% (24).",
            25,
            [*range(21, 25)],
        ),
        (28, "It was more frequent in younger age groups (29, 30).", None, [29, 30]),
        # A unit behind the numbers is no coincidence.
        (4, "The median stay was 6 (5–8) days.", 9, []),
        (4, "Children aged (5–8) years took part.", 9, []),
        # One of the skipped numbers is not here, so these can be counts.
        (20, "Rates vary from 76.6% (21) and 86% (22) to 40% (24).", 25, []),
        (20, "Rates vary from 76.6% (21) and 86% (22).", 21, []),
        (20, "Rates vary from 76.6% (17) and 86% (18).", 21, []),
    ],
)
async def test_refused_numbers_that_close_a_gap_in_the_numbering(before, text, after, cited):
    counted = "In all, 12.5% (3) and 50% (4) of them left."
    texts = [
        *(f"Work of this kind is known to help people ({n})." for n in range(1, before + 1)),
        counted,
        text,
        *([f"It is known to help elsewhere ({after})."] if after else []),
    ]
    xrefs, _, _ = await _link_numbered(texts, 30)
    links = _links(xrefs)
    assert [bib for row, bib in links if row == before] == []
    assert [bib for row, bib in links if row == before + 1] == cited


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("Models forecast the disease stage (17–19).", [17, 18, 19]),
        ("They did so at this stage (20).", [20]),
        ("All had cancer of stage (3).", []),
        ("The answers to item (17) were left out.", []),
        ("It was estimated with the MDRD equation (26).", [26]),
        ("It was estimated with the Cockcroft-Gault formula (26), as before.", [26]),
        ("They need an amino acid formula (26).", [26]),
        # Equations that bibr did not find.
        ("We put this into equation (26).", []),
        ("Solving equation (26), we find the rate.", []),
        ("It is given by the following formula (26).", []),
        ("It was estimated with the equation (1).", []),
        ("See Equation (26).", []),
    ],
)
async def test_a_word_that_takes_a_label_can_end_a_cited_clause(text, cited):
    texts = ["y = a + b , \\quad (1)", *_CITES_IN_PARENTHESES, text]
    xrefs, _, _ = await _link_numbered(texts, 30, formulas=[0])
    assert sorted(x.xref_id for x in xrefs if x.text_id == len(texts) - 1) == cited


async def test_a_marker_cut_off_from_its_sentence_is_a_citation():
    texts = [
        *_CITES_IN_PARENTHESES,
        "The risk was described by Chen et al",
        "(20).",
        "(3) Third point.",
    ]
    xrefs, _, _ = await _link_numbered(texts, 30)
    assert [(x.text_id, x.xref_id) for x in xrefs if x.text_id > 3] == [(5, 20)]

    # A page break parts the paragraphs. Without a full stop the row can be the
    # number of an equation.
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 31)]
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 31)]
    for row, linked in (("(20).", [(5, 20)]), ("(20)", [])):
        sentences = _body([*texts[:5], row])
        sentences[-1].paragraph_id += 1
        xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, _sections(), refs)
        assert [link for link in _links(xrefs) if link[0] > 3] == linked


async def test_a_spaced_list_is_read_on_where_its_raised_print_is_lost():
    def raised(*numbers):
        return " ".join(f"<sup>{number}</sup>" for number in numbers)

    texts = [
        f"Pain was common.{raised(1, 2)}",
        f"Sleep was poor.{raised(3, 5)}",
        f"Mood was low.{raised(4, 6)}",
        f"Severity mattered.{raised(7, 8)} 9 11–13 15",
        f"In women,{raised(2, 4)} 6 8 10 although not in men, it rose.",
        f"It took time.{raised(1, 3)} 12 15 patients left.",
        f"It took days.{raised(1, 3)} 12 were enough.",
        f"The dose was low.{raised(2, 5)} 7.5 mg helped.",
        f"The order is wrong.{raised(5, 7)} 6 9",
        f"Reference 40 is missing.{raised(5, 7)} 9 40",
        f"They were seen after surgery.{raised(5, 7)} 12 18 and 20 hours were enough.",
        f"There were groups.{raised(5, 7)} 12 18 animals each were used.",
        f"We added the drug.{raised(5, 7)} 12 18 nM of it were enough.",
        f"They took it.{raised(5, 7)} 12 18 IU were enough.",
        f"They waited.{raised(5, 7)} 12 18 ms of it were enough.",
        f"They turned.{raised(5, 7)} 12 18 rpm were enough.",
    ]
    xrefs, _, _ = await _link_numbered(texts, 20, styled=True)
    cited = {n: [x.xref_id for x in xrefs if x.text_id == n] for n in range(3, 16)}
    assert cited == {
        3: [7, 8, 9, 11, 12, 13, 15],
        4: [2, 4, 6, 8, 10],
        5: [1, 3],
        6: [1, 3],
        7: [2, 5],
        8: [5, 7],
        9: [5, 7],
        10: [5, 7],
        11: [5, 7],
        12: [5, 7],
        13: [5, 7],
        14: [5, 7],
        15: [5, 7],
    }


async def test_a_number_at_the_end_of_a_name_is_no_citation():
    raised = [f"Earlier work agrees<sup>{n},{n + 1}</sup> with this." for n in (1, 5, 7)]
    lost = [f"Later work differs{n},{n + 1} from this." for n in (9, 11, 13)]
    names = [
        "The OCI-AML3 cells grew.",
        "Models were fitted with lme4 in R.",
        "Reads were aligned to hg18 first.",
        # A protein, though the word is printed alone as well.
        "Activity of caspase was measured, and cells lacked caspase3 in this.",
    ]
    glued = "flattened-superscript"
    row = "{n}. AML in adults. "
    cited = [(3, 9), (3, 10), (4, 11), (4, 12), (5, 13), (5, 14)]
    texts = [*raised, *lost, *names, "The cells grew.17", "It fell in 3 of the cells.18"]
    xrefs, receipt, _ = await _link_numbered(texts, 20, styled=True, row=row)
    # Behind a full stop a number belongs to no name.
    assert _links(xrefs, glued) == [*cited, (10, 17), (11, 18)]
    assert {c.raw for c in receipt.candidates if "numbered_name" in c.rejection_reasons} == {
        "3",
        "4",
        "18",
    }


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("Earlier work agrees [4—8].", [4, 5, 6, 7, 8]),
        ("Earlier work agrees [4―6, 9].", [4, 5, 6, 9]),
        ("Earlier work agrees [4-6 ].", [4, 5, 6]),
        ("Earlier work agrees [ 4–6, 9 ].", [4, 5, 6, 9]),
        ("The mean age was 6 [4—8] years.", []),
        ("The mean was 6 [4–8] versus 3 [2–5]; p = 0.008.", []),
        ("Agreement was good (ICC [2,1] was 0.8).", []),
    ],
)
async def test_the_dashes_and_spaces_of_a_bracket(text, cited):
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 20)
    assert [x.xref_id for x in xrefs if x.text_id == len(_BRACKET_STYLE)] == cited


async def test_the_steps_of_a_scale_are_no_citation():
    cited = [f"Earlier work agrees on this ({n})." for n in range(1, 11)]
    scales = [
        "Pain was rated on a Likert scale (1–5).",
        "We noted the grade (1–4) of each case.",
        "The rooms were numbered (1–8).",
    ]
    xrefs, receipt, _ = await _link_numbered([*cited, *scales], 20)
    assert [x.xref_id for x in xrefs] == list(range(1, 11))
    assert sum("scale_steps" in c.rejection_reasons for c in receipt.candidates) == 3

    # Two of them in a sentence about ratings are scales whatever stands in front of them.
    pair = "They rated their anger (1–5) and blame (1–6)."
    xrefs, _, _ = await _link_numbered([*cited, pair], 20)
    assert [x.xref_id for x in xrefs] == list(range(1, 11))

    # The first citation of a paper can stand behind such a word.
    first = "They used the usual scale (1–3)."
    later = [f"Earlier work agrees on this ({n})." for n in range(4, 14)]
    xrefs, _, _ = await _link_numbered([first, *later], 20)
    assert [x.xref_id for x in xrefs if x.text_id == 0] == [1, 2, 3]


@pytest.mark.parametrize("brackets", ["()", "[]"])
@pytest.mark.parametrize(
    "text",
    [
        "Several frailty scales {} have been proposed.",
        "Expression levels {} rise in tumours.",
        "It is alike at the population level {}.",
        "Several treatment options {} exist.",
        "Large-scale studies {} agree.",
        "Many patients with type 2 {} diabetes take part.",
        "Outcomes in wave 3 {} were worse than before (p < 0.01).",
    ],
)
async def test_the_first_works_are_cited_again_behind_scales_and_labels(brackets, text):
    opening, closing = brackets
    cited = [f"Earlier work agrees on this {opening}{n}{closing}." for n in range(1, 11)]
    here = text.format(f"{opening}1–4{closing}")
    xrefs, _, _ = await _link_numbered([*cited, here], 20)
    assert [x.xref_id for x in xrefs if x.text_id == len(cited)] == [1, 2, 3, 4]

    twice = f"Large-scale studies {opening}1–3{closing} and reviews {opening}1–4{closing} agree."
    xrefs, _, _ = await _link_numbered([*cited, twice], 20)
    assert [x.xref_id for x in xrefs if x.text_id == len(cited)] == [1, 2, 3, 1, 2, 3, 4]


async def test_the_codes_of_answers_are_no_citations():
    codes = [
        "Sex was coded as male (1), female (2).",
        "Smoking was coded as never (1), current (2).",
        "The outcome was coded as alive (1), dead (2).",
    ]
    xrefs, _, _ = await _link_numbered(codes, 30)
    assert xrefs == []

    cited = [f"Earlier work agrees on this ({n})." for n in range(1, 11)]
    answers = "The answers were yes (1), no (2), unsure (3)."
    doubled = "It doubled until 2019 (3), and most now have the disease (4)."
    xrefs, _, _ = await _link_numbered([*cited, answers, doubled], 30)
    assert [link for link in _links(xrefs) if link[0] > 9] == [(11, 3), (11, 4)]


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("We tried peak widths of [1, 8], [2, 8], [1, 6] and [2, 6].", []),
        ("The bins were [1, 5], [5, 9] and [9, 13].", []),
        # Two brackets can cite one work for two things.
        ("Networks [3, 7] and [5, 7] are in use.", [3, 7, 5, 7]),
        ("Others agree [3, 8], [8, 12].", [3, 8, 12]),
        ("Others agree [1, 2], [3, 4].", [1, 2, 3, 4]),
        ("Others agree [1, 2]. So do we [2, 3].", [1, 2, 2, 3]),
    ],
)
async def test_neighbouring_brackets_that_share_a_number_are_ranges(text, cited):
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 20)
    assert [x.xref_id for x in xrefs if x.text_id == len(_BRACKET_STYLE)] == cited


async def test_a_paper_that_cites_in_brackets_grades_in_parentheses():
    cited = [f"Earlier work agrees on this [{n}]." for n in range(1, 19)]
    grades = [
        "Strokes were minor (1–4), moderate (5–15) or severe (16–20).",
        "The outcome was good (1–2) or poor (3–6).",
        "A poor outcome (3–6) was rare.",
    ]
    xrefs, _, _ = await _link_numbered([*cited, *grades], 20)
    assert [x.xref_id for x in xrefs] == list(range(1, 19))

    # The word before it tells a citation, and few brackets prove no style.
    xrefs, _, _ = await _link_numbered([*cited, *grades, "It fits two trials (13, 14)."], 20)
    assert [x.xref_id for x in xrefs if x.text_id > 17] == [13, 14]
    xrefs, _, _ = await _link_numbered([*cited[:3], *(t.replace("(1–", "(7–") for t in grades)], 20)
    assert any(x.tier == "paren-numeric" for x in xrefs)


async def test_a_bracket_is_read_on_behind_the_foot_of_a_page():
    sections = _sections()
    sections.append(
        PaperSection(section_id=3, header="", level=1, parent_section_id=0, section_type="other")
    )
    sentences = _body([*_BRACKET_STYLE, "Others found the same [12,", "Received 3 May.", "13]."])
    sentences[-2].section_id = 3
    refs = [_ref(n, authors="Smith AB", text_id=100 + n) for n in range(1, 21)]
    rows = [PaperSentence(100 + n, f"{n}. Smith AB. Work {n}.", 2, 2) for n in range(1, 21)]
    xrefs, _ = await detect_bib_xrefs_with_receipt(sentences + rows, sections, refs)
    assert [link for link in _links(xrefs) if link[0] > 9] == [(10, 12), (12, 13)]


def test_numbers_that_cannot_be_read_do_not_end_a_shared_row():
    def cut(row):
        return [int(piece.partition(".")[0]) for piece in _numbered_pieces(row)]

    entry = "{}. Smith AB. Work {} of the river."
    row = " ".join(entry.format(n, "abc"[n % 3]) for n in range(4, 15) if n not in (6, 7, 11))
    assert cut(row) == [4, 5, 8, 9, 10, 12, 13, 14]
    # Four in a row are too many: the numbers can be something else.
    row = " ".join(entry.format(n, "abc"[n % 3]) for n in (4, 5, 6, 11, 12, 13))
    assert cut(row) == [4, 5, 6]


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("They had: (1) a stroke as defined in 2019 (9); (2) an age of 18 years.", [9]),
        ("(5) Patients with lesions; (6) a long illness; and (7) use of drugs (12);", [12]),
        ("It was used before (5); (6) and (7) did so as well.", [5, 6, 7]),
        # Nothing follows these numbers, so they are no list.
        ("It doubled until 2019 (3), and most now have the disease (4).", [3, 4]),
        ("These were (1) age, (2) sex, and (3) weight.", []),
    ],
)
async def test_numbered_items_with_a_citation_between_them(text, cited):
    texts = [*_CITES_IN_PARENTHESES, text]
    xrefs, _, _ = await _link_numbered(texts, 30)
    assert sorted(x.xref_id for x in xrefs if x.text_id == len(texts) - 1) == cited


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("Ann Berg1 Jo van Silver1,2", []),
        ("Ann C. Berg, MD, PhD1 and Jo Silver, MBBS2", []),
        ("Ann Berg and Jo Silver found this in their work1,2.", [1, 2]),
    ],
)
async def test_a_row_of_names_cites_nothing(text, cited):
    texts = [text, *(f"Earlier work agrees{n},{n + 1} with this." for n in (1, 3, 5))]
    xrefs, _, _ = await _link_numbered(texts, 30)
    assert sorted(x.xref_id for x in xrefs if x.text_id == 0) == cited
    assert {x.xref_id for x in xrefs if x.text_id} == {1, 2, 3, 4, 5, 6}


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("They filled in the Patient Health Questionnaire (PHQ-9; 8).", [8]),
        ("It was tested in a randomised controlled trial (RCT; 9, 12), with success.", [9, 12]),
        ("They used the short form (see the Model of Fear; MoF; 7).", [7]),
        ("It matters for this disease (5; Appendix 2, reference 51).", [5]),
        ("This was seen in two families (1–3; https://example.org/list).", [1, 2, 3]),
        # Values that share their bracket.
        ("They were older than that sample (M = 4.57 vs. 3.30; 13).", []),
        ("Most were young (12; SD 3) and lived alone.", []),
        ("They had two groups (n = 12; 14).", []),
        ("It has more entries than the list (Appendix; 45).", []),
        ("The first case (15; male) was sent home.", []),
        ("Groups were small (12; control) or large (24; treatment).", []),
        ("The dose was low (mg/kg; 10), as was the spread (SD; 12).", []),
        ("Overweight was defined by the usual cut-off (BMI; 25).", []),
        ("Cells were kept in a buffer (NaCl; 15).", []),
    ],
)
async def test_a_citation_that_shares_its_bracket_with_words(text, cited):
    texts = [*_CITES_IN_PARENTHESES, text]
    xrefs, _, _ = await _link_numbered(texts, 30)
    links = [x for x in xrefs if x.text_id == len(texts) - 1]
    assert [x.xref_id for x in links] == cited
    assert {x.start is not None and text[x.start : x.end] for x in links} <= {
        "8", "9, 12", "7", "5", "1–3"
    }  # fmt: skip

    # Such numbers don't prove that a paper cites this way.
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 30)
    assert [x for x in xrefs if x.text_id == len(_BRACKET_STYLE)] == []


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        ("The loadings were.67 for anger and.51 for fear.", []),
        ("The share of variance fell from.23 to.06 in the end.", []),
        ("It differed by.05 at most.", []),
        ("This was shown before.12 It holds for all.", [12]),
    ],
)
async def test_a_decimal_that_lost_its_space_is_no_citation(text, cited):
    texts = [*(f"Earlier work agrees.{n},{n + 1} It holds." for n in range(1, 9, 2)), text]
    xrefs, _, _ = await _link_numbered(texts, 70)
    assert [x.xref_id for x in xrefs if x.text_id == len(texts) - 1] == cited
    assert {x.xref_id for x in xrefs if x.text_id < len(texts) - 1} == set(range(1, 9))


async def test_degrees_of_freedom_behind_a_space_are_no_citation():
    text = "The effect of the day was clear: F [1, 13] = 5.2, and t [12] > 2.1 as before [14]."
    xrefs, _, _ = await _link_numbered([*_BRACKET_STYLE, text], 20)
    assert [x.xref_id for x in xrefs if x.text_id == len(_BRACKET_STYLE)] == [14]


async def test_the_number_at_the_end_of_a_raised_name_is_no_citation():
    # Some letters of the raised name were read as set on the line or below it.
    name = "Cx3cr1<sup>C</sup>r<sub>eERT</sub><sup>2</sup>"
    texts = [
        *(f"Earlier work agrees<sup>{n},{n + 1}</sup> on this." for n in range(1, 9, 2)),
        f"We used {name} mice in this study.",
        "The protein CD<sup>9</sup> was measured.",
    ]
    xrefs, _, _ = await _link_numbered(texts, 20, styled=True)
    assert [x.xref_id for x in xrefs if x.text_id == 4] == []
    assert [x.xref_id for x in xrefs if x.text_id == 5] == [9]

"""The funders and award numbers a fast run reads from a funding statement without an LLM."""

from __future__ import annotations

import time

import pytest

from bibr.extract.funding_rules import parse_funding_statement


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            "Funding: This work was supported by the National Science Foundation (grant no. "
            "BCS-1734304) and the Deutsche Forschungsgemeinschaft (DFG) under grant 431549029.",
            [
                ("National Science Foundation", ["BCS-1734304"]),
                ("Deutsche Forschungsgemeinschaft (DFG)", ["431549029"]),
            ],
        ),
        # The award is printed before its funder, joined by "from".
        (
            "This study was funded by grant R01 MH075750 from the National Institute of Mental "
            "Health.",
            [("National Institute of Mental Health", ["R01 MH075750"])],
        ),
        # An acronym named again later is the same funder; its award joins the first mention.
        (
            "This work was funded by the Medical Research Council (MRC) and the Wellcome Trust. "
            "MRC grant MR/N0137941/1.",
            [("Medical Research Council (MRC)", ["MR/N0137941/1"]), ("Wellcome Trust", [])],
        ),
        # A bracket that names the funder again keeps that second name with it.
        (
            "Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – "
            "Project-ID 390685813.",
            [("Deutsche Forschungsgemeinschaft (DFG, German Research Foundation)", ["390685813"])],
        ),
        # An award after the acronym inside its bracket belongs to the funder.
        (
            "Supported by a Vidi grant from the Netherlands Organization for Scientific Research "
            "(NWO; grant ID 452-17-002).",
            [("Netherlands Organization for Scientific Research (NWO)", ["452-17-002"])],
        ),
        # Horizon 2020 is the EU's programme, not a funder of its own ...
        (
            "This project has received funding from the European Union's Horizon 2020 research "
            "and innovation programme under grant agreement No 101025041.",
            [("European Union", ["101025041"])],
        ),
        # ... and a council funding "under" it keeps the award.
        (
            "This work was supported by the European Research Council (ERC) under the European "
            "Union's Horizon 2020 research and innovation programme (grant agreement No 817962).",
            [("European Research Council (ERC)", ["817962"])],
        ),
        # A line-break hyphen inside an identifier is closed up.
        (
            "Supported by the Research Council of Norway (grant CMS- CSST-2021-A01).",
            [("Research Council of Norway", ["CMS-CSST-2021-A01"])],
        ),
        # An acronym before its own numbered project is the funder.
        (
            "This work was supported through the USDA-ARS center project 6026-10700-001-000D.",
            [("USDA-ARS", ["6026-10700-001-000D"])],
        ),
        (
            "This work was supported by GSK study identifier: [218585].",
            [("GSK", ["218585"])],
        ),
    ],
)
def test_reads_the_funders_and_their_awards(statement, expected):
    assert parse_funding_statement(statement) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "",
        "NA.",
        "This research received no external funding.",
        "The authors received no specific funding for this work. The funders had no role in "
        "study design, data collection and analysis.",
        "This study was approved by the ethics committee of the University of Example.",
        "This work was supported by HPC resources of the computing project.",
    ],
)
def test_a_statement_that_names_no_funding_gives_none(statement):
    assert parse_funding_statement(statement) == []


def test_an_award_of_a_funder_that_is_not_recognised_goes_to_nobody_else():
    statement = (
        "This work was supported by the Alpine Science Foundation (AB-1204) to R.S. R.A. is "
        "funded by a doctoral fellowship (CD-5678) from the Regió de Muntanya. J.D. is funded by "
        "a Ramón Vidal contract (EF-1213). Grant number: 91011."
    )
    assert parse_funding_statement(statement) == [
        ("Alpine Science Foundation", ["AB-1204"]),
        ("Regió de Muntanya", ["CD-5678", "91011"]),
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "RA was supported by grant CD-5678.",
        "The first author was also supported by the Grant No. CD-5678.",
        "The project (grant number CD-5678) ran from January 2020 to December 2022.",
        "RA received the grant (CD-5678) from the Foundation.",
        "RA was supported by a Specific Research grant (CD-5678).",
        "RA was supported by a Junior Clinical Research Fellowship (CD-5678).",
    ],
)
def test_an_award_in_a_sentence_of_its_own_goes_to_the_funder_named_before(sentence):
    statement = f"This work was supported by the Alpine Science Foundation. {sentence}"
    assert parse_funding_statement(statement, [("Rosa", "Adler")]) == [
        ("Alpine Science Foundation", ["CD-5678"])
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "The CORAL study (NCT01038583) was supported by the Alpine Science Foundation.",
        "The CORAL study (4217) was supported by the Alpine Science Foundation.",
        "Supported by the CORAL study (NCT01038583) and the Alpine Science Foundation.",
    ],
)
def test_the_name_of_a_study_is_no_funder(statement):
    assert [name for name, _ in parse_funding_statement(statement)] == ["Alpine Science Foundation"]


def test_a_name_known_by_two_spellings_always_joins_the_same_funder():
    # The acronym isn't the initials of the name, so the first two are two funders until the third
    # sentence. Eight pairs, because the order of a set of strings changes from process to process.
    for name, short in (
        ("German Research Foundation", "DFG"),
        ("Dutch Research Council", "NWO"),
        ("Swedish Research Council", "SRV"),
        ("Research Foundation Flanders", "FWO"),
        ("Austrian Science Fund", "FWF"),
        ("Research Council of Norway", "NFR"),
        ("Polish National Science Centre", "NCN"),
        ("Hungarian Scientific Research Fund", "OTKA"),
    ):
        assert parse_funding_statement(
            f"The study was funded by the {short} (grant 1111111). It was also funded by the "
            f"{name} (grant 2222222). The {name} ({short}) also funded it with grant 3333333."
        ) == [(short, ["1111111"]), (name, ["2222222", "3333333"])]


def test_an_authors_initials_are_not_a_funder():
    statement = "JB was supported by a Wellcome Trust fellowship (204841/Z/16/Z)."
    assert parse_funding_statement(statement, [("Jane", "Brown")]) == [
        ("Wellcome Trust", ["204841/Z/16/Z"])
    ]


def test_a_person_the_grant_was_awarded_to_is_not_a_funder():
    statement = (
        "This work was supported by the Swiss National Science Foundation (grant 100014_179134 "
        "awarded to Anna Keller)."
    )
    names = [name for name, _ in parse_funding_statement(statement, [("Anna", "Keller")])]
    assert names == ["Swiss National Science Foundation"]


def test_years_and_call_identifiers_are_not_awards():
    statement = (
        "Funded by the European Commission under call FP7-PEOPLE-2013-ITN in 2014 "
        "(grant agreement No. 607139)."
    )
    assert parse_funding_statement(statement) == [("European Commission", ["607139"])]


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            "The study was funded by the NSF (grant 1111111). It was also funded by the National "
            "Science Foundation (grant 2222222).",
            [("National Science Foundation", ["1111111", "2222222"])],
        ),
        (
            "Supported by Grants-in-Aid for Scientific Research from the Japan Society for the "
            "Promotion of Science (JSPS KAKENHI Grant Number JP23K08000).",
            [("Japan Society for the Promotion of Science", ["JP23K08000"])],
        ),
        (
            "Supported by the Fonds de la Recherche Scientifique – FNRS (T.0123.20). FNRS grant "
            "J.0456.21.",
            [("Fonds de la Recherche Scientifique – FNRS", ["T.0123.20", "J.0456.21"])],
        ),
    ],
)
def test_an_acronym_and_the_name_with_these_initials_are_one_funder(statement, expected):
    assert parse_funding_statement(statement) == expected


@pytest.mark.parametrize(
    ("statement", "names"),
    [
        # Topics may follow a comma, a second organisation may not.
        (
            "Funded by the Ministry of Education, Culture, Sports, Science and Technology and the "
            "Alpine Ministry of Health, Labour and Welfare.",
            [
                "Ministry of Education, Culture, Sports, Science and Technology",
                "Alpine Ministry of Health, Labour and Welfare",
            ],
        ),
        (
            "Supported by the National Heart, Lung, and Blood Institute and the Alpine Trust.",
            ["National Heart, Lung, and Blood Institute", "Alpine Trust"],
        ),
        # A possessive ends the funder, or belongs to its name.
        (
            "Funded by the European Union's Horizon 2020 programme and King's College Alpine.",
            ["European Union", "King's College Alpine"],
        ),
        (
            "Supported by the Alzheimer's Association and Harbour University People's Hospital.",
            ["Alzheimer's Association", "Harbour University People's Hospital"],
        ),
        # The kind of grant is no part of the name.
        ("Supported by a Harbour Trust Clinical Research Fellowship.", ["Harbour Trust"]),
        ("Funded by an MRC Clinician Scientist Award and a UKRI Future Leaders Fellowship.",
         ["MRC", "UKRI"]),
        ("Supported by the DFG Emmy Noether Research Group grant AB 123/4-1.", ["DFG"]),
        ("Supported by a Grant-in-Aid for JSPS Fellows.", ["JSPS"]),
        ("Supported by the Research Grants Council and the Alpine Grant Agency.",
         ["Research Grants Council", "Alpine Grant Agency"]),
        # Nor is what the grant is for.
        ("AR acknowledges ANRF for NPDF (PDF/2025/007000).", ["ANRF"]),
        # A university with its town.
        (
            "Supported by the University of California, San Diego and the University of Texas at "
            "Austin.",
            ["University of California, San Diego", "University of Texas at Austin"],
        ),
        ("Funded by the University of Alpine, San Martin.", ["University of Alpine"]),
        # Quotation marks stay outside, except around the first words of a name.
        ("Supported by the “Harbour” Foundation.", ["“Harbour” Foundation"]),
        ("Supported by the “Young Minds” Program of the Alpine Ministry of Science.",
         ["Alpine Ministry of Science"]),
        # Small letters.
        ("Supported by the National natural science foundation of Alpina (12345678).",
         ["National natural science foundation of Alpina"]),
        ("Funded by the Harbour Pharmaceutical Co., Ltd. and Alpine Biotech GmbH.",
         ["Harbour Pharmaceutical Co., Ltd", "Alpine Biotech GmbH"]),
        # What a ministry is for goes on over commas.
        ("Funded by the Ministry of Research, Technology and Space (BMFTR).",
         ["Ministry of Research, Technology and Space (BMFTR)"]),
        ("Supported by the Ministry of Science, Research and the Arts Alpine-Harbour (MWA).",
         ["Ministry of Science, Research and the Arts Alpine-Harbour (MWA)"]),
        ("Funded by the Alpine Institutes of Health, Harbour Center for Sciences, Clinical Award.",
         ["Alpine Institutes of Health", "Harbour Center for Sciences"]),
        # A hyphen between spaces is a dash.
        ("Funded by the Fundação de Pesquisa Alpina - Brasil (FPAB).",
         ["Fundação de Pesquisa Alpina - Brasil (FPAB)"]),
        # A bracket holds the project, not the acronym of the funder.
        ("Funded by the European Union (GRIPBOT, 101000001; HARBOURCELL, 101000002).",
         ["European Union"]),
        ("Funded by the Alpine Research Foundation ARF (GRIP, 101000001).",
         ["Alpine Research Foundation ARF"]),
        ("Funded by the Alzheimer’s Society of Alpina and the University of Alpine at Harbour.",
         ["Alzheimer’s Society of Alpina", "University of Alpine at Harbour"]),
        # A fellowship with a name stands for whoever pays it.
        ("Ada Reed is funded by the Harbour Fellowship.", ["Harbour Fellowship"]),
        ("Ada Reed is supported by an Alpine Foundation First Fellowship.", ["Alpine Foundation"]),
        ("Supported by A.R.’s Alpine University Start-up Fund.", ["Alpine University"]),
        # Other languages.
        ("Supported by Princess Ada bint Reed University and Prince Ivo bin Reed University.",
         ["Princess Ada bint Reed University", "Prince Ivo bin Reed University"]),
        ("Supported by the Fonds de recherche du Québec and the Agence nationale de la recherche.",
         ["Fonds de recherche du Québec", "Agence nationale de la recherche"]),
        ("Funded by the Ministerium für Ländliche Entwicklung, Umwelt und Landwirtschaft des Landes "
         "Alpina.", ["Ministerium für Ländliche Entwicklung, Umwelt und Landwirtschaft des Landes Alpina"]),
        ("Supported by Harbour city Natural Science Foundation of Alpina.",
         ["Harbour city Natural Science Foundation of Alpina"]),
        # An acronym and what it stands for, with a number in the same bracket.
        ("Supported by the HAES (Harbour Academic Exchange Service, Project ID: 57000000).",
         ["HAES (Harbour Academic Exchange Service)"]),
        ("Supported by the Department of Science and Technology—Science Education Institute.",
         ["Department of Science and Technology", "Science Education Institute"]),
    ],
)  # fmt: skip
def test_where_the_name_of_a_funder_ends(statement, names):
    assert [name for name, _ in parse_funding_statement(statement)] == names


@pytest.mark.parametrize(
    ("statement", "names"),
    [
        ("Funded by NSF and NIH.", ["NSF", "NIH"]),
        ("Supported by the Alpine Research Council and Wellcome.",
         ["Alpine Research Council", "Wellcome"]),
        ("Supported by the Alpine Society, Formas and Vinnova.",
         ["Alpine Society", "Formas", "Vinnova"]),
        ("Sponsored by AstraZeneca and Harbour Sankyo.", ["AstraZeneca", "Harbour Sankyo"]),
        # In a list that a cue opens, a name needs no word such as "foundation".
        (
            "We acknowledge funding from the Royal Society (AB1200000), the EPSRC "
            "(EP/T000000/1 to JN), and Harbour Light Source.",
            ["Royal Society", "EPSRC", "Harbour Light Source"],
        ),
        (
            "Supported by the Alpine Science Foundation (No. 2024AB10000 to MF), the Harbour "
            "Young Talents Program of Alpine Region (Third Batch).",
            ["Alpine Science Foundation", "Harbour Young Talents Program of Alpine Region"],
        ),
        # The funder in front of the verb.
        ("Harbour Innovates funded this project.", ["Harbour Innovates"]),
        # Other languages.
        ("Finanziato dal Ministero dell’Università e della Ricerca e dalla Fondazione Alpina.",
         ["Ministero dell’Università e della Ricerca", "Fondazione Alpina"]),
        ("Financiado por la Fundação para a Ciência e a Tecnologia (FCT).",
         ["Fundação para a Ciência e a Tecnologia (FCT)"]),
        ("Cette étude a été financée par la Ligue Nationale contre le Cancer et la Région Alpine.",
         ["Ligue Nationale contre le Cancer", "Région Alpine"]),
        ("This study was supported by TÜBİTAK.", ["TÜBİTAK"]),
        # The list goes on behind the person who got the grant.
        ("Supported by “Alpine Trust” to FN (2023I000), by “Harbour Society”, and by “Reed Fund”.",
         ["Alpine Trust", "Harbour Society", "Reed Fund"]),
        ("We thank the Alpine University for funding this research; the Harbour Academic Exchange "
         "Service (HAES) for funding this research.",
         ["Alpine University", "Harbour Academic Exchange Service (HAES)"]),
        ("Funded by the Ministry of Science of Alpina and Harbour City.",
         ["Ministry of Science of Alpina", "Harbour City"]),
        ("Supported by a grant from Campus France and Alpine-Harbour International (AHI).",
         ["Campus France", "Alpine-Harbour International (AHI)"]),
        ("Funded by the Alpine Hospital District; Harbour Research Financing, Decisions 301/2021, "
         "128/2022; Wellbeing Services County of Alpina 169/2023.",
         ["Alpine Hospital District", "Harbour Research Financing",
          "Wellbeing Services County of Alpina"]),
        ("The APC will be paid by the University of Alpine.", ["University of Alpine"]),
        ("This project is funded with NIH 5R01CA200000-04.", ["NIH"]),
    ],
)  # fmt: skip
def test_reads_every_funder_of_a_list(statement, names):
    assert [name for name, _ in parse_funding_statement(statement)] == names


@pytest.mark.parametrize(
    "statement",
    [
        # where the work was done, who did it, who got the money
        "Research at the Harbour Cancer Institute is supported by the Alpine Trust.",
        "Funded by the Alpine Trust. The research was carried out at the Harbour Institute.",
        "The survey was funded by the Alpine Trust and conducted by the Harbour Institute.",
        "Supported by the Alpine Trust through Grant R305A200000 to Harbour University.",
        "Supported by the Alpine Trust under a contract awarded to the Harbour Institute.",
        "Supported by the Alpine Trust. HW is an adjunct member of the Harbour Department.",
        "Supported by Alpine Trust, a subsidiary of Harbour Company.",
        # help without money
        "We thank the Harbour Core Facility for technical support. Supported by the Alpine Trust.",
        "Supported by the Alpine Trust. Microscopy support was provided by the Harbour Centre.",
        # projects, studies and people
        "The TRIDENT project is funded by the Alpine Trust.",
        "The TRIDENT study was supported by the Alpine Trust.",
        "Supported by the Alpine Trust, project “TRIDENT EAST” (AB1234567).",
        "Funded by the Alpine Trust (No. 101000000; TRIDENT EAST, 101000001).",
        "Supported by the Alpine Trust (AB1234567 to QXZ).",
        "QXZ, KRW, and PLM acknowledge the support of the Alpine Trust.",
        "The Alpine Trust provides core support for TRIDENT.",
        # money, countries, the kind of a grant
        "Supported by the Alpine Trust with a grant of USD 4,000 to buy a new GPU.",
        "Supported by Ramón Vidal fellowships from the Alpine Trust.",
        "A clinic might be able to fund a MSW. Supported by the Alpine Trust.",
        "The article processing charge (APF) was funded by the Alpine Trust.",
        # who was paid, who takes part, who decided
        "The Harbour Institute is funded by the Alpine Trust.",
        "The Harbour Facility received funding for the scanner from the Alpine Trust.",
        "The Harbour Centre (HBC) is a partnership between Harbour University and the Harbour "
        "Hospital and is funded by the Alpine Trust.",
        "Funded by the Alpine Trust under a resolution passed by the German Bundestag.",
        "Supported by funding from the Alpine Trust to the Harbour Hospital.",
        "Supported by the Alpine Trust, a donation to the Harbour Department at Reed University and "
        "the Harbour College.",
        # more projects
        "The Alpine Trust supported this work as part of the projects GRIPBOT (101000001) and "
        "HARBOURCELL (101000002).",
        "Supported by the Alpine Trust through the GRIPBOT project (AB1234567).",
        "This work (the GRIPBOT project) was funded by the Alpine Trust.",
        "Ada Reed received a GRIPBOT-MED grant from the Alpine Trust.",
        "Funded by the Alpine Trust under Germany’s Excellence Strategy (EXC 2000/1).",
        "Supported by the Alpine Trust, grants 1700000 (GRIP RII) and 1700001.",
        "Supported by the Alpine Trust, project “Research on Schools and Society under the Rules "
        "of the Harbour College” (AB1234567).",
        "Supported by the Alpine Trust, grant number 2025/10-2 BAP.",
        # where the one who got the money works
        "Ada Reed, Harbour University, Alpina, is supported by the Alpine Trust.",
        "Ada Reed (Harbour University) was funded by the Alpine Trust.",
        # an address, a list of abbreviations
        "Supported by the Alpine Trust, Harbour Province (AB1234567).",
        "Funded by the Alpine Trust. gHSI: Harbour Standards Institute.",
    ],
)
def test_other_names_beside_the_funder_are_no_funders(statement):
    assert [name for name, _ in parse_funding_statement(statement)] == ["Alpine Trust"]


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        # An agency that is paid by a government keeps its award ...
        (
            "Supported by the National Research Foundation of Alpina (NRF) grant funded by the "
            "Alpine government (MSIT) (No. RS-2023-00200000).",
            [
                ("National Research Foundation of Alpina (NRF)", ["RS-2023-00200000"]),
                ("Alpine government (MSIT)", []),
            ],
        ),
        # ... also when the bracket explains the government.
        (
            "Supported by a grant from the Alpine Health Institute, funded by the Alpine "
            "government (Ministry of Education and Ministry of Health; RS-2024-00400000).",
            [
                ("Alpine Health Institute", ["RS-2024-00400000"]),
                ("Alpine government", []),
                ("Ministry of Education", []),
                ("Ministry of Health", []),
            ],
        ),
        # So does an institute of the NIH.
        (
            "Supported by the National Institute on Aging at the National Institutes of Health "
            "[grant numbers R01 AG010000, P01 AG020000].",
            [
                ("National Institute on Aging", ["R01 AG010000", "P01 AG020000"]),
                ("National Institutes of Health", []),
            ],
        ),
        # "by" opens the next funder of a list, it doesn't say who gave the award before it.
        (
            "Supported by the Alpine Brain Institute (25-BR-05-01), by the Harbour Trust "
            "(HR22C1000).",
            [("Alpine Brain Institute", ["25-BR-05-01"]), ("Harbour Trust", ["HR22C1000"])],
        ),
        (
            "Supported by the Alpine Agency (CAPES) – Finance Code 001.",
            [("Alpine Agency (CAPES)", ["001"])],
        ),
        ("Supported by the Alpine Foundation (P17-0559:1).",
         [("Alpine Foundation", ["P17-0559:1"])]),
        # A ZIP code and a phone number are no awards.
        (
            "Supported by the Alpine Office (W81XWH-00-1-0000), 820 Harbour Street, Fort Alpine "
            "MD 21702-5014, phone +1 301 619 7700.",
            [("Alpine Office", ["W81XWH-00-1-0000"])],
        ),
        (
            "Supported by the U.S. Department of Health, Washington, D.C. 20201 (H84MC30000).",
            [("U.S. Department of Health", ["H84MC30000"])],
        ),
        # Neither is the kind of a fellowship, the number of a core facility, a part of a plan.
        (
            "Supported by the Alpine Council (ALPq) through a Research Productivity Fellowship "
            "(PQ-2; grant No. 300000/2022-0).",
            [("Alpine Council (ALPq)", ["300000/2022-0"])],
        ),
        (
            "Supported by the Harbour Biomarkers Core Institute (RRID: SCR_000001).",
            [("Harbour Biomarkers Core Institute", [])],
        ),
        (
            "Funded by the Alpine Trust under PNRR M4C2-I1.3 (PE_00000000).",
            [("Alpine Trust", []), ("PNRR", ["PE_00000000"])],
        ),
        # Numbers with brackets of their own, a line break, or the funder's name in front.
        (
            "Supported by the Alpine Council [37WS(0001)/2023-24/EMR-II/ASPIRE] and the Harbour "
            "Council (09/921(0002)/2019-EMR-I).",
            [
                ("Alpine Council", ["37WS(0001)/2023-24/EMR-II/ASPIRE"]),
                ("Harbour Council", ["09/921(0002)/2019-EMR-I"]),
            ],
        ),
        (
            "Supported by the Alpine Science Foundation (Qiankehe Jichu-ZK[2022]-Yiban-100) and "
            "the Harbour Science Foundation ([2024]TS 07).",
            [
                ("Alpine Science Foundation", ["Qiankehe Jichu-ZK[2022]-Yiban-100"]),
                ("Harbour Science Foundation", ["[2024]TS 07"]),
            ],
        ),
        (
            "Funded by the Harbour University (Contract No. 4000/ B3/DT.03.08/2025 and 3000/UN6. "
            "RKT/HK.07.00/2025).",
            [("Harbour University", ["4000/B3/DT.03.08/2025", "3000/UN6.RKT/HK.07.00/2025"])],
        ),
        (
            "Supported by the National Research Foundation of Alpina (NRF-2021R1A5A0000000 and "
            "RS-2026-20000000).",
            [
                (
                    "National Research Foundation of Alpina",
                    ["NRF-2021R1A5A0000000", "RS-2026-20000000"],
                )
            ],
        ),
        (
            "Supported by the Alpine Institute under Award Number 5R01DK100000-03 and by "
            "T32DK100000.",
            [("Alpine Institute", ["5R01DK100000-03", "T32DK100000"])],
        ),
        ("Supported by the State Key Laboratory of Harbour Forests (ZZYJ-12).",
         [("State Key Laboratory of Harbour Forests", ["ZZYJ-12"])]),
        (
            "Supported by the STI2030-Major Projects (Grant No. 2021ZD0200000) and the Alpine "
            "Talents Program (Grant No. TJWJ2025RC000).",
            [
                ("STI2030-Major Projects", ["2021ZD0200000"]),
                ("Alpine Talents Program", ["TJWJ2025RC000"]),
            ],
        ),
        # A programme gives its awards to the organisation it belongs to ...
        (
            "Supported by the Basic Research Program (RS-2023-00200000 and RS-2024-00400000) of the "
            "National Research Foundation of Alpina.",
            [
                ("Basic Research Program", []),
                (
                    "National Research Foundation of Alpina",
                    ["RS-2023-00200000", "RS-2024-00400000"],
                ),
            ],
        ),
        (
            "Supported by Harbour University and by the Technology Program (RS-2024-00400000, Heat "
            "Control) funded by the Alpine Ministry of Trade.",
            [("Harbour University", []), ("Alpine Ministry of Trade", ["RS-2024-00400000"])],
        ),
        # ... or to the agency that runs it, not to who pays the agency.
        (
            "Supported by the National Research Foundation of Alpina through the Basic Research "
            "Program (RS-2023-00200000) funded by the Ministry of Education.",
            [
                ("National Research Foundation of Alpina", ["RS-2023-00200000"]),
                ("Ministry of Education", []),
            ],
        ),
        # A grant that is registered with a DOI.
        (
            "Funded by the Alpine Science Fund (ASF) [10.55776/P10000] and the Harbour Foundation, "
            "https://doi.org/10.54499/UIDB/50000/2020.",
            [
                ("Alpine Science Fund (ASF)", ["10.55776/P10000"]),
                ("Harbour Foundation", ["10.54499/UIDB/50000/2020"]),
            ],
        ),
        # A line break in a number, a number that looks like two years.
        (
            "Funded by the Alpine Trust (200000/Z/22/ Z) and the Harbour Centre of Science (UMO "
            "2021/42/E/ HS6/00000) and the Forest Promotion Project (2015-12).",
            [
                ("Alpine Trust", ["200000/Z/22/Z"]),
                ("Harbour Centre of Science", ["UMO 2021/42/E/HS6/00000"]),
                ("Forest Promotion Project", ["2015-12"]),
            ],
        ),
        # Neither a year, nor the name of a project, nor the funder in Crossref's registry.
        ("Supported by Alpine University Research Grants in 2025.", [("Alpine University", [])]),
        (
            "Supported by the European Union (project GRIPMED-2I; 09-200/1-23) and by MICIU/AEI "
            "/10.13039/501100011033.",
            [("European Union", ["09-200/1-23"]), ("MICIU/AEI", [])],
        ),
        # The scheme behind the funder's name is not a second funder.
        (
            "Supported by TÜBİTAK 1001 Scientific Research Projects Funding Program, Project No. "
            "223S000.",
            [("TÜBİTAK", ["223S000"])],
        ),
        # Wiley's list.
        (
            "Harbour University, Alpina. Funding information: Alpine Trust, Grant/Award Numbers: "
            "AB12345, CD67890; Harbour Council",
            [("Alpine Trust", ["AB12345", "CD67890"]), ("Harbour Council", [])],
        ),
    ],
)  # fmt: skip
def test_an_award_goes_to_the_funder_it_belongs_to(statement, expected):
    assert parse_funding_statement(statement) == expected


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        # A label in front of a sentence, and the same words as its subject.
        ("Funding was provided by the Alpine Council.", [("Alpine Council", [])]),
        ("Financial support was received from the Harbour Trust.", [("Harbour Trust", [])]),
        ("Funding This study was supported by the Alpine Council.", [("Alpine Council", [])]),
        # What the funder did not do, in the same sentence.
        (
            "Funded by the Harbour Trust (grant 12345); the funder had no role in study design.",
            [("Harbour Trust", ["12345"])],
        ),
        (
            "Funded by the Alpine Council, and the sponsors had no involvement in the analysis.",
            [("Alpine Council", [])],
        ),
        # A framework programme of the EU, and the project in the EU's bracket.
        (
            "Funded by the European Research Council (ERC) under the European Union’s Horizon Europe "
            "programme (grant agreement no. 101000000).",
            [("European Research Council (ERC)", ["101000000"])],
        ),
        (
            "Funded by the European Union (ERC, GRIPBOT, 101000000). Views are those of the authors.",
            [("European Union (ERC)", ["101000000"])],
        ),
        # Who paid for a facility keeps the number; an agency paid by a ministry has it.
        (
            "We thank the Harbour Institute Core Facility, supported by the Alpine Council (222222).",
            [("Harbour Institute Core Facility", []), ("Alpine Council", ["222222"])],
        ),
        (
            "Supported by a Science Agency of Alpina grant funded by the Alpine government (No. 222222).",
            [("Science Agency of Alpina", ["222222"]), ("Alpine government", [])],
        ),
        # Names of one word.
        (
            "Funded by Vetenskapsrådet (2019-01234), Alpfonden and Krebshilfe (70112345).",
            [("Vetenskapsrådet", ["2019-01234"]), ("Alpfonden", []), ("Krebshilfe", ["70112345"])],
        ),
        (
            "Funded by Alpfonden and Vetenskapsrådet.",
            [("Alpfonden", []), ("Vetenskapsrådet", [])],
        ),
        # Agencies right in front of their numbers.
        (
            "Supported by NSF CAREER Award IIS-1800000, ONR N00014-19-1-0000, DARPA HR0011-20-C-0001.",
            [
                ("NSF", ["IIS-1800000"]),
                ("ONR", ["N00014-19-1-0000"]),
                ("DARPA", ["HR0011-20-C-0001"]),
            ],
        ),
        (
            "Supported by VA Merit Award I01 BX000000 and NIH R00 HL100000.",
            [("VA", ["I01 BX000000"]), ("NIH", ["R00 HL100000"])],
        ),
        # Registrations of trials, reviews and people.
        (
            "Supported by the Harbour Trust. Clinical trial number: NCT01000000. PROSPERO "
            "CRD42021000000. ORCID 0000-0002-1825-0097.",
            [("Harbour Trust", [])],
        ),
        (
            "Medical writing support was provided by Ada Reed, PhD, and funded by Alpine Pharma AG.",
            [("Alpine Pharma AG", [])],
        ),
        (
            "Supported by the Ministry of Science and Higher Education of the Russian Federation "
            "(075-15-2021-0000).",
            [
                (
                    "Ministry of Science and Higher Education of the Russian Federation",
                    ["075-15-2021-0000"],
                )
            ],
        ),
        (
            "Supported by Research to Prevent Blindness and the Alpine Diabetes Foundation and "
            "Diabetes UK.",
            [
                ("Research to Prevent Blindness", []),
                ("Alpine Diabetes Foundation", []),
                ("Diabetes UK", []),
            ],
        ),
        (
            "Étude financée par l’Agence nationale de la recherche (ANR-20-CE36-0001).",
            [("Agence nationale de la recherche", ["ANR-20-CE36-0001"])],
        ),
    ],
)  # fmt: skip
def test_what_a_reviewer_found(statement, expected):
    assert parse_funding_statement(statement) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "Supported, " + "also, " * 25 + "the Alpine Trust.",
        "Funded by the Alpine Ministry " + "Sport " * 22 + "of Tides and Harbour Trust.",
    ],
)
def test_a_word_that_stands_there_many_times(statement):
    started = time.perf_counter()
    parse_funding_statement(statement)
    assert time.perf_counter() - started < 5.0


@pytest.mark.parametrize(
    "piece",
    ["Alpine Trust, ", "Alpine’s ", "A", "(", "[2022] ", "AB12345, ", "Ada Reed was funded. ", "A/", "and the ",
     "Health, ", "\n"],
)  # fmt: skip
def test_the_time_grows_with_the_length_of_a_statement(piece):
    """A statement of 8,000 characters takes milliseconds, not minutes."""
    started = time.perf_counter()
    parse_funding_statement("Funded by the " + piece * (8_000 // len(piece)))
    assert time.perf_counter() - started < 5.0

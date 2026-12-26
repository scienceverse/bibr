"""Each author's roles as a standard run reads them from the contributions statement."""

from __future__ import annotations

import time

import pytest

from bibr.export.normalize import credit_roles
from bibr.extract.contribution_rules import find_statement, parse_contributions

_PEREZ, _LI, _DIAZ = ("Ana", "Pérez"), ("Ben M.", "Li"), ("Carla", "Díaz Mora")
_AUTHORS = [_PEREZ, _LI, _DIAZ]


def _read(statement: str, authors=_AUTHORS) -> dict[str, list[str]]:
    """The roles by family name, for the authors who got any."""
    return {authors[n][1]: roles for n, roles in parse_contributions(statement, authors).items()}


@pytest.mark.parametrize(
    "statement",
    [
        # The author before the roles.
        "AP: Conceptualization, Writing – original draft. BML: Software, Data curation.",
        "Ana Pérez: Conceptualization; writing – original draft. Ben M. Li: software; data curation.",
        "A.P. (conceptualization, writing – original draft), B.L. (software, data curation).",
        "Ana Pérez – conceptualization, writing – original draft; Ben Li – software and data curation",
        "Ana Pérez 0000-0002-1825-0097 Conceptualization (lead), Writing – original draft (lead) "
        "Ben M. Li 0000-0001-5109-3700 Software (lead), Data curation (equal)",
        # The role before the authors.
        "Conceptualization: A.P. Software: B.M.L. Data curation: B.M.L. Writing – original draft: A.P.",
        "Conceptualization, A.P.; software, B.L.; data curation, B.L.; writing—original draft, A.P. "
        "All authors have read and agreed to the published version of the manuscript.",
        "Conceptualization – Ana Pérez. Software – Ben Li. Data curation – Ben Li. "
        "Writing – original draft – Ana Pérez.",
    ],
)
def test_the_forms_of_a_list_say_the_same(statement):
    read = _read(statement)
    slugs = {who: [uri.split("/")[-2] for uri in credit_roles(r)] for who, r in read.items()}
    assert slugs == {
        "Pérez": ["conceptualization", "writing-original-draft"],
        "Li": ["data-curation", "software"],
    }


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            "AP and BL designed the study. CDM collected the data, and AP analysed them.",
            {
                "Pérez": ["designed the study", "analysed them"],
                "Li": ["designed the study"],
                "Díaz Mora": ["collected the data"],
            },
        ),
        # One sentence with several things done, and one thing done with two verbs.
        (
            "Pérez conceived and designed the study, wrote the first draft, and led the survey.",
            {
                "Pérez": [
                    "conceived and designed the study",
                    "wrote the first draft",
                    "led the survey",
                ]
            },
        ),
        # The passive, going on with another name and then with everybody.
        (
            "The analysis was performed by BL and supervised by AP. The first draft was written by "
            "BL and all authors commented on it. All authors read and approved the final manuscript.",
            {
                "Pérez": ["supervised", "commented on it"],
                "Li": [
                    "The analysis was performed",
                    "The first draft was written",
                    "commented on it",
                ],
                "Díaz Mora": ["commented on it"],
            },
        ),
        # The last name after "by" opens the next clause.
        (
            "The draft was written by A.P., B.L. and C.D. revised it.",
            {
                "Pérez": ["The draft was written"],
                "Li": ["The draft was written"],
                "Díaz Mora": ["revised it"],
            },
        ),
        # A name that is not the subject gets nothing.
        (
            "AP wrote the manuscript with input from BL.",
            {"Pérez": ["wrote the manuscript with input from BL"]},
        ),
        ("BL is the guarantor.", {"Li": ["is the guarantor"]}),
        # Somebody without a name among the subjects, and a clause of everybody behind a list.
        (
            "AP, BL, and a student assistant conducted the survey; all authors discussed the results.",
            {
                "Pérez": ["conducted the survey", "discussed the results"],
                "Li": ["conducted the survey", "discussed the results"],
                "Díaz Mora": ["discussed the results"],
            },
        ),
        (
            "Drafting of the paper: AP; all authors reviewed and approved the final manuscript.",
            {"Pérez": ["Drafting of the paper"]},
        ),
        (
            "The search was conducted by authors AP and BL. The work was done under the clinical "
            "supervision of C.D.",
            {
                "Pérez": ["The search was conducted"],
                "Li": ["The search was conducted"],
                "Díaz Mora": ["clinical supervision"],
            },
        ),
        # The same subject goes on; ethical approval is work, not an approval of the paper.
        (
            "AP wrote the draft. She also made the figures. BL designed the survey and obtained "
            "ethical approval.",
            {
                "Pérez": ["wrote the draft", "also made the figures"],
                "Li": ["designed the survey", "obtained ethical approval"],
            },
        ),
        # A comma is missing, and a clause of its own stands behind a semicolon.
        (
            "A.P., B.L. C.D. and the team wrote the paper.",
            {
                "Pérez": ["wrote the paper"],
                "Li": ["wrote the paper"],
                "Díaz Mora": ["wrote the paper"],
            },
        ),
        (
            "Software, A.P.; supervision, C.D.; A.P. and B.L. contributed equally to this work.",
            {"Pérez": ["Software"], "Díaz Mora": ["supervision"]},
        ),
        # What they agreed to is no work of theirs, and "related" opens no clause.
        (
            "BL performed the assays and related measurements and agreed to be accountable for the "
            "work, so that questions are investigated and resolved.",
            {"Li": ["performed the assays and related measurements"]},
        ),
        # By their place in the byline.
        (
            "Authors 1 and 3 designed the study. Author 2 collected the data.",
            {
                "Pérez": ["designed the study"],
                "Li": ["collected the data"],
                "Díaz Mora": ["designed the study"],
            },
        ),
    ],
)
def test_sentences(statement, expected):
    assert _read(statement) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "All authors read and approved the final manuscript.",
        "All authors have reviewed the final version and agree to be accountable for all of it.",
        "AP and BL contributed equally to this work.",
        "AP and BL share the first authorship.",
        # Says that everybody did something, not who did what.
        "All authors made a significant contribution to the work reported, whether that is in the "
        "conception, study design, execution, acquisition of data, or in all these areas.",
        "Final approval of manuscript: All authors",
        # A declaration of interests in the same section.
        "AP has received consulting fees from Example Ltd. BL is an employee of Example Ltd.",
        "Ana Pérez https://orcid.org/0000-0002-1825-0097 Funding This work was supported by a fund.",
        "",
    ],
)
def test_standing_by_the_paper_is_no_role(statement):
    assert _read(statement) == {}


def test_everybody_gets_what_all_authors_did():
    read = _read("Software: BL. Writing – review & editing: all authors.")
    assert read == {
        "Pérez": ["Writing – review & editing"],
        "Li": ["Software", "Writing – review & editing"],
        "Díaz Mora": ["Writing – review & editing"],
    }


@pytest.mark.parametrize(
    ("author", "printed"),
    [
        (("Min-Jun", "Park"), "M.-J.P."),
        (("Min-Jun", "Park"), "MJP"),
        (("Min-Jun", "Park"), "Minjun Park"),
        (("Minjun", "Park"), "Min-Jun Park"),
        (("José María", "García-Ruiz"), "JMG-R"),
        (("José María", "García-Ruiz"), "J. M. García-Ruiz"),
        (("Rita Luiza", "dos Santos Faria"), "RLdosSF"),
        (("Rita Luiza dos Santos", "Faria"), "RLSF"),
        (("Erin L. P.", "Moore"), "EPM"),
        (("Owen", "McKay"), "OMcK"),
        (("Pandi", "A"), "AP"),
        (("Yan", "Zhang"), "YanZ (4th author)"),
        (("JM", "Smith"), "J.M.S."),
        (("Owen", "O’Brien"), "O.O.B."),
        (("Owen", "OBrien"), "OOB"),
        (("Asad", "Ullah"), "Asadullah"),
        (("Anne", "van Dalen - Lee"), "AvD"),
        (("Edson", "Amaro Jr."), "Edson Amaro Jr."),
        (("Edson", "Amaro Jr."), "EA"),
        (("Mara Patricia Traina", "Cruz-Mendes"), "M.P.T.C.M."),
        (("Mark Enrik", "Geiss"), "EG"),
        (("Mark Enrik", "Geiss"), "Enrik Geiss"),
        # A middle initial that the byline leaves out.
        (("Michael", "Firth"), "MJF"),
        (("Ana", "Pérez"), "PÉREZ"),
        (("Ana", "Pérez"), "Perez Ana"),
    ],
)
def test_the_ways_a_name_is_printed(author, printed):
    read = parse_contributions(f"{printed}: Software. XQ: Validation.", [author, ("Ole", "Bo")])
    assert read == {0: ["Software"]}


@pytest.mark.parametrize("printed", ["Mohammed Reyes", "Mohamed Reyess", "Mohamed B. Reyess"])
def test_a_misprint_in_a_full_name(printed):
    authors = [("Mohamed", "Reyes"), ("Mona", "Reyes"), ("Ole", "Bo")]
    read = parse_contributions(f"Software: {printed}, Ole Bo. Validation: Ole Bo.", authors)
    assert read == {0: ["Software"], 2: ["Software", "Validation"]}


def test_initials_that_fit_two_authors_when_one_goes_by_others():
    authors = [("Jan", "Frei-Stamm"), ("Jo", "Stein"), ("Ole", "Bo")]
    read = parse_contributions(
        "J.F-S. and O.B. ran the survey. J.S. analysed the data. J.F-S. wrote the paper.", authors
    )
    assert read == {
        0: ["ran the survey", "wrote the paper"],
        1: ["analysed the data"],
        2: ["ran the survey"],
    }
    # Her full name elsewhere tells nothing: "J.S." can be Jo Stein again.
    authors = [("Jan", "Stamm"), ("Jo", "Stein")]
    read = parse_contributions("Jo Stein is the guarantor. J.S. analysed the data.", authors)
    assert read == {1: ["is the guarantor"]}


def test_a_list_that_prints_the_same_initials_twice_names_both():
    authors = [("Yan", "Zhou"), ("Ole", "Bo"), ("Yu", "Zheng")]
    read = parse_contributions("Software: YZ. Validation: YZ, OB, YZ.", authors)
    assert read == {0: ["Validation"], 1: ["Validation"], 2: ["Validation"]}


def test_another_name_is_no_misprint():
    authors = [("Maria", "Lopez"), ("Li", "Zhang")]
    assert parse_contributions("Software: Mario Lopez, Li Zhong.", authors) == {}


def test_a_chinese_given_name_with_an_initial_for_each_syllable():
    authors = [("Zijing", "Liu"), ("Jiande", "Lin"), ("Ole", "Bo")]
    read = parse_contributions("Software: Z.J.L. and J.D.L. Validation: O.B.", authors)
    assert read == {0: ["Software"], 1: ["Software"], 2: ["Validation"]}


def test_two_authors_with_the_same_initials_and_a_middle_one():
    # SM fits both, and SCM both: they are told by their place, as everybody has an entry.
    authors = [("Sachin", "Mund"), ("Ole", "Bo"), ("Sushma", "Madd")]
    read = parse_contributions(
        "SM (Validation: Lead; Software: Lead) OB (Supervision: Lead) SCM (Software: Equal)",
        authors,
    )
    assert read == {
        0: ["Validation: Lead", "Software: Lead"],
        1: ["Supervision: Lead"],
        2: ["Software: Equal"],
    }


@pytest.mark.parametrize("printed", ["J.L.", "JLK", "A-JL", "Jo", "Jan Lund"])
def test_initials_and_names_of_somebody_else(printed):
    authors = [("Jin", "Lee"), ("Jan", "Lee"), ("Ole", "Bo")]
    assert parse_contributions(f"{printed}: Software. OB: Validation.", authors) == {
        2: ["Validation"]
    }


def test_shared_initials_follow_the_byline_when_everybody_has_an_entry():
    authors = [("Jin", "Lee"), ("Ole", "Bo"), ("Jan", "Lund")]
    statement = "JL: Software. OB: Validation. JL: Supervision."
    assert parse_contributions(statement, authors) == {
        0: ["Software"],
        1: ["Validation"],
        2: ["Supervision"],
    }
    # Not when somebody is left out: the first JL can then be either.
    assert parse_contributions("JL: Software. JL: Supervision.", authors) == {}


def test_somebody_the_byline_does_not_have_takes_no_place():
    read = _read("Software: EPM, Dan Okafor and BL. Validation: EPM. AP: ignored")
    assert read["Li"] == ["Software"]
    read = _read("AP: Supervision; Dan Okafor: Software; BL: Validation")
    assert read == {"Pérez": ["Supervision"], "Li": ["Validation"]}


def test_roles_and_names_with_no_mark_between_them():
    read = _read(
        "Concept idea AP; field work AP, BL; data analysis AP, supervision CDM; writing of the "
        "manuscript all authors."
    )
    assert read == {
        "Pérez": ["Concept idea", "field work", "data analysis", "writing of the manuscript"],
        "Li": ["field work", "writing of the manuscript"],
        "Díaz Mora": ["supervision", "writing of the manuscript"],
    }


def test_a_list_of_names_that_ends_with_a_stranger():
    assert _read("AP: Software; AP, BL, EYN: figures; CDM: Validation") == {
        "Pérez": ["Software", "figures"],
        "Li": ["figures"],
        "Díaz Mora": ["Validation"],
    }


def test_the_names_in_brackets_behind_the_role():
    read = _read(
        "Author contributions included study design (AP, BL), data collection (BL, CDM) and "
        "approval of the final version (AP, BL, CDM)."
    )
    assert read == {
        "Pérez": ["study design"],
        "Li": ["study design", "data collection"],
        "Díaz Mora": ["data collection"],
    }


def test_labels_with_more_than_a_role_stay_whole():
    read = _read(
        "Author contributions The authors confirm contribution to the paper as follows: study "
        "conception and design: A. Pérez, B. Li; analysis and interpretation of results: B. Li."
    )
    assert read == {
        "Pérez": ["study conception and design"],
        "Li": ["study conception and design", "analysis and interpretation of results"],
    }


def test_the_only_author():
    read = parse_contributions(
        "The author confirms sole responsibility for the following: study design, data analysis, "
        "and manuscript preparation.",
        [("Ana", "Pérez")],
    )
    assert read == {0: ["study design", "data analysis", "manuscript preparation"]}
    assert parse_contributions("The author wrote the paper.", _AUTHORS) == {}


def test_the_statement_behind_its_label_in_another_section():
    rows = [
        ("We thank the participants.", 9),
        ("Author contributions: Conceptualization: A.P.", 9),
        ("Funding acquisition: B.L.", 9),
        ("Competing interests: The authors declare none.", 9),
        ("Data curation: C.D.", 9),
    ]
    assert find_statement(rows) == (
        "Author contributions: Conceptualization: A.P. Funding acquisition: B.L."
    )
    # It ends with its section.
    rows = [("Contributors AP and BL designed the study.", 4), ("AP wrote it.", 5)]
    assert find_statement(rows) == rows[0][0]
    assert find_statement([("The contributors were paid.", 1), ("", 1)]) == ""


@pytest.mark.parametrize(
    "statement",
    [
        "A" * 40_000 + "!",
        "A." * 20_000 + "x",
        "Software: " + "EPM, " * 8_000 + "x A.P.",
        "AP " + "wrote the text and " * 2_000,
        "writing - " * 4_000,
        "Ana Pérez designed and wrote " * 1_400,
        "(" * 40_000,
    ],
)
def test_a_long_statement_does_not_stall(statement):
    started = time.perf_counter()
    parse_contributions(statement, _AUTHORS)
    find_statement([(statement, 1)])
    credit_roles([statement])
    assert time.perf_counter() - started < 5

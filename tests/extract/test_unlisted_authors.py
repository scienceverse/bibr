"""The check of the author list against the byline: the layouts are those of published papers."""

import pytest

from bibr.extract.core_metadata import BylineGroup, assess_author_grounding
from bibr.paper import PaperAuthor

ANA, BO, CARL = ("Ana Maria", "Ruiz"), ("Bo", "Lee"), ("Carl", "de Souza")
EVERYONE = [ANA, BO, CARL]


def _issues(rows, names, *, unbounded=(), paper_text="", title="", affiliation="", group=None):
    authors = [
        PaperAuthor(author_id=index, given=given, family=family, affiliation=affiliation)
        for index, (given, family) in enumerate(names, 1)
    ]
    if group:
        authors.append(
            PaperAuthor(author_id=9, given="", family=group, affiliation="", role=["organization"])
        )
    raw_texts = (*rows, *unbounded)
    byline = BylineGroup(
        candidate_ids=tuple(f"c{index}" for index in range(len(raw_texts))),
        text_ids=(),
        raw_texts=raw_texts,
        missing_inference_raw_texts=tuple(rows),
        title_candidate_ids=(),
        title_candidate_indices=(),
        title_bounded_raw_texts=(None,) * len(raw_texts),
        unbounded_raw_texts=tuple(unbounded),
    )
    issues = assess_author_grounding(authors, byline, paper_text, title)
    return {issue.code.removeprefix("VAL_AUTHOR_"): issue.message for issue in issues}


@pytest.mark.parametrize(
    "rows",
    [
        ["Ana Maria Ruiz1 | Bo Lee2,3 | Carl de Souza1"],
        ["Ana Maria Ruiza, Bo Leeb,c and Carl de Souzaa"],
        ["ANA MARIA RUIZ, BO LEE, CARL DE SOUZA"],
        ["Ana Maria Ruiz, MD, PhD; Bo Lee, MSc, RN; Carl de Souza, MBChB"],
        ["Ana Maria Ruiz1", "Bo Lee2", "Carl de Souza1"],
        ["Ana Maria Ruiz · Bo Lee · Carl de Souza Received: 27 April 2026 / Accepted: 2 May 2026"],
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza Department of Physics, New Town University"],
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza To cite: Ruiz AM, Lee B, et al. Lakes In Winter."],
        ["Ana Maria Ruiz1–3, Bo Lee2, Carl de Souza1–3,5"],
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza* Objective We asked how lakes freeze."],
        # The heading of a box, keywords, a register, and running text that names an author.
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza", "Clinical Relevance", "Key Findings"],
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza", "Winter Lakes, Ice Cover, Data Papers"],
        ["Ana Maria Ruiz, Bo Lee, Carl de Souza", "Winter Lakes Register DRKS00015054"],
        [
            "Ana Maria Ruiz, Bo Lee, Carl de Souza",
            "LTP Long Term Potentiation NMDA Aspartate Receptor EEG Encephalography, by Bo Lee",
        ],
    ],
)
def test_a_complete_list_raises_nothing(rows):
    assert _issues(rows, EVERYONE) == {}


@pytest.mark.parametrize(
    ("row", "listed", "message"),
    [
        ("Ana Maria Ruiz1, Bo Lee2, Carl de Souza1", [BO, CARL], "Ana Maria Ruiz"),
        ("Ana Maria Ruiz1, Bo Lee2, Carl de Souza1", [ANA, CARL], "Bo Lee"),
        ("ANA MARIA RUIZ, BO LEE, CARL DE SOUZA", [ANA, CARL], "BO LEE"),
        ("Ana Maria Ruiz, José F. Peña, PhD, Bo Lee", [ANA, BO], "José F. Peña"),
        # Another first name in brackets or quotes.
        ("Hang (Heather) Do1, Ana Maria Ruiz1, Bo Lee2", [ANA, BO], "Hang (Heather) Do"),
        ("Ana Maria Ruiz, William “Bill” Orr, Bo Lee", [ANA, BO], "William “Bill” Orr"),
        (
            "Ana Maria Ruiz, Bo Lee, Carl de Souza",
            [ANA, ("Carla", "de Souza")],
            "Bo Lee; Carl de Souza",
        ),
    ],
)
def test_a_missing_author_is_named(row, listed, message):
    issues = _issues([row], listed)
    assert issues["MISSING"] == f"The byline prints names that the list of authors lacks: {message}"


@pytest.mark.parametrize("given", ["Ana Maria", "Ana Maria (Annie)"])
def test_a_listed_author_with_a_nickname_is_not_missing(given):
    row = "Ana Maria (Annie) Ruiz1, Bo Lee2, Carl de Souza1"
    assert "MISSING" not in _issues([row], [(given, "Ruiz"), BO, CARL])


@pytest.mark.parametrize(
    "rows",
    [
        ["Ana Maria Ruiz1, Bo Lee2 and Carl de Souza1"],
        ["Ana Maria Ruiz1 Bo Lee1,2 Carl de Souza1–3"],
        # A row without an author of the list: only a byline prints a number behind a name.
        ["Ana Maria Ruiz1", "Bo Lee2, Carl de Souza¹"],
    ],
)
def test_a_list_that_was_cut_short_is_called_so(rows):
    issues = _issues(rows, [ANA])
    assert list(issues) == ["MISSING"]
    assert "lacks: Bo Lee; Carl de Souza; this may be a strict prefix" in issues["MISSING"]


def test_a_row_shared_with_affiliations_is_read_for_names_with_a_number():
    row = (
        "Ana Maria Ruiz ,1 Bo Lee,2 Carl de Souza ,1,2 1Lake Centre, New Zealand2Ice Hall, Old Town"
    )
    assert "lacks: Bo Lee; Carl de Souza;" in _issues([], [ANA], unbounded=[row])["MISSING"]
    assert _issues([], EVERYONE, unbounded=[row]) == {}


def test_the_address_of_a_listed_author_holds_no_missing_name():
    row = "Ana Maria Ruiz1, Bo Lee1 and Carl de Souza1 1 Mary Jane Smith Centre, New Town"
    assert "Mary Jane Smith" in _issues([row], EVERYONE)["MISSING"]
    assert _issues([row], EVERYONE, affiliation="Mary Jane Smith Centre, New Town") == {}


def test_a_name_in_the_title_is_no_authors():
    """The only row with an author can be the line that says how to cite the paper."""
    row = "Ruiz, Ana Maria. Letters Of Mary Smith: Lakes And Winter. Limnology 4: 1-20."
    title = "Letters of Mary Smith: Lakes and Winter"
    assert "MISSING" in _issues([row], [ANA])
    assert _issues([row], [ANA], title=title) == {}


def test_an_author_the_byline_lacks_is_named():
    issues = _issues(["Ana Maria Ruiz, Bo Lee"], EVERYONE)
    assert issues == {
        "UNGROUNDED": "The byline does not print these authors at their place in the list: "
        "Carl de Souza"
    }


@pytest.mark.parametrize("rows", [[], ["Supplementary Material"], ["Ana Maria Ruiz"]])
def test_names_printed_elsewhere_are_no_invention(rows):
    """On another row of the first page, or at the end of a letter."""
    paper = "Lakes in winter\nTo the editor: lakes freeze.\nAna Maria Ruiz\nBo Lee\nCarl de Souza"
    assert _issues(rows, EVERYONE, paper_text=paper) == {}
    assert _issues(rows, EVERYONE, paper_text="Lakes in winter") != {}


def test_an_editor_above_the_byline_is_no_author():
    """The row of the editor also names an author, as the one to write to."""
    box = "EDITED BY Mary Smith, New Town *CORRESPONDENCE Bo Lee RECEIVED 5 November 2026"
    byline = "Ana Maria Ruiz1, Bo Lee2* and Carl de Souza1"
    assert _issues([box, byline], EVERYONE) == {}
    assert "lacks: Ana Maria Ruiz" in _issues([box, byline], [BO, CARL])["MISSING"]


def test_the_last_letter_of_a_name_is_no_affiliation_key():
    """In "Balboa,b" it looks like the first of two keys."""
    row = "Ana Maria Ruiz,a Gloria Balboa,b Bo Lee,b"
    assert _issues([row], [ANA, ("Gloria", "Balboa"), BO], paper_text=row) == {}


def test_a_person_with_one_name_is_an_entry_of_the_byline():
    row = "Ana Maria Ruiz1 | Fardous2 | Bo Lee1"
    assert _issues([row], [ANA, ("", "Fardous"), BO]) == {}
    assert list(_issues([row], [ANA, ("", "Fardous"), ("", "Lee")])) == ["UNGROUNDED", "MISSING"]


def test_a_group_named_after_the_people_is_printed():
    row = "Ana Maria Ruiz and Bo Lee on behalf of the Winter Lakes Working Group"
    assert _issues([row], [ANA, BO], group="Winter Lakes Working Group") == {}
    assert list(_issues([row], [ANA, BO], group="Summer Lakes Working Group")) == [
        "UNGROUNDED",
        "MISSING",
    ]

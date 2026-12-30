"""Splitting printed author and editor lists (bibr.export.names)."""

from __future__ import annotations

import pytest

from bibr.export.names import PrintedName, is_repeated_author_rule, split_printed_names


def _split(text: str, **kwargs) -> tuple[list[dict[str, str]], bool]:
    names, et_al = split_printed_names(text, **kwargs)
    return [n.as_dict() for n in names], et_al


def P(family: str, given: str | None = None, suffix: str | None = None) -> dict[str, str]:
    return PrintedName(family=family, given=given, suffix=suffix).as_dict()


def L(literal: str) -> dict[str, str]:
    return {"literal": literal}


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # APA / Harvard: Family, Initials
        (
            "Carney, D. R., Cuddy, A. J. C., & Yap, A. J.",
            [P("Carney", "D. R."), P("Cuddy", "A. J. C."), P("Yap", "A. J.")],
        ),
        ("Smith, J. A. and Doe, B.", [P("Smith", "J. A."), P("Doe", "B.")]),
        (
            "Dehaene, S., Changeux, J.-P., & Sergent, C.",
            [P("Dehaene", "S."), P("Changeux", "J.-P."), P("Sergent", "C.")],
        ),
        ("García-López, J., & O'Brien, M.", [P("García-López", "J."), P("O'Brien", "M.")]),
        # particles stay with the family name
        (
            "Smith, J. A., Doe, B., & van der Berg, C.",
            [P("Smith", "J. A."), P("Doe", "B."), P("van der Berg", "C.")],
        ),
        ("de Groot, A. D.", [P("de Groot", "A. D.")]),
        ("Berg, C. van der", [P("van der Berg", "C.")]),
        ("Ortega y Gasset, J.", [P("Ortega y Gasset", "J.")]),
        # suffixes
        ("Smith, J. A., Jr., & Doe, B.", [P("Smith", "J. A.", "Jr."), P("Doe", "B.")]),
        ("King, M. L., Jr.; Doe, A.", [P("King", "M. L.", "Jr."), P("Doe", "A.")]),
        # written-out given names, Chicago's given-first co-authors
        ("Smith, John, and Jane Doe", [P("Smith", "John"), P("Doe", "Jane")]),
        ("Smith, John A., Doe, Jane", [P("Smith", "John A."), P("Doe", "Jane")]),
        # Vancouver
        (
            "Smith JA, Doe B, van der Berg C",
            [P("Smith", "JA"), P("Doe", "B"), P("van der Berg", "C")],
        ),
        ("Kahneman D., Tversky A.", [P("Kahneman", "D."), P("Tversky", "A.")]),
        # given name first
        ("J. A. Smith and B. Doe", [P("Smith", "J. A."), P("Doe", "B.")]),
        (
            "J. A. Smith, B. Doe, and C. van der Berg",
            [P("Smith", "J. A."), P("Doe", "B."), P("van der Berg", "C.")],
        ),
        # one name per ;-separated part
        ("Smith, J.; Doe, A.", [P("Smith", "J."), P("Doe", "A.")]),
        ("Smith J; Doe A", [P("Smith", "J"), P("Doe", "A")]),
        ("Smith, J.; , ; Doe, A.", [P("Smith", "J."), P("Doe", "A.")]),
        ("Smith JT, A.; Doe, B.", [P("Smith", "JT A."), P("Doe", "B.")]),
        ("Doe X, Roe L; Boat Study Group", [P("Doe", "X"), P("Roe", "L"), L("Boat Study Group")]),
        # APA 7's ellipsis before the last author
        ("Smith, J., Doe, A., . . . Zed, Z.", [P("Smith", "J."), P("Doe", "A."), P("Zed", "Z.")]),
        # a family name alone
        ("Plato", [P("Plato")]),
    ],
)
def test_person_names(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # A given name never follows "and": these are two people, not one
        # inverted name with family "John Smith".
        ("John Smith and Jane Doe", [P("Smith", "John"), P("Doe", "Jane")]),
        (
            "Sepp Hochreiter and Jürgen Schmidhuber",
            [P("Hochreiter", "Sepp"), P("Schmidhuber", "Jürgen")],
        ),
        (
            "Chelsea Finn, Pieter Abbeel, and Sergey Levine",
            [P("Finn", "Chelsea"), P("Abbeel", "Pieter"), P("Levine", "Sergey")],
        ),
        # Two full names in a row are two people, with or without an "and".
        ("John Smith, Jane Doe", [P("Smith", "John"), P("Doe", "Jane")]),
        ("Jane Doe, John A. Smith", [P("Doe", "Jane"), P("Smith", "John A.")]),
        (
            "Anita Williams Woolley, Christopher F Chabris, Alex Pentland",
            [P("Woolley", "Anita Williams"), P("Chabris", "Christopher F"), P("Pentland", "Alex")],
        ),
        # A two-word family name with a one-word given name is still inverted.
        ("García Márquez, Gabriel", [P("García Márquez", "Gabriel")]),
        (
            "Smith, John, García Márquez, Gabriel",
            [P("Smith", "John"), P("García Márquez", "Gabriel")],
        ),
        # Chicago: after the first author, everyone is given name first.
        (
            "Hochreiter, Sepp, and Jürgen Schmidhuber",
            [P("Hochreiter", "Sepp"), P("Schmidhuber", "Jürgen")],
        ),
        (
            "Fieldhouse, Edward, Jane Green, Geoffrey Evans, and Chris Prosser",
            [
                P("Fieldhouse", "Edward"),
                P("Green", "Jane"),
                P("Evans", "Geoffrey"),
                P("Prosser", "Chris"),
            ],
        ),
        (
            "Abbott, William, Thomas E. Brownlee, Tom Clifford, Richard Page",
            [
                P("Abbott", "William"),
                P("Brownlee", "Thomas E."),
                P("Clifford", "Tom"),
                P("Page", "Richard"),
            ],
        ),
        # a particle inside a given-name-first family name
        (
            "Lucas Souza, Gabriel de Oliveira Ramos, and Celia Ralha",
            [P("Souza", "Lucas"), P("de Oliveira Ramos", "Gabriel"), P("Ralha", "Celia")],
        ),
    ],
)
def test_full_names_are_never_merged_into_one_person(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # Vancouver initials that spell a suffix
        ("Smith JR", [P("Smith", "JR")]),
        ("Smith JR, Doe AB", [P("Smith", "JR"), P("Doe", "AB")]),
        ("Wild SR, Jones KC", [P("Wild", "SR"), P("Jones", "KC")]),
        ("Lee SR, Kim II", [P("Lee", "SR"), P("Kim", "II")]),
        # ... and real suffixes, in their own segment or around the initials
        ("King, M. L., Jr.", [P("King", "M. L.", "Jr.")]),
        ("Smith, J. A., III, & Doe, B.", [P("Smith", "J. A.", "III"), P("Doe", "B.")]),
        ("Thorpe RJ Jr, Doe A", [P("Thorpe", "RJ", "Jr"), P("Doe", "A")]),
        # initials that spell the Dutch or the French "and"
        ("Doe A and Roe EN Jr", [P("Doe", "A"), P("Roe", "EN", "Jr")]),
        ("Gates WH III, Doe A", [P("Gates", "WH", "III"), P("Doe", "A")]),
        ("Reynolds III CF, Doe A", [P("Reynolds", "CF", "III"), P("Doe", "A")]),
        ("Simone CB 2nd, Neal JW", [P("Simone", "CB", "2nd"), P("Neal", "JW")]),
        # a suffix printed after the family name of an inverted name
        ("Mroczek, D. K., & Spiro III, A.", [P("Mroczek", "D. K."), P("Spiro", "A.", "III")]),
        ("Sheffi, Y., & Rice Jr., J. B.", [P("Sheffi", "Y."), P("Rice", "J. B.", "Jr.")]),
        # given name first
        ("Martin Luther King Jr.", [P("King", "Martin Luther", "Jr.")]),
        ("Doe, Jane, and John Roe, Jr.", [P("Doe", "Jane"), P("Roe", "John", "Jr.")]),
        (
            "Doe, Jane, John Roe, Jr., Ann Lee",
            [P("Doe", "Jane"), P("Roe", "John", "Jr."), P("Lee", "Ann")],
        ),
        # one printed with the initials of the next author is a name of its own
        ("Doe, R. M., Jr, F. J., Roe, M.", [P("Doe", "R. M."), P("Jr", "F. J."), P("Roe", "M.")]),
    ],
)
def test_suffixes_and_initials_that_look_like_them(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # The list's last period went with the reference's own.
        ("Smith, M.R", [P("Smith", "M.R")]),
        ("Buss, K.A., Kiel, E.J", [P("Buss", "K.A."), P("Kiel", "E.J")]),
        ("Cohen, W.M.; Levinthal, D.A", [P("Cohen", "W.M."), P("Levinthal", "D.A")]),
        ("Smith, J.A., & Doe, B.C", [P("Smith", "J.A."), P("Doe", "B.C")]),
        ("Kobzev E.A, Jaja I.F", [P("Kobzev", "E.A"), P("Jaja", "I.F")]),
        # hyphenated initials, the second letter often lowercase
        ("Sartre, J.-P", [P("Sartre", "J.-P")]),
        ("Kanai, R., & Tseng, C.-h", [P("Kanai", "R."), P("Tseng", "C.-h")]),
        ("Meng L-f, Toh W-c", [P("Meng", "L-f"), P("Toh", "W-c")]),
        ("L.-d. Zhang and Y.-t. Wu", [P("Zhang", "L.-d."), P("Wu", "Y.-t.")]),
        # a typographic hyphen (U+2010) inside a name
        ("K. Shearer and J. Magill\u2010Evans", [P("Shearer", "K."), P("Magill\u2010Evans", "J.")]),
        # a meta-analysis asterisk before the list
        ("*Smith, J., & Doe, A.", [P("Smith", "J."), P("Doe", "A.")]),
    ],
)
def test_initials_without_their_last_period(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("World Health Organization", [L("World Health Organization")]),
        ("Open Science Collaboration", [L("Open Science Collaboration")]),
        ("American Psychiatric Association", [L("American Psychiatric Association")]),
        (
            "Department of Health and Human Services",
            [L("Department of Health and Human Services")],
        ),
        (
            "Smith, J., & World Health Organization",
            [P("Smith", "J."), L("World Health Organization")],
        ),
        # commas and "and" inside the name
        (
            "National Academies of Sciences, Engineering, and Medicine",
            [L("National Academies of Sciences, Engineering, and Medicine")],
        ),
        (
            "Smith, J., & Ministry of Health, Labour and Welfare",
            [P("Smith", "J."), L("Ministry of Health, Labour and Welfare")],
        ),
        ("University of California, Berkeley", [L("University of California, Berkeley")]),
        ("MathWorks, Inc.", [L("MathWorks, Inc.")]),
        ("Diagnostik- und Testkuratorium", [L("Diagnostik- und Testkuratorium")]),
        # an organization whose words were taken for initials
        ("Team, R. C.", [L("Team, R. C.")]),
        ("Core Team, R.", [L("Core Team, R.")]),
        (
            "Doe, J., & Lake Health Monitoring, I.",
            [P("Doe", "J."), L("Lake Health Monitoring, I.")],
        ),
        ("(WHO) WHO", [L("(WHO) WHO")]),
        ("Doe A, Roe B, Group TP", [P("Doe", "A"), P("Roe", "B"), L("Group TP")]),
        # one or two words before what makes it an organization, or after it
        ("Lakeside Research", [L("Lakeside Research")]),
        ("River Studies International", [L("River Studies International")]),
        ("Lakeside Tools Limited", [L("Lakeside Tools Limited")]),
        ("Brasil, Ministério da Pesca", [P("Brasil"), L("Ministério da Pesca")]),
        (
            "Doe, J., Roe, A., COMMITTEE ON LAKES",
            [P("Doe", "J."), P("Roe", "A."), L("COMMITTEE ON LAKES")],
        ),
        # ... but these are family names, too
        (
            "Service, F. J., Press, O., & Bank, S.",
            [P("Service", "F. J."), P("Press", "O."), P("Bank", "S.")],
        ),
        ("Bureau R, Force G, Board R", [P("Bureau", "R"), P("Force", "G"), P("Board", "R")]),
        ("Center MM, Jemal A, Ward E", [P("Center", "MM"), P("Jemal", "A"), P("Ward", "E")]),
        (
            "Smith, J., & World Health Center",
            [P("Smith", "J."), L("World Health Center")],
        ),
        ("Lake Center, River Center for Boats", [L("Lake Center"), L("River Center for Boats")]),
        ("Jane Press, Ann Doe", [P("Press", "Jane"), P("Doe", "Ann")]),
        ("World Bank, Ann Doe", [L("World Bank"), P("Doe", "Ann")]),
    ],
)
def test_organizations_are_one_literal_name(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Smith, J., Doe, A., et al.", [P("Smith", "J."), P("Doe", "A.")]),
        ("Smith et al.", [P("Smith")]),
        ("Smith JA, Doe B, et al", [P("Smith", "JA"), P("Doe", "B")]),
        ("Smith, J., and others", [P("Smith", "J.")]),
        ("Smith, J., Doe, A.others", [P("Smith", "J."), P("Doe", "A.")]),
    ],
)
def test_et_al_is_cut_off_and_reported(printed, expected):
    assert _split(printed) == (expected, True)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # A particle printed with a capital belongs to the family name, too.
        (
            "J. St. Doe, K. Del Roe, and C. Van der Poe",
            [P("St. Doe", "J."), P("Del Roe", "K."), P("Van der Poe", "C.")],
        ),
        (
            "A. Dal Doe, B. Dalla Roe, C. Abu Poe, D. St Loe",
            [P("Dal Doe", "A."), P("Dalla Roe", "B."), P("Abu Poe", "C."), P("St Loe", "D.")],
        ),
        (
            "A. San Doe, B. Santa Roe, C. Saint Poe",
            [P("San Doe", "A."), P("Santa Roe", "B."), P("Saint Poe", "C.")],
        ),
        ("Jane Van Doe and Robert Ben Roe", [P("Van Doe", "Jane"), P("Ben Roe", "Robert")]),
        ("C. K. W. De Roe", [P("De Roe", "C. K. W.")]),
        ("Jane Bin Doe, A. Bin Roe", [P("Bin Doe", "Jane"), P("Bin Roe", "A.")]),
        ("Rafeah Binti Wahi, Ahmad Bin Ali", [P("Binti Wahi", "Rafeah"), P("Bin Ali", "Ahmad")]),
        (
            "te Braak, P., van Tienoven, T. P.",
            [P("te Braak", "P."), P("van Tienoven", "T. P.")],
        ),
        ("VAN SMITH, J., & DOE, A.", [P("VAN SMITH", "J."), P("DOE", "A.")]),
        # a particle inside the family name
        ("J. M. Roe da Poe, A. Doe", [P("Roe da Poe", "J. M."), P("Doe", "A.")]),
        ("de Roe E Doe, R., & Poe, A.", [P("de Roe E Doe", "R."), P("Poe", "A.")]),
        # after the initials, and between them
        ("Doe, H. L. J. van der", [P("van der Doe", "H. L. J.")]),
        ("Doe RF do, Roe A, Poe B", [P("do Doe", "RF"), P("Roe", "A"), P("Poe", "B")]),
        ("Doe E de P, Roe A, Poe B", [P("Doe", "E de P"), P("Roe", "A"), P("Poe", "B")]),
        ("Doe, M. aan het, & Roe, A.", [P("aan het Doe", "M."), P("Roe", "A.")]),
        # Dutch "'t" with every kind of apostrophe
        ("van't Doe, A., & Roe, B.", [P("van't Doe", "A."), P("Roe", "B.")]),
        ("van ’t Doe A, Roe B", [P("van ’t Doe", "A"), P("Roe", "B")]),
        ("van ‘t Doe A, Roe B", [P("van ‘t Doe", "A"), P("Roe", "B")]),
        ("Poela i Doe, L., & Roe, B.", [P("Poela i Doe", "L."), P("Roe", "B.")]),
        # one that has lost its blank
        ("Z. Roe and B. deDoe", [P("Roe", "Z."), P("deDoe", "B.")]),
        # in capitals
        ("VON DOE T, ROE D", [P("VON DOE", "T"), P("ROE", "D")]),
        ("LO W C, ROE D", [P("LO", "W C"), P("ROE", "D")]),
        ("FINCH J. C. DE MOOR, F.", [P("FINCH", "J. C."), P("DE MOOR", "F.")]),
        # the first part of the name without its apostrophe, or in capitals
        ("O Doe, E., Ó Roe, C., & Poe, A.", [P("O Doe", "E."), P("Ó Roe", "C."), P("Poe", "A.")]),
        ("Roe M, D Orange P, EL Poe S", [P("Roe", "M"), P("D Orange", "P"), P("EL Poe", "S")]),
        # "E" between two names, and an initial inside the family name
        (
            "Roe, A.C.; Doe E Silva Poe, M.M.; Da S. Loe, S.",
            [P("Roe", "A.C."), P("Doe E Silva Poe", "M.M."), P("Da S. Loe", "S.")],
        ),
        ("Roe TJ, De Doe E Poe F", [P("Roe", "TJ"), P("De Doe E Poe", "F")]),
        ("te Doe YM, ten Roe HH", [P("te Doe", "YM"), P("ten Roe", "HH")]),
        ("Jane M. Roe de Doe, Ann Poe", [P("Roe de Doe", "Jane M."), P("Poe", "Ann")]),
    ],
)
def test_particles(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # hyphens in a run of capitals, and other dashes
        ("Doe J-YC, Roe AK-Y, Poe K–H", [P("Doe", "J-YC"), P("Roe", "AK-Y"), P("Poe", "K–H")]),
        ("Doe, K.–H., & Roe, A.‑G.", [P("Doe", "K.–H."), P("Roe", "A.‑G.")]),
        # four initials, and initials with a particle
        ("Doe EWGM, Roe SdeS, Poe AB", [P("Doe", "EWGM"), P("Roe", "SdeS"), P("Poe", "AB")]),
        # a lowercase initial
        ("Doe, N. u., & Roe, M. a. J.", [P("Doe", "N. u."), P("Roe", "M. a. J.")]),
        # family names in capitals
        ("SMITH, J., & DOE, A.", [P("SMITH", "J."), P("DOE", "A.")]),
        ("LI F, KIM S Y, SMITH J", [P("LI", "F"), P("KIM", "S Y"), P("SMITH", "J")]),
        ("Yun TIAN, Wei LI", [P("TIAN", "Yun"), P("LI", "Wei")]),
        (
            "Jean-Pierre DUPONT, Marie DE LA CRUZ",
            [P("DUPONT", "Jean-Pierre"), P("DE LA CRUZ", "Marie")],
        ),
        (
            "R. A. FISHER, W. A. MACKENZIE",
            [P("FISHER", "R. A."), P("MACKENZIE", "W. A.")],
        ),
        ("Prohorov A. O.", [P("Prohorov", "A. O.")]),
        ("Hancock A-M", [P("Hancock", "A-M")]),
        (
            "Mai AS, Lee ARYB, Tay RYK",
            [P("Mai", "AS"), P("Lee", "ARYB"), P("Tay", "RYK")],
        ),
        ("El-Doe EGAEM, Roe YA, Poe MA", [P("El-Doe", "EGAEM"), P("Roe", "YA"), P("Poe", "MA")]),
        ("St. John AB, Smith JA", [P("St. John", "AB"), P("Smith", "JA")]),
        ("Coven JA. Gupta IY", [P("Coven", "JA."), P("Gupta", "IY")]),
        ("EE.UU. USC", [L("EE.UU. USC")]),
        # a nickname
        ("Doe, W. (Sophia), & Roe, A. ‘Ben’", [P("Doe", "W. (Sophia)"), P("Roe", "A. ‘Ben’")]),
        ("W. (Sophia) Doe, A. Roe", [P("Doe", "W. (Sophia)"), P("Roe", "A.")]),
        # blanks around a hyphen
        ("Doe, A. -G., & Roe, B.", [P("Doe", "A.-G."), P("Roe", "B.")]),
        ("Doe -S-S, Roe A", [P("Doe", "S-S"), P("Roe", "A")]),
        ("Doe - Roe, D., & Poe, A.", [P("Doe-Roe", "D."), P("Poe", "A.")]),
        ("Doe – Roe-Loe, D., & Poe, A.", [P("Doe–Roe-Loe", "D."), P("Poe", "A.")]),
        ("Doe- Roe BA, Poe C", [P("Doe-Roe", "BA"), P("Poe", "C")]),
        # periods too many, with blanks before them
        ("Doe, C. . S ., & Roe, T..", [P("Doe", "C. S."), P("Roe", "T.")]),
        # an accent beside its letter, or left over from another line
        ("Roevi´c, S., & Doe, A.", [P("Roevi´c", "S."), P("Doe", "A.")]),
        ("´ Doe A, Roe B,˜ Poe C", [P("Doe", "A"), P("Roe", "B"), P("Poe", "C")]),
        ("O′Doe JP, Roe A", [P("O′Doe", "JP"), P("Roe", "A")]),
        # a second given name in small letters
        ("Doe, J. eun, & Roe, S. a", [P("Doe", "J. eun"), P("Roe", "S. a")]),
        # abbreviated given names
        ("Doe, N. Chr., & Roe, W. O’R.", [P("Doe", "N. Chr."), P("Roe", "W. O’R.")]),
    ],
)
def test_initials_and_signs_in_other_forms(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("DOE GN, KIM EJ, LEE SH", [P("DOE", "GN"), P("KIM", "EJ"), P("LEE", "SH")]),
        ("DOE, T. H., LEE, C., & ROE, S.", [P("DOE", "T. H."), P("LEE", "C."), P("ROE", "S.")]),
        ("Doe, K., O, J., & Roe, Y.", [P("Doe", "K."), P("O", "J."), P("Roe", "Y.")]),
        ("Doe S, V SK, Roe A", [P("Doe", "S"), P("V", "SK"), P("Roe", "A")]),
        ("DOE C. J., LIU B. S.", [P("DOE", "C. J."), P("LIU", "B. S.")]),
        ("DOE B. M. DITT P. H., ROE A.", [P("DOE", "B. M."), P("DITT", "P. H."), P("ROE", "A.")]),
        (
            "FINCH K. E., SNG O. MOORE S. L.",
            [P("FINCH", "K. E."), P("SNG", "O."), P("MOORE", "S. L.")],
        ),
        ("McDOE J, LeROE A", [P("McDOE", "J"), P("LeROE", "A")]),
        # ... but these are initials
        ("Doe, P., M., & Roe, S., T.", [P("Doe", "P. M."), P("Roe", "S. T.")]),
        # and these an abbreviation
        ("US EPA", [L("US EPA")]),
        ("LAKENET ABCD", [L("LAKENET ABCD")]),
        # ... but not this
        ("FINCHLEY WE", [P("FINCHLEY", "WE")]),
    ],
)
def test_short_family_names_in_capitals_are_no_initials(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # between two inverted names
        (
            "Doe, E. L. Roe, R. M., & Poe, A.",
            [P("Doe", "E. L."), P("Roe", "R. M."), P("Poe", "A.")],
        ),
        # ... but these are printed given name first after the first author
        ("Doe, J., A. Roe, B. Poe", [P("Doe", "J."), P("Roe", "A."), P("Poe", "B.")]),
        # between two others
        ("J. Doe R. Roe", [P("Doe", "J."), P("Roe", "R.")]),
        ("John N. Doe Mary W. Roe", [P("Doe", "John N."), P("Roe", "Mary W.")]),
        ("Doe S Roe AM, Poe B", [P("Doe", "S"), P("Roe", "AM"), P("Poe", "B")]),
        ("Ann B. Doe Carl Roe", [P("Doe", "Ann B."), P("Roe", "Carl")]),
        (
            "Ann Doe Carl D Roe, and Eve Poe",
            [P("Doe", "Ann"), P("Roe", "Carl D"), P("Poe", "Eve")],
        ),
        (
            "Doe, Ann B., Carl D. Roe Eve F. Poe",
            [P("Doe", "Ann B."), P("Roe", "Carl D."), P("Poe", "Eve F.")],
        ),
        # ... but one person has two given names around an initial
        ("J. Mark G. Doe, Ann Roe", [P("Doe", "J. Mark G."), P("Roe", "Ann")]),
        # a blank before the initials
        ("DoeCD, Roe B, Poe A", [P("Doe", "CD"), P("Roe", "B"), P("Poe", "A")]),
        ("OpenAI, Roe B, Poe A", [P("OpenAI"), P("Roe", "B"), P("Poe", "A")]),
        # the Spanish "and" is no part of the name after initials
        ("Doe, E. Z. y Roe, T.", [P("Doe", "E. Z."), P("Roe", "T.")]),
    ],
)
def test_lost_commas_and_blanks(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # one entry in another style than the others
        ("Doe A.D. & J.R. Roe", [P("Doe", "A.D."), P("Roe", "J.R.")]),
        ("Doe E, Roe, A., Poe B", [P("Doe", "E"), P("Roe", "A."), P("Poe", "B")]),
        ("Doe B, Poe D, MS Roe", [P("Doe", "B"), P("Poe", "D"), P("Roe", "MS")]),
        ("A. Doe, B. Poe, Roe MS", [P("Doe", "A."), P("Poe", "B."), P("Roe", "MS")]),
        ("Smith, J., Doe B, zhou, C.", [P("Smith", "J."), P("Doe", "B"), P("zhou", "C.")]),
        ("Smith, J., Doe, A., & Roe", [P("Smith", "J."), P("Doe", "A."), P("Roe")]),
        ("Smith, J., Doe, A., Roe", [P("Smith", "J."), P("Doe", "A."), P("Roe")]),
        ("Mononym, Smith, M., Doe, A.", [P("Mononym"), P("Smith", "M."), P("Doe", "A.")]),
        ("L. Doe T., Roe A, Poe B", [P("Doe", "T. L."), P("Roe", "A"), P("Poe", "B")]),
        (
            "Doe, B., Ann Roe, Poe, D., & Loe, E.",
            [P("Doe", "B."), P("Roe", "Ann"), P("Poe", "D."), P("Loe", "E.")],
        ),
        # an entry that can't be read stays as it is printed
        ("Doe B, Roe C2, Poe D", [P("Doe", "B"), L("Roe C2"), P("Poe", "D")]),
        # family names alone
        ("Doe, Roe, van Poe, & Loe", [P("Doe"), P("Roe"), P("van Poe"), P("Loe")]),
        # no letter case to tell names apart, but a name each
        ("张三, 李四", [L("张三"), L("李四")]),
    ],
)
def test_one_odd_entry_does_not_keep_the_list_whole(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        # Where the others have only initials, the word after one is family name ...
        ("A. Doe Roe, B. Poe", [P("Doe Roe", "A."), P("Poe", "B.")]),
        ("Loe, C., A. Doe Roe, and B. Poe", [P("Loe", "C."), P("Doe Roe", "A."), P("Poe", "B.")]),
        # ... but not a common given name
        ("R. Michael Doe, B. Poe", [P("Doe", "R. Michael"), P("Poe", "B.")]),
        ("Poe, B., D. Julian Doe, C. Roe", [P("Poe", "B."), P("Doe", "D. Julian"), P("Roe", "C.")]),
        ("A. Doe Roe and Ann Poe", [P("Roe", "A. Doe"), P("Poe", "Ann")]),
        ("A. Doe Roe", [P("Roe", "A. Doe")]),
    ],
)
def test_two_family_names(printed, expected):
    assert _split(printed) == (expected, False)


@pytest.mark.parametrize(
    "printed",
    [
        "Smith J2, Doe A3, Roe B4",
        "Doe A, B2, C3",
        # names without commas that have no sure cut
        "Ann M. Doe Bea Roe Cat K. Poe Dan Loe Eve J.",
    ],
)
def test_lists_that_fit_no_style_stay_whole(printed):
    names, et_al = _split(printed)
    assert names == [L(printed)]
    assert et_al is False


def test_editor_lists_lose_their_markers():
    assert _split("In J. Smith & B. Doe (Eds.),", editors=True) == (
        [P("Smith", "J."), P("Doe", "B.")],
        False,
    )
    assert _split("Smith, J. (Ed.)", editors=True) == ([P("Smith", "J.")], False)


def test_rule_gives_no_names():
    assert is_repeated_author_rule("——. 1987.")
    assert is_repeated_author_rule("---, & Doe, A.")
    assert not is_repeated_author_rule("Smith, J.")
    assert split_printed_names("——") == ([], False)


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_nothing_printed(empty):
    assert split_printed_names(empty) == ([], False)

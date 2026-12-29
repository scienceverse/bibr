"""Split a printed author or editor list into structured names.

A reference prints its names in one of a few styles, and
:func:`split_printed_names` recognises them:

- inverted, comma-separated: ``Smith, J. A., Doe, B., & van der Berg, C.``
  (APA, Harvard; initials may lose their last period: ``Smith, J.A``);
- Chicago: the first author inverted, the others given name first:
  ``Smith, John, Jane Doe, and Ann Roe``;
- Vancouver: ``Smith JA, Doe B, van der Berg C`` (also with dotted initials;
  ``Smith JR`` and ``Kim II`` are initials);
- given name first: ``J. A. Smith and B. Doe``, ``John Smith, Jane Doe``;
- one author per ``;``-separated part: ``Smith, J.; Doe, A.``.

A given name never follows "and" or "&", and two full names in a row
("Jane Doe, Ann Roe") are two people, not one inverted name. "et al." (and
"and others") is cut off and reported, a suffix ("Jr.", "III") joins the
name it belongs to, and lowercase particles ("van der", "de la") stay with
the family name. An organization ("World Health Organization", "Open Science
Collaboration") becomes a ``literal`` name. So does an entry that fits no
style in a list whose others do ("Doe B, Roe C2, Poe D"). When most of a list
fits none of the styles, its names come back as one ``literal`` holding the
whole list: a wrong split (initials read as surnames) looks worse in a
reference manager than an unsplit one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "PrintedName",
    "after_repeated_author_rule",
    "is_repeated_author_rule",
    "split_printed_names",
]


@dataclass(frozen=True)
class PrintedName:
    """One name: ``family``/``given``/``suffix`` for a person, ``literal`` for
    an organization or a list that could not be split."""

    family: str | None = None
    given: str | None = None
    suffix: str | None = None
    literal: str | None = None

    def as_dict(self) -> dict[str, str]:
        """The CSL-JSON name object (absent parts left out)."""
        parts = {
            "family": self.family,
            "given": self.given,
            "suffix": self.suffix,
            "literal": self.literal,
        }
        return {key: value for key, value in parts.items() if value}


# "et al." and its relatives, with the separator and any ellipsis before them.
# Everything after them is dropped.
_ET_AL = re.compile(
    r"(?:\s*[,;])?\s*(?:(?:\.\s*){3}|…)?\s*"
    r"(?:\bet\.?\s*al\b\.?|\band\s+others\b|&\s*others\b|\bu\.\s*a\.)",
    re.IGNORECASE,
)
# An editor marker: "(Eds.)", "(Ed.)", "Eds.", "(Hrsg.)", "edited by".
_EDITOR_MARK = re.compile(
    r"\(\s*(?:eds?|editors?|hrsg|hg|coords?|dirs?)\.?\s*\)|"
    r"(?:^|\s)(?:eds?|editors?)\.?(?=\s*$|\s*[,;])|^\s*edited\s+by\b",
    re.IGNORECASE,
)
# The "In" that starts an editor list printed after a chapter title.
_LEADING_IN = re.compile(r"^\s*in\s*:?\s+(?=\S)", re.IGNORECASE)
# APA 7's ellipsis between the 19th and the last author.
_ELLIPSIS = re.compile(r"(?:\.\s*){3}|…")
# A rule ("——") standing for the previous reference's authors.
_RULE = re.compile(r"^\s*[-\u2010-\u2015_]{2,}")
# The rule with the punctuation and "and" that follow it.
_RULE_LEAD = re.compile(r"^\s*[-\u2010-\u2015_]{2,}\s*[.,;]?\s*(?:(?:&|and)\s+)?", re.IGNORECASE)
# Words joining the last two names.
# ("y" and "e" are left out: "Ortega y Gasset" and "Silva e Souza" are one name.)
_AND = re.compile(r"\s+(?:and|und|en|et|og|och)\s+", re.IGNORECASE)
_LEADING_AND = re.compile(r"^(?:and|und|en|et|og|och)\s+", re.IGNORECASE)
_SUFFIXES = frozenset({"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "2nd", "3rd", "4th"})
# Lowercase words that belong to a family name.
_PARTICLES = frozenset(
    {
        "van",
        "von",
        "der",
        "den",
        "de",
        "del",
        "della",
        "di",
        "da",
        "das",
        "du",
        "la",
        "le",
        "ten",
        "ter",
        "te",
        "zu",
        "des",
        "do",
        "dos",
        "e",
        "y",
        "los",
        "las",
        "lo",
        "vom",
        "zum",
        "zur",
        "op",
        "het",
        "bin",
        "binti",
        "bint",
        "ben",
        "ibn",
        "al",
        "el",
        "'t",
        "van't",
        "aan",
        "i",
    }
)
# More of them that are only printed with a capital ("E. Dal Roe", "J. St. Doe").
# "te" stays lowercase-only so given names like "Te Chen" are not treated as particles.
_CAPITAL_PARTICLES = _PARTICLES - {"e", "y", "i", "te"} | {
    "abu",
    "dal",
    "dalla",
    "saint",
    "st",
    "st.",
    "san",
    "santa",
}
# Those that can stand inside a family name ("A. Doe da Roe").
_INNER_PARTICLES = frozenset({"da", "das", "de", "del", "di", "do", "dos", "e", "y"})
# Common given names, for "R. Michael Doe".
_GIVEN_NAMES = frozenset(
    {
        "alan",
        "alexander",
        "andrew",
        "anthony",
        "benjamin",
        "brian",
        "charles",
        "christopher",
        "daniel",
        "david",
        "edward",
        "elizabeth",
        "eric",
        "frank",
        "gregory",
        "james",
        "jason",
        "jeffrey",
        "john",
        "jonathan",
        "joseph",
        "keith",
        "kevin",
        "larry",
        "maria",
        "mark",
        "matthew",
        "michael",
        "nicholas",
        "pablo",
        "patrick",
        "paul",
        "peter",
        "philip",
        "richard",
        "robert",
        "stephen",
        "steven",
        "thomas",
        "timothy",
        "todd",
        "william",
    }
)
# Words that make a name an organization's.
_ORGANIZATION_WORDS = frozenset(
    {
        "academy",
        "administration",
        "agency",
        "alliance",
        "association",
        "authority",
        "bank",
        "board",
        "bureau",
        "census",
        "center",
        "centre",
        "coalition",
        "collaboration",
        "collaborative",
        "college",
        "commission",
        "committee",
        "company",
        "consortium",
        "corporation",
        "corp",
        "council",
        "department",
        "federation",
        "force",
        "foundation",
        "fund",
        "government",
        "group",
        "hospital",
        "inc",
        "initiative",
        "institute",
        "institution",
        "investigators",
        "laboratory",
        "league",
        "llc",
        "ltd",
        "ministry",
        "nations",
        "network",
        "office",
        "organisation",
        "organization",
        "panel",
        "partnership",
        "press",
        "program",
        "programme",
        "project",
        "registry",
        "service",
        "services",
        "society",
        "statistics",
        "survey",
        "team",
        "trust",
        "union",
        "university",
        "unit",
    }
)
# Those of them that are family names, too ("Service AB", "Center MM").
_FAMILY_NAMES_TOO = frozenset({"bank", "board", "bureau", "center", "force", "press", "service"})
# An organization with commas in its name: single words after its first part, the
# last with "and" ("National Academies of Sciences, Engineering, and Medicine",
# "University of California, Berkeley").
_ORGANIZATION_LIST = re.compile(
    r"\b(?:Academies|Association|Council|Department|\w*[Mm]inist\w+|Office|Registry|University)\b"
    r"[^,;&]*"
    r"(?:, [A-Z][^\W\d_A-Z]{3,}(?=$|;|,(?! [A-Z]{1,3}\b)| (?:and|und|y|e|&) ))+"
    r"(?:,? (?:and|und|y|e|&) [A-Z][^\W\d_A-Z]+(?=$|[,;]| [^\W\d_]{2}))?"
)
# A comma before a company's legal form: "MathWorks, Inc.".
_COMPANY_COMMA = re.compile(r",(?= ?(?:Inc|LLC|Ltd|GmbH)\b)")
# Such commas (and "&") until the name is found.
_HIDE = str.maketrans(",&", "\ue000\ue001")
_SHOW = str.maketrans("\ue000\ue001", ",&")
_DASHES = "\\-\u2010\u2011\u2013"
_APOSTROPHES = "'’‘´\u2032"
# Single-letter initials joined by periods or hyphens, the last period
# optional: "J.A", "J.-P", "J-P.", "A.M.-C.".
_INITIAL_RUN = re.compile(rf"[^\W\d_](?:(?:\.[{_DASHES}]?|[{_DASHES}])[^\W\d_])+\.?")
# Runs of capitals with a hyphen: "J-YC", "CC-J", "VW–S" (but "AL-ANI" is a name).
_HYPHENATED_RUN = re.compile(
    rf"(?:[^\W\d_][{_DASHES}])+[^\W\d_]{{1,3}}|[^\W\d_]{{1,3}}(?:[{_DASHES}][^\W\d_])+"
)
# A lowercase initial after the first one: "Doe, N. u.".
_SMALL_INITIAL = re.compile(r"[a-z]\.")
# Four or five initials, or some with a particle: "ABCD", "AdeB". Only in a list
# of Vancouver names, because a short family name can look like it ("Jean ROEL").
_MANY_INITIALS = re.compile(r"[A-Z][A-Za-z]{0,3}[A-Z]")
# A name in brackets or quotes after the initials: "Doe, W. (Sophia)".
_NICKNAME = re.compile(r"[(“\"‘][^\W\d_]+\.?[)”\"’]\.?")
# A name in Chinese, Japanese or Korean script.
_EAST_ASIAN_NAME = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,5}")
# The Spanish or Portuguese "and" after an initial: "Doe, E. Z. y Roe, T.".
_AND_AFTER_INITIAL = re.compile(r"(?<=\.),?\s+[ye]\s+(?=[^\W\d_]{2})")
# A small particle that has lost its blank: "vonDoe", "deRoe".
_GLUED_PARTICLE = re.compile(r"[a-z]{2,4}[A-Z][a-z]")
# A family name that has lost the blank before its initials: "DoakesCD" (not "OpenAI").
_GLUED_INITIALS = re.compile(r"(?<=[^\W\d_A-Z])(?=(?!AI)[A-Z]{1,2}$)")
# An accent that has lost its letter: "´ Doe".
_LOST_ACCENT = re.compile(r"(?:^|(?<=[\s,;]))[\u0300-\u036f`´¨\u02c6-\u02dd]+\s*")
# Hyphens with a blank too many: "Doe -C-C" (no hyphen belongs there),
# "Doe, A. -G.", "Doe - Roe, D.", "Doe- Roe BA".
_STRAY_HYPHEN = re.compile(rf"(?<=\s)[{_DASHES}](?=[A-Z][{_DASHES}][A-Z]\b)")
_BLANK_BEFORE_HYPHEN = re.compile(
    rf"(?<=\.)\s+(?=[{_DASHES}][^\W\d_]\.)"
    rf"|(?<=[^\W\d_])\s+(?=[{_DASHES}]\s?[^\W\d_]+(?:[{_DASHES}][^\W\d_]+)?,\s*[^\W\d_]\.)"
)
_BLANK_AFTER_HYPHEN = re.compile(rf"(?<=[^\W\d_][{_DASHES}])\s+(?=[^\W\d_])(?!und\b)")


def is_repeated_author_rule(text: str | None) -> bool:
    """Does *text* open with a rule ("——") standing for the previous
    reference's authors?"""
    return bool(text and _RULE.match(text))


def after_repeated_author_rule(text: str) -> str:
    """What *text* prints after its opening rule: the names added to the
    previous reference's authors ("——, & Roe, R." gives "Roe, R.")."""
    return _RULE_LEAD.sub("", text, count=1).strip()


def _is_initial(token: str) -> bool:
    """An initial or a run of them: "J.", "J.A.", "Th.", "J.-P.", "JA", and a
    dotted run whose last period went with the reference's own ("J.A").

    A dotless all-caps "JR", "SR", "II" or "IV" is a run of initials too
    (Vancouver "Smith JR"); "Jr.", "Sr" and "2nd" are suffixes.
    """
    if not token[:1].isupper():
        return False
    if token.lower() in _SUFFIXES and not (token.isalpha() and token.isupper()):
        return False
    if re.fullmatch(r"(?:[^\W\d_]{1,2}\.)+", token) or _INITIAL_RUN.fullmatch(token):
        # Those after the first may be lowercase: "K.d.P.", "C.-h.", "Y.-t".
        return True
    run = _HYPHENATED_RUN.fullmatch(token) or re.fullmatch(r"[^\W\d_]{1,3}\.?", token)
    return bool(run) and token.isupper()


def _is_particle(token: str) -> bool:
    token = re.sub(f"[{_APOSTROPHES}]", "'", token)
    return token in _PARTICLES or token.lower() in {"d'", "l'", "de'"}


def _is_capital_particle(token: str) -> bool:
    """A particle printed with a capital: "Van", "De", "St."."""
    return token[:1].isupper() and token[1:].islower() and token.lower() in _CAPITAL_PARTICLES


def _is_name_word(token: str) -> bool:
    """A capitalized word that can be part of a name: "Smith", "O'Brien",
    "García-López", "d'Alembert", "SMITH", "vonDoe"."""
    # "d'", and accents beside their letter ("Martı́n").
    word = re.sub(rf"^[dl][{_APOSTROPHES}]|[\u0300-\u036f¨ˇ˘^]", "", token)
    if not word[:1].isupper() and not _GLUED_PARTICLE.match(word):
        return False
    return bool(re.fullmatch(rf"[^\W\d_]+(?:[{_APOSTROPHES}{_DASHES}]{{1,2}}[^\W\d_]+)*\.?", word))


def _is_suffix(segment: str) -> bool:
    return segment.lower() in _SUFFIXES


def _looks_corporate(segment: str) -> bool:
    words = segment.split()
    if any(w.lower().strip(".,()") in _ORGANIZATION_WORDS for w in words):
        return True
    # A lowercase word that is not a name particle ("of", "for", "the").
    if any(
        w[:1].islower() and not (_is_particle(w) or _is_name_word(w) or _SMALL_INITIAL.fullmatch(w))
        for w in words
    ):
        return True
    return sum(not _is_initial(w) for w in words) >= 5


def _mangled_organization(name: str) -> bool:
    """The last word of an organization whose other words have become initials:
    "Team, R. C.", "Association AP"."""
    return name.lower() in _ORGANIZATION_WORDS - _FAMILY_NAMES_TOO


def _is_family_word(token: str) -> bool:
    return _is_name_word(token) and not _is_initial(token)


def _family_tokens(tokens: list[str]) -> bool:
    """Family name tokens: name words (not initials) with particles before them."""
    if not tokens or not _is_family_word(tokens[-1]):
        return False
    if _MANY_INITIALS.fullmatch(tokens[-1]) and any(
        _is_family_word(t) and not t.isupper() for t in tokens
    ):
        return False  # "Doe JCCP", "Roe AdosS": initials
    return all(
        _is_family_word(t)
        or _is_particle(t)
        or _is_capital_particle(t)
        or (t.lower() in _CAPITAL_PARTICLES and tokens[-1].isupper())  # "VAN DOE"
        or (t in {"E", "Y"} and _is_particle(tokens[0]))  # "de Doe E Roe"
        for t in tokens
    )


def _strip_dot(word: str) -> str:
    """A family name keeps no trailing period ("Smith." at the list's end)."""
    return word[:-1] if word.endswith(".") and not _is_initial(word) else word


def _family(tokens: list[str]) -> str:
    return " ".join([*tokens[:-1], _strip_dot(tokens[-1])])


def _person(family: list[str], given: list[str]) -> PrintedName:
    # Dutch order "Berg, C. van der": particles after the given name join the family name.
    moved: list[str] = []
    while given and _is_particle(given[-1]):
        moved.insert(0, given.pop())
    return PrintedName(family=_family([*moved, *family]), given=" ".join(given) or None)


def _given_tokens(tokens: list[str]) -> bool:
    """A given-name part: initials or written-out names, 1-4 besides particles
    ("Doe, H. L. J. van der")."""
    return 0 < sum(not _is_particle(t) for t in tokens) <= 4 and all(
        _is_initial(t)
        or _is_name_word(t)
        or _is_particle(t)
        or _SMALL_INITIAL.fullmatch(t)
        or _NICKNAME.fullmatch(t)
        for t in tokens
    )


def _trailing_suffix(tokens: list[str], *, after_initials: bool) -> str | None:
    """A suffix printed at the end of a name ("King ML Jr", "Martin Luther
    King Jr."), taken off *tokens*.

    With *after_initials* (Vancouver) the suffix must follow the initials
    ("Gates WH III"). Otherwise a dotless all-caps "JR" or "II" right after
    a single word stays initials ("Kim II"), and after two words is a suffix
    ("John Smith II").
    """
    if len(tokens) < 2 or tokens[-1].lower() not in _SUFFIXES:
        return None
    if after_initials:
        if len(tokens) < 3 or not _is_initial(tokens[-2]):
            return None
    elif _is_initial(tokens[-1]) and len(tokens) < 3:
        return None  # "Kim II", "Smith JR": Vancouver initials
    return tokens.pop()


def _kinds(tokens: list[str]) -> str:
    """A letter for each word: "i" for an initial, "w" for another word."""
    return "".join(
        "i" if _is_initial(t) or (n and _SMALL_INITIAL.fullmatch(t)) else "w"
        for n, t in enumerate(tokens)
    )


def _only_initials(text: str) -> bool:
    return bool(text) and "w" not in _kinds(text.split())


def _given_first(segment: str) -> PrintedName | None:
    """'J. A. Smith', 'John Smith', 'C. van der Berg', 'Smith' alone,
    'Martin Luther King Jr.'."""
    tokens = segment.split()
    suffix = _trailing_suffix(tokens, after_initials=False)
    if not tokens:
        return None
    if len(tokens) == 1:
        if not _is_family_word(tokens[0]):
            return None
        return PrintedName(family=_strip_dot(tokens[0]), suffix=suffix)
    # The family name: from a particle after the given name ("Gabriel de
    # Oliveira Ramos", "E. Van Doe"), else the last word with the particles before it.
    first_particle = next(
        (
            k
            for k in range(1, len(tokens))
            if _is_particle(tokens[k]) or _is_capital_particle(tokens[k])
        ),
        None,
    )
    if first_particle is not None and _family_tokens(tokens[first_particle:]):
        start = first_particle
        kinds = _kinds(tokens)
        initials = len(kinds) - len(kinds.lstrip("i"))
        if initials and tokens[start].lower() in _INNER_PARTICLES:
            # "A. Doe da Roe": the word after the initials is family name, too.
            start = initials if _family_tokens(tokens[initials:]) else start
    else:
        start = len(tokens) - 1
        while start > 0 and _is_particle(tokens[start - 1]):
            start -= 1
    given, family = tokens[:start], tokens[start:]
    if all(map(_is_particle, given)):
        given, family = [], tokens  # "van den Doe" alone
    if not _family_tokens(family):
        return None
    if len(tokens) > 4 and not re.fullmatch("w?i+", _kinds(given)):
        return None
    if not all(
        _is_initial(t) or _is_name_word(t) or _is_particle(t) or _NICKNAME.fullmatch(t)
        for t in given
    ):
        return None
    if given and (
        _mangled_organization(family[-1])
        or (
            family[-1].lower() in _FAMILY_NAMES_TOO
            and len(given) >= 2
            and not all(_is_initial(t) for t in given)
        )
    ):
        return (
            None  # "World Health Organization", "World Health Center", but "C. Press" is a person
        )
    if re.match(r"i+w+i", _kinds(given)):
        return None  # "A. B. Doe C. Roe": two names without a comma
    return PrintedName(family=_family(family), given=" ".join(given) or None, suffix=suffix)


def _compound_families(names: list[PrintedName], first: int = 0) -> list[PrintedName]:
    """'A. Doe Roe' in a list of names given name first (from *first* on).

    Where the others have only initials, a word after an initial is part of the
    family name, unless it is a common given name ("R. Michael Doe").
    """
    given = [(name.given or "").split() for name in names]
    if any(tokens and not _is_initial(tokens[0]) for tokens in given) or not any(
        tokens and all(map(_is_initial, tokens)) for tokens in given
    ):
        return names
    out = names[:first]
    for name, tokens in zip(names[first:], given[first:], strict=True):
        initials = [t for t in tokens if _is_initial(t)]
        words = tokens[len(initials) :]
        if words and all(
            len(t) > 2 and _is_family_word(t) and t.lower() not in _GIVEN_NAMES for t in words
        ):
            family = " ".join([*words, name.family or ""])
            name = PrintedName(family=family, given=" ".join(initials), suffix=name.suffix)
        out.append(name)
    return out


def _full_name(segment: str) -> bool:
    """Can *segment* be a whole name printed given name first ("John Smith",
    "Christopher F Chabris")? Then, read as one half of an inverted name, it
    may be two people instead."""
    person = _given_first(segment)
    return person is not None and person.given is not None


def _vancouver(segment: str) -> PrintedName | None:
    """'Smith JA', 'van der Berg C', 'Smith J.A.', and a suffix after the
    initials or before them: 'Thorpe RJ Jr', 'Reynolds III CF', 'Thorpe Jr RJ'."""
    tokens = segment.split()
    suffix = _trailing_suffix(tokens, after_initials=True)
    split = len(_kinds(tokens).rstrip("i"))
    if split == 0 and re.fullmatch(r"[A-Z]{2,3}(?: [A-Z]\.?)+", segment):
        # "LI F", "KIM S Y": a short name in capitals before single initials.
        return PrintedName(family=tokens[0], given=" ".join(tokens[1:]))
    if split == 0 or split == len(tokens):
        return None
    family, given = tokens[:split], tokens[split:]
    if suffix is None and len(given) > 1 and given[0].lower() in _SUFFIXES:
        suffix = given.pop(0)
    elif suffix is None and len(family) > 1 and family[-1].lower() in _SUFFIXES:
        suffix = family.pop()
    if not _family_tokens(family) or _mangled_organization(family[-1]):
        return None
    return PrintedName(family=_family(family), given=" ".join(given), suffix=suffix)


def _initials_follow(tokens: list[str]) -> bool:
    """Do initials, or nothing, follow the particles at the start of *tokens*?"""
    following = next((t for t in tokens if not _is_particle(t)), None)
    return following is None or _is_initial(following)


def _odd_vancouver(segment: str) -> list[PrintedName] | None:
    """An entry of a Vancouver list that is no such name as it stands: more
    initials ("Doe ABCD", "Doe AdeB"), a particle after or between them
    ("Doe RF do", "Doe E de P"), a lost blank ("DoakesCD"), a lost comma
    ("Doe S Roe AM"), an initial before the family name ("L. Doe T.") or a
    name alone ("Doe")."""
    tokens = segment.split()
    kinds = _kinds(tokens)
    if re.fullmatch("i+w+i+", kinds):
        start, end = kinds.index("w"), kinds.rindex("w") + 1
        family = tokens[start:end]
        given = [*tokens[end:], *tokens[:start]]
        return [_person(family, given)] if _family_tokens(family) else None
    if len(tokens) == 1:
        tokens = _GLUED_INITIALS.sub(" ", segment).split()
        if len(tokens) == 1:
            return [PrintedName(family=_strip_dot(segment))] if _is_family_word(segment) else None
    people: list[tuple[list[str], list[str]]] = [([], [])]
    for n, token in enumerate(tokens):
        family, given = people[-1]
        if (
            _is_initial(token)
            or (family and _MANY_INITIALS.fullmatch(token))
            or (given and _is_particle(token) and _initials_follow(tokens[n : n + 4]))
        ):
            given.append(token)
        elif given:
            people.append(([token], []))
        else:
            family.append(token)
    if not all(given and _family_tokens(family) for family, given in people):
        return _two_given_first(segment)
    return [_person(family, given) for family, given in people]


def _two_given_first(segment: str) -> list[PrintedName] | None:
    """Two names or more without a comma between them: 'F. Doe G. Roe',
    'William N. Doe Robert W. Roe'."""
    kinds = _kinds(segment.split())
    name = next((n for n in ("i+w+", "wi+w") if re.fullmatch(f"(?:{n}){{2,}}", kinds)), None)
    if name is None:
        return None
    tokens = iter(segment.split())
    parts = [" ".join(next(tokens) for _ in part) for part in re.findall(name, kinds)]
    names = [person for part in parts if (person := _given_first(part))]
    return names if len(names) == len(parts) else None


def _with_suffix(name: PrintedName, suffix: str) -> PrintedName:
    return PrintedName(family=name.family, given=name.given, suffix=suffix)


def _organization(segment: str) -> PrintedName:
    return PrintedName(literal=segment.translate(_SHOW).strip())


@dataclass(frozen=True)
class _Segment:
    """One comma-separated part of a name list; *joined* says an "and" or
    "&" came before it."""

    text: str
    joined: bool = False


def _segments(text: str) -> list[_Segment]:
    """Split on commas, semicolons and "&", then on "and" between two names
    (not inside an organization's name)."""
    parts: list[_Segment] = []
    joined = False
    for raw in re.split(r"([,;&])", text):
        if raw == "&":
            joined = True
            continue
        if raw in (",", ";"):
            continue
        part = raw.strip()
        stripped = _LEADING_AND.sub("", part).strip()
        if stripped != part:
            joined = True
        if not stripped:
            continue
        pieces = [p.strip() for p in _AND.split(stripped)]
        if len(pieces) > 1 and not any(_looks_corporate(p) for p in pieces):
            parts.extend(_Segment(p, joined or k > 0) for k, p in enumerate(pieces) if p)
        else:
            parts.append(_Segment(stripped, joined))
        joined = False
    return parts


def _inverted_pair(segments: list[_Segment], i: int) -> PrintedName | None:
    """Segments *i* and *i + 1* read as "Family, Given", or None. A given
    name never follows an "and" and is never a suffix on its own ("John Roe,
    Jr."); a suffix may end the family part ("Spiro III, A.", but not
    Vancouver's "Kim II, Lee SR")."""
    if i + 1 >= len(segments) or segments[i + 1].joined or _is_suffix(segments[i + 1].text):
        return None
    family, given = segments[i].text, segments[i + 1].text
    if _only_initials(given) and _mangled_organization(family.split()[-1]):
        return _organization(f"{family}, {given}")
    if _looks_corporate(given) or _looks_corporate(family):
        return None
    family_tokens, given_tokens = family.split(), given.split()
    suffix = None
    if (
        len(family_tokens) > 1
        and family_tokens[-1].lower() in _SUFFIXES
        and (not _is_initial(family_tokens[-1]) or all(_is_initial(t) for t in given_tokens))
    ):
        suffix = family_tokens.pop()
    if not (_family_tokens(family_tokens) and _given_tokens(given_tokens)):
        return None
    person = _person(family_tokens, given_tokens)
    return _with_suffix(person, suffix) if suffix else person


def _with_lost_commas(segments: list[_Segment]) -> list[_Segment]:
    """'Doe, E. L. Roe, R. M.' has lost the comma between two inverted names.

    Such parts ("E. L. Roe") follow a family name, and initials follow them.
    In "Doe, J., A. Roe, B. Poe" the others are printed given name first.
    """
    out: list[_Segment] = []
    i = 0
    while i < len(segments):
        out.append(segments[i])
        i += 1
        end = i
        while end < len(segments) and re.fullmatch("i+w+", _kinds(segments[end].text.split())):
            end += 1
        if (
            i < end < len(segments)
            and _only_initials(segments[end].text)
            and _family_tokens(out[-1].text.split())
        ):
            for segment in segments[i:end]:
                tokens = segment.text.split()
                split = _kinds(tokens).index("w")
                out.append(_Segment(" ".join(tokens[:split])))
                out.append(_Segment(" ".join(tokens[split:])))
            i = end
    return out


def _parse_inverted(segments: list[_Segment]) -> list[PrintedName] | None:
    """'Smith, J. A., Doe, B.', 'Smith, John, and Jane Doe' and Chicago's
    'Smith, John, Jane Doe, Ann Roe'.

    Two full names in a row ("Jane Doe, Ann Roe") read as one inverted name
    would merge two people, so they end the inverted part: the list opening
    with them is not inverted, and after the first name they start the
    given-name-first rest.
    """
    names: list[PrintedName] = []
    inverted = 0  # how many names came before the given-name-first rest
    given_first_rest = False
    i = 0
    while i < len(segments):
        segment = segments[i].text
        tokens = segment.split()
        if names and _is_suffix(segment) and names[-1].literal is None:
            names[-1] = _with_suffix(names[-1], segment)
            i += 1
            continue
        pair = None if given_first_rest else _inverted_pair(segments, i)
        if pair is not None:
            if _full_name(segment) and _full_name(segments[i + 1].text):
                if not names:
                    return None  # "John Smith, Jane Doe": two people
                given_first_rest = True
            else:
                names.append(pair)
                i += 2
                continue
        if not names:
            return None  # the list must open "Family, Given"
        if _looks_corporate(segment):
            names.append(_organization(segment))
        else:
            # Chicago: the authors after the first are printed given name first.
            person = _given_first(segment) if len(tokens) > 1 else None
            if person is None:
                return None
            inverted = inverted or len(names)
            names.append(person)
            given_first_rest = True
        i += 1
    return _compound_families(names, inverted) if inverted else names


def _parse_each(segments: list[str], parse) -> list[PrintedName] | None:
    """Every segment one name, read by *parse*, an organization, or a suffix."""
    names: list[PrintedName] = []
    for segment in segments:
        if names and _is_suffix(segment) and names[-1].literal is None:
            names[-1] = _with_suffix(names[-1], segment)
            continue
        person = parse(segment)
        if person is None:
            if not _looks_corporate(segment):
                return None
            person = _organization(segment)
        names.append(person)
    return names


def _belongs_to_previous(text: str) -> bool:
    """Initials (and particles: "Doe, M. de") or a suffix."""
    tokens = text.split()
    while len(tokens) > 1 and _is_particle(tokens[-1]):
        tokens.pop()
    return _only_initials(" ".join(tokens)) or _is_suffix(text)


def _initials_first(segment: str) -> PrintedName | None:
    """'M. Doe', but not 'Mira Arun' (which half is the family name?)."""
    name = _given_first(segment)
    return name if name and all(map(_is_initial, (name.given or "?").split())) else None


def _parse_most(segments: list[_Segment]) -> list[PrintedName] | None:
    """A list in one style but for a few entries ("Doe B, Roe C2, Poe D").

    At least two thirds of its names must be sure. The other entries are read
    in the other order ("Doe J, MS Roe, S Poe"), or stay as printed.
    """
    parts: list[tuple[str, PrintedName | None]] = []
    for i, segment in enumerate(segments):
        if parts and not segment.joined and _belongs_to_previous(segment.text):
            # "Doe A, Roe, B., Poe C": an inverted name among the others.
            pair = _inverted_pair(segments, i - 1) or _odd_pair(segments, i - 1)
            parts[-1] = f"{parts[-1][0]} {segment.text}", pair
        else:
            parts.append((segment.text, None))
    for parse, parse_odd, turned in (
        (_vancouver, _odd_vancouver, _initials_first),
        (_given_first, _two_given_first, _vancouver),
    ):
        names: list[PrintedName] = []
        sure = odd = 0
        for text, pair in parts:
            name = parse(text) or pair
            found = [name] if name else parse_odd(text)
            if found and found[0].given:
                sure += len(found)
            else:
                odd += not _looks_corporate(text)
                found = found or [turned(text) or _organization(text)]
            names.extend(found)
        if sure >= 2 and 2 * odd <= sure:
            return _compound_families(names) if parse is _given_first else names
    return None


def _odd_pair(segments: list[_Segment], i: int) -> PrintedName | None:
    """A word that is no family name by itself, before initials: "zhou, Z.", "LI, X."."""
    if i + 1 >= len(segments) or segments[i + 1].joined:
        return None
    word, given = segments[i].text, segments[i + 1].text
    if len(word) < 2 or re.search(r"[ .]", word) or not _only_initials(given):
        return None
    return PrintedName(family=word.translate(_SHOW), given=given)


def _parse_most_inverted(segments: list[_Segment]) -> list[PrintedName] | None:
    """'Smith, J., Doe B, zhou, C.': an inverted list with a few odd entries, or
    two names in two styles ('Roe C. & J. R. Poe').

    Only for lists with initials: among written-out names an odd entry would
    turn all names after it around.
    """
    names: list[PrintedName] = []
    sure = odd = i = 0
    while i < len(segments):
        text = segments[i].text
        following = segments[i + 1] if i + 1 < len(segments) else None
        pair = _inverted_pair(segments, i) or _odd_pair(segments, i)
        if (
            pair is None
            and following
            and not following.joined
            and _only_initials(following.text)
            and not _looks_corporate(text)
        ):
            pair = next(iter(_odd_vancouver(f"{text} {following.text}") or []), None)
        if pair is not None:
            if pair.given:
                initials = _is_initial(pair.given.split()[0])
                sure, odd = sure + initials, odd + (not initials)
            names.append(pair)
            i += 2
            continue
        i += 1
        person = _vancouver(text) or _initials_first(text)
        if person:
            sure += 1
            names.append(person)
        elif segments[i - 1].joined and _is_family_word(text):
            names.append(PrintedName(family=_strip_dot(text)))
        else:
            odd += not _looks_corporate(text)
            names.append(_organization(text))
    return names if sure and 2 * odd <= sure else None


_ALL_CAPS_TRUE_VOWEL_RE = re.compile(r"[AEIOUÀÁÂÃÄÅÆÈÉÊËÌÍÎÏÒÓÔÕÖØÙÚÛÜĀĒĪŌŪ]")
_ALL_CAPS_VOWEL_RE = re.compile(r"[AEIOUYÀÁÂÃÄÅÆÈÉÊËÌÍÎÏÒÓÔÕÖØÙÚÛÜÝĀĒĪŌŪ]")
_THREE_CONSONANTS_RE = re.compile(r"[^AEIOUYÀÁÂÃÄÅÆÈÉÊËÌÍÎÏÒÓÔÕÖØÙÚÛÜÝĀĒĪŌŪ\W\d_]{3,}")
_ALL_CAPS_PART_SPLIT_RE = re.compile(rf"[-{_APOSTROPHES}\u2010\u2011\u2013]")


def _is_all_caps_surname_token(word: str) -> bool:
    """An all-caps token of >= 2 letters that can serve as a family name ("TIAN", "LI").

    Never accepts dotted initials ("A.", "O.") or hyphenated single-letter initials ("A-M").
    """
    if "." in word or _HYPHENATED_RUN.fullmatch(word):
        return False
    if len(word) < 2 or not word.isupper() or not _is_name_word(word):
        return False
    parts = [p for p in _ALL_CAPS_PART_SPLIT_RE.split(word) if p]
    if len(parts) > 1 and any(len(p) < 2 for p in parts):
        return False
    return bool(_ALL_CAPS_TRUE_VOWEL_RE.search(word)) or word == "NG"


_SINGLE_DOTTED_INITIAL_RE = re.compile(rf"(?:[^\W\d_a-z]\.[{_DASHES}]?)+")


def _is_clear_all_caps_surname(tokens: list[str], given: list[str]) -> bool:
    """Whether an all-caps trailing span clearly marks given-first + CAPS surname
    rather than Vancouver initials ("Yun TIAN" vs "Doe EWGM", "Lee ARYB", "St. John AB")."""
    if all(_SINGLE_DOTTED_INITIAL_RE.fullmatch(t) for t in given) and len(tokens[-1]) >= 4:
        return True
    last = tokens[-1]
    if len(tokens) >= 2:
        return True
    if any(ch in last for ch in f"-{_APOSTROPHES}\u2010\u2011\u2013"):
        return True
    if len(last) >= 5 and _ALL_CAPS_VOWEL_RE.search(last):
        return True
    return (
        len(last) == 4
        and len(_ALL_CAPS_TRUE_VOWEL_RE.findall(last)) >= 2
        and not _THREE_CONSONANTS_RE.search(last)
    )


def _parse_all_caps_family(segments: list[str]) -> list[PrintedName] | None:
    """'Yun TIAN, Wei LI', 'Jean-Pierre DUPONT, Marie DE LA CRUZ': given name
    first with family names set in ALL CAPS.

    Requires every non-corporate entry to follow ``Given FAMILY`` (with a
    >=2-letter all-caps surname) and at least one entry to carry an unmistakable
    all-caps surname so short Vancouver lists ("Smith JA, Doe BC") stay Vancouver.
    """
    names: list[PrintedName] = []
    has_clear = False
    for segment in segments:
        if names and _is_suffix(segment) and names[-1].literal is None:
            names[-1] = _with_suffix(names[-1], segment)
            continue
        if _looks_corporate(segment):
            names.append(_organization(segment))
            continue
        tokens = segment.split()
        suffix = _trailing_suffix(tokens, after_initials=False)
        if len(tokens) < 2:
            return None
        split = len(tokens)
        while split > 1 and _is_all_caps_surname_token(tokens[split - 1]):
            split -= 1
        if split == len(tokens):
            return None
        given, family = tokens[:split], tokens[split:]
        if not given or len(given) > 3:
            return None
        # Given names are mixed-case words or dotted initials, never multi-letter ALL CAPS
        # or interleaved "Word Initial Word" ("Coven JA. Gupta IY").
        if any(
            not (_is_name_word(t) or _is_initial(t) or _NICKNAME.fullmatch(t))
            or (len(t) >= 2 and t.isupper() and "." not in t)
            for t in given
        ) or re.match(r"w+i+w", _kinds(given)):
            return None
        if _mangled_organization(family[-1]):
            return None
        if _is_clear_all_caps_surname(family, given):
            has_clear = True
        names.append(PrintedName(family=_family(family), given=" ".join(given), suffix=suffix))
    return names if names and has_clear else None


def _split_commas(text: str) -> list[PrintedName] | None:
    """The names of a list without semicolons."""
    segments = _with_lost_commas(_segments(text))
    texts = [segment.text for segment in segments]
    if len(texts) == 1 and _looks_corporate(texts[0]):
        return [_organization(texts[0])]
    if all(map(_EAST_ASIAN_NAME.fullmatch, texts)):
        return [PrintedName(literal=text) for text in texts]
    return (
        _parse_inverted(segments)
        or _parse_all_caps_family(texts)
        or _parse_each(texts, _vancouver)
        or _compound_families(_parse_each(texts, _given_first) or [])
        or _parse_most(segments)
        or _parse_most_inverted(segments)
    )


def _semicolon_part(part: str) -> list[PrintedName] | None:
    """The name, or the names, printed between two semicolons."""
    if "," not in part:
        found = _vancouver(part) or _given_first(part)
        return [found] if found else None
    family, given, *rest = (_Segment(text.strip()) for text in part.split(",") if text.strip())
    if not rest or (len(rest) == 1 and _is_suffix(rest[0].text)):
        pair = _inverted_pair([family, given], 0)
        if pair is None and _only_initials(given.text):
            # Initials that got to the family name: "Doe JT, A.", "E Doe, C.".
            pair = next(iter(_odd_vancouver(f"{family.text} {given.text}") or []), None)
        if pair is not None:
            return [_with_suffix(pair, rest[0].text) if rest else pair]
    names = _split_commas(part)
    return names if names and len(names) > 1 else None


def _parse_semicolons(text: str) -> list[PrintedName] | None:
    """'Smith, J.; Doe, A.': each part one name, inverted or not. A part can
    also be a list of its own, before a group: 'Smith J, Doe A; Boat Study Group'."""
    names: list[PrintedName] = []
    sure = odd = 0
    for raw in text.split(";"):
        part = _LEADING_AND.sub("", raw.strip()).strip(" ,")
        if not part:
            continue
        found = _semicolon_part(part)
        if found is None:
            odd += not _looks_corporate(part)
            found = [_organization(part)]
        else:
            sure += len(found)
        names.extend(found)
    return names if names and 2 * odd <= sure else None


def _clean(text: str, *, editors: bool) -> str:
    text = _LOST_ACCENT.sub("", text)
    for blank in (_STRAY_HYPHEN, _BLANK_BEFORE_HYPHEN, _BLANK_AFTER_HYPHEN):
        text = blank.sub("", text)
    text = _AND_AFTER_INITIAL.sub(" & ", text)
    if editors:
        text = _LEADING_IN.sub("", text)
        text = _EDITOR_MARK.sub(" ", text)
    text = _ELLIPSIS.sub(",", text)
    text = re.sub(r"\s*\.(?:\s*\.)*", ".", text)  # "Doe, C. . S .", "Roe, T.."
    for commas in (_ORGANIZATION_LIST, _COMPANY_COMMA):
        text = commas.sub(lambda match: match.group().translate(_HIDE), text)
    # "*" marks a reference included in a meta-analysis.
    return text.strip(" ,;:&*")


def split_printed_names(
    text: str | None, *, editors: bool = False
) -> tuple[list[PrintedName], bool]:
    """``(names, et_al)`` for a printed author (or, with *editors*, editor) list.

    *et_al* says the list was cut short with "et al." or "and others". A list
    that fits no known style comes back as one literal name holding it whole.
    A rule standing for the previous reference's authors ("——") gives no
    names; see :func:`is_repeated_author_rule`.
    """
    if not text or not text.strip() or is_repeated_author_rule(text):
        return [], False
    et_al = False
    text = " ".join(text.split())
    match = _ET_AL.search(text)
    if match:
        et_al = True
        text = text[: match.start()]
    text = _clean(text, editors=editors)
    if not text:
        return [], et_al
    names = _parse_semicolons(text) if ";" in text else _split_commas(text)
    return (names, et_al) if names else ([_organization(text)], et_al)

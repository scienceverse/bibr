"""Each author's roles from a printed author-contributions statement, with rules only.

An XL run hands the statement to the LLM, which returns the printed roles of each author. A
standard run makes no LLM call, so without this module ``author[].role`` stays empty.
:func:`parse_contributions` reads the same statement locally, in the forms journals print:

* **Author first**: "AP: Conceptualization, Data curation. BP: Supervision.", also with full
  names, with several authors before the colon, and with the roles in brackets.
* **Role first**: "Conceptualization: Ana Pérez, Ben Li. Software: Ben Li." and the form of MDPI
  journals, "Conceptualization, A.P. and B.L.; software, B.L.".
* **Sentences**: "AP and BL designed the study. The data were analysed by BL."

The statement is read around the authors' names. A name is one the byline has, printed in full,
as initials ("A.P.", "AMP", "A-KE", "MehÇ") or as a family name only one author has. A printed
name that is not in the byline gets nothing, and neither do initials that fit two authors, unless
the statement goes through the authors in the order of the byline and each has an entry.

The roles are given as printed; :func:`bibr.export.normalize.credit_roles` maps them to CRediT
terms. That all authors approved the manuscript is not a role.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations

# --- the statement's own words -------------------------------------------------------------------

_LABEL = re.compile(
    r"^\s*(?:[*†‡§]\s*)?(?:(?:CRediT\s+)?(?:authors?['’]?s?['’]?|authorship|contributors?['’]?s?['’]?)\s+)?"
    r"(?:contributions?|contributorship|contributors|roles?|CRediT(?=\s*:))(?:\s+(?:to\s+the\s+(?:study|paper|work|manuscript|article)|"
    r"(?:of|by)\s+(?:the\s+|each\s+|all\s+)?(?:co-?)?authors?|statement|taxonomy|roles?|details|section|\(CRediT\)))*\s*"
    r"(?:(?:included?|are|were)(?:\s+as\s+follows)?\s*:?\s+|[:.\-–—|]\s*|(?=(?-i:[A-Z(])))",
    re.I,
)
# A CRediT term, in the spellings journals print. The writing roles come first: they hold commas,
# dashes and "and" of their own.
_WRITING = (
    r"(?:roles?\s*/\s*)?writing\s*[-‐‑–—:,/(\s]*\s*(?:the\s+)?"
    r"(?:(?:original|first|initial)\s+draft(?:\s+preparation)?|"
    r"review(?:ing)?\s*(?:,|and|&|/|\+)?\s*(?:and\s+|&\s*)?edit(?:ing|s)?|editing\s*(?:and|&)\s*review(?:ing)?)\)?"
)
_TERM = re.compile(
    rf"(?<![A-Za-z])(?:{_WRITING}|"
    r"conceptuali[sz]ation|conceptuali[sz]ing|data\s+curation|formal\s+analys[ie]s|funding\s+acquisition|"
    r"acquisition\s+of\s+(?:the\s+)?funding|investigations?|methodology|project\s+administration|resources|"
    r"software|supervision|validation|visuali[sz]ation|original\s+draft(?:\s+preparation)?|"
    r"review\s*(?:and|&)\s*editing|writing)(?![A-Za-z])",
    re.I,
)
# Explicit author-contributions / CRediT label (safe in any section, including body tails).
_EXPLICIT_RUN_IN = re.compile(
    r"^(?:[*†‡§]\s*)?(?:"
    r"(?:authors?['’]?s?['’]?|authorship)\s+(?:contributions?|roles?)(?:\s+statement)?"
    r"|contributions?\s+(?:of|by)\s+(?:the\s+|each\s+|all\s+)?(?:co-?)?authors?"
    r"|CRediT(?:\s+(?:authorship|author|contributions?|contributor|statement|roles?|taxonomy))+"
    r")\s*(?:[:.\-–—]\s+|[:.]?$|\s(?=(?-i:[A-Z])))",
    re.I,
)
# The statement behind a label in the running text, as Science journals print it in the
# acknowledgments and BMJ journals in the footnotes; or a list of roles whose label is lost.
_RUN_IN = re.compile(
    rf"{_EXPLICIT_RUN_IN.pattern}|"
    r"^contributors?(?:hip)?(?:\s+statement)?\s*(?:[:.\-–—]\s+|[:.]?$|\s(?=(?-i:[A-Z])))|"
    r"^conceptuali[sz]ation\s*(?::\s|,\s*(?=(?-i:[A-Z])\.))",
    re.I,
)
# Section heading that explicitly names an author-contributions block (used for labelled
# FOOTNOTE / ENDNOTE sections; never matches raw "Footnotes", "Author notes", "Affiliations", etc.).
_CONTRIBUTION_HEADING = re.compile(
    r"^(?:"
    r"(?:CRediT\s+)?(?:authors?['’]?s?['’]?|authorship)\s+"
    r"(?:contributions?|roles?)(?:\s+(?:statement|taxonomy|details|section|\(CRediT\)))*"
    r"|contributions?\s+(?:of|by)\s+(?:the\s+|each\s+|all\s+)?(?:co-?)?authors?"
    r"|contributors?(?:hip)?(?:\s+(?:statement|details))?"
    r"|CRediT(?:\s+(?:authorship|author|contributions?|contributor|statement|roles?|taxonomy))*"
    r")$",
    re.I,
)
_OTHER_LABEL = re.compile(
    r"^(?:(?:competing|conflicts?\s+of|declarations?|disclosures?|funding(?!\s+acquisition)|financial|"
    r"data(?!\s+(?:curation|collection|analys|extraction|acquisition|interpretation|management))|"
    r"acknowledg(?:e?ments?)?|ethic(?:s|al)?|supplement(?:ary|al)?|correspond(?:ence|ing)?|"
    r"patient|provenance|peer\s+review|open\s+access|disclaimer|availability|consent|twitter|"
    r"additional\s+information|submitted|accepted|published|citation|orcid|abbreviations|"
    r"references|publisher|e-?mail|affiliations?|(?:present|current)\s+address|"
    r"address\s+for\s+correspondence|author\s+notes?)\b|"
    r"received(?:\s*[:;]|\s+\d)|"
    r"https?://orcid\.org/|"
    r"[*†‡§]\s*(?:correspond(?:ence|ing)?|e-?mail|(?:present|current)\s+address|"
    r"address\s+for\s+correspondence|affiliations?|orcid)\b|"
    r"\d+[.)]?\s+(?:department|institute|school|faculty|division|center|centre|university|"
    r"hospital|college|laboratory|clinic)\b)",
    re.I,
)
_LONGEST_STATEMENT = 12000
_ALL_AUTHORS = re.compile(
    r"\b(?:all(?:\s+of)?(?:\s+the)?(?:\s+(?:listed|named|other))?|both(?:\s+of\s+the)?|each)\s+(?:co-?)?authors?\b",
    re.I,
)
# IOP journals print each author's ORCID iD between the name and the roles.
_ORCID = re.compile(
    r"\s*\(?(?:https?://)?(?:orcid\.org/)?\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b\)?", re.I
)
# The author of a paper with one author.
_THE_AUTHOR = re.compile(r"\bthe\s+(?:sole\s+|single\s+)?author\b(?!['’])", re.I)
# "Authors 1 and 2", by their place in the byline.
_NUMBERED = re.compile(
    r"\bauthors?\s+\d{1,2}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)\d{1,2}(?!\d))*", re.I
)
# What stands between the names of one list; "F.A. (Fatin Adel)" names one person twice.
_BETWEEN = re.compile(
    r"[\s,;/&+()]*(?:\b(?:and|as well as|together with|along with|und|et|y|e)\b)?[\s,;/&+(]*", re.I
)
_SENTENCE_END = re.compile(
    r"(?<![A-Z])[.!?]\s+(?=(?:(?:[ivx]{1,4}|\d{1,2})\s+)?[A-Z(])|(?<=[A-Z]{2})[.!?]\s+(?=[A-Z(])|"
    r"(?<=[A-Z])\.\s+(?=(?:All|The|We|Both|This|In)\b)"
)
_STRANGER = r"(?:(?:[A-Z]\.[\s-]?){1,4}|[A-Z]{2,5}|[A-Z][a-z’'-]+(?:\s+[A-Z][\w.’'-]*){1,3})"
# "AP wrote the text. He also made the figures.": the subject stays the same.
_PRONOUN = re.compile(
    r"\.\s+(?:He|She|They)\s+(?=(?:also\s+|[a-z]+ly\s+)*(?:reviewed|revised|wrote|drafted|edited|analy[sz]ed|designed|"
    r"collected|performed|conducted|assessed|supervised|prepared|contributed|led|created|developed|provided|made|"
    r"participated|coordinated|managed|interpreted|helped|assisted)\s)"
)
# Behind the names: "A.P.: ", "YanZ (4th author): ", "The author confirms responsibility for the following: ".
_COLON = re.compile(
    r"\.?\s*\)?\s*(?:\([^()]{1,60}\)\s*)?(?:confirms?\s[a-z ]{4,40}\sfollowing\s*)?:", re.I
)
# "OR, LAR, EYN: ": the list ends with a name the byline does not have.
_STRANGER_COLON = re.compile(rf"(?:\s*(?:,\s*(?:and\s+)?|\band\s+|&\s*){_STRANGER}){{1,6}}\s*:")
_DEGREE = re.compile(r"\s*\((?:lead|equal|supporting|leading|co-lead)\)", re.I)
# "AP (PhD)", "AP (40%)"
_BESIDE_NAME = re.compile(
    r"^\s*\((?:\d{1,3}\s?%|(?:(?:Ph\.?D|M\.?D|M\.?Sc|B\.?Sc|Dr|Prof)\.?(?:,\s*)?)+)\)", re.I
)
# "(I) Conception and design: ", as AME's journals number the entries.
_ENTRY_NUMBER = re.compile(r"^\(?(?:[IVX]{1,4}|[ivx]{1,4}|\d{1,2}|[a-h])\)\s*")
# "The first draft was written by", ", revised by" and "under the supervision of" before the names.
_PASSIVE = re.compile(
    r"^(.{3,160}?\s(?:was|were|has\s+been|have\s+been|is|are)\s[^.;:]*?)\s+by(?:\s+the)?(?:\s+authors?)?\s*$",
    re.I | re.S,
)
_SHORT_PASSIVE = re.compile(
    r"(?:\bwhich\s+(?:was|were)|^\s*(?:,|and|,\s*and))\s+((?:[a-z]+ly\s+)?(?:[a-z-]+ed|written|led|overseen))\s+by"
    r"(?:\s+the)?(?:\s+authors?)?\s*$|"
    r"\bunder\s+the\s+((?:[a-z]+\s+)?(?:supervision|guidance|direction))\s+of\s*$",
    re.I,
)
# "AP designed the study and the data were analysed by BL": where the clause begins that BL did.
_BY_END = re.compile(r"\s+by(?:\s+the)?(?:\s+authors?)?\s*$", re.I)
_THAT_WAS = re.compile(
    r"\s+(?:that|which)\s+(?:was|were|has\s+been|have\s+been)\s+(?=[^.;:,]*$)", re.I
)
_NEXT_CLAUSE = re.compile(
    r"^\s*,?\s*(?:(?:and|while|whereas)\s+)?|,\s*(?:(?:and|while|whereas)\s+)?|\s+(?:and|while|whereas)\s+"
)
_BEING = re.compile(r"\b(?:was|were|has\s+been|have\s+been|is|are)\s", re.I)
# Before a name that is not the subject of a sentence: "with input from all authors".
_NOT_SUBJECT = re.compile(
    r"\b(?:from|with|to|of|by|for|between|among|under|including|except|than|via|through|against|on|in)\s+(?:the\s+)?"
    r"(?:authors?\s+)?$",
    re.I,
)
_ADVERB = (
    r"(?:(?:also|both|each|all|jointly|together|equally|independently|primarily|mainly|then|further|critically|initially|"
    r"subsequently)\s+)*"
)
_IRREGULAR = r"led|did|ran|wrote|made|took|has|have|had|was|were|is|are|oversaw|drew|gave|set|came|began|undertook|built"
_VERB = re.compile(
    rf"\s*(?:,\s*|\(\s*[^()]{{1,40}}\)\s*)?{_ADVERB}(?!(?:and|but|that|this|its|not|except|without|upon|until|against|between|during|within)\b)"
    rf"(?:(?:co-)?[a-z]{{2,}}(?:ed|s|ght|d|t|n|g)|{_IRREGULAR}|co-led|(?!Funding|Competing)[A-Z][a-z]+ing)(?=[\s,])|"
    rf"\s*{_ADVERB}(?:(?:co-)?[a-z]{{2,}}ed|wrote|led)(?=[.;]|$)"
)
# "SA, SH and a student assistant conducted the analysis": somebody without a name among the subjects.
_OTHERS = re.compile(
    rf"\s*,?\s*(?:and|along\s+with|together\s+with)\s+(?:an?|the|our|other)\s(?:[a-z-]+\s){{1,6}}?"
    rf"(?=(?:(?:co-)?[a-z]{{2,}}ed|{_IRREGULAR})\s)"
)
# "wrote the first draft, and revised it": where a new clause opens with its own verb.
_ADJECTIVE = (
    r"(?:related|associated|combined|detailed|advanced|mixed|required|automated|computeri[sz]ed|randomi[sz]ed|"
    r"controlled|weighted|based)\b"
)
_CLAUSE = re.compile(
    rf"(?:,\s*(?:and\s+)?|\s+and\s+)(?={_ADVERB}(?!{_ADJECTIVE})(?:(?:co-)?[a-z]{{2,}}ed|{_IRREGULAR}|co-led)\b)"
)
_FINITE = re.compile(rf"{_ADVERB}(?!{_ADJECTIVE})(?:(?:co-)?[a-z]{{2,}}ed|{_IRREGULAR}|co-led)\b")
# "AP designed the study, JJ collected the samples": somebody whom the byline does not have.
_SOMEBODY_ELSE = re.compile(
    r"(?:,\s*(?:(?:and|while|whereas)\s+)?|\s+(?:and|while|whereas)\s+)"
    r"(?P<who>(?:[A-Z]\.[\s-]?){2,4}|[A-Z]{2,4}|[A-Z][a-z’'-]+\s+[A-Z][a-z’'-]+)\s+"
    rf"{_ADVERB}(?:(?:co-)?[a-z]{{2,}}ed|{_IRREGULAR})\b"
)
# "AP contributed to data collection, BL to analysis": the verb is said once.
_SHARED_VERB = re.compile(
    rf"\s*{_ADVERB}((?:contributed|participated|assisted|helped|(?:was|were)\s+(?:involved|responsible|engaged))\s+"
    r"(to|in|with|for))\b"
)
_WITHOUT_VERB = re.compile(r"\s+(to|in|with|for)\s+(?=[a-z])")
_NEXT_IN_LINE = re.compile(r"(?:[,;]|\b(?:and|while|whereas))\s*$")
_NOBODY = re.compile(r"\b(?:neither|nor|no)\s+$", re.I)
_DID_NOT = re.compile(r"^(?:did|do|does|was|were|is|are|has|have|had)\s+not\b", re.I)
# A sentence of these says that the authors stand by the paper, not what they did for it.
_APPROVAL = re.compile(
    r"\bapprov(?:ed|e|al)\b|\bagreed?\b|(?<!were )\bread\b|\baccountable\b|\bcontributed\s+equally\b|\bequal(?:ly)?\s+contribut|"
    r"\bdeclare[sd]?\b|\bconsent(?:ed)?\b|\bshare[sd]?\s+(?:first|last|senior|joint|co-?)|\b(?:joint|co-?)\s*(?:first|senior|last)\b|"
    r"\bmeet\b|\bauthorship\b|\bin all these areas\b|\bresponsibility\s+for\s+the\s+(?:integrity|content|decision)|"
    r"\bthe\s+(?:final|submitted|published)\s+(?:version|manuscript|draft|paper|article)\b",
    re.I,
)
# ... unless it also says that they worked on it: "revised and approved the final version".
_WORK = re.compile(
    r"\b(?:wrote|writing|drafted|drafting|(?<!the )(?<!final )revised|revising|revision|edited|editing|designed|"
    r"analy[sz]ed|collected|performed|contributed\s+to)\b",
    re.I,
)
_CONTRIBUTION = re.compile(
    r"\b(?:wr[io]t|draft|revis|edit|design|conce|analy[sz]|collect|perform|conduct|supervis|develop|interpret|fund|review|"
    r"contribut|prepar|investigat|curat|visuali|method|software|recruit|acqui|screen|search|validat|implement|manag|"
    r"coordinat|administ|statistic|data|resource|material|sampl|experiment|literature|figure|input|provid|assist|help|"
    r"stud(?:y|ies)|suggest|advi[sc]|critical|overs|guid|comment|feedback|sequenc|measur|record|compil|imag|scor|coded|coding|"
    r"transcri|translat|synthesi|characteri|isolat|extract|purif|stain|scan|simulat|model|calculat|comput|program|formulat|"
    r"plan|organi|led\b)\w*",
    re.I,
)
# What somebody is or has is a role only with one of these words; what they did always is.
_STATE = re.compile(
    r"^(?:is|are|was|were|has|have|had)\b(?!\s+(?:been\s+)?(?:involved|responsible|engaged|in\s+charge)\b)",
    re.I,
)
# Not a contribution to the paper: what a declaration of interests or an address says of an author.
_INTEREST = re.compile(
    r"^(?:holds?|owns?|works?\s+(?:for|at)|serves?|reports|discloses?|disclosed)\b|\bcorresponding\s+author|\bcorrespondence\b|"
    r"\bdepartment\s+of\b|\be-?mail\b|\breceiv(?:ed|es)\b.*\bfrom\b|\bfees?\b|\bhonorari|\bemploye[er]|\bstock|\bconsultan|\badvisory\s+board|\bcompeting\b|"
    r"\bconflicts?\s+of\b|\bsupported\s+by\b|\bhttps?:",
    re.I,
)
# Work that names an approval: "obtained ethical approval".
_PERMIT = re.compile(
    r"\b(?:ethic\w*|IRB|institutional|regulatory|governance)(?:\s+(?:committee|review|board))*\s+approvals?\b",
    re.I,
)
_AND = re.compile(r"\s(?:and|&)\s+")
_GUARANTOR = re.compile(r"\bguarantors?\b", re.I)
_LONGEST_ROLE = 240
_LONGEST_SENTENCE = 900
_LONGEST_LINE = 12  # clauses that share one verb

# --- names ----------------------------------------------------------------------------------------

_LETTERS = re.compile(r"[^\W\d_]+")
_IN_NAME = re.compile(r"[.\s\-‐‑–'’]{0,3}")
_NAME_WORD = r"(?:[A-Z][\w’'.‐‑-]*|van|von|der|den|de|la|le|di|da|del|dos|al|el|bin|ibn|ter|ten)"
_NAME_LIKE = re.compile(rf"{_NAME_WORD}(?:\s+{_NAME_WORD}){{0,5}}")
# Names behind a colon or comma, up to where the text ends: ": EPM, " in ": EPM, MM and SK".
_STRANGERS = re.compile(rf"[:,]\s*(?>{_STRANGER}(?<!\s)\s*(?:,\s*(?:and\b\s*)?|\band\b\s*|&\s*))+$")
# Three or four initials as a member of a list.
_MORE_INITIALS = re.compile(r"(?:[A-Z]\.[\s-]?){3,4}|[A-Z]{3,4}(?![A-Za-z.-])")
_LIST_BEFORE = re.compile(r"(?:^|[(),:;.&]|\band)\s*$")
_LIST_AFTER = re.compile(r"\s*(?:[(),:;.&]|and\b|$)")
_ABBREVIATIONS = frozenset(
    {"DNA", "RNA", "PCR", "MRI", "EEG", "ECG", "EMG", "PET", "ICU", "USA", "WHO", "NIH", "IRB", "ROC",
     "SPSS"}
)  # fmt: skip
# Initials that are a usual abbreviation, and family names that are a usual word: an author only
# where the text can hold nothing but a name.
_ALSO_A_WORD = frozenset(
    {"CT", "MS", "US", "AI", "MR", "IT", "PC", "HR", "BP", "PT", "IV", "ML", "DL", "CI", "ID", "IQ", "OR", "QC",
     "PI", "VR", "AR", "UK", "EU", "ER", "ED", "IR", "UV", "TB", "PD", "AD", "GP", "HIV", "BMI", "NMR", "LC", "GC",
     "NGS", "SEM", "TEM", "XRD", "RCT", "CNN", "SVM", "MD"}
)  # fmt: skip
_USUAL_WORDS = frozenset(
    {"white", "black", "brown", "green", "gray", "grey", "may", "march", "young", "long", "short", "field", "fields",
     "case", "day", "price", "page", "hall", "hand", "head", "bone", "stone", "wood", "woods", "rice", "cook", "baker",
     "best", "power", "powers", "park", "parks", "hill", "bank", "banks", "bell", "ball", "love", "light", "child",
     "sample", "west", "east", "north", "south", "small", "little", "good", "strong", "sharp", "cross", "bridge",
     "rivers", "waters", "lake", "forest", "summer", "winter", "spring", "early", "marker", "law", "major", "close"}
)  # fmt: skip
_WORD_BEFORE = re.compile(r"(?:^|\s)(?!(?:and|by|authors?|of|with|from|under)\s)[a-z][a-z-]*\s+$")
_WORD_BEHIND = re.compile(
    rf"[-‐‑–]|\s+\d|\s+(?!(?:and|or|{_IRREGULAR})\b|{_ADVERB}(?:co-)?[a-z]{{2,}}ed\b)[a-z]{{2,}}"
)
_LIST_MEMBER = re.compile(r"[,(&]\s*$")
_SHORT_BEFORE = re.compile(r"(?:[(,:&]|\band)\s*$")
_SHORT_BEHIND = re.compile(r"\s*(?:[),;.&]|and\b|$)")
_NEXT_CAPITALS = re.compile(r"\s*(?:,|/|&|\band\b)\s*([A-Z]{2,5})\b")
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii"})
# A Chinese given name in one word ("Zijing"), with the first letter of its second syllable.
_SYLLABLE = (
    r"(?:[bpmf](?:ang|eng|ing|ian|iao|ai|an|ao|ei|en|ie|in|iu|ou|a|e|i|o|u)|"
    r"[dtnl](?:ang|eng|ing|ong|iang|ian|iao|uan|ai|an|ao|ei|en|ia|ie|in|iu|ou|ue|ui|un|uo|a|e|i|u)|"
    r"[gkh](?:ang|eng|ong|uai|uang|uan|ai|an|ao|ei|en|ou|ua|ui|un|uo|a|e|u)|"
    r"[jqx](?:iang|iong|ing|ian|iao|uan|ia|ie|in|iu|ue|un|i|u)|"
    r"(?:[zcs]h?|r)(?:ang|eng|ong|uai|uang|uan|ai|an|ao|ei|en|ou|ua|ui|un|uo|a|e|i|u)|"
    r"y(?:ang|ing|ong|uan|an|ao|in|ou|ue|un|a|e|i|u)|w(?:ang|eng|ai|an|ei|en|a|o|u))"
)
_TWO_SYLLABLES = re.compile(rf"{_SYLLABLE}(?=([a-z])){_SYLLABLE}", re.I)
_LONGEST_NAME = 9
_ALL = -1

_Mention = tuple[int, int, frozenset[int]]


@dataclass(frozen=True)
class _Names:
    """One list of names in the statement: where it stands, and who is in it."""

    start: int
    end: int
    mentions: tuple[frozenset[int], ...]


def parse_contributions(statement: str, authors: Sequence[tuple[str, str]]) -> dict[int, list[str]]:
    """The printed roles of each author: position in ``authors`` (given, family) -> roles."""
    text = unicodedata.normalize("NFC", " ".join((statement or "").split()))
    for _ in range(2):  # the heading, and the label the statement opens with
        text = _LABEL.sub("", text, count=1)
    text = _PRONOUN.sub(" and ", _ORCID.sub("", text[:_LONGEST_STATEMENT]))
    if not text or not authors:
        return {}
    lists = _name_lists(text, _told_apart(text, _mentions(text, authors)))
    if not lists:
        return {}
    roles: dict[int, list[str]] = defaultdict(list)
    entries = list(_entries(text, lists))
    order = _in_byline_order(text, entries, len(authors))
    for number, (names, items) in enumerate(entries):
        people: set[int] = set()
        for mention, times in Counter(names.mentions).items():
            if _ALL in mention:
                people |= set(range(len(authors)))
            elif len(mention) in (1, times):  # "YZ, AB, YZ" names both authors with these initials
                people |= mention
        people |= order.get(number, set())
        for person in people:
            roles[person].extend(item for item in items if item not in roles[person])
    return {person: found for person, found in sorted(roles.items()) if found}


def is_contribution_heading(header: str) -> bool:
    """Whether a section heading explicitly labels an author-contributions statement."""
    cleaned = " ".join((header or "").split()).strip(" .:-–—|")
    return bool(cleaned and _CONTRIBUTION_HEADING.fullmatch(cleaned))


def take_statement_sentences(sentences: Sequence[str]) -> str:
    """Join sentences of a contribution-headed section, stopping before unrelated labels."""
    parts: list[str] = []
    length = 0
    for text in sentences:
        if not text or not text.strip():
            continue
        if parts and (_OTHER_LABEL.match(text) or length > _LONGEST_STATEMENT):
            break
        parts.append(text)
        length += len(text)
    return " ".join(parts)


def find_statement(rows: Sequence[tuple[str, object]], *, explicit_only: bool = False) -> str:
    """The contributions statement printed behind a label inside another section, or ``""``.

    ``rows`` are the sentences of the paper in reading order, each with its section. The
    statement goes from its label to the next label, or to the end of the section. When
    ``explicit_only`` is true, only explicit author-contribution / CRediT labels trigger
    (excluding generic "Contributors" or bare "Conceptualization:" headers).
    """
    pattern = _EXPLICIT_RUN_IN if explicit_only else _RUN_IN
    for i, (text, section) in enumerate(rows):
        if not pattern.match(text):
            continue
        parts = [text]
        length = len(text)
        for later, its_section in rows[i + 1 :]:
            if its_section != section or _OTHER_LABEL.match(later) or length > _LONGEST_STATEMENT:
                break
            parts.append(later)
            length += len(later)
        return " ".join(parts)
    return ""


# --- finding the authors in the text ---------------------------------------------------------------


_LETTERS_OF_THEIR_OWN = str.maketrans("ıłŁøØđĐßæÆœŒ", "ilLoOdDsaAoO")


def _fold(text: str) -> str:
    """``text`` without accents, letter by letter, so that positions stay the same."""
    text = text.translate(_LETTERS_OF_THEIR_OWN)
    return "".join(unicodedata.normalize("NFKD", ch)[0] for ch in text)


class _Byline:
    """The authors, by every way a statement may print them.

    Each table maps a printed form to the authors it fits; one that fits several tells nobody.
    """

    def __init__(self, authors: Sequence[tuple[str, str]]) -> None:
        self.names: dict[str, set[int]] = defaultdict(set)  # lower case: "ana perez", "a perez"
        self.joined: dict[str, set[int]] = defaultdict(set)  # "shoheisuzuki" for Sho-hei Suzuki
        self.families: dict[str, set[int]] = defaultdict(set)
        self.short_families: dict[str, set[int]] = defaultdict(set)
        # By the first given name and by the last family name alone, to find a misprint in the other.
        self.given_word: dict[str, dict[int, str]] = defaultdict(dict)
        self.family_word: dict[str, dict[int, str]] = defaultdict(dict)
        # Without dots: "AP", "AMP", "GLdosSF".
        self.initials: dict[str, set[int]] = defaultdict(set)
        # First and last initial of the authors printed without a middle one: "AS" for "ALS".
        self.outer: dict[str, set[int]] = defaultdict(set)
        unusual: dict[str, set[int]] = defaultdict(set)
        syllables: dict[str, set[int]] = defaultdict(set)
        for number, (given, family) in enumerate(authors):
            first, last, capital = _name_words(given or "", family or "")
            if not last:
                continue
            for form in _full_names(first, last, capital):
                self.names[form].add(number)
            self.joined["".join([*first, *last]).lower()].add(number)
            if len("".join(last)) >= 3:
                self.families[" ".join(last).lower()].add(number)
            elif len(last) == 1 and last[0][0].isupper():
                self.short_families[last[0].capitalize()].add(number)  # "Li"
            if not first:
                continue
            self.given_word[first[0].lower()][number] = last[-1].lower()
            self.family_word[last[-1].lower()][number] = first[0].lower()
            for form in _initials(first, last, capital):
                self.initials[form].add(number)
            # Family name first ("AP" for "Pandiaraj A"), or the name somebody goes by ("EG" for
            # Mark Enrik Geissler).
            unusual[capital[0][0] + first[0][0]].add(number)
            for word in first:
                unusual[(word[0] + capital[0][0]).upper()].add(number)
            if len(first) == 1:
                self.outer[(first[0][0] + capital[0][0]).upper()].add(number)
                if two := _TWO_SYLLABLES.fullmatch(first[0]):
                    # "Z.J.L." for Zijing Liu
                    form = first[0][0] + two.group(1) + capital[0][0]
                    syllables[form.upper()].add(number)
        if len({n for fits in syllables.values() for n in fits}) >= 2:
            unusual.update(syllables)
        for form, fits in unusual.items():
            self.initials.setdefault(form, fits)

    def find(self, text: str, tokens: list[tuple[str, int, int]], i: int) -> tuple[int, set[int]]:
        """The longest name that begins with token ``i``: how many tokens, and whom it fits."""
        start = tokens[i][1]
        best, who = 0, set[int]()
        run: list[str] = []
        for size in range(1, min(_LONGEST_NAME, len(tokens) - i) + 1):
            if size > 1 and not _IN_NAME.fullmatch(
                text, tokens[i + size - 2][2], tokens[i + size - 1][1]
            ):
                break
            run.append(tokens[i + size - 1][0])
            spaced, solid = " ".join(run).lower(), "".join(run)
            found = self.names.get(spaced)
            if not found and (size > 1 or len(solid) >= 7):
                found = self.joined.get(solid.lower())
            if (
                not found
                and len(solid) <= 9
                and _whole_initials(text, start, tokens[i + size - 1][2])
            ):
                found = self.initials.get(solid)
            if not found and run[-1][0].isupper() and len(self.families.get(spaced, ())) == 1:
                found = self.families[spaced]
            if found and (run[0][0].isupper() or size > 1):
                best, who = size, found
        end = tokens[i + best - 1][2] if best else tokens[i][2]
        if best and self._is_doubtful(text, start, end):
            return 0, set()
        fits = self.short_families.get(text[start:end], ()) if not best else ()
        before = text[max(0, start - 8) : start]
        if len(fits) == 1 and _SHORT_BEFORE.search(before) and _SHORT_BEHIND.match(text, end):
            return 1, set(fits)
        return best, who

    def _is_doubtful(self, text: str, start: int, end: int) -> bool:
        """Whether "CT" or "White" may well be the word here and not the author."""
        printed = text[start:end]
        if printed not in _ALSO_A_WORD and printed.lower() not in _USUAL_WORDS:
            return False
        before = text[max(0, start - 24) : start]
        beside = _NEXT_CAPITALS.match(text, end)  # "CT and MRI"
        if beside and beside.group(1) in _ABBREVIATIONS and not _LIST_MEMBER.search(before):
            return not self.initials.get(beside.group(1))
        return bool(_WORD_BEFORE.search(before) or _WORD_BEHIND.match(text, end))

    def find_misprint(
        self, text: str, tokens: list[tuple[str, int, int]], i: int
    ) -> tuple[int, set[int]]:
        """A full name with one part spelled as in the byline and the other nearly so.

        "Mohammed Reyes" for Mohamed Reyes; how many tokens it has, and whom it fits."""
        for size in range(2, min(5, len(tokens) - i) + 1):
            last, begin, _ = tokens[i + size - 1]
            if not _IN_NAME.fullmatch(text, tokens[i + size - 2][2], begin):
                break
            given, family = tokens[i][0].lower(), last.lower()
            who = {n for n, word in self.given_word.get(given, {}).items() if _alike(word, family)}
            who |= {
                n for n, word in self.family_word.get(family, {}).items() if _alike(word, given)
            }
            if who:
                return size, who
        return 0, set()

    def find_outer(self, text: str, start: int) -> tuple[int, set[int]]:
        """Initials with a middle one that the byline does not have: where they end, and whom they fit.

        Only as a member of a list, and not a usual abbreviation: "MRI" may be Marta Ruiz, but
        "MRI data" is not.
        """
        m = _MORE_INITIALS.match(text, start)
        if not m or not _LIST_BEFORE.search(text[max(0, start - 12) : start]):
            return 0, set()
        letters = re.sub(r"[^A-Z]", "", m.group())
        after = _LIST_AFTER.match(text, m.end()) or _VERB.match(text, m.end())
        if letters in _ABBREVIATIONS or not after:
            return 0, set()
        return m.end(), self.outer.get(letters[0] + letters[-1], set())


def _alike(name: str, printed: str) -> bool:
    """Whether two long words differ by a letter or two: "Mohamed" and "Mohammed"."""
    return (
        min(len(name), len(printed)) >= 5
        and name[0] == printed[0]
        and SequenceMatcher(None, name, printed, autojunk=False).ratio() >= 0.85
    )


def _name_words(given: str, family: str) -> tuple[list[str], list[str], list[str]]:
    """The words of the given name, of the family name, and of that without "van", "dos", "Jr."."""
    first = _LETTERS.findall(_fold(given))
    if len(first) == 1 and 2 <= len(first[0]) <= 3 and first[0].isupper():
        first = list(first[0])  # "JM Smith" in the byline
    last = _LETTERS.findall(_fold(family))
    if not last:
        first, last = first[:-1], first[-1:]
    capital = [w for w in last if w[0].isupper() and w.lower() not in _SUFFIXES]
    return first, last, capital or last


def _full_names(first: list[str], last: list[str], capital: list[str]) -> set[str]:
    """ "ana maria perez", "ana perez", "ana m perez", "a m perez", "perez ana", in lower case."""
    if not first:
        return {" ".join(last).lower()}
    letters = [word[0] for word in first]
    firsts = [first, first[:1], [first[0], *letters[1:]], letters, letters[:1], ["".join(letters)]]
    # The name somebody goes by: "Enrik Geissler" for Mark Enrik Geissler.
    firsts += [first[k:] for k in range(1, len(first)) if len(first[k]) > 1]
    names = set()
    for lasts in (last, capital, capital[:1], capital[-1:]):
        for words in firsts:
            names.add(" ".join([*words, *lasts]).lower())
            names.add(" ".join([*lasts, *words]).lower())
    return names


def _initials(first: list[str], last: list[str], capital: list[str]) -> set[str]:
    """ "AMP", "AP" and "MP" for Ana Maria Pérez, with every way to print a compound name."""

    def in_full(words: list[str]) -> str:
        return "".join(word if word[0].islower() else word[0] for word in words)  # "dosSF"

    g = "".join(word[0] for word in first).upper()
    middle = [
        g[0] + "".join(part) for n in range(1, len(g) - 1) for part in combinations(g[1:4], n)
    ]
    starts = {g, g[0], in_full(first), "".join(w[0] for w in first if w[0].isupper()), *middle}
    f = "".join(word[0] for word in capital)
    ends = {"".join(word[0] for word in last), in_full(last), f, f[:1], f[-1:]}
    ends.add("".join(word[0] for word in last[: last.index(capital[0]) + 1]))  # "vD"
    ends |= {end.upper() for end in ends}
    if not capital[0].isupper():
        ends.add("".join(ch for ch in capital[0] if ch.isupper()))  # "OB" for OBrien
        if mac := re.match(r"Ma?c[A-Z]", capital[0]):
            ends.add(mac.group())  # "McK" for McKay
    forms = {start + end for start in starts for end in ends if start and end}
    # "MehÇ", "FMo": more than the first letter, to tell two authors apart.
    for a in range(1, 5):
        for b in range(1, 5):
            if a + b > 2:
                forms.add(first[0][:a].capitalize() + capital[0][:b].capitalize())
    return {form for form in forms if len(form) >= 2}


def _mentions(text: str, authors: Sequence[tuple[str, str]]) -> list[_Mention]:
    """Every place where an author is named, with the authors the printed form fits."""
    byline = _Byline(authors)
    folded = _fold(text)
    tokens = [(m.group(), m.start(), m.end()) for m in _LETTERS.finditer(folded)]
    phrases = _phrases(text, len(authors))
    out: list[_Mention] = []
    i = 0
    while i < len(tokens):
        start = tokens[i][1]
        if start in phrases:
            meant = phrases[start]
            end = meant[-1][1]
        else:
            size, who = byline.find(folded, tokens, i)
            if not size and tokens[i][0][0].isupper():
                size, who = byline.find_misprint(folded, tokens, i)
            end = tokens[i + size - 1][2] if size else 0
            last = tokens[i + size - 1][0].lower() if size else ""
            if text[end : end + 1] == "." and (len(last) == 1 or last in _SUFFIXES):
                end += 1
            if not size:
                end, who = byline.find_outer(folded, start)
            meant = [(start, end, frozenset(who))] if who else []
        out.extend(meant)
        i += 1
        while meant and i < len(tokens) and tokens[i][1] < end:
            i += 1
    return out


def _phrases(text: str, count: int) -> dict[int, list[_Mention]]:
    """ "All authors", "Authors 1 and 2" and, of a paper with one author, "the author", by place."""
    found = {
        m.start(): [(m.start(), m.end(), frozenset({_ALL}))] for m in _ALL_AUTHORS.finditer(text)
    }
    if count == 1:
        for m in _THE_AUTHOR.finditer(text):
            found[m.start()] = [(m.start(), m.end(), frozenset({0}))]
    for m in _NUMBERED.finditer(text):
        places = [
            (m.start() + n.start(), m.start() + n.end(), frozenset({int(n.group()) - 1}))
            for n in re.finditer(r"\d+", m.group())
        ]
        if all(0 <= place < count for _, _, who in places for place in who):
            found[m.start()] = [(m.start(), *places[0][1:]), *places[1:]]
    return found


def _whole_initials(text: str, start: int, end: int) -> bool:
    """Whether the initials end where the match does: not "J.L." in "J.L.W." or "A-K" in "A-KE"."""
    if start >= 2 and text[start - 1] in ".-‐‑–" and text[start - 2].isalpha():
        return False
    return not re.match(r"[.\-‐‑–]{1,2}[A-Za-z]", text[end : end + 3])


def _told_apart(text: str, mentions: list[_Mention]) -> list[_Mention]:
    """Settle initials that fit several authors but one when the others go by other initials.

    "J.S." is Jo Stein in a statement that prints Jan Frei-Stamm as "J.F-S.".
    """
    short = [not re.search(r"[a-z]{3}", text[start:end]) for start, end, _ in mentions]
    others = {
        n
        for (_, _, who), s in zip(mentions, short, strict=True)
        if s and len(who) == 1
        for n in who
    }
    return [
        (start, end, who - others if s and len(who) > 1 and len(who - others) == 1 else who)
        for (start, end, who), s in zip(mentions, short, strict=True)
    ]


def _name_lists(text: str, mentions: list[_Mention]) -> list[_Names]:
    """Mentions that follow each other as one list: "A.P., B.L. and C.D."."""
    lists: list[_Names] = []
    for k, (start, end, who) in enumerate(mentions):
        last = lists[-1] if lists else None
        gap = text[last.end : start] if last else ""
        # A clause of its own: "... was written by A.P. and all authors commented on it", "...
        # supervision, A.P.; B.L. and C.D. contributed equally".
        apart = (_ALL in who or ";" in gap) and _VERB.match(text, _list_end(text, mentions, k))
        if last and not apart and _ALL not in last.mentions[-1] and _joins(gap):
            lists[-1] = _Names(last.start, end, (*last.mentions, who))
        else:
            lists.append(_Names(start, end, (who,)))
    # "A.B., CD EF": a comma is missing, unless the second name opens a sentence.
    merged: list[_Names] = []
    for names in lists:
        last = merged[-1] if merged else None
        if (
            last
            and text[last.end : names.start].isspace()
            and _ALL not in last.mentions[-1] | names.mentions[0]
            and (
                re.search(r"(?:^|[.;])\s*$", text[max(0, last.start - 4) : last.start])
                or (text[last.end - 1] != "." and not _VERB.match(text, names.end))
            )
        ):
            merged[-1] = _Names(last.start, names.end, last.mentions + names.mentions)
        else:
            merged.append(names)
    return merged


def _list_end(text: str, mentions: list[_Mention], k: int) -> int:
    """Where the names from mention ``k`` on end, up to the next semicolon."""
    end = mentions[k][1]
    for start, stop, _ in mentions[k + 1 :]:
        gap = text[end:start]
        if ";" in gap or not _joins(gap):
            break
        end = stop
    return end


def _joins(gap: str) -> bool:
    """Whether ``gap`` only separates two names, or holds names the byline does not have."""
    gap = _BESIDE_NAME.sub(" ", gap)
    if not gap.strip():
        return False
    if _BETWEEN.fullmatch(gap):
        return True
    if ":" in gap or _TERM.search(gap) or not re.match(r"\s*(?:,|and\b|&)", gap):
        return False
    parts = [part.strip() for part in re.split(r",|\band\b|&", gap)]
    return all(not part or _NAME_LIKE.fullmatch(part) for part in parts)


# --- the roles of each list ------------------------------------------------------------------------


def _entries(text: str, lists: list[_Names]) -> Iterator[tuple[_Names, list[str]]]:
    """Each list of names with the roles printed for it."""
    around = [
        (
            text[lists[k - 1].end if k else 0 : names.start],
            text[names.end : lists[k + 1].start if k + 1 < len(lists) else len(text)],
        )
        for k, names in enumerate(lists)
    ]
    bare = [_bare_label(*sides) for sides in around]
    if sum(map(bool, bare)) < max(3, 0.6 * len(lists)):
        bare = [None] * len(lists)
    ahead = sum(bool(label) or _role_before(b) for label, (b, _) in zip(bare, around, strict=True))
    role_first = ahead > sum(_role_behind(after) for _, after in around)
    for k, (names, (before, after)) in enumerate(zip(lists, around, strict=True)):
        if _COLON.match(after) or re.match(r"\s*\(\s*(?=[^()]*\))", after) and _in_brackets(after):
            yield names, _items(_in_brackets(after) or after[after.find(":") + 1 :])
            continue
        if not role_first and (m := _STRANGER_COLON.match(after)) and not _TERM.search(m.group()):
            yield names, _items(after[m.end() :])
            continue
        key = _key(before, role_first, bool(re.match(r"\s*\)", after))) or bare[k]
        if key:
            if _is_role(key, named=True):
                yield names, _items(key) if _only_terms(key) else [key]
            continue
        if not role_first and (
            _TERM.match(after, _skip(after)) or re.match(r"\s+[–—-]\s+[A-Za-z]", after)
        ):
            yield names, _items(after)
            continue
        passive = _passive(before)
        if _NOBODY.search(before) or (not passive and _NOT_SUBJECT.search(before)):
            continue
        predicate = _predicate(text, lists, k)
        subject = names
        if passive and predicate and len(names.mentions) > 1:
            # "The draft was written by A.P. and B.L. revised it."
            subject = _Names(names.start, names.end, names.mentions[-1:])
            names = _Names(names.start, names.end, names.mentions[:-1])
        if passive and _is_role(passive):
            yield names, [passive]
        if predicate and (not passive or subject is not names):
            yield subject, _clauses(predicate)


def _bare_label(before: str, after: str) -> str | None:
    """ "data gathering" in "; data gathering A.P., B.L.;": no mark between the role and the names."""
    if not re.match(r"\s*(?:[;.,]|$)", after) or _NOT_SUBJECT.search(before):
        return None
    label = re.split(r"[;.]\s", before[-2 * _LONGEST_ROLE :])[-1].strip(" ,")
    return label if re.fullmatch(r"(?=.*[a-z]{3})[A-Za-z][\w ,/&-]{2,60}", label) else None


def _role_before(before: str) -> bool:
    """ "Software: ", "Software, " or "Study design – " in front of the names."""
    if re.search(r":\s*$|\w\s+[–—-]\s*$", before):
        return True
    return _only_terms(_last_sentence(before[-2 * _LONGEST_ROLE :]).strip(" ,.–—-("))


def _role_behind(after: str) -> bool:
    """ ": Software", ", Software" or " – study design" behind the names."""
    return bool(
        _COLON.match(after)
        or re.match(r"\s+[–—-]\s+[A-Za-z]", after)
        or _TERM.match(after, _skip(after))
        or _in_brackets(after)
    )


def _passive(before: str) -> str | None:
    """What the names behind "by" did: "The first draft was written", or "revised"."""
    said = _last_sentence(before)
    if len(said) > 2 * _LONGEST_ROLE:
        return None
    if short := _SHORT_PASSIVE.search(said):
        return short.group(1) or short.group(2)
    if (re.match(r",|and\b", said) or _VERB.match(" " + said)) and (own := _by_clause(said)):
        return own[1]
    whole = _PASSIVE.match(said)
    return re.sub(r"^(?:and\s+)?(?:was|were)\s+", "", whole.group(1).strip()) if whole else None


def _by_clause(said: str) -> tuple[int, str] | None:
    """The last clause of a sentence that ends in "by": where it begins, and what was done.

    "the data were analysed" in "designed the study and the data were analysed by".
    """
    by = _BY_END.search(said)
    if not by:
        return None
    body = said[: by.start()]
    if that := _THAT_WAS.search(body):
        return that.start(), body[that.end() :].strip()
    for cut in _NEXT_CLAUSE.finditer(body):
        clause = body[cut.end() :]
        if _BEING.search(clause) and not _FINITE.match(clause):
            return cut.start(), clause.strip()
    return None


def _skip(after: str) -> int:
    m = re.match(r"\s*[,–—-]?\s*", after)
    return m.end() if m else 0


def _in_brackets(after: str) -> str | None:
    """ "(Conceptualization, Software)" behind a name: what the brackets hold, when it is roles."""
    m = re.match(r"\s*\(([^()]{4,300})\)", after)
    return m.group(1) if m and _TERM.search(m.group(1)) else None


def _last_sentence(before: str) -> str:
    if re.search(r"[.!?]\s*$", before):
        return ""
    ends = [m.end() for m in _SENTENCE_END.finditer(before)]
    cut = max(ends, default=0)
    semicolon = before.rfind(";")
    return before[max(cut, semicolon + 1) :].strip()


def _key(before: str, role_first: bool, closed: bool) -> str | None:
    """The role a list of names stands behind: "Software: ", "; software, ", "Data analysis ("."""
    phrase = _ENTRY_NUMBER.sub("", _last_sentence(before)[-2 * _LONGEST_ROLE :].lstrip(" ,;"))
    # The list may open with names the byline does not have: "Software: EPM, MM and SK".
    stranger = _STRANGERS.search(phrase)
    if stranger and (phrase[: stranger.start() + 1].endswith(":") or role_first):
        phrase = phrase[: stranger.start() + 1]
    if closed and phrase.endswith("("):
        return phrase[:-1].strip(" .,;:)–—-") or None
    if phrase.endswith(":"):
        phrase = phrase[:-1].strip()
        phrase = phrase.rsplit(": ", 1)[-1]  # "The authors confirm contribution as follows: ..."
        # "... Ben Li Financial support:" with a name in front that the byline does not have
        terms = list(_TERM.finditer(phrase))
        front = phrase[: terms[0].start()].strip(" ,.&") if terms else ""
        if " " in front and _NAME_LIKE.fullmatch(front):
            phrase = phrase[terms[0].start() :]
        return phrase.strip(" .,;–—-") or None if len(phrase) <= _LONGEST_ROLE else None
    if role_first and re.search(r"\w\s+[–—-]$", phrase):  # "Study design – A.P., B.L."
        return phrase.strip(" .,;–—-") if len(phrase) <= _LONGEST_ROLE else None
    if role_first:
        bare = phrase.strip(" ,.–—-(")
        if bare.lower().endswith(" by"):
            bare = bare[:-3].strip(" ,")
        if _only_terms(bare):
            return bare
    return None


def _only_terms(phrase: str) -> bool:
    """Whether a phrase holds CRediT terms and nothing else: "Software and validation (lead)"."""
    rest = _TERM.sub("", _DEGREE.sub("", phrase))
    return bool(_TERM.search(phrase)) and not re.search(
        r"[A-Za-z]{3,}", re.sub(r"\band\b|\bpreparation\b", "", rest, flags=re.I)
    )


def _items(text: str) -> list[str]:
    """The roles of a list: "Data curation, Writing – review & editing (lead)." one by one."""
    body = text.lstrip(" ):,–—-")
    # The list ends with its sentence, unless the next one opens with a role again.
    for m in _SENTENCE_END.finditer(body):
        if not _TERM.match(body, m.end()):
            body = body[: m.start()]
            break
    cuts = [0]
    terms = [(m.start(), m.end()) for m in _TERM.finditer(body)]
    depth = 0
    joined = 0
    for i, ch in enumerate(body):
        depth += (ch == "(") - (ch == ")")
        if depth > 0 or any(a <= i < b for a, b in terms):
            continue
        if ch in ",;" or (ch == "." and i + 1 < len(body)):
            cuts += [i, i + 1]
        elif i >= joined and (link := _AND.match(body, i)) and _TERM.match(body, link.end()):
            cuts += [i, link.end()]
            joined = link.end()
    cuts.append(len(body))
    out: list[str] = []
    for a, b in zip(cuts[::2], cuts[1::2], strict=True):
        item = re.sub(r"^(?:and|&)(?:\s+|$)", "", body[a:b].strip(" .,;:–—-"))
        if re.match(r"[^:]{2,60}:\s", item) and not _TERM.match(item):
            break  # the entry of somebody the byline does not have
        if re.fullmatch(r"none|n/?a|not applicable|nil", item, re.I):
            continue
        if 3 <= len(item) <= _LONGEST_ROLE and item not in out and _is_role(item, named=True):
            out.append(item)
    return out


def _is_role(said: str, *, named: bool = False) -> bool:
    """Whether ``said`` is work on the paper, not that somebody stands by it.

    ``named``: it stands in a list of roles, so it need not hold one of the usual words.
    """
    if _GUARANTOR.search(said):
        return True
    stands_by = _APPROVAL.search(_PERMIT.sub("", said)) and not _WORK.search(said)
    if _INTEREST.search(said) or stands_by or _DID_NOT.match(said):
        return False
    return named or bool(_CONTRIBUTION.search(said))


def _predicate(text: str, lists: list[_Names], k: int) -> str | None:
    """What a sentence says that its subject, list ``k``, did."""
    start = lists[k].end
    if others := _OTHERS.match(text, start):
        start = others.end() - 1
    verb = ""
    if not _VERB.match(text, start):
        verb = _said_once(text, lists, k)
        own = _WITHOUT_VERB.match(text, start)
        if not verb or not own:
            return None
        start = own.end() - 1
    shared = bool(verb or _SHARED_VERB.match(text, start))
    end = len(text)
    stop = _SENTENCE_END.search(text, start)
    if stop:
        end = stop.start()
    semicolon = text.find(";", start, end)
    if semicolon >= 0:
        end = semicolon
    for later in lists[k + 1 :]:
        if later.start >= end:
            break
        gap = text[start : later.start]
        if not _NOT_SUBJECT.search(gap) and (
            _VERB.match(text, later.end)
            or (shared and _NEXT_IN_LINE.search(gap) and _WITHOUT_VERB.match(text, later.end))
        ):
            end = later.start  # "AP designed the study, BL collected the data"
            break
        if own_clause := _by_clause(gap):
            end = start + own_clause[0]  # "AP designed the study and the data were analysed by BL"
            break
    for other in _SOMEBODY_ELSE.finditer(text, start, end):
        if other["who"] not in _ABBREVIATIONS | _ALSO_A_WORD:
            end = other.start()
            break
    said = _BESIDE_NAME.sub("", text[start:end])
    said = re.sub(r"(?:[\s,]+(?:and|while|whereas|which|but))?[\s,.;]*$", "", said).strip(" ,")
    if not said or len(said) > _LONGEST_SENTENCE:
        return None
    if verb:
        said = f"{verb} {said}"
    if re.search(r"\bin all these areas\b", said, re.I):
        return None  # "made a significant contribution ..., whether that is in the conception, ..."
    return said


def _said_once(text: str, lists: list[_Names], k: int) -> str:
    """The verb that stands only behind the first name: "AP contributed to data collection, BL to analysis"."""
    own = _WITHOUT_VERB.match(text, lists[k].end)
    first = max(0, k - _LONGEST_LINE)
    for earlier, later in zip(
        reversed(lists[first:k]), reversed(lists[first + 1 : k + 1]), strict=True
    ):
        gap = text[earlier.end : later.start]
        if not own or not _NEXT_IN_LINE.search(gap) or _SENTENCE_END.search(gap):
            return ""
        if shared := _SHARED_VERB.match(text, earlier.end):
            return shared.group(1) if shared.group(2) == own.group(1) else ""
        if not _WITHOUT_VERB.match(text, earlier.end):
            return ""
    return ""


def _clauses(said: str) -> list[str]:
    """ "wrote the first draft and revised it" as two roles; "conceived and designed it" as one."""
    # What follows is what they agreed to: "... that any questions are investigated and resolved".
    said = re.split(r"[,\s]+(?:and\s+)?agreed?\s+(?:to|with|on|that)\b", said, maxsplit=1)[0]
    parts: list[str] = []
    start = 0
    for m in _CLAUSE.finditer(said):
        if len(said[start : m.start()].split()) >= 3:
            parts.append(said[start : m.start()])
            start = m.end()
    parts.append(said[start:])
    roles = [re.sub(r"^(?:all|both|each)\s+", "", part.strip(" ,.;")) for part in parts]
    return [r for r in roles if _is_role(r, named=" " in r and not _STATE.match(r))]


def _in_byline_order(
    text: str, entries: list[tuple[_Names, list[str]]], count: int
) -> dict[int, set[int]]:
    """Whom initials mean that fit two authors, when the entries follow the byline.

    "JW: Software. AB: Methodology. JW: Supervision." with the authors Jan Wit, Ann Bo and Jo Wu:
    every author has one entry, in the order of the byline.
    """
    single = [
        names.mentions[0] if len(names.mentions) == 1 else frozenset() for names, _ in entries
    ]
    if len(entries) != count or not all(
        k in who and _role_behind(text[names.end : names.end + 2 * _LONGEST_ROLE])
        for k, (who, (names, _)) in enumerate(zip(single, entries, strict=True))
    ):
        return {}
    return {k: {k} for k, who in enumerate(single) if len(who) > 1}

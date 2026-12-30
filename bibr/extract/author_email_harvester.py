"""Corresponding-author email harvester.

Bridges parsed PaperContents to LLM-extracted authors: finds explicit
"Corresponding author:" anchors in the OCR'd text, promotes the matching
author's ``corresponding`` flag, and attaches the anchored email. Explicitly
named entries can occur throughout the paper. Proximity matching stays
within the selected front matter.

Previously inline methods on MetadataExtractor; moved here as a
self-contained class so the harvesting logic can be tested without
spinning up the full extractor.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from bisect import bisect_left, bisect_right
from functools import lru_cache, partial
from itertools import islice, product, takewhile
from types import SimpleNamespace
from typing import TYPE_CHECKING

from bibr.extract.affiliation_rules import _UNIT, _names_org

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bibr.models import PaperAuthor
    from bibr.paper_contents import PaperContents

logger = logging.getLogger(__name__)

# Email pattern — covers most ASCII addresses; rejects bare-domain mentions, and the start of an
# address that is cut off ("a.kell@med.uni-west.").
_EMAIL_RE = re.compile(r"\b([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})\b(?!-\w)")
# One domain shared by several local parts, as LaTeX bylines print it: "{alice, bob}@uni.edu".
_BRACED_EMAILS_RE = re.compile(
    r"\{\s*([\w.+-]+(?:\s*[,;|]\s*[\w.+-]+)*)\s*\}\s*@\s*([\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,})\b"
)


_KNOWN_WRAPPED_TLDS = frozenset(
    {
        "ac",
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "cn",
        "co",
        "com",
        "cz",
        "de",
        "dk",
        "edu",
        "es",
        "eu",
        "fi",
        "fr",
        "gov",
        "gr",
        "hk",
        "ie",
        "il",
        "in",
        "int",
        "ir",
        "it",
        "jp",
        "kr",
        "mil",
        "mo",
        "mx",
        "my",
        "net",
        "nl",
        "no",
        "nz",
        "org",
        "pl",
        "pt",
        "ro",
        "ru",
        "se",
        "sg",
        "th",
        "tr",
        "tw",
        "uk",
        "us",
        "vn",
        "za",
    }
)
_PROSE_AMBIGUOUS_TLDS = frozenset(
    {"at", "be", "in", "it", "my", "no", "us", "de", "es", "se", "il"}
)
# Start a wrap repair only once per possible local part. Otherwise every
# dot in a long row of initials starts another scan to the end of the row.
_MAIL_LOCAL = r"(?<![\w.+-])[\w.+-]+@"
# The ending can have two parts: "jdoe@west. ac.uk".
_SPACE_WRAPPED_TLD_RE = re.compile(
    rf"({_MAIL_LOCAL}[\w.-]+\.)[ \t]+"
    r"((?:(?:ac|co|com|edu|gov|net|org)\.)?[a-z]{2,3})"
    r"(?=$|\.(?:$|\s)|[\s,;)\]}])"
)
_STANDALONE_EMAIL_LINE_RE = re.compile(r"^\s*[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\s*$")
_NON_CORR_STAR_NOTE_RE = re.compile(
    r"[*\u2217\u204e]\s*(?:these authors|equal(?:ly)?\s+contribut|co-?first|"
    r"deceased|present address|current address)",
    re.IGNORECASE,
)

# An equal-contribution note without a mark of its own ("† These authors ..."): a star in
# the byline may belong to it.
_UNMARKED_EQUAL_NOTE_RE = re.compile(
    r"^(?!\s*[†‡§¶‖#^\d]).*?(?:\bcontribut\w+\s+equally|\bequal(?:ly)?\s+contribut"
    r"|\b(?:co-?|joint\s+|shared?\s+)first\b)",
    re.IGNORECASE | re.MULTILINE,
)


# Who "contributed equally" is not whom to write to: "... contributed equally: Ada Kell, Bo J.
# Moss. ✉e-mail: x@y.org", "Ada Kell and Bo Moss contributed equally to this work. email: x@y.org".
_EQUAL_NAMES_RE = re.compile(
    r"(?:(?!contributed\b)[^\W\d_][\w.'’-]*+[\s,&]++){1,80}+contributed\s+equally\b"
    r"(?:[^:@.]{0,60}:(?:[^@:✉*∗⁎.]|(?<=\b[A-Z])\.|(?<!\b[A-Z])\.(?=\w))*+)?"
)


def _without_equal_names(text: str) -> str:
    return _EQUAL_NAMES_RE.sub(" ", text) if "contributed" in text else text


def _repair_wrapped_emails(text: str) -> str:
    """Rejoin emails split across a line wrap, space-after-dot TLD wrap, or soft-hyphen."""
    if "@" not in text:
        return text
    if "\ufffe" in text:
        text = re.sub(rf"({_MAIL_LOCAL}[\w.-]*)\ufffe([\w.-]+)", r"\1-\2", text)
    # A line break may have become a space during sentence assembly. Before
    # the @, insist on an email label so "Dr. lee@..." stays two words.
    text = re.sub(
        r"((?i:\be-?mail(?:\s+address)?\s*:\s*)[a-z][\w.+-]+[.+-])\s+([\w.+-]+@)",
        r"\1\2",
        text,
    )
    text = re.sub(rf"({_MAIL_LOCAL})\s+([\w.-]+\.[A-Za-z]{{2,}})\b", r"\1\2", text)
    if "\n" in text or "\r" in text:
        text = re.sub(
            rf"({_MAIL_LOCAL}[\w.-]*[.-])[ \t]*\r?\n[ \t]*"
            r"([A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Za-z]{2,})\b",
            r"\1\2",
            text,
        )

    def _join_tld(m: re.Match[str]) -> str:
        prefix = m.group(1)
        tld = m.group(2)
        if "." in tld:
            return f"{prefix}{tld}"
        if tld not in _KNOWN_WRAPPED_TLDS:
            return m.group(0)
        # If the prefix before the space already ends with a known country/gTLD
        # followed by a sentence-ending dot ("foo@uni.fr. il est"), do not glue
        # the next sentence's first word onto the email address.
        domain_labels = prefix.split("@", 1)[1].rstrip(".").split(".")
        if (
            len(domain_labels) >= 2
            and domain_labels[-1].lower() in _KNOWN_WRAPPED_TLDS
            and len(domain_labels[-1]) == 2
            and tld in _PROSE_AMBIGUOUS_TLDS
        ):
            return m.group(0)
        if tld in _PROSE_AMBIGUOUS_TLDS:
            after = text[m.end() :]
            # Do not join an English word like ". in our study" unless terminated by punctuation/end.
            if re.match(r"^[ \t]+[a-z]", after):
                return m.group(0)
        return f"{prefix}{tld}"

    if ". " in text or ".\t" in text:
        text = _SPACE_WRAPPED_TLD_RE.sub(_join_tld, text)
    return text


def _with_drawn_envelopes(sentences: list, contents) -> list:
    """*sentences*, with the envelopes that the page draws printed as the character.

    See ``bibr.ocr.envelope_icons``.
    """
    marked = {
        email.lower()
        for region in getattr(contents, "region_summaries", None) or []
        if region.envelope
        for email in _EMAIL_RE.findall(_repair_wrapped_emails(region.content or ""))
    }

    def drawn(text: str) -> bool:
        return any(m[1].lower() in marked for m in _EMAIL_RE.finditer(_repair_wrapped_emails(text)))

    return [
        SimpleNamespace(
            text=f"✉ {s.text}",
            section_id=s.section_id,
            page_number=getattr(s, "page_number", None),
        )
        if marked and s.text and drawn(s.text)
        else s
        for s in sentences
    ]


def _with_contact_headings(
    paper: PaperContents, front_matter: PaperContents, scoped: list
) -> tuple[list, set[int]]:
    """All rows of the *paper*, and which of them are in its *front_matter*.

    A heading that opens a contact block ("Correspondence to Ada Kell; a.kell@x.org") or holds an
    address is a row in front of those of its section. The *scoped* rows can hold more than the
    paper's text.
    """
    from bibr.extract.contact_block import opens_contact_block

    ids = {getattr(s, "text_id", id(s)) for s in scoped}
    known = {getattr(s, "text_id", id(s)) for s in paper.sentences}
    rows = [
        *paper.sentences,
        *(s for s in scoped if getattr(s, "text_id", id(s)) not in known),
    ]
    first: dict[int, int] = {}
    for n, row in enumerate(rows):
        if row.section_id is not None:
            first.setdefault(row.section_id, n)
    headings: dict[int, list] = {}
    for section in paper.sections:
        text = f"{section.header}\n"
        if "@" in text or opens_contact_block(text):
            later = (n for known_id, n in first.items() if known_id > section.section_id)
            at = first.get(section.section_id, min(later, default=len(rows)))
            page = next((p.page_no for p in getattr(section, "provenance", None) or ()), None)
            row = SimpleNamespace(text=text, section_id=section.section_id, page_number=page)
            headings.setdefault(at, []).append(row)
    selected = {section.section_id for section in front_matter.sections}
    merged: list = []
    front: set[int] = set()
    for n in range(len(rows) + 1):
        for heading in headings.get(n, ()):
            if heading.section_id in selected:
                front.add(len(merged))
            merged.append(heading)
        if n < len(rows):
            if getattr(rows[n], "text_id", id(rows[n])) in ids:
                front.add(len(merged))
            merged.append(rows[n])
    return merged, front


def _expand_braced_emails(sentences: list) -> list:
    """*sentences*, with wrapped emails rejoined and braced address lists expanded."""

    def expand(m: re.Match) -> str:
        return ", ".join(f"{local}@{m.group(2)}" for local in re.split(r"\s*[,;|]\s*", m.group(1)))

    out = []
    # Leave an all-author address directory to the named-footnote pass,
    # which reads the unmodified document and verifies each printed name.
    texts = without_email_directory([s.text or "" for s in sentences])
    for sent, text in zip(sentences, texts, strict=True):
        repaired = _repair_wrapped_emails(text)
        if "}" in repaired and "@" in repaired:
            repaired = _BRACED_EMAILS_RE.sub(expand, repaired)
        if repaired != sent.text:
            sent = SimpleNamespace(
                text=repaired,
                section_id=sent.section_id,
                page_number=getattr(sent, "page_number", None),
            )
        out.append(sent)
    return out


# Anchors that indicate a "Corresponding Author" footer (vs. a plain byline
# listing every author's email).  Used to gate the corresponding=True
# promotion — without this gate, papers like "Attention Is All You Need"
# (8 authors all listing name@google.com in the byline) would have every
# author flagged as corresponding.
_CORRESPONDING_MARKER_RE = re.compile(
    # corresponding, correspondence; "Letters have several correspondences" is no contact
    r"\bcorrespond(?!s\b|ed\b|ingly\b|ences\b(?!\s*[:*]|\s+(?:to|concerning|should)\b))"
    r"|✉"  # envelope glyph
    # Taylor & Francis page-1 correspondence footer: "CONTACT Jane Doe jane@uni.edu ..."
    # Kept strictly uppercase and line-anchored so prose ("contact us") never fires.
    r"|(?:^|[\r\n])\s*[\W\d_]*(?-i:CONTACT)\b"
    # GLM-OCR misread of envelope at line start; line-anchored so biochemical
    # units in prose ("10 pg IFN-gamma", "5 pg DNA") never match.
    r"|(?:^|[\r\n])\s*(?i:pg)\s+(?-i:(?=[A-Z]))",
    re.IGNORECASE,
)


def has_correspondence_cue(text: str | None) -> bool:
    """Whether *text* carries an explicit correspondence or ``CONTACT`` anchor."""
    return bool(text and _CORRESPONDING_MARKER_RE.search(text))


def correspondence_note(text: str) -> str:
    """Keep earlier byline addresses out of a merged '* Correspondence: …' note."""
    if "@" in text and (cue := re.search(r"[*∗⁎]\s*correspondence\s*:", text, re.I)):
        before = text[: cue.start()]
        if "@" in before and "@" in text[cue.end() :] and not has_correspondence_cue(before):
            return text[cue.start() :]
    return text


# Window of adjacent sentences to consider when matching an email to an
# author name — the "Corresponding Author: <Name> ... E-mail: <addr>" line
# is often emitted as two separate sentences by the segmenter.
_EMAIL_NAME_WINDOW = 3
# The address of a list, without an e-mail: "2 East Institute, Oslo", "bUniversité, Lyon".
_LISTED_ADDRESS_RE = re.compile(r"\s*(?:\d{1,2}|[a-z])[.)]?\s*(?=[^\W\d_a-zß-ÿ])[^@,]*,[^@]*")


def _reading_steps(sentences: list) -> list[int]:
    """How far down each row is printed; the addresses of one list share a step.

    A byline and its contact line are close to each other however many addresses stand
    between them.
    """
    steps: list[int] = []
    list_above = None
    for sentence in sentences:
        listed = _LISTED_ADDRESS_RE.fullmatch(sentence.text or "") is not None
        paragraph = getattr(sentence, "paragraph_id", None) if listed else None
        goes_on = paragraph is not None and paragraph == list_above
        steps.append(steps[-1] + (not goes_on) if steps else 0)
        list_above = paragraph
    return steps


def _rows_near(steps: list[int], row: int) -> range:
    """The rows within :data:`_EMAIL_NAME_WINDOW` steps of *row*."""
    return range(
        bisect_left(steps, steps[row] - _EMAIL_NAME_WINDOW),
        bisect_right(steps, steps[row] + _EMAIL_NAME_WINDOW),
    )


def _drop_filled_author(
    authors_by_family: dict[str, list[PaperAuthor]],
    family: str,
    author: PaperAuthor,
) -> None:
    """Retire one filled author, keeping any same-surname co-authors eligible."""
    group = authors_by_family.get(family)
    if group is None:
        return
    remaining = [a for a in group if a is not author]
    if remaining:
        authors_by_family[family] = remaining
    else:
        del authors_by_family[family]


def _given_name_affinity(given: str | None, local_compact: str) -> int:
    """Evidence that an email local part belongs to *this* given name.

    Used only to separate co-authors who share a surname, where the surname
    itself cannot discriminate. A full given name inside the local part
    ("jane.smith") is strong; a leading initial ("jsmith") is weak.
    """
    tokens = [
        token
        for spelling in _letter_spellings(given)
        for token in re.findall(r"[a-z0-9]+", spelling)
    ]
    if not tokens or not local_compact:
        return 0
    if any(len(token) >= 3 and token in local_compact for token in tokens):
        return 2
    return 1 if local_compact.startswith(tokens[0][0]) else 0


def _email_name_affinity(given: str | None, family: str | None, local_compact: str) -> bool:
    """Whether an email local part plausibly names the author.

    Gates the email assignment itself (not just the corresponding flag): a
    surname or given-name token (3+ chars) inside the local part, or the
    local part inside such a token. Covers 'jane.doe' for Doe, 'yxiangmind'
    for Xiang-Min Yang, and diminutives like 'bathri' for Bathrinath.
    Without this gate any nearby unrelated address (editorial office, lab,
    journal) is handed to whoever is still emailless, and the author's real
    marker-anchored address is then blocked.
    """
    if not local_compact or len(local_compact) < 3:
        return False
    for name in (given or "", family or ""):
        # Accents folded first: the bare letters of "Šimić" are "imi", which
        # turns up in unrelated addresses.
        for spelling in _letter_spellings(name):
            for token in re.findall(r"[a-z0-9]+", spelling):
                if len(token) >= 3 and (token in local_compact or local_compact in token):
                    return True
    # A 2-letter family name (Li, Wu, He) cannot match by containment — it
    # would hit any address — but as the address's leading letters ('lixh@'
    # for Xiaohong Li) it still names the author. Given names stay at 3+
    # chars: a 2-letter given token ('Yu' in Yu-Zhong) prefix-matches far too
    # often and breaks same-surname disambiguation.
    return any(
        len(family_compact) == 2 and local_compact.startswith(family_compact)
        for family_compact in _folds(family)
    )


@lru_cache(maxsize=4096)
def _long_words(name: str | None) -> tuple[frozenset[str], ...]:
    """The words of *name* with three letters or more, for each way to spell it in ASCII."""
    return tuple(
        frozenset(word for word in re.findall(r"[a-z]+", spelling) if len(word) >= 3)
        for spelling in _letter_spellings(name)
    )


def _words_in_address(name: str | None, local_compact: str) -> list[str]:
    """The words of *name*, three letters or more, that stand in an email local part."""
    found = ([word for word in words if word in local_compact] for words in _long_words(name))
    return max(found, key=lambda words: sum(map(len, words)))


def _letters_spelled(given: str | None, family: str | None, local_compact: str) -> int:
    """How many letters of an email local part an author's names spell."""
    return sum(len(w) for name in (given, family) for w in _words_in_address(name, local_compact))


def is_a_second_address(
    local_compact: str, names: Iterable[tuple[str | None, str | None, bool]]
) -> bool:
    """Whether an address spells an author who has one already, and better than any other.

    *names* holds the given name and the family name of each author and whether they have an
    address. A word of the family name with four letters or more must be in this one: shorter
    ones stand in addresses by chance ("lin" in "caroline"). An author without an address who
    fits as well may own it.
    """
    names = list(names)
    held = max(
        (
            _letters_spelled(given, family, local_compact)
            for given, family, has_address in names
            if has_address and any(len(w) >= 4 for w in _words_in_address(family, local_compact))
        ),
        default=0,
    )
    return held > 0 and not any(
        _letters_spelled(given, family, local_compact) >= held
        for given, family, has_address in names
        if not has_address
    )


# --- name-paired e-mails -------------------------------------------------------
# Elsevier prints the corresponding author's address in a page footnote, paired
# with the name in parentheses: "E-mail address: x@y.org (J.K. Okafor)." or
# "E-mail addresses: a@y.org (A. Lindqvist), b@z.org (B. Okafor)." The pairing is explicit,
# so it is matched against the author list by surname and initials, which makes
# the footnote safe to read wherever it landed (it usually sits outside the
# front-matter block and is often typed as a footnote or even a references section).
_EMAIL_LABEL_RE = re.compile(r"\be[-\u2010\u2011]?\s?mail(?:\s+address(?:es)?)?\s*:", re.IGNORECASE)
_NAMED_EMAIL_RE = re.compile(_EMAIL_RE.pattern + r"\s*\(\s*([^()@;:]{3,70}?)\s*\)")
# A "Corresponding author(s)" / "Correspondence" / envelope phrase that OPENS a line or
# sentence, as a footnote marker does ("* Corresponding author at: ..."). Anchoring it keeps
# body prose ("multiple correspondence analysis ... (e-mail: x@y.org (H.K. Tan))") out, and
# "Correspondence" counts only as a label: followed by ":" or "*", or by "to", "concerning"
# or "should" ("Correspondence between the two raters was high" is prose).
_CORRESPONDENCE_PHRASE_RE = re.compile(
    r"^[\W\d_]*(?:(?:co-?)?corresponding\s+authors?(?:hip)?\b"
    r"|(?-i:CONTACT)\b"
    r"|(?:author\s+for\s+|for\s+|address(?:\s+for)?\s+)?correspondence"
    r"(?=\s*[:*]|\s+(?:to|concerning|should)\b)|✉)",
    re.IGNORECASE | re.MULTILINE,
)
# Explicit correspondence cue prefixed with a star ("*Correspondence:",
# "*CORRESPONDENCE", "*For correspondence:") — ties byline stars to
# corresponding authors even when the footnote email has no surname match.
_STAR_CORRESPONDENCE_CUE_RE = re.compile(
    r"^[\s]*(?:\\\(\s*\^\s*\{\s*\*\s*\}\s*\\\)|[*∗⁎])\s*"
    r"(?:(?:co-?)?corresponding\s+authors?\b|(?:for\s+)?correspondence\b)",
    re.IGNORECASE | re.MULTILINE,
)
# Parenthetical author initials directly after an email, as PLOS and eLife print:
# "jndoe@uni.es (JND)" or "qdu@uni.edu.cn (QD)".
_INITIALS_AFTER_EMAIL_RE = re.compile(r"^\s*\(\s*([A-Z](?:\.?[\s\-]?[A-Z]){1,4}\.?)\s*\)")
# Back-matter correspondence statement (Nature Communications & similar):
# "Correspondence and requests for materials should be addressed to Anne C. Ferguson-Smith."
_BACK_MATTER_ADDRESSED_RE = re.compile(
    r"\b(?:correspondence(?:\s+and\s+requests\s+for\s+materials?)?\s+(?:should|may)\s+be\s+addressed\s+to"
    r"|address\s+correspondence\s+to)\s+(.+)",
    re.IGNORECASE,
)
_RECIPIENT_SPLIT_RE = re.compile(
    r"(?:\s*[,;|]\s*(?:(?:and|or|&)\s+)?|\s+(?:and|or|&)\s+)", re.IGNORECASE
)
_DOTTED_RECIPIENT_RE = re.compile(r"(?:[A-Z]\.\s*[-–]?\s*){1,5}[A-Z]")
_CORRESPONDING_HEADING_RE = re.compile(r"\s*corresponding\s+authors?\s*[:.]?\s*", re.I)
# A label with nothing behind it but the name it introduces: "Correspondence",
# "CORRESPONDING AUTHOR: Ada Kell".
_CONTACT_LABEL_RE = re.compile(
    r"[\W\d_]*(?:(?:co-?)?corresponding\s+author|correspondence)"
    r"(?:\s*:\s*(?P<name>[^\d@:]{3,80})|\s*[:.]?\s*)",
    re.IGNORECASE,
)
# An entry of the journal's own staff, and the address of an office: neither is an author's.
_EDITOR_RE = re.compile(r"\b(?:edit(?:or|ed\s+by)|review(?:er|ed\s+by))\b", re.IGNORECASE)
_OFFICE_ADDRESS_RE = re.compile(
    r"(?:^|[._-])(?:editors?|editorial|office|journals?|info|contact|enquiries|support|admin"
    r"|permissions?|reprints?)(?:[._-]|$)",
    re.IGNORECASE,
)
_MAX_ROWS_BELOW_THE_SOLE_AUTHOR = 4  # department, university, town
# What can stand with a sole author's address: "Mail: a@x.org, Phone: +49 000, ORCID 0000-...".
_BESIDE_AN_ADDRESS_RE = re.compile(
    r"\b(?:(?:e-?\s?)?mail|tel(?:ephone)?|phone|fax|orcid(?:\s+id)?)\b|https?://orcid\.org/"
    r"|(?:\d{4}-){3}\d{3}[\dX]|[\W\d_]",
    re.IGNORECASE,
)
_CONTACT_WORD_RE = re.compile(r"\b(?:e-?\s?mail|tel(?:ephone)?|phone|fax)\b", re.IGNORECASE)
_CORRESPONDENCE_WORD_FOLLOW_RE = re.compile(r"correspond", re.IGNORECASE)
_PLURAL_CORRESPONDENCE_RE = re.compile(
    r"^[\W\d_]*(?:co-?)?corresponding\s+authors\b", re.IGNORECASE | re.MULTILINE
)
_AUTHOR_LIST_HEADING_RE = re.compile(
    r"^\s*(?:authors?(?:\s+and\s+affiliations?)?|author\s+information)\s*[:.]?\s*$",
    re.I,
)
_STAR_AUTHOR_LINE_RE = re.compile(r"^\s*[*∗⁎]\s*(?=[A-ZÀ-Þ])")
_MARVOSYM_ENVELOPE_RE = re.compile(
    r"(?:^|[\r\n])\s*B\s+([A-Z][a-zà-ÿ]{1,25}(?:\s+[A-Z][\w'.-]*){1,4})\b"
)
_SHARED_CORRESPONDENCE_RE = re.compile(r"\bshares?\s+corresponding\s+authorship\b", re.I)
_NON_CORR_DECLARATION_RE = re.compile(
    r"^\s*[\W\d_]*(?:funding|acknowledg?ments?|competing\s+interests?|conflicts?\s+of\s+interest|"
    r"ethics(?:\s+(?:approval|statement))?|author\s+contributions?|data\s+availability|"
    r"supplementary|financial\s+support|disclosure|declarations?|publisher'?s?\s+note)\b\s*[:.]?",
    re.IGNORECASE,
)
_SOLE_AUTHOR_CUE_RE = re.compile(
    r"\b(?:co-?)?corresponding\s+author\b|^\s*(?:[*∗⁎✉]\s*)?correspondence\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_NAME_TITLES = frozenset(
    {"prof", "professor", "dr", "mr", "mrs", "ms", "miss", "assoc", "assist", "phd", "md"}
    | {"profs", "drs", "messrs", "mss"}
)
# Lower-case surname particles; a printed "H. de Vries" must not read as initials H, D.
_NAME_PARTICLES = frozenset(
    {"de", "den", "der", "des", "di", "da", "del", "della", "dos", "das", "du", "la", "le"}
    | {"ter", "ten", "van", "von"}
)


def email_directory_prefix(text: str) -> str | None:
    """Return the text before a complete, labelled list of 'address (printed name)' pairs."""
    count = text.count("@")
    if (
        count > 1
        and (label := _EMAIL_LABEL_RE.search(text))
        and len(_NAMED_EMAIL_RE.findall(text, label.end())) == count
    ):
        return text[: label.start()]
    return None


def without_email_directory(texts: list[str]) -> list[str]:
    """A sole '* Corresponding author' cue does not apply to a directory of named addresses."""
    if not any(t.count("@") > 1 for t in texts):
        return texts
    cues = [i for i, t in enumerate(texts) for _ in _CORRESPONDING_MARKER_RE.finditer(t)]
    if len(cues) != 1 or not re.match(r"\s*[*∗⁎]\s*corresponding\s+author\b", texts[cues[0]], re.I):
        return texts
    for i in range(cues[0], min(cues[0] + 2, len(texts))):
        if (prefix := email_directory_prefix(texts[i])) is not None:
            return [*texts[:i], prefix, *texts[i + 1 :]]
    return texts


def printed_contact(text: str, *, under_heading: bool = False) -> tuple[str, str] | None:
    """One labelled correspondence entry, to be verified against a complete byline name."""
    if "@" not in text:
        return None
    if not under_heading:
        cue = _CORRESPONDENCE_PHRASE_RE.match(text)
        if not cue:
            return None
        text = re.sub(r"^\s*(?:to\b)?\s*[:*]?\s*", "", text[cue.end() :], flags=re.I)
    text = _repair_wrapped_emails(text)
    emails = list(_EMAIL_RE.finditer(text))
    if len(emails) != 1:
        return None
    before = text[: emails[0].start()].strip().rstrip(" (,;")
    if label := _EMAIL_LABEL_RE.search(before):
        if label.end() != len(before):
            return None
        before = re.split(r"\s+[−–—-]\s+|[,;]", before[: label.start()], maxsplit=1)[0]
    name = re.sub(r"^(?:Dr|Prof)\.?\s+", "", before, flags=re.I).strip()
    return (name, emails[0][1]) if len(name.split()) >= 2 else None


# Letters NFKD leaves whole, spelled as addresses spell them ("Bræin" -> "braein").
_FOLD_EXTRA = str.maketrans(
    {"ł": "l", "ı": "i", "ø": "o", "đ": "d", "ð": "d", "æ": "ae", "œ": "oe", "þ": "th"}
)


def _fold_letters(text: str | None) -> str:
    """Lower-case and accent-free ("Šimić-Dvořák" -> "simic-dvorak")."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    base = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return base.casefold().translate(_FOLD_EXTRA)


def _fold(text: str | None) -> str:
    """Lower-case, accent-free, letters and digits only ("Al-Tammemi" -> "altammemi")."""
    return re.sub(r"[\W_]+", "", _fold_letters(text))


# German, Danish and Norwegian addresses often spell these letters out
# ("Müller" -> "mueller", "Kierkegård" -> "kierkegaard"); folding alone gives
# "muller". A name matches an address in either spelling.
_SPELLED_OUT = str.maketrans(
    {"ä": "ae", "ö": "oe", "ü": "ue", "å": "aa", "ø": "oe", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}
    | {"Å": "Aa", "Ø": "Oe"}
)


@lru_cache(maxsize=8192)
def _letter_spellings(text: str | None) -> tuple[str, ...]:
    """:func:`_fold_letters` of *text*, and of it with umlauts and ø/å spelled out."""
    folded = _fold_letters(text)
    spelled = _fold_letters(unicodedata.normalize("NFC", text or "").translate(_SPELLED_OUT))
    return (folded,) if spelled == folded else (folded, spelled)


def _folds(text: str | None) -> tuple[str, ...]:
    """:func:`_fold` of each of *text*'s :func:`_letter_spellings`."""
    return tuple(re.sub(r"[\W_]+", "", spelling) for spelling in _letter_spellings(text))


def _initials(tokens: list[str]) -> list[str]:
    """Initials of given-name tokens: "H.-K." -> H, K; "HK" -> H, K; "Hong-Kwan" -> H, K."""
    out: list[str] = []
    for token in tokens:
        for raw in re.split(r"[\s.\-\u2010-\u2015]+", token):
            part = _fold(raw)
            if not part or raw in _NAME_PARTICLES:
                continue
            # "HK" is two initials, "Hong" is one given name.
            out.extend(part if raw.isupper() and len(part) <= 3 else part[0])
    return out


def _initials_compatible(left: list[str], right: list[str]) -> bool:
    """The first initial must agree; later ones are compared only when both sides have them."""
    if not left or not right or left[0] != right[0]:
        return False
    if len(left) >= 2 and len(right) >= 2:
        return left[: min(len(left), len(right))] == right[: min(len(left), len(right))]
    return True


def _given_tokens(given: str | None) -> list[str]:
    return [t for t in (given or "").split() if _fold(t)]


def _strip_titles(tokens: list[str]) -> list[str]:
    return [t for t in tokens if _fold(t) not in _NAME_TITLES]


def _index_authors_by_family(authors: list[PaperAuthor]) -> dict[str, list]:
    """Folded family name -> [(author, given-name initials)], built once per paper."""
    index: dict[str, list] = {}
    for author in authors:
        family = _fold(author.family)
        if len(family) >= 2:
            index.setdefault(family, []).append((author, _initials(_given_tokens(author.given))))
    return index


def _authors_named(name: str, index: dict[str, list]) -> list[PaperAuthor]:
    """The authors a printed "Initials Surname" (or "Given Surname") names.

    The surname is the trailing run of tokens whose folded text equals an author's
    family name (so "van der Berg" works whether or not the extractor kept the
    particle in the family name); everything before it must be initial-compatible
    with that author's given name.
    """
    tokens = _strip_titles(name.replace("\r", " ").replace("\n", " ").split())
    fits: list[PaperAuthor] = []
    for k in range(1, len(tokens)):
        entries = index.get(_fold("".join(tokens[k:])))
        if not entries:
            continue
        printed = _initials(tokens[:k])
        for author, initials in entries:
            if _initials_compatible(printed, initials) and all(author is not f for f in fits):
                fits.append(author)
    return fits


# --- a bare corresponding marker next to an address -----------------------------
# Many journals mark the corresponding author with a glyph and no word: "* E-mail: a@x.org;
# c@y.org" (the star stands for "corresponding"). The reading only flags an author who already
# holds the address (see _flag_from_marker_glyphs); it never attaches or moves an address.
_GLYPH = r"(?:\\\(\s*\^\s*\{\s*\*\s*\}\s*\\\)|[*∗⁎✉])"  # * ∗ ⁎ ✉ and LaTeX ^{*}
# An address, optionally followed by the initials PLOS prints after it: "a@x.org (AB)".
_ITEM = _EMAIL_RE.pattern + r"(?:\s*\(\s*(?:[A-Z]\.?[\s\-]?){2,4}\s*\))?"
_ITEM_RE = re.compile(_ITEM)
# The glyph directly followed by an address list (an "E-mail:" label may sit between).
_BARE_LIST_RE = re.compile(
    r"(?:^|(?<=[\s.;:,]))"
    + _GLYPH
    + r"\s*(?i:e-?\s?mail(?:\s+address(?:es)?)?\s*:?\s*)?"
    + _ITEM
    + r"(?:\s*(?:[;,]|\band\b)\s*"
    + _ITEM
    + r")*"
)
# The same where the page draws the envelope: "this work. email: a@x.org; b@y.org".
_MARKED_ADDRESSES_RE = re.compile(
    rf"(?:{_GLYPH}\s*(?i:e-?mails?\s*:?\s*)?|(?<![\w-])(?i:e-?mails?)\s*:\s*)"
    rf"{_ITEM}(?:\s*(?:[;,]|\band\b)\s*{_ITEM})*"
)
# A footnote symbol that follows the star in a series (* † ‡ § ¶ ‖) directly before an address:
# the star is then only the first of the series, not "corresponding".
_SERIES_ADDRESS_RE = re.compile(
    r"(?:^|(?<=[\s.;:,]))(?:[†‡§¶‖]|\\\(\s*\^\s*\{\s*\\d?dagger\s*\}\s*\\\))"
    r"\s*(?i:e-?\s?mail(?:\s+address(?:es)?)?\s*:?\s*)?" + _EMAIL_RE.pattern
)
_STAR_RE = re.compile(r"[*∗⁎]")
# A byline star can follow comma-separated affiliation keys ("Tan a,b,*").
_BYLINE_MARKS_RE = re.compile(r"[\W\d_]*(?:(?:[a-z]\s*,\s*)+[*∗⁎][\W\d_]*)?")
_WORD_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
# The ORCID badge text a PLOS byline prints glued to the surname: "SmithID1" -> "Smith1".
_ORCID_BADGE_RE = re.compile(r"(?<=[^\W\d_])ID(?=\d)")


def _names_another_author(owner: PaperAuthor, email: str, authors: list[PaperAuthor]) -> bool:
    """Whether the address's local part spells another author but not its holder."""
    local_compact = re.sub(r"[^a-z0-9]", "", email.split("@", 1)[0].lower())
    if _email_name_affinity(owner.given, owner.family, local_compact):
        return False
    return any(
        a is not owner and _email_name_affinity(a.given, a.family, local_compact) for a in authors
    )


def _spells(author: PaperAuthor, email: str) -> bool:
    """Whether the address's local part holds a name of *author* or opens with their initials."""
    local = email.split("@", 1)[0].lower()
    opening = re.split(r"[^a-z]", local, maxsplit=1)[0].upper()
    return opening in _author_initial_codes(author) or _email_name_affinity(
        author.given, author.family, re.sub(r"[^a-z0-9]", "", local)
    )


def _is_nothing_but(author: PaperAuthor, email: str) -> bool:
    """Whether the local part is all of it the author's name: "ada.kell2", "kella", "abk"."""
    local = re.sub(r"[^a-z]", "", email.split("@", 1)[0].lower())
    for given_name, family_name in product(
        _letter_spellings(author.given), _letter_spellings(author.family)
    ):
        given, family = (re.findall(r"[a-z]+", name) for name in (given_name, family_name))
        if not given or not family:
            continue
        initials = "".join(word[0] for word in given)
        if len(local) > 2 and local == initials + "".join(word[0] for word in family):
            return True
        # "amir.kell" of Amir Kell-Moss, but not "jande" of Jan de Vries.
        families = {"".join(family), family[-1], *(name for name in family[:1] if len(name) > 3)}
        for g, f in product({"".join(given), given[0], initials, initials[0]}, families):
            if local in (g + f, f + g):
                return True
    return False


def whose_address(email: str, authors: list[PaperAuthor]) -> PaperAuthor | None:
    """The one author an address spells. "khansen" is Kim Hansen, though it holds "Hans" too."""
    for fits in (_is_nothing_but, _spells):
        if owners := [author for author in authors if fits(author, email)]:
            return owners[0] if len(owners) == 1 else None
    return None


def _can_belong_to(author: PaperAuthor, email: str, authors: list[PaperAuthor]) -> bool:
    """Whether an address printed with *author*'s name spells no co-author and is no office's."""
    return not (
        _names_another_author(author, email, authors)
        or _OFFICE_ADDRESS_RE.search(email.split("@", 1)[0])
    )


def _is_contact_detail(row: str) -> bool:
    """Whether a row below a name, up to its address, prints an institution or only numbers."""
    before = _EMAIL_RE.split(_repair_wrapped_emails(row), maxsplit=1)[0]
    before = _CONTACT_WORD_RE.sub(" ", before).strip()
    return not any(map(str.isalpha, before)) or _names_org(before) or bool(_UNIT.search(before))


def _is_line_of_a_postal_address(row: str) -> bool:
    """Whether a row can be a street, a town or a country ("19 Bay Street, West Leeds")."""
    words = re.findall(r"\w+", row)
    return len(words) <= 8 and all(len(word) <= 3 or not word[0].islower() for word in words)


def _are_contact_details(rows: list[str]) -> bool:
    """Whether the rows below a name, up to its address, only say where to reach it.

    Street, town and country can be lines of their own below the institution.
    """
    institution = False
    for row in rows:
        if _is_contact_detail(row):
            institution = institution or _names_org(row)
        elif not (institution and _is_line_of_a_postal_address(row)):
            return False
    return True


def _is_starred_note_of(author: PaperAuthor, note: str, authors: list[PaperAuthor]) -> bool:
    """Whether a note is a star, this author's full name and their addresses, nothing else.

    "* Ada Kell a.kell@x.org; adakell@y.org" is one person with two addresses. An address
    that another author holds, or that spells another author, makes it a list of people.
    """
    rest = _EMAIL_LABEL_RE.sub(" ", _EMAIL_RE.sub(" ", note))
    if not (
        author.given
        and _STAR_AUTHOR_LINE_RE.match(note)
        and _fold(rest) == _fold(f"{author.given} {author.family}")
    ):
        return False
    held = {a.email.lower() for a in authors if a.email and a is not author}
    return not any(
        m.group(1).lower() in held or _names_another_author(author, m.group(1), authors)
        for m in _EMAIL_RE.finditer(note)
    )


def _author_initial_codes(author: PaperAuthor) -> set[str]:
    """Plausible uppercase initialisms for *author* (e.g. Jorge N Domínguez -> JND, JD)."""
    given_inits = _initials(_given_tokens(author.given))
    fam_tokens = [t for t in re.split(r"[\s.\-\u2010-\u2015]+", author.family or "") if _fold(t)]
    if not given_inits or not fam_tokens:
        return set()
    fam_inits = [_fold(t)[0] for t in fam_tokens if _fold(t)]
    if not fam_inits:
        return set()
    codes = {
        "".join(given_inits + fam_inits),
        given_inits[0] + "".join(fam_inits),
        "".join(given_inits) + fam_inits[-1],
        given_inits[0] + fam_inits[-1],
    }
    return {c.upper() for c in codes if len(c) >= 2}


def _match_unique_by_initials(code_raw: str, authors: list[PaperAuthor]) -> PaperAuthor | None:
    """Return the unique author whose initialisms contain *code_raw*, else None."""
    code = re.sub(r"[^A-Z]", "", code_raw.upper())
    if len(code) < 2:
        return None
    matches = [a for a in authors if code in _author_initial_codes(a)]
    return matches[0] if len(matches) == 1 else None


def _starred_byline_authors(sentences: list, index: dict[str, list]) -> list[PaperAuthor]:
    """Authors marked with a ``*`` after their surname in address-free byline sentences.

    Unlike :func:`_byline_stars` (used as a negative guard in ``_flag_from_marker_glyphs``),
    this positively identifies starred authors, disambiguating shared surnames (e.g.
    ``Xinyi Li1, ..., Yifan Li6*``) from the given name immediately preceding the surname,
    and ignores a ``*`` that opens a following ``*Correspondence:`` footnote.
    """
    chosen: list[PaperAuthor] = []
    seen_ids: set[int] = set()
    for sent in sentences:
        text = sent.text or ""
        if "@" in text or not _STAR_RE.search(text):
            continue
        cleaned = _ORCID_BADGE_RE.sub("", text)
        cue_m = _CORRESPONDENCE_PHRASE_RE.search(cleaned)
        scan_limit = cue_m.start() if cue_m is not None else len(cleaned)
        if scan_limit == 0:
            continue
        for word in _WORD_RE.finditer(cleaned):
            if word.start() >= scan_limit:
                break
            entries = index.get(_fold(word.group()), [])
            if not entries:
                continue
            after_match = _BYLINE_MARKS_RE.match(cleaned, word.end())
            after = after_match.group() if after_match else ""
            if not _STAR_RE.search(after):
                continue
            # Do not mistake a following "*Correspondence:" footnote glued after
            # the last author's affiliation digits for a star on that author.
            tail = cleaned[after_match.end() :] if after_match else ""
            if _CORRESPONDENCE_WORD_FOLLOW_RE.match(tail):
                # Only counts if the star is glued before whitespace/newline, not right before "Correspondence".
                star_idx = _STAR_RE.search(after).start()  # type: ignore[union-attr]
                if not after[star_idx + 1 :].strip() and any(
                    ch in after[:star_idx] for ch in ("\n", "\r", " ")
                ):
                    continue
            if len(entries) == 1:
                author = entries[0][0]
            else:
                # Disambiguate shared surnames by the given-name segment
                # immediately preceding this surname (do not cross comma/digit
                # boundaries into an earlier author's name).
                segment = re.split(
                    r"[,;\n\r\d]+|\band\b|&",
                    cleaned[: word.start()],
                    flags=re.IGNORECASE,
                )[-1]
                before_words = _WORD_RE.findall(segment)[-3:]
                if not before_words:
                    continue
                before_folds = {_fold(w) for w in before_words if _fold(w)}
                before_inits = _initials(before_words)
                fits: list[PaperAuthor] = []
                for cand, cand_inits in entries:
                    g_folds = {_fold(t) for t in _given_tokens(cand.given) if len(_fold(t)) >= 2}
                    if g_folds & before_folds or (
                        before_inits
                        and cand_inits
                        and _initials_compatible(before_inits[-len(cand_inits) :], cand_inits)
                    ):
                        fits.append(cand)
                if len(fits) != 1:
                    continue
                author = fits[0]
            if id(author) not in seen_ids:
                seen_ids.add(id(author))
                chosen.append(author)
    return chosen


def _authors_named_in_text(text: str, index: dict[str, list]) -> list[PaperAuthor]:
    """Find every author explicitly named (given/initials + surname) inside *text*."""
    cleaned = _EMAIL_RE.sub(" ", text or "")
    cleaned = _ORCID_BADGE_RE.sub("", cleaned)
    word_matches = list(_WORD_RE.finditer(cleaned))
    if not word_matches:
        return []
    found: list[PaperAuthor] = []
    seen_ids: set[int] = set()
    n = len(word_matches)
    for i in range(n):
        # Try 1..3-word surnames (covers "Ferguson-Smith", "van der Berg").
        for span_len in (3, 2, 1):
            if i + span_len > n:
                continue
            fam_key = _fold("".join(word_matches[i + k].group() for k in range(span_len)))
            entries = index.get(fam_key)
            if not entries:
                continue
            # Require at least one preceding given-name/initial token matching the author.
            prev_words = _strip_titles([word_matches[j].group() for j in range(max(0, i - 4), i)])
            if not prev_words:
                continue
            prev_folds = {_fold(w) for w in prev_words if len(_fold(w)) >= 2}
            prev_inits = _initials(prev_words)
            fits: list[PaperAuthor] = []
            for cand, cand_inits in entries:
                g_tokens = [_fold(t) for t in _given_tokens(cand.given) if _fold(t)]
                full_match = any(len(gt) >= 2 and gt in prev_folds for gt in g_tokens)
                init_match = bool(
                    prev_inits
                    and cand_inits
                    and (
                        _initials_compatible(prev_inits[-len(cand_inits) :], cand_inits)
                        or _initials_compatible(prev_inits[-1:], cand_inits)
                    )
                )
                if full_match or (init_match and len(entries) == 1):
                    fits.append(cand)
            if len(fits) == 1 and id(fits[0]) not in seen_ids:
                seen_ids.add(id(fits[0]))
                found.append(fits[0])
                break
    return found


def _byline_stars(sentences: list, index: dict[str, list]) -> tuple[set[int], set[int]]:
    """(ids of authors a star follows, ids of authors named without one) in address-free sentences.

    An author is read from a word that is exactly their surname; a name the extraction ran
    together ("AliceLee") or a surname shared by two authors is skipped, so the caller can
    only act on authors it positively saw without a star.
    """
    starred: set[int] = set()
    seen: set[int] = set()
    for sent in sentences:
        text = sent.text or ""
        if "@" in text or not _STAR_RE.search(text):
            continue
        text = _ORCID_BADGE_RE.sub("", text)
        for word in _WORD_RE.finditer(text):
            entries = index.get(_fold(word.group()), [])
            if len(entries) != 1:
                continue
            author = entries[0][0]
            seen.add(id(author))
            # the run of non-letters right after the surname: "1,*," or "\\(^{1,*}\\)" or " "
            after = _BYLINE_MARKS_RE.match(text, word.end())
            if after and _STAR_RE.search(after.group()):
                starred.add(id(author))
    return starred, seen - starred


class AuthorEmailHarvester:
    """Promote corresponding authors and attach their emails.

    Operates on a ``PaperContents`` (read-only) and a mutable list of
    ``PaperAuthor`` (modified in place).
    """

    def __init__(self, contents: PaperContents, document: PaperContents | None = None):
        """``contents`` is what the extractor scoped to the selected front-matter block.

        ``document`` is the whole paper. Explicitly named footnotes and
        back-matter correspondence statements can sit outside that block.
        The proximity rules stay scoped.
        """
        self.contents = contents
        self._document = document if document is not None else contents

    @staticmethod
    def demote_implausible_flags(authors: list[PaperAuthor]) -> None:
        """If every author in a multi-author paper is flagged corresponding,
        treat the LLM's response as untrustworthy and demote them all.

        This is the backstop for papers where every author lists their email
        in the byline (e.g. arXiv-style "Attention Is All You Need" with 8
        @google.com addresses). Without this, every author gets promoted to
        corresponding=True. We pick a 3-author threshold because 1-2 author
        papers commonly do have all authors listed as co-corresponding.

        Mutates ``authors`` in place. ``harvest`` runs after this and will
        re-promote any author with an explicit anchor in the body text.
        """
        if len(authors) < 3:
            return
        if not all(a.corresponding for a in authors):
            return
        for a in authors:
            a.corresponding = False
        logger.info(
            "Demoted %d implausibly all-corresponding author flags from LLM extraction",
            len(authors),
        )

    @staticmethod
    def _marker_sentence_emails(sentences: list, *, flags_only: bool = False) -> set[str]:
        """Emails printed on a sentence that itself carries the corresponding marker.

        When such explicit pairings exist ('* Correspondence: x@y.org' — the MDPI
        house style), they exhaustively name the corresponding authors. The other
        byline emails sit within the proximity window of that line and must NOT be
        promoted from mere closeness.
        """
        out: set[str] = set()
        for sent in sentences:
            if "@" in sent.text and _CORRESPONDING_MARKER_RE.search(sent.text):
                # Preserve email assignment for earlier affiliation entries,
                # but only the addresses after the label earn the flag.
                text = correspondence_note(sent.text) if flags_only else sent.text
                out.update(m[1].lower() for m in _EMAIL_RE.finditer(text))
        return out

    def _sole_author_correspondence_cue(self) -> bool:
        """Whether any scoped or later non-reference section/sentence cues correspondence."""
        from bibr.paper_contents import CanonicalSection

        sections = getattr(self._document, "sections", None) or ()
        ref_sids = {s.section_id for s in sections if s.section_type == CanonicalSection.REFERENCES}
        scoped_sids = {s.section_id for s in (getattr(self.contents, "sections", None) or ())}
        front = min(
            (page for s in self.contents.sentences if (page := getattr(s, "page_number", None))),
            default=1,
        )
        for sec in sections:
            if sec.section_id in ref_sids:
                continue
            later_sec = (getattr(sec, "page_number", None) or 0) > front
            if sec.section_id not in scoped_sids and not later_sec:
                continue
            header = (getattr(sec, "header", "") or "").strip()
            if header and (
                _CORRESPONDING_HEADING_RE.fullmatch(header)
                or re.fullmatch(r"correspondence\s*[:.]?", header, re.I)
            ):
                return True
        for sent in self._printed_rows():
            txt = sent.text or ""
            if _NON_CORR_STAR_NOTE_RE.search(txt):
                continue
            if _CORRESPONDENCE_PHRASE_RE.search(txt) or _SOLE_AUTHOR_CUE_RE.search(txt):
                return True
        return False

    @staticmethod
    def _promote_sole_author(authors: list[PaperAuthor]) -> None:
        """A sole author with a contact email is the de-facto corresponding author."""
        if len(authors) == 1 and authors[0].email and not authors[0].corresponding:
            authors[0].corresponding = True
            logger.info("Promoted sole author to corresponding=True (has contact email)")

    def harvest(self, authors: list[PaperAuthor]) -> None:
        """Backfill ``email`` / ``corresponding`` from explicit author footers.

        The block that prints names beside addresses is read first and decides
        (:mod:`bibr.extract.contact_block`): who is corresponding, and which address is whose.
        The rules below read what it leaves open, row by row.

        Many psych-journal PDFs print a "Corresponding Author:" footer that
        names the author and gives their email — but the LLM metadata pass
        rarely surfaces those emails into ``PaperAuthor.email``.  This pass
        scans body sentences for email patterns and assigns each email to
        the best-matching author within a small window of surrounding
        sentences.

        Selection algorithm per email:
          1. Skip if the email is already claimed by another author.
          2. Rank candidates by (sentence distance, -surname-affinity), then
             assign only an explicitly marker-paired address, one whose local
             part names the author, or one printed in the same sentence as
             their surname — never on window proximity alone.
          3. Final fallback: a single still-corresponding author missing an
             email gets it by elimination, only with a marker-paired address,
             a correspondence marker in the window (only when no sentence
             pairs the marker with an explicit address), a '* E-mail:'
             footnote line, or a name match.
             Anything else is skipped, leaving the author emailless for
             their real address instead of blocking it with someone else's.

        Name-paired footnotes ("E-mail address(es): x@y (Initials Surname)") are read
        last, from the whole paper rather than the scoped block, and only for authors
        still without an address after everything above. Each pair is attached to the
        one author whose surname and initials fit (none or two fit: nothing), whether or
        not the footnote says "Corresponding author". The author is also
        flagged corresponding, after the steps above, only when a "Corresponding
        author(s)" / "Correspondence" phrase opens the sentence or one of the three
        before it, the phrase is plural or the window holds a single pair, and no other
        author is already flagged (by the LLM, a marker sentence or the envelope glyph).

        A bare corresponding marker is read last (:meth:`_flag_from_marker_glyphs`): a star
        directly before an address flags the author who already holds it. That pass only
        flags; it never attaches or moves an address.

        Mutates ``authors`` in place.  Skips silently when no authors or no
        email-bearing text are available.
        """
        if not authors:
            return

        from bibr.extract.contact_block import (
            late_byline,
            late_contacts,
            printed_contacts,
            share_the_star,
            starred_contacts,
        )
        from bibr.extract.listed_addresses import listed_addresses
        from bibr.paper_contents import CanonicalSection

        # Reference URLs, DOIs and addresses are no author's.
        references = {
            s.section_id
            for s in self.contents.sections
            if s.section_type == CanonicalSection.REFERENCES
        }
        scoped = [s for s in self.contents.sentences if s.section_id not in references]
        rows, front = _with_contact_headings(self._document, self.contents, scoped)
        # A letter prints its authors behind its text, often in the section of the references.
        if late := late_byline(rows, authors, front):
            front |= set(late)
            scoped = [row for n, row in enumerate(rows) if n in front]
        rows = _with_drawn_envelopes(rows, self._document)
        # Whom the paper names for correspondence outranks what an address spells.
        headings = [s.header or "" for s in self.contents.sections]
        contacts = printed_contacts(rows, authors, headings, front)
        behind = [] if contacts else late_contacts(rows, authors, front)
        if late and not contacts:
            behind += starred_contacts([rows[n].text or "" for n in sorted(late)], authors)
        for contact in [*contacts, *behind]:
            if contact.email:
                further_lower = {email.lower() for email in contact.further}
                for author in authors:
                    if (author.email or "").lower() == contact.email.lower():
                        author.email = None
                if (contact.author.email or "").lower() not in further_lower:
                    contact.author.email = contact.email
        self._take_over(listed_addresses(rows, authors, front), [*contacts, *behind], authors)
        # The second address of a contact is no coauthor's, unless it spells one.
        taken = {
            email.lower()
            for contact in [*contacts, *behind]
            for email in (contact.email, *contact.further)
            if email
            and email.lower() != (contact.author.email or "").lower()
            and not _names_another_author(contact.author, email, authors)
        }
        rows_to_match = _expand_braced_emails(_with_drawn_envelopes(scoped, self._document))
        self._harvest_rows(authors, rows_to_match, taken)
        if contacts:
            named = [contact.author for contact in contacts]
            named += share_the_star(contacts, rows, authors, headings, front)
            for author in authors:
                author.corresponding = any(author is one for one in named)
        for contact in behind:
            contact.author.corresponding = True

    @staticmethod
    def _take_over(listed: list, contacts: list, authors: list[PaperAuthor]) -> None:
        """Give each author the address a list prints for them, unless a contact block has it."""
        decided = {(contact.email or "").lower() for contact in contacts}
        owners = {c.email.lower(): c.author for c in listed if c.email.lower() not in decided}
        for author in authors:
            if owners.get((author.email or "").lower(), author) is not author:
                author.email = None
        for email, owner in owners.items():
            owner.email = owner.email or email

    def _harvest_rows(self, authors: list[PaperAuthor], sentences: list, taken: set[str]) -> None:
        """The rules that read row by row; :meth:`harvest` describes them."""
        # A sole author with an explicit correspondence cue is the corresponding author,
        # which also lets sole-author fallback attach opaque local-part emails.
        if (
            len(authors) == 1
            and not authors[0].corresponding
            and self._sole_author_correspondence_cue()
        ):
            authors[0].corresponding = True

        self._complete_short_addresses(authors)
        # A labelled, full-name pairing outranks a nearby surname. It can
        # occur after the article in a dedicated correspondence section.
        self._harvest_explicit_contacts(authors)
        self._harvest_below_labels(authors)
        self._match_starred_contact(authors, sentences)

        # Only fill gaps — never overwrite an LLM-extracted email.
        # Surname → every still-emailless author carrying it. Keeping a single
        # author per surname let same-surname co-authors clobber each other:
        # the last one won, so the earlier ones could never be filled and the
        # survivor could be handed an address that was not theirs.
        authors_by_family: dict[str, list[PaperAuthor]] = {}
        for author in authors:
            if author.family and not author.email:
                authors_by_family.setdefault(author.family.lower().strip(), []).append(author)
        if not authors_by_family:
            self._finish(authors, sentences)
            return

        strict_emails = self._marker_sentence_emails(sentences)
        flag_emails = self._marker_sentence_emails(sentences, flags_only=True)

        claimed_emails: set[str] = {a.email.lower() for a in authors if a.email} | taken
        all_authors_by_family: dict[str, list[PaperAuthor]] = {}
        for author in authors:
            if author.family:
                all_authors_by_family.setdefault(author.family.lower().strip(), []).append(author)
        shared_families = {fam for fam, group in all_authors_by_family.items() if len(group) > 1}
        family_pats: dict[str, re.Pattern[str]] = {
            family: re.compile(r"\b" + re.escape(family) + r"\b", re.IGNORECASE)
            for family in authors_by_family
            if family
        }
        family_folds: dict[str, tuple[str, ...]] = {
            family: _folds(family) for family in authors_by_family if family
        }

        def _sentence_mentions_shared_author(
            text: str, family: str, family_pat: re.Pattern[str], author: PaperAuthor
        ) -> bool:
            """For a shared surname, avoid matching co-author A when *text* only names co-author B."""
            matches = list(family_pat.finditer(text))
            if not matches:
                return False
            peers = all_authors_by_family.get(family, ())
            author_given_folds = {
                _fold(tok) for tok in _given_tokens(author.given) if len(_fold(tok)) >= 2
            }
            author_inits = _initials(_given_tokens(author.given))
            any_unqualified = False
            for m in matches:
                seg = re.split(
                    r"[,;\n\r\d:]+|\band\b|&",
                    text[: m.start()],
                    flags=re.IGNORECASE,
                )[-1]
                before_words = _WORD_RE.findall(seg)[-3:]
                before_folds = {_fold(w) for w in before_words if _fold(w)}
                before_inits = _initials(before_words)
                if author_given_folds & before_folds or (
                    author_inits
                    and before_inits
                    and _initials_compatible(before_inits[-len(author_inits) :], author_inits)
                ):
                    return True
                other_named = any(
                    peer is not author
                    and (
                        (
                            {_fold(t) for t in _given_tokens(peer.given) if len(_fold(t)) >= 2}
                            & before_folds
                        )
                        or (
                            (p_inits := _initials(_given_tokens(peer.given)))
                            and before_inits
                            and _initials_compatible(before_inits[-len(p_inits) :], p_inits)
                        )
                    )
                    for peer in peers
                )
                if not other_named:
                    any_unqualified = True
            return any_unqualified

        harvested = 0
        steps = _reading_steps(sentences)
        printed = [sent.text or "" for sent in sentences]
        without_equal = [_without_equal_names(text) for text in printed]

        def distance(row: int, other: int) -> int:
            return max(abs(steps[row] - steps[other]), int(row != other))

        for i, sent in enumerate(sentences):
            if "@" not in sent.text:
                continue
            window_indices = [
                j for j in _rows_near(steps, i) if sentences[j].section_id == sent.section_id
            ]
            has_equal_note = any(printed[j] != without_equal[j] for j in window_indices)
            window_has_marker = any(
                _CORRESPONDING_MARKER_RE.search(sentences[j].text) for j in window_indices
            )

            for email_match in _EMAIL_RE.finditer(sent.text):
                email = email_match.group(1)
                email_low = email.lower()
                if email_low in claimed_emails:
                    continue

                # If an already-filled author holds a truncated TLD prefix of
                # *email* (e.g. "yltang@uni.edu" vs repaired "yltang@uni.edu.mo"),
                # upgrade their address instead of handing it to a neighbor.
                upgraded_existing = False
                for existing_author in authors:
                    if not existing_author.email:
                        continue
                    ex_low = existing_author.email.lower()
                    if email_low.startswith(ex_low + "."):
                        if _names_another_author(existing_author, email, authors):
                            continue
                        prev = existing_author.email
                        existing_author.email = None
                        if self._attach_email(existing_author, email, claimed_emails):
                            if email_low in flag_emails:
                                existing_author.corresponding = True
                            upgraded_existing = True
                            break
                        existing_author.email = prev
                    if ex_low.startswith(email_low + "."):
                        claimed_emails.add(email_low)
                        upgraded_existing = True
                        break
                if upgraded_existing:
                    continue

                local = email.split("@", 1)[0].lower()
                local_compact = re.sub(r"[^a-z0-9]", "", local)

                # The second address of an author who has one: "Corresponding author:
                # Ana Lindqvist, ana1@gmail.com, alindqvist@uni.edu". It is nobody else's,
                # unless the initials of another author stand after it.
                code = _INITIALS_AFTER_EMAIL_RE.match(sent.text[email_match.end() :])
                if is_a_second_address(
                    local_compact, ((a.given, a.family, bool(a.email)) for a in authors)
                ) and not (
                    code
                    and _match_unique_by_initials(
                        code.group(1), [a for a in authors if not a.email]
                    )
                ):
                    continue

                candidates: list[tuple[int, int, int, str, PaperAuthor]] = []
                order_idx = 0
                for family, family_authors in authors_by_family.items():
                    if not family:
                        order_idx += len(family_authors)
                        continue
                    family_pat = family_pats[family]
                    affinity = int(any(f and f in local_compact for f in family_folds[family]))
                    texts = printed
                    if has_equal_note and not any(
                        _email_name_affinity(a.given, a.family, local_compact)
                        for a in family_authors
                    ):
                        texts = without_equal
                    if family in shared_families:
                        for author in family_authors:
                            best_dist: int | None = None
                            for j in window_indices:
                                if _sentence_mentions_shared_author(
                                    texts[j], family, family_pat, author
                                ):
                                    dist = distance(i, j)
                                    if best_dist is None or dist < best_dist:
                                        best_dist = dist
                            if best_dist is not None:
                                given_bonus = _given_name_affinity(author.given, local_compact)
                                candidates.append(
                                    (
                                        best_dist,
                                        -(affinity + given_bonus),
                                        order_idx,
                                        family,
                                        author,
                                    )
                                )
                            order_idx += 1
                    else:
                        best_dist = None
                        for j in window_indices:
                            if family_pat.search(texts[j]):
                                dist = distance(i, j)
                                if best_dist is None or dist < best_dist:
                                    best_dist = dist
                        if best_dist is None:
                            order_idx += len(family_authors)
                            continue
                        for author in family_authors:
                            given_bonus = (
                                _given_name_affinity(author.given, local_compact)
                                if len(family_authors) > 1
                                else 0
                            )
                            candidates.append(
                                (best_dist, -(affinity + given_bonus), order_idx, family, author)
                            )
                            order_idx += 1

                if candidates:
                    candidates.sort(
                        key=lambda c: (
                            c[0],
                            c[1],
                            -_letters_spelled(c[4].given, c[4].family, local_compact),
                            c[2],
                        )
                    )
                    _passing = [
                        c
                        for c in candidates
                        if (
                            email.lower() in strict_emails
                            or c[0] == 0
                            or _email_name_affinity(c[4].given, c[4].family, local_compact)
                        )
                    ]
                    _, _, _, family, author = (_passing or candidates)[0]
                    candidates = _passing or candidates
                    # The surname window alone must not license the address:
                    # the window routinely covers an unrelated earlier email
                    # (editorial office, lab, journal) next to the byline, and
                    # a correspondence marker elsewhere in it may belong to the
                    # author's real address printed lines below. Assign an
                    # explicitly paired address (strict), one that names the
                    # author, or one printed in the same sentence as their
                    # surname; otherwise leave them emailless for their real
                    # one instead of blocking it with someone else's.
                    best_dist = candidates[0][0]
                    if (
                        email.lower() in strict_emails
                        or best_dist == 0
                        or _email_name_affinity(author.given, author.family, local_compact)
                    ):
                        author.email = email
                        claimed_emails.add(email.lower())
                        # Strict mode: when some sentence pairs the marker with
                        # explicit email(s), only those emails are corresponding.
                        if email.lower() in flag_emails if flag_emails else window_has_marker:
                            author.corresponding = True
                        _drop_filled_author(authors_by_family, family, author)
                        harvested += 1
                else:
                    # Surname wasn't within the 3-sentence same-section window.
                    # On explicit correspondence/contact or bare-star email lines
                    # ("* rvale@uni.ca", "*For correspondence: x@y (JND)"),
                    # match uniquely by trailing parenthetical initials or email
                    # local-part affinity before falling back to single-corresponding
                    # elimination. Only promote ``corresponding`` when an explicit
                    # marker (not a bare star alone) authorizes it.
                    sent_has_marker = bool(_CORRESPONDING_MARKER_RE.search(sent.text))
                    is_bare_star_line = bool(_BARE_LIST_RE.search(sent.text))
                    if email.lower() in strict_emails or sent_has_marker or is_bare_star_line:
                        remaining_authors = [
                            a for group in authors_by_family.values() for a in group
                        ]
                        matched_author: PaperAuthor | None = None
                        init_m = _INITIALS_AFTER_EMAIL_RE.match(sent.text[email_match.end() :])
                        if init_m:
                            matched_author = _match_unique_by_initials(
                                init_m.group(1), remaining_authors
                            )
                        if matched_author is None:
                            aff_hits = [
                                a
                                for a in remaining_authors
                                if _email_name_affinity(a.given, a.family, local_compact)
                            ]
                            if len(aff_hits) == 1:
                                matched_author = aff_hits[0]
                        if matched_author is not None:
                            matched_author.email = email
                            claimed_emails.add(email.lower())
                            if email.lower() in flag_emails if flag_emails else sent_has_marker:
                                matched_author.corresponding = True
                            _drop_filled_author(
                                authors_by_family,
                                matched_author.family.lower().strip(),
                                matched_author,
                            )
                            harvested += 1
                            continue

                    fallback = [
                        a for group in authors_by_family.values() for a in group if a.corresponding
                    ]
                    if len(fallback) == 1:
                        # Elimination with no surname evidence at all: only an
                        # explicitly paired address, a correspondence marker in
                        # the email's own window, a PLOS '* E-mail:' line, or a
                        # name-matching address. When some sentence pairs the
                        # marker with explicit email(s), those pairings are
                        # exhaustive and a bare window marker no longer counts.
                        candidate = fallback[0]
                        if (
                            email.lower() in strict_emails
                            or (
                                not strict_emails
                                and (
                                    window_has_marker
                                    or re.match(r"\s*\*\s*e-?mail", sent.text, re.I)
                                )
                            )
                            or _email_name_affinity(
                                candidate.given, candidate.family, local_compact
                            )
                        ):
                            candidate.email = email
                            claimed_emails.add(email.lower())
                            _drop_filled_author(
                                authors_by_family,
                                candidate.family.lower().strip(),
                                candidate,
                            )
                            harvested += 1

                if not authors_by_family:
                    break
            if not authors_by_family:
                break

        if harvested:
            logger.info(
                "Harvested %d corresponding-author email(s) from body text",
                harvested,
            )

        self._finish(authors, sentences)

    def _finish(self, authors: list[PaperAuthor], sentences: list) -> None:
        """Name-paired footnote addresses, then the promotions, in order.

        Footnote pairs are attached only now, after every in-scope rule above had its
        turn, and only to authors still without an address, so they can never displace
        an address those rules assigned. The anchor promotion then sees them (an in-scope
        "Correspondence to: x@y" line that names no one flags the author a footnote pairs
        with x@y), and the footnote flags go after it so they can see who is flagged.
        """
        footnote_groups = self._harvest_named_footnote_emails(authors)
        if not self._flag_unexplained_stars(authors, sentences):
            self._promote_corresponding_from_anchors(authors, sentences)
        self._flag_named_footnote_authors(authors, footnote_groups)
        self._flag_from_marker_glyphs(authors, sentences)
        self._flag_from_correspondence_blocks(authors, sentences)
        self._flag_from_byline_stars(authors, sentences)
        self._flag_from_back_matter_correspondence(authors)
        self._harvest_marked_addresses(authors, sentences)
        self._harvest_name_rows(authors)
        self._harvest_affiliation_rows(authors, sentences)
        self._harvest_sole_author_row(authors, sentences)
        self._promote_sole_author(authors)

    def _flag_unexplained_stars(self, authors: list[PaperAuthor], sentences: list) -> bool:
        """Flag the authors with a ``*`` in the byline of a paper that explains it nowhere.

        Some journals print "Ada Kell,a Bea Moss *b" and an address behind every affiliation:
        the star shows the corresponding author, an address does not. Not when the paper has
        a correspondence cue or an equal-contribution note, or its first page another star.
        """
        starred = _starred_byline_authors(sentences, _index_authors_by_family(authors))
        if len(starred) == len(authors) or not any(a.email for a in starred):
            return False
        paper = self._document
        margins = [
            *(getattr(paper, "detected_headers", None) or ()),
            *(getattr(paper, "detected_footers", None) or ()),
        ]
        pages = [getattr(s, "page_number", None) for s in paper.sentences]
        first = min(filter(None, pages), default=1)
        front = [
            s.text for s, page in zip(paper.sentences, pages, strict=True) if (page or 0) <= first
        ]
        if len(_STAR_RE.findall(" ".join([*margins, *front]))) > len(starred):
            return False
        # With the colon a lone heading "Correspondence" reads as the label it is.
        headings = [f"{s.header}:" for s in paper.sections]
        if any(
            _CORRESPONDENCE_PHRASE_RE.search(text)
            or _BACK_MATTER_ADDRESSED_RE.search(text)
            or _NON_CORR_STAR_NOTE_RE.search(text)
            or _UNMARKED_EQUAL_NOTE_RE.search(text)
            for text in [*margins, *headings, *(s.text for s in paper.sentences)]
        ):
            return False
        self._apply_corresponding_group(authors, starred, "byline stars without a note")
        return all(a.corresponding for a in starred)

    def _apply_corresponding_group(
        self,
        authors: list[PaperAuthor],
        chosen: list[PaperAuthor],
        reason: str,
    ) -> None:
        """Mark *chosen* as corresponding if compatible with existing flags and cardinality."""
        if not chosen:
            return
        if len(authors) >= 3 and len({id(a) for a in chosen}) == len(authors):
            return
        flagged = {id(a) for a in authors if a.corresponding}
        chosen_ids = {id(a) for a in chosen}
        if flagged - chosen_ids:
            return
        added = [a for a in chosen if not a.corresponding]
        for author in added:
            author.corresponding = True
        if len(authors) >= 3 and all(a.corresponding for a in authors):
            for author in added:
                author.corresponding = False
            return
        if added:
            logger.info("Marked %d author(s) corresponding from %s", len(added), reason)

    def _flag_from_correspondence_blocks(self, authors: list[PaperAuthor], sentences: list) -> None:
        """Flag authors explicitly named in a page-1 correspondence/CONTACT block.

        Covers layouts whose correspondence block prints the author's full name
        next to an opaque or separate-line email (BMC ``*Correspondence:``,
        Taylor & Francis ``CONTACT <Name> <email>``, Psychological Medicine
        ``Corresponding authors: <Name>``, Frontiers ``*CORRESPONDENCE``,
        PeerJ ``Corresponding author``).
        """
        if not authors or not sentences:
            return
        index = _index_authors_by_family(authors)
        claimed = {a.email.lower() for a in authors if a.email}
        chosen: list[PaperAuthor] = []
        chosen_ids: set[int] = set()

        for i, sent in enumerate(sentences):
            text = sent.text or ""
            cue_m = _CORRESPONDENCE_PHRASE_RE.search(text)
            if not cue_m:
                continue
            # Collect from the correspondence cue onward. Only absorb immediate
            # continuation sentences when the cue sentence itself is a bare
            # heading without an author name or email ("*Correspondence:",
            # "Corresponding authors:"), so a self-contained line like
            # "✉ Jane Doe, jane@uni.edu" never pulls in the next author's line.
            head_text = text[cue_m.start() :]
            block_parts = [head_text]
            is_plural = bool(
                _PLURAL_CORRESPONDENCE_RE.search(head_text)
                or _SHARED_CORRESPONDENCE_RE.search(head_text)
                or re.match(r"[\W\d_]*correspondence\s*:\s*$", head_text, re.I)
            )
            if is_plural or ("@" not in head_text and not _authors_named_in_text(head_text, index)):
                for j in range(i + 1, min(len(sentences), i + 5)):
                    nxt = sentences[j]
                    if nxt.section_id != sent.section_id:
                        break
                    nxt_text = (nxt.text or "").strip()
                    if not nxt_text or len(nxt_text) > 300:
                        break
                    if (
                        _CORRESPONDENCE_PHRASE_RE.search(nxt_text)
                        or _NON_CORR_STAR_NOTE_RE.search(nxt_text)
                        or _NON_CORR_DECLARATION_RE.match(nxt_text)
                    ):
                        break
                    block_so_far = "\n".join(block_parts)
                    if "@" not in block_so_far or not _authors_named_in_text(block_so_far, index):
                        block_parts.append(nxt_text)
                        if (
                            not is_plural
                            and "@" in nxt_text
                            and _authors_named_in_text("\n".join(block_parts), index)
                        ):
                            break
                    else:
                        # Block already has a name + email: only absorb follow-up contact entries.
                        has_email_soon = (
                            "@" in nxt_text
                            or bool(_EMAIL_LABEL_RE.search(nxt_text))
                            or (
                                j + 1 < len(sentences)
                                and sentences[j + 1].section_id == sent.section_id
                                and "@" in (sentences[j + 1].text or "")
                                and (
                                    bool(_EMAIL_LABEL_RE.search(sentences[j + 1].text or ""))
                                    or bool(_authors_named_in_text(nxt_text, index))
                                )
                            )
                        )
                        if not has_email_soon:
                            break
                        block_parts.append(nxt_text)
            block_text = "\n".join(block_parts)
            # Guard against a merged paragraph containing the entire byline.
            named = _authors_named_in_text(block_text, index)
            if not named:
                continue
            if len(authors) >= 3 and len(named) == len(authors):
                continue
            # If the block pairs one named author with one unclaimed email (or
            # equal counts of named authors and emails in order), backfill missing emails.
            block_emails = [m.group(1) for m in _EMAIL_RE.finditer(block_text)]
            if len(named) == 1 and len(block_emails) == 1:
                self._attach_email(named[0], block_emails[0], claimed)
            elif len(named) == len(block_emails) and len(named) > 1:
                for auth, addr in zip(named, block_emails, strict=True):
                    self._attach_email(auth, addr, claimed)
            for auth in named:
                if id(auth) not in chosen_ids:
                    chosen_ids.add(id(auth))
                    chosen.append(auth)

        self._apply_corresponding_group(authors, chosen, "correspondence blocks")

    @staticmethod
    def _match_starred_contact(authors: list[PaperAuthor], sentences: list) -> None:
        """One unclaimed address for one remaining byline star outranks surname proximity."""
        notes = [correspondence_note(s.text) for s in sentences if "@" in s.text]
        notes = [t for t in notes if _STAR_CORRESPONDENCE_CUE_RE.match(t)]
        if len(notes) != 1:
            return
        # A following † or ‡ note may name a coauthor's present address.
        note = re.split(r"[†‡§¶‖]", notes[0], maxsplit=1)[0]
        printed = {m[1].lower(): m for m in _EMAIL_RE.finditer(note)}
        claimed = {a.email.lower() for a in authors if a.email}
        unclaimed = printed.keys() - claimed
        if len(unclaimed) != 1:
            return
        index = _index_authors_by_family(authors)
        starred = _starred_byline_authors(sentences, index)
        missing = [a for a in starred if not a.email]
        if len(missing) != 1 or len(starred) != len(printed):
            return
        if not any(a.email or a.corresponding for a in starred):
            return
        if any(a.email and a.email.lower() not in printed for a in starred):
            return
        marked = [a for a in authors if a.corresponding]
        if any(a not in starred for a in [*marked, *_authors_named_in_text(note, index)]):
            return
        target = missing[0]
        entry = printed[unclaimed.pop()]
        initials = _INITIALS_AFTER_EMAIL_RE.match(note[entry.end() :])
        if initials and _match_unique_by_initials(initials[1], authors) is not target:
            return
        if not _names_another_author(target, entry[1], authors):
            target.email = entry[1]

    def _flag_from_byline_stars(self, authors: list[PaperAuthor], sentences: list) -> None:
        """Flag authors marked with ``*`` in the byline when a ``*`` correspondence cue exists.

        Fires after :meth:`_flag_from_marker_glyphs` and :meth:`_flag_from_correspondence_blocks`
        so it never contradicts an already-resolved email/name match, while rescuing
        papers whose correspondence footnote has an opaque email (e.g. PLOS
        ``* evergreen88@example.com`` + ``Liwei Sun*``) or BMC/eLife/Frontiers
        co-corresponding stars.
        """
        if not authors or not sentences:
            return
        has_star_word_cue = any(_STAR_CORRESPONDENCE_CUE_RE.search(s.text or "") for s in sentences)
        bare_star_sents = []
        standalone_email_sents = []
        if not has_star_word_cue:
            printing = [s for s in sentences if "@" in (s.text or "")]
            in_series = any(_SERIES_ADDRESS_RE.search(s.text) for s in printing)
            if not in_series:
                bare_star_sents = [s for s in printing if _BARE_LIST_RE.search(s.text)]
                if not bare_star_sents and not any(
                    _NON_CORR_STAR_NOTE_RE.search(s.text or "") for s in sentences
                ):
                    standalone_email_sents = [
                        s for s in printing if _STANDALONE_EMAIL_LINE_RE.match(s.text or "")
                    ]
        if not (has_star_word_cue or bare_star_sents or standalone_email_sents):
            return
        index = _index_authors_by_family(authors)
        starred = _starred_byline_authors(sentences, index)
        if not starred:
            return
        if not has_star_word_cue and bare_star_sents:
            # For bare "* email" lines without an explicit "*Correspondence" word,
            # only fall back to byline stars when an email on the "*" line is
            # unattached (opaque, e.g. "* evergreen88@example.com") AND no email on the
            # "*" line already belongs to a non-starred author.
            by_email = {a.email.lower(): a for a in authors if a.email}
            starred_ids = {id(a) for a in starred}
            opaque_emails: list[str] = []
            for s in bare_star_sents:
                for m in _EMAIL_RE.finditer(s.text or ""):
                    addr = m.group(1)
                    owner = by_email.get(addr.lower())
                    if owner is not None:
                        if id(owner) not in starred_ids:
                            return
                    else:
                        opaque_emails.append(addr)
            if not opaque_emails:
                return
            if len(starred) == 1 and len(opaque_emails) == 1:
                self._attach_email(starred[0], opaque_emails[0], set(by_email))
        elif not has_star_word_cue and standalone_email_sents:
            # PLOS layout where OCR clipped the tiny leading "*" off the
            # standalone email line ("Han.Liu@examplehealth.org"): only fire
            # when the starred byline author(s) are the exact owners of all
            # harvested emails and at least one of those emails sits on a
            # standalone line.
            if len(starred) >= len(authors):
                return
            by_email = {a.email.lower(): a for a in authors if a.email}
            starred_ids = {id(a) for a in starred}
            all_email_owner_ids = {id(a) for a in authors if a.email}
            standalone_owner_ids = {
                id(owner)
                for s in standalone_email_sents
                for m in _EMAIL_RE.finditer(s.text or "")
                if (owner := by_email.get(m.group(1).lower())) is not None
            }
            if not standalone_owner_ids or all_email_owner_ids != starred_ids:
                return
        self._apply_corresponding_group(authors, starred, "byline stars")

    def _flag_from_back_matter_correspondence(self, authors: list[PaperAuthor]) -> None:
        """Flag authors named in back-matter correspondence statements.

        Handles journals (e.g. Nature Communications) whose page-1 envelope icon
        is a vector graphic absent from the text layer, and which state explicitly
        in the back matter: ``Correspondence and requests for materials should be
        addressed to <Author(s)>.``
        """
        from bibr.paper_contents import CanonicalSection

        raw_sentences = getattr(self._document, "sentences", None)
        doc_sentences = list(raw_sentences) if isinstance(raw_sentences, (list, tuple)) else []
        if not authors or not doc_sentences:
            return
        raw_sections = getattr(self._document, "sections", None)
        doc_sections = list(raw_sections) if isinstance(raw_sections, (list, tuple)) else []
        ref_sids = {
            s.section_id for s in doc_sections if s.section_type == CanonicalSection.REFERENCES
        }
        index = _index_authors_by_family(authors)
        chosen: list[PaperAuthor] = []
        chosen_ids: set[int] = set()

        for sent in doc_sentences:
            if sent.section_id in ref_sids:
                continue
            text = sent.text or ""
            if "correspond" not in text.lower():
                continue
            m = _BACK_MATTER_ADDRESSED_RE.search(text)
            if not m:
                if _SHARED_CORRESPONDENCE_RE.search(text):
                    shared = _authors_named_in_text(text, index)
                    if len(shared) < len(authors) or len(authors) < 3:
                        for auth in shared:
                            if id(auth) not in chosen_ids:
                                chosen_ids.add(id(auth))
                                chosen.append(auth)
                continue
            clause = m.group(1).strip()
            # Cut at a sentence-ending period (not an initial like "C." or title like "Dr.").
            end_m = re.search(r"(?<![A-Z])(?<!\bDr)(?<!\bProf)\.(?:\s|$)", clause)
            if end_m:
                clause = clause[: end_m.start()]
            # Some papers print only dotted initials ("M.-L. H. or J.S.").
            # Do not resolve an ambiguous or incomplete list one item at a time.
            parts = [p.strip(" .,:;") for p in _RECIPIENT_SPLIT_RE.split(clause)]
            if all(_DOTTED_RECIPIENT_RE.fullmatch(p) for p in parts):
                matches = [_match_unique_by_initials(p, authors) for p in parts]
                if all(matches):
                    chosen.extend(a for a in matches if a is not None)
                continue
            # First split recipient list and try exact _authors_named on each item.
            matched: list[PaperAuthor] = []
            for part in parts:
                part = re.sub(r"\([^)]*\)", "", part).strip(" .,:;")
                if not part:
                    continue
                fits = _authors_named(part, index)
                if len(fits) == 1:
                    matched.append(fits[0])
            if not matched:
                matched = _authors_named_in_text(clause, index)
            for auth in matched:
                if id(auth) not in chosen_ids:
                    chosen_ids.add(id(auth))
                    chosen.append(auth)

        self._apply_corresponding_group(authors, chosen, "back-matter correspondence")

    @staticmethod
    def _harvest_marked_addresses(authors: list[PaperAuthor], sentences: list) -> None:
        """Give what stands behind "✉e-mail:" to the corresponding authors without an address.

        Nature's journals name them only behind the text ("should be addressed to A.K."). There
        have to be as many addresses as authors, or one author has two that spell the name.
        """
        from bibr.extract.contact_block import _shared_out

        lacking = [author for author in authors if author.corresponding and not author.email]
        if not lacking:
            return
        held = {author.email.lower() for author in authors if author.email}
        free = list(
            dict.fromkeys(
                item.group(1)
                for sent in sentences
                if "@" in (sent.text or "")
                for found in _MARKED_ADDRESSES_RE.finditer(_repair_wrapped_emails(sent.text))
                for item in _ITEM_RE.finditer(found.group())
                if item.group(1).lower() not in held
            )
        )
        if len(lacking) == 1:
            free = [email for email in free if _spells(lacking[0], email)][:1] or free
        if len(free) != len(lacking):
            return
        contacts = _shared_out(lacking, free)
        if all(c.email and _can_belong_to(c.author, c.email, authors) for c in contacts):
            for contact in contacts:
                contact.author.email = contact.email

    def _harvest_explicit_contacts(self, authors: list[PaperAuthor]) -> None:
        """Pair one printed full name with one address in a correspondence entry.

        Address blocks often sit outside the selected front matter. Require an
        explicit label or section heading, and never match an initial alone.
        """
        from bibr.paper_contents import CanonicalSection

        sections = self._document.sections
        references = {
            s.section_id for s in sections if s.section_type == CanonicalSection.REFERENCES
        }
        headings = {
            s.section_id
            for s in sections
            if _CORRESPONDING_HEADING_RE.fullmatch(getattr(s, "header", "") or "")
        }
        sentences = self._document.sentences
        non_corr_star_sids = {
            s.section_id for s in sentences if _NON_CORR_STAR_NOTE_RE.search(s.text or "")
        }
        star_counts_by_sid: dict[int, int] = {}
        for s in sentences:
            if _STAR_AUTHOR_LINE_RE.match(s.text or ""):
                star_counts_by_sid[s.section_id] = star_counts_by_sid.get(s.section_id, 0) + 1
        author_list_headings = {
            s.section_id
            for s in sections
            if s.section_id not in references
            and s.section_id not in non_corr_star_sids
            and _AUTHOR_LIST_HEADING_RE.fullmatch(getattr(s, "header", "") or "")
            and (len(authors) < 3 or star_counts_by_sid.get(s.section_id, 0) < len(authors))
        }
        scoped = {getattr(s, "text_id", id(s)) for s in self.contents.sentences}
        # A selected block can itself contain a late "Authors" list.
        # It is the opening page that can hold competing title blocks.
        front = min(
            (page for s in self.contents.sentences if (page := getattr(s, "page_number", None))),
            default=1,
        )
        claimed = {a.email.lower() for a in authors if a.email}
        chosen: list[PaperAuthor] = []
        index = _index_authors_by_family(authors)
        _UNSET = object()
        corr_block_sid: object = _UNSET
        corr_block_page: int | None = None
        corr_block_plural = False
        corr_block_last_idx = -1
        skip_until_idx = -1
        for i, sent in enumerate(sentences):
            if i < skip_until_idx:
                continue
            raw_text = sent.text or ""
            text = raw_text
            is_corr_cue = bool(_CORRESPONDENCE_PHRASE_RE.match(raw_text))
            is_plural_cue = is_corr_cue and bool(
                _PLURAL_CORRESPONDENCE_RE.search(raw_text)
                or _SHARED_CORRESPONDENCE_RE.search(raw_text)
                or re.match(r"^[\W\d_]*(?:for\s+)?correspondence\s*:\s*$", raw_text, re.I)
                or (
                    re.match(
                        r"^[\W\d_]*(?:address(?:\s+for)?\s+|for\s+)?correspondence(?:\s+to)?\s*:",
                        raw_text,
                        re.I,
                    )
                    and len(_authors_named_in_text(raw_text, index)) >= 2
                )
            )
            is_star_entry = bool(
                sent.section_id in author_list_headings and _STAR_AUTHOR_LINE_RE.match(raw_text)
            )
            sent_page = getattr(sent, "page_number", None)
            if is_corr_cue:
                corr_block_sid = _UNSET
                corr_block_plural = False
                in_corr_block = False
            else:
                in_corr_block = (
                    corr_block_sid is not _UNSET
                    and sent.section_id == corr_block_sid
                    and (sent.section_id is not None or sent_page == corr_block_page)
                    and (i - corr_block_last_idx) <= 4
                    and not _NON_CORR_STAR_NOTE_RE.search(raw_text)
                )
            if sent.section_id in references:
                corr_block_sid = _UNSET
                corr_block_plural = False
                continue
            if not is_corr_cue and not is_star_entry and not in_corr_block:
                corr_block_sid = _UNSET
                corr_block_plural = False
            # Late "Authors and Affiliations" standalone email line preceded by a
            # starred byline line in the same section ("* Henrik Cam" / "Henrik Cam*1"),
            # strictly respecting selected front-page record boundaries.
            prev_sent = sentences[i - 1] if i > 0 else None
            sent_in_scope = (sent_page or 0) > front or getattr(sent, "text_id", id(sent)) in scoped
            prev_in_scope = prev_sent is not None and (
                (getattr(prev_sent, "page_number", None) or 0) > front
                or getattr(prev_sent, "text_id", id(prev_sent)) in scoped
            )
            if (
                sent.section_id in author_list_headings
                and _STANDALONE_EMAIL_LINE_RE.match(raw_text)
                and prev_sent is not None
                and prev_sent.section_id == sent.section_id
                and sent_in_scope
                and prev_in_scope
            ):
                starred = _starred_byline_authors([prev_sent], index)
                if len(starred) == 1:
                    email_m = _EMAIL_RE.search(raw_text)
                    if email_m:
                        local = re.sub(r"[^a-z0-9]", "", email_m.group(1).split("@", 1)[0].lower())
                        if _email_name_affinity(starred[0].given, starred[0].family, local):
                            if self._attach_email(starred[0], email_m.group(1), claimed):
                                chosen.append(starred[0])
                            continue
            if (
                "@" not in text
                and sent.section_id not in headings
                and not is_corr_cue
                and not is_star_entry
                and not (in_corr_block and len(text) <= 220)
            ):
                continue
            # An unselected item on the front page may have its own contacts,
            # unless it continues an active plural correspondence block from a scoped line.
            later = (sent_page or 0) > front
            if (
                not later
                and not (in_corr_block and corr_block_plural)
                and getattr(sent, "text_id", id(sent)) not in scoped
            ):
                continue
            pending_skip_idx = -1
            if "@" not in text and (
                later
                or is_corr_cue
                or sent.section_id in headings
                or is_star_entry
                or in_corr_block
            ):
                parts = [text]
                found_at = False
                end_j = i + 1
                for j in range(i + 1, min(len(sentences), i + 4)):
                    nxt = sentences[j]
                    nxt_text = nxt.text or ""
                    nxt_later = (getattr(nxt, "page_number", None) or 0) > front
                    nxt_in_scope = nxt_later or getattr(nxt, "text_id", id(nxt)) in scoped
                    if (
                        nxt.section_id != sent.section_id
                        or (
                            not nxt_in_scope
                            and not (is_plural_cue or (in_corr_block and corr_block_plural))
                        )
                        or len(nxt_text) > 220
                        or _CORRESPONDENCE_PHRASE_RE.match(nxt_text)
                        or _NON_CORR_STAR_NOTE_RE.search(nxt_text)
                    ):
                        break
                    parts.append(nxt_text)
                    end_j = j + 1
                    if "@" in nxt_text:
                        found_at = True
                        break
                if found_at:
                    text = " ".join(parts)
                    pending_skip_idx = end_j
                elif "@" not in text and i + 1 < len(sentences):
                    nxt = sentences[i + 1]
                    nxt_later = (getattr(nxt, "page_number", None) or 0) > front
                    nxt_in_scope = nxt_later or getattr(nxt, "text_id", id(nxt)) in scoped
                    if (
                        later
                        and nxt_in_scope
                        and nxt.section_id == sent.section_id
                        and _EMAIL_LABEL_RE.match(nxt.text or "")
                    ):
                        text += " " + nxt.text
                        pending_skip_idx = i + 2
            parse_text = re.sub(r"^\s*[*∗⁎]+\s*", "", text) if is_star_entry else text
            under_heading = (not is_corr_cue) and (
                sent.section_id in headings
                or is_star_entry
                or (in_corr_block and bool(_EMAIL_LABEL_RE.search(text)))
            )
            pair = printed_contact(parse_text, under_heading=under_heading)
            if is_corr_cue:
                corr_block_sid = sent.section_id
                corr_block_page = sent_page
                corr_block_plural = is_plural_cue
                corr_block_last_idx = i
            if not pair:
                if in_corr_block and "@" in text:
                    corr_block_sid = _UNSET
                    corr_block_plural = False
                continue
            name, email = pair
            folded = _fold(name)
            matches = [
                a for a in authors if a.given and a.family and _fold(a.given + a.family) == folded
            ]
            if len(matches) != 1 or _names_another_author(matches[0], email, authors):
                continue
            if len(_authors_named_in_text(text, _index_authors_by_family(authors))) > 1:
                continue
            if pending_skip_idx > skip_until_idx:
                skip_until_idx = pending_skip_idx
            if is_corr_cue or in_corr_block:
                corr_block_last_idx = max(i, skip_until_idx - 1)
            if self._attach_email(matches[0], email, claimed):
                chosen.append(matches[0])
        self._apply_corresponding_group(authors, chosen, "named correspondence entries")

    def _printed_rows(self) -> list:
        """The paper's rows outside the references, and on its opening page only those of the
        selected front matter: another item printed there may have its own contacts."""
        from bibr.paper_contents import CanonicalSection

        references = {
            s.section_id
            for s in getattr(self._document, "sections", None) or ()
            if s.section_type == CanonicalSection.REFERENCES
        }
        scoped = {getattr(s, "text_id", id(s)) for s in self.contents.sentences}
        front = min(
            (page for s in self.contents.sentences if (page := getattr(s, "page_number", None))),
            default=1,
        )
        return [
            s
            for s in getattr(self._document, "sentences", None) or ()
            if s.section_id not in references
            and (
                (getattr(s, "page_number", None) or 0) > front
                or getattr(s, "text_id", id(s)) in scoped
            )
        ]

    def _harvest_below_labels(self, authors: list[PaperAuthor]) -> None:
        """Pair each name printed under a correspondence label with the address behind it.

        The label is a row or a heading of its own ("Correspondence", "Corresponding author:",
        "CORRESPONDING AUTHOR: Ada Kell"). The name has to stand directly behind or below it, in
        full or as initials and surname, and the address within twelve rows. The address may
        spell nobody's name if only contact details stand between them. A label without a name can
        introduce several such entries. Nothing is read from or behind an entry that names two
        authors or an editor.
        """
        from bibr.paper_contents import CanonicalSection

        rows = self._printed_rows()
        notes = {
            s.section_id
            for s in self._document.sections
            if s.section_type == CanonicalSection.FOOTNOTE
        }
        # Each label with the rows it can introduce.
        blocks: list[tuple[re.Match[str], list]] = []
        for section in self._document.sections:
            if label := _CONTACT_LABEL_RE.fullmatch(getattr(section, "header", "") or ""):
                blocks.append((label, [r for r in rows if r.section_id == section.section_id]))
        printed = {id(row) for row in rows}

        def goes_on(first, row) -> bool:
            # The label can be a footnote of its own, with the name in the page's next one.
            return row.section_id == first.section_id or (
                {row.section_id, first.section_id} <= notes and row.page_number == first.page_number
            )

        document = self._document.sentences
        for i, row in enumerate(document):
            if id(row) in printed and (label := _CONTACT_LABEL_RE.fullmatch(row.text or "")):
                after = islice(document, i + 1, None)
                blocks.append((label, list(takewhile(partial(goes_on, row), after))))

        index = _index_authors_by_family(authors)
        claimed = {a.email.lower() for a in authors if a.email}
        chosen: list[PaperAuthor] = []
        for label, below in blocks:
            entry = [label["name"]] if label["name"] else []
            longest = len(entry) + 12
            for row in below:
                entry.append(row.text or "")
                text = _repair_wrapped_emails(" ".join(entry))
                emails = _EMAIL_RE.findall(text)
                if not emails and len(entry) < longest:
                    continue
                name = re.split(r"[,;]|\s[\u2013\u2014-]\s", entry[0], maxsplit=1)[0]
                named = _authors_named(name, index)
                if not (
                    len(emails) == len(named) == 1
                    and len(_authors_named_in_text(text, index)) <= 1
                    and not _EDITOR_RE.search(text)
                    and _can_belong_to(named[0], emails[0], authors)
                    and (_spells(named[0], emails[0]) or _are_contact_details(entry[1:]))
                    and self._attach_email(named[0], emails[0], claimed)
                ):
                    break
                chosen.append(named[0])
                if label["name"]:
                    break
                entry = []
        self._apply_corresponding_group(authors, chosen, "the name below a correspondence label")

    def _harvest_name_rows(self, authors: list[PaperAuthor]) -> None:
        """Pair an address with the full name that shares its row, or fills the row above.

        Springer lists every author on the last page like that, so it is no sign of who is
        corresponding; the envelope it draws beside a name is. Below an address that stands under
        no name, no other of that section is paired with the row above it: such a list may print
        each address above its name.
        """
        owners: dict[str, list[PaperAuthor]] = {}
        for author in authors:
            if author.given and author.family:
                owners.setdefault(_fold(author.given + author.family), []).append(author)
        claimed = {a.email.lower() for a in authors if a.email}
        marked: list[PaperAuthor] = []
        upside_down: set[int] = set()
        above = None
        for row in _with_drawn_envelopes(self._printed_rows(), self._document):
            text = _repair_wrapped_emails(row.text or "")
            emails = _EMAIL_RE.findall(text)
            if len(emails) == 1:
                name = _fold(_EMAIL_LABEL_RE.sub(" ", _EMAIL_RE.sub(" ", text)))
                if not name and row.section_id not in upside_down:
                    if above is not None and above.section_id == row.section_id:
                        name = _fold(above.text)
                    if name not in owners:
                        upside_down.add(row.section_id)
                named = owners.get(name, [])
                if (
                    len(named) == 1
                    and _can_belong_to(named[0], emails[0], authors)
                    and self._attach_email(named[0], emails[0], claimed)
                    and text.lstrip().startswith("✉")
                ):
                    marked.append(named[0])
            above = row
        self._apply_corresponding_group(authors, marked, "an envelope beside their name")

    def _harvest_affiliation_rows(self, authors: list[PaperAuthor], sentences: list) -> None:
        """Pair the address behind an affiliation with the author there whom it spells.

        "b Bay Institute, Bergen. E-mail: ..." (RSC). An address that spells nobody can be the
        institute's. The row has to print nothing else, and every author's affiliation has to be
        known.
        """
        homes = [{_fold(part) for part in (a.affiliation or "").split("; ")} for a in authors]
        if any("" in home for home in homes):
            return
        claimed = {a.email.lower() for a in authors if a.email}
        for sentence in sentences:
            text = _EMAIL_LABEL_RE.sub(" ", sentence.text or "")
            emails = _EMAIL_RE.findall(text)
            if len(emails) != 1:
                continue
            printed = _fold(re.sub(r"^\s*\w{1,2}\s", " ", _EMAIL_RE.sub(" ", text)))
            owners = [
                author
                for author, home in zip(authors, homes, strict=True)
                if printed in home and _spells(author, emails[0])
            ]
            if len(owners) == 1:
                self._attach_email(owners[0], emails[0], claimed)

    def _completion_support_rows(self) -> list:
        """Rows authorized to complete a truncated address: the selected record or
        explicitly associated contact blocks outside the references."""
        from bibr.paper_contents import CanonicalSection

        doc_sections = getattr(self._document, "sections", None) or ()
        doc_sentences = list(getattr(self._document, "sentences", None) or ())
        scoped_sentences = list(getattr(self.contents, "sentences", None) or ())
        references = {
            s.section_id for s in doc_sections if s.section_type == CanonicalSection.REFERENCES
        }
        scoped_keys = {getattr(s, "text_id", id(s)) for s in scoped_sentences}
        front = min(
            (page for s in scoped_sentences if (page := getattr(s, "page_number", None))),
            default=1,
        )
        scoped_section_ids = {
            getattr(s, "section_id", None)
            for s in scoped_sentences
            if getattr(s, "section_id", None) is not None
        }
        # Detect a competing front-matter article on the opening page: if another
        # TITLE section sits on page <= front outside the scoped record, unscoped
        # page-1 footnotes/endnotes could belong to that neighbouring article.
        title_sids = {
            s.section_id for s in doc_sections if s.section_type == CanonicalSection.TITLE
        }
        has_competing_front_title = any(
            s.section_id in title_sids
            and s.section_id not in scoped_section_ids
            and getattr(s, "text_id", id(s)) not in scoped_keys
            and (getattr(s, "page_number", None) or front) <= front
            for s in doc_sentences
        )
        explicit_contact_headings = {
            s.section_id
            for s in doc_sections
            if s.section_id not in references
            and (
                bool(_CORRESPONDING_HEADING_RE.fullmatch(getattr(s, "header", "") or ""))
                or bool(_CONTACT_LABEL_RE.fullmatch(getattr(s, "header", "") or ""))
            )
        }
        contact_section_ids = {
            s.section_id
            for s in doc_sections
            if s.section_id not in references
            and (
                s.section_type
                in (CanonicalSection.ENDNOTE, CanonicalSection.FOOTNOTE, CanonicalSection.TITLE)
                or s.section_id in explicit_contact_headings
                or bool(_AUTHOR_LIST_HEADING_RE.fullmatch(getattr(s, "header", "") or ""))
            )
        }
        front_note_section_ids = {
            s.section_id
            for s in doc_sections
            if s.section_id not in references
            and (
                s.section_type in (CanonicalSection.ENDNOTE, CanonicalSection.FOOTNOTE)
                or s.section_id in explicit_contact_headings
            )
        }

        supported: list = []
        seen_ids: set[int] = set()
        for sent in scoped_sentences:
            if sent.section_id in references:
                continue
            supported.append(sent)
            seen_ids.add(id(sent))

        contact_cue_sid: object = None
        contact_cue_idx = -1
        for i, sent in enumerate(doc_sentences):
            if sent.section_id in references:
                contact_cue_sid = None
                continue
            key = getattr(sent, "text_id", id(sent))
            later_page = (getattr(sent, "page_number", None) or 0) > front
            text = sent.text or ""
            has_explicit_contact_cue = bool(
                _CORRESPONDENCE_PHRASE_RE.search(text)
                or _EMAIL_LABEL_RE.search(text)
                or _CONTACT_LABEL_RE.fullmatch(text)
                or "✉" in text
            )
            has_cue = has_explicit_contact_cue or bool(_STAR_AUTHOR_LINE_RE.match(text))
            if has_cue:
                contact_cue_sid = sent.section_id
                contact_cue_idx = i
            in_contact_follow = (
                contact_cue_sid is not None
                and sent.section_id == contact_cue_sid
                and (i - contact_cue_idx) <= 3
            )
            in_associated_block = (
                later_page
                and (sent.section_id in contact_section_ids or has_cue or in_contact_follow)
            ) or (
                not later_page
                and not has_competing_front_title
                and sent.section_id in front_note_section_ids
                and (has_explicit_contact_cue or sent.section_id in explicit_contact_headings)
            )
            if (key in scoped_keys or in_associated_block) and id(sent) not in seen_ids:
                supported.append(sent)
                seen_ids.add(id(sent))
        return supported

    def _complete_short_addresses(self, authors: list[PaperAuthor]) -> None:
        """Give an address that stops at a line break the end that the page prints.

        "jdoe@west-uni" becomes "jdoe@west-uni.de" if that is the only printed address that
        goes on from there, supported by the selected record or an explicitly associated
        contact block, and passing ownership checks via :meth:`_attach_email`.
        """
        if not any(author.email for author in authors):
            return
        printed = {
            m[1].lower(): m[1]
            for s in self._completion_support_rows()
            for m in _EMAIL_RE.finditer(_repair_wrapped_emails(s.text or ""))
        }
        claimed = {author.email.lower() for author in authors if author.email}
        for author in authors:
            email = (author.email or "").lower()
            if not email or email in printed:
                continue
            longer = [full for low, full in printed.items() if low.startswith(f"{email}.")]
            if len(longer) != 1:
                continue
            completed = longer[0]
            if _names_another_author(author, completed, authors):
                continue
            prev = author.email
            author.email = None
            if self._attach_email(author, completed, claimed):
                claimed.discard(email)
            else:
                author.email = prev

    @staticmethod
    def _harvest_sole_author_row(authors: list[PaperAuthor], sentences: list) -> None:
        """The only address of the front matter, in a row without other words, is the sole author's.

        It has to spell the author or stand a few rows below the name, since the journal's or the
        publisher's can be printed there too.
        """
        if len(authors) != 1 or authors[0].email:
            return
        printed = {m[1].lower() for s in sentences for m in _EMAIL_RE.finditer(s.text or "")}
        rows = [s for s in sentences if (s.text or "").strip()]
        beside = [_BESIDE_AN_ADDRESS_RE.sub("", _EMAIL_RE.sub(" ", row.text)) for row in rows]
        at = next((n for n, s in enumerate(rows) if "@" in s.text and not beside[n]), None)
        found = _EMAIL_RE.search(rows[at].text) if at is not None else None
        if len(printed) != 1 or at is None or found is None:
            return
        email = found.group(1)
        name = _fold(f"{authors[0].given} {authors[0].family}")
        is_below_the_name = any(
            row.section_id == rows[at].section_id and _fold(row.text).startswith(name)
            for row in rows[max(0, at - _MAX_ROWS_BELOW_THE_SOLE_AUTHOR) : at]
        )
        is_office = _OFFICE_ADDRESS_RE.search(email.split("@", 1)[0])
        if _spells(authors[0], email) or (is_below_the_name and not is_office):
            authors[0].email = email

    @staticmethod
    def _attach_email(author: PaperAuthor, email: str, claimed: set[str]) -> bool:
        """Attach *email* to *author*; True when the author holds it afterwards.

        Never overwrites a different address and never takes one another author holds.
        """
        wanted = email.lower()
        current = (author.email or "").lower()
        if current:
            return current == wanted
        if wanted in claimed:
            return False
        author.email = email
        claimed.add(wanted)
        return True

    def _harvest_named_footnote_emails(self, authors: list[PaperAuthor]) -> list[list[PaperAuthor]]:
        """Attach "E-mail address(es): x@y (Initials Surname), ..." footnote pairs to authors.

        Reads the whole paper, not the front-matter scope. Each pair goes to the one
        author whose surname and initials fit the printed name (no fit: nothing; two fits:
        the one whom the address spells). Whether the footnote also marks them corresponding
        is decided later (:meth:`_flag_named_footnote_authors`); this returns the groups of
        authors that earned a flag: a "Corresponding author(s)"/"Correspondence"
        phrase opens the sentence or one of the three before it (same section), and
        either that phrase is plural or the window holds exactly one pair.
        """
        sentences = list(getattr(self._document, "sentences", None) or [])
        if not authors or not sentences:
            return []
        index: dict[str, list] | None = None
        claimed = {a.email.lower() for a in authors if a.email}
        groups: list[list[PaperAuthor]] = []
        attached = 0
        steps = _reading_steps(sentences)
        for i, sent in enumerate(sentences):
            text = _repair_wrapped_emails(sent.text or "")
            if "@" not in text:
                continue
            label = _EMAIL_LABEL_RE.search(text)
            if label is None:
                continue
            pairs = list(_NAMED_EMAIL_RE.finditer(text, label.end()))
            if not pairs:
                continue
            if index is None:
                index = _index_authors_by_family(authors)
            window = [
                sentences[j].text or ""
                for j in range(_rows_near(steps, i).start, i)
                if sentences[j].section_id == sent.section_id
            ]
            openers = [*window, text[: label.start()]]
            holders: list[PaperAuthor] = []
            for pair in pairs:
                fits = _authors_named(pair.group(2), index)
                if len(fits) > 1:  # "J. Li" of two: "lijiayou@x.org" is Jiayou Li's
                    fits = [author for author in fits if _is_nothing_but(author, pair.group(1))]
                if len(fits) != 1:
                    continue
                had_email = bool(fits[0].email)
                if self._attach_email(fits[0], pair.group(1), claimed):
                    holders.append(fits[0])
                    attached += not had_email
            if not holders or not any(_CORRESPONDENCE_PHRASE_RE.search(t) for t in openers):
                continue
            plural = any(_PLURAL_CORRESPONDENCE_RE.search(t) for t in openers)
            pairs_in_window = len(pairs) + sum(
                len(_NAMED_EMAIL_RE.findall(t)) for t in window if "@" in t
            )
            if plural or pairs_in_window == 1:
                groups.append(holders)
        if attached:
            logger.info("Attached %d e-mail(s) from name-paired footnotes", attached)
        return groups

    @staticmethod
    def _flag_named_footnote_authors(
        authors: list[PaperAuthor], groups: list[list[PaperAuthor]]
    ) -> None:
        """Mark the authors a name-paired footnote names as corresponding.

        Never adds a flag next to a different flagged author, whether that flag came from
        the LLM, a marker sentence or the envelope glyph: a group is applied only when
        every currently flagged author belongs to it.
        """
        if not groups:
            return
        flagged = {id(a) for a in authors if a.corresponding}
        promoted = 0
        for group in groups:
            if flagged - {id(a) for a in group}:
                continue
            for author in group:
                if not author.corresponding:
                    author.corresponding = True
                    promoted += 1
        if promoted:
            logger.info("Marked %d author(s) corresponding from name-paired footnotes", promoted)

    def _flag_from_marker_glyphs(self, authors: list[PaperAuthor], sentences: list) -> None:
        """Flag the authors who hold an address a bare corresponding glyph points to.

        ``* E-mail: a@x.org (AB); c@y.org`` over the scoped front-matter sentences that print an
        address flags the authors who already own the listed addresses (the star stands for
        "corresponding"). The glyph must be directly followed by the address or an "E-mail:"
        label, so "* These authors contributed equally" never counts. Several owners are taken
        only from one list; separate glyph lines for different owners are left alone.

        A star is not read when it is only the first of a footnote series (another of
        ``† ‡ § ¶ ‖`` directly before an address in scope), when another address follows the
        matched list in the same sentence (a list cut short by a parenthetical that is not
        initials), or for an owner whose address spells a different author's name and not
        their own (an address attached to the wrong author upstream).

        This pass only sets ``corresponding``. It never attaches, moves or replaces an address,
        so an address an author holds (or lacks) is the same before and after.

        Guards: a star that follows author names in the byline must follow this author too;
        an owner is never added next to a different author who is already flagged (by the LLM or
        another marker); and a 3+ author paper never ends with every author flagged.
        """
        if not authors:
            return
        printing = [s for s in sentences if "@" in (s.text or "")]
        if not printing:
            return
        owner_by_email = {a.email.lower(): a for a in authors if a.email}
        if not owner_by_email:
            return

        in_series = any(_SERIES_ADDRESS_RE.search(s.text) for s in printing)
        groups: list[list[PaperAuthor]] = []
        for sent in printing:
            text = sent.text
            for m in _BARE_LIST_RE.finditer(text):
                if in_series and not m.group(0).startswith("✉"):
                    continue  # the star is the first of a * † ‡ series, not "corresponding"
                if _EMAIL_RE.search(text, m.end()):
                    continue  # the list was cut short (a parenthetical that is not initials)
                owners: list[PaperAuthor] = []
                for item in _ITEM_RE.finditer(m.group(0)):
                    email = item.group(1)
                    owner = owner_by_email.get(email.lower())
                    if owner is None or any(owner is o for o in owners):
                        continue
                    if _names_another_author(owner, email, authors):
                        continue  # the address spells someone else: probably attached wrongly
                    owners.append(owner)
                if owners:
                    groups.append(owners)
        if not groups:
            return

        starred, unstarred = _byline_stars(sentences, _index_authors_by_family(authors))
        if starred:
            # a star in the byline marks other authors, and this owner is printed without one
            blocked = unstarred - starred
            groups = [[a for a in g if id(a) not in blocked] for g in groups]
            groups = [g for g in groups if g]
        owner_ids = {id(a) for g in groups for a in g}
        if len(owner_ids) >= 2 and not any(
            len({id(a) for a in g}) == len(owner_ids) for g in groups
        ):
            groups = []  # owners spread over separate lines: no single co-corresponding list

        chosen: list[PaperAuthor] = []
        for group in groups:
            chosen.extend(a for a in group if all(a is not c for c in chosen))
        if not chosen:
            return
        flagged = {id(a) for a in authors if a.corresponding}
        if flagged - {id(a) for a in chosen}:
            return
        added = [a for a in chosen if not a.corresponding]
        for author in added:
            author.corresponding = True
        if len(authors) >= 3 and all(a.corresponding for a in authors):
            for author in added:
                author.corresponding = False
            return
        if added:
            logger.info("Marked %d author(s) corresponding from bare marker glyphs", len(added))

    def _promote_corresponding_from_anchors(
        self, authors: list[PaperAuthor], sentences: list
    ) -> None:
        """Set ``corresponding=True`` on any author whose (already-attached)
        email appears next to an explicit corresponding-author anchor.

        When a marker-bearing sentence itself names email(s), those pairings are
        exhaustive (strict mode) and window/header/footnote proximity is ignored.
        """
        if not authors:
            return
        email_to_author = {a.email.lower(): a for a in authors if a.email and not a.corresponding}
        if not email_to_author:
            return

        strict_emails = self._marker_sentence_emails(sentences, flags_only=True)

        section_meta = {s.section_id: s for s in self.contents.sections}
        footnote_emails_by_sid: dict[int, set[str]] = {}
        footnote_non_corr_sids: set[int] = set()
        for s in sentences:
            sec = section_meta.get(s.section_id)
            st = (
                sec.section_type.value
                if sec and hasattr(sec.section_type, "value")
                else (sec.section_type if sec else "")
            )
            if st == "footnote":
                s_txt = s.text or ""
                if _NON_CORR_STAR_NOTE_RE.search(s_txt):
                    footnote_non_corr_sids.add(s.section_id)
                footnote_emails_by_sid.setdefault(s.section_id, set()).update(
                    m.group(1).lower() for m in _EMAIL_RE.finditer(s_txt)
                )

        promoted = 0
        affinity_only_promoted: list[PaperAuthor] = []
        steps = _reading_steps(sentences)
        for i, sent in enumerate(sentences):
            if "@" not in sent.text:
                continue
            window_indices = [
                j for j in _rows_near(steps, i) if sentences[j].section_id == sent.section_id
            ]
            joined_window = " ".join(sentences[j].text for j in window_indices)
            section = section_meta.get(sent.section_id)
            section_header = (section.header or "") if section else ""
            section_type = (
                section.section_type.value
                if section and hasattr(section.section_type, "value")
                else (section.section_type if section else "")
            )

            anchor_in_window = any(
                _CORRESPONDING_MARKER_RE.search(sentences[j].text) for j in window_indices
            )
            anchor_in_header = bool(_CORRESPONDING_MARKER_RE.search(section_header))
            marvosym_names = (
                [_fold(m.group(1)) for m in _MARVOSYM_ENVELOPE_RE.finditer(sent.text)]
                if section_type == "footnote"
                else []
            )

            for m in _EMAIL_RE.finditer(sent.text):
                email = m.group(1).lower()
                author = email_to_author.get(email)
                if author is None:
                    continue

                marvosym_hit = False
                if marvosym_names and author.given and author.family:
                    g_fold = _fold(author.given)
                    full_fold = _fold(f"{author.given} {author.family}")
                    if len(g_fold) >= 2 and full_fold in marvosym_names:
                        marvosym_hit = True

                footnote_affinity = False
                if (
                    section_type == "footnote"
                    and author.family
                    and (
                        len(footnote_emails_by_sid.get(sent.section_id, ())) < 2
                        or _is_starred_note_of(author, joined_window, authors)
                    )
                    and sent.section_id not in footnote_non_corr_sids
                    and not _NON_CORR_STAR_NOTE_RE.search(joined_window)
                ):
                    family_pat = re.compile(r"\b" + re.escape(author.family) + r"\b", re.IGNORECASE)
                    if family_pat.search(joined_window):
                        footnote_affinity = True
                    else:
                        local_compact = re.sub(r"[^a-z0-9]", "", email.split("@", 1)[0])
                        if any(f and f in local_compact for f in _folds(author.family)):
                            footnote_affinity = True

                if strict_emails:
                    promote = email in strict_emails
                else:
                    promote = (
                        anchor_in_window or anchor_in_header or marvosym_hit or footnote_affinity
                    )
                if promote:
                    author.corresponding = True
                    email_to_author.pop(email, None)
                    promoted += 1
                    if (
                        not strict_emails
                        and not anchor_in_window
                        and not anchor_in_header
                        and not marvosym_hit
                        and footnote_affinity
                    ):
                        affinity_only_promoted.append(author)
            if not email_to_author:
                break

        if len(authors) >= 3 and affinity_only_promoted and all(a.corresponding for a in authors):
            for author in affinity_only_promoted:
                author.corresponding = False
                promoted -= 1

        if promoted:
            logger.info(
                "Promoted %d author(s) to corresponding=True from anchor proximity",
                promoted,
            )

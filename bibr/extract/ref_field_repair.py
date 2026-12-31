"""Deterministic repairs of NER reference fields (post-parse, before finalize).

The NER reference parser (encoder emissions + CRF) segments a reference
correctly far more often than it places the field boundaries correctly. Its
recurring boundary errors are systematic enough to repair from the reference
text itself, without retraining:

* a web reference whose name (the page or product name before the URL) was
  tagged as the author, cut short, or split into an author and a title,
  leaving no usable title;
* a title that runs on past its own end: through the closing quote of a
  quoted title, into the URL, into a "Container, DD.MM.YYYY" dateline or a
  "Place, YYYY" imprint, into a bracketed English translation, a language note
  ("(Hindi)"), an ISBD statement of responsibility ("/ A. A. Yuldashev"), or a
  ", 2024. <notes>" year-and-notes tail;
* an author span that swallowed the title after a dash ("LIPSZYC, Delia —
  Domínio Público"), or a "SURNAME, Given — Title" byline the tagger left
  untagged or cut at the surname ("CHAVES, Antônio — Direito Autoral de
  Radiodifusão, S. Paulo, …");
* a year taken from an access date ("Acesso em: 14 abr. 2022") although the
  reference prints its own publication year, or no year at all although the
  reference prints exactly one;
* an editorial note printed as a list entry of its own ("(This is a series of
  short articles by …)"), which is no reference at all;
* a Vancouver byline that lost its last author's single initial ("Newnham M."
  tagged "Newnham": the tagger reads "M." as the field delimiter), kept the
  colon of a colon-style byline ("…, et al.:"), or a byline tagged as the title
  ("Deppe, U. et al.");
* a byline that stops before the "et al." closing it;
* a title that kept the closing quote of a quoted-title style ("…in Sumatra,”"),
  or a short quoted title right after the byline left untagged ("Ardupilot,
  “MissionPlanner,” https://…");
* a title that ran on into the proceedings after "In:", or over the editors of a
  book into the name of the book;
* a volume tagged as a page or a page as an issue ("(2013) 7.", "5:14");
* a link that took in the date of access printed after it;
* the full stop behind a title or a journal's name.

Each rule fires only on a clear textual signal and leaves fields that look well
formed alone: a cut keeps the part of the title before the signal, sibling
fields are filled only when empty (a year read off an access date is the one
value replaced), and a cut is refused when it would leave less than two words
of title. Rules run on the parser's flat output (PaperReference field names)
together with the parser-input text the spans were cut from.
:func:`repair_ner_reference_fields` is the hook the NER parse path calls, and
:func:`drop_container_stops` the one for the list as a whole.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared patterns
# ---------------------------------------------------------------------------

# A URL, tolerating the "https: //host" split that PDF text extraction leaves
# behind and a URL glued to the preceding word ("Retrieved fromhttp://...").
_URL_RE = re.compile(r"(?:<|〈)?(?:https?\s?:\s?//|www\.)\S+", re.IGNORECASE)

# Phrases that introduce a URL or an access date in a web reference.
_WEB_PHRASE_RE = re.compile(
    r"(?:\b(?:also\s+)?(?:it\s+is\s+)?available\s+(?:at|from|on|online)\b\s*:?"
    r"|\bretrieved\s+(?:from|on)\b"
    r"|\bretrieved\b"
    r"|\b(?:last\s+)?accessed(?:\s+on)?\b\s*:?"
    r"|\baccess\s+date\b\s*:?"
    r"|\[online\]"
    r"|\bonline\s*:"
    r"|\burl\s*:"
    r"|\bdisponível\s+em\b\s*:?"
    r"|\bacesso\s+em\b\s*:?)",
    re.IGNORECASE,
)

_EN_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_MULTILINGUAL_FULL_MONTHS = (
    "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre"
    "|janeiro|fevereiro|março|marco|maio|junho|julho|setembro|outubro|novembro|dezembro"
    "|janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre"
    "|januar|februar|märz|marz|jänner|jaenner|juni|juli|oktober|dezember"
    "|gennaio|febbraio|aprile|maggio|giugno|luglio|settembre|ottobre|dicembre"
)
_MULTILINGUAL_UNAMBIGUOUS_ABBR_MONTHS = "janv|févr|fevr|juil|déc|jän|jaen|mär|maer"
# Short non-English abbreviations that collide with English prose words ("out", "set", "ago", "gen")
# must carry a trailing period to count as a month token.
_MULTILINGUAL_PERIOD_ABBR_MONTHS = "ene|abr|ago|dic|fev|set|out|dez|avr|okt|gen|mag|giu|lug|ott"
_ALL_MONTHS = f"{_EN_MONTHS}|{_MULTILINGUAL_FULL_MONTHS}|{_MULTILINGUAL_UNAMBIGUOUS_ABBR_MONTHS}"

# Access-date phrases: the date after them is when the page was read, never
# the publication year. The match runs from the phrase to the first year
# within 40 characters ("Acesso em: 15 de jun. 2020", "accessed 17 Dec 2017").
_ACCESS_PHRASE_RE = re.compile(
    r"(?:\b(?:last\s+)?accessed(?:\s+on)?|\baccess\s+date|\bretrieved(?!\s+from)(?:\s+on)?"
    r"|\bacess?o\s+em|\bconsultado\s+(?:el|em)|\bconsulté\s+le|\babgerufen\s+am"
    r"|\bgeraadpleegd(?:\s*op)?|\bдата\s+обращения|\bviewed(?:\s+on)?|\bvisited(?:\s+on)?)"
    r"[\s\S]{0,40}?(?<!\d)(?:19|20)\d{2}(?!\d)",
    re.IGNORECASE,
)

# A reference marked in press prints the status as a field of its own: in
# brackets ("(in press)", "(2021 in press)", "[Epub ahead of print]"), between
# field punctuation (". In press.", ", forthcoming,"), opening "Forthcoming in
# <venue>" or a dated "In press 2002", or last before any DOI/URL ("J Synth
# Garden Res in press."). A bare substring search also read "caveats in press
# releases" and "The Darwin Press" as in press, which cost those references
# their year. The APA "in press-a" suffix may be set off by any dash or a space
# in PDF text. ref_extractor imports this pattern; it cannot be imported the
# other way.
_IN_PRESS_STATUS = (
    r"(?:article\s+)?in\s*press(?:\s*[-‐-―−]?\s*[a-z](?![^\W\d_]))?"
    r"|forthcoming|advance\s*online(?:\s+publication)?"
    r"|manuscript\s*submitted(?:\s+for\s+publication)?|epub\s*ahead(?:\s+of\s+print)?"
)
_IN_PRESS_RE = re.compile(
    rf"(?:^|[(\[.,;:/]|(?<!\d)(?:19|20)\d\d[a-z]?)\s*(?:{_IN_PRESS_STATUS})"
    r"(?=\s*(?:[.,;:()\[\]]|$)|\s+in\b|\s+(?:19|20)\d\d\b"
    rf"|\s+\d{{1,2}}\s+(?:{_EN_MONTHS})\b)"
    rf"|\b(?:{_IN_PRESS_STATUS})[\s.)\]]*(?:$|doi\b|https?:)",
    re.IGNORECASE,
)
# Mirrors bibr.extract.ref_extractor._VANCOUVER_YEAR_RE (not imported:
# ref_extractor imports this module).
_VANCOUVER_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[;:]\s*[eE]?\d")
# "n.d.": the reference says it prints no date. Restrict bare "n.d."/"n. d." to
# lowercase/titlecase (or trailing all-caps "N.D.") and accept any case inside
# brackets/parentheses so uppercase author initials ("Smith, N. D. (1996).") are
# never misread as undated.
_NO_DATE_RE = re.compile(
    r"(?:"
    r"[\[(]\s*n\.\s?d\.?\s*[\])]"
    r"|(?<![^\W\d_])(?-i:[Nn]\.\s?d\.)"
    r"|(?<![^\W\d_])(?-i:N\.D\.)(?=\s*$)"
    r")",
    re.IGNORECASE,
)


def _undated(text: str) -> bool:
    """True when the reference is in press or marked "n.d.": a year it prints is not its own."""
    return _IN_PRESS_RE.search(text) is not None or _NO_DATE_RE.search(text) is not None


_YEAR_TOKEN_RE = re.compile(r"(?<![\w.,/-])(1[5-9]\d\d|20\d\d)(?!\d)")
# A full numeric date ("21-01-1983", "18.11.2011", "3/5/2011") prints its year.
_NUMERIC_DATE_RE = re.compile(r"(?<![\w./-])\d{1,2}([-./])\d{1,2}\1(1[5-9]\d\d|20\d\d)(?!\d)")
# Article-history and standard-enactment labels whose dates leak into a
# reference ("Date of acceptance: 29-3-2016", "Recebido: 12/7/2025",
# "Vved. 01.04.2020"): the date is not the cited work's year.
_HISTORY_LABEL_RE = re.compile(
    r"(?:\bdate\s+of\s+\w+|\breceived|\baccepted|\brevised|\bsubmitted|\brecebido|\baceito"
    r"|\bpublicado|\bvved(?:en)?|\bвведен?)\W{0,3}$",
    re.IGNORECASE,
)
_MONTH_END_RE = re.compile(
    rf"\b(?:(?:{_ALL_MONTHS}|spring|summer|autumn|fall|winter)\.?|(?:{_MULTILINGUAL_PERIOD_ABBR_MONTHS})\.)(?:\s+(?:de|del|do|da|du|of))?$",
    re.IGNORECASE,
)
# An inline calendar date ("March 11", "11 March", "June 16") at the end of a
# title head before ", YYYY": the year belongs to the event date inside the
# title ("The Great Earthquake of March 11, 2011"), never as a trailing
# bibliographic publication year.
_MONTH_DAY_END_RE = re.compile(
    rf"(?:\b(?:(?:{_ALL_MONTHS})\.?|(?:{_MULTILINGUAL_PERIOD_ABBR_MONTHS})\.)\s+\d{{1,2}}(?:st|nd|rd|th)?"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:(?:de|del|do|da|du|of)\s+)?(?:(?:{_ALL_MONTHS})\.?|(?:{_MULTILINGUAL_PERIOD_ABBR_MONTHS})\.))$",
    re.IGNORECASE,
)


def _max_plausible_pub_year() -> int:
    """Upper bound on plausible publication years (rejects far-future title years like 2050)."""
    return datetime.date.today().year + 2


# Page or paragraph token prefix ("P.1965", "p. 1965", "pp. 1965", "para. 1965", "§ 1965"):
# a four-digit number immediately after these is a locator, never a publication year.
# Keep single/double-letter tokens with whitespace strictly lowercase so author initials
# ("Smith, P. 1965.", "Choi Y-S. 2025", "Staresina BP. 2023", "Santschi F. 1919", "U.S. 2020")
# are never confused with page prefixes.
_PAGE_TOKEN_BEFORE_RE = re.compile(
    r"(?:(?<![^\W\d_.])(?<!,\s)(?:P|PP)\.|(?:\b(?:p|pp|s|ss|f|ff|[Pp][áa]gs?|[Pp]aras?|[Pp]ar|[Aa]rt|[Ss]ec)\.\s*)|§\s*)$",
)


def _dated_years(text: str, shielded: list[tuple[int, int]]) -> set[int]:
    """Year values printed in a date position outside the ``shielded`` spans.

    A date position is the start of the text, right after an opening bracket,
    a comma / period / semicolon / colon, or a month name ("(2013)", ", 2001.",
    "jan-jun. 2007", "December 2013", "(17 de septiembre de 1787)"), and the
    year is followed by the end of the text, a space or closing punctuation.
    "Coronavirus Disease 2019 (COVID-19)", "Strategy 2014-2023", and "p. 1965"
    are names or page locators, not dates. Only when no year stands in such a
    position do full numeric dates ("21-01-1983") count.
    """
    years = set()
    for match in _YEAR_TOKEN_RE.finditer(text):
        pos = match.start()
        if any(a <= pos < b for a, b in shielded):
            continue
        if _PAGE_TOKEN_BEFORE_RE.search(text[:pos]):
            continue
        after = text[match.end() :]
        after = after[1:] if after[:1].isalpha() and after[:1].islower() else after
        if after and after[0] not in " \t\n.,;:)]":
            continue
        if after[:1] == "." and after[1:2].isdigit():
            continue  # an identifier ("arXiv:1808.02594"), not a date
        before = text[:pos].rstrip()
        if before and before[-1] not in "([,.;:" and not _MONTH_END_RE.search(before):
            continue
        yr = int(match.group(1))
        if yr > _max_plausible_pub_year():
            continue
        years.add(yr)
    if years:
        return years
    # No year in a date position: fall back to full numeric dates, which also
    # print article-history and enactment dates, so they only count alone.
    for match in _NUMERIC_DATE_RE.finditer(text):
        if any(a <= match.start() < b for a, b in shielded):
            continue
        after = text[match.end() :]
        if after and after[0] not in " \t\n.,;:)]":
            continue
        if _HISTORY_LABEL_RE.search(text[: match.start()].rstrip()):
            continue
        yr = int(match.group(2))
        if yr > _max_plausible_pub_year():
            continue
        years.add(yr)
    return years


def _title_span(fields: dict[str, Any], text: str) -> tuple[int, int] | None:
    """Where the tagged title stands in ``text``, if it is found verbatim."""
    title = fields.get("title")
    if isinstance(title, str) and title.strip():
        at = text.find(title.strip())
        if at >= 0:
            return at, at + len(title.strip())
    return None


def _access_spans(text: str, title: tuple[int, int] | None) -> list[tuple[int, int]]:
    """Access-date phrases of ``text``, leaving out the title's own words
    ("… how memories are retrieved", "… paintings viewed by visitors")."""
    spans = [m.span() for m in _ACCESS_PHRASE_RE.finditer(text)]
    if title is None:
        return spans
    return [(a, b) for a, b in spans if not title[0] <= a < title[1]]


def _year_shields(fields: dict[str, Any], text: str) -> list[tuple[int, int]]:
    """Spans of ``text`` whose years are not the reference's own.

    Access dates, URLs and the tagged title: a year inside the title is the
    title's ("… in China, 2016", "Cassiopea xamachana (Bigelow, 1892)
    jellyfish").
    """
    title = _title_span(fields, text)
    shielded = _access_spans(text, title)
    shielded += [m.span() for m in _URL_RE.finditer(text)]
    if title is not None:
        shielded.append(title)
    return shielded


# Typographic double quotes that open a quoted title, with the characters that
# close each. Single quotes are left alone (they double as apostrophes and as
# the inner quotes of a title that starts with a quotation), and so are
# guillemets: Slavic and French styles use them for a name quoted inside the
# title («Biuletyn Informacyjny» żołnierzy …), not to delimit the title.
_DOUBLE_OPEN = "“„"
_DOUBLE_CLOSE = {"“": "”", "„": "“”"}

_LETTER_RE = re.compile(r"[^\W\d_]")

_LANGUAGES = (
    "afrikaans|albanian|arabic|armenian|azerbaijani|basque|belarusian|bengali|bosnian|bulgarian"
    "|catalan|chinese|croatian|czech|danish|dutch|english|estonian|farsi|finnish|french"
    "|georgian|german|greek|gujarati|hebrew|hindi|hungarian|icelandic|indonesian|italian"
    "|japanese|kannada|kazakh|korean|latin|latvian|lithuanian|macedonian|malay|malayalam"
    "|marathi|mongolian|nepali|norwegian|persian|polish|portuguese|punjabi|romanian|russian"
    "|sanskrit|serbian|slovak|slovenian|spanish|swahili|swedish|tamil|telugu|thai|turkish"
    "|ukrainian|urdu|uzbek|vietnamese"
)


def _has_word(text: str, min_letters: int = 2) -> bool:
    """True when ``text`` holds a run of at least ``min_letters`` letters."""
    return re.search(rf"[^\W\d_]{{{min_letters},}}", text or "") is not None


def _clean_cut(text: str) -> str:
    """Strip the separator punctuation a cut leaves on the right of a title."""
    return text.rstrip(" \t\n,;:–—-/").strip()


# ---------------------------------------------------------------------------
# Rules. Each takes (fields, text), mutates ``fields`` in place and returns
# True when it fired.
# ---------------------------------------------------------------------------


def _web_only(tail: str) -> bool:
    """True when ``tail`` carries nothing but URLs, web phrases and dates."""
    # Strip URL-encoded quoted query values wrapped across spaces BEFORE _URL_RE
    # so _URL_RE does not consume the opening "%22" and orphan the middle words.
    rest = re.sub(r"\S*%22[^%]{1,120}%22\S*", " ", tail, flags=re.IGNORECASE)
    rest = _URL_RE.sub(" ", rest)
    # URL residue a line break split off ("…/courses/f all2007/sb5002/…").
    rest = re.sub(r"\S*(?:[/=&_#~%]|\.(?:html?|php|aspx?|pdf|jsp)\b)\S*", " ", rest)
    rest = _WEB_PHRASE_RE.sub(" ", rest)
    rest = re.sub(
        rf"\b(?:{_EN_MONTHS}|{_MULTILINGUAL_FULL_MONTHS})\b\.?", " ", rest, flags=re.IGNORECASE
    )
    rest = re.sub(r"\bn\.\s?d\.?", " ", rest, flags=re.IGNORECASE)
    rest = re.sub(r"\d+(?:st|nd|rd|th)?\b", " ", rest, flags=re.IGNORECASE)
    return not _LETTER_RE.search(rest)


# Where the name of a web resource ends: at its URL, at a web phrase, or at a
# publication date printed right after it ("(n.d.)", "(2015, December 14)",
# ", 2022", ". 2022").
_LEAD_STOP_RE = re.compile(
    rf"{_URL_RE.pattern}|{_WEB_PHRASE_RE.pattern}"
    r"|\(\s*n\.\s?d\.?\s*\)|\(\s*(?:19|20)\d{2}|[.,]\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


_OTHER_SPAN_FIELDS = ("container", "publisher", "editors", "series", "note", "edition")


def _rule_web_lead_title(fields: dict[str, Any], text: str) -> bool:
    """A web reference's lone name is its title.

    "[4] AWS Wavelength. https://aws.amazon.com/wavelength/. Accessed
    2025-07-15." — the tagger reads the page name as an author and emits no
    title, cuts the name short ("Timeline - Overview for "Electrical imp..."
    without "in Publications - Dimensions"), or splits it into an author and a
    title ("Saldırganlığı Önlemeye Yönelik" + "The Effect of Psycho-Education
    ..."). The name is the text from the first tagged span up to the URL, web
    phrase or date that ends it. Fires only when the text starts with that
    span, a split author and title are separated by nothing but spaces,
    everything after the name is URLs, web phrases and dates (so nothing else
    could be the title), the name is one phrase (no sentence break, at most 20
    words), what it gains past the tagged spans is plain words (no comma,
    semicolon or quote), and no other tagged field (container, publisher, ...)
    lies inside it. The name becomes the title; the author span is left as
    tagged.
    """
    authors = fields.get("authors")
    authors = authors.strip() if isinstance(authors, str) else ""
    title = fields.get("title")
    title = title.strip() if isinstance(title, str) else ""
    first = authors or title
    if not first:
        return False
    start = text.find(first)
    if start < 0 or _LETTER_RE.search(text[:start]):
        return False
    pos = start + len(first)
    if authors and title:
        title_at = text.find(title, pos)
        if title_at < 0 or text[pos:title_at].strip():
            return False
        pos = title_at + len(title)
    stop = _LEAD_STOP_RE.search(text, pos)
    if stop is None:
        return False
    # What the name gains past the tagged spans must be plain words: a comma,
    # semicolon or quote there starts the next element ("“Title,” Publisher").
    if re.search(r"[,;“”«»„\"]", _clean_cut(text[pos : stop.start()])):
        return False
    lead = _clean_cut(text[start : stop.start()]).rstrip(".").strip()
    tail = text[stop.start() :]
    if not lead.startswith(first.rstrip(".")) or not _has_word(lead):
        return False
    if lead.rstrip(".") == title.rstrip("."):
        return False
    if not (_URL_RE.search(tail) or _WEB_PHRASE_RE.search(tail)):
        return False
    if not _web_only(tail):
        return False
    # One name, not "Author. Title": a sentence break inside the lead means
    # the title is missing for some other reason.
    if re.search(r"[.!?]\s+[A-ZÀ-ÖØ-ÞА-ЯЁ]", lead) or len(lead.split()) > 20:
        return False
    # When the tagger truncated a web page title mid-token right before an ellipsis
    # ("Electrical imp... in Publications - Dimensions"), a stray container tag on
    # the remainder of that web title should be absorbed rather than blocking repair.
    truncated_at_ellipsis = bool(not authors and title and text[pos:].startswith("..."))
    for name in _OTHER_SPAN_FIELDS:
        if truncated_at_ellipsis and name == "container":
            continue
        value = fields.get(name)
        if isinstance(value, str) and _has_word(value, 3) and value.strip(" ,.;:") in lead:
            return False
    fields["title"] = lead
    if truncated_at_ellipsis:
        cont = fields.get("container")
        if isinstance(cont, str) and cont.strip(" ,.;:") in lead:
            fields["container"] = None
    return True


# "LIPSZYC, Delia — Domínio Público": surname, given name(s), a spaced dash,
# then the title the tagger kept inside the author span.
_AUTHOR_DASH_TITLE_RE = re.compile(
    r"^(?P<author>[^\W\d_][\w'’.-]*(?:\s[\w'’.-]+)?,\s*[^\W\d_][\w'’.-]*(?:\s[\w'’.-]+){0,3})"
    r"\s+[—–]\s+(?P<title>\S.*)$"
)
# "SCHMIDT, Ondřej", "Clark, K. B", "FORNASIN, Alessio – MANFREDINI, Matteo":
# a co-author list joined by spaced dashes (Czech, Slovak, Hungarian and
# Romanian styles), not a title.
_DASH_NAME = r"[^\W\d_][\w'’‟-]*(?:\s[^\W\d_][\w'’‟-]*)?,\s*[^\W\d_][\w'’.-]*(?:\s[\w'’.-]+){0,2}"
_DASH_NAME_LIST_RE = re.compile(rf"{_DASH_NAME}(?:\s+[—–]\s+{_DASH_NAME})*\.?")


def _rule_author_dash_title(fields: dict[str, Any], _text: str) -> bool:
    """Untitled reference whose author span ran on through a dash into the title."""
    if fields.get("title"):
        return False
    authors = fields.get("authors")
    if not isinstance(authors, str):
        return False
    match = _AUTHOR_DASH_TITLE_RE.match(authors.strip())
    if match is None or _DASH_NAME_LIST_RE.fullmatch(match.group("title").strip()):
        return False
    title = _clean_cut(match.group("title")).rstrip(".")
    if not _has_word(title, 3):
        return False
    fields["authors"] = match.group("author").strip()
    fields["title"] = title
    return True


# A web phrase that still waits for its URL ("disponível em", "Retrieved
# from", "Available at:"): no title ends in one.
_DANGLING_LOCATOR_RE = re.compile(r"(?:\b(?:at|from|on|em)|:)\s*$", re.IGNORECASE)


def _url_cut(title: str) -> int | None:
    """Index where a URL or web phrase starts the tail of ``title``, if it does."""
    cut = None
    for rx in (_URL_RE, _WEB_PHRASE_RE):
        match = rx.search(title)
        if match is not None and (cut is None or match.start() < cut):
            cut = match.start()
    if cut is None:
        return None
    if title[:cut].rstrip().endswith("("):
        # "Program (www.seer.cancer.gov) SEER*Stat Database": a URL in
        # parentheses is part of the name when the name goes on after it.
        close = title.find(")", cut)
        if close >= 0 and _LETTER_RE.search(title[close + 1 :]):
            return None
    tail = title[cut:]
    if not _web_only(tail):
        return None
    if not (_URL_RE.search(tail) or re.search(r"\d", tail) or _DANGLING_LOCATOR_RE.search(tail)):
        # "Episodic memories are reconstructed, not retrieved": a web phrase
        # with neither a URL nor a date after it is the title's own last word,
        # unless it is left hanging ("Versão traduzida disponível em", the URL
        # tagged apart).
        return None
    return cut


def _rule_title_url_tail(fields: dict[str, Any], _text: str) -> bool:
    """A title that ends in a URL / access phrase ends before it.

    "Traditional, Complementary and Integrative Medicine https://www.who.int/…"
    and "Brexit: UK Leaves the European Union. Accessed March 20, 2020": the
    tagger ran the title into the web locator. Fires only when everything from
    the URL or web phrase on is web locator and date, and that tail holds a URL
    or a date (so "Terrorist Content Online: Safeguards …", "PAN retrieved from
    MIPAS …" and "… reconstructed, not retrieved" keep their titles).
    """
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    cut = _url_cut(title)
    if cut is None:
        return False
    head = _clean_cut(title[:cut]).rstrip(".").rstrip(" (<〈[").strip()
    if len(head.split()) < 2 or not _has_word(head, 3):
        return False
    fields["title"] = head
    return True


# A thesis or dissertation note ("524 f. Tese (Doutoramento em …)", "PhD
# thesis", "Dissertação (Mestrado …)", "Tesis doctoral", "Thèse"). The French
# word needs its accent: unaccented it is the English "these" ("in these
# proceedings").
_THESIS_NOTE_RE = re.compile(
    r"\b(?:tese|disserta[çc][ãa]o|tesis|thèse|thesis|dissertation)\b", re.IGNORECASE
)


def _thesis_subtitle(runon: str, title: str, text: str) -> bool:
    """True when ``runon`` (the title past its closing quote) is a thesis subtitle.

    A thesis has no container for the title to run into, so what follows the
    quotation is the title's own subtitle ("“Somos as pessoas que temos de
    escolher …”. Infância e cenários de participação pública: …. 2014. 524 f.
    Tese …"). Holds when the reference prints a thesis note after the tagged
    title and the run-on part is a phrase of at least three words without one.
    """
    if len(runon.split()) < 3 or _THESIS_NOTE_RE.search(runon):
        return False
    at = text.find(title)
    return at >= 0 and _THESIS_NOTE_RE.search(text, at + len(title)) is not None


def _rule_title_quote_runon(fields: dict[str, Any], text: str) -> bool:
    """A quoted title ends at its closing quote: cut what the tagger ran on into.

    Quoted-title styles print “Title,” Container … / “Title”. Container …; the
    tagger often keeps the container (and more) in the title. Fires only when
    no container was tagged, a typographic double quote opens the title (in
    the title or right before it in the reference), its first closing quote
    sits next to a comma or period (",”", ".”", "”.", "”,"), and more text
    follows. A quotation that merely starts the title ("“I spy with my little
    eye!”: Breadth of attention …") is not cut, nor is the subtitle that
    follows the quotation in a thesis title (:func:`_thesis_subtitle`), and
    titles the tagger already ended at the quote are left as they are. The
    kept title is the text between the quotes.
    """
    title = fields.get("title")
    if not isinstance(title, str) or not title.strip():
        return False
    if fields.get("container"):
        # A container was tagged after the title, so the text past the quote
        # is title ("“Mini-Mental State”. A practical method for grading …").
        return False
    stripped = title.strip()
    if stripped[0] in _DOUBLE_OPEN:
        opener, body = stripped[0], stripped[1:]
    else:
        at = text.find(stripped[:40])
        before = text[:at].rstrip() if at > 0 else ""
        if not before or before[-1] not in _DOUBLE_OPEN:
            return False
        opener, body = before[-1], stripped
    positions = [body.find(c) for c in _DOUBLE_CLOSE[opener] if c in body]
    if not positions:
        return False
    close = min(positions)
    head = body[:close]
    if opener in head:
        return False  # nested or re-opened quote: boundary unclear
    after = body[close + 1 :]
    if not (head.rstrip("’'").endswith((",", ".")) or after.startswith((",", "."))):
        return False
    if not _has_word(after, 2):
        return False
    if _thesis_subtitle(after, stripped, text):
        return False
    head = _clean_cut(head).strip()
    if head.endswith(".") and not head.endswith(".."):
        head = head[:-1].rstrip()
    if len(head.split()) < 2 or not _has_word(head, 3):
        return False
    fields["title"] = head
    return True


# DD.MM.YYYY, or "Month[/Month] [DD,] YYYY", closing a news item's dateline.
_DATELINE_DATE = (
    rf"(?:\d{{1,2}}\.\d{{1,2}}\.(?:19|20)\d{{2}}"
    rf"|(?:{_EN_MONTHS})\.?(?:\s*/\s*(?:{_EN_MONTHS})\.?)?\s+(?:\d{{1,2}},\s+)?(?:19|20)\d{{2}})"
)
# The outlet opens a new sentence after the title: a comma there is the
# title's own place-and-date ending ("… - Skagit County, Washington, March
# 2020", "Progress report, Phase II, March 2019").
_DATELINE_TAIL_RE = re.compile(
    rf"\.\s+(?P<container>[^.,\[\]]{{2,60}}?)[.,]\s+(?P<date>{_DATELINE_DATE})\.?\s*$",
    re.IGNORECASE,
)
_BARE_DATE_TAIL_RE = re.compile(
    r",\s+(?P<date>\d{1,2}\.\d{1,2}\.(?:19|20)\d{2})\.?\s*$",
)


def _fill_year(fields: dict[str, Any], date: str) -> None:
    if fields.get("year"):
        return
    match = re.search(r"(?:19|20)\d{2}", date)
    if match is not None:
        fields["year"] = int(match.group(0))


def _rule_title_dateline_tail(fields: dict[str, Any], _text: str) -> bool:
    """Cut a trailing ". Container, 18.11.2011" / ". Foreign Affairs. January 2013".

    News and magazine items print Title. Outlet, DD.MM.YYYY; the tagger keeps
    the outlet and the date in the title. The container and year are filled
    only when the tagger left them empty.
    """
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    match = _DATELINE_TAIL_RE.search(title)
    if match is not None:
        head = _clean_cut(title[: match.start()])
        container = match.group("container").strip()
        if len(head.split()) >= 2 and len(container.split()) <= 6 and _has_word(container):
            fields["title"] = head
            if not fields.get("container"):
                fields["container"] = container
            _fill_year(fields, match.group("date"))
            return True
    match = _BARE_DATE_TAIL_RE.search(title)
    if match is not None:
        head = _clean_cut(title[: match.start()])
        if len(head.split()) >= 2:
            fields["title"] = head
            _fill_year(fields, match.group("date"))
            return True
    return False


# GOST 7.1 general material designations: part of the record, not the title.
_MATERIAL_MARK_RE = re.compile(
    r"\s*\[(?:электронный\s+ресурс|текст|electronic\s+resource|text|elektronnyi\s+resurs)\]\s*\.?\s*$",
    re.IGNORECASE,
)
_ENGLISH_FUNCTION_WORDS = frozenset(
    {"the", "of", "and", "in", "to", "for", "on", "with", "is", "are", "has", "have", "will"}
    | {"its", "as", "by", "from", "at", "an", "a"}
)


def _rule_title_translation_bracket(fields: dict[str, Any], _text: str) -> bool:
    """Strip a trailing bracketed English translation or a GOST material mark.

    "V Iuzhnoi Koree poiavitsia ... baza SShA [South Korea will have the
    world’s largest U.S. military base]." — transliterated and Cyrillic
    references print the English translation in brackets after the original
    title. Fires only when the bracket closes the title, the bracket reads as
    English (English function words) and the original does not.
    """
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    fired = False
    mark = _MATERIAL_MARK_RE.search(title)
    if mark is not None:
        head = _clean_cut(title[: mark.start()])
        if not _has_word(head, 3):
            return False
        title = head
        fields["title"] = title
        fired = True
    match = re.search(r"\s\[(?P<tr>[^\[\]]{8,})\]\s*\.?\s*$", title)
    if match is None:
        return fired
    head = _clean_cut(title[: match.start()])
    words_head = re.findall(r"[^\W\d_]+", head.lower())
    words_tr = re.findall(r"[^\W\d_]+", match.group("tr").lower())
    if len(words_head) < 2 or len(words_tr) < 2:
        return fired
    if not any(w in _ENGLISH_FUNCTION_WORDS for w in words_tr):
        return fired
    if any(w in _ENGLISH_FUNCTION_WORDS and len(w) > 1 for w in words_head):
        return fired
    fields["title"] = head
    return True


# The note ends the title when a period, comma or semicolon (or nothing)
# follows it; a colon after it opens the subtitle ("… fabrica (Latin): On the
# fabric …"), so the note is inside the title.
_LANGUAGE_NOTE_RE = re.compile(
    rf"\s*[(\[]\s*(?:in\s+)?(?:{_LANGUAGES})(?:\s+(?:language|text|version))?\s*[)\]]"
    r"(?=\s*(?:[.,;]|$))",
    re.IGNORECASE,
)


def _rule_title_language_note(fields: dict[str, Any], _text: str) -> bool:
    """A language note ("(Hindi)", "(in Russian)") ends the title.

    "Netra Yog Chikitsa (Hindi). Yog Prakshikshan" — the note closes the title
    and whatever follows it (edition, series, publisher) is not title text.
    """
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    match = _LANGUAGE_NOTE_RE.search(title)
    if match is None:
        return False
    head = _clean_cut(title[: match.start()])
    if not _has_word(head, 3):
        return False
    fields["title"] = head
    return True


_INITIALS_NAME_RE = re.compile(
    r"^\s*(?:[^\W\d_]\.\s?){1,3}\s*[^\W\d_]{2,}|^\s*[^\W\d_]{2,}\s(?:[^\W\d_]\.\s?){1,3}"
)


# ISBD / GOST editorial statement of responsibility after " / "
# (" / за заг. ред.", " / под ред.", " / отв. ред.", " / edited by").
_RESPONSIBILITY_INTRO_RE = re.compile(
    r"^(?:за\s+(?:заг\.?\s*)?(?:ред|заг)|під\s+ред|под\s+(?:общ\.?\s*)?ред|отв\.?\s*ред"
    r"|ред\.?\s*кол|ed(?:s|ited)?\.?\s+by|hrsg\.?\s+von|sous\s+la\s+dir)\b",
    re.IGNORECASE,
)


_ISBD_NON_SURNAME_ABBRS = frozenset(
    {"St", "Jr", "Sr", "Dr", "Mr", "Ms", "Ch", "Ph", "Th", "Yu", "Ya"}
)
_ISBD_IMPRINT_START_RE = re.compile(
    r"(?:[^\W\d_][^.,;:]{0,40}\s*:\s*\S"
    r"|(?:1[5-9]|20)\d{2}\b"
    r"|\d+\s*(?:p|pp|с|стр|s)\b"
    r"|[^\W\d_][^.\n]{0,40},\s*(?:1[5-9]|20)\d{2}\b)"
)
_ISBD_ET_AL_END_RE = re.compile(r"\b(?:et\s+al|та\s+ін|и\s+др|u\.\s*a)$", re.IGNORECASE)


def _extract_responsibility_authors(rest: str) -> str | None:
    """Extract only the author clause from an ISBD/GOST statement of responsibility.

    Stops before ISBD area boundaries (``;``, ``/``, ``. —``, ``. Location: Publisher, YYYY``,
    or a full stop terminating a surname / ``et al.``) so publication imprints and years never
    leak into ``authors``.
    """
    r_strip = rest.lstrip()
    if r_strip.startswith("[") and "]" in r_strip:
        cand = r_strip[1 : r_strip.find("]")]
    elif r_strip.startswith("(") and ")" in r_strip:
        cand = r_strip[1 : r_strip.find(")")]
    else:
        cand = re.split(r"\s*[;/]\s*|\.\s*[-–—]\s+", r_strip, maxsplit=1)[0]
        for m in re.finditer(r"\.\s+", cand):
            before = cand[: m.start()]
            after = cand[m.end() :]
            tok_m = re.search(r"[^\W\d_]+$", before)
            tok = tok_m.group(0) if tok_m else ""
            is_initial = len(tok) == 1 or tok in _ISBD_NON_SURNAME_ABBRS
            if (
                _ISBD_IMPRINT_START_RE.match(after) is not None
                or _ISBD_ET_AL_END_RE.search(before) is not None
                or (len(tok) >= 2 and not is_initial)
            ):
                cand = before
                break
        if ":" in cand:
            cand = cand.split(":", 1)[0]
    cand = cand.strip(" ,.;:[]()")
    if not cand or re.search(r"(?<!\d)(?:1[5-9]|20)\d{2}(?!\d)", cand):
        return None
    if _has_word(cand, 3) and _RESPONSIBILITY_INTRO_RE.match(cand) is None:
        return cand
    return None


def _rule_title_responsibility(fields: dict[str, Any], _text: str) -> bool:
    """Cut an ISBD / GOST statement of responsibility (" / A. A. Yuldashev").

    Library-catalogue styles print Title / Author names (optionally bracketed:
    " / [Ю.П. Битяк, ...]") or editorial responsibility (" / за заг. ред. ...");
    the tagger keeps those names (and whatever follows) in the title. Fires on
    a spaced slash followed by initials-and-surname, an editorial-responsibility
    introducer, or one of the reference's own author surnames.
    """
    title = fields.get("title")
    if not isinstance(title, str) or " / " not in title:
        return False
    idx = title.find(" / ")
    head = _clean_cut(title[:idx])
    rest = title[idx + 3 :]
    if len(head.split()) < 2:
        return False
    rest_unbracketed = rest.lstrip("[(")
    signal = (
        _INITIALS_NAME_RE.match(rest_unbracketed) is not None
        or _RESPONSIBILITY_INTRO_RE.match(rest_unbracketed) is not None
    )
    if not signal:
        authors = fields.get("authors")
        if isinstance(authors, str):
            surnames = {
                w.lower()
                for w in re.findall(r"[^\W\d_]{3,}", authors)
                if w.lower() not in {"and", "und", "et", "al"}
            }
            first = re.findall(r"[^\W\d_]{3,}", rest[:60])
            signal = any(w.lower() in surnames for w in first[:4])
    if not signal:
        return False
    fields["title"] = head
    # In ISBD/GOST 4+ author entries ("Title / [A. B. Surname, ...] ; ed. ..."),
    # the responsibility clause carries the work's authors when none were tagged.
    if (
        not (fields.get("authors") or "").strip()
        and _RESPONSIBILITY_INTRO_RE.match(rest_unbracketed) is None
        and _INITIALS_NAME_RE.match(rest_unbracketed) is not None
    ):
        cand = _extract_responsibility_authors(rest)
        if cand is not None:
            fields["authors"] = cand
    return True


_CASE_DOCKET_RE = re.compile(r"\d+/\d+")


def _rule_case_docket_author_prefix(fields: dict[str, Any], text: str) -> bool:
    """Merge a legal case/docket prefix mis-tagged as ``authors`` back into a lowercase title.

    Legal decisions like ``Справа 755/9215/15-ц (провадження № 14-382цс19): постанова ...``
    carry a numeric docket number with a slash before a colon and a lowercase
    subtitle; the tagger occasionally places the docket token in ``authors`` and
    starts ``title`` after the colon.
    """
    authors = fields.get("authors")
    title = fields.get("title")
    if not isinstance(authors, str) or not isinstance(title, str):
        return False
    authors_s = authors.strip()
    title_s = title.strip()
    if not authors_s or not title_s or not title_s[0].islower():
        return False
    if _CASE_DOCKET_RE.search(authors_s) is None:
        return False
    a_at = text.find(authors_s)
    if a_at < 0 or _LETTER_RE.search(text[:a_at]):
        return False
    t_at = text.find(title_s, a_at + len(authors_s))
    if t_at < 0 or t_at - (a_at + len(authors_s)) > 80:
        return False
    if ":" not in text[a_at + len(authors_s) : t_at]:
        return False
    fields["title"] = text[a_at : t_at + len(title_s)].strip()
    fields["authors"] = None
    return True


_YEAR_NOTES_TAIL_RE = re.compile(
    r"^(?P<head>.{8,}?)[,.]\s+(?P<year>(?:19|20)\d{2})[a-z]?\.(?:\s+|(?=[A-ZÀ-ÖØ-ÞА-ЯЁ]))(?P<rest>\S.*)$",
    re.DOTALL,
)
_TITLE_END_COMMA_YEAR_RE = re.compile(
    r"^(?P<head>.{8,}?),\s+(?P<year>(?:19|20)\d{2})[a-z]?\.?\s*$",
    re.DOTALL,
)


def _rule_title_year_tail(fields: dict[str, Any], text: str) -> bool:
    """ "Title, 2024. <notes>" when no year was tagged: the year ends the title.

    The tagger found no year, and the title carries ", YYYY." / ". YYYY."
    followed by more text (product notes, "488 f. Tese ...", or a glued
    "2009.Institute"), OR ends with ", YYYY" directly before a web phrase / URL
    when no other publication year appears outside the title: the year is the
    reference's own and everything from it on is not title text. When a
    capitalised phrase follows the year and the reference prints a different
    year as a date outside the title ("… Niigata Earthquake of June 16, 1964.
    Part 2. … Bull. Earthq. Res. Inst. 43, 237–239 (1965)."), the year is the
    title's own and the rule leaves it to ``year_from_text``. An in-press or
    "n.d." reference has no year of its own, so the year stays in its title.
    """
    if fields.get("year") or _undated(text):
        return False
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    match = _YEAR_NOTES_TAIL_RE.match(title)
    if match is not None:
        head = _clean_cut(match.group("head"))
        if len(head.split()) < 2 or not _has_word(match.group("rest"), 2):
            return False
        if _MONTH_DAY_END_RE.search(head):
            return False
        year = int(match.group("year"))
        if year > _max_plausible_pub_year():
            return False
        if match.group("rest")[:1].isupper():
            # Volume, pages or thesis notes after the year ("17, 386", "264f.",
            # "no 57") keep it the reference's even when a later year prints: a
            # segment holding two works shows the second work's year there.
            outside = _dated_years(text, _year_shields(fields, text))
            if outside and year not in outside:
                return False
        fields["title"] = head
        fields["year"] = year
        return True
    if _IMPRINT_TAIL_RE.match(title) is not None:
        return False
    end_match = _TITLE_END_COMMA_YEAR_RE.match(title)
    if end_match is None:
        return False
    head = _clean_cut(end_match.group("head"))
    if len(head.split()) < 2 or _MONTH_DAY_END_RE.search(head):
        return False
    year = int(end_match.group("year"))
    if year > _max_plausible_pub_year():
        return False
    outside = _dated_years(text, _year_shields(fields, text))
    if outside:
        return False
    span = _title_span(fields, text)
    if span is None:
        return False
    after = text[span[1] :].lstrip(" .;")
    if not after or not (_URL_RE.search(after) or _WEB_PHRASE_RE.search(after)):
        return False
    fields["title"] = head
    fields["year"] = year
    return True


_IMPRINT_TAIL_RE = re.compile(
    r"^(?P<head>.{8,}?)\.\s+(?P<imprint>[A-ZÀ-ÖØ-ÞА-ЯЁ][^.\d]{0,60}?),\s+"
    r"(?P<year>(?:19|20)\d{2})[a-z]?\.?\s*$",
    re.DOTALL,
)


def _rule_title_imprint_tail(fields: dict[str, Any], text: str) -> bool:
    """ "Title. Brasília, DF, 2011" when no year was tagged: cut the imprint.

    Place-and-year (or place, publisher and year) imprints close book and
    report references; the tagger kept one inside the title and found no year.
    Fires only when no year was tagged and the title ends in a sentence of at
    most six words that starts with a capital and ends in ", YYYY", and the
    reference is neither in press nor "n.d." (its title then holds the year).
    """
    if fields.get("year") or _undated(text):
        return False
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    match = _IMPRINT_TAIL_RE.match(title.strip())
    if match is None or len(match.group("imprint").split()) > 6:
        return False
    year = int(match.group("year"))
    if year > _max_plausible_pub_year():
        return False
    head = _clean_cut(match.group("head"))
    if len(head.split()) < 3:
        return False
    fields["title"] = head
    fields["year"] = year
    return True


def _year_positions(text: str, year: int) -> list[int]:
    return [m.start() for m in re.finditer(rf"(?<!\d){year}(?!\d)", text)]


def _rule_year_not_page_token(fields: dict[str, Any], text: str) -> bool:
    """Clear a year the tagger read off a page/paragraph token ("P.1965", "p. 1965")."""
    year = fields.get("year")
    if not isinstance(year, int):
        return False
    hits = _year_positions(text, year)
    if not hits or not all(_PAGE_TOKEN_BEFORE_RE.search(text[:p]) for p in hits):
        return False
    fields["year"] = None
    return True


def _rule_year_not_access_date(fields: dict[str, Any], text: str) -> bool:
    """A year read off an access date yields to the reference's own year.

    "... Belo Horizonte, 31 dez. 1969. Disponível em: <...>. Acesso em: 14
    abr. 2022." — the tagger took 2022 from the access date. Fires only when
    every occurrence of the tagged year sits inside an access-date phrase or a
    URL, and exactly one other year value is printed outside them and the
    tagged title (whose own "retrieved" or "viewed" is no access phrase).
    """
    year = fields.get("year")
    if not isinstance(year, int):
        return False
    title = _title_span(fields, text)
    shielded = _access_spans(text, title)
    if not shielded:
        return False
    shielded += [m.span() for m in _URL_RE.finditer(text)]

    def inside(pos: int) -> bool:
        return any(a <= pos < b for a, b in shielded)

    hits = _year_positions(text, year)
    if not hits or not all(inside(p) for p in hits):
        return False
    others = _dated_years(text, shielded if title is None else [*shielded, title])
    others.discard(year)
    if len(others) != 1:
        return False
    fields["year"] = others.pop()
    return True


def _rule_year_from_text(fields: dict[str, Any], text: str) -> bool:
    """No year tagged: take the one year the reference prints as a date.

    "MUNFORD, D; LIMA, M. E. C. De C. Ensinar Ciências por Investigação: …
    Revista ensaio, V. 9, n. 1, 72-89, jan-jun. 2007. Disponível em: <…>.
    Acesso em: 15 de jun. 2020." — the tagger emitted no year. Fires only when
    no year was tagged and exactly one year value stands in a date position
    outside the title, URLs and access dates; the other fields are left as
    they are.
    """
    if fields.get("year"):
        return False
    if _undated(text) or _VANCOUVER_YEAR_RE.search(text):
        # In-press and "n.d." references carry no year; Vancouver
        # "2024;171:54" tails are filled more precisely by the finalize step's
        # backfill.
        return False
    years = _dated_years(text, _year_shields(fields, text))
    if len(years) != 1:
        return False
    fields["year"] = years.pop()
    return True


# "CHAVES, Antônio — Direito Autoral de Radiodifusão, S. Paulo, Ed. …": a
# byline of a surname in capitals and the given names (words, or initials
# such as "V." and "J.-P."), a spaced dash, then the title up to the comma
# before the imprint or source. A period after a given name ends the byline
# ("BAY, József. Lengyel – Kastélypark" is a title with a dash).
_GIVEN_NAME = r"(?:[^\W\d_]\.(?:-?[^\W\d_]\.)*|[^\W\d_][\w'’-]*)"
_DASH_BYLINE_RE = re.compile(
    r"(?P<byline>(?P<surname>[^\W\d_][\w'’-]*(?:\s[^\W\d_][\w'’-]*)?),\s*"
    rf"{_GIVEN_NAME}(?:\s{_GIVEN_NAME}){{0,3}})\s+[—–]\s+(?=\S)"
)
# What follows the dash is another "Surname, Given" byline (a co-author list
# joined by dashes, "EBEL, Petr – SCHMIDT, Ondřej. Z Trevisa …"): not a title.
_BYLINE_AFTER_DASH_RE = re.compile(
    r"[^\W\d_][\w'’‟-]*(?:\s[^\W\d_][\w'’‟-]*)?,\s*[^\W\d_][\w'’.-]*(?:\s[^\W\d_][\w'’.-]*){0,3}?"
    r"\s*(?:[—–(:;\[]|\.(?:\s|$)|$)"
)
# Where the title after a dash byline ends: at its first comma, or at a period
# closing a word ("… Colombiana. RIDI").
_DASH_TITLE_END_RE = re.compile(r",\s|(?<=[^\W\d_]{3})\.(?:\s|$)")


def _rule_dash_byline(fields: dict[str, Any], text: str) -> bool:
    """ "SURNAME, Given — Title, Place, Publisher Year": the dash ends the byline.

    The tagger misreads this style's byline: it tags nothing but the source
    ("CHAVES, Antônio — Direito Autoral de Radiodifusão, S. Paulo, Ed. Rev. dos
    Tribunais 1952"), only the surname ("HAMMES"), or the surname with the
    given names starting the title ("FIGUEIREDO" + "Guilherme — Defesa de
    alguns pontos …"). Fires only when the text opens with a surname in
    capitals, a comma, one to four given names and a spaced dash; the tagged
    author, if any, lies inside that byline; no title was tagged, or the tagged
    one starts before the dash; and what follows the dash is neither another
    byline nor a word in capitals ("KRÁL Pavel."). The byline becomes the
    author. A tagged title keeps its end and loses only what precedes the
    dash; an untagged one runs from the dash to its first comma, a period
    closing a word, or the first span tagged as another field, whichever comes
    first. A title the tagger started after the dash is left as it is.
    """
    lead = len(text) - len(text.lstrip())
    match = _DASH_BYLINE_RE.match(text, lead)
    if match is None:
        return False
    surname = match.group("surname")
    if surname != surname.upper():
        return False
    body = match.end()
    rest = text[body:]
    first_word = rest.split(maxsplit=1)[0].strip(".,;:")
    if _BYLINE_AFTER_DASH_RE.match(rest) or (
        len(first_word) >= 3 and first_word.isalpha() and first_word.isupper()
    ):
        return False
    byline = match.group("byline").strip()
    authors = fields.get("authors")
    authors = authors.strip() if isinstance(authors, str) else ""
    if authors and not byline.startswith(authors.rstrip(".").rstrip()):
        return False
    title = fields.get("title")
    title = title.strip() if isinstance(title, str) else ""
    end = len(text)
    tagged_end = None
    if title:
        at = text.find(title, lead)
        if at < 0 or at >= body:
            return False
        if at + len(title) > body:
            tagged_end = at + len(title)
    if tagged_end is not None:
        end = tagged_end
    else:
        stop = _DASH_TITLE_END_RE.search(text, body)
        if stop is not None:
            end = stop.start()
    for name in (*_OTHER_SPAN_FIELDS, "year"):
        value = fields.get(name)
        if value is None or value == "":
            continue
        at = text.find(str(value).strip(" ,.;:"), body)
        if at >= 0:
            end = min(end, at)
    new_title = _clean_cut(text[body:end]).rstrip(".").strip()
    if len(new_title.split()) < 2 or not _has_word(new_title, 3):
        return False
    fields["authors"] = byline
    fields["title"] = new_title
    return True


# One parenthesised sentence and nothing else, with no number in it.
_EDITORIAL_NOTE_RE = re.compile(r"\((?P<body>[^()\d]+[.!?])\s*\)\.?")


def _rule_editorial_note(fields: dict[str, Any], text: str) -> bool:
    """A list entry that is one sentence in parentheses is a note, not a reference.

    "(This is a series of short articles by Adler and various pupils which
    show in more detail the general theory.)" annotates the entry above it;
    the tagger reads it as a title and the reference list gains an entry that
    matches nothing. Fires when the whole text is a parenthesised sentence of
    at least four words with no digit (so no year, volume or page) and a field
    was tagged; every field is cleared, so the entry is dropped.
    """
    match = _EDITORIAL_NOTE_RE.fullmatch(text.strip())
    if match is None or len(match.group("body").split()) < 4:
        return False
    tagged = [name for name, value in fields.items() if value not in (None, "", [], False)]
    if not tagged:
        return False
    for name in tagged:
        fields[name] = None
    return True


# A byline that ends in a family name ("Newnham", "Al-Shahi", "Ferrières"): a
# capitalised word holding a lowercase letter, so not an initial.
_SURNAME_END_RE = re.compile(
    r"(?:^|[\s,;])[A-ZÀ-ÖØ-Þ][^\W\d_]*[a-zß-öø-ÿ][^\W\d_]*(?:[-'’][^\W\d_]+)*$"
)
# One or two initials right after it, closed by "." or ":" and a space (or the
# end): "Newnham M. COVID-19 …", "Gauja A: Party reform …".
_FINAL_INITIAL_RE = re.compile(r"\s+([A-ZÀ-ÖØ-Þ]{1,2})(?=[.:](?:\s|$))")


def _rule_author_final_initial(fields: dict[str, Any], text: str) -> bool:
    """Give the last author back the single initial the tagger left out.

    Vancouver bylines close with the last author's initials and a period or a
    colon. With one initial ("Loo J, Spittle DA, Newnham M. COVID-19 …") the
    tagger reads "M." as the field delimiter and tags it O, so the byline ends
    at "Newnham"; with two ("Smith JK.") it does not. Fires only when the
    tagged byline is found verbatim, ends in a family name (not an initial),
    and is followed directly by one or two capitals closed by "." or ":", and
    the title does not start at those capitals ("M. tuberculosis …"). The
    byline is extended over them.
    """
    authors = fields.get("authors")
    if not isinstance(authors, str):
        return False
    byline = authors.rstrip()
    if not byline or not _SURNAME_END_RE.search(byline):
        return False
    at = text.find(byline)
    if at < 0:
        return False
    match = _FINAL_INITIAL_RE.match(text, at + len(byline))
    if match is None:
        return False
    title = fields.get("title")
    if isinstance(title, str) and title.strip() and text.find(title.strip(), at) == match.start(1):
        return False
    fields["authors"] = f"{byline} {match.group(1)}"
    return True


# Names like "Cloninger, C.R.," up to the year. An accent that the PDF prints
# apart from its letter can stand before the initials ("Kähonen, ¨ M.").
_STRAY_ACCENT = r"[¨´`ˆ˜˘]\s*"
_FURTHER_NAMES_RE = re.compile(
    r"\s*((?:(?:&\s+)?(?:and\s+)?(?!and\s)(?:[^\W\d_][\w'’-]*\s+){0,3}[^\W\d_][\w'’-]+,"
    rf"\s*(?:{_STRAY_ACCENT})?[^\W\d_a-zß-ÿ]\.(?:[\s-]*[^\W\d_a-zß-ÿ]\.){{0,3}},?\s+)+)"
    r"(?=\(?(?:19|20)\d\d[a-z]?\b)"
)


def _rule_author_list_cut(fields: dict[str, Any], text: str) -> bool:
    """Give a byline that ends in a comma the names printed after it.

    In a long list the tagger can stop halfway ("Zwir, I., Arnedo, J.," before
    "Konte, B., Yang, S.S., 2020."). Only names in the form of the family name,
    a comma and initials may stand between its end and the year.
    """
    authors = fields.get("authors")
    if not isinstance(authors, str) or not authors.rstrip().endswith(".,"):
        return False
    byline = authors.rstrip()
    at = text.find(byline)
    match = _FURTHER_NAMES_RE.match(text, at + len(byline)) if at >= 0 else None
    if match is None:
        return False
    names = re.sub(rf"(?<=,)\s*{_STRAY_ACCENT}", " ", match.group(1))
    fields["authors"] = f"{byline} {names.strip()}"
    return True


def _rule_author_trailing_colon(fields: dict[str, Any], _text: str) -> bool:
    """ "Kling CC, Kunegis J, Hartmann H, et al.: Voting behaviour …": the colon
    that closes a colon-style byline is punctuation, not part of the author list."""
    authors = fields.get("authors")
    if not isinstance(authors, str) or not authors.rstrip().endswith(":"):
        return False
    cut = authors.rstrip().rstrip(":").rstrip()
    if not _has_word(cut):
        return False
    fields["authors"] = cut
    return True


# "et al." right behind the last tagged name, with what separates the two: "Smith J,
# et al.", "Deppe, U. et al.", "Smith J, & et. al".
_PRINTED_ET_AL_RE = re.compile(
    r"\.?\s*(?:[,;]\s*)?(?:(?:&|and)\s+)?(?:\.\s?\.\s?\.|…)?\s*\bet\.?\s*al\b\.?",
    re.IGNORECASE,
)


def _rule_author_et_al(fields: dict[str, Any], text: str) -> bool:
    """Keep the "et al." that closes a shortened author list.

    The tagger ends the byline at the last name it reads, so "Smith J, Jones K, et
    al." came out as if the work had two authors. Fires only when the tagged byline
    is found in the text and "et al." is the next thing printed after it.
    """
    authors = fields.get("authors")
    if not isinstance(authors, str):
        return False
    byline = " ".join(authors.split()).rstrip(" ,;")
    if not _has_word(byline, 1):
        return False
    printed = " ".join(text.split())
    at = printed.find(byline)
    match = _PRINTED_ET_AL_RE.match(printed, at + len(byline)) if at >= 0 else None
    if match is None:
        return False
    fields["authors"] = printed[at : match.end()]
    return True


# A hyphenated initial broken at the line end keeps the line break's space:
# "Falk, L.- S.". Both sides are single initials, so "Adler, K.- Falk, L." stays.
_INITIAL_HYPHEN_BREAK_RE = re.compile(r"(?<![^\W\d_])([A-ZÀ-ÖØ-Þ]\.-)\s+(?=[A-ZÀ-ÖØ-Þ]\.)")


def _rule_author_initial_hyphen_break(fields: dict[str, Any], _text: str) -> bool:
    authors = fields.get("authors")
    if not isinstance(authors, str):
        return False
    closed = _INITIAL_HYPHEN_BREAK_RE.sub(r"\1", authors)
    if closed == authors:
        return False
    fields["authors"] = closed
    return True


# A byline tagged as the title: "Surname, I. et al." and nothing else.
_ET_AL_BYLINE_RE = re.compile(
    r"[A-ZÀ-ÖØ-Þ][^\W\d_]*[a-zß-öø-ÿ][^\W\d_]*(?:[-'’][^\W\d_]+)*,"
    r"\s*(?:[A-ZÀ-ÖØ-Þ]\.\s?-?){1,3}\s*,?\s*et\s+al\.?"
)


def _rule_title_et_al_byline(fields: dict[str, Any], _text: str) -> bool:
    """ "Deppe, U. et al. Nature 326, 1-2 (1987).": the tagger reads the byline of
    a Nature-style note as its title and leaves the authors empty. Fires only
    when no authors were tagged and the whole title is "Surname, I. et al.";
    it moves to the authors and the title is cleared."""
    if fields.get("authors"):
        return False
    title = fields.get("title")
    if not isinstance(title, str) or not _ET_AL_BYLINE_RE.fullmatch(title.strip()):
        return False
    fields["authors"] = title.strip()
    fields["title"] = None
    return True


# The punctuation a quoted-title style puts on either side of a closing quote.
_QUOTE_PUNCT = ",.;"


def _cut_closing_quote(title: str) -> tuple[str, str] | None:
    """*title* without a closing quote at its end and one comma, period or
    semicolon on either side of it, and the quote; None when it does not end
    in one. String operations, not a regex: no backtracking on long spaces."""
    rest = title.rstrip()
    if rest[-1:] and rest[-1] in _QUOTE_PUNCT:
        rest = rest[:-1].rstrip()
    if rest[-1:] not in ("”", '"'):
        return None
    quote, rest = rest[-1], rest[:-1].rstrip()
    if rest[-1:] and rest[-1] in _QUOTE_PUNCT:
        rest = rest[:-1].rstrip()
    return rest, quote


def _rule_title_closing_quote(fields: dict[str, Any], _text: str) -> bool:
    """ "Assessment of effect of haze … in Sumatra,”": drop the closing quote
    (and the comma or period before or after it) of a quoted title when the
    tagged title holds no opening quote of its own."""
    title = fields.get("title")
    if not isinstance(title, str):
        return False
    cut_quote = _cut_closing_quote(title)
    if cut_quote is None:
        return False
    cut, quote = cut_quote
    if quote == '"':
        if title.count('"') % 2 == 0:
            return False
    else:
        # „…” (Polish, Romanian, Hungarian, Croatian) and ”…” (Swedish,
        # Finnish) titles close their own quotes: only an odd surplus of ”
        # over its openers is the residue of a quoted-title style.
        surplus = title.count("”") - title.count("“") - title.count("„")
        if surplus <= 0 or surplus % 2 == 0:
            return False
    if not _has_word(cut, 3):
        return False
    fields["title"] = cut.strip()
    return True


# The quoted title right after a byline: "Ardupilot, “MissionPlanner,” https://…".
_QUOTED_AFTER_BYLINE_RE = re.compile(r"\s*[,.:]?\s*[“\"„](?P<title>[^”\"“„]{2,300}?)[”\"“ˮ]")


def _rule_title_quoted_after_byline(fields: dict[str, Any], text: str) -> bool:
    """An untitled reference whose title is the quotation right after its byline.

    IEEE-style "[30] P. Ekman, “Microexpression training tool (METT),” Stanford
    Univ., …" and web entries ("USA, “AirForceTimes,” https://…"): the tagger
    tags the byline and leaves the short quoted title out. Fires only when no
    title was tagged, the tagged byline is found verbatim and the next thing
    after it (past a comma) is a double-quoted phrase; the phrase, without its
    closing comma or period, becomes the title.
    """
    if fields.get("title"):
        return False
    authors = fields.get("authors")
    if not isinstance(authors, str) or not authors.strip():
        return False
    byline = authors.rstrip()
    at = text.find(byline)
    if at < 0:
        return False
    match = _QUOTED_AFTER_BYLINE_RE.match(text, at + len(byline))
    if match is None:
        return False
    title = _clean_cut(match.group("title")).rstrip(".").strip()
    if not _has_word(title, 2):
        return False
    fields["title"] = title
    return True


# "… and leveraging. In: 2025 Conference on Smart Computing": "In:" behind a full stop
# names the work that holds the paper.
_TITLE_IN_WORK_RE = re.compile(r"(?P<title>.{15,}?[.?!])\s+In:\s+(?P<work>[^\W_].{8,})", re.DOTALL)
_IN_BEFORE_EDITORS_RE = re.compile(r"[,.]?\s+[Ii]n:?\s*$")


def _rule_title_in_work(fields: dict[str, Any], text: str) -> bool:
    """End a title where the work that holds the paper is named, and make that the container."""
    title, editors = fields.get("title"), fields.get("editors") or ""
    if fields.get("container") or not isinstance(title, str):
        return False
    if match := _TITLE_IN_WORK_RE.fullmatch(title.strip()):
        fields["title"], fields["container"] = _clean_cut(match["title"]), match["work"]
        return True
    # "Reading, in A. Kell (Ed.), The Handbook": the editors were taken out, and
    # the words before and behind them read as one title.
    at = text.find(editors) if editors else -1
    cue = _IN_BEFORE_EDITORS_RE.search(text, max(0, at - 8), at) if at > 0 else None
    if cue is None or title in text:
        return False
    behind = text[at + len(editors) :]
    for gap in re.finditer(r"\s+", title):
        work = title[gap.end() :]
        if text.endswith(title[: gap.start()], 0, cue.start()) and work in behind:
            fields["title"], fields["container"] = title[: gap.start()], work
            return True
    return False


# The last number of a reference, but for a link.
_LAST_NUMBER = r"\s*(?:$|[.;,]\s*(?:$|doi\b|https?:))"


def _rule_volume_not_page(fields: dict[str, Any], text: str) -> bool:
    """The short number behind "Journal (2013)" is the volume when no other is printed."""
    container, page = fields.get("container"), fields.get("first_page")
    if not container or fields.get("volume") or fields.get("last_page"):
        return False
    # A longer number is the one of an article: "J Clean Prod (2021) 126543".
    if not page or not re.fullmatch(r"\d{1,3}", str(page)):
        return False
    printed = rf"{re.escape(str(container))}\W*\((?:19|20)\d\d[a-z]?\)\s*{page}{_LAST_NUMBER}"
    if not re.search(printed, text, re.IGNORECASE):
        return False
    fields["volume"], fields["first_page"] = page, None
    return True


def _rule_page_not_issue(fields: dict[str, Any], text: str) -> bool:
    """The 14 that ends a reference in "5:14" is a page; an issue has pages behind it."""
    volume, issue = fields.get("volume"), fields.get("issue")
    if not volume or not issue or fields.get("first_page"):
        return False
    printed = rf"(?<![\w.]){re.escape(str(volume))}\s?:\s?{re.escape(str(issue))}{_LAST_NUMBER}"
    if not re.search(printed, text, re.IGNORECASE):
        return False
    fields["first_page"], fields["issue"] = issue, None
    return True


def _rule_open_bracket(fields: dict[str, Any], text: str) -> bool:
    """Close the bracket that ends a title or the name of the work around it.

    The tagger can stop right before it: "Isolates in Bogotá (2009-2014" in
    "Isolates in Bogotá (2009-2014). PLoS One".
    """
    changed = False
    for name in ("title", "container"):
        for opening, closing in ("()", "[]"):
            value = fields.get(name)
            if (
                isinstance(value, str)
                and value.count(opening) == value.count(closing) + 1
                and value + closing in text
            ):
                fields[name] = value + closing
                changed = True
    return changed


_TITLE_STOP_RE = re.compile(r"(?:[a-zß-öø-ÿ]{4}|[)\]”\"’?!])\.$")


def _rule_title_closing_stop(fields: dict[str, Any], _text: str) -> bool:
    """Leave out the full stop that ends the title in the print."""
    title = fields.get("title")
    if not isinstance(title, str) or not _TITLE_STOP_RE.search(title):
        return False
    fields["title"] = title[:-1]
    return True


_STOP_INSIDE_RE = re.compile(r"\.[\s,-]*[^\W\d_]")
_STOP_AT_END_RE = re.compile(r"[^.]*[^\W\d_]\)?\.")


def drop_container_stops(entries: list[dict[str, Any]]) -> None:
    """Leave out the full stop the print sets behind a journal: "Nat Med. (2016) 22:238".

    A list that spells its journals with stops ("Nat. Med.") keeps them all: there
    the last one belongs to the short form ("Cell Metab."). One name in ten that is
    spelled so is enough, as many names are a single word.
    """
    names = [str(fields["container"]) for fields in entries if fields.get("container")]
    if 10 * sum(bool(_STOP_INSIDE_RE.search(name)) for name in names) >= len(names):
        return
    for fields in entries:
        container = fields.get("container")
        if isinstance(container, str) and _STOP_AT_END_RE.fullmatch(container):
            fields["container"] = container[:-1]


# A date of access that the link span took in ("….php. 2025-06-19"). The space before it
# would be lost on export and leave a link that leads nowhere.
_URL_DATE_TAIL_RE = re.compile(r"[.,;]?\s+(?:19|20)\d{2}-\d{1,2}-\d{1,2}[.,;]?$")


def _rule_url_date_tail(fields: dict[str, Any], _text: str) -> bool:
    """A link ends before the date printed after it."""
    url = fields.get("url")
    match = _URL_DATE_TAIL_RE.search(url) if isinstance(url, str) else None
    if match is None:
        return False
    fields["url"] = match.string[: match.start()]
    return True


# Trailing issue/volume/status noise glued onto the end of a container span
# ("NIHR Open Res. in progress", "die hochschule. No.").
_CONTAINER_TRAILING_NOISE_RE = re.compile(
    r"[.,;:]?\s+(?:in\s+progress|in\s+press|forthcoming|No\.?|Nr\.?|Vol\.?|Issue|Bd\.?)\s*$",
    re.IGNORECASE,
)


def _rule_container_trailing_noise(fields: dict[str, Any], _text: str) -> bool:
    """Strip trailing status or volume/issue labels glued onto ``container``."""
    container = fields.get("container")
    if not isinstance(container, str) or not container.strip():
        return False
    m = _CONTAINER_TRAILING_NOISE_RE.search(container)
    if m is None:
        return False
    cut = container[: m.start()].rstrip(" ,;:")
    if not _has_word(cut, 2):
        return False
    fields["container"] = cut
    return True


# Trailing ", <City>: <Publisher>" imprint glued onto the end of a container
# ("Ciência e Informação, Brasília: Instituto Brasileiro ...",
#  "Revista de Administração Pública – RAP, Rio de Janeiro: Escola Brasileira ...").
_CITY_PUBLISHER_TAIL_RE = re.compile(
    r"^(?P<head>.{4,}?),\s+"
    r"(?P<city>[A-ZÀ-ÖØ-Þ][^\W\d_]*(?:[ \t]+(?:de|do|da|dos|das|del|la|le|von|am|an|in|on|upon|sur)?[ \t]*[A-ZÀ-ÖØ-Þ]?[^\W\d_]*){0,3})"
    r"(?:,\s*[A-Z]{2})?:\s+(?P<pub>\S.*)$"
)
_NON_CITY_HEADS = frozenset(
    {
        "a",
        "an",
        "and",
        "band",
        "for",
        "in",
        "issue",
        "no",
        "of",
        "on",
        "part",
        "section",
        "series",
        "the",
        "to",
        "tome",
        "vol",
        "volume",
    }
)
_PUBLISHER_NOUN_RE = re.compile(
    r"\b(?:press|publishers?|publishing|university|universidade|université|universität"
    r"|universidad|instituto|institute|escola|school|fundação|foundation|editora"
    r"|éditions?|editions?|verlag|springer|elsevier|wiley|routledge|sage|publications"
    r"|gmbh|inc\.?|ltd\.?|academic|society|association|consortium|books|library)\b",
    re.IGNORECASE,
)
_JOURNAL_SUBTITLE_RE = re.compile(
    r"^(?:"
    r"(?:an?|the)\s+(?:official|international|quarterly|monthly|biannual|annual)\b"
    r"|official\s+(?:publication|journal|organ|bulletin|proceedings|newsletter|review|magazine)\b"
    r"|(?:journal|organ|proceedings|transactions|bulletin|newsletter|review|annals|archives|memoirs)\s+(?:of|for)\b"
    r"|supplement\s+(?:of|to)\b"
    r"|(?:órgano|organo|revista|bolet[íi]n|revue|zeitschrift)\s+(?:oficial|de|del|der|des)\b"
    r")",
    re.IGNORECASE,
)


def _rule_container_city_publisher_tail(fields: dict[str, Any], _text: str) -> bool:
    """Strip a trailing ``, <City>: <Publisher>`` imprint glued onto ``container``."""
    container = fields.get("container")
    if not isinstance(container, str) or not container.strip():
        return False
    m = _CITY_PUBLISHER_TAIL_RE.match(container.strip())
    if m is None:
        return False
    head = _clean_cut(m.group("head"))
    city = m.group("city").strip()
    pub = m.group("pub").strip()
    if head.count("(") != head.count(")") or not _has_word(head, 2):
        return False
    city_words = city.split()
    if not city_words or city_words[0].casefold() in _NON_CITY_HEADS:
        return False
    if _JOURNAL_SUBTITLE_RE.search(pub):
        return False
    tagged_pub = fields.get("publisher")
    matches_pub = (
        isinstance(tagged_pub, str)
        and bool(tagged_pub.strip())
        and pub.casefold().startswith(tagged_pub.strip().casefold())
    )
    if not (matches_pub or _PUBLISHER_NOUN_RE.search(pub)):
        return False
    fields["container"] = head
    return True


# Signals that a gap between title and container is NOT a missing journal prefix
# (editors, book-chapter introducers, years, URLs, brackets, or ISBD slashes).
_GAP_DISQUALIFIER_RE = re.compile(
    r"(?:\b(?:eds?\.?|editors?|pod\s+red|ред\.?|org\.?|in|w|в|vol\.?|no\.?|pp?\.?)\b"
    r"|https?://|www\.|\bdoi\b|(?<!\d)(?:19|20)\d{2}(?!\d)|[\[\]/])",
    re.IGNORECASE,
)
_ABBREV_JOURNAL_WORD_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]{1,12}\.$")
_TITLE_TRAILING_ABBREV_RE = re.compile(r"[,.;]\s+(?P<prefix>[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]{1,12}\.)\s*$")
_TITLE_TRAILING_TITLECASE_RE = re.compile(
    r"\.\s+(?P<prefix>[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]+){1,4})\s*$"
)


def _rule_container_leading_prefix(fields: dict[str, Any], text: str) -> bool:
    """Restore a leading journal prefix stranded before ``container`` or at the end of ``title``.

    Handles both untagged gaps ("...monsoon, Atmos. Chem. Phys." where NER tagged only
    "Chem. Phys.", "...environment Microbiol. review" where NER tagged only "review",
    "...European Practices, Vestnik ..., Ser. 6: Politologiya. Mezhdunarodnye otnosheniya")
    and title bleed ("Principal components. Applied Multivariate Statistical" + "Analysis").
    """
    container = fields.get("container")
    title = fields.get("title")
    if not isinstance(container, str) or not container.strip():
        return False
    if not isinstance(title, str) or not title.strip():
        return False
    c_clean = container.strip()
    t_clean = title.strip()
    t_at = text.find(t_clean)
    if t_at < 0:
        return False
    t_end = t_at + len(t_clean)
    c_at = text.find(c_clean, t_end)
    if c_at < 0:
        return False
    raw_gap = text[t_end:c_at]
    gap_with_dot = raw_gap.strip(" \t\n,;:\"“”'’")
    gap = raw_gap.strip(" \t\n,.;:()\"“”'’")
    if gap:
        words = gap.split()
        has_title_boundary = raw_gap.lstrip()[:1] in '.,;?!"”'
        is_single_abbrev = bool(_ABBREV_JOURNAL_WORD_RE.fullmatch(gap_with_dot))
        if (
            (has_title_boundary or is_single_abbrev)
            and 1 <= len(words) <= 10
            and gap[0].isupper()
            and not _GAP_DISQUALIFIER_RE.search(gap)
        ):
            # Preserve the exact punctuation linking gap -> container in text.
            gap_at = text.find(gap, t_end, c_at)
            if gap_at >= 0:
                joined = text[gap_at : c_at + len(c_clean)].strip()
                # Do not pull an already-tagged author/publisher/editor into container.
                dup = any(
                    isinstance(fields.get(k), str) and gap.lower() in fields[k].lower()
                    for k in ("authors", "editors", "publisher")
                )
                if not dup and joined != c_clean:
                    fields["container"] = joined
                    return True
        return False

    # No untagged gap: check if the tail of ``title`` swallowed the journal's leading token(s).
    m = _TITLE_TRAILING_ABBREV_RE.search(t_clean)
    if m is not None:
        head = _clean_cut(t_clean[: m.start()])
        if len(head.split()) >= 3:
            fields["title"] = head
            fields["container"] = f"{m.group('prefix')} {c_clean}"
            return True
    if len(c_clean.split()) == 1:
        m = _TITLE_TRAILING_TITLECASE_RE.search(t_clean)
        if m is not None:
            head = _clean_cut(t_clean[: m.start()])
            if len(head.split()) >= 2:
                sep = ". " if "." in raw_gap else " "
                fields["title"] = head
                fields["container"] = f"{m.group('prefix')}{sep}{c_clean}"
                return True
    return False


# Preprint server identifiers ("arXiv preprint arXiv:2301.04275", "bioRxiv preprint").
_ARXIV_CONTAINER_RE = re.compile(
    r"\b((?:arXiv|bioRxiv|medRxiv|chemRxiv)\s+preprint"
    r"(?:\s+(?:arXiv|bioRxiv|medRxiv|chemRxiv)\s*:\s*[\w./-]+)?)\b",
    re.IGNORECASE,
)


def _rule_container_arxiv(fields: dict[str, Any], text: str) -> bool:
    """Fill missing ``container`` from an explicit preprint-server citation outside the title."""
    if fields.get("container"):
        return False
    title = _title_span(fields, text)
    for m in _ARXIV_CONTAINER_RE.finditer(text):
        if title is not None and title[0] <= m.start() < title[1]:
            continue
        fields["container"] = m.group(1).strip().rstrip(".")
        return True
    return False


# "In <Venue> vol. 2 505-514" / "In: USENIX annual technical conference, Santa Clara, CA; 2007."
_IN_VENUE_START_RE = re.compile(r"(?:^|[.?!,”\"])\s*(?:In:?|in)\s+")
_IN_EDITORS_SKIP_RE = re.compile(
    r"^(?:[^.]{1,120}?\(\s*(?:eds?\.?|editors?|pod\s+red\.?|org\.?|ред\.?)\s*\)[.,:;]?\s+)",
    re.IGNORECASE,
)
_VENUE_STOP_RE = re.compile(
    r"(?:\s*\b(?:vol\.?|pp?\.?|pages?|no\.?)\s*\d"
    r"|\s+\d{1,4}\s*[-–—]\s*\d{1,4}\b"
    r"|\s*[(;]\s*(?:19|20)\d{2}\b"
    r"|\s+https?://|\s+www\.|\s+doi\b)",
    re.IGNORECASE,
)


def _rule_container_in_venue(fields: dict[str, Any], text: str) -> bool:
    """Fill missing ``container`` from an explicit ``In[:] <Venue>`` clause after the title."""
    if fields.get("container"):
        return False
    title = _title_span(fields, text)
    if title is None:
        return False
    tail = text[title[1] :]
    m = _IN_VENUE_START_RE.search(tail)
    if m is None:
        return False
    after_in = tail[m.end() :]
    ed = _IN_EDITORS_SKIP_RE.match(after_in)
    if ed is not None:
        after_in = after_in[ed.end() :]
    stop = _VENUE_STOP_RE.search(after_in)
    venue = after_in[: stop.start()] if stop is not None else after_in
    venue = _clean_cut(venue).rstrip(".").strip()
    words = venue.split()
    if not (2 <= len(words) <= 18) or not _has_word(venue, 3):
        return False
    if _URL_RE.search(venue) or _WEB_PHRASE_RE.match(venue):
        return False
    pub = fields.get("publisher")
    if isinstance(pub, str) and pub.strip().lower() == venue.lower():
        return False
    fields["container"] = venue
    return True


_QUOTED_TITLE_CLOSE_RE = re.compile(r"^\s*[,.]?\s*[”\"]\s*[,.:]?\s*")
_AFTER_QUOTE_VENUE_STOP_RE = re.compile(
    r"(?:,\s*\d+"
    r"|\s+\d+\s*(?:\(\d+\)|[:,])"
    r"|[.;]\s*(?:available|retrieved|https?://|www\.|doi\b|(?:19|20)\d{2}\b)"
    r"|\s*\(\s*(?:19|20)\d{2}\s*\)"
    r"|\s+https?://|\s+www\.|\s+doi\b)",
    re.IGNORECASE,
)
_SERIAL_NOUN_RE = re.compile(
    r"\b(?:Journal|Review|Reviews|Quarterly|Magazine|Bulletin|Annals|Proceedings|"
    r"Letters|Reports|Archives|Transactions|Science|Studies|Research|Medicine|"
    r"Psychology|Economics|Management|Policy|Law|Gazette|Times|Herald|Weekly|"
    r"Monthly|Chronicle)\b"
)
_TITLE_COLON_SERIAL_RE = re.compile(r"[:.]\s+(?P<journal>[A-Z][A-Za-z&,\s-]{4,60})$")


def _rule_container_after_quote_or_before_vol(fields: dict[str, Any], text: str) -> bool:
    """Fill missing ``container`` right after a quoted title or before ``volume``/``first_page``."""
    if fields.get("container"):
        return False
    title = _title_span(fields, text)
    if title is None:
        return False
    tail = text[title[1] :]
    pub = fields.get("publisher")
    pub_low = pub.strip().lower() if isinstance(pub, str) else ""

    # 1. Closing quote right after the title ("“Title,” European Treaty Series, 104.").
    qm = _QUOTED_TITLE_CLOSE_RE.match(tail)
    if qm is not None:
        after_q = tail[qm.end() :]
        if after_q.lower().startswith(("in ", "in: ")):
            after_q = re.sub(r"^in:?\s+", "", after_q, flags=re.IGNORECASE)
        stop = _AFTER_QUOTE_VENUE_STOP_RE.search(after_q)
        if stop is not None:
            cand = _clean_cut(after_q[: stop.start()]).rstrip(".").strip()
            if (
                cand
                and cand[0].isupper()
                and 1 <= len(cand.split()) <= 16
                and _has_word(cand, 2)
                and not _WEB_PHRASE_RE.match(cand)
                and not _URL_RE.search(cand)
                and cand.lower() != pub_low
            ):
                fields["container"] = cand
                return True

    # 2. Volume or first_page anchored after the title.
    vol = str(fields.get("volume") or "").strip()
    fp = str(fields.get("first_page") or "").strip()
    if not (vol or fp):
        return False
    anchor = None
    if vol:
        anchor = re.search(rf"(?<!\d){re.escape(vol)}\s*(?:\(\s*[\w-]+\s*\)|[:,])", tail)
    if anchor is None and fp:
        anchor = re.search(
            rf"(?:\(\s*(?:19|20)\d{{2}}\s*\)[,\s]*)?(?:pp?\.\s*)?(?<!\d){re.escape(fp)}(?:\s*[-–—]\s*\d+)?\b",
            tail,
            re.IGNORECASE,
        )
    if anchor is None:
        return False
    between = tail[: anchor.start()]
    # Strip leading delimiter and optional standalone publication year.
    between = re.sub(r"^[\s.,;:]+", "", between)
    between = re.sub(r"^\(\s*(?:19|20)\d{2}[a-z]?\s*\)[.,;:\s]*", "", between)
    between = _clean_cut(between).rstrip(".").strip()
    if between:
        words = between.split()
        if (
            2 <= len(words) <= 16
            and _has_word(between, 3)
            and not _WEB_PHRASE_RE.match(between)
            and not _URL_RE.search(between)
            and not _GAP_DISQUALIFIER_RE.search(between)
            and between.lower() != pub_low
        ):
            fields["container"] = between
            return True
    elif vol and anchor.start() <= 6:
        # Title swallowed ": Compensation and Benefits Review" immediately before "32(4), 65-72".
        t_clean = fields["title"].strip()
        sm = _TITLE_COLON_SERIAL_RE.search(t_clean)
        if sm is not None:
            journal = sm.group("journal").strip()
            head = _clean_cut(t_clean[: sm.start()])
            if len(head.split()) >= 3 and _SERIAL_NOUN_RE.search(journal):
                fields["title"] = head
                fields["container"] = journal
                return True
    return False


_EDITED_VOLUME_CUE_RE = re.compile(
    r"(?:\(\s*eds?\.?(?:,|\s*\))|\beds?\.?\s*,|\bedited\s+by\b|(?<![.\w/])(?:pod\s+red|hrsg|org)\.(?!\w))",
    re.IGNORECASE,
)


def lone_container_as_title(fields: dict[str, Any], segment: str | None = None) -> bool:
    """Read the lone ``container`` of a reference that has no title as its title.

    An entry for a database record, a registration dossier, a report or a web
    page ("Agency (2021) Substance X. Registration dossier. https://…") names
    one work and no serial it appeared in; the tagger sometimes labels that
    name ``container`` and leaves the title empty, so the entry exports with no
    title at all. Runs on finalized fields, after the segment-anchored
    backfills, and fires only when nothing locates the work inside a serial:
    no volume, no issue and no page, and nothing marks ``container`` as an
    edited book/proceedings ("In: ...", "(Ed.)", "(Eds.)", populated editors,
    or ``book_chapter``). An untitled journal citation ("Smith J (1999) J
    Chem Phys 110:1234") keeps its container.
    """
    if (fields.get("title") or "").strip():
        return False
    container = fields.get("container")
    if not isinstance(container, str) or not _has_word(container, 2):
        return False
    if any(fields.get(key) for key in ("volume", "issue", "first_page", "last_page", "editors")):
        return False
    if fields.get("bib_type") == "book_chapter":
        return False
    if segment:
        cleaned_segment = _URL_RE.sub(
            lambda m: (
                f" {m.group(0)[-1]}" if m.group(0).endswith((".", "?", "!", ",", ";")) else " "
            ),
            segment,
        )
        if _EDITED_VOLUME_CUE_RE.search(cleaned_segment):
            return False
        if re.search(
            rf"(?:^|[.?!,;]\s*)\bIn\s*:\s*[^\n]{{0,120}}?{re.escape(container.strip()[:30])}",
            cleaned_segment,
            re.IGNORECASE,
        ):
            return False
    fields["title"] = container.strip()
    fields["container"] = None
    return True


_RULES: tuple[tuple[str, Callable[[dict[str, Any], str], bool]], ...] = (
    ("author_final_initial", _rule_author_final_initial),
    ("author_list_cut", _rule_author_list_cut),
    ("author_trailing_colon", _rule_author_trailing_colon),
    ("author_et_al", _rule_author_et_al),
    ("author_initial_hyphen_break", _rule_author_initial_hyphen_break),
    ("title_et_al_byline", _rule_title_et_al_byline),
    ("title_closing_quote", _rule_title_closing_quote),
    ("title_quoted_after_byline", _rule_title_quoted_after_byline),
    ("web_lead_title", _rule_web_lead_title),
    ("case_docket_author_prefix", _rule_case_docket_author_prefix),
    ("author_dash_title", _rule_author_dash_title),
    ("dash_byline", _rule_dash_byline),
    ("title_url_tail", _rule_title_url_tail),
    ("title_quote_runon", _rule_title_quote_runon),
    ("title_dateline_tail", _rule_title_dateline_tail),
    ("title_translation_bracket", _rule_title_translation_bracket),
    ("title_language_note", _rule_title_language_note),
    ("title_responsibility", _rule_title_responsibility),
    ("title_year_tail", _rule_title_year_tail),
    ("title_imprint_tail", _rule_title_imprint_tail),
    ("title_in_work", _rule_title_in_work),
    ("year_not_page_token", _rule_year_not_page_token),
    ("year_not_access_date", _rule_year_not_access_date),
    ("year_from_text", _rule_year_from_text),
    ("url_date_tail", _rule_url_date_tail),
    ("container_trailing_noise", _rule_container_trailing_noise),
    ("container_city_publisher_tail", _rule_container_city_publisher_tail),
    ("container_leading_prefix", _rule_container_leading_prefix),
    ("container_arxiv", _rule_container_arxiv),
    ("container_in_venue", _rule_container_in_venue),
    ("container_after_quote_or_before_vol", _rule_container_after_quote_or_before_vol),
    ("volume_not_page", _rule_volume_not_page),
    ("page_not_issue", _rule_page_not_issue),
    ("open_bracket", _rule_open_bracket),
    ("title_closing_stop", _rule_title_closing_stop),
    ("editorial_note", _rule_editorial_note),
)


def repair_ner_reference_fields(fields: dict[str, Any], text: str) -> list[str]:
    """Repair NER field boundaries in place; return the names of the rules that fired.

    ``fields`` is one :meth:`OnnxRefParser.parse_batch` output (PaperReference
    field names); ``text`` is the parser input it was decoded from.
    """
    if not text or not fields:
        return []
    fired = []
    for name, rule in _RULES:
        try:
            if rule(fields, text):
                fired.append(name)
        except Exception:  # noqa: BLE001 - a repair must never break parsing
            logger.debug("reference field repair %s failed", name, exc_info=True)
    if fired:
        logger.debug("reference field repairs %s on %r", fired, text[:120])
    return fired

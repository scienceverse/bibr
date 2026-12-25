"""Read the paper's own printed citation ("Citation: ...", "To cite this article: ...").

Many papers print on their first page how to cite them. The DOI in that line
already counts as the paper's own (``bibr.extract.doi_identity``), and the line
is kept out of the title and abstract candidates; this module reads the rest of
it. It works in two steps, because the reference parser and the paper's own DOI
are not known at the same point of the pipeline:

1. :func:`read_printed_citation` (post-parse, after the reference list was
   parsed, while the reference parser is loaded) finds the line on page 1 and
   parses it with the reference parser, through the code that parses one entry
   of the reference list (``ReferenceExtractor.parse_printed_reference``). The
   result rides ``PaperContents.printed_citation``.
2. :func:`apply_printed_citation` (identity stage, once the paper's DOI is
   selected) decides whether the parse is about this paper, fills the
   metadata fields the extraction left empty, and records what it did and
   whether the line agrees with the extraction on the fields both have
   (``PaperContents.printed_citation_receipt``, exported as
   ``extraction.diagnostics.self_citation``).

The line is about this paper when the DOI it prints is the paper's DOI; failing
a DOI comparison, when its title matches the extracted title; failing both,
when its first author's family name is one of the extracted authors' family
names; with nothing to compare, only when its label names this article ("To
cite this article:", "How to cite this paper:", "Full citation:"), not a bare
"Citation:". It never overwrites a value: it fills the journal, volume, issue,
pages and publication year when they are empty, and the title and the authors
only when the extraction found none. ``SELF_CITATION_METADATA`` turns it off.

What the line leaves empty can stand in the running heads, which
``bibr.extract.page_head_citation`` reads.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from bibr.export.names import split_printed_names
from bibr.extract.page_head_citation import (
    LOCATOR_FIELDS,
    PrintedLocator,
    fill_locator,
    read_locators,
)
from bibr.paper_contents import CanonicalSection
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.printed_locator import read_prefixed_locator
from bibr.utils.text import collapse_ws, normalize_doi

if TYPE_CHECKING:
    from bibr.models import PaperAuthor, PaperReference

logger = logging.getLogger(__name__)

# Labels that name this article. The form with "this <work>" is the article's
# own citation block wherever the page prints it; "how to cite this report" (a
# referee report) names another work and is left out.
_STRONG_LABEL = (
    r"(?:please\s+)?(?:to\s+|how\s+to\s+)?cite\s+this\s+"
    r"(?:article|paper|preprint|chapter|version|work|manuscript)(?:\s+as)?"
    r"|full\s+citation"
    r"|pour\s+citer\s+cet\s+(?:article|ouvrage|document)"
    r"|(?:para\s+citar|c[oó]mo\s+citar)\s+est[ea]\s+(?:art[ií]culo|trabajo|documento)"
    r"|como\s+citar\s+este\s+(?:artigo|trabalho)"
    r"|come\s+citare\s+questo\s+articolo"
)
# Labels that introduce a citation without saying whose: on the first page it
# is mostly the article's own, but a dataset or companion paper is printed the
# same way.
_WEAK_LABEL = (
    r"(?:recommended|suggested|preferred)\s+citation"
    r"|citations?"
    r"|(?:please\s+|to\s+|how\s+to\s+)?cite(?:\s+(?:this|as))?"
    r"|para\s+citar|c[oó]mo\s+citar|pour\s+citer|zitierweise|для\s+цитирования|цитування"
)
# A label opens the row (after a bullet or a bar) and is followed by a colon or
# a bar, or ends the row: then the citation is the next row.
_STRONG_CUE_RE = re.compile(rf"^\W*(?:{_STRONG_LABEL})\s*(?:[:|.\-–—]\s*|\s+|$)", re.IGNORECASE)
_WEAK_CUE_RE = re.compile(rf"^\W*(?:{_WEAK_LABEL})\s*(?:[:|]\s*|$)", re.IGNORECASE)
# "Citation Westcot SE, ..." in small capitals, with no colon.
_BARE_CITATION_CUE_RE = re.compile(r"^\W*citation\s+(?=(?-i:[A-ZÀ-Ý]))", re.IGNORECASE)

# Rows that end the citation block: the dates, licence and correspondence lines
# printed beside it, and the cover page's other items.
_STOP_RE = re.compile(
    r"^\s*(?:©|\(c\)\s*\d{4}|[^\w\s]{0,2}\s*(?:received|accepted|revised|published|"
    r"available\s+online|first\s+published|copyright|correspondence|corresponding\s+author|"
    r"e-?mail|edited\s+by|reviewed\s+by|academic\s+editor|handling\s+editor|editor|"
    r"keywords?|key\s+words|abstract|licen[cs]e|open\s+access|funding|competing\s+interests|"
    r"data\s+availability|to\s+link\s+to\s+this|link\s+to\s+this|view\s+the\s+article|"
    r"view\s+related|view\s+crossmark|submit\s+your\s+article|article\s+views|full\s+terms|"
    r"this\s+article\s+(?:is|was|has)|issn)\b)",
    re.IGNORECASE,
)
# A citation ends with its DOI or link.
_DOI_OR_URL_RE = re.compile(r"\b10\.\d{4,9}/\S|https?://\S|\bwww\.\S", re.IGNORECASE)

# Bounds of the joined citation: a few rows of one paragraph, and well inside
# the reference parser's input window.
_MAX_ROWS = 4
_MAX_CHARS = 700
_MIN_CHARS = 20
# Closer than this (on normalised text) is the same title.
_TITLE_RATIO = 0.9
_MAX_FILLED_AUTHORS = 100

_SKIPPED_SECTION_TYPES = frozenset({CanonicalSection.REFERENCES})
_SKIPPED_SYNTHETIC_KINDS = frozenset({"figure", "table"})


@dataclass(frozen=True)
class PrintedCitation:
    """The paper's own citation line as found on its first page, and its parse."""

    text_ids: tuple[int, ...]
    label: str
    strong: bool
    text: str
    # None when the parser read neither a title nor authors in it.
    reference: PaperReference | None = None


# ── Finding the line ────────────────────────────────────────────────────


def _cue(text: str) -> tuple[re.Match[str] | None, bool]:
    strong = _STRONG_CUE_RE.match(text)
    if strong is not None:
        return strong, True
    weak = _WEAK_CUE_RE.match(text) or _BARE_CITATION_CUE_RE.match(text)
    return weak, False


def _first_page_rows(contents) -> list[Any]:
    # Page numbers stay absolute under page slicing, so the front page is the
    # lowest one present, not page 1.
    first_page = min(
        (sentence.page_number for sentence in contents.sentences if sentence.page_number),
        default=None,
    )
    if first_page is None:
        return []
    sections = {section.section_id: section for section in contents.sections}
    rows = []
    for sentence in contents.sentences:
        if sentence.page_number != first_page or sentence.is_display_formula or not sentence.text:
            continue
        section = sections.get(sentence.section_id)
        if section is not None and (
            section.section_type in _SKIPPED_SECTION_TYPES
            or section.synthetic_kind in _SKIPPED_SYNTHETIC_KINDS
        ):
            continue
        rows.append(sentence)
    return rows


def _heading_cues(contents, rows: list[Any]) -> dict[int, tuple[str, bool]]:
    """The headings that are nothing but a label ("CITATION"), by the row that opens them.

    Frontiers sets the label above its citation as a heading of its own, so no
    row carries it.
    """
    headers = {section.section_id: section.header for section in contents.sections}
    cues: dict[int, tuple[str, bool]] = {}
    previous = None
    for index, sentence in enumerate(rows):
        if sentence.section_id != previous:
            header = (headers.get(sentence.section_id) or "").strip()
            match, strong = _cue(header)
            if match is not None and match.end() == len(header):
                cues[index] = (header, strong)
        previous = sentence.section_id
    return cues


def find_printed_citation(contents) -> PrintedCitation | None:
    """The first page's own citation line, joined across the rows it was split into.

    The first row with a strong label is taken, else the first with a weak one;
    the label can also be the heading above the row. A label alone on its row
    takes the next row. The line then runs on through its paragraph until a row
    prints its DOI or link, a row opens with another label (a date, the licence,
    a link), or the bounds are reached.
    """
    rows = _first_page_rows(contents)
    headings = _heading_cues(contents, rows)
    # Per label: the row it stands in or over, the label, and what follows it in its row.
    found: tuple[int, str, str | None, bool] | None = None
    for index, sentence in enumerate(rows):
        match, strong = _cue(sentence.text)
        if match is not None:
            label = sentence.text[: match.end()].strip()
            cue = (index, label, sentence.text[match.end() :], strong)
        elif index in headings and not _STOP_RE.match(sentence.text.strip()):
            label, strong = headings[index]
            cue = (index, label, None, strong)
        else:
            continue
        if strong:
            found = cue
            break
        if found is None or (found[2] is None and cue[2] is not None):
            # A label in a row is surer than a heading ("Citations" can be a section).
            found = cue
    if found is None:
        return None
    index, label, rest, strong = found
    parts: list[str] = []
    text_ids: list[int] = []
    previous = rows[index]
    if rest is not None:
        remainder = rest.lstrip(" \t:|.-–—").strip()
        parts = [remainder] if remainder else []
        text_ids = [previous.text_id]
        index += 1
    for sentence in rows[index:]:
        joined = " ".join(parts)
        if len(text_ids) >= _MAX_ROWS or (joined and _DOI_OR_URL_RE.search(joined)):
            break
        if parts and (sentence.section_id, sentence.paragraph_id) != (
            previous.section_id,
            previous.paragraph_id,
        ):
            break
        text = sentence.text.strip()
        if _STOP_RE.match(text) or _cue(text)[0] is not None:
            break
        if len(joined) + len(text) + 1 > _MAX_CHARS:
            break
        parts.append(text)
        text_ids.append(sentence.text_id)
        previous = sentence
    text = " ".join(parts).strip()
    if len(text) < _MIN_CHARS:
        return None
    return PrintedCitation(tuple(text_ids), label, strong, text[:_MAX_CHARS])


def read_printed_citation(
    contents,
    *,
    file_hash: str,
    llm_client,
    settings,
    memory_mode: str | None = None,
) -> PrintedCitation | None:
    """Find the paper's own citation line and parse it with the reference parser.

    Runs in post-parse after the reference list was parsed, with the parser
    that parsed it (the ``ner`` strategy). The result is stored on
    ``contents.printed_citation`` and returned. A parse that fails leaves the
    line unparsed; an overridden parser that keeps failing still stops the run.
    """
    from bibr.exceptions import ModelOverrideError
    from bibr.extract.ref_extractor import ReferenceExtractor

    line = find_printed_citation(contents)
    if line is None:
        contents.printed_citation = None
        return None
    extractor = ReferenceExtractor(
        contents,
        file_hash=file_hash,
        llm_client=llm_client,
        parse_strategy="ner",
        settings=settings,
        memory_mode=memory_mode,
    )
    try:
        reference = extractor.parse_printed_reference(line.text)
    except ModelOverrideError:
        raise
    except Exception:  # noqa: BLE001 - a second source must never break extraction
        logger.warning("Could not parse the paper's printed citation", exc_info=True)
        reference = None
    line = PrintedCitation(line.text_ids, line.label, line.strong, line.text, reference)
    contents.printed_citation = line
    return line


# ── Comparing ───────────────────────────────────────────────────────────


def _plain(text: str | None) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", stripped.casefold()))


def same_title(left: str | None, right: str | None) -> bool:
    """Whether two titles are the same once case, accents and punctuation are set aside."""
    a, b = _plain(left), _plain(right)
    if not a or not b:
        return False
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= _TITLE_RATIO


def _family_keys(family: str | None) -> set[str]:
    key = _plain(family)
    if not key:
        return set()
    return {key, key.split()[-1]}


def _same_family(left: str | None, right: str | None) -> bool:
    return bool(_family_keys(left) & _family_keys(right))


_ET_AL_RE = re.compile(r"[,;]?\s*(?:\.{2,}|…)?\s*\bet\.?\s*al\b.*$", re.IGNORECASE | re.DOTALL)


def _first_family(authors: str | None) -> str | None:
    """The first author's family name in a citation's author string."""
    names, _ = split_printed_names(collapse_ws(authors or ""))
    if names and not names[0].literal and names[0].family:
        return names[0].family
    from bibr.structure.citation_matcher import extract_families

    families = extract_families(_ET_AL_RE.sub("", authors or ""))
    return families[0] if families else None


def _year_of(published: str | None) -> int | None:
    from bibr.export.normalize import iso_date

    iso = iso_date(published)
    return int(iso[:4]) if iso else None


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    # Line breaks inside a printed value ("Brain\r\nSci") are the layout's, not the text's.
    text = collapse_ws(collapse_ws(str(value)).strip(" ,;:."))
    return text or None


def _printed_pages(reference: PaperReference, line_text: str) -> tuple[str | None, str | None]:
    """The first and last page the line prints.

    An abbreviated prefixed range ("S163-9") is expanded ("S163", "S169"); an
    article number ("e00376-18") is a first page alone, as the line prints it.
    """
    first = _clean(reference.first_page)
    last = _clean(reference.last_page)
    if not first or not last:
        return first, last
    pair = read_prefixed_locator(first, last)
    if pair is None:
        return first, last
    if pair.last is None:
        printed = re.search(
            rf"(?<![\w-]){re.escape(first)}\s*[-\u2010-\u2015]\s*{re.escape(last)}(?![\w-])",
            line_text,
        )
        return (re.sub(r"\s+", "", printed.group()) if printed else pair.first), None
    return pair


def _behind_title(line_text: str, title: str | None) -> str:
    """The line after its title, which can hold numbers of its own ("(2026) 2:1 mixtures of ice")."""
    words = re.findall(r"\w+", title or "")
    found = re.search(r"\W+".join(words), line_text, re.IGNORECASE) if words else None
    return line_text[found.end() :] if found else line_text


def _printed_locator(reference: PaperReference, line_text: str) -> PrintedLocator:
    """The volume, issue and pages the line prints.

    A line that prints them in one of the forms journals use ("Front. Neurol.
    17:1989778. doi: ...", "9(1): 12, pp. 1-20") is read by the form; the
    reference parser reads the others. The forms know an article number from
    the pages of the PDF that some journals print after it.
    """
    first_page, last_page = _printed_pages(reference, line_text)
    parsed = PrintedLocator(
        volume=_clean(reference.volume) or "",
        issue=_clean(reference.issue),
        first_page=first_page,
        last_page=last_page,
    )
    in_form = read_locators(_behind_title(line_text, reference.title))
    if not in_form:
        return parsed
    printed = in_form[-1]
    if parsed.volume and printed.volume not in parsed.volume.split():
        # A form in the title ("Volume 2, 2024"), or the issue.
        return parsed
    issue = printed.issue or (parsed.issue if parsed.issue != str(printed.year) else None)
    if (
        printed.first_page is None
        and printed.volume == parsed.volume
        # "SLEEP Advances, 2026, 7, 1-16" counts the pages of the PDF, "38(1):1-12" those of the issue.
        and (first_page != "1" or issue)
    ):
        # The form ended before the pages.
        return replace(printed, issue=issue, first_page=first_page, last_page=last_page)
    return printed


def _same_locator(left: Any, right: Any) -> bool:
    return _plain(str(left)) == _plain(str(right))


# ── Deciding and filling ────────────────────────────────────────────────


@dataclass(frozen=True)
class _Comparison:
    agreement: dict[str, str]
    check: str
    accepted: bool


def _compare(metadata, line: PrintedCitation, reference: PaperReference) -> _Comparison:
    agreement: dict[str, str] = {}

    def note(name: str, agrees: bool) -> None:
        agreement[name] = "agree" if agrees else "disagree"

    own_doi = normalize_doi(metadata.doi)
    line_doi = normalize_doi(reference.doi)
    doi_agrees = None
    if own_doi and line_doi:
        doi_agrees = own_doi.casefold() == line_doi.casefold()
        note("doi", doi_agrees)

    own_title = metadata.title or ""
    line_title = _clean(reference.title)
    title_agrees = None
    if own_title.strip() and line_title:
        title_agrees = same_title(own_title, line_title)
        note("title", title_agrees)

    first_family = _first_family(reference.authors)
    families = [author.family for author in metadata.authors if author.family]
    author_found = None
    if first_family and families:
        note("first_author", _same_family(first_family, families[0]))
        author_found = any(_same_family(first_family, family) for family in families)

    own_year = _year_of(metadata.published)
    if own_year is not None and reference.year:
        note("year", own_year == reference.year)
    line_volume = _clean(reference.volume)
    if metadata.volume and line_volume:
        note("volume", _same_locator(metadata.volume, line_volume))

    if doi_agrees is not None:
        check, accepted = ("doi_match", True) if doi_agrees else ("doi_mismatch", False)
    elif title_agrees is not None:
        check, accepted = ("title_match", True) if title_agrees else ("title_mismatch", False)
    elif author_found is not None:
        check, accepted = (
            ("first_author_match", True) if author_found else ("first_author_mismatch", False)
        )
    elif line.strong:
        check, accepted = "strong_cue", True
    else:
        check, accepted = "weak_cue", False
    return _Comparison(agreement, check, accepted)


def _abstained(paper) -> bool:
    return any(
        issue.code == "VAL_METADATA_MULTI_ITEM" and issue.blocking
        for issue in paper.validation_issues
    )


def _decided_rule(metadata, name: str) -> str | None:
    from bibr.extract.field_decisions import field_decisions_of

    ledger = field_decisions_of(metadata)
    decision = ledger.get(name) if ledger is not None else None
    return decision.rule if decision is not None else None


def _filled_authors(reference: PaperReference) -> list[PaperAuthor] | None:
    from bibr.models import PaperAuthor

    names, et_al = split_printed_names(collapse_ws(reference.authors or ""))
    # A list cut short by "et al.", or one with a name the splitter could not
    # read (an organization, or a list it left whole), would be a wrong author
    # list, not a partial one.
    if et_al or not names or len(names) > _MAX_FILLED_AUTHORS:
        return None
    authors = []
    for position, name in enumerate(names, start=1):
        if name.literal or not name.family or not name.given:
            return None
        family = f"{name.family} {name.suffix}" if name.suffix else name.family
        authors.append(
            PaperAuthor(author_id=position, given=name.given, family=family, affiliation="")
        )
    return authors


def _fill(metadata, reference: PaperReference, line: PrintedCitation) -> list[str]:
    """Fill the empty fields from *reference*; the names of the fields filled, as exported."""
    from bibr.extract.field_decisions import FieldCandidate, fill_empty

    evidence = tuple(f"text:{text_id}" for text_id in line.text_ids)
    filled: list[str] = []

    def decided(name: str, value: Any, exported: str) -> None:
        candidate = FieldCandidate(name, "self_citation", value, evidence_ids=evidence)
        if fill_empty(metadata, candidate, "self_citation_fill", "the paper's printed citation"):
            filled.append(exported)

    title = _clean(reference.title)
    if not (metadata.title or "").strip() and title and len(title.split()) >= 2:
        decided("title", title, "title")
    if not metadata.authors and _decided_rule(metadata, "author") != "correction_notice":
        authors = _filled_authors(reference)
        if authors:
            decided("author", authors, "author")
    journal = _clean(reference.container)
    if not (metadata.journal or "").strip() and journal:
        decided("journal", journal, "journal")
    if not (metadata.published or "").strip() and reference.year:
        decided("published", str(reference.year), "published")

    filled.extend(fill_locator(metadata, _printed_locator(reference, line.text)))
    return filled


def apply_printed_citation(paper) -> dict | None:
    """Fill the paper's empty metadata from its printed citation, when it is about this paper.

    Runs in the identity stage once ``metadata.doi`` is selected, on what
    :func:`read_printed_citation` stored. Records the receipt on
    ``contents.printed_citation_receipt`` (once: a second call returns it
    unchanged) and returns it; None when no line was found.
    """
    contents = paper.contents
    metadata = paper.metadata
    if contents is None or metadata is None:
        return None
    existing: dict | None = getattr(contents, "printed_citation_receipt", None)
    if existing is not None:
        return existing
    line: PrintedCitation | None = getattr(contents, "printed_citation", None)
    if line is None:
        return None
    receipt: dict[str, Any] = {
        "text_ids": list(line.text_ids),
        "cue": "strong" if line.strong else "weak",
        "check": "not_parsed",
        "accepted": False,
        "filled": [],
        "agreement": {},
    }
    reference = line.reference
    if reference is not None:
        comparison = _compare(metadata, line, reference)
        receipt["agreement"] = comparison.agreement
        receipt["check"] = comparison.check
        if comparison.accepted and _abstained(paper):
            # The front matter is several papers' and the extraction chose
            # none: neither does the line.
            receipt["check"] = "front_matter_abstained"
        elif comparison.accepted:
            receipt["accepted"] = True
            receipt["filled"] = _fill(metadata, reference, line)
    contents.printed_citation_receipt = receipt
    named = [name for name in ("title", "author") if name in receipt["filled"]]
    if named:
        others = [name for name in receipt["filled"] if name not in named]
        message = (
            f"{' and '.join(named)} read from the paper's printed citation "
            f"({line.label!r}, text {', '.join(map(str, line.text_ids))})"
        )
        if others:
            message += f"; it also gave {', '.join(others)}"
        paper.processing_warnings.append(
            ProcessingWarning(WarningCode.SELF_CITATION_FILLED, message)
        )
    if receipt["filled"]:
        logger.info("Printed citation filled %s", ", ".join(receipt["filled"]))
    return receipt


__all__ = [
    "LOCATOR_FIELDS",
    "PrintedCitation",
    "apply_printed_citation",
    "find_printed_citation",
    "read_printed_citation",
    "same_title",
]

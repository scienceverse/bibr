"""JSON export for Paper objects — v13.0 schema."""

from __future__ import annotations

import base64
import copy
import logging
import re
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args
from urllib.parse import urlsplit

from pydantic import ValidationError

from bibr.export.geometry import PageGeometry

# ``bibr.export.models`` is the canonical home for every export model, and
# ``bibr.export`` re-exports the public ones straight from there. Every name
# below is used inside this module except the two marked ``noqa: F401``, which
# are kept only because importers still reach them through this module path.
from bibr.export.models import (
    _SCHEMA_VERSION,
    COUNTRY_CODE_PATTERN,
    DOI_PATTERN,
    ISO_DATE_PATTERN,
    ISSN_PATTERN,
    ORCID_PATTERN,
    PMCID_PATTERN,
    PMID_PATTERN,
    ROR_PATTERN,
    AffiliationExport,
    AffiliationMatchExport,
    AuthorExport,
    BibAuthorExport,
    BibExport,
    BibMatchExport,
    BibTypeLiteral,
    CaptionAssignmentExport,
    CaptionAssignmentReceiptExport,
    CaptionCandidateExport,
    CitationCandidateExport,
    CitationLinkingExport,
    ContributorExport,
    EnrichmentExport,
    ExtractionExport,
    FieldStatesExport,
    FigureExport,
    FloatPartExport,
    FundingExport,
    FundingMatchExport,
    InputFormatLiteral,
    LlmEngineExport,  # noqa: F401 - re-exported for existing importers
    MatchOrganizationExport,
    MetadataExport,
    MetadataMatchExport,
    OcrEngineExport,  # noqa: F401 - re-exported for existing importers
    OecdL1Literal,
    OecdL2Literal,
    PaperClassificationExport,
    PaperExport,
    PaperTypeLiteral,
    PersonNameExport,
    ReferenceReviewExport,
    ReferenceSegmentationAttemptExport,
    ReferenceYieldExport,
    RegionExport,
    ReviewExport,
    ReviewTextExport,
    ReviewTypeLiteral,
    SectionClassificationExport,
    SectionExport,
    SectionTypeLiteral,
    SelfCitationExport,
    SeverityLiteral,
    SourceExport,
    StatCompLiteral,
    StatExport,
    SubjectExport,
    SupplementExport,
    TableExport,
    TextExport,
    TextKindLiteral,
    TextRegionExport,
    UrlExport,
    UrlWhereLiteral,
    ValidationExport,
    ValidationIssueExport,
    XrefExport,
    XrefTierExport,
    XrefTierLiteral,
    XrefTypeLiteral,
)
from bibr.export.names import (
    PrintedName,
    after_repeated_author_rule,
    is_repeated_author_rule,
    split_printed_names,
)
from bibr.export.normalize import arxiv_id, credit_roles, iso_date, license_ids
from bibr.export.spans import SpanLocator, equation_span, url_span, xref_span
from bibr.export.structure_ids import ExportIds, export_ids
from bibr.extract.research_integrity import affiliation_key, collect_affiliations
from bibr.models import ORGANIZATION_ROLE, BibType, canonicalize_orcid, migrate_bib_type
from bibr.paper_contents import CanonicalSection, PaperURLLink
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.structure.citation_linker import reanchor_citation_receipt
from bibr.utils.inline_markup import StyleAligner, join_styled, transfer
from bibr.utils.text import normalize_doi
from bibr.validation import IssueSeverity, ValidationIssue

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from bibr.models import BibAuthor, PaperMetadata
    from bibr.paper import Paper
    from bibr.paper_contents import (
        CaptionAssignmentReceipt,
        CitationLinkingReceipt,
        PaperContents,
        PaperFigurePart,
        PaperSentence,
        PaperTablePart,
        ReferenceYieldReceipt,
    )


logger = logging.getLogger(__name__)

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

_BIB_TYPES = frozenset(BibType)
_PAPER_TYPES: frozenset[PaperTypeLiteral] = frozenset(get_args(PaperTypeLiteral))
_OECD_L1: frozenset[OecdL1Literal] = frozenset(get_args(OecdL1Literal))
_OECD_L2: frozenset[OecdL2Literal] = frozenset(get_args(OecdL2Literal))
_INPUT_FORMATS = frozenset(get_args(InputFormatLiteral))
_EQ_COMPS = frozenset(get_args(StatCompLiteral))
_XREF_TIERS: frozenset[XrefTierLiteral] = frozenset(get_args(XrefTierLiteral))
_REVIEW_TYPES = frozenset(get_args(ReviewTypeLiteral))

# Runtime labels spelled differently in the published vocabularies. The
# vocabulary names the format, not the file extension; bibr reads XML only as
# JATS (``SupportedFileType.XML``).
_EXPORT_INPUT_FORMATS = {
    "xml": "jats",
    "nxml": "jats",
    "jats": "jats",
    "tar.gz": "jats",
    "tgz": "jats",
    "htm": "html",
}
_EXPORT_SECTION_TYPES = {
    "open_data": "data_availability",
    "footnote": "endnote",
    "figure": "unknown",
    "table": "unknown",
}
_EXPORT_XREF_TYPES = {"foot": "footnote", "supplementary": "supplement"}

# Spellings the equation extractor's LLM path may return for a comparator.
_COMP_SPELLINGS = {
    "<=": "≤",
    ">=": "≥",
    "=<": "≤",
    "=>": "≥",
    "⩽": "≤",
    "⩾": "≥",
    "<<": "≪",
    ">>": "≫",
    "!=": "≠",
    "==": "=",
    "∼": "~",
    "≃": "≈",
    "≅": "≈",
}

_DOI_RE = re.compile(DOI_PATTERN)
_ORCID_RE = re.compile(ORCID_PATTERN)
_ROR_RE = re.compile(ROR_PATTERN)
_COUNTRY_CODE_RE = re.compile(COUNTRY_CODE_PATTERN)
_ISO_DATE_RE = re.compile(ISO_DATE_PATTERN)
_PMID_RE = re.compile(PMID_PATTERN)
_PMCID_RE = re.compile(PMCID_PATTERN)
_ISSN_RE = re.compile(ISSN_PATTERN)


def _export_pmid(value: str | None, field: str) -> str | None:
    if not value or not value.strip():
        return None
    cleaned = re.sub(r"(?i)^pmid\s*[:#]?\s*", "", value.strip()).strip()
    return _conformed(cleaned, _PMID_RE, field)


def _export_pmcid(value: str | None, field: str) -> str | None:
    if not value or not value.strip():
        return None
    cleaned = value.strip().upper()
    if cleaned.isdigit():
        cleaned = f"PMC{cleaned}"
    return _conformed(cleaned, _PMCID_RE, field)


def _export_issn(value: str | None, field: str) -> str | None:
    if not value or not value.strip():
        return None
    cleaned = re.sub(r"[\s\u2010-\u2015]+", "-", value.strip()).upper()
    if len(cleaned) == 8 and cleaned[:7].isdigit() and (cleaned[7].isdigit() or cleaned[7] == "X"):
        cleaned = f"{cleaned[:4]}-{cleaned[4:]}"
    return _conformed(cleaned, _ISSN_RE, field)


def _export_xref_type(value: str | None) -> XrefTypeLiteral:
    mapped = _EXPORT_XREF_TYPES.get(value or "", value or "")
    return cast(XrefTypeLiteral, mapped)


def _export_bib_authors(bib_rows: list[BibExport]) -> list[BibAuthorExport]:
    """Parse each reference's verbatim ``authors`` into flat ``bib_author[]`` rows."""
    out: list[BibAuthorExport] = []
    prev_names: list[PrintedName] = []
    bib_author_id = 1
    for row in bib_rows:
        raw = (row.authors or "").strip()
        if not raw:
            prev_names = []
            continue
        if is_repeated_author_rule(raw):
            rest = after_repeated_author_rule(raw)
            if not rest:
                names = list(prev_names)
            else:
                more, _et_al = split_printed_names(rest)
                names = [*prev_names[:1], *more]
        else:
            names, _et_al = split_printed_names(raw)
        prev_names = names
        pos = 1
        for person in names:
            if person.family is None and person.given is None and person.literal is None:
                continue
            out.append(
                BibAuthorExport(
                    bib_author_id=bib_author_id,
                    bib_id=row.bib_id,
                    position=pos,
                    given=person.given,
                    family=person.family,
                    suffix=person.suffix,
                    literal=person.literal,
                )
            )
            bib_author_id += 1
            pos += 1
    return out


def _styled_or_none(value: object) -> str | None:
    """A styled source when *value* is one (a non-empty str), else None."""
    return value if isinstance(value, str) and value else None


def _export_bib_type(value: str | None) -> BibTypeLiteral | None:
    """A ``BibType`` value for the schema enum, or ``None`` when absent.

    Canonical values pass through; a legacy or foreign type string (BibTeX
    ``article``, Crossref ``journal-article``) maps through
    :func:`migrate_bib_type`, which sends anything unrecognized to ``other``.
    """
    if not value:
        return None
    return cast(BibTypeLiteral, value if value in _BIB_TYPES else migrate_bib_type(value))


_Label = TypeVar("_Label", bound=str)


def _in_vocabulary(value: str | None, vocabulary: frozenset[_Label], field: str) -> _Label | None:
    """*value* when it belongs to *vocabulary*; ``None`` (logged) otherwise.

    A classifier label outside the published enum would fail the strict export
    model and with it the whole paper, so it is dropped instead.
    """
    if not value:
        return None
    if value in vocabulary:
        return value
    logger.warning("Dropping off-vocabulary %s %r from export", field, value)
    return None


def _or_none(value: str | None) -> str | None:
    """``None`` for an empty or whitespace-only string: absence is ``null``, never ``""``."""
    return value if value and value.strip() else None


_LINE_BREAK_RE = re.compile(r"\s*[\r\n]\s*")


def _one_line(caption: str | None) -> str | None:
    """A caption without the line breaks of the page it was read from."""
    return caption and _LINE_BREAK_RE.sub(" ", caption).strip()


def _snake(label: str | None) -> str | None:
    """A runtime label in the published snake_case spelling (``meta-analysis``
    -> ``meta_analysis``)."""
    return label.replace("-", "_") if label else label


def _conformed(value: str | None, pattern: re.Pattern[str], field: str) -> str | None:
    """*value* when it has the published format; ``None`` (logged) otherwise.

    For identifiers that reach the export from outside bibr (a registry record,
    a publisher's metadata): one malformed value must not fail the export.
    """
    if value is None:
        return None
    # ``fullmatch``: Python's ``$`` also matches before a final newline, which
    # the models' patterns reject.
    if pattern.fullmatch(value):
        return value
    logger.warning("Dropping malformed %s %r from export", field, value)
    return None


def _export_doi(value: str | None, field: str) -> str | None:
    """*value* as a bare, lowercase DOI, or ``None``.

    DOIs are case-insensitive; one spelling lets the paper's own DOI, its
    references' DOIs and the registries' records join.
    """
    if not value or not value.strip():
        return None
    bare = normalize_doi(value) or value.strip()
    return _conformed(bare.lower(), _DOI_RE, field)


def _export_service_id(value: str | None) -> str | None:
    """A match row's ``service_id``, with a DOI identifier lowercased like every DOI."""
    if value and normalize_doi(value) == value.strip():
        return value.strip().lower()
    return value


def _unit_interval(value: float | None, field: str) -> float | None:
    """*value* when it lies in [0, 1]; ``None`` (logged) otherwise."""
    if value is None or 0 <= value <= 1:
        return value
    logger.warning("Dropping out-of-range %s %r from export", field, value)
    return None


def _match_score(value: float | None) -> float | None:
    """A match score on the published 0–1 scale.

    Enrichment scores a match 0–100 (100 for a DOI lookup, a fuzzy title
    similarity for a search hit); every score in the export is 0–1.
    """
    if value is None:
        return None
    return round(min(max(float(value) / 100.0, 0.0), 1.0), 4)


def _export_comp(value: str) -> StatCompLiteral | None:
    """The comparator in the published spelling, or ``None`` when it is none of them."""
    comp = _COMP_SPELLINGS.get(value.strip(), value.strip())
    return cast(StatCompLiteral, comp) if comp in _EQ_COMPS else None


def _data_uri(image_b64: str | None) -> str | None:
    """A base64 image as a ``data:`` URI naming its media type.

    Figure images are JPEG crops, PNG or JPEG composites, or the image a DOCX
    embeds (any format Word takes), so the type is read from the bytes.
    """
    if not image_b64:
        return None
    if image_b64.startswith("data:"):
        return image_b64
    try:
        head = base64.b64decode(image_b64[:64] + "=" * (-len(image_b64[:64]) % 4))
    except (ValueError, TypeError):
        head = b""
    return f"data:{_image_media_type(head)};base64,{image_b64}"


def _image_media_type(head: bytes) -> str:
    """The media type of an image from its first bytes."""
    signatures = (
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"II*\x00", "image/tiff"),
        (b"MM\x00*", "image/tiff"),
        (b"BM", "image/bmp"),
        (b"\xd7\xcd\xc6\x9a", "image/wmf"),
    )
    for signature, media_type in signatures:
        if head.startswith(signature):
            return media_type
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"\x01\x00\x00\x00" and head[40:44] == b" EMF":
        return "image/emf"
    if head.lstrip().startswith((b"<svg", b"<?xml")):
        return "image/svg+xml"
    return "application/octet-stream"


def _export_author(author) -> AuthorExport:
    """One ``author[]`` row: a person's split name, or a group author's ``literal``."""
    roles = list(author.role or [])
    given, family, literal = _or_none(author.given), _or_none(author.family), None
    if ORGANIZATION_ROLE in roles:
        roles = [role for role in roles if role != ORGANIZATION_ROLE]
        literal = " ".join(part for part in (given, family) if part) or None
        given = family = None
    return AuthorExport(
        author_id=author.author_id,
        given=given,
        family=family,
        suffix=getattr(author, "suffix", None),
        literal=literal,
        email=_or_none(author.email),
        corresponding=author.corresponding,
        orcid=_conformed(canonicalize_orcid(author.orcid), _ORCID_RE, "orcid"),
        role=roles,
        credit_roles=credit_roles(roles),
    )


def _export_match_authors(authors: list[BibAuthor] | None) -> list[PersonNameExport] | None:
    if not authors:
        return None
    return [
        PersonNameExport(
            given=author.given,
            family=author.family,
            orcid=_conformed(author.orcid, _ORCID_RE, "orcid"),
            affiliation=[
                MatchOrganizationExport(name=org.name, ror=_conformed(org.ror, _ROR_RE, "ror"))
                for org in author.affiliation
            ]
            if author.affiliation
            else None,
        )
        for author in authors
    ]


def _organization_fields(org) -> dict[str, Any]:
    """The ROR organization fields shared by ``affiliation_match`` and ``funding_match``."""
    code = org.country_code.upper() if org.country_code else None
    return {
        "service_id": org.service_id,
        "score": _unit_interval(org.score, "ROR score"),
        "name": org.name,
        "country_code": _conformed(code, _COUNTRY_CODE_RE, "country_code"),
    }


def export_section_type(value: str | None) -> str | None:
    """A runtime section type in the published spelling (``open_data`` ->
    ``data_availability``), wherever the export names one."""
    return _EXPORT_SECTION_TYPES.get(value, value) if value else value


def _export_input_format(fmt: str | None) -> InputFormatLiteral:
    """The published ``input_format`` for a runtime file type."""
    exported = _EXPORT_INPUT_FORMATS.get(fmt or "", fmt)
    return cast(InputFormatLiteral, exported if exported in _INPUT_FORMATS else "unknown")


def _bib_published_date(printed_date: str | None, year: int | None) -> str | None:
    """ISO 8601 date of a reference: its printed date when that agrees with its
    year ("2020, May 3"), else the year alone."""
    iso = iso_date(printed_date)
    if year and 0 < year <= 9999 and (iso is None or not iso.startswith(f"{year:04d}")):
        return f"{year:04d}"
    return iso


def _export_affiliations(paper: Paper) -> list[AffiliationExport]:
    """The ``affiliation[]`` table, built from the author byline strings.

    Every distinct verbatim component of ``PaperAuthor.affiliation`` becomes a
    row, whether or not the LLM parse ran; the parse (``metadata.affiliations``)
    only fills the structured components of the row with the same text. Parsed
    rows with no matching byline string (natively parsed inputs) are kept after
    the byline rows.
    """
    metadata = paper.metadata
    if metadata is None:
        return []
    texts, author_ids = collect_affiliations(metadata.authors)
    # Joined on the folded key, the one collect_affiliations dedupes on, so a
    # parse keyed by a differently spaced copy of the same text still matches.
    parsed = {affiliation_key(a.text): a for a in metadata.affiliations}
    rows: list[tuple[str, list[int]]] = list(zip(texts, author_ids, strict=True))
    seen = {affiliation_key(text) for text in texts}
    rows.extend(
        (a.text, list(a.author_ids))
        for a in metadata.affiliations
        if affiliation_key(a.text) not in seen
    )
    exported = []
    for position, (text, ids) in enumerate(rows, start=1):
        parse = parsed.get(affiliation_key(text))
        exported.append(
            AffiliationExport(
                affiliation_id=position,
                text=text,
                institution=parse.institution if parse else None,
                department=parse.department if parse else None,
                city=parse.city if parse else None,
                country=parse.country if parse else None,
                author_ids=ids,
                ror=_conformed(parse.ror, _ROR_RE, "affiliation.ror") if parse else None,
            )
        )
    return exported


def bibr_producer(build_sha: str | None = None) -> dict[str, Any]:
    """``extraction.producer`` for an export this bibr writes."""
    import bibr

    return {"name": "bibr", "version": bibr.__version__, "build_sha": build_sha}


def _minimal_extraction() -> dict:
    """The ``extraction`` skeleton for a Paper exported outside the pipeline:
    no engines or settings are known, only the producer and the export time."""
    import datetime as _dt

    return {
        "producer": bibr_producer(),
        "completed_at": _dt.datetime.now(_dt.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }


def normalized_input_format(input_file) -> str | None:
    """The declared input format, lowercased ("pdf", "docx", "xml", ...).

    The pipeline stores enum member names (``"PDF"``) on
    ``InputFile.input_format`` while some callers keep a bare string; the schema
    contract is lowercase, so both shapes normalize through here — one
    implementation shared by the exporter and by ``ExportStage``, which uses it
    to tell the native-parse inputs from the OCR'd ones.
    """
    raw_fmt = getattr(input_file, "input_format", None)
    if raw_fmt is None:
        return None
    fmt = raw_fmt.file_type if hasattr(raw_fmt, "file_type") else str(raw_fmt)
    return fmt.lower() if fmt is not None else None


def _is_sane_url(url: str) -> bool:
    """Reject URLs an upstream line-wrap join left truncated (e.g. "https://blog",
    "http://scikit-learn" — a host-continuation wrap that failed to join).

    Only http/https links are checked, and only for a netloc containing at
    least one dot; everything else (doi.org links, query strings, trailing
    slashes, other schemes) passes through unchanged.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https"):
        return True
    return "." in parts.netloc


# Schemes a browser runs as script (or as an inline document) when the link is
# followed. Link targets come from untrusted markup — HTML ``<a href>``, JATS
# ``ext-link``/``uri``, DOCX hyperlinks — and readers render ``url[].href`` and
# ``bib[].url`` as anchors. Everything else passes: the real corpora carry
# ``info:``, ``ncbi-n:``, ``pdb:``, ``arxiv:``, ``mailto:`` and ``tel:`` links.
_ACTIVE_URL_SCHEMES = frozenset({"javascript", "vbscript", "data"})
_URL_SCHEME_RE = re.compile(r"([a-z][a-z0-9+.\-]*):", re.IGNORECASE)
# What a browser's URL parser ignores before reading the scheme.
_URL_LEADING_JUNK = "".join(map(chr, range(0x21)))


def _has_active_scheme(url: str) -> bool:
    """Whether following *url* would run script.

    Reads the scheme as a browser does — leading control characters and spaces
    stripped, tabs and newlines dropped anywhere, case ignored — and never
    raises, so a URL malformed elsewhere is judged by its scheme alone.
    """
    cleaned = url.lstrip(_URL_LEADING_JUNK).translate({9: None, 10: None, 13: None})
    match = _URL_SCHEME_RE.match(cleaned)
    return match is not None and match.group(1).lower() in _ACTIVE_URL_SCHEMES


def _without_active_scheme(url: str | None) -> str | None:
    """*url*, or ``None`` when its scheme would run script in a browser."""
    if url and _has_active_scheme(url):
        logger.debug("Dropping script-capable URL from export: %r", url)
        return None
    return url


def _normalize_export_url(url: str) -> str:
    """Strip PDF line-wrap artifacts and invisible wrap characters from an extracted URL.

    A URL broken across a line in the source picks up the wrap whitespace when
    the text is re-joined, and a sentence-final period gets absorbed into the
    href. metacheck patched both downstream; fix them here instead.
    """
    cleaned = "".join(url.split()).translate(
        str.maketrans("", "", "\u200b\u200c\u200d\u2060\ufeff\u00ad")
    )
    return cleaned.rstrip(".")


_OWN_SUB_DOI_SLASH_RE = re.compile(
    r"^/(?:fig(?:ure)?|table|tbl|tab|chart|scheme|box|plate|map)[-._]?\d+",
    re.IGNORECASE,
)

_LICENSE_VIEW_SENTENCE_RE = re.compile(
    r"^\s*(?:to\s+view|see)\s+a\s+copy\s+of\s+this\s+licen[cs]e,\s*visit\s+https?://creativecommons\.org/\S+\.?\s*$",
    re.IGNORECASE,
)
_EXPLICIT_PUBLISHER_NOTICE_RE = re.compile(
    r"^\s*(?:"
    r"(?:this\s+is\s+an\s+open\s+access\s+article\s+distributed|esta\s+obra\s+est[aá]\s+bajo\s+una\s+licencia\s+creative\s+commons).*?https?://\S+"
    r"|(?:for\s+)?reprints\s+and\s+permissions?\s+(?:information|queries)\b.*?(?:https?://|www\.)\S+"
    r"|received\s+\d{1,2}\s+\w+\s+\d{4};\s*received\s+in\s+revised\s+form\b.*?(?:©|https?://creativecommons\.org/\S+)"
    r"|published,?\s+.*papers?\s+in\s+press\b.*?https?://\S+"
    r"|(?:first|latest)\s+published\s*:.*?https?://\S+"
    r")",
    re.IGNORECASE,
)
_COPYRIGHT_URL_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"(?:\d{4}-\d{3}[\dX]\s*/\s*)?(?:©|\(c\)|copyright)\s*(?:\d{4}|the\s+author).*?https?://\S+"
    r"|(?:this\s+is\s+an\s+open\s+access\s+article\s+distributed|esta\s+obra\s+est[aá]\s+bajo\s+una\s+licencia\s+creative\s+commons).*?https?://\S+"
    r"|(?:for\s+)?reprints\s+and\s+permissions?\s+(?:information|queries)\b.*?(?:https?://|www\.)\S+"
    r"|received\s+\d{1,2}\s+\w+\s+\d{4};\s*received\s+in\s+revised\s+form\b.*?(?:©|https?://creativecommons\.org/\S+)"
    r"|published,?\s+.*papers?\s+in\s+press\b.*?https?://\S+"
    r"|(?:first|latest)\s+published\s*:.*?https?://\S+"
    r")",
    re.IGNORECASE,
)
_STANDALONE_DOI_URL_RE = re.compile(
    r"^https?://(?:dx\.)?doi\.org/(\S+)$",
    re.IGNORECASE,
)
_DOI_RESOLVER_URL_RE = re.compile(r"https?://(?:dx\.)?doi\.org/(\S+)", re.IGNORECASE)
_COPYRIGHT_TAIL_ANCHOR_RE = re.compile(
    r"\s+(?:\d{4}-\d{3}[\dX]\s*/\s*)?[©ª]\s*(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_LICENSE_TAIL_CUE_RE = re.compile(
    r"(?:creativecommons\.org/\S+|open\s+access\s+article\b)",
    re.IGNORECASE,
)
_BANNER_FURNITURE_CUES_RE = re.compile(
    r"(?:©|copyright\b|published\b|vol\.|article\s+reuse\s+guidelines|reprints|\b(?:19|20)\d{2},\s*\d+)",
    re.IGNORECASE,
)
_SUBSTANTIVE_DECLARATION_RE = re.compile(
    r"(?:\b(?:"
    r"(?:data|code|materials|software)(?:\s+and\s+(?:data|code|materials|software))?"
    r"\s+(?:(?:are|is)\s+available|availability|sharing)"
    r"|availability\s+of\s+(?:data|code|materials|software)"
    r"|funded\s+by|competing\s+interests|conflict\s+of\s+interest|ethics\s+approval"
    r")\b"
    r"|(?:github\.com|gitlab\.com|osf\.io|zenodo\.org|figshare\.com|datadryad\.org|ncbi\.nlm\.nih\.gov))",
    re.IGNORECASE,
)
_TAIL_URL_HOST_RE = re.compile(r"https?://([^/\s]+)", re.IGNORECASE)
_FURNITURE_TAIL_HOSTS = frozenset(
    {"creativecommons.org", "doi.org", "dx.doi.org", "rightslink.com", "copyright.com"}
)
_NON_PROSE_FURNITURE_HEADERS = frozenset({"copyright", "declarations"})


def _has_non_furniture_url(txt: str) -> bool:
    for host in _TAIL_URL_HOST_RE.findall(txt):
        clean_host = host.lower().removeprefix("www.").rstrip(".,;:)")
        if clean_host not in _FURNITURE_TAIL_HOSTS:
            return True
    return False


def _strip_trailing_copyright_license_tail(txt: str) -> str:
    """Linear-time removal of a trailing ``© YYYY ... creativecommons/open access`` tail."""
    if "©" not in txt and "ª" not in txt:
        return txt
    cue = _LICENSE_TAIL_CUE_RE.search(txt)
    if cue is None:
        return txt
    last_anchor = None
    for m in _COPYRIGHT_TAIL_ANCHOR_RE.finditer(txt, 0, cue.start()):
        last_anchor = m
    if last_anchor is None:
        return txt
    suffix = txt[last_anchor.start() :]
    if _SUBSTANTIVE_DECLARATION_RE.search(suffix) or _has_non_furniture_url(suffix):
        return txt
    return txt[: last_anchor.start()].rstrip()


def _is_own_bare_doi_link(link, own_doi: str | None) -> bool:
    """True when *link* was synthesized from a bare DOI matching the paper's own
    DOI or one of its figure/table/supplement sub-DOIs (e.g. ``.g001``, ``.t001``,
    ``/fig-1``).

    Explicit ``https://doi.org/...`` URLs (``link.completed is False``) and
    external dataset/code bare DOIs (e.g. ``doi:10.6084/m9.figshare.1``) stay.
    """
    if not own_doi or not link.completed or not link.link_text:
        return False
    printed = link.link_text.strip()
    if "://" in printed or printed.lower().startswith(("doi.org/", "dx.doi.org/", "www.")):
        return False
    doi = normalize_doi(printed)
    if not doi:
        return False
    doi_l = doi.lower()
    own_l = own_doi.lower()
    return (
        doi_l == own_l
        or doi_l.startswith(own_l + ".")
        or (
            doi_l.startswith(own_l + "/") and bool(_OWN_SUB_DOI_SLASH_RE.match(doi_l[len(own_l) :]))
        )
    )


def _is_furniture_boilerplate_sentence(
    sent: Any,
    section: Any,
    *,
    is_footnote: bool,
    own_doi: str | None,
) -> bool:
    """True when *sent* is publisher copyright, license, or banner-DOI furniture
    sitting outside running body prose."""
    txt = (getattr(sent, "text", None) or "").strip()
    if not txt or getattr(sent, "is_display_formula", False):
        return False
    sec_type = section.section_type if section is not None else None
    header = (section.header or "").strip().lower() if section is not None else ""
    if _LICENSE_VIEW_SENTENCE_RE.match(txt) and sec_type in (
        CanonicalSection.UNKNOWN,
        CanonicalSection.TITLE,
        CanonicalSection.KEYWORDS,
        None,
    ):
        return True
    is_non_body = (
        sec_type
        in (
            CanonicalSection.TITLE,
            CanonicalSection.KEYWORDS,
            CanonicalSection.ABSTRACT,
            None,
        )
        or is_footnote
        or (sec_type == CanonicalSection.UNKNOWN and header in _NON_PROSE_FURNITURE_HEADERS)
    )
    if not is_non_body:
        return False
    if _SUBSTANTIVE_DECLARATION_RE.search(txt):
        return False
    if _EXPLICIT_PUBLISHER_NOTICE_RE.match(txt):
        return True
    if header == "declarations" and _has_non_furniture_url(txt):
        return False
    own_l = own_doi.lower() if own_doi else ""
    if own_l:
        tokens = txt.split()
        if tokens and all(
            (m := _STANDALONE_DOI_URL_RE.match(tok)) and m.group(1).rstrip(".,;:").lower() == own_l
            for tok in tokens
        ):
            return True
    if _COPYRIGHT_URL_BOILERPLATE_RE.match(txt):
        return True
    if (
        (
            sec_type
            in (CanonicalSection.TITLE, CanonicalSection.KEYWORDS, CanonicalSection.UNKNOWN, None)
            or is_footnote
        )
        and own_l
        and len(txt) <= 320
        and re.search(
            r"https?://(?:dx\.)?doi\.org/" + re.escape(own_l) + r"(?![./\w-])",
            txt,
            re.IGNORECASE,
        )
        and _BANNER_FURNITURE_CUES_RE.search(txt)
    ):
        return True
    return bool(
        sec_type == CanonicalSection.TITLE
        and "©" in txt
        and "article reuse guidelines" in txt.lower()
    )


def _prepare_export_contents(
    contents: PaperContents, metadata: PaperMetadata | None
) -> tuple[PaperContents, set[int], dict[int, str]]:
    """Filter publisher-furniture sentences and trailing copyright tails for export.

    Returns ``(contents, dropped_text_ids, trimmed_prefixes)`` without mutating
    ``paper.contents``. Links from dropped sentences or stripped tails are
    routed to ``where='furniture'`` (with ``text_id=None``) so ``url[]`` retains
    them for URL recall while body ``text[]`` stays clean.
    """
    sentences = contents.sentences
    if not sentences:
        return contents, set(), {}

    sections = {s.section_id: s for s in contents.sections}
    footnote_secs = {
        s.section_id for s in sections.values() if getattr(s, "synthetic_kind", None) == "footnote"
    }
    caption_secs = {
        s.section_id
        for s in sections.values()
        if getattr(s, "synthetic_kind", None) in ("figure", "table")
    }
    reference_secs = {
        s.section_id for s in sections.values() if s.section_type == CanonicalSection.REFERENCES
    }
    ref_tids = {
        r.text_id for r in (metadata.references if metadata else []) if r.text_id is not None
    }
    supp_tids = {
        s.text_id for s in (getattr(contents, "supplements", None) or ()) if s.text_id is not None
    }
    own_doi = normalize_doi(metadata.doi) if metadata and metadata.doi else None

    dropped_tids: set[int] = set()
    trimmed_prefixes: dict[int, str] = {}
    new_sentences: list[PaperSentence] = []
    changed = False

    for sent in sentences:
        tid = sent.text_id
        sid = sent.section_id
        if (
            sent.is_display_formula
            or sid in reference_secs
            or sid in caption_secs
            or tid in ref_tids
            or tid in supp_tids
        ):
            new_sentences.append(sent)
            continue
        sec = sections.get(sid)
        is_fn = sid in footnote_secs
        if _is_furniture_boilerplate_sentence(sent, sec, is_footnote=is_fn, own_doi=own_doi):
            dropped_tids.add(tid)
            changed = True
            continue
        txt = sent.text or ""
        stripped = _strip_trailing_copyright_license_tail(txt)
        if stripped and stripped != txt and len(stripped) >= 12:
            trimmed_sent = copy.copy(sent)
            trimmed_sent.text = stripped
            trimmed_prefixes[tid] = stripped
            new_sentences.append(trimmed_sent)
            changed = True
            continue
        new_sentences.append(sent)

    if not changed:
        return contents, set(), {}
    export_contents = copy.copy(contents)
    export_contents.sentences = new_sentences
    return export_contents, dropped_tids, trimmed_prefixes


def _url_dedup_key(url: str) -> str:
    """Normalize scheme and host case while preserving case-sensitive paths/queries."""
    norm = _normalize_export_url(url)
    try:
        parts = urlsplit(norm)
    except ValueError:
        return norm
    return parts._replace(scheme=parts.scheme.lower(), netloc=parts.netloc.lower()).geturl()


def _link_in_prefix(link: PaperURLLink, prefix: str) -> bool:
    """True when an unpositioned link (``start is None``) appears in *prefix*."""
    lt = (getattr(link, "link_text", None) or "").strip()
    if lt and lt in prefix:
        return True
    raw_url = (getattr(link, "url", None) or "").strip()
    if not raw_url:
        return False
    if raw_url in prefix:
        return True
    norm_url = _normalize_export_url(raw_url)
    if norm_url and norm_url in prefix:
        return True
    bare = re.sub(r"^https?://(?:www\.)?", "", norm_url or raw_url, flags=re.IGNORECASE).rstrip("/")
    return bool(bare and bare.casefold() in prefix.casefold())


def _links_outside_reference_entries(
    contents: PaperContents,
    metadata: PaperMetadata | None,
    *,
    dropped_tids: set[int] | None = None,
    trimmed_prefixes: dict[int, str] | None = None,
) -> list[PaperURLLink]:
    """The paper's links, without those bibr completed inside a reference entry
    or synthesized from the paper's own bare DOI / figure-table sub-DOIs.

    A DOI a reference entry prints is that reference's own (``bib.doi``), not a
    link of the paper. The parser already skips bare DOIs and scheme-less URLs
    under a heading that names the reference list; a list found later, by its
    position or its entries, is only known here, where its sections are typed
    and its entries carry their row. A URL an entry prints in full stays.

    Links originating on dropped furniture sentences or stripped copyright tails
    are routed to ``where='furniture'`` (with ``text_id=None``), preserving URL
    recall while keeping furniture out of body spans.
    """
    links = contents.links
    dropped = dropped_tids or set()
    trimmed = trimmed_prefixes or {}
    own_doi = normalize_doi(metadata.doi) if metadata and metadata.doi else None
    has_completed = any(link.completed for link in links)
    entry_rows: set[int] = set()
    if has_completed:
        reference_sections = {
            section.section_id
            for section in contents.sections
            if section.section_type == CanonicalSection.REFERENCES
        }
        entry_rows = {
            reference.text_id
            for reference in (metadata.references if metadata else [])
            if reference.text_id is not None
        }
        # Read from the rows as they are now: a row can change section after parsing.
        entry_rows.update(
            sentence.text_id
            for sentence in contents.sentences
            if sentence.section_id in reference_sections
        )

    kept: list[PaperURLLink] = []
    seen_non_furniture: set[str] = set()
    seen_furniture: set[str] = set()
    routed_candidates: list[PaperURLLink] = []
    for link in links:
        if has_completed and link.completed and link.text_id in entry_rows:
            continue
        if _is_own_bare_doi_link(link, own_doi):
            continue
        tid = link.text_id
        if tid is not None and tid in dropped:
            on_dropped = True
        elif tid is not None and tid in trimmed:
            prefix = trimmed[tid]
            if link.start is not None:
                on_dropped = link.start >= len(prefix)
            else:
                on_dropped = not _link_in_prefix(link, prefix)
        else:
            on_dropped = False
        if on_dropped:
            routed_candidates.append(link)
            continue
        norm_key = _url_dedup_key(link.url)
        if getattr(link, "where", None) == "furniture":
            seen_furniture.add(norm_key)
        else:
            seen_non_furniture.add(norm_key)
        kept.append(link)

    for link in routed_candidates:
        norm_key = _url_dedup_key(link.url)
        if norm_key in seen_non_furniture or norm_key in seen_furniture:
            continue
        seen_furniture.add(norm_key)
        kept.append(
            PaperURLLink(
                url=link.url,
                section_id=0,
                paragraph_id=None,
                text_id=None,
                link_text=None,
                completed=link.completed,
                table_id=None,
                where="furniture",
            )
        )
    return kept


def _sane_export_links(links: list[PaperURLLink]) -> tuple[list[PaperURLLink], list[PaperURLLink]]:
    """Split *links* into ``(kept, dropped)`` by :func:`_is_sane_url`.

    Normalizes before the sanity check so a wrapped URL is judged on its
    repaired form, not its raw (possibly truncated-looking) one. Callers warn
    about *dropped* without re-running the predicate. A link whose scheme
    would run script is left out of both lists: it is dropped silently.
    """
    kept = []
    dropped = []
    for link in links:
        href = _normalize_export_url(link.url)
        if not _is_sane_url(href):
            logger.debug("Dropping malformed URL from export: %r", link.url)
            dropped.append(link)
        elif _without_active_scheme(href) is not None:
            kept.append(link)
    return kept, dropped


def validate_export(data: dict) -> list[str]:
    """Validate export dict against the current v13.0 Pydantic schema.

    Returns a list of validation error messages (empty if valid).
    """
    try:
        PaperExport.model_validate(data)
        return []
    except ValidationError as exc:
        return [e["msg"] for e in exc.errors()]


def _issue_key(issue: ValidationIssue) -> tuple[str, str, str, tuple[str, ...], str]:
    return (
        issue.code,
        str(issue.severity),
        issue.origin_stage,
        tuple(issue.evidence_ids),
        issue.message,
    )


def _merge_validation_issues(*groups: list[ValidationIssue]) -> list[ValidationIssue]:
    """Deduplicate stage/replay findings and return them in stable key order."""

    merged: dict[tuple[str, str, str, tuple[str, ...], str], ValidationIssue] = {}
    for issue in (issue for group in groups for issue in group):
        key = _issue_key(issue)
        current = merged.get(key)
        if current is None:
            merged[key] = issue
            continue
        merged[key] = ValidationIssue(
            code=issue.code,
            severity=issue.severity,
            message=issue.message,
            origin_stage=issue.origin_stage,
            evidence_ids=tuple(issue.evidence_ids),
            count=max(current.count, issue.count),
            blocking=current.blocking or issue.blocking,
        )
    return [merged[key] for key in sorted(merged)]


def _apply_output_validation_with_issues(
    payload: dict, stage_issues: list[ValidationIssue] | None = None
) -> tuple[dict, list[ValidationIssue]]:
    """Run the output validation gate, fold findings into *payload*, and return merged issues."""
    from bibr.export.validation import ValidationIssue
    from bibr.export.validation import validate_export as _run_output_validation

    try:
        replay_issues = _run_output_validation(payload)
    except Exception:  # noqa: BLE001 - the gate must never break export
        logger.exception("output validation gate raised")
        replay_issues = [
            ValidationIssue("VAL_INTERNAL", IssueSeverity.WARNING, "output validation gate raised")
        ]

    source_issues = list(stage_issues or [])
    source_codes = {issue.code for issue in source_issues}
    source_owned_replay_codes = {"VAL_ABSTRACT_SUSPECT", "VAL_XREF_LOW_COVERAGE"}
    replay_issues = [
        issue
        for issue in replay_issues
        if not (issue.code in source_owned_replay_codes and issue.code in source_codes)
    ]
    issues = _merge_validation_issues(source_issues, replay_issues)

    # Gate findings live only in ``validation.issues`` — mirroring them into
    # warnings duplicated the same finding in two shapes for every consumer.
    blocking = sum(1 for issue in issues if issue.blocking)
    extraction = payload.get("extraction")
    if not isinstance(extraction, dict):
        extraction = payload["extraction"] = {}
    extraction["validation"] = ValidationExport(
        errors=sum(1 for issue in issues if issue.severity == IssueSeverity.ERROR),
        warnings=sum(1 for issue in issues if issue.severity == IssueSeverity.WARNING),
        blocking=blocking,
        promotable=blocking == 0,
        issues=[
            ValidationIssueExport(
                code=issue.code,
                severity=cast(SeverityLiteral, str(issue.severity)),
                message=issue.message,
                origin_stage=issue.origin_stage,
                evidence_ids=list(issue.evidence_ids),
                count=issue.count,
                blocking=issue.blocking,
            )
            for issue in issues
        ],
    ).model_dump(mode="json")
    return payload, issues


def _apply_output_validation(
    payload: dict, stage_issues: list[ValidationIssue] | None = None
) -> dict:
    """Run the output validation gate and fold its findings into *payload*.

    Adds a structured ``extraction.validation`` block (creating ``extraction``
    for a bare payload). Gate findings are NOT
    mirrored into ``extraction.warnings``: they carry structure (code, severity,
    evidence) that a prose line throws away, and duplicating them made every
    consumer reason about two shapes of the same finding.

    Never raises: a gate failure degrades to a single ``VAL_INTERNAL`` issue.
    """
    validated, _issues = _apply_output_validation_with_issues(payload, stage_issues)
    return validated


def append_payload_warning(payload: dict, warning: ProcessingWarning) -> dict:
    """Append a non-fatal warning to an already-serialized payload.

    Warnings live at ``extraction.warnings``. Post-export mutators
    (consolidation, checkpoint enrichment replay) reach the payload after the
    export models have run, so they go through this helper instead of touching a
    root key that no longer exists. A no-op when there is no ``extraction``
    block — a Paper exported outside the pipeline has nowhere to record
    processing provenance.
    """
    extraction = payload.get("extraction")
    if not isinstance(extraction, dict):
        return payload
    existing = extraction.get("warnings")
    warnings = list(existing) if isinstance(existing, list) else []
    row = warning.to_dict()
    if row not in warnings:
        warnings.append(row)
    extraction["warnings"] = warnings
    return payload


def _field_states(
    paper: Paper,
    *,
    present: dict[str, bool],
    warnings: list,
    issues: Sequence[ValidationIssue] | None = None,
) -> FieldStatesExport:
    """``extraction.fields``: the state of each tracked field of *paper*.

    *present* says which fields have an exported value; *warnings* are the
    export's merged warning rows; *issues* defaults to ``paper.validation_issues``
    and receives the post-validation merged issues during finalization.
    """
    from bibr.field_states import FieldScope, build_field_states
    from bibr.pipeline.stages.identity import doi_field_source

    decisions = getattr(paper, "field_decisions", None)
    sources = decisions.sources() if decisions is not None else {}
    selection = paper.doi_selection
    selected = selection.selected if selection is not None else None
    if selected is not None:
        # The DOI is the identity stage's, not a field decision: its source is
        # the kind of evidence the selected candidate was read from.
        sources = {**sources, "doi": doi_field_source(selected.source_kind)}
    records = build_field_states(
        present=present,
        sources=sources,
        scope=paper.field_scope or FieldScope(),
        issues=paper.validation_issues if issues is None else issues,
        warnings=[ProcessingWarning.from_dict(row) for row in warnings],
        doi_selected=selected is not None,
        rules=decisions.rules() if decisions is not None else None,
    )
    return FieldStatesExport.model_validate(
        {field: record.to_dict() for field, record in records.items()}
    )


def _sanitize_str(s: str) -> str:
    """Replace lone surrogates in *s*, with an O(1) fast path for ASCII strings."""
    if s.isascii() or _SURROGATE_RE.search(s) is None:
        return s
    return _SURROGATE_RE.sub("\ufffd", s)


def _sanitize_json_strings(value):
    """Replace lone surrogate code points so JSON responses are UTF-8 encodable.

    Copy-on-write: avoids allocating new dicts/lists when no string contains a
    lone surrogate (the common case) while never mutating caller inputs.
    """
    if isinstance(value, str):
        return _sanitize_str(value)
    if isinstance(value, list):
        out_list: list | None = None
        for i, item in enumerate(value):
            if isinstance(item, str):
                clean = _sanitize_str(item)
            elif isinstance(item, (dict, list)):
                clean = _sanitize_json_strings(item)
            else:
                continue
            if clean is not item:
                if out_list is None:
                    out_list = list(value)
                out_list[i] = clean
        return value if out_list is None else out_list
    if isinstance(value, dict):
        out_dict: dict | None = None
        for key, item in value.items():
            clean_k = _sanitize_str(key) if isinstance(key, str) else key
            if isinstance(item, str):
                clean_v = _sanitize_str(item)
            elif isinstance(item, (dict, list)):
                clean_v = _sanitize_json_strings(item)
            else:
                clean_v = item
            if clean_k is not key:
                # Rare surrogate in a dict key: rebuild to preserve key order.
                return {
                    (_sanitize_str(k) if isinstance(k, str) else k): _sanitize_json_strings(v)
                    for k, v in value.items()
                }
            if clean_v is not item:
                if out_dict is None:
                    out_dict = dict(value)
                out_dict[key] = clean_v
        return value if out_dict is None else out_dict
    return value


def _export_float_ref(object_id: str | None, ids: ExportIds) -> str | None:
    """A caption receipt's ``figure:<id>``/``table:<id>``, with the float's export id.

    None when that float did not survive to the export: the receipt is frozen
    before floats are merged, so an id can name a float that no longer exists.
    """
    kind, _, internal = (object_id or "").partition(":")
    if not internal.isdigit():
        return None
    position = {"figure": ids.figure_id, "table": ids.table_id}.get(kind, lambda _: None)(
        int(internal)
    )
    return f"{kind}:{position}" if position is not None else None


def _export_identity_sections(identity: Any, ids: ExportIds, *, include_receipt: bool) -> Any:
    """The identity block with its DOI candidates' ids remapped to export ids.

    When *include_receipt* is False, ``receipt`` is dropped (opt-in diagnostic),
    returning None if no ``expected`` block remains.
    """
    if not isinstance(identity, dict):
        return identity
    out: dict[str, Any] = {}
    if identity.get("expected") is not None:
        out["expected"] = identity["expected"]
    receipt = identity.get("receipt") if include_receipt else None
    if isinstance(receipt, dict):

        def candidate(row: Any) -> Any:
            if not isinstance(row, dict):
                return row
            page = row.get("page")
            region_index = row.get("region_index")
            return {
                **row,
                "page": page if isinstance(page, int) and page >= 1 else None,
                "region_index": (
                    region_index if isinstance(region_index, int) and region_index >= 0 else None
                ),
                "section_id": ids.section_id(row.get("section_id")),
                "text_id": ids.text_id(row.get("text_id")),
            }

        remapped = dict(receipt)
        if "selected" in remapped:
            remapped["selected"] = candidate(remapped["selected"])
        if "candidates" in remapped:
            remapped["candidates"] = [candidate(row) for row in remapped["candidates"] or []]
        out["receipt"] = remapped
    return out or None


def _export_citation_linking(
    receipt: CitationLinkingReceipt, ids: ExportIds, text_data: list[TextExport]
) -> CitationLinkingExport:
    # Checked against the exported text, as xref spans are: text cleaning
    # after linking moves or removes the printed citations. Reanchor using
    # internal text_ids first, then remap onto exported contiguous text_ids.
    internal_texts = {
        sent.text_id: row.text for sent, row in zip(ids.sentences, text_data, strict=False)
    }
    receipt = reanchor_citation_receipt(receipt, internal_texts)
    return CitationLinkingExport(
        style_scores=dict(receipt.style_scores),
        candidates=[
            CitationCandidateExport(
                text_id=remapped_tid,
                start=max(0, candidate.start),
                end=max(0, candidate.end),
                raw=candidate.raw,
                style=candidate.style,
                bib_ids=[bid for bid in candidate.bib_ids if bid >= 1],
                evidence=list(candidate.evidence),
                confidence=_unit_interval(candidate.confidence, "citation_confidence") or 0.0,
                accepted=candidate.accepted,
                rejection_reasons=list(candidate.rejection_reasons),
            )
            for candidate in receipt.candidates
            if (remapped_tid := ids.text_id(candidate.text_id)) is not None
        ],
        resolved_candidate_fraction=_unit_interval(
            receipt.resolved_candidate_fraction, "resolved_candidate_fraction"
        )
        or 0.0,
        unique_linked_bib_fraction=_unit_interval(
            receipt.unique_linked_bib_fraction, "unique_linked_bib_fraction"
        )
        or 0.0,
    )


def _export_caption_assignment(
    receipt: CaptionAssignmentReceipt,
    contents: PaperContents,
    ids: ExportIds,
    geometry: PageGeometry,
) -> CaptionAssignmentReceiptExport:
    # Every non-null object_id must name a float that survived to the
    # export. The receipt is frozen before floats_normalize renumbers, so
    # a stale id here means its old→new remap did not reach this
    # assignment. Logged, not raised: the receipt is a diagnostic, and
    # dropping it (or the export) would hide the very inconsistency it is
    # meant to expose.
    live_object_ids = {f"figure:{item.figure_id}" for item in contents.figures} | {
        f"table:{item.table_id}" for item in contents.tables
    }
    dangling = sorted(
        {
            assignment.object_id
            for assignment in receipt.assignments
            if assignment.object_id is not None and assignment.object_id not in live_object_ids
        }
    )
    if dangling:
        logger.debug(
            "caption_assignment receipt names %d object(s) with no live float: %s",
            len(dangling),
            ", ".join(dangling[:10]),
        )
    return CaptionAssignmentReceiptExport(
        candidates=[
            CaptionCandidateExport(
                caption_id=candidate.caption_id,
                text=candidate.text,
                object_type=candidate.object_type,
                page_number=(
                    candidate.page_number
                    if isinstance(candidate.page_number, int) and candidate.page_number >= 1
                    else None
                ),
                bbox=geometry.box(candidate.page_number, candidate.bbox),
                source_index=candidate.source_index,
            )
            for candidate in receipt.candidates
        ],
        assignments=[
            CaptionAssignmentExport(
                caption_id=assignment.caption_id,
                object_id=_export_float_ref(assignment.object_id, ids),
                score=assignment.score,
                reasons=list(assignment.reasons),
                ambiguous=assignment.ambiguous,
            )
            for assignment in receipt.assignments
        ],
    )


def _export_reference_yield(receipt: ReferenceYieldReceipt) -> ReferenceYieldExport:
    return ReferenceYieldExport(
        credible_source_starts=(
            max(0, receipt.credible_source_starts)
            if receipt.credible_source_starts is not None
            else None
        ),
        attempts=[
            ReferenceSegmentationAttemptExport(
                strategy=attempt.strategy,
                spans=[list(span) for span in attempt.spans],
                credible_starts=(
                    max(0, attempt.credible_starts) if attempt.credible_starts is not None else None
                ),
                selected=attempt.selected,
                reason_flags=list(attempt.reason_flags),
            )
            for attempt in receipt.attempts
        ],
        selected_spans=[list(span) for span in receipt.selected_spans],
        source_character_coverage=_unit_interval(
            receipt.source_character_coverage, "source_character_coverage"
        ),
        parsed_count=max(0, receipt.parsed_count),
        valid_count=max(0, receipt.valid_count),
        duplicate_rate=_unit_interval(receipt.duplicate_rate, "duplicate_rate") or 0.0,
        reason_flags=list(receipt.reason_flags),
    )


def _float_part_groups(
    ids: ExportIds,
) -> Iterator[tuple[Literal["figure", "table"], int, Sequence[PaperFigurePart | PaperTablePart]]]:
    """Yield the physical parts of each float in export order."""
    for position, figure in enumerate(ids.figures, start=1):
        yield "figure", position, figure.parts
    for position, table in enumerate(ids.tables, start=1):
        yield "table", position, table.parts


def _suspect_tables(ids: ExportIds) -> list[ValidationIssue]:
    """One finding that names the tables that were hard to read, if there are any."""
    suspect = [(n, table) for n, table in enumerate(ids.tables, start=1) if table.doubtful]
    if not suspect:
        return []
    names = [
        (f"Table {table.label}" if table.label else f"the table with table_id {n}")
        + (f" (page {table.page_number})" if table.page_number else "")
        for n, table in suspect
    ]
    listed = " and ".join(part for part in (", ".join(names[:-1]), names[-1]) if part)
    return [
        ValidationIssue(
            "VAL_TABLE_SUSPECT",
            IssueSeverity.WARNING,
            f"check {listed} against the PDF: some values may stand in the wrong row or column",
            evidence_ids=tuple(f"table:{n}" for n, _ in suspect),
            count=len(suspect),
        )
    ]


def _front_styled(sentences: list[PaperSentence]) -> str | None:
    """Collect each front-matter paragraph's styled source once, in reading order."""
    rows: list[tuple[str, str | None]] = []
    seen: set[int] = set()
    for sentence in sentences:
        source = _styled_or_none(sentence.styled_source)
        if source and id(source) not in seen:
            seen.add(id(source))
            rows.append((sentence.text, source))
    return join_styled(rows)


def _export_paper_payload(
    paper: Paper,
    *,
    include_regions: bool = False,
    include_region_meta: bool = False,
    include_diagnostics: bool = False,
    validate: bool = True,
) -> dict:
    """Export Paper as a JSON-serializable dict matching the bibr v13.0 schema.

    Returns a dictionary conforming to the scienceverse paper.json schema,
    suitable for serialization with json.dumps().

    The dict is CONSTRUCTED through the ``PaperExport`` models — the schema
    is the builder, not a post-hoc checker — so any divergence raises
    ``pydantic.ValidationError`` at build time instead of shipping invalid
    output with a logged warning.

    ``include_regions`` controls whether the ``extraction.regions`` debug
    payload (per-region layout: bbox, font, content, etc.) is emitted. Off by
    default — the field is large (≈25% of typical output) and not consumed
    by Metacheck or the standard paper schema. It rides ``extraction``, so it
    is dropped when a Paper is exported outside the pipeline.

    ``include_region_meta`` controls ``extraction.text_regions``: per-sentence
    layout features (bbox, font, region type) originally added as v4 training
    features. Off by default — they are ≈19% of typical output and, like
    ``extraction.regions``, processing payload rather than paper content.

    ``include_diagnostics`` controls verbose per-candidate stage receipts
    (``extraction.diagnostics.citation_linking``, ``caption_assignment``,
    and ``reference_yield``). Off by default in v13.0 to keep standard
    exports compact and fast.

    ``validate`` (default on) runs the output validation gate
    (:mod:`bibr.export.validation`) and adds ``extraction.validation``.
    Gate findings live there only — they are never mirrored into
    ``extraction.warnings``. The gate never raises out of export.
    """
    if not paper.contents:
        raise ValueError("Paper has no contents")

    input_fmt = normalized_input_format(paper.input_file)
    # Every exported bounding box is converted from the 0..1000 layout space to
    # points on the displayed page; ``extraction.pages`` lists the page sizes.
    geometry = PageGeometry(paper.contents.page_sizes)
    # Captions and footnotes leave their synthetic sections, display equations
    # leave text[] for equation[], and every structural id becomes a 1-based
    # position in document order.
    export_contents, dropped_tids, trimmed_prefixes = _prepare_export_contents(
        paper.contents, paper.metadata
    )
    ids = export_ids(export_contents)

    # text (built from non-formula sentences; captions and footnotes carry
    # section_id=None and explicit kind="caption" / "footnote")
    text_data: list[TextExport] = []
    # v4 training layout features, opt-in: processing payload, so they ride
    # ``extraction.text_regions`` rather than the text rows. A sentence without
    # them (DOCX input, scanned PDF without a native text layer) has no row.
    text_regions: list[TextRegionExport] = []
    # Inline formatting: each sentence's styles come from the styled source of
    # the paragraph it was split from, aligned in reading order.
    aligners: dict[tuple[int, int], StyleAligner] = {}
    # The abstract section's rows, the styled source of metadata.abstract when
    # the parser read none for it.
    abstract_sections = {
        section.section_id
        for section in paper.contents.sections
        if section.section_type == CanonicalSection.ABSTRACT
    }
    reference_sections = {
        section.section_id
        for section in paper.contents.sections
        if section.section_type == CanonicalSection.REFERENCES
    }
    abstract_rows: list[tuple[str, str | None]] = []
    for sent in ids.sentences:
        exported_tid = ids.text_id(sent.text_id)
        if exported_tid is None:
            continue
        text = sent.text
        formatted: str | None = None
        if isinstance(sent.styled_source, str) and sent.styled_source:
            key = (sent.paragraph_id, id(sent.styled_source))
            aligner = aligners.get(key)
            if aligner is None:
                aligner = aligners[key] = StyleAligner(sent.styled_source)
            formatted = aligner.transfer(text)
        if sent.section_id in abstract_sections:
            abstract_rows.append((text, formatted))
        if ids.is_footnote_text(sent.text_id):
            kind: TextKindLiteral = "footnote"
        elif ids.is_caption_text(sent.text_id):
            kind = "caption"
        elif sent.section_id in reference_sections:
            kind = "reference"
        elif sent.section_id in abstract_sections:
            kind = "abstract"
        else:
            kind = "body"
        page_num = (
            sent.page_number
            if isinstance(sent.page_number, int) and sent.page_number >= 1
            else None
        )
        text_data.append(
            TextExport(
                text_id=exported_tid,
                paragraph_id=max(1, sent.paragraph_id),
                section_id=ids.section_id(sent.section_id),
                page_number=page_num,
                kind=kind,
                text=text,
                formatted=formatted,
            )
        )
        rm = sent.region_meta if include_region_meta else None
        if rm:
            raw_region_page = rm.get("region_page")
            region_page = (
                raw_region_page
                if isinstance(raw_region_page, int) and raw_region_page >= 1
                else None
            )
            text_regions.append(
                TextRegionExport(
                    text_id=exported_tid,
                    font_size=rm.get("font_size"),
                    font_bold=rm.get("font_bold"),
                    is_italic=rm.get("is_italic"),
                    page_number=region_page,
                    bbox=geometry.box(region_page, rm.get("bbox")),
                    region_type=rm.get("region_type"),
                )
            )

    def _record_ids(m) -> dict[str, Any]:
        """License and funder identifiers of one external record."""
        # Taken from the external record as deposited, like its ``url``.
        license_url = _without_active_scheme(getattr(m, "license_url", None))
        funders = getattr(m, "funders", None)
        return {
            "license_url": license_url,
            "license_spdx": license_ids(license_url)[1] if license_url else None,
            "funder": [
                {
                    "name": f.name,
                    "funder_doi": _export_doi(f.funder_doi, "funder_doi"),
                    "ror": _conformed(f.ror, _ROR_RE, "ror"),
                    "award_ids": list(f.award_ids),
                }
                for f in funders
            ]
            if funders
            else None,
        }

    # bib (flat, no nested match), bib_author (structured cited authors), and bib_match
    bib_data: list[BibExport] = []
    bib_match_data: list[BibMatchExport] = []
    for r in paper.metadata.references if paper.metadata else []:
        # ``is_in_press`` is a flag, not a year-replacement: a paper can be
        # accepted-but-not-yet-issued AND have a known copyright year. Only
        # collapse the export year to ``None`` when the year really is the
        # legacy ``0`` sentinel; preserve real numeric years otherwise.
        is_in_press = bool(getattr(r, "is_in_press", False)) or r.year == 0
        export_year = None if r.year == 0 else r.year
        # `bib[]` is the printed reference verbatim — never backfilled from
        # external matches. Crossref/OpenAlex hits live in `bib_match[]` for
        # consumers that want enrichment.
        bib_data.append(
            BibExport(
                bib_id=r.bib_id,
                text_id=ids.text_id(r.text_id),
                bib_type=_export_bib_type(r.bib_type),
                doi=_export_doi(r.doi, "bib.doi"),
                title=r.title or None,
                authors=r.authors,
                editors=r.editors,
                publisher=r.publisher,
                year=export_year,
                year_suffix=r.year_suffix,
                date=r.date,
                published_date=_bib_published_date(r.date, export_year),
                container=r.container,
                volume=r.volume,
                issue=r.issue,
                first_page=r.first_page,
                last_page=r.last_page,
                edition=r.edition,
                version=r.version,
                # Reference URLs are parsed from line-joined reference text, so
                # they carry the same wrap artifacts as ``url[].href`` and get
                # the same repair. The downstream R consumer drops its own
                # whitespace/trailing-dot patch on the strength of this release.
                url=_without_active_scheme(_normalize_export_url(r.url)) if r.url else r.url,
                is_in_press=is_in_press,
                arxiv=r.arxiv,
                pmid=_export_pmid(r.pmid, "bib.pmid"),
                series=r.series,
                access_date=r.access_date,
                note=r.note,
            )
        )
        # Flatten matches into bib_match table
        for src, m in r.match.items():
            try:
                bib_match_data.append(
                    BibMatchExport(
                        bib_id=r.bib_id,
                        service=src.value,
                        service_id=_export_service_id(m.id),
                        score=_match_score(m.score),
                        bib_type=_export_bib_type(m.bib_type),
                        doi=_export_doi(m.doi, "bib_match.doi"),
                        title=m.title,
                        author=_export_match_authors(m.authors),
                        editor=_export_match_authors(m.editors),
                        publisher=m.publisher,
                        year=m.year,
                        published_date=_conformed(m.date, _ISO_DATE_RE, "bib_match.published_date"),
                        container=m.container,
                        volume=m.volume,
                        issue=m.issue,
                        first_page=m.first_page,
                        last_page=m.last_page,
                        edition=m.edition,
                        version=m.version,
                        url=_without_active_scheme(m.url),
                        **_record_ids(m),
                    )
                )
            except Exception:
                logger.debug("Failed to serialize match for bib_id=%s src=%s", r.bib_id, src)

    bib_author_data = _export_bib_authors(bib_data)

    # metadata_match: the paper's OWN identity enrichment, flattened the same
    # way bib_match flattens reference matches (minus bib_id).
    metadata_match_data = []
    for src, m in paper.metadata.match.items() if paper.metadata else []:
        try:
            metadata_match_data.append(
                MetadataMatchExport(
                    service=src.value,
                    service_id=_export_service_id(m.id),
                    score=_match_score(m.score),
                    bib_type=_export_bib_type(m.bib_type),
                    doi=_export_doi(m.doi, "metadata_match.doi"),
                    title=m.title,
                    author=_export_match_authors(m.authors),
                    editor=_export_match_authors(m.editors),
                    publisher=m.publisher,
                    year=m.year,
                    published_date=_conformed(
                        m.date, _ISO_DATE_RE, "metadata_match.published_date"
                    ),
                    container=m.container,
                    volume=m.volume,
                    issue=m.issue,
                    first_page=m.first_page,
                    last_page=m.last_page,
                    edition=m.edition,
                    version=m.version,
                    url=_without_active_scheme(m.url),
                    **_record_ids(m),
                )
            )
        except Exception:
            logger.debug("Failed to serialize metadata match for src=%s", src)

    # Abstract/keywords policy (section fallback, keyword recovery, commentary
    # guard) is finalized in post-parse (``_finalize_abstract_and_keywords`` in
    # bibr/pipeline/stages/post_parse.py) — this layer serializes metadata
    # verbatim.
    abstract_text = ((paper.metadata.abstract or "").strip() or None) if paper.metadata else None
    contents_title_styled = _styled_or_none(getattr(paper.contents, "title_styled", None))
    exported_keywords = paper.metadata.keywords if paper.metadata else []

    # Structured enrichment completeness — emitted only when enrichment actually
    # ran (metadata.enrichment_complete is not None) and there are refs to enrich.
    enrichment_export: EnrichmentExport | None = None
    _refs = paper.metadata.references if paper.metadata else []
    if paper.metadata is not None and paper.metadata.enrichment_complete is not None and _refs:
        enrichment_export = EnrichmentExport(
            complete=paper.metadata.enrichment_complete,
            refs_enriched=sum(1 for r in _refs if r.match),
            refs_total=len(_refs),
        )

    regions_data: list[RegionExport] | None = None
    if include_regions and paper.contents.region_summaries:
        regions_data = []
        run_ocr = paper.extraction.get("ocr") if isinstance(paper.extraction, dict) else None
        run_ocr_backend = run_ocr.get("backend") if isinstance(run_ocr, dict) else None
        for region in paper.contents.region_summaries:
            # The summary measures in layout units; the export in points.
            scale = geometry.scale(region.page)
            char_density = line_height = None
            if scale is not None:
                sx, sy = scale
                if region.char_density is not None:
                    char_density = round(region.char_density / (sx * sy), 6)
                if region.estimated_line_height is not None:
                    line_height = round(region.estimated_line_height * sy, 2)
            regions_data.append(
                RegionExport(
                    page=max(1, region.page),
                    index=max(0, region.index),
                    label=region.label,
                    bbox=geometry.box(region.page, region.bbox),
                    font_size=region.font_size,
                    font_weight=region.font_weight,
                    font_bold=region.font_bold,
                    section_id=ids.section_id(region.section_id),
                    content=region.content,
                    raw_ocr_content=region.raw_ocr_content,
                    char_density=char_density,
                    estimated_line_height=line_height,
                    source=region.source,
                    read_as=region.read_as,
                    ocr_backend=(
                        (region.ocr_backend or run_ocr_backend) if region.source == "ocr" else None
                    ),
                )
            )

    # Spans of xrefs, links, expressions and citation candidates are offsets
    # into the exported text.
    texts = {row.text_id: row.text for row in text_data}

    meta = paper.metadata
    xref_locator = SpanLocator(texts, shared=True)
    url_locator = SpanLocator(texts, shared=False)
    eq_locator = SpanLocator(texts, shared=False)
    native_xml = getattr(paper.contents, "native_xml_authoritative", False)
    exported_links, dropped_links = _sane_export_links(
        _links_outside_reference_entries(
            paper.contents,
            paper.metadata,
            dropped_tids=dropped_tids,
            trimmed_prefixes=trimmed_prefixes,
        )
    )
    # A dropped link leaves no trace in the payload, so record each loss as a
    # coded warning (read on by the extraction-warnings union below). Without
    # this the malformed-URL loss is silent (audit export-3). These stay local
    # to the export: appending to paper.processing_warnings here would add a
    # duplicate on every export call.
    link_drop_warnings = [
        ProcessingWarning(
            WarningCode.URL_MALFORMED_DROPPED,
            f"Dropped malformed URL from export: {link.url[:160]!r}",
        )
        for link in dropped_links
    ]
    exported_xrefs: list[tuple[int, Any, XrefTypeLiteral, int]] = []
    for x in paper.contents.xrefs:
        remapped_tid = ids.text_id(x.text_id)
        xtype = _export_xref_type(x.xref_type)
        if remapped_tid is None or xtype is None:
            continue
        exported_xrefs.append((len(exported_xrefs) + 1, x, xtype, remapped_tid))

    # Processing facts about content rows, keyed by the rows' primary keys.
    section_classification = [
        SectionClassificationExport(
            section_id=position,
            # ``PaperSection`` defaults an unclassified section's score to 0.0
            # with no source; that is "not scored", not a zero-confidence score.
            score=_unit_interval(
                (
                    s.classification_score
                    if s.classification_source is not None or s.classification_score
                    else None
                ),
                "section classification score",
            ),
            source=s.classification_source,
            # Only said when true: a printed heading is the rule and carries no key.
            header_supplied=True if s.header_is_synthetic else None,
        )
        for position, s in enumerate(ids.sections, start=1)
    ]
    xref_tier = [
        XrefTierExport(xref_id=xref_id, tier=tier)
        for xref_id, x, _xtype, _tid in exported_xrefs
        if (tier := _in_vocabulary(_snake(x.tier), _XREF_TIERS, "xref tier"))
    ]
    license_url, license_spdx = license_ids(meta.license if meta else None)
    first_page_num = min(
        (row.page_number for row in text_data if row.page_number is not None),
        default=None,
    )
    first_page_texts = (
        [row.text for row in text_data if row.page_number == first_page_num]
        if first_page_num is not None
        else [row.text for row in text_data[:30]]
    )
    paper_type = _in_vocabulary(
        _snake(meta.paper_type if meta else None), _PAPER_TYPES, "paper_type"
    )
    oecd_l1 = _in_vocabulary(meta.oecd_l1 if meta else None, _OECD_L1, "oecd_l1")
    oecd_l2 = _in_vocabulary(meta.oecd_l2 if meta else None, _OECD_L2, "oecd_l2")
    paper_classification: PaperClassificationExport | None = None
    if meta is not None and (paper_type or oecd_l1):
        paper_classification = PaperClassificationExport(
            paper_type_confidence=_unit_interval(
                meta.paper_type_confidence if paper_type else None, "paper_type_confidence"
            ),
            oecd_confidence=_unit_interval(
                meta.oecd_confidence if oecd_l1 else None, "oecd_confidence"
            ),
        )

    # Where each printed piece of a figure or table sits: layout provenance,
    # so it rides ``extraction`` rather than the figure/table rows.
    float_parts = [
        FloatPartExport(
            object_type=object_type,
            object_id=object_id,
            part_index=index,
            page_number=(
                part.page_number
                if isinstance(part.page_number, int) and part.page_number >= 1
                else None
            ),
            bbox=geometry.box(part.page_number, part.bbox),
        )
        for object_type, object_id, parts in _float_part_groups(ids)
        for index, part in enumerate(parts, start=1)
        if part.page_number is not None or part.bbox
    ]

    # Every processing surface hangs off ``extraction``. The stage builds the
    # provenance skeleton; the receipts/enrichment/regions that only exist at
    # serialization time are folded in here. A Paper exported outside the
    # pipeline gets a minimal skeleton, so ``extraction`` is always present
    # and nothing processing-shaped has to fall back onto the content rows.
    extraction_data = (
        dict(paper.extraction) if paper.extraction is not None else _minimal_extraction()
    )
    if extraction_data is not None:
        diagnostics = dict(extraction_data.get("diagnostics") or {})
        diagnostics["references_complete"] = not bool(meta and meta.references_incomplete)
        # ``setdefault``: the pipeline's ``_build_extraction`` already stamps the
        # score, and its value wins. This only covers callers that hand-build an
        # ``extraction`` block without one, so the score is never silently lost.
        diagnostics.setdefault("text_quality", paper.text_quality)
        diagnostics["text_quality"] = _unit_interval(diagnostics["text_quality"], "text_quality")
        if section_classification:
            diagnostics["section_classification"] = section_classification
        if paper_classification is not None:
            diagnostics["paper_classification"] = paper_classification
        if xref_tier:
            diagnostics["xref_tier"] = xref_tier
        if include_diagnostics:
            if paper.contents.citation_receipt is not None:
                diagnostics["citation_linking"] = _export_citation_linking(
                    paper.contents.citation_receipt, ids, text_data
                )
            if paper.contents.caption_assignment_receipt is not None:
                diagnostics["caption_assignment"] = _export_caption_assignment(
                    paper.contents.caption_assignment_receipt, paper.contents, ids, geometry
                )
            if paper.contents.reference_yield_receipt is not None:
                diagnostics["reference_yield"] = _export_reference_yield(
                    paper.contents.reference_yield_receipt
                )
        review = getattr(paper.contents, "reference_review_receipt", None)
        if isinstance(review, dict):
            diagnostics["reference_review"] = ReferenceReviewExport.model_validate(review)
        self_citation = getattr(paper.contents, "printed_citation_receipt", None)
        if isinstance(self_citation, dict):
            sc = dict(self_citation)
            if isinstance(sc.get("text_ids"), list):
                sc["text_ids"] = [
                    tid for raw_tid in sc["text_ids"] if (tid := ids.text_id(raw_tid)) is not None
                ]
            diagnostics["self_citation"] = SelfCitationExport.model_validate(sc)
        extraction_data["diagnostics"] = diagnostics
        if identity := extraction_data.get("identity"):
            extraction_data["identity"] = _export_identity_sections(
                identity, ids, include_receipt=True
            )
        if enrichment_export is not None:
            extraction_data["enrichment"] = enrichment_export
        if paper.qualification_provenance:
            extraction_data["qualification"] = paper.qualification_provenance
        if regions_data is not None:
            extraction_data["regions"] = regions_data
        if text_regions:
            extraction_data["text_regions"] = text_regions
        if float_parts:
            extraction_data["float_parts"] = float_parts
        pages = geometry.pages()
        if pages is not None:
            extraction_data["pages"] = pages
        # Warnings are unioned rather than overwritten: the stage snapshots
        # ``paper.processing_warnings`` when it builds the block, but callers
        # (and the stage itself) may append after that point. The link-drop
        # warnings computed above join here without touching the Paper, so
        # repeated exports stay identical.
        warnings = map(
            ProcessingWarning.from_dict,
            [
                *(extraction_data.get("warnings") or []),
                *paper.processing_warnings,
                *link_drop_warnings,
            ],
        )
        extraction_data["warnings"] = [w.to_dict() for w in dict.fromkeys(warnings)]

    affiliation_data = _export_affiliations(paper)
    funding_data = [
        FundingExport(
            funding_id=position,
            funder=f.funder,
            award_ids=f.award_ids,
            funder_doi=_export_doi(f.funder_doi, "funding.funder_doi"),
        )
        for position, f in enumerate(meta.funding if meta else [], start=1)
    ]
    exported_doi = _export_doi(meta.doi if meta else None, "metadata.doi")
    from bibr.field_states import FieldScope

    field_present = {
        "title": bool(meta and meta.title),
        "author": bool(meta and meta.authors),
        "abstract": bool(abstract_text),
        "keywords": bool(exported_keywords),
        "doi": bool(exported_doi),
        "published": bool(meta and meta.published),
        "journal": bool(meta and meta.journal),
        "funding_statement": bool(meta and meta.funding_statement),
        "funding": bool(funding_data),
        "paper_type": bool(paper_type),
        "bib": bool(bib_data),
    }
    if extraction_data is not None and isinstance(paper.field_scope, FieldScope):
        extraction_data["fields"] = _field_states(
            paper,
            present=field_present,
            warnings=extraction_data.get("warnings") or [],
        )
    # ROR matches are keyed by the printed string, so a string that occurs once
    # in the table gets its match whatever position it ended up at.
    affiliation_match_data = [
        AffiliationMatchExport(
            affiliation_id=a.affiliation_id, service="ror", **_organization_fields(org)
        )
        for a in affiliation_data
        if meta
        and (org := meta.affiliation_match.get(a.text)) is not None
        and _conformed(org.service_id, _ROR_RE, "affiliation_match.service_id")
    ]
    funding_match_data = [
        FundingMatchExport(
            funding_id=f.funding_id,
            service="ror",
            **_organization_fields(org),
            funder_doi=_export_doi(org.funder_doi, "funding_match.funder_doi"),
        )
        for f in funding_data
        if meta
        and (org := meta.funder_match.get(f.funder)) is not None
        and _conformed(org.service_id, _ROR_RE, "funding_match.service_id")
    ]
    stats: list[tuple[Any, StatCompLiteral, int]] = []
    for eq in paper.contents.equations:
        comp = _export_comp(eq.comp)
        if comp is None:
            if eq.comp:  # without one it is a formula, not a comparison
                logger.warning(
                    "Statistic left out, bibr does not know its sign: %s %s %s",
                    eq.lhs,
                    eq.comp,
                    eq.rhs,
                )
            continue
        remapped_tid = ids.text_id(eq.text_id)
        if remapped_tid is None:
            continue
        stats.append((eq, comp, remapped_tid))

    sha256 = paper.input_file.sha256
    # InputFile.__post_init__ fills the name from the input path.
    assert paper.input_file.file_name is not None
    title_plain = (meta.title or None) if meta else None
    title_formatted = None
    if title_plain:
        title_formatted = transfer(title_plain, contents_title_styled)
        if title_formatted is None:
            # Fallback for titles folded from subtitles or non-title regions.
            title_formatted = transfer(title_plain, _front_styled(ids.sentences[:20]))

    abstract_formatted = None
    if abstract_text:
        abstract_formatted = transfer(
            abstract_text,
            _styled_or_none(getattr(paper.contents, "abstract_styled", None))
            or join_styled(abstract_rows),
        )
        if abstract_formatted is None and not abstract_rows:
            # An unheaded abstract can come from the front-matter sentences.
            abstract_formatted = transfer(abstract_text, _front_styled(ids.sentences[:40]))

    valid_contributor_ids = {
        c.contributor_id for c in paper.contents.contributors if c.contributor_id >= 1
    }
    valid_review_ids = {r.review_id for r in paper.contents.reviews if r.review_id >= 1}

    text_kind_by_id = {row.text_id: row.kind for row in text_data}

    def _export_url_where(
        link: PaperURLLink, remapped_tid: int | None, remapped_table_id: int | None
    ) -> UrlWhereLiteral:
        if link.where == "furniture":
            return "furniture"
        if remapped_table_id is not None:
            return "table"
        if remapped_tid is not None and text_kind_by_id.get(remapped_tid) == "reference":
            return "references"
        return "body"

    url_data = [
        UrlExport(
            url_id=position,
            href=href,
            link_text=link.link_text,
            text_id=remapped_tid,
            start=span[0] if span else None,
            end=span[1] if span else None,
            # Written on every row in v13 (null unless printed in a table cell).
            table_id=remapped_table_id,
            where=_export_url_where(link, remapped_tid, remapped_table_id),
        )
        for position, link in enumerate(exported_links, start=1)
        for href in (_normalize_export_url(link.url),)
        for remapped_tid in (ids.text_id(link.text_id) if link.text_id is not None else None,)
        for remapped_table_id in (
            ids.table_id(link.table_id) if link.table_id is not None else None,
        )
        for span in (
            url_span(url_locator, link, href, text_id=remapped_tid)
            if remapped_tid is not None
            else None,
        )
    ]

    export = PaperExport(
        paper_id=(
            paper._compute_paper_id()
            or (sha256 or paper.input_file.file_hash or "")[:16]
            or "paper"
        ),
        schema_version=_SCHEMA_VERSION,
        source=SourceExport(
            file_name=paper.input_file.file_name,
            sha256=sha256,
            input_format=_export_input_format(input_fmt),
        ),
        metadata=MetadataExport(
            title=title_plain,
            title_formatted=title_formatted,
            abstract=abstract_text,
            abstract_formatted=abstract_formatted,
            keywords=exported_keywords,
            doi=exported_doi,
            pmid=_export_pmid(meta.pmid if meta else None, "metadata.pmid"),
            pmcid=_export_pmcid(meta.pmcid if meta else None, "metadata.pmcid"),
            arxiv=(
                (meta.arxiv if meta else None)
                or arxiv_id(meta.doi if meta else None, first_page_texts)
            ),
            language=(meta.language or None) if meta else None,
            paper_type=paper_type,
            article_type=(meta.article_type or None) if meta else None,
            oecd_l1=oecd_l1,
            oecd_l2=oecd_l2,
            journal=(meta.journal or None) if meta else None,
            volume=(meta.volume or None) if meta else None,
            issue=(meta.issue or None) if meta else None,
            first_page=(meta.first_page or None) if meta else None,
            last_page=(meta.last_page or None) if meta else None,
            issn=_export_issn(meta.issn if meta else None, "metadata.issn"),
            publisher=(meta.publisher or None) if meta else None,
            published=(meta.published or None) if meta else None,
            published_date=iso_date(meta.published if meta else None),
            license=(meta.license or None) if meta else None,
            license_url=license_url,
            license_spdx=license_spdx,
            funding_statement=(meta.funding_statement or None) if meta else None,
            coi_statement=(meta.coi_statement or None) if meta else None,
            ethics_statement=(meta.ethics_statement or None) if meta else None,
            data_availability=(meta.data_availability or None) if meta else None,
        ),
        author=[_export_author(a) for a in (meta.authors if meta else [])],
        affiliation=affiliation_data,
        funding=funding_data,
        text=text_data,
        section=[
            SectionExport(
                section_id=position,
                header=_or_none(s.header),
                level=max(1, s.level),
                parent_section_id=ids.section_id(s.parent_section_id),
                section_type=(
                    cast(SectionTypeLiteral, export_section_type(s.section_type.value))
                    if s.section_type
                    else None
                ),
            )
            for position, s in enumerate(ids.sections, start=1)
        ],
        url=url_data,
        bib=bib_data,
        bib_author=bib_author_data,
        xref=[
            XrefExport(
                xref_id=xref_id,
                target_id=ids.target_id(x),
                xref_type=xtype,
                contents=x.contents,
                text_id=remapped_tid,
                start=span[0] if span else None,
                end=span[1] if span else None,
            )
            for xref_id, x, xtype, remapped_tid in exported_xrefs
            for span in (xref_span(xref_locator, texts, x, text_id=remapped_tid),)
        ],
        figure=[
            FigureExport(
                figure_id=position,
                label=_or_none(f.label),
                section_id=ids.float_section_id(f),
                text_id=ids.caption_text_id(f),
                image=_data_uri(f.image_b64),
                caption=_one_line(f.caption),
                page_number=(
                    f.page_number if isinstance(f.page_number, int) and f.page_number >= 1 else None
                ),
            )
            for position, f in enumerate(ids.figures, start=1)
        ],
        table=[
            TableExport(
                table_id=position,
                label=_or_none(t.label),
                section_id=ids.float_section_id(t),
                text_id=ids.caption_text_id(t),
                html=t.tbl_html or None,
                contents=t.contents,
                caption=_one_line(t.caption),
                page_number=(
                    t.page_number if isinstance(t.page_number, int) and t.page_number >= 1 else None
                ),
                header_rows=(
                    t.header_rows if isinstance(t.header_rows, int) and t.header_rows >= 0 else None
                ),
            )
            for position, t in enumerate(ids.tables, start=1)
        ],
        footnote=ids.footnotes,
        supplement=[
            SupplementExport(
                supplement_id=position,
                label=_or_none(s.label),
                text_id=ids.text_id(s.text_id),
                caption=_or_none(s.caption),
                doi=_export_doi(s.doi, "supplement.doi"),
                url=_or_none(s.url),
                file_name=_or_none(s.file_name),
                media_type=_or_none(s.media_type),
            )
            for position, s in enumerate(paper.contents.supplements, start=1)
        ],
        subject=[
            SubjectExport(
                subject_id=position,
                scheme=subj.scheme.strip().lower(),
                term=subj.term.strip(),
                code=_or_none(subj.code),
            )
            for position, subj in enumerate(
                (
                    s
                    for s in paper.contents.subjects
                    if s.scheme and s.scheme.strip() and s.term and s.term.strip()
                ),
                start=1,
            )
        ],
        contributor=[
            ContributorExport(
                contributor_id=c.contributor_id,
                given=_or_none(c.given),
                family=_or_none(c.family),
                literal=_or_none(c.literal),
                orcid=_conformed(canonicalize_orcid(c.orcid), _ORCID_RE, "contributor.orcid"),
                role=[r for r in c.role if r and r.strip()],
                affiliation=_or_none(c.affiliation),
            )
            for c in paper.contents.contributors
            if c.contributor_id >= 1
        ],
        review=[
            ReviewExport(
                review_id=r.review_id,
                review_type=cast(
                    ReviewTypeLiteral,
                    r.review_type if r.review_type in _REVIEW_TYPES else "other",
                ),
                title=_or_none(r.title),
                round=r.round if (r.round is not None and r.round >= 1) else None,
                date=_conformed(r.date, _ISO_DATE_RE, "review.date"),
                doi=_export_doi(r.doi, "review.doi"),
                url=_or_none(r.url),
                contributor_ids=[cid for cid in r.contributor_ids if cid in valid_contributor_ids],
            )
            for r in paper.contents.reviews
            if r.review_id >= 1
        ],
        review_text=[
            ReviewTextExport(
                review_text_id=position,
                review_id=rt.review_id,
                paragraph_id=max(1, rt.paragraph_id),
                text=rt.text,
            )
            for position, rt in enumerate(
                (t for t in paper.contents.review_texts if t.review_id in valid_review_ids),
                start=1,
            )
        ],
        equation=ids.equations,
        stat=[
            StatExport(
                stat_id=position,
                text_id=remapped_tid,
                start=span[0] if span else None,
                end=span[1] if span else None,
                grp_id=max(1, eq.grp_id),
                verbatim=texts[remapped_tid][span[0] : span[1]] if span else None,
                lhs=eq.lhs,
                df=_or_none(eq.df),
                comp=comp,
                rhs=eq.rhs,
            )
            for position, (eq, comp, remapped_tid) in enumerate(stats, start=1)
            for span in (
                equation_span(eq_locator, eq, text_id=remapped_tid, native_xml=native_xml),
            )
        ],
        metadata_match=metadata_match_data,
        affiliation_match=affiliation_match_data,
        funding_match=funding_match_data,
        bib_match=bib_match_data,
        extraction=ExtractionExport.model_validate(extraction_data),
    )

    payload = export.model_dump(by_alias=True)
    if validate:
        payload, final_issues = _apply_output_validation_with_issues(
            payload, [*paper.validation_issues, *_suspect_tables(ids)]
        )
        # Reconcile field states once against the final post-validation issues
        # and warnings so findings emitted during output validation surface in
        # extraction.fields as well as extraction.validation.
        if isinstance(paper.field_scope, FieldScope):
            extraction = payload.get("extraction")
            if isinstance(extraction, dict):
                finalized_fields = _field_states(
                    paper,
                    present=field_present,
                    warnings=extraction.get("warnings") or [],
                    issues=final_issues,
                )
                extraction["fields"] = finalized_fields.model_dump(by_alias=True)
    return cast(dict[str, Any], _sanitize_json_strings(payload))


def build_paper_export(
    paper: Paper,
    *,
    include_regions: bool = False,
    include_region_meta: bool = False,
    include_diagnostics: bool = False,
    validate: bool = True,
) -> PaperExport:
    """Build and validate the typed v13.0 export model for *paper*."""
    payload = _export_paper_payload(
        paper,
        include_regions=include_regions,
        include_region_meta=include_region_meta,
        include_diagnostics=include_diagnostics,
        validate=validate,
    )
    return PaperExport.model_validate(payload)


def export_paper_to_json(
    paper: Paper,
    *,
    include_regions: bool = False,
    include_region_meta: bool = False,
    include_diagnostics: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Export *paper* as the v13.0 dictionary payload.

    ``_export_paper_payload`` already constructs and validates the full
    :class:`PaperExport` tree (plus :class:`ValidationExport` when *validate*
    is true), dumps it with aliases, and sanitizes lone surrogates in-place —
    so returning it directly avoids a redundant full-tree re-validation and
    second dump.
    """
    return _export_paper_payload(
        paper,
        include_regions=include_regions,
        include_region_meta=include_region_meta,
        include_diagnostics=include_diagnostics,
        validate=validate,
    )

"""Structured research-integrity metadata extraction.

The pipeline resolves scalar statement ownership in
``bibr.extract.integrity_statements``. This module provides
``extract_structured_integrity``: one LLM call that parses the selected funding
statement into structured ``FundingEntry`` records, maps the
author-contributions statement onto ``PaperAuthor.role``, and parses the
deduped author-byline affiliation strings into structured ``Affiliation``
records. Skipped entirely when the funding statement, contributions statement,
and affiliation list are all empty; the caller gates it on LLM availability.
The affiliation ``text`` fields are our own verbatim strings (keyed by index
into the list we send); the LLM only supplies the parsed sub-fields.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Collection
from typing import TYPE_CHECKING

from bibr.clients.skipped import is_skipped, note_skipped
from bibr.exceptions import ProcessingError
from bibr.models import ORGANIZATION_ROLE, Affiliation, FundingEntry
from bibr.paper_contents import CanonicalSection

if TYPE_CHECKING:
    from bibr.clients.llm_protocol import LlmClient
    from bibr.extract.integrity_statements import IntegrityStatementResolution
    from bibr.models import PaperAuthor, PaperMetadata
    from bibr.paper_contents import PaperContents
    from bibr.schemas import AffiliationLLM, AuthorContributionLLM

logger = logging.getLogger(__name__)


def _build_section_text_map(contents: PaperContents) -> dict[int, str]:
    """Join sentence text per ``section_id`` (display formulas excluded).

    Rebuilt from ``sentences`` rather than reusing ``contents.sections_text``
    so it reflects the final section assignment after post-parse mutations,
    mirroring the abstract fallback in ``post_parse._finalize_abstract_and_keywords``.
    """
    grouped: dict[int, list[str]] = {}
    for sent in contents.sentences:
        if sent.is_display_formula:
            continue
        grouped.setdefault(sent.section_id, []).append(sent.text)
    return {sid: " ".join(parts).strip() for sid, parts in grouped.items()}


# Sections where run-in contribution labels ("Contributors:", "Conceptualization:",
# "Author contributions:", etc.) may safely be extracted as structured-integrity input.
# Body sections (Introduction, Methods, Results, Discussion, References) are excluded from
# generic run-in labels so prose like "Conceptualization: ..." never triggers an LLM call,
# though explicit "Author contributions:" / "CRediT ..." labels remain recoverable there.
_CONTRIBUTION_FALLBACK_SECTIONS = frozenset(
    {
        None,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.ENDNOTE,
        CanonicalSection.ACKNOWLEDGMENT,
        CanonicalSection.FUNDING,
        CanonicalSection.COI,
        CanonicalSection.ETHICS,
        CanonicalSection.OPEN_DATA,
        CanonicalSection.APPENDIX,
        CanonicalSection.UNKNOWN,
    }
)
_LABELLED_NOTE_SECTIONS = frozenset({CanonicalSection.FOOTNOTE, CanonicalSection.ENDNOTE})


def _find_labelled_contributions(contents: PaperContents) -> str | None:
    """Extract a strictly labelled contributions statement when no
    ``AUTHOR_CONTRIBUTIONS`` section exists.

    Checks, in order:
    1. ``FOOTNOTE`` / ``ENDNOTE`` sections whose heading explicitly labels author
       contributions (e.g. ``"Author contributions"``, ``"CRediT authorship
       contribution statement"``), stopping before unrelated labels.
    2. Run-in labelled statements inside footnote/back-matter sections via
       :func:`bibr.extract.contribution_rules.find_statement`.
    3. Explicit ``Author contributions:`` / ``CRediT ...`` run-in labels anywhere in
       non-formula sentences (e.g. trailing declarations attached to Discussion).

    Never concatenates unlabelled affiliation, ORCID, or correspondence footnotes.
    """
    from bibr.extract.contribution_rules import (
        find_statement,
        is_contribution_heading,
        take_statement_sentences,
    )

    sentences_by_section: dict[int, list[str]] = {}
    for sent in contents.sentences:
        if sent.is_display_formula:
            continue
        sentences_by_section.setdefault(sent.section_id, []).append(sent.text)

    headed_parts: list[str] = []
    for section in contents.sections:
        if section.section_type in _LABELLED_NOTE_SECTIONS and is_contribution_heading(
            section.header
        ):
            snippet = take_statement_sentences(sentences_by_section.get(section.section_id, ()))
            if snippet:
                headed_parts.append(snippet)
    if headed_parts:
        return "\n\n".join(headed_parts)

    section_types = {section.section_id: section.section_type for section in contents.sections}
    fallback_rows = [
        (sent.text, sent.section_id)
        for sent in contents.sentences
        if not sent.is_display_formula
        and section_types.get(sent.section_id) in _CONTRIBUTION_FALLBACK_SECTIONS
    ]
    found = find_statement(fallback_rows)
    if found:
        return found

    all_rows = [
        (sent.text, sent.section_id) for sent in contents.sentences if not sent.is_display_formula
    ]
    explicit = find_statement(all_rows, explicit_only=True)
    return explicit or None


def _text_for_type(
    contents: PaperContents, text_map: dict[int, str], section_type: CanonicalSection
) -> str | None:
    """Text of every section of ``section_type``, in document order, joined by
    a blank line. ``None`` when no such section carries text."""
    parts: list[str] = []
    for section in contents.sections:
        if section.section_type == section_type:
            text = text_map.get(section.section_id, "").strip()
            if text:
                parts.append(text)
    return "\n\n".join(parts) if parts else None


def _fold_name(text: str) -> str:
    """NFKD-strip combining diacritics and casefold for accent-insensitive matching."""
    import unicodedata

    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn"
    ).casefold()


def _initials(name: str) -> str:
    """Leading letter of each whitespace- or hyphen-separated token, folded and uppercased."""
    return "".join(tok[0] for tok in re.split(r"[\s\-]+", _fold_name(name)) if tok).upper()


def _author_initial_forms(author: PaperAuthor) -> set[str]:
    """Accepted initials spellings for an author: all-given-initials + family
    initial, and first-given-initial + family initial (so 'JW' and 'JMW' both
    match 'Jakub M Werner')."""
    given_inits = _initials(author.given)
    fam_init = _initials(author.family)
    if not given_inits or not fam_init:
        return set()
    return {given_inits + fam_init, given_inits[0] + fam_init}


def _is_initials_token(token: str) -> bool:
    """True for tokens that are purely initials (e.g. 'J.W.', 'JW', 'JMW', 'J.-W.S.', 'Ö.Y.')."""
    core = re.sub(r"[.\s\-]", "", token)
    return 2 <= len(core) <= 4 and core.isalpha() and core.isupper()


def _family_matches(token: str, author: PaperAuthor) -> bool:
    """The author's family name appears as a whole word in the printed token."""
    family = _fold_name(author.family.strip())
    if not family:
        return False
    return re.search(rf"\b{re.escape(family)}\b", _fold_name(token)) is not None


def _disambiguate_shared_family(token: str, matches: list[PaperAuthor]) -> PaperAuthor | None:
    """When several authors share a surname, disambiguate by given name or initial."""
    folded_tok = _fold_name(token)
    by_given = [
        a
        for a in matches
        if (g := _fold_name((a.given or "").strip()).split())
        and re.search(rf"\b{re.escape(g[0])}\b", folded_tok)
    ]
    if len(by_given) == 1:
        return by_given[0]
    tok_words = [w for w in re.split(r"[\s.,\-]+", folded_tok) if w]
    by_init = [
        a
        for a in matches
        if (initials := _initials(a.given or ""))
        and any(
            w[0].upper() == initials[0] and w != _fold_name(a.family.strip()) for w in tok_words
        )
    ]
    if len(by_init) == 1:
        return by_init[0]
    return None


def _match_author(token: str, authors: list[PaperAuthor]) -> PaperAuthor | None:
    """Resolve a printed contribution token to a single author, or ``None``.

    Conservative: an exact family-name match wins (disambiguated by given name
    or initial when two authors share a surname); failing that, an initials
    match is tried only when the token is purely initials. A token that still
    matches more than one author (ambiguous) resolves to ``None`` and is dropped.
    """
    token = token.strip()
    if not token:
        return None

    fam_matches = [a for a in authors if _family_matches(token, a)]
    if len(fam_matches) == 1:
        return fam_matches[0]
    if len(fam_matches) > 1:
        return _disambiguate_shared_family(token, fam_matches)

    if _is_initials_token(token):
        target = re.sub(r"[^A-Za-z]", "", _fold_name(token)).upper()
        init_matches = [a for a in authors if target in _author_initial_forms(a)]
        if len(init_matches) == 1:
            return init_matches[0]
    return None


def _apply_contributions(
    authors: list[PaperAuthor],
    contributions: list[AuthorContributionLLM],
    *,
    protected_positions: Collection[int] = (),
) -> bool:
    """Map contribution roles onto ``authors[*].role`` (verbatim). Unmatched or
    ambiguous entries are dropped; authors with no match keep ``role=[]``.
    Roles merge (order-preserving, deduplicated) — role-keyed statements
    ("Conceptualization: J.W.; Writing: J.W.") yield one entry per role for
    the same author, and a later entry must not overwrite an earlier one.

    Authors whose byline index is in ``protected_positions`` (already covered by
    local rules or native JATS roles) or who carry ``ORGANIZATION_ROLE`` are left
    untouched.

    Returns whether any role was added, so the caller can note it on the
    author receipt."""
    protected = set(protected_positions)
    position_of = {id(author): idx for idx, author in enumerate(authors)}
    added = False
    for entry in contributions:
        roles = [r.strip() for r in entry.roles if r and r.strip()]
        if not roles:
            continue
        author = _match_author(entry.author, authors)
        if author is None:
            logger.debug("Dropping unmatched contribution entry for %r", entry.author)
            continue
        if position_of[id(author)] in protected or ORGANIZATION_ROLE in author.role:
            continue
        before = len(author.role)
        author.role.extend(r for r in roles if r not in author.role)
        added = added or len(author.role) > before
    return added


_NON_WORD_RE = re.compile(r"[\W_]+")


def affiliation_key(text: str) -> str:
    """Comparison form of an affiliation string.

    Accents, case, "&" versus "and", spacing and punctuation are folded away,
    so the same printed institution compares equal whether it was copied with
    its line breaks ("...London,\r\nLondonUK") or cleaned ("...London, UK").
    Word characters of every script are kept.
    """
    raw = text or ""
    if raw.isascii():
        folded = raw.lower()
    else:
        folded = unicodedata.normalize("NFKD", raw)
        folded = "".join(ch for ch in folded if not unicodedata.combining(ch)).casefold()
    return _NON_WORD_RE.sub("", folded.replace("&", " and "))


def _separator_count(text: str) -> int:
    return len(re.findall(r"[\W_]", text))


def collect_affiliations(authors: list[PaperAuthor]) -> tuple[list[str], list[list[int]]]:
    """Split each author's ``affiliation`` on "; " into components and dedupe
    across authors, preserving first-seen order.

    Components are whitespace-collapsed and compared by :func:`affiliation_key`,
    so variants of one institution that differ only in line breaks, spacing,
    punctuation, accents or "&"/"and" become one row. Of such variants the one
    with more separators is kept ("London, UK" over "LondonUK").

    Returns ``(unique, author_ids)``: ``unique[k]`` is the k-th distinct
    affiliation string, and ``author_ids[k]`` is the ``author_id``s (in author
    order, deduped) whose affiliation contains that string as a component.
    """
    unique: list[str] = []
    author_ids: list[list[int]] = []
    index_of: dict[str, int] = {}
    for author in authors:
        seen_for_author: set[str] = set()
        for raw in author.affiliation.split("; "):
            comp = " ".join(raw.split())
            key = affiliation_key(comp)
            if not key or key in seen_for_author:
                continue
            seen_for_author.add(key)
            if key not in index_of:
                index_of[key] = len(unique)
                unique.append(comp)
                author_ids.append([])
            elif _separator_count(comp) > _separator_count(unique[index_of[key]]):
                unique[index_of[key]] = comp
            ids = author_ids[index_of[key]]
            if author.author_id not in ids:
                ids.append(author.author_id)
    return unique, author_ids


async def extract_structured_integrity(
    contents: PaperContents,
    metadata: PaperMetadata,
    llm_client: LlmClient,
    file_hash: str,
    *,
    integrity_resolution: IntegrityStatementResolution | None = None,
    funding_rules: bool = False,
    affiliation_rules: bool = False,
    contribution_rules: bool = False,
) -> None:
    """Parse structured funding, author contributions, and affiliations via a
    single LLM call.

    ``contribution_rules`` reads each author's roles from the author-contributions
    statement with the local rules (:mod:`bibr.extract.contribution_rules`), in
    every mode. In XL mode, the LLM skips contributions when all authors are
    already covered (local rules, native JATS roles, or organization markers);
    on partial coverage, XL runs a bounded fallback and merges LLM roles only
    into unresolved human authors while preserving local, native JATS, and
    organization roles. Labelled contribution statements in ``FOOTNOTE`` or
    other back-matter sections are used when no ``AUTHOR_CONTRIBUTIONS``
    section is present.

    With no LLM (standard mode), ``funding_rules`` reads the funders and award
    numbers from the funding statement with the local rules
    (:mod:`bibr.extract.funding_rules`) and ``affiliation_rules`` the parts of
    each affiliation (:mod:`bibr.extract.affiliation_rules`).

    Skips the call when the funding statement, author-contributions statement,
    and (deduped) affiliation list are all empty. Populates
    ``metadata.funding``, ``metadata.authors[*].role``, and
    ``metadata.affiliations`` (verbatim ``text`` from our own byline strings,
    parsed sub-fields from the LLM).
    """
    text_map = _build_section_text_map(contents)
    funding_text = _text_for_type(contents, text_map, CanonicalSection.FUNDING)
    if contents.preparsed_metadata is not None:
        funding_text = metadata.funding_statement
    elif integrity_resolution is not None and integrity_resolution.mode in {"shadow", "active"}:
        from bibr.extract.integrity_statements import render_selected_integrity_statement

        # funding[] is parsed from the exported statement, so the two agree;
        # the bounded selection is the fallback when nothing was exported.
        funding_text = metadata.funding_statement or render_selected_integrity_statement(
            contents,
            integrity_resolution,
            "funding_statement",
        )
    elif integrity_resolution is not None and integrity_resolution.mode == "legacy":
        legacy_indices = integrity_resolution.legacy_indices("funding_statement")
        canonical_legacy = any(
            integrity_resolution.candidates[index].method == "legacy_section_copy"
            for index in legacy_indices
        )
        funding_text = metadata.funding_statement if canonical_legacy else None
    contributions_text = _text_for_type(contents, text_map, CanonicalSection.AUTHOR_CONTRIBUTIONS)
    if not contributions_text:
        contributions_text = _find_labelled_contributions(contents)
    read_roles = contribution_rules and _apply_contribution_rules(
        contents, metadata, contributions_text
    )
    unique_affils, affil_author_ids = collect_affiliations(metadata.authors)
    # The tagger's rows that no author carries are only the local rules' to read.
    tagged_rows = affiliation_rules and is_skipped(llm_client) and bool(metadata.affiliations)
    if not funding_text and not contributions_text and not unique_affils and not tagged_rows:
        _keep_unparsed(metadata, "nothing_to_parse")
        return

    if is_skipped(llm_client):
        # Standard mode: the statements stay as printed, with no structured parts,
        # except what the local rules read when they are on. A field the rules
        # decide is decided once, by them.
        # The rules fill an empty field: funders the input declares (JATS) stay.
        read_funders = bool(funding_rules and funding_text and not metadata.funding)
        if read_funders and funding_text:
            _apply_funding_rules(metadata, funding_text)
        read_affiliations = affiliation_rules and _apply_affiliation_rules(
            metadata,
            unique_affils,
            affil_author_ids,
            native_xml=getattr(contents, "native_xml_authoritative", False),
        )
        _keep_unparsed(
            metadata,
            "skipped_standard_mode",
            skip={
                name
                for name, read in (("funding", read_funders), ("affiliations", read_affiliations))
                if read
            },
        )
        if not (read_funders or read_affiliations or read_roles):
            note_skipped(contents, "integrity")
        else:
            # Record what standard mode left to XL.
            note_skipped(contents, "integrity_parts")
            if not read_funders and funding_text and not metadata.funding:
                note_skipped(contents, "integrity_funders")
            if not read_affiliations and (unique_affils or metadata.affiliations):
                note_skipped(contents, "integrity_affiliations")
            if not read_roles and contributions_text:
                note_skipped(contents, "integrity_roles")
        return

    # Snapshot authors who already hold local-rule, native JATS, or organization
    # roles before any LLM call. Skip the LLM contribution prompt only when every
    # author in the byline is already covered; on partial local coverage, keep
    # contributions_text as a bounded fallback strictly for unresolved human
    # authors.
    protected_positions = {idx for idx, author in enumerate(metadata.authors) if author.role}
    all_authors_covered = bool(metadata.authors) and len(protected_positions) == len(
        metadata.authors
    )
    if all_authors_covered:
        contributions_text = None
        if not funding_text and not unique_affils:
            _keep_unparsed(metadata, "nothing_to_parse")
            return

    author_names = [(a.given, a.family) for a in metadata.authors]
    try:
        result = await llm_client.extract_research_integrity(
            funding_text=funding_text or "",
            contributions_text=contributions_text or "",
            author_names=author_names,
            affiliation_list=unique_affils,
            file_hash=file_hash,
        )
    except ProcessingError:
        raise
    except Exception as e:  # noqa: BLE001 — degrade gracefully, keep the paper
        from bibr.clients.llm import llm_failure_code
        from bibr.processing_warnings import ProcessingWarning, WarningCode

        logger.warning("Research-integrity extraction failed (hash=%s): %s", file_hash, e)
        warnings = getattr(contents, "processing_warnings", None)
        if isinstance(warnings, list):
            warnings.append(
                ProcessingWarning(
                    WarningCode.RESEARCH_INTEGRITY_LLM_FAILED,
                    f"{llm_failure_code(e)}: structured funding, author roles and affiliation "
                    "parts were not parsed",
                )
            )
        _keep_unparsed(metadata, "call_failed")
        return

    from bibr.extract.field_decisions import (
        FieldCandidate,
        apply_decision,
        decide_value,
        record_transforms,
    )

    existing_funder_dois = {
        f.funder.strip().casefold(): f.funder_doi
        for f in metadata.funding
        if f.funder and f.funder_doi
    }
    parsed_funding = [
        FundingEntry(
            funder=f.funder.strip(),
            award_ids=[a.strip() for a in f.award_ids if a.strip()],
            funder_doi=existing_funder_dois.get(f.funder.strip().casefold()),
        )
        for f in result.funding
        if f.funder and f.funder.strip()
    ]
    # Gate funding on the funding statement actually existing: when funding_text
    # is empty (only affiliations/contributions drove the call), NuExtract3 can
    # hallucinate placeholder funding entries — discard them wholesale.
    # Preserve natively declared funders (e.g. JATS <funding-group>) so XL
    # extraction enriches rather than overwriting native funding metadata.
    native_xml = bool(getattr(contents, "native_xml_authoritative", False))
    if native_xml and metadata.funding:
        if parsed_funding and funding_text:
            merged_funding = list(metadata.funding)
            seen_funders = {f.funder.strip().casefold() for f in merged_funding}
            for pf in parsed_funding:
                if pf.funder.strip().casefold() not in seen_funders:
                    seen_funders.add(pf.funder.strip().casefold())
                    merged_funding.append(pf)
            if len(merged_funding) > len(metadata.funding):
                apply_decision(
                    metadata,
                    decide_value("funding", FieldCandidate("funding", "llm", merged_funding)),
                )
    elif (parsed_funding and funding_text) or not metadata.funding:
        funding = FieldCandidate(
            "funding",
            "llm",
            parsed_funding if funding_text else [],
            transforms=(
                ("discarded_without_statement",) if parsed_funding and not funding_text else ()
            ),
        )
        apply_decision(metadata, decide_value("funding", funding))
    # The roles go onto the decided authors in place; the author receipt
    # records it (the one-writer scan allows this call by name).
    if (
        contributions_text
        and not all_authors_covered
        and _apply_contributions(
            metadata.authors,
            result.contributions,
            protected_positions=protected_positions,
        )
        and not read_roles
    ):
        record_transforms(metadata, "author", "contribution_roles")
    existing_by_key = {affiliation_key(a.text): a for a in metadata.affiliations}
    existing_rors = {k: a.ror for k, a in existing_by_key.items() if a.ror}
    built_affils = _build_affiliations(
        unique_affils,
        affil_author_ids,
        result.affiliations,
        existing_rors=existing_rors,
        existing_by_key=existing_by_key if native_xml else None,
    )
    # Do not wipe already-extracted affiliations (e.g. from front_tagger or
    # native JATS structured <aff>) when an LLM research-integrity call returns
    # empty predictions.
    if built_affils or not metadata.affiliations:
        apply_decision(
            metadata,
            decide_value(
                "affiliations",
                FieldCandidate(
                    "affiliations",
                    "llm",
                    built_affils,
                ),
            ),
        )


def _apply_contribution_rules(
    contents: PaperContents, metadata: PaperMetadata, statement: str | None
) -> bool:
    """Read each author's roles from the contributions statement with the local rules.

    The statement is the section of that name, or else what stands behind its label in another
    section. The roles go onto the decided authors in place, as those of the LLM do, and the
    author receipt records it. An input that declares roles (JATS) keeps them. Returns whether
    any role was added.
    """
    from bibr.extract.contribution_rules import find_statement, parse_contributions
    from bibr.extract.field_decisions import record_transforms

    authors = metadata.authors
    if not authors or any(role != ORGANIZATION_ROLE for a in authors for role in a.role):
        return False
    # A group's name is not looked for: "" matches nothing in the statement.
    names = [
        ("", "") if ORGANIZATION_ROLE in a.role else (a.given or "", a.family or "")
        for a in authors
    ]
    roles = parse_contributions(statement or "", names)
    if not roles:
        rows = [(s.text, s.section_id) for s in contents.sentences if not s.is_display_formula]
        roles = parse_contributions(find_statement(rows), names)
    if not _add_roles(metadata.authors, roles):
        return False
    record_transforms(metadata, "author", "contribution_roles")
    return True


def _add_roles(authors: list[PaperAuthor], roles: dict[int, list[str]]) -> bool:
    """Add ``roles``, by place in the byline, to the authors; a group keeps only its own.

    Returns whether any role was added."""
    added = False
    for position, read in roles.items():
        if ORGANIZATION_ROLE not in authors[position].role:
            authors[position].role.extend(read)
            added = True
    return added


def _apply_funding_rules(metadata: PaperMetadata, funding_text: str) -> None:
    """Decide ``funding`` from the statement with the local rules (no LLM)."""
    from bibr.extract.field_decisions import FieldCandidate, apply_decision, decide_value
    from bibr.extract.funding_rules import parse_funding_statement

    parsed = parse_funding_statement(
        funding_text, [(a.given or "", a.family or "") for a in metadata.authors]
    )
    entries = [FundingEntry(funder=name, award_ids=awards) for name, awards in parsed]
    apply_decision(metadata, decide_value("funding", FieldCandidate("funding", "rules", entries)))


def _apply_affiliation_rules(
    metadata: PaperMetadata,
    unique: list[str],
    author_ids: list[list[int]],
    *,
    native_xml: bool = False,
) -> bool:
    """Decide ``affiliations`` with the parts the local rules read (no LLM).

    One row per byline string, and the rows already decided (the tagger's
    affiliations that no author carries) with their parts added. One of those
    is left out when it is the postal address for correspondence: the unit and
    place of a listed affiliation again, with its street. Rows that already
    carry a parsed part are left as they are. False when there was nothing to
    read.
    """
    from bibr.extract.affiliation_rules import parse_affiliation
    from bibr.extract.field_decisions import FieldCandidate, apply_decision, decide_value

    existing = list(metadata.affiliations)
    if not unique and not existing:
        return False

    existing_by_key = {affiliation_key(a.text): a for a in existing}

    def _has_parsed_parts(row: Affiliation | None) -> bool:
        return row is not None and bool(
            row.institution or row.department or row.city or row.country
        )

    if not native_xml and any(_has_parsed_parts(a) for a in existing):
        return False
    # Keep rows that already carry a structured parse intact, while still
    # parsing other rows in the same paper that have no parsed parts yet.
    if (not unique and all(_has_parsed_parts(a) for a in existing)) or (
        unique and all(_has_parsed_parts(existing_by_key.get(affiliation_key(t))) for t in unique)
    ):
        return False

    rows: list[Affiliation] = []
    for text, ids in zip(unique, author_ids, strict=True):
        akey = affiliation_key(text)
        prev = existing_by_key.get(akey)
        if _has_parsed_parts(prev):
            assert prev is not None
            rows.append(
                Affiliation(
                    text=text,
                    author_ids=ids,
                    ror=prev.ror,
                    institution=prev.institution,
                    department=prev.department,
                    city=prev.city,
                    country=prev.country,
                )
            )
            continue
        parsed_parts = parse_affiliation(text)
        rows.append(
            Affiliation(
                text=text,
                author_ids=ids,
                ror=prev.ror if prev is not None else None,
                **parsed_parts,
            )
        )
    seen = {affiliation_key(text) for text in unique}
    # A tagger span can cover several addresses which the byline has
    # since linked separately. Keep it if it contributes any new evidence.
    carried = [
        a
        for a in existing
        if affiliation_key(a.text) not in seen
        and (
            a.author_ids
            or a.ror
            or "; " not in a.text
            or any(
                affiliation_key(part.removeprefix("and ")) not in seen
                for part in a.text.split("; ")
            )
        )
    ]

    def place(row: Affiliation) -> tuple[str, ...]:
        # A university can have the same school in two countries. Where a city is printed, the
        # country is left out: one paper prints "China" and "P.R. China".
        unit = (row.institution, row.department, row.city or row.country)
        return tuple(affiliation_key(part or "") for part in unit)

    listed = {place(row) for row in rows}
    from_tagger = [
        a
        if native_xml and _has_parsed_parts(a)
        else Affiliation(
            text=a.text, author_ids=list(a.author_ids), ror=a.ror, **parse_affiliation(a.text)
        )
        for a in carried
    ]
    from_tagger = [
        row
        for row in from_tagger
        if row.author_ids or row.ror or not row.institution or place(row) not in listed
    ]
    rows += from_tagger
    candidate = FieldCandidate(
        "affiliations", "rules", rows, transforms=("front_tagger_rows",) if from_tagger else ()
    )
    apply_decision(metadata, decide_value("affiliations", candidate))
    return True


def _keep_unparsed(metadata: PaperMetadata, rule: str, skip: Collection[str] = ()) -> None:
    """Record that the structured-integrity call left funding and affiliations as they were.

    A field in *skip* was decided already, by the local rules.
    """
    from bibr.extract.field_decisions import FieldDecision, apply_decision, field_decisions_of

    ledger = field_decisions_of(metadata)
    for name, attribute in (("funding", "funding"), ("affiliations", "affiliations")):
        if name in skip:
            continue
        decided = ledger.get(name) if ledger is not None else None
        if decided is not None and decided.source == "front_tagger":
            # The tagger's rows were decided already (the local front-matter rules).
            continue
        apply_decision(
            metadata, FieldDecision(name, getattr(metadata, attribute), None, rule, producer="llm")
        )


def _clean_component(value: str | None) -> str | None:
    """A parsed affiliation component on one line; empty-after-strip → ``None``.

    The LLM copies the page's line breaks, some of them written out as "\\n".
    """
    if value is None:
        return None
    return re.sub(r"(?:\\[rn]|\s)+", " ", value).strip() or None


def _build_affiliations(
    unique: list[str],
    author_ids: list[list[int]],
    parsed: list[AffiliationLLM],
    *,
    existing_rors: dict[str, str] | None = None,
    existing_by_key: dict[str, Affiliation] | None = None,
) -> list[Affiliation]:
    """Merge our verbatim affiliation strings with the LLM's structured parse.

    Every unique string appears in output order (regardless of LLM emission
    order); an entry with an out-of-range index is dropped and, on a duplicate
    index, the first entry wins. Native/existing structured fields are preserved
    and only missing fields are filled by the LLM.
    """
    by_index: dict[int, AffiliationLLM] = {}
    for candidate in parsed:
        if 1 <= candidate.index <= len(unique):
            by_index.setdefault(candidate.index, candidate)

    affiliations: list[Affiliation] = []
    for position, text in enumerate(unique, start=1):
        entry = by_index.get(position)
        akey = affiliation_key(text)
        prev = (existing_by_key or {}).get(akey)
        affiliations.append(
            Affiliation(
                text=text,
                institution=(
                    (prev.institution if prev and prev.institution else None)
                    or (_clean_component(entry.institution) if entry else None)
                ),
                department=(
                    (prev.department if prev and prev.department else None)
                    or (_clean_component(entry.department) if entry else None)
                ),
                city=(
                    (prev.city if prev and prev.city else None)
                    or (_clean_component(entry.city) if entry else None)
                ),
                country=(
                    (prev.country if prev and prev.country else None)
                    or (_clean_component(entry.country) if entry else None)
                ),
                author_ids=author_ids[position - 1],
                ror=(existing_rors or {}).get(akey) or (prev.ror if prev else None),
            )
        )
    return affiliations

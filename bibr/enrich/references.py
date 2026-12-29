"""Crossref-based reference enrichment.

Enriches extracted PaperReference objects with Crossref metadata:
- DOI lookup for references that already have a DOI
- Bibliographic search for references without a DOI
- Writes matches directly into each reference's ``match`` dict
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from rapidfuzz import fuzz

from bibr.config import GlobalSettings, snapshot_settings
from bibr.enrich.schemas import CrossrefAuthor, CrossrefWorkItem, plain_text, strip_notice_prefix
from bibr.models import BibAuthor, MatchFunder, MatchOrganization, canonicalize_orcid
from bibr.paper import ExternalMatch, MatchSource, PaperReference, migrate_bib_type
from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.redact import describe_error
from bibr.utils.text import normalize_doi

logger = logging.getLogger(__name__)

# Minimum fuzzy title similarity to accept a Crossref search match
_TITLE_MATCH_THRESHOLD = 80

# Minimum fuzzy container (journal/venue) similarity to accept a title-less
# fingerprint match (Strategy 3). Higher than the title gate: the container is one
# of only a few fingerprint fields, so it must align closely.
_CONTAINER_MATCH_THRESHOLD = 85

# Candidates requested for the title-less fingerprint query. See the call site.
_FINGERPRINT_ROWS = 20

# Map a resolver candidate's `source` field to the MatchSource it is stored
# under. The resolver is multi-source (OpenAlex, and Crossref when a Crossref
# index is configured); preserve that provenance rather than tagging everything
# OpenAlex. Unknown/absent source falls back to OpenAlex (no regression).
_RESOLVER_SOURCE_TO_MATCH = {
    "openalex": MatchSource.OPENALEX,
    "crossref": MatchSource.CROSSREF,
    "datacite": MatchSource.DATACITE,
}


def _resolver_match_source(cand: dict) -> MatchSource:
    """Resolve a candidate's ``source`` field to the MatchSource key for ``ref.match``."""
    return _RESOLVER_SOURCE_TO_MATCH.get(
        str(cand.get("source") or "").lower(), MatchSource.OPENALEX
    )


def _printed_fields(ref: PaperReference) -> dict[str, str | None]:
    """What the reference printed that a title match must not contradict."""
    return {
        "doi": ref.doi,
        "container": ref.container,
        "volume": ref.volume,
        "first_page": ref.first_page,
    }


# Canonical lookup outcome strings shared with check.py and EnrichmentExport reporting.
LOOKUP_OUTCOMES: tuple[str, ...] = (
    "doi_hit",
    "doi_unverified",
    "doi_rejected",
    "doi_404",
    "search_hit",
    "fingerprint_hit",
    "raw_hit",
    "clean_miss",
    "rate_limited",
    "error",
    "unchecked",
)

DoiVerificationStatus = Literal["verified", "unverified", "vetoed"]


@dataclass(frozen=True)
class DoiVerificationResult:
    """Outcome of Strategy-1 direct DOI verification across Crossref and Resolver."""

    status: DoiVerificationStatus
    score: float | None
    reason: str
    title_score: float | None = None
    first_author_match: bool | None = None
    year_diff: int | None = None


@dataclass
class ResolutionStats:
    """Per-batch tally of how references were resolved. Counts are not mutually
    exclusive: a ref whose DOI lookup errors (non-404) also attempts a search."""

    doi_attempts: int = 0
    doi_matches: int = 0
    doi_vetoes: int = 0
    doi_unverified: int = 0
    search_attempts: int = 0
    search_matches: int = 0
    resolver_attempts: int = 0
    resolver_matches: int = 0
    fallback_attempts: int = 0
    fallback_matches: int = 0
    fallback_misses: int = 0
    fallback_errors: int = 0
    fallback_timeouts: int = 0
    fingerprint_attempts: int = 0
    fingerprint_matches: int = 0
    raw_attempts: int = 0
    raw_matches: int = 0
    raw_ambiguous: int = 0
    raw_duplicates: int = 0
    failed_bib_ids: set[int] = field(default_factory=set)
    failure_details: list[ProcessingWarning] = field(default_factory=list)
    lookup_outcomes: dict[int, dict[str, Any]] = field(default_factory=dict)
    rejected_dois: dict[int, set[str]] = field(default_factory=dict)
    doi_404_refs: set[int] = field(default_factory=set)
    conflicting_candidates: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class EnrichmentReport:
    """Explicit terminal accounting for a best-effort enrichment operation."""

    attempted: int = 0
    matched: int = 0
    failed: int = 0
    details: tuple[ProcessingWarning, ...] = ()
    lookups: tuple[dict[str, Any], ...] = ()


def enrichment_export_status(report: EnrichmentReport) -> dict[str, Any]:
    """Serialize *report* to the ``extraction.enrichment`` status shape aligned
    with ``EnrichmentExport`` and :func:`bibr.enrich.check.check_bibs`."""
    return {
        "complete": report.failed == 0,
        "refs_enriched": report.matched,
        "refs_total": report.attempted,
        "lookups": [dict(row) for row in report.lookups],
    }


def _record_lookup_outcome(
    stats: ResolutionStats | None,
    ref: PaperReference,
    outcome: str,
    **extra: Any,
) -> None:
    if stats is None:
        return
    row: dict[str, Any] = {"bib_id": ref.bib_id, "outcome": outcome}
    for key, value in extra.items():
        if value is not None:
            row[key] = value
    stats.lookup_outcomes[ref.bib_id] = row


def _record_rejected_doi(
    stats: ResolutionStats | None,
    ref: PaperReference,
    doi: str | None,
) -> None:
    if stats is None:
        return
    key = _doi_key(doi)
    if key is not None:
        stats.rejected_dois.setdefault(id(ref), set()).add(key)


def _record_conflicting_candidate(
    stats: ResolutionStats | None,
    ref: PaperReference,
    cand: _TitleCandidate,
    score: float,
) -> None:
    if stats is None:
        return
    existing = stats.conflicting_candidates.get(ref.bib_id)
    if existing is not None and float(existing.get("score") or 0.0) >= score:
        return
    stats.conflicting_candidates[ref.bib_id] = {
        "doi": cand.doi,
        "title": cand.title,
        "year": cand.year,
        "score": round(score, 2),
    }


def _is_rate_limit_error(exc: BaseException) -> bool:
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429


def _record_lookup_failure_outcome(
    stats: ResolutionStats | None,
    ref: PaperReference,
    exc: BaseException,
) -> None:
    if stats is None:
        return
    existing = stats.lookup_outcomes.get(ref.bib_id)
    if existing is not None and existing.get("outcome") in (
        "doi_hit",
        "search_hit",
        "fingerprint_hit",
        "raw_hit",
        "doi_rejected",
        "doi_unverified",
        "doi_404",
    ):
        return
    outcome = "rate_limited" if _is_rate_limit_error(exc) else "error"
    _record_lookup_outcome(stats, ref, outcome)


def _finalize_lookups(
    references: list[PaperReference],
    stats: ResolutionStats,
    *,
    raw_strings: dict[int, str] | None = None,
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for ref in references:
        existing = stats.lookup_outcomes.get(ref.bib_id)
        if existing is not None:
            row = dict(existing)
        elif ref.match:
            row = {"bib_id": ref.bib_id, "outcome": "search_hit"}
        elif ref.bib_id in stats.failed_bib_ids:
            row = {"bib_id": ref.bib_id, "outcome": "error"}
        else:
            title_usable = bool(ref.title) and len(ref.title) >= 10
            fingerprint_usable = bool(
                ref.authors and ref.volume and ref.year and (ref.container or ref.first_page)
            )
            raw_usable = bool(
                raw_strings
                and raw_strings.get(ref.bib_id)
                and len(raw_strings[ref.bib_id].split()) >= 5
            )
            queried = bool(ref.doi) or title_usable or fingerprint_usable or raw_usable
            row = {"bib_id": ref.bib_id, "outcome": "clean_miss" if queried else "unchecked"}
        if not ref.match and ref.bib_id in stats.conflicting_candidates:
            row["conflicting_candidate"] = dict(stats.conflicting_candidates[ref.bib_id])
        rows.append(row)
    return tuple(rows)


def _record_terminal_failure(
    stats: ResolutionStats | None,
    ref: PaperReference,
    operation: str,
    exc: BaseException,
) -> None:
    if stats is None:
        return
    stats.failed_bib_ids.add(ref.bib_id)
    stats.failure_details.append(
        ProcessingWarning(
            WarningCode.ENRICHMENT_LOOKUP_FAILED,
            f"bib_id={ref.bib_id} {operation} failed: {_export_diagnostic(exc)}",
        )
    )


def _export_diagnostic(exc: BaseException) -> str:
    # Warnings are exported and returned by serve, and an HTTP error's text
    # quotes the request URL, credentials included. Callers log the raw error.
    return " ".join(describe_error(exc).split())


def _record_fallback_warning(
    stats: ResolutionStats,
    code: WarningCode,
    detail: str,
) -> None:
    stats.failure_details.append(ProcessingWarning(code, detail))


@dataclass
class EnrichmentPrefetch:
    """The up-front network work for one reference batch, reusable by
    :func:`enrich_references`.

    Built by :func:`prefetch_enrichment`: the Crossref client whose response
    cache the bulk DOI lookup seeded, the resolver client (constructed here
    when settings enable it and none was supplied — then *owned*, and closed
    by :meth:`aclose`), its one-time health verdict, and the batch of
    title-search candidates keyed by ``id(ref)`` exactly as
    ``_prefetch_resolver_searches`` returns them. Timing is recorded so the
    pipeline can report how much of it overlapped extraction. The prefetch
    only *reads* the references — ``enrich_references`` remains the sole
    mutator of ``PaperReference`` objects.
    """

    crossref_client: Any
    resolver_client: Any | None = None
    owns_resolver: bool = False
    resolver_healthy: bool | None = None
    """``None`` when no resolver was configured, else the health-probe verdict."""
    resolver_prefetch: dict[int, list[dict] | Exception] = field(default_factory=dict)
    resolver_prefetch_error: Exception | None = None
    """A failed prefetch search, replayed as a terminal failure per eligible ref."""
    started_at: float = 0.0
    finished_at: float = 0.0
    _closed: bool = field(default=False, repr=False)
    _close_requested: bool = field(default=False, repr=False)
    _active_borrowers: int = field(default=0, repr=False)

    @property
    def seconds(self) -> float:
        """Wall-clock seconds the prefetch took."""
        return max(0.0, self.finished_at - self.started_at)

    async def _close_owned_resolver(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.owns_resolver and self.resolver_client is not None:
            await self.resolver_client.close()

    @contextlib.asynccontextmanager
    async def borrow_resolver(self):
        """Keep an owned resolver open until a concurrent borrower exits.

        ``CrossrefEnricher`` shares this prefetch's ``ResolverClient`` across
        ``enrich_paper_identity`` and ``enrich_references`` concurrently. If
        ``enrich_references`` finishes first and calls :meth:`aclose`, the
        close is deferred until the last active borrower leaves this context.
        """
        self._active_borrowers += 1
        try:
            yield
        finally:
            self._active_borrowers -= 1
            if self._close_requested and self._active_borrowers == 0:
                await self._close_owned_resolver()

    async def aclose(self) -> None:
        """Close the resolver client if this prefetch constructed it. Idempotent."""
        self._close_requested = True
        if self._active_borrowers > 0:
            return
        await self._close_owned_resolver()


async def prefetch_enrichment(
    references: list[PaperReference],
    *,
    settings: GlobalSettings | None = None,
    crossref_client=None,
    resolver_client=None,
    on_resolver_ready: Callable[[EnrichmentPrefetch], None] | None = None,
) -> EnrichmentPrefetch:
    """Run the network work that precedes the per-reference fan-out.

    1. Resolver health probe (one call; an unhealthy service drops the whole
       resolver tier to bare Crossref, with a warning — it was configured).
    2. Every title-searchable reference's resolver search, concurrently.
    3. Crossref's bulk DOI filter query for DOI-bearing references (skipped
       for an authoritative resolver, whose clean miss never reaches Crossref).

    Only *reads* the references, so it can start as soon as they are parsed
    and overlap the rest of extraction; ``enrich_references`` then consumes the
    result instead of repeating the round-trips. An owned resolver client is
    closed on every failure path, including cancellation.
    """
    effective = settings if settings is not None else snapshot_settings()
    started = time.monotonic()
    if crossref_client is None:
        from bibr.clients.crossref import get_client

        crossref_client = get_client(settings=effective)
    prefetch = EnrichmentPrefetch(crossref_client=crossref_client, started_at=started)
    if not references:
        prefetch.finished_at = time.monotonic()
        return prefetch

    try:
        owns_resolver = False
        if resolver_client is None and effective.resolver.url and effective.resolver.enrich:
            from bibr.clients.resolver import ResolverClient

            resolver_client = ResolverClient(
                effective.resolver.url,
                timeout=effective.resolver.timeout,
                retries=effective.resolver.retries,
                retry_backoff=effective.resolver.retry_backoff,
                max_concurrency=effective.resolver.max_concurrency,
            )
            owns_resolver = True
        prefetch.resolver_client = resolver_client
        prefetch.owns_resolver = owns_resolver

        # One-time health probe: a down service or degraded index means every
        # reference would pay a failed round-trip before falling through. Skip
        # the whole resolver tier instead.
        if resolver_client is not None:
            healthy = await resolver_client.healthy()
            prefetch.resolver_healthy = healthy
            if not healthy:
                # A configured-but-unreachable resolver silently drops the whole
                # batch to bare Crossref. That is a real degradation (you asked
                # for the resolver and didn't get it), so warn rather than info —
                # the fallback is otherwise invisible. Only fires when the
                # resolver WAS configured, never when it is simply unset.
                logger.warning(
                    "Resolver unhealthy/unreachable — skipping resolver tier, "
                    "falling back to Crossref for %d refs",
                    len(references),
                )
                if owns_resolver:
                    await resolver_client.close()
                prefetch.resolver_client = None
                prefetch.owns_resolver = False
                resolver_client = None

        if on_resolver_ready is not None:
            try:
                on_resolver_ready(prefetch)
            except Exception:  # noqa: BLE001 — callback must never disturb prefetch
                logger.debug("on_resolver_ready callback failed", exc_info=True)

        # Resolve every no-DOI title search up front, concurrently, rather than
        # inline inside the per-ref fan-out — off the CrossRef-sized semaphore.
        # DOI-bearing refs keep the per-ref lookup_doi fast path. A prefetch
        # failure degrades to empty so every ref simply falls through to
        # CrossRef; the resolver never fails enrichment.
        resolver_authoritative = effective.resolver.authoritative

        async def _run_resolver_prefetch() -> None:
            if resolver_client is None:
                return
            try:
                prefetch.resolver_prefetch = await _prefetch_resolver_searches(
                    references,
                    resolver_client,
                    settings=effective,
                    raise_on_error=resolver_authoritative,
                )
            except Exception as e:  # noqa: BLE001 — must fall through, not crash
                logger.warning("Resolver prefetch search failed, falling back to CrossRef: %s", e)
                prefetch.resolver_prefetch_error = e

        async def _run_crossref_prefetch() -> None:
            try:
                await crossref_client.prefetch_works_by_doi([r.doi for r in references if r.doi])
            except Exception as e:  # noqa: BLE001 — must fall through to per-ref lookups
                logger.debug("Crossref bulk DOI prefetch skipped: %s", e)

        if (
            resolver_client is not None
            and not resolver_authoritative
            and effective.crossref.bulk_doi_lookup
        ):
            # Non-authoritative resolver and Crossref bulk DOI prefetch are independent:
            # overlap their network round-trips concurrently.
            await asyncio.gather(_run_resolver_prefetch(), _run_crossref_prefetch())
        else:
            await _run_resolver_prefetch()
            # Collapse every DOI-bearing reference into one filter query before the
            # fan-out. An authoritative resolver answers from the same corpus and
            # its clean miss deliberately skips CrossRef, so a CrossRef prefetch
            # there would buy nothing — unless its search prefetch failed, which
            # sends the batch to CrossRef after all (see enrich_references).
            skip_bulk = (
                resolver_client is not None
                and resolver_authoritative
                and prefetch.resolver_prefetch_error is None
            )
            if effective.crossref.bulk_doi_lookup and not skip_bulk:
                await _run_crossref_prefetch()
    except BaseException:
        await prefetch.aclose()
        raise

    prefetch.finished_at = time.monotonic()
    return prefetch


async def enrich_references(
    references: list[PaperReference],
    crossref_client=None,
    resolver_client=None,
    *,
    settings: GlobalSettings | None = None,
    prefetch: EnrichmentPrefetch | None = None,
    raw_strings: dict[int, str] | None = None,
) -> EnrichmentReport:
    """Enrich references with Crossref metadata.

    For each reference:
    1. If it has a DOI, look it up directly via works(ids=doi)
    2. If no DOI, search bibliographically (title + author + year)
    3. Validate search matches by fuzzy title comparison
    4. Write an ExternalMatch into ``ref.match["crossref"]``

    Failures are handled per-reference (graceful degradation).
    Requests run concurrently (bounded by semaphore) for throughput.
    Mutates references in place.

    When a resolver_client is provided (or BIBR_RESOLVER_URL + BIBR_RESOLVER_ENRICH
    are set), the resolver is tried first (after a one-time health probe; an
    unhealthy service skips the whole tier). A hit is stored under the MatchSource
    matching the candidate's source (OpenAlex or Crossref) and CrossRef is skipped
    for that reference.

    Args:
        references: List of PaperReference to match against Crossref.
        crossref_client: Optional CrossrefClient instance.
            Created on demand if not provided.
        resolver_client: Optional ResolverClient instance. When provided (or
            auto-constructed from settings), the resolver is consulted first.
        prefetch: An :class:`EnrichmentPrefetch` built earlier for *these same
            reference objects* (the pipeline starts it while extraction is
            still running). Its clients replace ``crossref_client`` /
            ``resolver_client`` and its results replace the up-front round-trips;
            ``None`` performs that work inline, exactly as before.
        raw_strings: Each reference's printed string by ``bib_id``. With
            ``resolver.raw_search`` on, references still unmatched after the
            title passes are searched with it (see :func:`_enrich_raw_strings`).
    """
    if not references:
        return EnrichmentReport()
    effective = settings if settings is not None else snapshot_settings()
    stats = ResolutionStats()

    if prefetch is None:
        prefetch = await prefetch_enrichment(
            references,
            settings=effective,
            crossref_client=crossref_client,
            resolver_client=resolver_client,
        )
    try:
        crossref_client = prefetch.crossref_client
        resolver_client = prefetch.resolver_client
        resolver_authoritative = effective.resolver.authoritative
        resolver_prefetch = prefetch.resolver_prefetch
        if prefetch.resolver_prefetch_error is not None:
            # The resolver was never asked about these references, so its empty
            # answer is not a clean miss: an authoritative resolver would otherwise
            # skip CrossRef for every one of them.
            resolver_authoritative = False
            for ref in references:
                if _resolver_search_eligible(ref):
                    _record_terminal_failure(
                        stats, ref, "resolver prefetch", prefetch.resolver_prefetch_error
                    )

        semaphore = crossref_client.enrich_semaphore

        async def _enrich_one(ref: PaperReference) -> None:
            async with semaphore:
                outcome = await _resolve_reference(
                    ref,
                    crossref_client,
                    resolver_client,
                    stats,
                    resolver_prefetch,
                    resolver_authoritative=resolver_authoritative,
                    settings=effective,
                )
                if outcome is not None:
                    source, match = outcome
                    ref.match[source] = match

        results = await asyncio.gather(
            *[_enrich_one(ref) for ref in references], return_exceptions=True
        )
        for ref, result in zip(references, results, strict=True):
            if isinstance(result, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise result
            if isinstance(result, BaseException):
                logger.warning("Reference enrichment raised for bib_id=%s: %s", ref.bib_id, result)
                _record_terminal_failure(stats, ref, "reference enrichment", result)

        if resolver_client is not None:
            try:
                await _enrich_resolver_fallback(
                    references,
                    resolver_client,
                    stats,
                    settings=effective,
                )
            except Exception as e:  # noqa: BLE001 — optional fallback cannot fail extraction
                eligible = [ref for ref in references if _resolver_fallback_eligible(ref)]
                stats.fallback_errors += len(eligible)
                logger.warning("Resolver fallback failed for %d refs: %s", len(eligible), e)
                _record_fallback_warning(
                    stats,
                    WarningCode.RESOLVER_FALLBACK_FAILED,
                    f"resolver fallback failed for {len(eligible)} refs: {_export_diagnostic(e)}",
                )
        if resolver_client is not None and raw_strings and effective.resolver.raw_search:
            try:
                await _enrich_raw_strings(
                    references, resolver_client, stats, raw_strings, settings=effective
                )
            except Exception as e:  # noqa: BLE001 — optional pass cannot fail extraction
                logger.warning("Resolver raw-string search failed: %s", e)
                _record_fallback_warning(
                    stats,
                    WarningCode.RESOLVER_FALLBACK_FAILED,
                    f"resolver raw-string search failed: {_export_diagnostic(e)}",
                )
    finally:
        await prefetch.aclose()

    matched = sum(1 for ref in references if ref.match)
    logger.info(
        "Reference enrichment: %d/%d matched "
        "(resolver %d/%d, fallback matches=%d misses=%d errors=%d timeouts=%d attempts=%d, "
        "crossref doi %d/%d, search %d/%d, fingerprint %d/%d, raw %d/%d ambiguous=%d duplicates=%d)",
        matched,
        len(references),
        stats.resolver_matches,
        stats.resolver_attempts,
        stats.fallback_matches,
        stats.fallback_misses,
        stats.fallback_errors,
        stats.fallback_timeouts,
        stats.fallback_attempts,
        stats.doi_matches,
        stats.doi_attempts,
        stats.search_matches,
        stats.search_attempts,
        stats.fingerprint_matches,
        stats.fingerprint_attempts,
        stats.raw_matches,
        stats.raw_attempts,
        stats.raw_ambiguous,
        stats.raw_duplicates,
    )
    # A reference is only "failed" if it ended UNMATCHED. A transient error in
    # an early strategy still lands in ``failed_bib_ids``, so counting that set
    # directly reported failures for references a later strategy went on to
    # match — exporting ``enrichment.complete=false`` and an ENRICHMENT_PARTIAL
    # checkpoint for papers where every reference actually matched. The
    # diagnostics still carry every attempt's failure detail.
    unresolved = {ref.bib_id for ref in references if not ref.match}
    return EnrichmentReport(
        attempted=len(references),
        matched=matched,
        failed=len(stats.failed_bib_ids & unresolved),
        details=tuple(dict.fromkeys(stats.failure_details)),
        lookups=_finalize_lookups(references, stats, raw_strings=raw_strings),
    )


def _year_from_published(published: str | None) -> int | None:
    """Parse a leading 4-digit year from a printed publication date string."""
    if not published:
        return None
    m = re.match(r"\s*(\d{4})", published)
    return int(m.group(1)) if m else None


async def enrich_paper_identity(
    metadata,
    crossref_client=None,
    resolver_client=None,
    *,
    resolver_healthy: bool | None = None,
    settings: GlobalSettings | None = None,
) -> EnrichmentReport:
    """Look up the paper's OWN DOI once and store the hit in ``metadata.match``.

    Reuses the resolver-first / CrossRef-fallback routing that reference
    enrichment uses, but only the DOI-lookup path — the paper's DOI is always
    known when this runs. The printed self-identity fields are never touched;
    enrichment lives solely in ``metadata.match``. Any failure degrades
    silently to an empty match.
    """
    if not metadata.doi:
        return EnrichmentReport()
    effective = settings if settings is not None else snapshot_settings()

    if crossref_client is None:
        from bibr.clients.crossref import get_client

        crossref_client = get_client(settings=effective)

    owns_resolver = False
    if (
        resolver_client is None
        and resolver_healthy is not False
        and effective.resolver.url
        and effective.resolver.enrich
    ):
        from bibr.clients.resolver import ResolverClient

        resolver_client = ResolverClient(
            effective.resolver.url,
            timeout=effective.resolver.timeout,
            retries=effective.resolver.retries,
            retry_backoff=effective.resolver.retry_backoff,
            max_concurrency=effective.resolver.max_concurrency,
        )
        owns_resolver = True
    if resolver_client is not None:
        healthy = (
            resolver_healthy if resolver_healthy is not None else await resolver_client.healthy()
        )
        if not healthy:
            if owns_resolver:
                await resolver_client.close()
            resolver_client = None
            owns_resolver = False

    # An empty title confines _resolve_reference to its DOI-lookup branch (the
    # title-search / fingerprint tiers are gated on a >=10-char title), so this
    # is exactly one DOI lookup — no title search on the paper's own identity.
    probe = PaperReference(
        bib_id=0,
        title="",
        doi=metadata.doi,
        year=_year_from_published(metadata.published),
        first_page=None,
        volume=None,
        authors=None,
        container=None,
    )
    stats = ResolutionStats()
    try:
        outcome = await _resolve_reference(
            probe,
            crossref_client,
            resolver_client,
            stats,
            resolver_authoritative=effective.resolver.authoritative,
            settings=effective,
            self_doi_probe=True,
        )
    except Exception as e:  # noqa: BLE001 — self-DOI enrichment must never fail the pipeline
        logger.debug("Self-DOI enrichment failed for %s: %s", metadata.doi, e)
        _record_terminal_failure(stats, probe, "paper DOI enrichment", e)
        _record_lookup_failure_outcome(stats, probe, e)
        outcome = None
    finally:
        if owns_resolver and resolver_client is not None:
            await resolver_client.close()

    if outcome is not None:
        source, match = outcome
        metadata.match[source] = match
        probe.match[source] = match
    return EnrichmentReport(
        attempted=1,
        matched=1 if outcome is not None else 0,
        # Same rule as the reference path: a strategy that errored before a
        # later one succeeded is not a failure of the enrichment.
        failed=0 if outcome is not None else len(stats.failed_bib_ids),
        details=tuple(dict.fromkeys(stats.failure_details)),
        lookups=_finalize_lookups([probe], stats),
    )


async def _fetch_crossref_item(
    ref: PaperReference,
    client,
    stats: ResolutionStats | None = None,
    *,
    self_doi_probe: bool = False,
) -> tuple[CrossrefWorkItem, float] | None:
    """Fetch a Crossref work item for a reference.

    Strategy 1: Direct DOI lookup verified by :func:`_verify_doi_candidate` — score = 100.0
    Strategy 2: Bibliographic search + title validation — score = fuzzy ratio
    Strategy 3: Title-less fingerprint search — score = container similarity

    Returns:
        (CrossrefWorkItem, score) tuple or None if no match found.
    """
    # Strategy 1: DOI lookup
    if ref.doi:
        if stats is not None:
            stats.doi_attempts += 1
        try:
            result = await client.works(ids=ref.doi)
            if isinstance(result, dict) and "message" in result:
                cr_item = CrossrefWorkItem.from_raw(result["message"])
                cand = _TitleCandidate.from_crossref(cr_item)
                verdict = _verify_doi_candidate(ref, cand, self_doi_probe=self_doi_probe)
                if verdict.status == "verified" and verdict.score is not None:
                    if stats is not None:
                        stats.doi_matches += 1
                    _record_lookup_outcome(stats, ref, "doi_hit")
                    return cr_item, verdict.score
                if verdict.status == "unverified":
                    if stats is not None:
                        stats.doi_unverified += 1
                    _record_rejected_doi(stats, ref, cand.doi or ref.doi)
                    _record_lookup_outcome(
                        stats,
                        ref,
                        "doi_unverified",
                        reason=verdict.reason,
                        record_doi=cand.doi,
                        record_title=cand.title,
                        record_year=cand.year,
                        record_bib_type=(
                            migrate_bib_type(cand.work_type) if cand.work_type else None
                        ),
                    )
                    logger.debug(
                        "DOI %s unverified (%s) for bib_id=%s — preserving printed DOI",
                        ref.doi,
                        verdict.reason,
                        ref.bib_id,
                    )
                    return None
                # Strategy-1 vetoed: record diagnostic outcome and block re-entry
                # unless it is a recoverable <=2 yr online-first year mismatch.
                if stats is not None:
                    stats.doi_vetoes += 1
                _record_lookup_outcome(
                    stats,
                    ref,
                    "doi_rejected",
                    reason=verdict.reason,
                    record_doi=cand.doi,
                    record_title=cand.title,
                    record_year=cand.year,
                    record_bib_type=migrate_bib_type(cand.work_type) if cand.work_type else None,
                    record_authors=[
                        name for a in cand.authors[:3] if (name := a.family or a.literal)
                    ]
                    or None,
                )
                if verdict.reason == "year_mismatch":
                    logger.warning(
                        "DOI %s year mismatch: ref=%s, crossref=%s — discarding Strategy-1 match",
                        ref.doi,
                        ref.year,
                        cr_item.year,
                    )
                else:
                    logger.warning(
                        "DOI %s failed Strategy-1 verification (%s) — discarding match",
                        ref.doi,
                        verdict.reason,
                    )
                if self_doi_probe:
                    return None
                recoverable_online_first = (
                    verdict.reason == "year_mismatch"
                    and verdict.year_diff is not None
                    and abs(verdict.year_diff) <= 2
                )
                if not recoverable_online_first:
                    _record_rejected_doi(stats, ref, cand.doi or ref.doi)
                # Fall through to Strategy 2 (bibliographic title search) so
                # +2 yr online-first DOIs can be recovered and conflicting
                # candidates can be recorded as diagnostics.
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.debug("DOI not found in Crossref (404): %s", ref.doi)
                if stats is not None:
                    stats.doi_404_refs.add(id(ref))
                _record_lookup_outcome(stats, ref, "doi_404", registration_agency=None)
                return None
            logger.debug("Crossref DOI lookup HTTP error for %s: %s", ref.doi, e)
            _record_terminal_failure(stats, ref, "DOI lookup", e)
            _record_lookup_failure_outcome(stats, ref, e)
        except Exception as e:
            logger.debug("Crossref DOI lookup failed for %s: %s", ref.doi, e)
            _record_terminal_failure(stats, ref, "DOI lookup", e)
            _record_lookup_failure_outcome(stats, ref, e)

    if self_doi_probe:
        return None

    excluded_dois = stats.rejected_dois.get(id(ref)) if stats is not None else None

    # Strategy 2: Bibliographic search (requires a meaningful title)
    if ref.title and len(ref.title) >= 10:
        if stats is not None:
            stats.search_attempts += 1
        query_parts = [ref.title]
        if ref.authors:
            # Use author string for better precision
            query_parts.append(ref.authors)
        if ref.year:
            query_parts.append(str(ref.year))

        query_str = " ".join(query_parts)
        try:
            result = await client.search(query=query_str, limit=3)
            if isinstance(result, dict) and "message" in result and "items" in result["message"]:
                items = result["message"]["items"]
                conflicts: list[tuple[_TitleCandidate, float]] = []
                match = _find_best_match(
                    ref.title,
                    items,
                    ref_year=ref.year,
                    ref_authors=ref.authors,
                    ref_edition=ref.edition,
                    excluded_dois=excluded_dois,
                    conflicting_out=conflicts,
                    **_printed_fields(ref),
                )
                for cand_conflict, conflict_score in conflicts:
                    _record_conflicting_candidate(stats, ref, cand_conflict, conflict_score)
                if match is not None:
                    if stats is not None:
                        stats.search_matches += 1
                    _record_lookup_outcome(stats, ref, "search_hit")
                return match
        except Exception as e:
            logger.debug(f"Crossref search failed for '{ref.title[:50]}...': {e}")
            _record_terminal_failure(stats, ref, "bibliographic search", e)
            _record_lookup_failure_outcome(stats, ref, e)

    # Strategy 3: title-less fingerprint match.
    # Science/Nature/physics citation styles omit the article title entirely
    # ("Author, Journal Vol, Page (Year)."), so Strategies 1-2 never fire. Match on
    # the printed fingerprint instead — author + container + volume + year — via
    # CrossRef's bibliographic query, validated on a strict field fingerprint rather
    # than a title. Gated to refs that carry a volume (the discriminating field for a
    # journal reference) so the path stays high-precision.
    title_usable = bool(ref.title) and len(ref.title) >= 10
    # A container OR a first page: either is enough to validate against once
    # author, volume and year agree, and parsers drop the container often enough
    # that requiring it discards recoverable references.
    fingerprint_usable = (
        ref.authors and ref.volume and ref.year and (ref.container or ref.first_page)
    )
    if not title_usable and fingerprint_usable:
        if stats is not None:
            stats.fingerprint_attempts += 1
        try:
            # Deeper than the title path's 3: a title-less fingerprint query is
            # bag-of-words over author+journal+volume+page, so the correct record
            # frequently ranks below 3 on free-text relevance. Precision is enforced
            # by _score_fingerprint's exact volume/page/year/container gates, not by
            # truncating the candidate list.
            result = await client.search(query=_fingerprint_query(ref), limit=_FINGERPRINT_ROWS)
            if isinstance(result, dict) and "message" in result and "items" in result["message"]:
                match = _find_best_fingerprint_match(
                    ref, result["message"]["items"], excluded_dois=excluded_dois
                )
                if match is not None:
                    if stats is not None:
                        stats.fingerprint_matches += 1
                    _record_lookup_outcome(stats, ref, "fingerprint_hit")
                return match
        except Exception as e:
            logger.debug(f"Crossref fingerprint search failed for bib_id={ref.bib_id}: {e}")
            _record_terminal_failure(stats, ref, "fingerprint search", e)
            _record_lookup_failure_outcome(stats, ref, e)

    return None


def _fingerprint_query(ref) -> str:
    """Build a CrossRef bibliographic query for a title-less reference from its
    printed fingerprint (authors, container, volume, first page, year)."""
    parts = [ref.authors, ref.container, str(ref.volume)]
    if ref.first_page:
        parts.append(str(ref.first_page))
    if ref.year:
        parts.append(str(ref.year))
    return " ".join(p for p in parts if p)


def _norm_token(value) -> str:
    """Normalize a volume/page token for equality: strip whitespace, lowercase, and
    drop leading zeros so ``"04"`` == ``"4"``."""
    return re.sub(r"\s+", "", str(value)).lower().lstrip("0") or "0"


# Crossref returns page ranges with whichever dash the publisher deposited —
# ASCII hyphen, en dash, em dash, or a double hyphen. Splitting on "-" alone
# left "123–130" whole, so ``first_page`` became the entire range and
# consolidation wrote that back into ``bib``.
_PAGE_RANGE_SEP_RE = re.compile(r"\s*(?:--|[-‐‑‒–—―])\s*")


def _split_page_range(page: str | None) -> tuple[str | None, str | None]:
    """Split a printed page range into ``(first_page, last_page)``."""
    if not page:
        return None, None
    parts = _PAGE_RANGE_SEP_RE.split(page.strip(), maxsplit=1)
    first = parts[0].strip() or None
    last = parts[1].strip() or None if len(parts) > 1 else None
    return first, last


def _fingerprint_field_match(ref_val, cand_val) -> bool:
    """True unless BOTH values are present and differ. A value missing on either side
    is uninformative, not disqualifying."""
    if not ref_val or not cand_val:
        return True
    return _norm_token(ref_val) == _norm_token(cand_val)


def _score_fingerprint(ref, cand: CrossrefWorkItem) -> float | None:
    """Score a CrossRef candidate for a *title-less* reference on its bibliographic
    fingerprint (no title to fuzz-match).

    Hard gates, all required: first-author surname overlap, year within ±1, container
    similarity >= threshold, and an exact volume match (volume is the discriminating
    field for a journal reference). A first page present on both sides must also agree.
    Returns the container similarity as the confidence, or None if any gate fails.
    """
    if not ref.authors:
        return None
    cand_families = [name for a in cand.authors if (name := a.family or a.literal)]
    # First author only. Accepting ANY co-author (what this used to do, despite
    # the docstring) makes the gate nearly free on a large collaboration: a
    # 200-author paper matches almost any reference that shares one name.
    if not cand_families or not _families_overlap(ref.authors, cand_families[:1]):
        return None
    if not (ref.year and cand.year and abs(ref.year - cand.year) <= 1):
        return None
    if _initials_conflict(ref.authors, cand.authors):
        return None
    cand_first_page = _split_page_range(cand.page)[0]
    if ref.container and cand.container_title:
        # token_sort_ratio, not token_set_ratio: the "set" variant scores a subset
        # against its superset as a perfect 100, so "Nature" == "Nature
        # Communications" and every Nature-family journal collapsed into one.
        csim = _container_matches(ref.container, cand.container_title)
        if csim is None:
            return None
    elif ref.first_page and cand_first_page:
        # No container to compare — the parser dropped it, or the style never
        # printed one. First author + year + volume + first page still pin the
        # article, so stand in for the container score rather than discarding a
        # reference the remaining fields identify. Volume alone would not do:
        # it spans a journal-year.
        csim = float(_CONTAINER_MATCH_THRESHOLD)
    else:
        return None
    if not (ref.volume and cand.volume and _norm_token(ref.volume) == _norm_token(cand.volume)):
        return None
    if not _fingerprint_field_match(ref.first_page, cand_first_page):
        return None
    return float(csim)


def _parse_search_items(items: list[dict]) -> list[CrossrefWorkItem]:
    """Search rows as work items. A row that does not parse is skipped: every
    row is parsed before scoring, and one malformed record must not fail the
    reference's whole search."""
    parsed: list[CrossrefWorkItem] = []
    for item in items:
        try:
            parsed.append(CrossrefWorkItem.from_raw(item))
        except (ValueError, TypeError, AttributeError) as e:
            logger.debug("Skipping a Crossref search row that does not parse: %s", e)
    return parsed


def _find_best_fingerprint_match(
    ref, items: list[dict], *, excluded_dois: set[str] | None = None
) -> tuple[CrossrefWorkItem, float] | None:
    """Pick the highest-scoring candidate that clears every fingerprint gate."""
    best_item = None
    best_score = 0.0
    for cand in _parse_search_items(items):
        if excluded_dois and (cand_key := _doi_key(cand.doi)) and cand_key in excluded_dois:
            continue
        if not _doi_agrees(ref.doi, cand.doi):
            continue
        score = _score_fingerprint(ref, cand)
        if score is not None and score > best_score:
            best_score = score
            best_item = cand
    if best_item is not None:
        return best_item, best_score
    return None


# Crossref work types that are *about* a work rather than the work itself. A
# reference never cites these, but their titles embed the cited title verbatim
# ("Review of: X" scores 89.5 against "X"), so they clear the fuzzy title gate.
_VETOED_WORK_TYPES = frozenset({"peer-review", "component", "grant", "journal-issue"})

# Titles of works *about* another work. Crossref types these `journal-article`,
# so _VETOED_WORK_TYPES can't catch them, yet they embed the cited title verbatim
# and clear the fuzzy gate ("Erratum: X" scores 92.7 against "X").
_ABOUT_TITLE_PREFIX = re.compile(
    r"^\s*(review of|comment(?:ary)? on|reply to|response to|erratum|corrigendum"
    r"|correction|author response|editorial on|retraction)\b",
    re.IGNORECASE,
)


def _about_the_work(ref_title: str, cand_title: str) -> bool:
    """True when the candidate is a commentary on the reference rather than it.

    Only fires when the *candidate* carries the prefix and the *reference* does
    not, so a reference that genuinely cites an erratum still resolves to it.
    """
    return bool(_ABOUT_TITLE_PREFIX.match(cand_title)) and not _ABOUT_TITLE_PREFIX.match(ref_title)


# Dropped when matching a printed journal abbreviation against a full title:
# ISO4 omits them ("Q. J. Econ." -> "Quarterly Journal of Economics").
_CONTAINER_STOPWORDS = frozenset({"of", "the", "and", "for", "in", "on", "a", "an"})

# A parenthesised expansion appended to a printed journal abbreviation.
_CONTAINER_GLOSS_RE = re.compile(r"\([^)]*\)")


def _abbrev_container_match(ref_container: str, cand_container: str) -> bool:
    """True if ``ref_container`` reads as an ISO4/LTWA-style abbreviation of
    ``cand_container``.

    The citation styles that omit article titles are the same ones that abbreviate
    journal names, so the fingerprint path routinely compares "Clim. Change" against
    Crossref's "Climatic Change" — which ``token_sort_ratio`` scores at 81.5, under
    the 85 gate. Match token-by-token instead: an abbreviated token matches a
    candidate token it prefixes, and candidate stopwords may be skipped.
    """
    ref_tokens = [t for t in re.split(r"[^\w.]+", ref_container.lower()) if t.strip(".")]
    cand_tokens = [t for t in re.split(r"[^\w]+", cand_container.lower()) if t]
    if not ref_tokens or not cand_tokens:
        return False
    ci = 0
    for rt in ref_tokens:
        # Prefix-match whether or not the token carries ISO4's period: publishers
        # print "J. Risk Uncertain" for "Journal of Risk and Uncertainty", marking
        # only some of the truncations. Over-matching is held in check by the
        # consume-the-whole-candidate rule below, not by the period.
        stem = rt.rstrip(".")
        while ci < len(cand_tokens):
            ct = cand_tokens[ci]
            ci += 1
            if ct.startswith(stem):
                break
            if ct in _CONTAINER_STOPWORDS:
                continue
            return False
        else:
            return False
    # The abbreviation must account for the WHOLE candidate name. Without this,
    # "Nature" consumes the first token of "Nature Communications" and every
    # Nature-family journal collapses into one.
    return all(ct in _CONTAINER_STOPWORDS for ct in cand_tokens[ci:])


def _container_matches(ref_container: str, cand_container: str) -> float | None:
    """Container confidence for the fingerprint gate, or None if it fails."""
    # Science-style bibliographies gloss an acronym in parentheses -- "Commun. ACM
    # (Assoc. Comput. Machin.)" -- which no masthead carries, so the gloss can only
    # depress the score. Drop it before comparing.
    ref_container = _CONTAINER_GLOSS_RE.sub(" ", ref_container).strip() or ref_container
    csim = fuzz.token_sort_ratio(ref_container.lower(), cand_container.lower())
    if csim >= _CONTAINER_MATCH_THRESHOLD:
        return float(csim)
    if _abbrev_container_match(ref_container, cand_container):
        return float(_CONTAINER_MATCH_THRESHOLD)
    # Crossref stores the expanded masthead with its subtitle attached
    # ("JAMA: The Journal of the American Medical Association"); the printed
    # abbreviation only ever covers the head, so retry against that alone.
    head, sep, _ = cand_container.partition(":")
    if sep and head.strip() and _abbrev_container_match(ref_container, head.strip()):
        return float(_CONTAINER_MATCH_THRESHOLD)
    return None


# Letters NFKD leaves whole because their accent is not a separable mark.
_NAME_BASE_LETTERS = str.maketrans(
    {"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "ß": "ss"}
    | {"æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "þ": "th", "Þ": "TH"}
)
# The German transliteration of an umlaut: "Müller" is deposited as "Mueller" as
# often as "Muller".
_UMLAUT_SPELLED_OUT = str.maketrans(
    {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}
)


# Small on purpose: the keys include whole reference-author strings, and one
# reference's string stays hot while its candidates' surnames are compared.
@functools.lru_cache(maxsize=256)
def _folded_name_text(text: str, umlauts_spelled_out: bool) -> tuple[str, tuple[int, ...]]:
    """``text`` accent-folded and casefolded, with each folded character's index
    in ``text`` so a match found in the folded form maps back to the original."""
    out: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        if umlauts_spelled_out:
            char = char.translate(_UMLAUT_SPELLED_OUT)
        piece = "".join(
            c
            for c in unicodedata.normalize("NFKD", char.translate(_NAME_BASE_LETTERS))
            if not unicodedata.combining(c)
        ).casefold()
        out.append(piece)
        offsets.extend([index] * len(piece))
    return "".join(out), tuple(offsets)


@functools.lru_cache(maxsize=256)
def _umlaut_spellings(text: str) -> tuple[bool, ...]:
    """The ``umlauts_spelled_out`` values worth folding ``text`` with: spelling
    out changes nothing in a text without an umlaut."""
    return (False, True) if text != text.translate(_UMLAUT_SPELLED_OUT) else (False,)


def _surname_spans(ref_authors: str, family: str) -> list[tuple[int, int]]:
    """Every ``(start, end)`` in ``ref_authors`` where ``family`` is printed as a
    word, ignoring case and diacritics ("Gonzalez" finds "González", "Mueller"
    finds "Müller" and the reverse). Registry deposits and PDF text layers drop
    or transliterate accents independently of each other."""
    spans: set[tuple[int, int]] = set()
    for spelled_out in _umlaut_spellings(ref_authors):
        text, offsets = _folded_name_text(ref_authors, spelled_out)
        for family_spelled_out in _umlaut_spellings(family):
            needle = _folded_name_text(family, family_spelled_out)[0]
            if not needle or needle not in text:
                continue
            for m in re.finditer(r"\b" + re.escape(needle) + r"\b", text):
                spans.add((offsets[m.start()], offsets[m.end() - 1] + 1))
    return sorted(spans)


def _initial(letter: str) -> str:
    """``letter`` as an initial: upper-cased, accent dropped ("é" and "E" agree)."""
    return (_folded_name_text(letter, False)[0][:1] or letter).upper()


# Where one printed name ends: punctuation, "&", the word for "and" in the
# languages reference lists are printed in, and anything else that cannot sit
# inside a personal name ("(Eds)", "2010", ":"). The conjunctions match
# lower-case only, so an initial ("E.", "Y.") is never taken for Italian "e"
# or Spanish "y".
_NAME_BOUNDARY_RE = re.compile(
    r"(?<![^\W\d_])(?:and|et|und|y|e|og|och|en)(?![^\W\d_]|\.)|[^\w\s.\-‐'’]|[\d_]"
)
_NAME_TOKEN_RE = re.compile(r"[^\W\d_]+\.?")
_DOTTED_INITIALS_RE = re.compile(r"\s+((?:[^\W\d_]\.\s*)+)")
# Characters that join two halves of one surname ("Karkhoff-Schweizer").
_SURNAME_JOINERS = frozenset("-‐'’")
# Lower-case surname particles printed between a given name and the surname
# ("Ludwig van Beethoven" when Crossref files the family as "Beethoven").
_SURNAME_PARTICLES = frozenset(
    {"van", "von", "der", "den", "de", "del", "della", "di", "da", "du", "la", "le"}
    | {"dos", "das", "ten", "ter", "zu", "zum"}
)


def _initials_before_surname(before: str) -> set[str]:
    """Initials of the given names printed directly before a surname, read back to
    the previous name boundary: "Thomas E." in "…, Thomas E. Brownlee" gives
    {T, E}.

    Empty when that text is not a given name: nothing, a separator ("and",
    ","), or a bare Vancouver-style initial without a period right before the
    surname ("Smith J Weber"), which is more likely the previous author's.
    """
    tokens = _NAME_TOKEN_RE.findall(_NAME_BOUNDARY_RE.split(before)[-1])
    while tokens and tokens[-1] in _SURNAME_PARTICLES:
        tokens.pop()
    initials: set[str] = set()
    for position, token in enumerate(tokens):
        letters = token.rstrip(".")
        if len(letters) == 1 and (token.endswith(".") or position < len(tokens) - 1):
            initials.add(_initial(letters))
        elif len(letters) > 1 and letters[0].isupper() and not letters.isupper():
            initials.add(_initial(letters[0]))
        else:
            return set()
    return initials


def _initials_after_surname(
    after: str, *, inverted: bool, look_ahead: bool = True
) -> tuple[set[str], bool]:
    """Initials printed after a surname and its comma ("Weber, E. U."), and
    whether they are bare initials only.

    Spelled given names count too: one before any initials ("Weber, Elke U."),
    or any number when the name is ``inverted`` — nothing printed before the
    surname, as for the first author of a Chicago list ("Lam, Hui Kwan
    Nicholas, John Sproule"). Otherwise a spelled word after the first is the
    next author's surname ("Brownlee, Liam D. Harper"), and nothing is read.
    Nothing is read either when the word after the comma is itself a surname
    followed by its initials ("Al-Muzaini, Beg, K. R.", where Al-Muzaini's were
    not printed): with ``look_ahead`` the next comma-separated segment is read,
    one segment only, to find out. Without a comma only dotted initials count
    ("Emons P.A.A.").
    """
    comma = re.match(r"\s*,", after)
    if comma is None:
        # A comma-less Vancouver name with dotted initials ("Emons P.A.A.").
        dotted = _DOTTED_INITIALS_RE.match(after)
        if dotted is None:
            return set(), False
        return {_initial(c) for c in dotted.group(1) if c.isalpha()}, True
    rest = after[comma.end() :]
    boundary = _NAME_BOUNDARY_RE.search(rest)
    cut = boundary.start() if boundary else len(rest)
    initials: set[str] = set()
    bare = True
    for position, token in enumerate(_NAME_TOKEN_RE.findall(rest[:cut])):
        letters = token.rstrip(".")
        if len(letters) == 1 or (letters.isupper() and len(letters) <= 3):
            initials.update(_initial(letter) for letter in letters)
        elif letters[0].isupper() and (inverted or position == 0):
            initials.add(_initial(letters[0]))
            bare = False
        else:
            return set(), False
    if (
        look_ahead
        and not bare
        and _initials_after_surname(rest[cut:], inverted=True, look_ahead=False)[1]
    ):
        return set(), False
    return initials, bare and bool(initials)


def _ref_initials_for_surname(ref_authors: str, family: str) -> set[str]:
    """Every given-name initial printed alongside ``family`` in the raw ref author
    string. Empty when the reference exposes none.

    Returns the whole run, not just the first: a reference printing "H. N.
    Rehnqvist" is the same person as Crossref's given "N.", and comparing only
    the leading initial rejects the correct record. A spelled given name counts
    with the initials after it ("Eric J. Johnson" gives {E, J}).

    Unions across *every* occurrence of the surname. Co-authors sharing one are
    ordinary ("A. C. Klassen, D. K. Klassen"); reading only the first vetoes the
    record whenever CrossRef happens to name the second. An occurrence inside a
    hyphenated surname ("Krolak-Salmon") is another person's name and is skipped.

    The given name is read from both sides of the surname: before it ("E. U.
    Weber") and, for an inverted name, after the comma ("Weber, E. U."). A
    conjunction is a separator, not a first name, so "Smith, J. and Weber, E.
    U." reads Weber as {E, U}. Both readings are kept because either can be the
    right one: in "Wansink, B. Sobal, J." the separator after "B." is missing,
    and in "Giraldo Peláez, Santiago" the word before the surname is part of it.
    """
    initials: set[str] = set()
    for start, end in _surname_spans(ref_authors, family):
        if ref_authors[start - 1 : start] in _SURNAME_JOINERS or (
            ref_authors[end : end + 1] in _SURNAME_JOINERS
        ):
            continue
        before = _initials_before_surname(ref_authors[:start])
        initials |= before | _initials_after_surname(ref_authors[end:], inverted=not before)[0]
    return initials


# Titles Crossref deposits inside a given name ("Prof Haiyue", "Dr Rui").
_HONORIFICS = frozenset({"prof", "professor", "dr", "mr", "mrs", "ms", "miss", "sir", "dame"})


def _given_initial(given: str) -> str | None:
    """The initial of a deposited given name, past any honorific."""
    words = given.split()
    while len(words) > 1 and words[0].rstrip(".").casefold() in _HONORIFICS:
        words.pop(0)
    letter = next((c for c in " ".join(words) if c.isalpha()), None)
    return _initial(letter) if letter else None


def _initials_conflict(ref_authors: str | None, cand_authors: list) -> bool:
    """True when the reference and candidate share a surname but disagree on that
    author's first initial.

    Surname-only validation accepts a book by *Max* Weber for a reference by
    *E. U.* Weber. Only vetoes when both sides actually expose an initial, so a
    reference that prints bare surnames is unaffected. Candidate authors who
    share a surname are pooled: a reference cut short by "et al." prints one
    Soltis, and the candidate's other Soltis is no evidence against it.
    """
    if not ref_authors or not cand_authors:
        return False
    by_family: dict[str, tuple[str, set[str]]] = {}
    for author in cand_authors:
        family = author.get("family") if isinstance(author, dict) else getattr(author, "family", "")
        given = author.get("given") if isinstance(author, dict) else getattr(author, "given", "")
        if not isinstance(family, str) or len(family) < 2 or not isinstance(given, str):
            continue
        cand_initial = _given_initial(given)
        if cand_initial:
            key = _folded_name_text(family, False)[0]
            by_family.setdefault(key, (family, set()))[1].add(cand_initial)
    for family, cand_initials in by_family.values():
        ref_initials = _ref_initials_for_surname(ref_authors, family)
        if ref_initials and not ref_initials & cand_initials:
            return True
    return False


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u3040-\u30ff]")


def _families_overlap(ref_authors: str, families: list[str]) -> bool:
    """True if any family surname (>= 2 chars, or CJK surname) appears in the
    ref author string, ignoring case and diacritics."""
    for family in families:
        if not family:
            continue
        if _CJK_RE.search(family):
            if family.strip() in ref_authors:
                return True
            continue
        if len(family) >= 2 and _surname_spans(ref_authors, family):
            return True
    return False


def _score_candidate(
    ref_title: str,
    cand_title: str,
    ref_year: int | None,
    cand_year: int | None,
    ref_authors: str | None,
    cand_families: list[str],
) -> float:
    """Shared rapidfuzz scoring for one candidate, source-agnostic.

    token_sort_ratio on lowercased titles; year >2 apart -> x0.5; title >= threshold
    with author surnames present but no overlap -> x0.7. An organization author
    (a ``name`` with no family) carries no surname to compare, so it is no
    evidence against the match.
    """
    pre_score = fuzz.token_sort_ratio(ref_title.lower(), cand_title.lower())
    final_score = float(pre_score)
    if ref_year and ref_year > 0 and cand_year and abs(ref_year - cand_year) > 2:
        final_score *= 0.5
    cand_families = [f for f in cand_families if f]
    if (
        ref_authors
        and pre_score >= _TITLE_MATCH_THRESHOLD
        and cand_families
        and not _families_overlap(ref_authors, cand_families)
    ):
        final_score *= 0.7
    return final_score


@dataclass(frozen=True)
class _TitleCandidate:
    """A title-search candidate reduced to what the title matcher compares,
    whichever service returned it: a Crossref work item or a resolver dict.

    The Crossref search and the resolver (primary and fallback) used to run
    separate copies of the matching loop, and fixes landed in one copy and not
    the others. Both shapes now go through :func:`_best_title_candidate`.
    """

    title: str | None
    year: int | None
    work_type: str | None
    doi: str | None
    authors: tuple[CrossrefAuthor, ...]
    container: str | None
    volume: str | None
    first_page: str | None
    edition: str | None = None

    @classmethod
    def from_crossref(cls, item: CrossrefWorkItem) -> _TitleCandidate:
        return cls(
            title=item.title,
            year=item.year,
            work_type=item.work_type,
            doi=item.doi,
            authors=tuple(item.authors),
            container=item.container_title,
            volume=item.volume,
            first_page=_split_page_range(item.page)[0],
        )

    @classmethod
    def from_resolver(cls, cand: object) -> _TitleCandidate | None:
        """``None`` for a candidate that is not a JSON object. ``authors: null``
        and non-object author entries are treated as no authors."""
        if not isinstance(cand, dict):
            return None
        year = cand.get("year")
        return cls(
            title=plain_text(cand.get("title")),
            year=year if isinstance(year, int) else None,
            work_type=_str_or_none(cand.get("type")),
            doi=_str_or_none(cand.get("doi")),
            authors=tuple(
                CrossrefAuthor(
                    given=_str_or_none(a.get("given")) or "",
                    family=_str_or_none(a.get("family")) or "",
                    literal=_str_or_none(a.get("literal")) or _str_or_none(a.get("name")) or "",
                )
                for a in cand.get("authors") or []
                if isinstance(a, dict)
            ),
            container=plain_text(cand.get("container")),
            volume=_str_or_none(cand.get("volume")),
            first_page=_str_or_none(cand.get("first_page")),
            edition=_str_or_none(cand.get("edition")),
        )


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _doi_agrees(printed_doi: str | None, candidate_doi: str | None) -> bool:
    """A reference that prints a DOI names its work: a candidate is that work only
    if it carries the same DOI. A printed DOI that does not parse is no evidence
    either way — those are the references whose DOI came out of OCR mangled."""
    printed = normalize_doi(printed_doi) if printed_doi else None
    if printed is None:
        return True
    candidate = normalize_doi(candidate_doi) if candidate_doi else None
    return candidate is not None and candidate.casefold() == printed.casefold()


# At most this many words, a title does not identify a work on its own
# ("Introduction", "Emotion regulation", "Capital structure").
_GENERIC_TITLE_WORDS = 3

_SUBTITLE_SPLIT_RE = re.compile(r"\s*:\s+|(?<=[?!])\s+|\s+[-–—]\s+")
_CONTAINMENT_MIN_CHARS = 20
_REPEATED_AUTHOR_RULE_RE = re.compile(r"^\s*(?:\[\d+\]|\d+\.)?\s*[-\u2010-\u2015_]{2,}")
_NON_INFORMATIVE_AUTHORS = frozenset(
    {"anonymous", "anon", "unknown", "editor", "editors", "ed", "eds", "et al", "etal"}
)
_EDITION_WORDS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}
_EDITION_IN_TEXT_RE = re.compile(
    r"\b(?:(?P<num>\d{1,2})\s*(?:st|nd|rd|th)?|(?P<word>"
    + "|".join(_EDITION_WORDS)
    + r"))\s*(?:ed\.?|edn\.?|edition)\b",
    re.IGNORECASE,
)
_BARE_EDITION_RE = re.compile(
    r"^\s*(?:(?P<num>\d{1,2})(?:st|nd|rd|th)?|(?P<word>" + "|".join(_EDITION_WORDS) + r"))\s*$",
    re.IGNORECASE,
)


def _extract_edition_number(text: str | None, *, bare: bool = False) -> int | None:
    """Extract an explicit edition ordinal (e.g. ``2nd ed.`` -> ``2``), or ``None``."""
    if not text or not isinstance(text, str):
        return None
    m = _EDITION_IN_TEXT_RE.search(text)
    if m is None and bare:
        m = _BARE_EDITION_RE.match(text)
    if m is None:
        return None
    if m.group("num"):
        val = int(m.group("num"))
        return val if val > 0 else None
    word = (m.group("word") or "").lower()
    return _EDITION_WORDS.get(word)


def _edition_conflicts(
    ref_edition: str | None,
    ref_title: str | None,
    cand_edition: str | None,
    cand_title: str | None,
) -> bool:
    """True when both sides explicitly specify an edition number and they disagree."""
    ref_ed = _extract_edition_number(ref_edition, bare=True) or _extract_edition_number(ref_title)
    cand_ed = _extract_edition_number(cand_edition, bare=True) or _extract_edition_number(
        cand_title
    )
    return ref_ed is not None and cand_ed is not None and ref_ed != cand_ed


def _main_title(title: str | None) -> str | None:
    if not title:
        return None
    head = _SUBTITLE_SPLIT_RE.split(title.strip(), maxsplit=1)[0].strip()
    return head if head and head != title.strip() else None


_GENERIC_HEAD_WORDS = frozenset(
    {
        "abstract",
        "acknowledgments",
        "acknowledgements",
        "appendix",
        "background",
        "comment",
        "commentary",
        "conclusion",
        "conclusions",
        "correction",
        "discussion",
        "editorial",
        "erratum",
        "foreword",
        "introduction",
        "letter",
        "methods",
        "notes",
        "overview",
        "preface",
        "reply",
        "response",
        "results",
        "review",
        "summary",
    }
)


def _usable_subtitle_head(head: str | None) -> bool:
    """Whether a main title (before its subtitle) is informative enough to
    compare against a subtitle-less title (e.g. "Mindless eating", "Power
    posing"), while rejecting bare one-word section labels ("Introduction")."""
    if not head:
        return False
    folded = _fold(head)
    words = folded.split()
    if not words:
        return False
    if len(words) == 1:
        return len(words[0]) >= 10 and words[0] not in _GENERIC_HEAD_WORDS
    return len(folded.replace(" ", "")) >= 8


def _doi_title_similarity(ref_title: str, cand_title: str) -> float:
    """Title agreement score (0-100) for Strategy-1 DOI verification and
    consolidation corroboration.

    Strips registry notice prefixes ("RETRACTED:"), folds diacritics and
    punctuation, tolerates subtitle omission on informative heads, and
    recognizes verbatim containment of long titles when the parser ran the
    venue into ``ref.title``.
    """
    cleaned_cand = strip_notice_prefix(plain_text(cand_title) or cand_title)
    cleaned_ref = plain_text(ref_title) or ref_title

    def _pair_score(a: str, b: str) -> float:
        fa, fb = _fold(a), _fold(b)
        if not fa or not fb:
            return 0.0
        sq_a, sq_b = fa.replace(" ", ""), fb.replace(" ", "")
        best = max(float(fuzz.token_sort_ratio(fa, fb)), float(fuzz.ratio(sq_a, sq_b)))
        # Umlaut transliteration tolerance ("Müller" vs "Mueller").
        if a != a.translate(_UMLAUT_SPELLED_OUT) or b != b.translate(_UMLAUT_SPELLED_OUT):
            ua = _fold(a.translate(_UMLAUT_SPELLED_OUT))
            ub = _fold(b.translate(_UMLAUT_SPELLED_OUT))
            if ua and ub:
                best = max(
                    best,
                    float(fuzz.token_sort_ratio(ua, ub)),
                    float(fuzz.ratio(ua.replace(" ", ""), ub.replace(" ", ""))),
                )
        return best

    sq_ref = _fold(cleaned_ref).replace(" ", "")
    sq_cand = _fold(cleaned_cand).replace(" ", "")
    if len(sq_cand) >= _CONTAINMENT_MIN_CHARS and sq_cand in sq_ref:
        return 100.0
    if (
        len(sq_ref) >= _CONTAINMENT_MIN_CHARS
        and len(_fold(cleaned_ref).split()) > _GENERIC_TITLE_WORDS
        and sq_ref in sq_cand
    ):
        return 100.0

    best = _pair_score(cleaned_ref, cleaned_cand)
    ref_head = _main_title(cleaned_ref)
    cand_head = _main_title(cleaned_cand)
    if _usable_subtitle_head(ref_head):
        assert ref_head is not None
        best = max(best, _pair_score(ref_head, cleaned_cand))
    if _usable_subtitle_head(cand_head):
        assert cand_head is not None
        best = max(best, _pair_score(cleaned_ref, cand_head))
    return best


def _informative_authors_text(authors: str | None) -> str | None:
    """Return *authors* when it names an actual author (not blank, not a
    repeated-author rule "——", not a placeholder like "Anonymous")."""
    if not authors or not isinstance(authors, str):
        return None
    stripped = authors.strip()
    if not stripped or _REPEATED_AUTHOR_RULE_RE.match(stripped):
        return None
    folded = _fold(stripped)
    if not folded or folded in _NON_INFORMATIVE_AUTHORS:
        return None
    if _CJK_RE.search(stripped):
        return stripped
    words = [w for w in folded.split() if len(w) >= 2 and w.isalpha()]
    return stripped if words else None


def _first_author_agrees(
    ref_authors: str,
    cand_authors: tuple[CrossrefAuthor, ...] | list[CrossrefAuthor],
    *,
    title_sim: float | None = None,
) -> bool | None:
    """Whether the candidate's first author is compatible with *ref_authors*.

    Returns ``None`` when the candidate exposes no comparable personal first
    author (empty list or organization-only lead author that is not matched),
    ``True`` on agreement, and ``False`` on conflict.
    """
    if not cand_authors:
        return None
    lead = cand_authors[0]
    family = (lead.family or "").strip()
    if not family or (not _CJK_RE.search(family) and len(family) < 2):
        # Organization / consortium author: positive overlap confirms, absence
        # is non-comparable (references often abbreviate or omit org names).
        literal = (lead.literal or "").strip()
        if literal and _families_overlap(ref_authors, [literal]):
            return True
        return None
    if _initials_conflict(ref_authors, [lead]):
        return False
    if _families_overlap(ref_authors, [family]):
        return True
    # Compound surname parts ("Giraldo Peláez", "van der Berg").
    parts = [
        p
        for p in re.split(r"[\s\-‐'’]+", family)
        if len(p) >= 3 and _fold(p) not in _SURNAME_PARTICLES
    ]
    if parts and _families_overlap(ref_authors, parts):
        return True
    # Swapped given/family deposit ("Isabelle" / "Carrard") when title strongly matches.
    given = (lead.given or "").strip()
    if (
        title_sim is not None
        and title_sim >= 90.0
        and len(given) >= 3
        and _families_overlap(ref_authors, [given])
    ):
        return True
    # Single-character OCR typo on >=4-letter surnames when title agrees well.
    folded_family = _fold(family).replace(" ", "")
    if title_sim is not None and title_sim >= 85.0 and len(folded_family) >= 4:
        printed_words = [w for w in _fold(ref_authors).split() if len(w) >= 3 and w.isalpha()]
        if any(fuzz.ratio(w, folded_family) >= 80 for w in printed_words):
            return True
    return False


def _verify_doi_candidate(
    ref: PaperReference,
    cand: _TitleCandidate | None,
    *,
    self_doi_probe: bool = False,
) -> DoiVerificationResult:
    """Single shared Strategy-1 direct DOI verifier for BOTH Crossref and Resolver.

    - Preserves the special self-DOI probe (``self_doi_probe=True``), which
      intentionally carries an empty title and no authors.
    - For normal references, enforces normalized DOI equality, related-work /
      work-type / edition / printed-field safeguards, title and first-author
      agreement, and year tolerance (``<= 1``).
    - Handles missing title/author evidence explicitly as ``"unverified"``
      instead of silently granting ``score=100.0``, while preserving the
      reference's original printed DOI.
    """
    if cand is None:
        return DoiVerificationResult(status="vetoed", score=None, reason="invalid_candidate")

    printed_doi = normalize_doi(ref.doi) if ref.doi else None
    cand_doi = normalize_doi(cand.doi) if cand.doi else None
    if printed_doi is not None and (
        cand_doi is None or cand_doi.casefold() != printed_doi.casefold()
    ):
        return DoiVerificationResult(status="vetoed", score=None, reason="doi_mismatch")

    year_diff = (ref.year - cand.year) if (ref.year and ref.year > 0 and cand.year) else None

    if self_doi_probe:
        if year_diff is not None and abs(year_diff) > 1:
            return DoiVerificationResult(
                status="vetoed", score=None, reason="year_mismatch", year_diff=year_diff
            )
        return DoiVerificationResult(
            status="verified", score=100.0, reason="self_doi_probe", year_diff=year_diff
        )

    if cand.work_type in _VETOED_WORK_TYPES:
        return DoiVerificationResult(
            status="vetoed", score=None, reason="vetoed_work_type", year_diff=year_diff
        )

    ref_title = (ref.title or "").strip()
    cand_title = (cand.title or "").strip()
    if ref_title and cand_title and _about_the_work(ref_title, cand_title):
        return DoiVerificationResult(
            status="vetoed", score=None, reason="about_the_work", year_diff=year_diff
        )
    if _edition_conflicts(ref.edition, ref_title, cand.edition, cand_title):
        return DoiVerificationResult(
            status="vetoed", score=None, reason="edition_conflict", year_diff=year_diff
        )
    if ref_title and _printed_fields_conflict(
        ref_title, cand, container=ref.container, volume=ref.volume, first_page=ref.first_page
    ):
        return DoiVerificationResult(
            status="vetoed", score=None, reason="printed_fields_conflict", year_diff=year_diff
        )
    if (
        not ref_title
        and not _fingerprint_field_match(ref.volume, cand.volume)
        and not _fingerprint_field_match(ref.first_page, cand.first_page)
    ):
        return DoiVerificationResult(
            status="vetoed", score=None, reason="printed_fields_conflict", year_diff=year_diff
        )

    title_sim = _doi_title_similarity(ref_title, cand_title) if (ref_title and cand_title) else None
    author_text = _informative_authors_text(ref.authors)
    author_ok = (
        _first_author_agrees(author_text, cand.authors, title_sim=title_sim)
        if author_text
        else None
    )

    title_disagrees = title_sim is not None and title_sim < _TITLE_MATCH_THRESHOLD
    author_disagrees = author_ok is False
    if title_disagrees and author_disagrees:
        return DoiVerificationResult(
            status="vetoed",
            score=None,
            reason="title_and_author_mismatch",
            title_score=title_sim,
            first_author_match=False,
            year_diff=year_diff,
        )
    if title_disagrees:
        return DoiVerificationResult(
            status="vetoed",
            score=None,
            reason="title_mismatch",
            title_score=title_sim,
            first_author_match=author_ok,
            year_diff=year_diff,
        )
    if author_disagrees:
        return DoiVerificationResult(
            status="vetoed",
            score=None,
            reason="first_author_mismatch",
            title_score=title_sim,
            first_author_match=False,
            year_diff=year_diff,
        )

    if year_diff is not None and abs(year_diff) > 1:
        return DoiVerificationResult(
            status="vetoed",
            score=None,
            reason="year_mismatch",
            title_score=title_sim,
            first_author_match=author_ok,
            year_diff=year_diff,
        )

    title_agrees = title_sim is not None and title_sim >= _TITLE_MATCH_THRESHOLD
    distinctive_title = bool(ref_title) and len(_fold(ref_title).split()) > _GENERIC_TITLE_WORDS
    locator_pins = bool(
        ref.volume
        and cand.volume
        and ref.first_page
        and cand.first_page
        and _fingerprint_field_match(ref.volume, cand.volume)
        and _fingerprint_field_match(ref.first_page, cand.first_page)
    )
    fingerprint_verified = bool(
        author_ok is True
        and ref.volume
        and cand.volume
        and _fingerprint_field_match(ref.volume, cand.volume)
        and _fingerprint_field_match(ref.first_page, cand.first_page)
        and (
            (
                ref.container
                and cand.container
                and _container_matches(ref.container, cand.container) is not None
            )
            or (ref.first_page and cand.first_page)
        )
    )

    if (
        (title_agrees and author_ok is True)
        or (title_agrees and author_ok is None and (distinctive_title or locator_pins))
        or fingerprint_verified
    ):
        return DoiVerificationResult(
            status="verified",
            score=100.0,
            reason="doi_verified",
            title_score=title_sim,
            first_author_match=author_ok,
            year_diff=year_diff,
        )

    return DoiVerificationResult(
        status="unverified",
        score=None,
        reason="insufficient_evidence",
        title_score=title_sim,
        first_author_match=author_ok,
        year_diff=year_diff,
    )


def _printed_fields_conflict(
    title: str,
    cand: _TitleCandidate,
    *,
    container: str | None,
    volume: str | None,
    first_page: str | None,
) -> bool:
    """True when the printed volume, first page or container rule the candidate out.

    A value missing on either side is no evidence. A volume *and* a first page
    that both disagree name a different article whatever the title says. A
    generic title needs more: any printed volume must agree too, and so must
    any printed container, unless the volume and first page are both printed
    and agree, which pins the article even when the container is an
    abbreviation :func:`_container_matches` cannot expand ("PNAS", "Br Med J").
    One disagreeing field alone does not veto a distinctive title, because
    parsers misread a volume ("19:262") or a page (an article number) often
    enough to cost correct matches.
    """
    volume_differs = not _fingerprint_field_match(volume, cand.volume)
    page_differs = not _fingerprint_field_match(first_page, cand.first_page)
    if volume_differs and page_differs:
        return True
    if len(title.split()) > _GENERIC_TITLE_WORDS:
        return False
    if volume_differs:
        return True
    if volume and cand.volume and first_page and cand.first_page and not page_differs:
        return False
    return bool(
        container and cand.container and _container_matches(container, cand.container) is None
    )


def _best_title_candidate(
    title: str,
    candidates: list[_TitleCandidate | None],
    ref_year: int | None = None,
    ref_authors: str | None = None,
    *,
    doi: str | None = None,
    container: str | None = None,
    volume: str | None = None,
    first_page: str | None = None,
    edition: str | None = None,
    excluded_dois: set[str] | None = None,
    conflicting_out: list[tuple[_TitleCandidate, float]] | None = None,
) -> tuple[int, float] | None:
    """Index and final score of the best candidate at or above the title threshold.

    Selects the candidate with the highest *final* (post-penalty) score so
    that a strong-but-penalized candidate can't displace a weaker but
    unpenalized one below the threshold gate. Vetoes, before scoring: works
    *about* the cited work, a DOI other than the printed one, previously
    rejected DOIs, conflicting editions, printed bibliographic fields that
    rule the candidate out, and a same-surname author with another initial.
    Candidates that clear every check except ``_doi_agrees`` are appended to
    *conflicting_out* as diagnostics without authorizing replacement.
    """
    best_index = None
    best_score = 0.0
    ref_title_lower = title.lower()
    for index, cand in enumerate(candidates):
        if cand is None or not cand.title:
            continue
        if cand.work_type in _VETOED_WORK_TYPES:
            continue
        if excluded_dois and (cand_key := _doi_key(cand.doi)) and cand_key in excluded_dois:
            continue
        # Penalties in _score_candidate only scale downward (<= 1.0), so any
        # candidate whose raw title similarity cannot beat the threshold can be
        # rejected before expensive regex vetoes. (When capturing conflicting
        # diagnostics we still evaluate candidates above threshold even if a
        # higher-scoring non-conflicting match hasn't been chosen yet.)
        pre_score = float(fuzz.token_sort_ratio(ref_title_lower, cand.title.lower()))
        if pre_score < _TITLE_MATCH_THRESHOLD:
            continue
        if conflicting_out is None and pre_score <= best_score:
            continue
        if _about_the_work(title, cand.title):
            continue
        if _edition_conflicts(edition, title, cand.edition, cand.title):
            continue
        if _printed_fields_conflict(
            title, cand, container=container, volume=volume, first_page=first_page
        ):
            continue
        if _initials_conflict(ref_authors, list(cand.authors)):
            continue
        score = pre_score
        if ref_year and ref_year > 0 and cand.year and abs(ref_year - cand.year) > 2:
            score *= 0.5
        cand_families = [name for a in cand.authors if (name := a.family or a.literal)]
        if ref_authors and cand_families and not _families_overlap(ref_authors, cand_families):
            score *= 0.7
        if not _doi_agrees(doi, cand.doi):
            if conflicting_out is not None and score >= _TITLE_MATCH_THRESHOLD:
                conflicting_out.append((cand, score))
            continue
        if score > best_score:
            best_score = score
            best_index = index
    if best_score >= _TITLE_MATCH_THRESHOLD and best_index is not None:
        return best_index, best_score
    return None


def _find_best_match(
    title: str,
    items: list[dict],
    ref_year: int | None = None,
    ref_authors: str | None = None,
    *,
    doi: str | None = None,
    container: str | None = None,
    volume: str | None = None,
    first_page: str | None = None,
    ref_edition: str | None = None,
    excluded_dois: set[str] | None = None,
    conflicting_out: list[tuple[_TitleCandidate, float]] | None = None,
) -> tuple[CrossrefWorkItem, float] | None:
    """Find the best-matching Crossref search item (see :func:`_best_title_candidate`).

    Returns:
        (CrossrefWorkItem, final_score) tuple or None if no match above threshold.
    """
    parsed = _parse_search_items(items)
    best = _best_title_candidate(
        title,
        [_TitleCandidate.from_crossref(item) for item in parsed],
        ref_year,
        ref_authors,
        doi=doi,
        container=container,
        volume=volume,
        first_page=first_page,
        edition=ref_edition,
        excluded_dois=excluded_dois,
        conflicting_out=conflicting_out,
    )
    if best is None:
        return None
    index, score = best
    return parsed[index], score


def _build_match(cr_item: CrossrefWorkItem, score: float) -> ExternalMatch:
    """Build an ExternalMatch from a parsed CrossrefWorkItem."""
    bib_type = migrate_bib_type(cr_item.work_type) if cr_item.work_type else None

    authors = None
    if cr_item.authors:
        author_list = [
            BibAuthor(
                given=a.given,
                family=a.family or a.literal,
                orcid=canonicalize_orcid(a.orcid),
                affiliation=[
                    MatchOrganization(name=org.name, ror=org.ror) for org in a.affiliations
                ]
                or None,
            )
            for a in cr_item.authors
            if a.family or a.literal
        ]
        authors = author_list if author_list else None

    editors = None
    if cr_item.editors:
        editor_list = [
            BibAuthor(given=e.given, family=e.family or e.literal)
            for e in cr_item.editors
            if e.family or e.literal
        ]
        editors = editor_list if editor_list else None

    first_page, last_page = _split_page_range(cr_item.page)

    return ExternalMatch(
        id=cr_item.doi,
        score=score,
        title=cr_item.title,
        authors=authors,
        year=cr_item.year,
        container=cr_item.container_title,
        volume=cr_item.volume,
        issue=cr_item.issue,
        first_page=first_page,
        last_page=last_page,
        publisher=cr_item.publisher,
        editors=editors,
        doi=cr_item.doi,
        bib_type=bib_type,
        url=cr_item.url,
        date=cr_item.date,
        license_url=cr_item.license_url,
        funders=[
            MatchFunder(name=f.name, funder_doi=f.funder_doi, ror=f.ror, award_ids=f.award_ids)
            for f in cr_item.funders
        ]
        or None,
    )


def _build_match_from_candidate(cand: dict, score: float) -> ExternalMatch:
    """Build an ExternalMatch from a bibr-resolver Candidate dict.

    Mirrors _build_match (the CrossRef mapper). The resolver's `type` is
    Crossref-aligned, so it goes through the same migrate_bib_type. first_page/
    last_page arrive already split. edition/version are not supplied by the
    resolver (left None).
    """
    work_type = cand.get("type")
    bib_type = migrate_bib_type(work_type) if work_type else None

    def people(key: str) -> list[BibAuthor] | None:
        # ``"authors": null`` and non-object entries are no people, not a crash.
        listed = [
            BibAuthor(given=p.get("given") or "", family=p["family"])
            for p in cand.get(key) or []
            if isinstance(p, dict) and p.get("family")
        ]
        return listed or None

    return ExternalMatch(
        id=cand.get("doi") or cand.get("id"),
        score=score,
        title=plain_text(cand.get("title")),
        authors=people("authors"),
        year=cand.get("year"),
        container=plain_text(cand.get("container")),
        volume=cand.get("volume"),
        issue=cand.get("issue"),
        first_page=cand.get("first_page"),
        last_page=cand.get("last_page"),
        publisher=cand.get("publisher"),
        editors=people("editors"),
        doi=cand.get("doi"),
        bib_type=bib_type,
        url=cand.get("url"),
        date=cand.get("date"),
    )


def _best_resolver_match(
    title: str,
    candidates: list[dict],
    ref_year: int | None = None,
    ref_authors: str | None = None,
    *,
    doi: str | None = None,
    container: str | None = None,
    volume: str | None = None,
    first_page: str | None = None,
    ref_edition: str | None = None,
    excluded_dois: set[str] | None = None,
    conflicting_out: list[tuple[_TitleCandidate, float]] | None = None,
) -> tuple[dict, float] | None:
    """Pick the best resolver candidate (see :func:`_best_title_candidate`)."""
    best = _best_title_candidate(
        title,
        [_TitleCandidate.from_resolver(cand) for cand in candidates],
        ref_year,
        ref_authors,
        doi=doi,
        container=container,
        volume=volume,
        first_page=first_page,
        edition=ref_edition,
        excluded_dois=excluded_dois,
        conflicting_out=conflicting_out,
    )
    if best is None:
        return None
    index, score = best
    return candidates[index], score


def _resolver_query_eligible(ref) -> bool:
    """True when _try_resolver has a branch it can actually take for this ref —
    a DOI lookup or a title search. False means no resolver query was issued, so a
    None outcome is 'not asked', not 'asked and missed'."""
    return bool(ref.doi) or (bool(ref.title) and len(ref.title) >= 10)


def _resolver_search_eligible(ref) -> bool:
    """True for refs the resolver resolves by *title search*: no DOI (DOI refs use the
    lookup_doi fast path) and a title long enough to query — matching the title branch of
    _try_resolver."""
    return not ref.doi and bool(ref.title) and len(ref.title) >= 10


def _resolver_fallback_eligible(ref: PaperReference, stats: ResolutionStats | None = None) -> bool:
    """A second-pass search only considers still-unmatched, title-bearing refs
    that did not receive an explicit Crossref DOI 404."""
    if stats is not None and id(ref) in stats.doi_404_refs:
        return False
    return not ref.match and bool(ref.title) and len(ref.title) >= 10


async def _enrich_resolver_fallback(
    references: list[PaperReference],
    resolver_client,
    stats: ResolutionStats,
    *,
    settings: GlobalSettings,
) -> None:
    """Resolve primary misses through separately configured resolver sources.

    Each reference's search is applied as soon as it answers, so the
    whole-paper deadline cancels only the searches still outstanding. A single
    batched call returned nothing until its slowest query had, and a timeout
    threw away every search that had already come back.
    """
    sources = settings.resolver.effective_fallback_sources
    eligible = [ref for ref in references if _resolver_fallback_eligible(ref, stats)]
    if not sources or not eligible:
        return

    stats.fallback_attempts += len(eligible)
    semaphore = asyncio.Semaphore(settings.resolver.fallback_search_concurrency)
    answered = 0

    async def resolve(ref: PaperReference) -> None:
        nonlocal answered
        try:
            async with semaphore:
                candidates = await resolver_client.search(
                    ref.title,
                    ref.year,
                    settings.resolver.limit,
                    sources=sources,
                    raise_on_error=True,
                )
            if not isinstance(candidates, list):
                candidates = []
            conflicts: list[tuple[_TitleCandidate, float]] = []
            best = _best_resolver_match(
                ref.title,
                candidates,
                ref_year=ref.year,
                ref_authors=ref.authors,
                ref_edition=ref.edition,
                excluded_dois=stats.rejected_dois.get(id(ref)),
                conflicting_out=conflicts,
                **_printed_fields(ref),
            )
            for cand_conflict, conflict_score in conflicts:
                _record_conflicting_candidate(stats, ref, cand_conflict, conflict_score)
        except Exception as e:  # noqa: BLE001 — one bad answer costs only its own reference
            answered += 1
            stats.fallback_errors += 1
            logger.debug("Resolver fallback failed for bib_id=%s: %s", ref.bib_id, e)
            _record_fallback_warning(
                stats,
                WarningCode.RESOLVER_FALLBACK_FAILED,
                f"bib_id={ref.bib_id} resolver fallback failed: {_export_diagnostic(e)}",
            )
            return
        answered += 1
        if best is None:
            stats.fallback_misses += 1
            return
        candidate, score = best
        if ref.match:
            return
        ref.match[_resolver_match_source(candidate)] = _build_match_from_candidate(candidate, score)
        _record_lookup_outcome(stats, ref, "search_hit")
        stats.fallback_matches += 1

    try:
        async with asyncio.timeout(settings.resolver.fallback_timeout):
            await asyncio.gather(*(resolve(ref) for ref in eligible))
    except TimeoutError:
        stats.fallback_timeouts += 1
        detail = (
            f"resolver fallback timed out after {settings.resolver.fallback_timeout:g}s "
            f"with {len(eligible) - answered} of {len(eligible)} refs unanswered"
        )
        logger.warning(detail)
        _record_fallback_warning(stats, WarningCode.RESOLVER_FALLBACK_TIMEOUT, detail)


# A raw-string candidate's title must be this close to some span of the
# reference string (partial ratio, 0-100). Stricter than the parsed-title gate:
# nothing has isolated the title, so a looser bar lets a short candidate title
# match words that merely occur in a longer one.
_RAW_TITLE_THRESHOLD = 90

# Two accepted candidates closer than this are two works the string names
# equally well (a merged entry, or a reprint), so neither is taken.
_RAW_AMBIGUITY_MARGIN = 3.0

# A printed entry number ("12.", "[12]") or a trailing link is no part of the
# work's description and would only add query terms.
_RAW_ENTRY_NUMBER_RE = re.compile(r"^\s*(?:\[\d+\]|\d+\.)\s*")
_RAW_URL_RE = re.compile(r"(?:https?://|doi:|www\.)\S+", re.IGNORECASE)
_RAW_YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")


def _fold(text: str) -> str:
    """Lowercase, accents dropped, every non-alphanumeric run one space."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(re.split(r"[^0-9a-z]+", plain.lower())).strip()


def _raw_query(raw: str) -> str:
    return _RAW_URL_RE.sub(" ", _RAW_ENTRY_NUMBER_RE.sub("", raw)).strip()[:2048]


def _token_printed(folded_raw: str, value: str | None) -> bool:
    folded = _fold(value or "")
    return bool(folded) and f" {folded} " in f" {folded_raw} "


def _raw_candidate_score(
    raw: str,
    cand: _TitleCandidate | None,
    *,
    ref: PaperReference | None = None,
    excluded_dois: set[str] | None = None,
    conflicting_out: list[tuple[_TitleCandidate, float]] | None = None,
) -> float | None:
    """How well *cand* is printed in the reference string *raw*, or ``None``.

    Validation in the style of Crossref's search-based matching: the string was
    never split into fields, so each of the candidate's fields is looked for in
    it. The title must be printed (up to OCR noise), the year within one of a
    printed year, and the work pinned by its first author's surname or by its
    volume and first page. A generic title ("Introduction") identifies nothing
    on its own and is never accepted this way. Applies the same final
    acceptance policy (rejected DOIs, ``_doi_agrees``, related-work, edition,
    printed-field and initial vetoes) so rejected matches cannot re-enter.
    """
    if cand is None or not cand.title or cand.work_type in _VETOED_WORK_TYPES:
        return None
    if excluded_dois and (cand_key := _doi_key(cand.doi)) and cand_key in excluded_dois:
        return None
    ref_title_for_about = ref.title if (ref is not None and ref.title) else raw
    if _about_the_work(ref_title_for_about, cand.title):
        return None
    if ref is not None:
        if _edition_conflicts(ref.edition, ref.title, cand.edition, cand.title):
            return None
        if _printed_fields_conflict(
            ref.title or cand.title,
            cand,
            container=ref.container,
            volume=ref.volume,
            first_page=ref.first_page,
        ):
            return None
        if _initials_conflict(ref.authors, list(cand.authors)):
            return None
    title = _fold(plain_text(cand.title) or "")
    if len(title.split()) <= _GENERIC_TITLE_WORDS:
        return None
    folded_raw = _fold(raw)
    score = float(fuzz.partial_ratio(title, folded_raw))
    if score < _RAW_TITLE_THRESHOLD:
        return None
    years = {int(y) for y in _RAW_YEAR_RE.findall(raw)}
    if cand.year and years and not any(abs(cand.year - y) <= 1 for y in years):
        return None
    first_family = (cand.authors[0].family or cand.authors[0].literal) if cand.authors else None
    pinned = _token_printed(folded_raw, first_family) or (
        _token_printed(folded_raw, cand.volume) and _token_printed(folded_raw, cand.first_page)
    )
    if not pinned:
        return None
    if ref is not None and not _doi_agrees(ref.doi, cand.doi):
        if conflicting_out is not None:
            conflicting_out.append((cand, score))
        return None
    return score


def _best_raw_candidate(
    raw: str,
    candidates: list[dict],
    *,
    ref: PaperReference | None = None,
    excluded_dois: set[str] | None = None,
    conflicting_out: list[tuple[_TitleCandidate, float]] | None = None,
) -> tuple[dict, float] | None | Literal["ambiguous"]:
    """The one candidate *raw* prints, ``None`` for none, or ``"ambiguous"``
    when two different works are printed about equally well."""
    scored = []
    for cand in candidates:
        score = _raw_candidate_score(
            raw,
            _TitleCandidate.from_resolver(cand),
            ref=ref,
            excluded_dois=excluded_dois,
            conflicting_out=conflicting_out,
        )
        if score is not None:
            scored.append((score, cand))
    if not scored:
        return None
    scored.sort(key=lambda pair: -pair[0])
    best_score, best = scored[0]
    for score, other in scored[1:]:
        if best_score - score >= _RAW_AMBIGUITY_MARGIN:
            break
        same = best.get("doi") and _doi_agrees(best.get("doi"), other.get("doi"))
        if not same:
            return "ambiguous"
    return best, best_score


def _raw_search_eligible(
    ref: PaperReference, raw: str | None, stats: ResolutionStats | None = None
) -> bool:
    if stats is not None and id(ref) in stats.doi_404_refs:
        return False
    return not ref.match and raw is not None and len(raw.split()) >= 5


async def _enrich_raw_strings(
    references: list[PaperReference],
    resolver_client,
    stats: ResolutionStats,
    raw_strings: dict[int, str],
    *,
    settings: GlobalSettings,
) -> None:
    """Search the resolver with each unmatched reference's whole printed string.

    The title passes depend on the parser having found the title; a reference
    whose title was missed, cut short or merged with the container never gets
    a usable query. Its printed string still names the work, so it is the query
    here, and the candidates are checked against that string rather than
    against parsed fields (:func:`_raw_candidate_score`). Shares the fallback
    pass's concurrency and deadline.

    A work another reference of the paper already holds is not given out again:
    when the parser splits one reference into two rows, or prints two
    references in one block, the string search finds the sibling's work for the
    fragment, which is a duplicate at best and the wrong work at worst.
    """
    eligible = [
        ref for ref in references if _raw_search_eligible(ref, raw_strings.get(ref.bib_id), stats)
    ]
    if not eligible:
        return
    stats.raw_attempts += len(eligible)
    semaphore = asyncio.Semaphore(settings.resolver.fallback_search_concurrency)
    found: dict[int, tuple[dict, float]] = {}

    async def resolve(ref: PaperReference) -> None:
        raw = raw_strings[ref.bib_id]
        try:
            async with semaphore:
                candidates = await resolver_client.search(
                    _raw_query(raw),
                    ref.year,
                    settings.resolver.limit,
                    sources=settings.resolver.sources,
                    raise_on_error=True,
                )
        except Exception as exc:  # noqa: BLE001 — isolate per-ref failure so other hits survive
            logger.debug("Resolver raw-string search failed for bib_id=%s: %s", ref.bib_id, exc)
            _record_terminal_failure(stats, ref, "resolver raw-string search", exc)
            _record_lookup_failure_outcome(stats, ref, exc)
            return
        if not isinstance(candidates, list):
            candidates = []
        conflicts: list[tuple[_TitleCandidate, float]] = []
        best = _best_raw_candidate(
            raw,
            candidates,
            ref=ref,
            excluded_dois=stats.rejected_dois.get(id(ref)),
            conflicting_out=conflicts,
        )
        for cand_conflict, conflict_score in conflicts:
            _record_conflicting_candidate(stats, ref, cand_conflict, conflict_score)
        if best == "ambiguous":
            stats.raw_ambiguous += 1
            return
        if best is not None:
            found[id(ref)] = best

    try:
        async with asyncio.timeout(settings.resolver.fallback_timeout):
            await asyncio.gather(*(resolve(ref) for ref in eligible))
    except TimeoutError:
        detail = (
            f"resolver raw-string search timed out after {settings.resolver.fallback_timeout:g}s"
        )
        logger.warning(detail)
        _record_fallback_warning(stats, WarningCode.RESOLVER_FALLBACK_TIMEOUT, detail)

    # Matches are handed out in reference order, after every search has
    # answered, so the first of two rows that find one work keeps it.
    held = {
        doi for ref in references for match in ref.match.values() if (doi := _doi_key(match.doi))
    }
    for ref in eligible:
        if id(ref) not in found or ref.match:
            continue
        candidate, score = found[id(ref)]
        doi = _doi_key(candidate.get("doi"))
        if doi is not None and doi in held:
            stats.raw_duplicates += 1
            continue
        if doi is not None:
            held.add(doi)
        ref.match[_resolver_match_source(candidate)] = _build_match_from_candidate(candidate, score)
        _record_lookup_outcome(stats, ref, "raw_hit")
        stats.raw_matches += 1


def _doi_key(doi: str | None) -> str | None:
    normalized = normalize_doi(doi) if doi else None
    return normalized.lower() if normalized else None


async def _prefetch_resolver_searches(
    references: list[PaperReference],
    resolver_client,
    *,
    settings: GlobalSettings | None = None,
    raise_on_error: bool = False,
) -> dict[int, list[dict] | Exception]:
    """Resolve every title-searchable reference concurrently, up front.

    Returns a map ``id(ref) -> candidate list``. Refs absent from the map (DOI-bearing or
    too-short titles) are handled on their own paths in _try_resolver. Per-query failures
    degrade to ``[]`` inside ResolverClient.search_many, so a slow or down resolver simply
    yields no candidates and the caller falls through to CrossRef.

    With ``raise_on_error=True`` (authoritative resolver) a per-query error is preserved as
    an ``Exception`` in that ref's slot rather than degrading to ``[]``, so _try_resolver can
    tell a genuine miss (empty list) apart from a transient error (which still falls through
    to CrossRef)."""
    eligible = [r for r in references if _resolver_search_eligible(r)]
    if not eligible:
        return {}
    effective = settings if settings is not None else snapshot_settings()
    results = await resolver_client.search_many(
        [{"title": r.title, "year": r.year, "limit": effective.resolver.limit} for r in eligible],
        concurrency=effective.resolver.search_concurrency,
        sources=effective.resolver.sources,
        raise_on_error=raise_on_error,
    )
    return {id(ref): cands for ref, cands in zip(eligible, results, strict=True)}


async def _try_resolver(
    ref,
    resolver_client,
    stats: ResolutionStats | None = None,
    prefetch: dict[int, list[dict] | Exception] | None = None,
    *,
    settings: GlobalSettings | None = None,
    raise_on_error: bool = False,
    self_doi_probe: bool = False,
) -> tuple[MatchSource, ExternalMatch] | None:
    """Try to resolve a reference via the bibr-resolver service.

    Returns ``(MatchSource, ExternalMatch)`` — the MatchSource reflects the
    candidate's true ``source`` (OpenAlex or Crossref), the ExternalMatch scores
    100 for a verified DOI hit and the fuzzy ratio for a search hit — or None to
    fall through to CrossRef.

    Title-search candidates come from ``prefetch`` (the batch resolved up front in
    enrich_references) when present for *ref*; when ``prefetch`` is ``None`` OR
    *ref* was excluded from prefetch (e.g. a DOI-bearing reference falling back
    to title search after Strategy-1 veto / year mismatch), an on-demand
    ``/search`` query is issued.

    With ``raise_on_error=True`` a transient resolver error propagates (a prefetch slot
    holding an ``Exception`` is re-raised, live calls pass the flag through) so the caller
    can distinguish it from a clean miss and still fall through to CrossRef on error."""
    if stats is not None:
        stats.resolver_attempts += 1
    effective = settings if settings is not None else snapshot_settings()

    if ref.doi:
        cand = await resolver_client.lookup_doi(ref.doi, raise_on_error=raise_on_error)
        if cand is None:
            return None
        parsed_cand = _TitleCandidate.from_resolver(cand)
        verdict = _verify_doi_candidate(ref, parsed_cand, self_doi_probe=self_doi_probe)
        if verdict.status == "verified" and verdict.score is not None:
            if stats is not None:
                stats.resolver_matches += 1
            _record_lookup_outcome(stats, ref, "doi_hit")
            return _resolver_match_source(cand), _build_match_from_candidate(cand, verdict.score)
        if verdict.status == "unverified":
            if stats is not None:
                stats.doi_unverified += 1
            _record_rejected_doi(
                stats, ref, (parsed_cand.doi if parsed_cand is not None else None) or ref.doi
            )
            _record_lookup_outcome(
                stats,
                ref,
                "doi_unverified",
                reason=verdict.reason,
                record_doi=parsed_cand.doi if parsed_cand is not None else None,
                record_title=parsed_cand.title if parsed_cand is not None else None,
                record_year=parsed_cand.year if parsed_cand is not None else None,
                record_bib_type=(
                    migrate_bib_type(parsed_cand.work_type)
                    if parsed_cand is not None and parsed_cand.work_type
                    else None
                ),
            )
            logger.debug(
                "Resolver DOI %s unverified (%s) for bib_id=%s — preserving printed DOI",
                ref.doi,
                verdict.reason,
                ref.bib_id,
            )
            return None
        # Strategy-1 vetoed on resolver DOI lookup.
        if stats is not None:
            stats.doi_vetoes += 1
        _record_lookup_outcome(
            stats,
            ref,
            "doi_rejected",
            reason=verdict.reason,
            record_doi=parsed_cand.doi if parsed_cand is not None else None,
            record_title=parsed_cand.title if parsed_cand is not None else None,
            record_year=parsed_cand.year if parsed_cand is not None else None,
            record_bib_type=(
                migrate_bib_type(parsed_cand.work_type)
                if parsed_cand is not None and parsed_cand.work_type
                else None
            ),
            record_authors=(
                [name for a in parsed_cand.authors[:3] if (name := a.family or a.literal)] or None
                if parsed_cand is not None
                else None
            ),
        )
        if verdict.reason == "year_mismatch":
            logger.warning(
                "Resolver DOI %s year mismatch: ref=%s, resolver=%s — discarding Strategy-1 match",
                ref.doi,
                ref.year,
                cand.get("year") if isinstance(cand, dict) else None,
            )
        else:
            logger.warning(
                "Resolver DOI %s failed Strategy-1 verification (%s) — discarding match",
                ref.doi,
                verdict.reason,
            )
        if self_doi_probe:
            return None
        recoverable_online_first = (
            verdict.reason == "year_mismatch"
            and verdict.year_diff is not None
            and abs(verdict.year_diff) <= 2
        )
        if not recoverable_online_first:
            _record_rejected_doi(
                stats, ref, (parsed_cand.doi if parsed_cand is not None else None) or ref.doi
            )
        # Fall through to an on-demand title search below!

    if self_doi_probe:
        return None

    excluded_dois = stats.rejected_dois.get(id(ref)) if stats is not None else None

    if ref.title and len(ref.title) >= 10:
        if prefetch is not None and id(ref) in prefetch:
            candidates = prefetch[id(ref)]
            if isinstance(candidates, Exception):
                # Authoritative prefetch preserved a per-query error in this slot —
                # re-raise so _resolve_reference treats it as an error (→ CrossRef), not a miss.
                raise candidates
        else:
            candidates = await resolver_client.search(
                ref.title,
                ref.year,
                effective.resolver.limit,
                sources=effective.resolver.sources,
                raise_on_error=raise_on_error,
            )
        if not isinstance(candidates, list):
            candidates = []
        conflicts: list[tuple[_TitleCandidate, float]] = []
        best = _best_resolver_match(
            ref.title,
            candidates,
            ref_year=ref.year,
            ref_authors=ref.authors,
            ref_edition=ref.edition,
            excluded_dois=excluded_dois,
            conflicting_out=conflicts,
            **_printed_fields(ref),
        )
        for cand_conflict, conflict_score in conflicts:
            _record_conflicting_candidate(stats, ref, cand_conflict, conflict_score)
        if best is not None:
            cand, score = best
            if stats is not None:
                stats.resolver_matches += 1
            _record_lookup_outcome(stats, ref, "search_hit")
            return _resolver_match_source(cand), _build_match_from_candidate(cand, score)

    return None


async def _resolve_reference(
    ref,
    crossref_client,
    resolver_client,
    stats: ResolutionStats | None = None,
    resolver_prefetch: dict[int, list[dict] | Exception] | None = None,
    *,
    resolver_authoritative: bool = False,
    settings: GlobalSettings | None = None,
    self_doi_probe: bool = False,
) -> tuple[MatchSource, ExternalMatch] | None:
    """Resolve one reference: resolver first (if available), else CrossRef.

    When ``resolver_authoritative`` is set the resolver is asserted to be backed by the
    same corpus as CrossRef, so a *clean* resolver miss skips the redundant CrossRef
    re-query. A resolver *error* (transport failure or invalid reply) falls through to CrossRef —
    ``_try_resolver`` runs with ``raise_on_error`` so a miss and an error are distinguishable."""
    if resolver_client is not None:
        resolver_raised = False
        try:
            resolver_outcome = await _try_resolver(
                ref,
                resolver_client,
                stats,
                resolver_prefetch,
                settings=settings,
                raise_on_error=resolver_authoritative,
                self_doi_probe=self_doi_probe,
            )
        except Exception as e:
            logger.warning(
                "Resolver raised for bib_id=%s, falling back to CrossRef: %s",
                ref.bib_id,
                e,
            )
            resolver_outcome = None
            resolver_raised = True
            _record_terminal_failure(stats, ref, "resolver", e)
            _record_lookup_failure_outcome(stats, ref, e)
        if resolver_outcome is not None:
            return resolver_outcome
        # Clean miss (queried OK, no accepted match) against an authoritative resolver:
        # CrossRef would only re-query the same corpus, so skip it. Errors fall through.
        # A ref matching NEITHER resolver branch (no DOI, no usable title — every
        # Science/Nature-style citation) was never queried at all, so there is no miss
        # to honour; it must still reach CrossRef's title-less fingerprint path.
        if resolver_authoritative and not resolver_raised and _resolver_query_eligible(ref):
            return None

    cr = await _fetch_crossref_item(ref, crossref_client, stats, self_doi_probe=self_doi_probe)
    if cr is not None:
        cr_item, score = cr
        return MatchSource.CROSSREF, _build_match(cr_item, score)

    return None

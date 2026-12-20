"""Enricher protocol — post-extraction transforms on a single ``Paper``.

An ``Enricher`` runs after ``PostParseStage`` has produced ``fs.paper``.
It enriches the paper's metadata (e.g. adds DOIs from Crossref, runs NER
on references). Failures set ``fs.warnings``, never ``fs.error``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from bibr.processing_warnings import ProcessingWarning, WarningCode
from bibr.utils.redact import describe_error

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)


@runtime_checkable
class Enricher(Protocol):
    """A post-extraction enricher running on one paper at a time."""

    name: str

    async def enrich(self, fs: FileState) -> EnrichmentOutcome | None: ...


class EnrichmentStatus(StrEnum):
    NO_WORK = "no_work"
    COMPLETE = "complete"
    PARTIAL = "partial"


@dataclass(frozen=True)
class EnrichmentOutcome:
    status: EnrichmentStatus
    warnings: tuple[ProcessingWarning, ...] = ()
    detail: str | None = None


class CrossrefEnricher:
    """Enriches references with Crossref metadata (DOI + bibliographic search)."""

    name = "crossref"

    def __init__(
        self,
        timeout: float | None = None,
        *,
        settings: GlobalSettings | None = None,
    ) -> None:
        from bibr.config import snapshot_settings

        self._timeout = timeout
        self._settings = settings if settings is not None else snapshot_settings()

    async def _await_prefetch(self, fs: FileState, handle, enrich_started_at: float):
        """Consume the prefetch started under extraction; ``None`` → inline path.

        Records the prefetch wall time as ``fs.stage_times["enrich_prefetch"]``
        and logs how much of it was hidden under the extract stage. A failed
        or cancelled prefetch is a debug-level event, never an enrichment
        failure: the inline path simply redoes the round-trips.
        """
        from bibr.pipeline.enrich_prefetch import PrefetchUnavailable

        try:
            prefetch = await handle.result()
        except PrefetchUnavailable as exc:
            logger.debug(
                "[%s] enrichment prefetch unavailable (%s); prefetching inline", fs.path.name, exc
            )
            prefetch = None
        seconds = handle.seconds
        if seconds is not None:
            fs.stage_times["enrich_prefetch"] = seconds
            hidden, exposed = handle.overlap(enrich_started_at)
            logger.debug(
                "[%s] enrichment prefetch for %d refs took %.2fs: %.2fs overlapped "
                "extraction, %.2fs on the enrich stage's critical path%s",
                fs.path.name,
                handle.n_references,
                seconds,
                hidden,
                exposed,
                "" if exposed > 0 else " (fully hidden)",
            )
        return prefetch

    async def enrich(self, fs: FileState) -> EnrichmentOutcome:
        paper = fs.paper
        if paper is None or paper.metadata is None:
            return EnrichmentOutcome(EnrichmentStatus.NO_WORK)
        meta = paper.metadata
        from bibr.pipeline.enrich_prefetch import take_prefetch_handle

        # Own the prefetch from here on: whether it is consumed below or the
        # paper turns out to have nothing to enrich, nobody else must await it.
        prefetch_handle = take_prefetch_handle(paper)
        if not meta.references and not meta.doi:
            if prefetch_handle is not None:
                await prefetch_handle.discard()
            return EnrichmentOutcome(EnrichmentStatus.NO_WORK)
        from bibr.enrich.references import (
            EnrichmentReport,
            enrich_paper_identity,
            enrich_references,
        )

        timeout = (
            self._timeout if self._timeout is not None else self._settings.crossref.enrich_timeout
        )
        enrich_started_at = time.monotonic()

        async def _identity(
            shared_prefetch=None,
        ) -> EnrichmentReport | None:
            if not meta.doi:
                return None
            # When a resolver is configured and the reference prefetch is still
            # in flight, wait for its one-time health probe (NOT the full
            # search batch) so we reuse the same ResolverClient and skip a
            # duplicate TCP/TLS + /health RTT.
            if (
                shared_prefetch is None
                and meta.references
                and prefetch_handle is not None
                and self._settings.resolver.url
                and self._settings.resolver.enrich
                and hasattr(prefetch_handle, "wait_for_resolver")
            ):
                shared_prefetch = await prefetch_handle.wait_for_resolver()

            shared_resolver = getattr(shared_prefetch, "resolver_client", None)
            shared_healthy = getattr(shared_prefetch, "resolver_healthy", None)
            id_kwargs: dict = {"settings": self._settings}
            if shared_resolver is not None:
                id_kwargs["resolver_client"] = shared_resolver
                id_kwargs["resolver_healthy"] = shared_healthy
            elif shared_healthy is False:
                id_kwargs["resolver_healthy"] = False

            borrow = (
                shared_prefetch.borrow_resolver()
                if shared_resolver is not None and hasattr(shared_prefetch, "borrow_resolver")
                else None
            )
            if borrow is not None:
                async with borrow:
                    try:
                        report = await enrich_paper_identity(meta, **id_kwargs)
                    except TypeError:
                        report = await enrich_paper_identity(meta, settings=self._settings)
            else:
                try:
                    report = await enrich_paper_identity(meta, **id_kwargs)
                except TypeError:
                    report = await enrich_paper_identity(meta, settings=self._settings)
            return report if isinstance(report, EnrichmentReport) else EnrichmentReport(attempted=1)

        async def _references(resolved_prefetch=None) -> EnrichmentReport | None:
            if not meta.references:
                if prefetch_handle is not None:
                    await prefetch_handle.discard()
                return None
            kwargs: dict = {"settings": self._settings}
            if resolved_prefetch is not None:
                kwargs["prefetch"] = resolved_prefetch
            elif prefetch_handle is not None:
                # Inside the timeout budget: a timed-out wait cancels the
                # prefetch along with the rest of the enrichment.
                prefetch = await self._await_prefetch(fs, prefetch_handle, enrich_started_at)
                if prefetch is not None:
                    kwargs["prefetch"] = prefetch
            if self._settings.resolver.raw_search and paper.contents is not None:
                text_by_id = {
                    sent.text_id: sent.text for sent in paper.contents.sentences if sent.text
                }
                raw_strings = {
                    ref.bib_id: text_by_id[ref.text_id]
                    for ref in meta.references
                    if ref.text_id in text_by_id
                }
                if raw_strings:
                    kwargs["raw_strings"] = raw_strings
            report = await enrich_references(meta.references, **kwargs)
            return (
                report
                if isinstance(report, EnrichmentReport)
                else EnrichmentReport(attempted=len(meta.references))
            )

        async def _run() -> list[EnrichmentReport]:
            # When the background prefetch already finished, grab it once and
            # share its health-checked ResolverClient with _identity(); when it
            # is still in flight, _identity() awaits only its health probe via
            # ``wait_for_resolver()`` so both overlap without a duplicate client.
            prefetched = None
            if (
                meta.doi
                and meta.references
                and prefetch_handle is not None
                and getattr(prefetch_handle, "done", lambda: False)()
            ):
                prefetched = await self._await_prefetch(fs, prefetch_handle, enrich_started_at)
            # The self-DOI lookup writes only ``meta.match`` and the reference
            # fan-out only each ``ref.match``; they share nothing but the
            # Crossref rate limiter, so the paper's own lookup no longer delays
            # the references by a round-trip. Both finish before a failure is
            # raised, so neither is left running unowned; a timeout cancels both.
            results = await asyncio.gather(
                _identity(prefetched),
                _references(prefetched),
                return_exceptions=True,
            )
            reports: list[EnrichmentReport] = []
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                if result is not None:
                    reports.append(result)
            return reports

        try:
            reports = await asyncio.wait_for(_run(), timeout=timeout)
            details = tuple(
                dict.fromkeys(detail for report in reports for detail in report.details)
            )
            partial = any(report.failed for report in reports)
            if meta.references:
                meta.enrichment_complete = not partial
            return EnrichmentOutcome(
                EnrichmentStatus.PARTIAL if partial else EnrichmentStatus.COMPLETE,
                warnings=details,
                detail=(
                    f"{sum(report.failed for report in reports)} terminal enrichment failures"
                    if partial
                    else None
                ),
            )
        except TimeoutError:
            if meta.references:
                meta.enrichment_complete = False
            warning = ProcessingWarning(
                WarningCode.CROSSREF_ENRICHMENT_TIMEOUT,
                f"Crossref enrichment timed out after {timeout:g}s",
            )
            fs.warnings.append(warning)
            logger.warning("[%s] Crossref enrichment timed out", fs.path.name)
            return EnrichmentOutcome(
                EnrichmentStatus.PARTIAL,
                warnings=(warning,),
                detail="Crossref enrichment timed out",
            )
        except Exception as e:  # noqa: BLE001
            if meta.references:
                meta.enrichment_complete = False
            # Both strings are exported: they name the error, not the request
            # URL an HTTP error quotes. The log line keeps the raw text.
            reason = describe_error(e)
            warning = ProcessingWarning(
                WarningCode.CROSSREF_ENRICHMENT_FAILED,
                f"Crossref enrichment failed: {reason}",
            )
            fs.warnings.append(warning)
            logger.warning("[%s] Crossref enrichment failed: %s", fs.path.name, e)
            return EnrichmentOutcome(
                EnrichmentStatus.PARTIAL,
                warnings=(warning,),
                detail=f"Crossref enrichment failed: {reason}",
            )


class RorEnricher:
    """Matches affiliation strings and funder names to ROR organizations.

    Best-effort by design: a rate limit, timeout or outage leaves strings
    unmatched with a warning, and never marks enrichment partial (which would
    hold the export behind the enrichment-pending gate).
    """

    name = "ror"

    def __init__(self, *, settings: GlobalSettings | None = None) -> None:
        from bibr.config import snapshot_settings

        self._settings = settings if settings is not None else snapshot_settings()

    async def enrich(self, fs: FileState) -> EnrichmentOutcome:
        paper = fs.paper
        if paper is None or paper.metadata is None:
            return EnrichmentOutcome(EnrichmentStatus.NO_WORK)
        from bibr.clients.ror import get_client
        from bibr.enrich.organizations import enrich_organizations
        from bibr.pipeline.enrich_prefetch import take_ror_prefetch_handle

        ror_prefetch = take_ror_prefetch_handle(paper)
        enrich_started_at = time.monotonic()
        org_kwargs: dict = {"timeout": self._settings.ror.enrich_timeout}
        if ror_prefetch is not None:
            org_kwargs["prefetch"] = ror_prefetch
        try:
            report = await enrich_organizations(
                paper.metadata,
                get_client(self._settings),
                **org_kwargs,
            )
        except TypeError:
            if ror_prefetch is not None:
                await ror_prefetch.discard()
            report = await enrich_organizations(
                paper.metadata,
                get_client(self._settings),
                timeout=self._settings.ror.enrich_timeout,
            )
        if ror_prefetch is not None and ror_prefetch.seconds is not None:
            fs.stage_times["ror_prefetch"] = ror_prefetch.seconds
            hidden, exposed = ror_prefetch.overlap(enrich_started_at)
            logger.debug(
                "[%s] ROR prefetch for %d orgs took %.2fs: %.2fs overlapped "
                "extraction, %.2fs on the enrich stage's critical path%s",
                fs.path.name,
                ror_prefetch.n_strings,
                ror_prefetch.seconds,
                hidden,
                exposed,
                "" if exposed > 0 else " (fully hidden)",
            )
        if not report.attempted:
            return EnrichmentOutcome(EnrichmentStatus.NO_WORK)
        warnings: tuple[ProcessingWarning, ...] = ()
        if report.timed_out:
            warnings = (
                ProcessingWarning(
                    WarningCode.ROR_MATCHING_TIMEOUT,
                    f"ROR matching stopped after {self._settings.ror.enrich_timeout:.0f}s; "
                    f"{report.matched}/{report.attempted} affiliation/funder strings matched",
                ),
            )
        if report.failed:
            warnings += (
                ProcessingWarning(
                    WarningCode.ROR_MATCHING_FAILED,
                    f"{report.failed}/{report.attempted} ROR lookups failed "
                    f"({', '.join(report.failure_reasons)}); those strings are unmatched",
                ),
            )
        return EnrichmentOutcome(EnrichmentStatus.COMPLETE, warnings=warnings)

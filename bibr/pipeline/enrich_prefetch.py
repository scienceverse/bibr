"""Start reference enrichment's network prefetch while extraction still runs.

The enrich stage's up-front round-trips (resolver health probe and title
searches, Crossref bulk DOI lookup — see
:func:`bibr.enrich.references.prefetch_enrichment`) need nothing but the
parsed references, which are ready long before the extract stage's last LLM
calls (citation linking, structured integrity) finish. ``post_parse`` starts
that work as a task the moment references are parsed and hangs the handle on
the ``Paper`` (``paper.enrichment_prefetch``, runtime-only, never exported);
``CrossrefEnricher`` consumes it inside its own timeout budget, and every
path that does *not* enrich (per-request switch off, refs=off, an errored
file, a failed post-parse) cancels it so no task ever outlives its paper.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from bibr.config import GlobalSettings
    from bibr.enrich.references import EnrichmentPrefetch
    from bibr.models import OrganizationMatch
    from bibr.paper import PaperReference

logger = logging.getLogger(__name__)

# asyncio only keeps weak references to tasks; hold ours until they finish so
# a prefetch whose paper was freed mid-flight is never garbage-collected while
# pending ("Task was destroyed but it is pending!").
_INFLIGHT: set[asyncio.Task[Any]] = set()


class PrefetchUnavailable(RuntimeError):
    """The prefetch task produced no result (it was cancelled or failed)."""


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind != inspect.Parameter.POSITIONAL_ONLY)
        for p in params
    )


class EnrichmentPrefetchHandle:
    """A running/finished :func:`prefetch_enrichment` task plus its timing."""

    __slots__ = ("_resolver_ready", "finished_at", "n_references", "started_at", "task")

    def __init__(
        self,
        task: asyncio.Task[EnrichmentPrefetch],
        *,
        started_at: float,
        n_references: int,
        resolver_ready: asyncio.Future[EnrichmentPrefetch | None] | None = None,
    ) -> None:
        self.task = task
        self.started_at = started_at
        self.finished_at: float | None = None
        self.n_references = n_references
        self._resolver_ready = resolver_ready
        task.add_done_callback(self._on_done)

    def _mark_finished(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.monotonic()

    def _resolve_ready_future(self, value: EnrichmentPrefetch | None) -> None:
        fut = self._resolver_ready
        if fut is not None and not fut.done():
            fut.set_result(value)

    def _on_done(self, task: asyncio.Task[EnrichmentPrefetch]) -> None:
        self._mark_finished()
        _INFLIGHT.discard(task)
        if task.cancelled():
            self._resolve_ready_future(None)
            return
        # Retrieve the exception so asyncio never logs "exception was never
        # retrieved" for a prefetch nobody awaited (its paper errored, or the
        # request switched enrichment off). The enricher reports its own copy.
        exc = task.exception()
        if exc is not None:
            self._resolve_ready_future(None)
            logger.debug("Enrichment prefetch failed in the background: %s", exc)
            return
        result = task.result()
        self._resolve_ready_future(result if hasattr(result, "resolver_client") else None)

    def done(self) -> bool:
        return self.task.done()

    async def wait_for_resolver(self) -> EnrichmentPrefetch | None:
        """Wait until the prefetch's one-time resolver health probe has settled.

        Resolves as soon as ``prefetch_enrichment`` finishes probing the
        resolver — before title searches or Crossref bulk DOI queries finish —
        so ``enrich_paper_identity`` can reuse the same ``ResolverClient`` even
        when the prefetch is still in flight. Returns ``None`` if the prefetch
        failed, was cancelled, or did not publish a resolver-bearing prefetch.
        """
        fut = self._resolver_ready
        if fut is None:
            if not self.task.done():
                return None
            try:
                res = await self.result()
            except PrefetchUnavailable:
                return None
            return res if hasattr(res, "resolver_client") else None
        return await asyncio.shield(fut)

    @property
    def seconds(self) -> float | None:
        """Wall-clock seconds the prefetch took; ``None`` while still running."""
        if self.finished_at is None:
            return None
        return max(0.0, self.finished_at - self.started_at)

    def overlap(self, enrich_started_at: float) -> tuple[float, float]:
        """``(hidden, exposed)`` seconds of the prefetch relative to when the
        enrich stage began waiting on it. Fully hidden when it finished first."""
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        hidden = max(0.0, min(end, enrich_started_at) - self.started_at)
        exposed = max(0.0, end - max(self.started_at, enrich_started_at))
        return hidden, exposed

    def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()

    async def discard(self) -> None:
        """Cancel and wait for the task to settle; never raises on its behalf."""
        self.cancel()
        # ``asyncio.wait`` never re-raises the task's outcome; our own
        # cancellation (if any) still propagates from the await.
        await asyncio.wait([self.task])

    async def result(self) -> EnrichmentPrefetch:
        """Await the prefetch. A failed or independently cancelled prefetch
        raises :class:`PrefetchUnavailable` so the caller can fall back to the
        inline path; the *caller's own* cancellation (an enrich timeout) still
        propagates as ``CancelledError`` — and cancels the prefetch with it.

        Awaiting a task that already finished returns before its done
        callbacks have run, so the finish time is recorded here as well:
        ``seconds`` must be set once this returns.
        """
        try:
            return await self.task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            raise PrefetchUnavailable("enrichment prefetch was cancelled") from None
        except Exception as exc:
            raise PrefetchUnavailable(f"enrichment prefetch failed: {exc}") from exc
        finally:
            if self.task.done():
                self._mark_finished()


class RorPrefetchHandle:
    """In-flight ROR affiliation/funder lookups started before ``EnrichmentStage``.

    Affiliations are known as soon as core metadata finishes (and funders right
    after structured integrity), so starting lookups early overlaps ROR HTTP
    RTTs with the rest of ``post_parse``, ``IdentityValidationStage``, and
    ``CoreCheckpointStage``. Lookups are deduplicated by exact string and
    bounded to 4 concurrent requests (matching :func:`enrich_organizations`).
    """

    __slots__ = ("_client", "_sem", "_tasks", "_timeout", "finished_at", "started_at")

    def __init__(
        self,
        client: Any,
        *,
        timeout: float,
        started_at: float,
        max_concurrency: int = 4,
    ) -> None:
        self._client = client
        self._timeout = float(timeout)
        self.started_at = started_at
        self.finished_at: float | None = None
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._tasks: dict[str, asyncio.Task[tuple[OrganizationMatch | None, str | None]]] = {}

    def _on_task_done(
        self, task: asyncio.Task[tuple[OrganizationMatch | None, str | None]]
    ) -> None:
        _INFLIGHT.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.debug("ROR prefetch lookup failed in the background: %s", exc)
        if self._tasks and all(t.done() for t in self._tasks.values()):
            self.finished_at = time.monotonic()

    async def _lookup_one(
        self, text: str, deadline: float
    ) -> tuple[OrganizationMatch | None, str | None]:
        async with self._sem:
            res: tuple[OrganizationMatch | None, str | None] = await self._client.lookup(
                text, deadline=deadline
            )
            return res

    def add_texts(self, texts: Iterable[str]) -> int:
        """Schedule background ROR lookups for any unseen non-empty strings."""
        deadline = time.monotonic() + max(self._timeout, 1.0)
        added = 0
        for raw in texts:
            if not raw or raw in self._tasks:
                continue
            self.finished_at = None
            task = asyncio.create_task(
                self._lookup_one(raw, deadline),
                name="bibr-ror-prefetch",
            )
            self._tasks[raw] = task
            _INFLIGHT.add(task)
            task.add_done_callback(self._on_task_done)
            added += 1
        return added

    @property
    def n_strings(self) -> int:
        return len(self._tasks)

    def get_task(
        self, text: str
    ) -> asyncio.Task[tuple[OrganizationMatch | None, str | None]] | None:
        return self._tasks.get(text)

    def done(self) -> bool:
        return all(t.done() for t in self._tasks.values())

    @property
    def seconds(self) -> float | None:
        if self.finished_at is None:
            return None
        return max(0.0, self.finished_at - self.started_at)

    def overlap(self, enrich_started_at: float) -> tuple[float, float]:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        hidden = max(0.0, min(end, enrich_started_at) - self.started_at)
        exposed = max(0.0, end - max(self.started_at, enrich_started_at))
        return hidden, exposed

    def cancel(self) -> None:
        for task in self._tasks.values():
            if not task.done():
                task.cancel()

    async def discard(self) -> None:
        """Cancel and settle every background ROR task; never raises on its behalf."""
        self.cancel()
        tasks = list(self._tasks.values())
        if tasks:
            await asyncio.wait(tasks)


def start_enrichment_prefetch(
    references: Sequence[PaperReference], *, settings: GlobalSettings
) -> EnrichmentPrefetchHandle | None:
    """Kick off the prefetch for *references*; ``None`` when there is nothing to do."""
    if not references:
        return None
    from bibr.enrich.references import prefetch_enrichment

    loop = asyncio.get_running_loop()
    resolver_ready: asyncio.Future[EnrichmentPrefetch | None] = loop.create_future()

    def _on_resolver_ready(prefetch: EnrichmentPrefetch) -> None:
        if not resolver_ready.done():
            resolver_ready.set_result(prefetch)

    started = time.monotonic()
    # Snapshot the list: the prefetch keys on the reference *objects*, which
    # the paper keeps, even if the metadata's list is later reassigned.
    prefetch_kwargs: dict[str, Any] = {"settings": settings}
    if _accepts_kwarg(prefetch_enrichment, "on_resolver_ready"):
        prefetch_kwargs["on_resolver_ready"] = _on_resolver_ready
    task = asyncio.create_task(
        prefetch_enrichment(list(references), **prefetch_kwargs),
        name=f"bibr-enrich-prefetch[{len(references)}]",
    )
    _INFLIGHT.add(task)
    return EnrichmentPrefetchHandle(
        task,
        started_at=started,
        n_references=len(references),
        resolver_ready=resolver_ready,
    )


def start_ror_prefetch(
    texts: Sequence[str],
    *,
    settings: GlobalSettings,
    client: Any = None,
) -> RorPrefetchHandle | None:
    """Kick off ROR lookups for *texts*; ``None`` when disabled or empty."""
    if not getattr(getattr(settings, "ror", None), "enrich", False):
        return None
    unique = [t for t in dict.fromkeys(texts) if t]
    if not unique:
        return None
    if client is None:
        from bibr.clients.ror import get_client

        client = get_client(settings)
    handle = RorPrefetchHandle(
        client,
        timeout=settings.ror.enrich_timeout,
        started_at=time.monotonic(),
    )
    handle.add_texts(unique)
    return handle


def prefetch_handle_of(paper: Any) -> EnrichmentPrefetchHandle | None:
    """The handle attached to *paper*, if any (tolerates test doubles)."""
    handle = getattr(paper, "enrichment_prefetch", None)
    return handle if isinstance(handle, EnrichmentPrefetchHandle) else None


def take_prefetch_handle(paper: Any) -> EnrichmentPrefetchHandle | None:
    """Detach and return the handle so exactly one consumer owns its outcome."""
    handle = prefetch_handle_of(paper)
    if handle is not None:
        paper.enrichment_prefetch = None
    return handle


def ror_prefetch_handle_of(paper: Any) -> RorPrefetchHandle | None:
    """The ROR prefetch handle attached to *paper*, if any (tolerates test doubles)."""
    handle = getattr(paper, "ror_prefetch", None)
    return handle if isinstance(handle, RorPrefetchHandle) else None


def take_ror_prefetch_handle(paper: Any) -> RorPrefetchHandle | None:
    """Detach and return the ROR handle so exactly one consumer owns its outcome."""
    handle = ror_prefetch_handle_of(paper)
    if handle is not None:
        paper.ror_prefetch = None
    return handle


def cancel_prefetch(paper: Any) -> bool:
    """Synchronously cancel *paper*'s prefetches (used where nothing can await)."""
    cancelled = False
    handle = prefetch_handle_of(paper)
    if handle is not None:
        handle.cancel()
        cancelled = True
    ror_handle = ror_prefetch_handle_of(paper)
    if ror_handle is not None:
        ror_handle.cancel()
        cancelled = True
    return cancelled


async def discard_prefetches(file_states: Iterable[Any]) -> int:
    """Cancel and settle every prefetch on the given file states' papers."""
    handles: list[EnrichmentPrefetchHandle | RorPrefetchHandle] = []
    for fs in file_states:
        paper = getattr(fs, "paper", None)
        handle = take_prefetch_handle(paper)
        if handle is not None:
            handles.append(handle)
        ror_handle = take_ror_prefetch_handle(paper)
        if ror_handle is not None:
            handles.append(ror_handle)
    for item in handles:
        await item.discard()
    return len(handles)


def cancel_leftover_prefetches(file_states: Iterable[Any]) -> int:
    """Cancel prefetches on papers that never reached the enrich stage."""
    return sum(1 for fs in file_states if cancel_prefetch(getattr(fs, "paper", None)))

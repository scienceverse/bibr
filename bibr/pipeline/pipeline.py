"""Base ``Pipeline`` class shared by local and serve pipelines.

Subclasses populate ``_stages``, ``_resources`` and ``_config`` in their
own ``__init__``; this base class provides the shared orchestration
driver (``process_chunk`` and its single-file convenience wrapper
``process_file``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from bibr.pipeline.progress import NullProgress
from bibr.utils.heap import release_after_work

if TYPE_CHECKING:
    from bibr.config import GlobalSettings
    from bibr.pipeline.context import PipelineContext, RunConfig
    from bibr.pipeline.progress import ProgressTracker
    from bibr.pipeline.resources import ResourceManager
    from bibr.pipeline.stage import Stage
    from bibr.pipeline.state import FileState

logger = logging.getLogger(__name__)


class StageContractError(RuntimeError):
    """A stage list is mis-ordered: a stage requires a FileState field that no
    earlier stage produces."""


# FileState fields populated before any stage runs (constructor inputs).
_INPUT_FIELDS = frozenset({"path", "paper_id", "pdf_bytes"})


def validate_stage_contracts(stages: Sequence[Stage]) -> None:
    """Statically check a stage list's ``requires``/``produces`` declarations.

    Each stage class may declare ``requires`` (FileState fields it consumes)
    and ``produces`` (fields it may populate). Every required field must be an
    input field or produced by an EARLIER stage — otherwise a reordering
    mistake surfaces as a silent None-skip that quietly drops files. Stages
    without declarations (tests, third-party) are skipped.

    Raises :class:`StageContractError` at pipeline construction time.
    """
    available = set(_INPUT_FIELDS)
    for stage in stages:
        requires = getattr(stage, "requires", None)
        produces = getattr(stage, "produces", None)
        if requires is not None:
            missing = [f for f in requires if f not in available]
            if missing:
                raise StageContractError(
                    f"{type(stage).__name__} requires {missing} but no earlier "
                    f"stage produces them (available: {sorted(available)})"
                )
        if produces is not None:
            available.update(produces)


async def run_stage(ctx: PipelineContext, stage: Stage) -> None:
    """Run one stage with the timing and cleanup guarantees shared by all pipelines."""
    started = time.monotonic()
    try:
        await stage.run(ctx)
    finally:
        ctx.scratch.setdefault("stage_timings", {})[stage.name] = time.monotonic() - started
        ctx.free_after_stage(stage.name)


class Pipeline:
    """Shared orchestration for stage-list pipelines."""

    _stages: tuple[Stage, ...]
    _resources: ResourceManager
    _config: RunConfig
    _settings: GlobalSettings
    #: ``process_file`` hands freed memory back after its paper (bibr.utils.heap).
    release_after_file: bool = True

    def __init__(
        self,
        *,
        stages: Sequence[Stage],
        resources: ResourceManager,
        config: RunConfig,
        settings: GlobalSettings,
    ) -> None:
        self._stages = tuple(stages)
        self._resources = resources
        self._config = config
        self._settings = settings
        validate_stage_contracts(self._stages)
        # No figure-analysis stage consumes the FIG_EXTRACT tier yet — resolve
        # it here so a non-"off" tier warns once per process instead of
        # passing silently (see RunConfig.figure_extract_tier).
        config.figure_extract_tier(settings)

    @property
    def settings(self) -> GlobalSettings:
        """Concrete immutable-by-convention settings snapshot owned by this pipeline."""
        return self._settings

    def _settings_for(self, config: RunConfig) -> GlobalSettings:
        """The settings one chunk runs under."""
        return config.effective_settings(self._settings)

    async def process_file(
        self,
        path: str | Path,
        paper_id: str | None = None,
        progress: ProgressTracker | None = None,
        content: bytes | None = None,
        content_hash: str | None = None,
        config: RunConfig | None = None,
        companion_pdf: str | Path | None = None,
        companion_pdf_bytes: bytes | None = None,
    ) -> dict:
        """Process a single file through the full pipeline.

        ``content`` lets callers pre-populate ``fs.pdf_bytes`` so the validate
        stage can skip a disk read (used by the serve API to avoid the
        in-memory → tmp-file → re-read roundtrip).
        ``config`` overrides ``self._config`` for this call only — used to set
        per-request fields like ``start_page`` / ``include_figures`` while
        sharing a single long-lived pipeline across requests.
        ``companion_pdf`` / ``companion_pdf_bytes`` attaches a companion PDF to
        a JATS XML input for multimodal fusion.
        """
        from bibr.pipeline.state import FileState

        fs = FileState(
            path=Path(path),
            paper_id=paper_id,
            companion_pdf_path=Path(companion_pdf) if companion_pdf is not None else None,
            companion_pdf_bytes=companion_pdf_bytes,
        )
        if content is not None:
            fs.pdf_bytes = content
            fs.caller_bytes = content
        fs.content_sha256 = content_hash
        try:
            await self.process_chunk([fs], progress=progress, config=config)
            if fs.error:
                from bibr.exceptions import (
                    InputValidationError,
                    ProcessingError,
                    UpstreamServiceError,
                )
                from bibr.utils.transient import is_service_outage

                # What ``ChewFailure.outage`` says for the same failure, so serve
                # can tell a remote ``bibr batch`` the paper was not at fault.
                outage = fs.error_outage or is_service_outage(fs.original_error)

                # Preserve upstream-service semantics (→ HTTP 502) instead of masking
                # an OCR/LLM/Crossref outage as a client-side ProcessingError (422).
                if isinstance(fs.original_error, UpstreamServiceError):
                    raise fs.original_error
                # Likewise a rejected input is the caller's 4xx, not a 422 — and
                # ``InputValidationError`` is a sibling of ``ProcessingError``, not
                # a subclass, so without this it fell through to the generic wrap.
                if isinstance(fs.original_error, InputValidationError):
                    raise fs.original_error
                if isinstance(fs.original_error, ProcessingError):
                    # PostParseStage clears retained tracebacks for the safe
                    # invalid-output failure. Re-raise every typed processing
                    # error itself so its code and diagnostics survive, adding
                    # only the stage that recorded it (serve's client-safe
                    # message names the stage).
                    error = fs.original_error
                    error.failed_stage = error.failed_stage or fs.failed_stage
                    error.outage = error.outage or outage
                    raise error from error.__cause__
                raise ProcessingError(
                    fs.error,
                    error_code=fs.error_code,
                    failed_stage=fs.failed_stage,
                    outage=outage,
                ) from fs.original_error
            assert fs.result_json is not None  # noqa: S101 — set by export stage on the success path
            return fs.result_json
        finally:
            # Drop the paper's buffers first, or the trim cannot return them.
            fs.free_all()
            if self.release_after_file:
                await release_after_work(getattr(self, "_settings", None))

    async def process_chunk(
        self,
        file_states: list[FileState],
        progress: ProgressTracker | None = None,
        config: RunConfig | None = None,
    ) -> None:
        """Run each stage in ``self._stages`` against a shared ``PipelineContext``.

        This intentionally does **not** tear down long-lived resources
        (LLM server, OCR engine). Owners must call :meth:`aclose` once
        when the pipeline itself is being disposed — tearing down on every
        request would force the next request to pay the vllm-mlx startup
        cost again.
        """
        if not file_states:
            return

        from bibr.pipeline.context import PipelineContext

        prog = progress or NullProgress()
        run_config = config or self._config
        ctx = PipelineContext(
            file_states=file_states,
            progress=prog,
            resources=self._resources,
            config=run_config,
            settings=self._settings_for(run_config),
        )

        from bibr.utils.model_overrides import override_failure_scope, pending_override_failure

        try:
            # A model override that does not load, or keeps raising, stops the run
            # (bibr.utils.model_overrides): whether a stage passed the error on,
            # recorded it on a paper or swallowed it, the chunk raises it after
            # the stage, so no paper gets a verdict for it.
            with override_failure_scope() as override_failures:
                for stage in self._stages:
                    await run_stage(ctx, stage)
                    failure = pending_override_failure(override_failures, file_states)
                    if failure is not None:
                        raise failure
                    if not ctx.alive() and stage.name != "export":
                        break
        finally:
            # A file that errored after post-parse but kept its result (so it
            # was not freed at a stage boundary) never reaches the enrich
            # stage, which is what normally consumes its enrichment prefetch.
            # Cancel whatever is still pending so no task outlives the chunk.
            from bibr.pipeline.enrich_prefetch import cancel_leftover_prefetches

            cancel_leftover_prefetches(file_states)

    async def aclose(self) -> None:
        """Release pipeline-lifetime models, servers and clients.

        Idempotent — safe to call more than once; underlying shutdowns no-op
        when their resource is already None. Best-effort: a failure tearing
        down one resource is logged and never skips the others (otherwise a
        raised LLM-server shutdown would leak the OCR engine and LLM client).
        """
        from bibr.utils.async_tasks import await_owned

        await await_owned(self._close_resources())

    async def _close_resources(self) -> None:
        try:
            await self._resources.close_classifiers()
        except Exception:  # noqa: BLE001 — best-effort teardown
            logger.warning("Classifier shutdown failed during aclose", exc_info=True)
        try:
            await self._resources.close_llm_server()
        except Exception:  # noqa: BLE001 — best-effort teardown
            logger.warning("LLM server shutdown failed during aclose", exc_info=True)
        try:
            await self._resources.shutdown_ocr()
        except Exception:  # noqa: BLE001 — best-effort teardown
            logger.warning("OCR shutdown failed during aclose", exc_info=True)
        try:
            await self._resources.close_llm_client()
        except Exception:  # noqa: BLE001 — best-effort teardown
            logger.warning("LLM client close failed during aclose", exc_info=True)
        try:
            await self._resources.close_models()
        except Exception:  # noqa: BLE001 — best-effort teardown
            logger.warning("Resident model shutdown failed during aclose", exc_info=True)
        # The models just closed are garbage now; do not keep their memory for
        # the rest of the caller's process. min_interval=0: the last paper's
        # trim ran a moment ago, before anything was closed.
        await release_after_work(getattr(self, "_settings", None), min_interval=0)

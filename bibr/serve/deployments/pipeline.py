"""BibrPipelineAPI — the inference worker's API wrapping the bibr pipeline.

Delegates to :class:`bibr.serve.pipeline.ServePipeline`. This module owns
the HTTP surface (multipart decode, error-code mapping, Redis response
cache) and nothing else.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import time
import weakref
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

from fastapi import HTTPException

from bibr.config import GlobalSettings, snapshot_settings
from bibr.exceptions import ProcessingError, SafeLlmDiagnostics
from bibr.serve.final_results import is_final_result as _is_final_result
from bibr.serve.ingress import UploadIntegrityError, consume_upload_descriptor
from bibr.serve.jobs import _sanitize_request_id
from bibr.serve.logsetup import configure_worker_logging
from bibr.utils.gpu_fault import GpuContextLostError, raise_if_gpu_lost

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from bibr.cache import ResponseCache
    from bibr.pipeline.context import RefParseStrategy, RefSegStrategy, RunConfig, RunMode

logger = logging.getLogger(__name__)

# Per-extraction usage metering (D2). One JSON line per extraction on the shared
# ``bibr.serve.metering`` logger (same logger the HTTP middleware in serve.app
# uses for per-request records).
_metering_logger = logging.getLogger("bibr.serve.metering")


def _link_id(raw: object) -> str | None:
    """Sanitize an optional linkage id from an upload descriptor.

    The API wrote these ids itself (request id, job id); anything unexpected
    becomes None rather than failing the request.
    """
    return _sanitize_request_id(raw) if isinstance(raw, str) else None


def _emit_extract_metric(
    *,
    file_hash: str,
    filename: str,
    duration_ms: int,
    cache_hit: bool,
    success: bool,
    error_kind: str | None,
    result_json: dict | None,
    settings: GlobalSettings,
    error_code: str | None = None,
    safe_diagnostics: SafeLlmDiagnostics | None = None,
    request_id: str | None = None,
    job_id: str | None = None,
) -> None:
    """Emit one ``event="extract"`` JSON line for an extraction attempt.

    Gated on ``METER_ENABLED``. ``llm_usage_totals``/``llm_tokens_total`` are
    reported only for fresh (non-cache) successes — a cache hit spends no LLM
    tokens, so reporting the cached run's usage would double-count spend.

    ``llm_usage_totals`` is flat pipeline-wide totals
    (``calls``/``input_tokens``/``cached_input_tokens``/``output_tokens``/
    ``total_tokens``). It replaces the pre-v11 ``llm_usage`` key, which was
    keyed by model; the key was renamed rather than reshaped so consumers fail
    loudly on a missing key instead of silently misreading a changed one.
    """
    if not settings.metering.enabled:
        return
    llm_usage_totals: dict | None = None
    tokens_total: int | None = None
    failure_diagnostics: dict[str, object] | None = None
    if success and not cache_hit and result_json:
        # v11: per-paper LLM spend is ``extraction.usage.totals`` (already
        # aggregated over every (label, provider, model) row).
        llm_usage_totals = ((result_json.get("extraction") or {}).get("usage") or {}).get(
            "totals"
        ) or None
        if llm_usage_totals:
            try:
                tokens_total = int(llm_usage_totals.get("total_tokens", 0) or 0)
            except (AttributeError, TypeError, ValueError):
                tokens_total = None
    elif not success and type(safe_diagnostics) is SafeLlmDiagnostics:
        failure_diagnostics = safe_diagnostics.to_dict()
        tokens_total = safe_diagnostics.total_tokens
    _metering_logger.info(
        json.dumps(
            {
                "event": "extract",
                "request_id": request_id,
                "job_id": job_id,
                "file_hash": file_hash,
                "filename": filename,
                "duration_ms": duration_ms,
                "cache_hit": cache_hit,
                "success": success,
                "error_kind": error_kind,
                "error_code": error_code,
                "llm_usage_totals": llm_usage_totals,
                "llm_tokens_total": tokens_total,
                "llm_failure_diagnostics": failure_diagnostics,
            }
        )
    )


def _emit_singleflight_metric(
    outcome: str,
    *,
    cache_key: str,
    settings: GlobalSettings,
) -> None:
    """Record distributed-flight outcomes without exposing document contents."""
    if not settings.metering.enabled:
        return
    _metering_logger.info(
        json.dumps(
            {
                "event": "cache_singleflight",
                "outcome": outcome,
                "cache_key": cache_key,
            }
        )
    )


_ERROR_KIND_TO_HTTP = {
    "input_validation": 400,
    "upstream_service": 502,
    "processing": 422,
    "model_override": 500,
    "unexpected": 500,
}

# Ends an outage's 422 message. Clients that predate the ``outage`` field
# match "temporarily unavailable" (``bibr.batch.remote.TRANSIENT_MARKERS``).
_OUTAGE_SUFFIX = "service temporarily unavailable"

# C0/C1 controls and the Unicode line separators: a caller-chosen file name
# carrying one (an MCP filename is any JSON string) splits or forges log lines.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _escape_controls(text: str) -> str:
    """*text* with each control character spelled as its escape (``\\n``, ``\\x1b``)."""
    return _CONTROL_CHARS_RE.sub(lambda match: repr(match.group())[1:-1], text)


#: What the refusal of a scan says to a client in place of the command-line
#: routes: a client cannot pass ``--ocr``, the operator chooses the route.
_SCAN_NEEDS_OCR_SERVER = (
    "an OCR route, which this server did not use: it read the PDF text layer only, and "
    "its operator chooses the route (OCR_BASE_URL points the server at an OCR server)"
)


def _scan_refusal_for_a_client(message: str) -> str:
    """The pipeline's ``scan_needs_ocr`` message without its command-line flags."""
    from bibr.ocr.registry import SCAN_NEEDS_OCR_ROUTES

    return message.replace(SCAN_NEEDS_OCR_ROUTES, _SCAN_NEEDS_OCR_SERVER)


def _client_processing_message(exc: ProcessingError) -> str:
    """What a client may read of a processing failure.

    Stages record a failure as ``f"... failed: {exc}"`` of whatever they
    caught, so its text can carry model-cache paths, library internals and
    upstream error text, and the pipeline chains the caught exception as the
    cause. Only a message with no exception beneath it is bibr's own words;
    any other becomes its stage and code, and the log keeps the text. That
    includes a ``ConfigurationError`` cause: it is written for the operator
    and names the server's model bundle paths.

    An outage says so in bibr's own words, which every ``bibr batch
    --serve-url`` release reads as a transient failure to run again.
    """
    # The invalid-output error chains its own filtered diagnostic.
    if exc.__cause__ is None or type(exc.safe_diagnostics) is SafeLlmDiagnostics:
        message = str(exc)
        if exc.error_code == "scan_needs_ocr":
            message = _scan_refusal_for_a_client(message)
    else:
        stage = f" in {exc.failed_stage}" if exc.failed_stage else ""
        code = f" ({exc.error_code})" if exc.error_code else ""
        message = f"Processing failed{stage}{code}"
    return f"{message}: {_OUTAGE_SUFFIX}" if exc.outage else message


# Per-request reference-strategy overrides accepted on the wire. Mirror the
# CLI (`--refs` / `--ref-seg`) and library (`chew(refs=, ref_seg=)`) choices so
# a caller can, e.g., request `refs=off` for a fast core-metadata-only pass or
# `refs=llm` for full-precision parsing without redeploying the server.
_VALID_REF_PARSE = frozenset({"ner", "llm", "llm-chunked", "ref-llm", "off"})
_VALID_REF_SEG = frozenset({"geom", "region", "llm", "crf"})
_VALID_MODE = frozenset({"standard", "xl", "auto"})

# Default in-flight LLM concurrency for serve. The library default
# (LLM_MAX_CONCURRENCY=0 = unlimited) suits CLI/cloud batch, but a single
# high-fan-out paper (many refs/sections parsed in parallel) can otherwise
# fire dozens of concurrent calls and self-induce provider 503 storms.
SERVE_DEFAULT_LLM_CONCURRENCY = 6


class _NullAsyncGate:
    """No-op async context manager used when the in-flight cap is disabled.

    A single shared instance is safe to enter concurrently — it holds no
    state — so ``predict`` can ``async with`` it without per-call allocation.
    """

    async def __aenter__(self) -> _NullAsyncGate:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


_NULL_GATE = _NullAsyncGate()


@dataclasses.dataclass
class _FlightEntry:
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    users: int = 0


class _KeyedAsyncLockPool:
    """Reference-counted per-key locks without an unbounded key registry."""

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._entries: dict[str, _FlightEntry] = {}

    @asynccontextmanager
    async def hold(self, key: str, *, deadline: float | None = None):
        """Hold *key*'s lock; waiting past *deadline* (``loop.time()``) raises TimeoutError."""
        async with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = _FlightEntry()
                self._entries[key] = entry
            entry.users += 1

        try:
            async with asyncio.timeout_at(deadline):
                await entry.lock.acquire()
            try:
                yield
            finally:
                entry.lock.release()
        finally:
            async with self._guard:
                entry.users -= 1
                if entry.users == 0 and self._entries.get(key) is entry:
                    self._entries.pop(key, None)


def _apply_serve_llm_concurrency_default(settings) -> bool:
    """Bound in-flight LLM requests for serve when the operator hasn't set
    ``LLM_MAX_CONCURRENCY``.

    Respects an explicit value (e.g. ``=1`` for a local single-device LLM
    server). Returns ``True`` when a default was applied.
    """
    if "max_concurrency" in settings.llm.model_fields_set:
        return False
    settings.llm.max_concurrency = SERVE_DEFAULT_LLM_CONCURRENCY
    return True


def _resolve_layout_device(device: str | None, *, use_gpu: bool | None) -> str | None:
    """Resolve the torch device string for the serve ``LayoutDetector``.

    The worker passes no device (``bibr.serve.worker`` never imports torch in
    the API process, so it cannot tell a GPU box from a CPU one), and a CPU or
    absent device is treated as "auto-detect", not "force CPU" — pinning
    PP-DocLayoutV3 to the CPU on a GPU box is the dramatically slower path:

    - ``use_gpu is False`` → ``"cpu"`` (force CPU on VRAM-tight, OCR-co-located
      boxes; mirrors ``SEGMENTER_USE_GPU``).
    - ``None``/``"auto"``/``"cpu"`` → ``None`` so the detector auto-detects via
      the shared ``cuda→mps→cpu`` ladder.
    - an explicit non-CPU device (e.g. ``"cuda:1"`` or ``"mps"``) is honored
      as-is.
    """
    if use_gpu is False:
        return "cpu"
    if device in (None, "auto", "cpu"):
        return None
    return device


def _release_llm_server(resources) -> None:
    """Sync teardown for weakref.finalize — releases vllm-mlx if running."""
    try:
        resources.shutdown_llm_server()
    except Exception:  # noqa: BLE001, S110  # finalizers must not raise
        pass


def _raise_for_required_classifier_failure(statuses) -> None:
    from bibr.pipeline.classifier_resources import ClassifierState

    failures = [
        f"{name}: {status.error or 'load failed'}"
        for name, status in statuses.items()
        if status.state is ClassifierState.FAILED_REQUIRED
    ]
    if failures:
        raise RuntimeError("Required classifier startup failed: " + "; ".join(failures))


class BibrPipelineAPI:
    """Full bibr extraction pipeline, run by the ``bibr serve`` inference worker.

    ``bibr.serve.worker`` pickles it into the spawned worker, calls
    :meth:`setup` once there, then ``decode_request`` → ``predict`` →
    ``encode_response`` for each descriptor; an ``HTTPException`` from any of
    them is the client's status and detail.

    Consumes disk-backed upload descriptors produced by ``bibr.serve.ingress``.
    HTTP multipart parsing remains owned by the public ingress layer. Descriptor
    fields include:
      - ``upload_id`` (required): opaque owned-file identifier
      - ``filename`` / ``size`` / ``sha256`` (required): verified upload metadata
      - ``start_page`` (optional int, 0-indexed inclusive)
      - ``end_page``   (optional int, 0-indexed inclusive)
      - ``include_figures`` (optional bool, default false)
      - ``include_regions`` (optional bool, default false): emit the
        ``extraction.regions`` layout debug payload; off by default since standard
        consumers (Metacheck) don't read it.
      - ``include_region_meta`` (optional bool, default false): emit
        ``extraction.text_regions``, the page, box, font and region type of each
        text row (what a viewer needs to point at the source PDF); off by
        default, since it adds about a fifth to the output.
      - ``crossref`` (optional bool): run Crossref/resolver reference
        enrichment for this request (``true``) or skip it (``false``);
        absent → the server-side CROSSREF_ENRICH setting, which is off by
        default. The response cache keys on the effective value, so an
        enriched and an unenriched result never collide.
      - ``consolidate`` (optional, ``fill``/``replace``): merge accepted
        bib_match data into bib rows (absent → server-side
        CROSSREF_CONSOLIDATE setting; no per-request 'off' override)
      - ``refs`` (optional, ``ner``/``llm``/``llm-chunked``/``ref-llm``/``off``): per-request
        reference parse strategy (absent → server-side REF_PARSE_STRATEGY).
        ``off`` skips reference extraction entirely for a fast core-metadata pass.
      - ``ref_seg`` (optional, ``geom``/``region``/``llm``/``crf``): per-request
        reference segmentation strategy (absent → server-side REF_SEG_STRATEGY).
      - ``mode`` (optional, ``standard``/``xl``/``auto``): run this request without
        any LLM call (``standard``) or with the configured one (``xl``); absent or
        ``auto`` → the deployment's mode (PIPELINE_MODE, which defaults to
        ``standard``). Legacy aliases ``lite``/``fast`` → ``standard`` and
        ``full`` → ``xl`` are accepted. The response cache keys on the effective mode.
    """

    def __init__(
        self,
        *,
        upload_root: str | Path,
        settings: GlobalSettings | None = None,
    ) -> None:
        self._settings = snapshot_settings(settings)
        self._upload_root = str(upload_root)

    def setup(self, device: str) -> None:
        import httpx

        # This runs in the spawned inference worker, a fresh interpreter with no
        # logging configured: give it the serve sink and the metering sink.
        configure_worker_logging(self._settings)

        from bibr.utils.native import format_status as _native_format_status

        native_level, native_msg = _native_format_status()
        if native_level == "ok":
            logger.info("%s", native_msg)
        else:
            logger.warning("%s", native_msg)

        from bibr.serve.deployments.layout import LayoutDetector
        from bibr.serve.deployments.segmenter import SentenceSegmenter
        from bibr.serve.pipeline import SERVE_HTTP_BACKEND, ServePipeline, serve_ocr_route
        from bibr.utils.circuit_breaker import AsyncCircuitBreaker

        # Bound LLM concurrency for serve unless the operator set it explicitly
        # — unbounded fan-out on a big paper self-induces provider 503 storms.
        if _apply_serve_llm_concurrency_default(self._settings):
            logger.info(
                "LLM concurrency defaulted to %d for serve (override with LLM_MAX_CONCURRENCY)",
                SERVE_DEFAULT_LLM_CONCURRENCY,
            )

        # Cap concurrent in-flight pipeline runs per worker (0 = unlimited) so an
        # upload flood can't exhaust host RAM with page images. GPU peak is
        # bounded separately by the layout/segmenter GpuBatcher.
        n_inflight = self._settings.pipeline.max_inflight_requests
        self._inflight_sem = asyncio.Semaphore(n_inflight) if n_inflight > 0 else None

        # The API process cannot tell the device (it never imports torch), so
        # the layout model auto-detects it here in the worker (see
        # _resolve_layout_device); LAYOUT_USE_GPU=false forces CPU.
        layout_device = _resolve_layout_device(device, use_gpu=self._settings.layout.use_gpu)
        # When both layout and segmenter run on CPU, construct their ORT
        # sessions concurrently to shave seconds off worker startup.
        from bibr.utils.onnx_providers import cuda_provider_available

        has_cuda = cuda_provider_available()
        layout_on_cpu = layout_device == "cpu" or (layout_device is None and not has_cuda)
        seg_on_cpu = self._settings.SEGMENTER_USE_GPU is False or not has_cuda
        if layout_on_cpu and seg_on_cpu:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="serve-init") as init_pool:
                layout_fut = init_pool.submit(
                    LayoutDetector, device=layout_device, settings=self._settings
                )
                seg_fut = init_pool.submit(
                    SentenceSegmenter,
                    use_gpu=self._settings.SEGMENTER_USE_GPU,
                    settings=self._settings,
                )
                self.layout = layout_fut.result()
                self.segmenter = seg_fut.result()
        else:
            self.layout = LayoutDetector(device=layout_device, settings=self._settings)
            # Segmenter auto-detects the GPU (SEGMENTER_USE_GPU=None). CPU
            # segmentation is the dominant cost on large papers (~197s vs ~0.7s on
            # GPU); set SEGMENTER_USE_GPU=false to force CPU on VRAM-tight boxes.
            self.segmenter = SentenceSegmenter(
                use_gpu=self._settings.SEGMENTER_USE_GPU,
                settings=self._settings,
            )

        self._ocr_breaker = AsyncCircuitBreaker(
            failure_threshold=self._settings.cb.failure_threshold,
            reset_timeout=self._settings.cb.reset_timeout_seconds,
            name="ocr",
            failure_dedup_window=self._settings.cb.failure_dedup_window,
        )
        # Genuinely server-wide: bibr serve pins one inference worker, so this
        # semaphore is the only gate between the process and the OCR endpoint.
        self._ocr_sem = asyncio.Semaphore(self._settings.ocr.max_concurrent_regions)
        self.ocr_base_url = self._settings.OCR_BASE_URL.rstrip("/")

        # A deployment on the text-layer route contacts no OCR server, so
        # whatever OCR_BASE_URL holds there is neither validated nor opened.
        self._http_client: httpx.AsyncClient | None = None
        if serve_ocr_route(self._settings) == SERVE_HTTP_BACKEND:
            from bibr.ocr.http_security import ocr_request_headers

            ocr_headers = ocr_request_headers(
                self.ocr_base_url,
                self._settings.ocr.api_key,
                allow_insecure_http=self._settings.ocr.allow_insecure_http,
            )

            ocr_max = max(1, int(self._settings.ocr.max_concurrent_regions))
            self._http_client = httpx.AsyncClient(
                headers=ocr_headers,
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=float(self._settings.ocr.request_timeout),
                    write=30.0,
                    pool=10.0,
                ),
                http2=True,
                limits=httpx.Limits(
                    max_connections=max(100, ocr_max * 2),
                    max_keepalive_connections=max(50, ocr_max),
                    keepalive_expiry=30.0,
                ),
            )

        # Build the pipeline once per worker. Per-request fields (start_page /
        # end_page / include_figures) ride along on a fresh RunConfig in
        # ``predict``, not in the pipeline itself.
        self._pipeline = ServePipeline(
            layout=self.layout,
            segmenter=self.segmenter,
            http_client=self._http_client,
            ocr_base_url=self.ocr_base_url,
            ocr_sem_global=self._ocr_sem,
            ocr_breaker=self._ocr_breaker,
            ocr_profile=self._settings.ocr.profile,
            settings=self._settings,
        )
        # setup runs before the worker accepts requests. Loading here
        # verifies baked artifacts and prevents first-request downloads.
        classifier_start = self._pipeline._resources.start_classifiers()
        if asyncio.iscoroutine(classifier_start):
            asyncio.run(classifier_start)
        raise_if_gpu_lost()
        _raise_for_required_classifier_failure(self._pipeline._resources.classifiers.status())

        import os

        if type(self._pipeline).__name__ == "ServePipeline":
            from bibr.ocr.pdfium_pool import start_pdfium_pool

            start_pdfium_pool()
            if os.environ.get("BIBR_SERVE_PRELOAD_STANDARD", "1").strip().lower() not in {
                "0",
                "false",
                "no",
                "off",
            }:
                preload_fn = getattr(self._pipeline._resources, "preload_standard_models", None)
                if callable(preload_fn):
                    preload_fn(
                        config=self._pipeline._config,
                        text_layer_route=(self._pipeline.ocr_route == "text-layer"),
                    )

        raise_if_gpu_lost()
        self._cache: ResponseCache | None = None
        self._cache_inited = False
        self._cache_flights = _KeyedAsyncLockPool()

        # Best-effort cleanup of the long-lived vllm-mlx subprocess on worker
        # exit. This runs at GC or interpreter shutdown via weakref.finalize.
        # Async resources (httpx, OCR HTTP client) are reclaimed by OS process
        # exit — there's no reliable way to await them from a finalizer.
        self._finalizer = weakref.finalize(
            self,
            _release_llm_server,
            self._pipeline._resources,
        )

        if self._pipeline.ocr_route == "text-layer":
            logger.info(
                "BibrPipelineAPI ready (text-layer route: PDFs are read from their own text, "
                "no OCR server is contacted, a scanned PDF is refused)"
            )
        else:
            logger.info(
                "BibrPipelineAPI ready (ocr via HTTP at %s, OCR sem=%d)",
                self.ocr_base_url,
                self._settings.ocr.max_concurrent_regions,
            )

    def _ensure_cache(self) -> None:
        if self._cache_inited:
            return
        self._cache_inited = True
        try:
            from bibr.cache import ResponseCache

            if self._settings.cache.enabled and self._settings.redis.url:
                from bibr.config import cache_namespace

                self._cache = ResponseCache(
                    redis_url=self._settings.redis.url,
                    ttl_seconds=self._settings.cache.ttl_seconds,
                    connect_timeout=self._settings.redis.connect_timeout_seconds,
                    socket_timeout=self._settings.redis.socket_timeout_seconds,
                    # Code hash + behavior fingerprint: a config change (model,
                    # ref strategy, enrichment mode...) invalidates the cache
                    # the same way a code change does.
                    prefix=cache_namespace(self._settings),
                )
                if self._settings.cache.ttl_seconds > 0:
                    logger.info(
                        "Response cache enabled (TTL=%ds)",
                        self._settings.cache.ttl_seconds,
                    )
                else:
                    logger.info("Response cache enabled (no expiry)")
        except Exception as e:
            logger.warning("Response cache not available: %s", e)

    async def decode_request(self, request: dict) -> dict:
        """Consume a verified private upload descriptor into pipeline inputs."""
        try:
            content, content_hash = await asyncio.to_thread(
                consume_upload_descriptor,
                self._upload_root,
                request,
                max_size=self._settings.pipeline.max_file_size,
            )
        except UploadIntegrityError:
            raise HTTPException(status_code=500, detail="Upload handoff failed") from None

        companion_pdf_bytes: bytes | None = None
        companion_pdf_hash: str | None = None
        if request.get("companion_upload_id") is not None:
            comp_desc = {
                "upload_id": request.get("companion_upload_id"),
                "filename": request.get("companion_filename") or "companion.pdf",
                "size": request.get("companion_size"),
                "sha256": request.get("companion_sha256"),
            }
            try:
                companion_content, companion_pdf_hash = await asyncio.to_thread(
                    consume_upload_descriptor,
                    self._upload_root,
                    comp_desc,
                    max_size=self._settings.pipeline.max_file_size,
                )
            except UploadIntegrityError:
                raise HTTPException(status_code=500, detail="Upload handoff failed") from None
            if len(content) + len(companion_content) > self._settings.pipeline.max_file_size:
                raise HTTPException(status_code=413, detail="Combined upload too large")
            companion_pdf_bytes = companion_content

        # Bound the descriptor filename before it reaches metering/logs (audit
        # L5); 255 matches the common filesystem limit. Task 2 validates
        # descriptor filename shape; this remains a defensive normalization.
        # Control characters are escaped here, not at each stage's log line,
        # so no caller-chosen name splits a log line anywhere downstream.
        filename = _escape_controls(str(request.get("filename") or ""))[:255]
        if not filename:
            raise HTTPException(status_code=400, detail="Filename required")

        def _opt_int(name: str, v):
            if v is None or v == "":
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"{name} must be an integer") from None

        start_page = _opt_int("start_page", request.get("start_page"))
        end_page = _opt_int("end_page", request.get("end_page"))
        if start_page is not None and start_page < 0:
            raise HTTPException(status_code=400, detail="start_page must be >= 0")
        if end_page is not None and end_page < 0:
            raise HTTPException(status_code=400, detail="end_page must be >= 0")
        if start_page is not None and end_page is not None and start_page > end_page:
            raise HTTPException(
                status_code=400,
                detail=f"start_page ({start_page}) must be <= end_page ({end_page})",
            )

        def _opt_bool(name: str, v: object) -> bool:
            normalized = str(v).lower()
            if normalized in ("true", "1", "yes"):
                return True
            if normalized in ("false", "0", "no"):
                return False
            raise HTTPException(
                status_code=400,
                detail=f"{name} must be a boolean (true/false, 1/0, yes/no)",
            )

        include_figures = _opt_bool("include_figures", request.get("include_figures", "false"))
        include_regions = _opt_bool("include_regions", request.get("include_regions", "false"))
        include_region_meta = _opt_bool(
            "include_region_meta", request.get("include_region_meta", "false")
        )
        include_diagnostics = _opt_bool(
            "include_diagnostics", request.get("include_diagnostics", "false")
        )
        # Tri-state: absent/empty → None (defer to CROSSREF_ENRICH at run time).
        crossref_raw = request.get("crossref")
        crossref = None if crossref_raw in (None, "") else _opt_bool("crossref", crossref_raw)

        consolidate = request.get("consolidate")
        if consolidate in (None, ""):
            consolidate = None
        else:
            consolidate = str(consolidate).lower()
            if consolidate not in ("fill", "replace"):
                raise HTTPException(
                    status_code=400, detail="consolidate must be 'fill' or 'replace'"
                )

        refs = self._opt_choice(
            request.get("refs"),
            _VALID_REF_PARSE,
            "refs must be one of: " + ", ".join(sorted(_VALID_REF_PARSE)),
        )
        ref_seg = self._opt_choice(
            request.get("ref_seg"),
            _VALID_REF_SEG,
            "ref_seg must be one of: " + ", ".join(sorted(_VALID_REF_SEG)),
        )

        from bibr.run_mode import normalize_mode

        raw_mode = request.get("mode")
        if isinstance(raw_mode, str):
            raw_mode = normalize_mode(raw_mode)
        mode = self._opt_choice(
            raw_mode,
            _VALID_MODE,
            "mode must be one of: " + ", ".join(sorted(_VALID_MODE)),
        )
        if mode == "auto":
            mode = None  # follow the deployment, as an absent field does

        return {
            "filename": filename,
            "content": content,
            "content_hash": content_hash,
            "companion_pdf_bytes": companion_pdf_bytes,
            "companion_pdf_hash": companion_pdf_hash,
            "start_page": start_page,
            "end_page": end_page,
            "include_figures": include_figures,
            "include_regions": include_regions,
            "include_region_meta": include_region_meta,
            "include_diagnostics": include_diagnostics,
            "crossref": crossref,
            "consolidate": consolidate,
            "refs": refs,
            "ref_seg": ref_seg,
            "mode": mode,
            "request_id": _link_id(request.get("request_id")),
            "job_id": _link_id(request.get("job_id")),
        }

    @staticmethod
    def _opt_choice(value: object, valid: frozenset[str], error: str) -> str | None:
        """Lower-case + validate an optional enum form field. Absent → None."""
        if value in (None, ""):
            return None
        normalized = str(value).lower()
        if normalized not in valid:
            raise HTTPException(status_code=400, detail=error)
        return normalized

    def _request_config(self, inputs: dict) -> RunConfig:
        """Resolve the request once, before cache lookup or waiting for another worker."""
        deployment = self._pipeline._config
        base = dataclasses.replace(
            deployment,
            mode=self._effective_mode(inputs.get("mode")),
            ref_seg_strategy=inputs.get("ref_seg") or deployment.ref_seg_strategy,
            ref_parse_strategy=inputs.get("refs") or deployment.ref_parse_strategy,
        )
        settings = base.effective_settings(self._settings)
        ref_seg, refs = base.reference_strategies(settings)
        figures = inputs["include_figures"]
        crossref = inputs.get("crossref")
        return dataclasses.replace(
            base,
            start_page=inputs["start_page"],
            end_page=inputs["end_page"],
            include_figures=settings.FIGURE_IMAGES if figures is None else figures,
            include_regions=inputs["include_regions"],
            include_region_meta=bool(inputs.get("include_region_meta", False)),
            include_diagnostics=bool(inputs.get("include_diagnostics", False)),
            consolidate=inputs["consolidate"] or settings.crossref.consolidate,
            crossref=base.crossref if crossref is None else crossref,
            ref_seg_strategy=cast("RefSegStrategy", ref_seg),
            ref_parse_strategy=cast("RefParseStrategy", refs),
        )

    async def predict(self, inputs: dict) -> dict:
        # A concurrent local inference can fail while this request waits for
        # a cache hit, a lease or a slot. Check every return, including timeouts.
        raise_if_gpu_lost()
        try:
            return await self._predict(inputs)
        finally:
            raise_if_gpu_lost()

    async def _predict(self, inputs: dict) -> dict:
        self._ensure_cache()
        # PIPELINE_TIMEOUT bounds the whole request: the waits for an
        # identical extraction and for an in-flight slot count against it as
        # well as the run, or each wait could take the full timeout again.
        deadline = asyncio.get_running_loop().time() + self._settings.pipeline.timeout

        filename = inputs["filename"]
        config = self._request_config(inputs)

        # decode_request computes this while streaming. Direct embedders that
        # bypass decode retain a compatibility fallback.
        digest: str | None = inputs.get("content_hash")
        if digest is None:
            import hashlib

            digest = (await asyncio.to_thread(hashlib.sha256, inputs["content"])).hexdigest()
        file_hash = digest[:16]
        # The cache is shared by every caller, so it is keyed on the full
        # SHA-256: 64 bits can be collided on purpose, and the colliding upload
        # would then be answered with the first one's extraction. The extension
        # picks the parser, so the same bytes as .html and .xml are two results.
        from bibr.input.supported_files import file_extension_of

        companion_pdf_hash: str | None = inputs.get("companion_pdf_hash")
        if companion_pdf_hash is None and inputs.get("companion_pdf_bytes") is not None:
            import hashlib

            companion_pdf_hash = (
                await asyncio.to_thread(hashlib.sha256, inputs["companion_pdf_bytes"])
            ).hexdigest()

        cache_key = self._cache_key(
            digest,
            config.start_page,
            config.end_page,
            bool(config.include_figures),
            config.include_regions,
            config.consolidate,
            refs=config.ref_parse_strategy,
            ref_seg=config.ref_seg_strategy,
            crossref=config.enrichment_enabled(self._settings),
            input_format=file_extension_of(filename),
            include_region_meta=config.include_region_meta,
            include_diagnostics=config.include_diagnostics,
            mode=config.mode,
            ocr_route=getattr(self._pipeline, "ocr_route", None),
            companion_pdf_hash=companion_pdf_hash,
        )

        async def run_pipeline() -> dict:
            return await self._run_pipeline(
                inputs, config=config, file_hash=file_hash, cache_key=cache_key, deadline=deadline
            )

        if not self._cache:
            return await run_pipeline()

        cache_start = time.perf_counter()
        allow_raw_hit = bool(inputs.get("_release_content"))
        cached_response = await self._read_cached_response(
            cache_key,
            file_hash=file_hash,
            filename=filename,
            started_at=cache_start,
            request_id=inputs.get("request_id"),
            job_id=inputs.get("job_id"),
            allow_raw_hit=allow_raw_hit,
        )
        if cached_response is not None:
            return cached_response

        # Coalesce only identical misses. The second lookup after acquiring the
        # key lock lets waiters consume the first request's newly cached result;
        # unrelated keys retain full concurrency. Entries are reference-counted
        # and removed after the final waiter, bounding registry memory.
        flights = getattr(self, "_cache_flights", None)
        if flights is None:  # compatibility for tests/embedders that bypass setup()
            flights = _KeyedAsyncLockPool()
            self._cache_flights = flights
        try:
            async with flights.hold(cache_key, deadline=deadline):
                cached_response = await self._read_cached_response(
                    cache_key,
                    file_hash=file_hash,
                    filename=filename,
                    started_at=cache_start,
                    request_id=inputs.get("request_id"),
                    job_id=inputs.get("job_id"),
                    allow_raw_hit=allow_raw_hit,
                )
                if cached_response is not None:
                    return cached_response
                return await self._run_distributed_singleflight(
                    inputs,
                    run_pipeline=run_pipeline,
                    file_hash=file_hash,
                    cache_key=cache_key,
                    filename=filename,
                    started_at=cache_start,
                    deadline=deadline,
                )
        except TimeoutError:
            # Only the wait for the key lock raises it: _run_pipeline answers
            # its own expiry with the 504.
            raise self._timed_out(inputs, file_hash=file_hash, started_at=cache_start) from None

    async def _run_distributed_singleflight(
        self,
        inputs: dict,
        *,
        run_pipeline: Callable[[], Awaitable[dict]],
        file_hash: str,
        cache_key: str,
        filename: str,
        started_at: float,
        deadline: float,
    ) -> dict:
        """Coordinate cache misses across workers while remaining fail-open."""
        if not self._settings.cache.distributed_singleflight:
            _emit_singleflight_metric(
                "disabled",
                cache_key=cache_key,
                settings=self._settings,
            )
            return await run_pipeline()

        assert self._cache is not None  # predict() returns early without a cache
        try:
            lease = await asyncio.wait_for(
                self._cache.try_acquire_lease(
                    cache_key,
                    ttl_seconds=self._settings.cache.singleflight_lease_ttl_seconds,
                ),
                timeout=self._settings.cache.operation_timeout_seconds,
            )
        except Exception:
            logger.warning(
                "Distributed cache lease unavailable; extracting normally", exc_info=True
            )
            _emit_singleflight_metric(
                "redis_error_fallback",
                cache_key=cache_key,
                settings=self._settings,
            )
            return await run_pipeline()

        if lease is not None:
            _emit_singleflight_metric(
                "owner",
                cache_key=cache_key,
                settings=self._settings,
            )
            renew_task = asyncio.create_task(self._renew_cache_lease(lease, cache_key))
            try:
                return await run_pipeline()
            finally:
                renew_task.cancel()
                await asyncio.gather(renew_task, return_exceptions=True)
                try:
                    await asyncio.wait_for(
                        lease.release(),
                        timeout=self._settings.cache.operation_timeout_seconds,
                    )
                except Exception:
                    logger.warning("Failed to release distributed cache lease", exc_info=True)

        # A real extraction runs up to PIPELINE_TIMEOUT, so a waiter that
        # gives up after the flat singleflight_wait_seconds almost always pays
        # the wait AND a duplicate extraction. Unless the operator set an
        # explicit wait, the budget follows the pipeline timeout; either way
        # the wait ends at this request's own deadline. The owner's lease
        # (renewed every 30 s against a 120 s TTL) is the liveness signal, and
        # its disappearance means the owner died without publishing — take
        # over at once instead of waiting out the budget.
        if "singleflight_wait_seconds" in self._settings.cache.model_fields_set:
            wait_budget = self._settings.cache.singleflight_wait_seconds
        else:
            wait_budget = float(self._settings.pipeline.timeout)
        loop = asyncio.get_running_loop()
        wait_until = min(loop.time() + wait_budget, deadline)
        base_poll = max(0.01, self._settings.cache.singleflight_poll_interval_ms / 1000)
        max_poll = max(base_poll, 0.5)
        poll_seconds = base_poll
        has_pipelined = callable(getattr(self._cache, "get_and_lease_alive", None))
        while loop.time() < wait_until:
            await asyncio.sleep(min(poll_seconds, max(0.0, wait_until - loop.time())))
            poll_seconds = min(max_poll, poll_seconds * 1.5)
            if has_pipelined:
                try:
                    raw_cached, lease_alive = await asyncio.wait_for(
                        self._cache.get_and_lease_alive(cache_key),
                        timeout=self._settings.cache.operation_timeout_seconds,
                    )
                except Exception:
                    logger.warning(
                        "Distributed cache wait failed; extracting normally", exc_info=True
                    )
                    _emit_singleflight_metric(
                        "redis_error_fallback",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return await run_pipeline()
                if raw_cached:
                    cached_response = await self._decode_cached_response(
                        cache_key,
                        raw_cached,
                        file_hash=file_hash,
                        filename=filename,
                        started_at=started_at,
                        request_id=inputs.get("request_id"),
                        job_id=inputs.get("job_id"),
                        allow_raw_hit=bool(inputs.get("_release_content")),
                    )
                    if cached_response is not None:
                        _emit_singleflight_metric(
                            "waiter_hit",
                            cache_key=cache_key,
                            settings=self._settings,
                        )
                        return cached_response
            else:
                try:
                    cached_response = await self._read_cached_response(
                        cache_key,
                        file_hash=file_hash,
                        filename=filename,
                        started_at=started_at,
                        request_id=inputs.get("request_id"),
                        job_id=inputs.get("job_id"),
                    )
                except Exception:
                    logger.warning(
                        "Distributed cache wait failed; extracting normally", exc_info=True
                    )
                    _emit_singleflight_metric(
                        "redis_error_fallback",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return await run_pipeline()
                if cached_response is not None:
                    _emit_singleflight_metric(
                        "waiter_hit",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return cached_response
                try:
                    lease_alive = await asyncio.wait_for(
                        self._cache.lease_alive(cache_key),
                        timeout=self._settings.cache.operation_timeout_seconds,
                    )
                except Exception:
                    logger.warning(
                        "Distributed cache lease check failed; extracting normally", exc_info=True
                    )
                    _emit_singleflight_metric(
                        "redis_error_fallback",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return await run_pipeline()
            if not lease_alive:
                # The owner's publish and lease release may both have landed
                # between this poll's cache read and the lease check — re-read
                # once before falling back, or a result already in Redis pays
                # for a duplicate extraction.
                try:
                    cached_response = await self._read_cached_response(
                        cache_key,
                        file_hash=file_hash,
                        filename=filename,
                        started_at=started_at,
                        request_id=inputs.get("request_id"),
                        job_id=inputs.get("job_id"),
                    )
                except Exception:
                    logger.warning(
                        "Distributed cache wait failed; extracting normally", exc_info=True
                    )
                    _emit_singleflight_metric(
                        "redis_error_fallback",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return await run_pipeline()
                if cached_response is not None:
                    _emit_singleflight_metric(
                        "waiter_hit",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return cached_response
                # Only one waiter takes over: the lease acquisition is atomic,
                # so losers keep polling for the winner's result instead of
                # every waiter extracting at once.
                try:
                    takeover = await asyncio.wait_for(
                        self._cache.try_acquire_lease(
                            cache_key,
                            ttl_seconds=self._settings.cache.singleflight_lease_ttl_seconds,
                        ),
                        timeout=self._settings.cache.operation_timeout_seconds,
                    )
                except Exception:
                    logger.warning(
                        "Distributed cache lease takeover failed; extracting normally",
                        exc_info=True,
                    )
                    _emit_singleflight_metric(
                        "redis_error_fallback",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return await run_pipeline()
                if takeover is None:
                    continue
                _emit_singleflight_metric(
                    "owner_gone_fallback",
                    cache_key=cache_key,
                    settings=self._settings,
                )
                renew_task = asyncio.create_task(self._renew_cache_lease(takeover, cache_key))
                try:
                    return await run_pipeline()
                finally:
                    renew_task.cancel()
                    await asyncio.gather(renew_task, return_exceptions=True)
                    try:
                        await asyncio.wait_for(
                            takeover.release(),
                            timeout=self._settings.cache.operation_timeout_seconds,
                        )
                    except Exception:
                        logger.warning("Failed to release distributed cache lease", exc_info=True)

        if loop.time() >= deadline:
            # The request's own time ran out waiting: no fallback extraction.
            raise self._timed_out(inputs, file_hash=file_hash, started_at=started_at)
        _emit_singleflight_metric(
            "timeout_fallback",
            cache_key=cache_key,
            settings=self._settings,
        )
        return await run_pipeline()

    async def _renew_cache_lease(self, lease, cache_key: str) -> None:
        """Keep an owned lease alive; losing it never cancels extraction."""
        interval = self._settings.cache.singleflight_renew_interval_seconds
        while True:
            await asyncio.sleep(interval)
            try:
                if not await lease.renew():
                    _emit_singleflight_metric(
                        "lease_lost",
                        cache_key=cache_key,
                        settings=self._settings,
                    )
                    return
            except Exception:
                logger.warning("Failed to renew distributed cache lease", exc_info=True)
                _emit_singleflight_metric(
                    "lease_lost",
                    cache_key=cache_key,
                    settings=self._settings,
                )
                return

    async def _bounded_cache_call(self, operation, *, what: str):
        """Run one cache coroutine under ``CACHE_OPERATION_TIMEOUT_SECONDS``.

        The Redis client already carries socket timeouts; this is the second
        fence, so a misconfigured or wedged connection pool degrades to a cache
        miss instead of holding the request (and its admission slot) forever.
        """
        timeout = self._settings.cache.operation_timeout_seconds
        try:
            return await asyncio.wait_for(operation, timeout=timeout)
        except TimeoutError:
            logger.warning(
                "Response cache %s took longer than %.1fs; continuing without the cache",
                what,
                timeout,
            )
            return None

    async def _decode_cached_response(
        self,
        cache_key: str,
        cached: bytes | str,
        *,
        file_hash: str,
        filename: str,
        started_at: float,
        request_id: str | None = None,
        job_id: str | None = None,
        allow_raw_hit: bool = False,
    ) -> dict | None:
        import gzip

        from bibr.utils.compression import is_zstd, zstd_compress, zstd_decompress
        from bibr.utils.json_fast import dumps_bytes, loads_bytes

        assert self._cache is not None
        # Fast zero-decompress cache envelope ``BZ1\n[filename, raw_size]\n<zstd_bytes>``.
        # When called from the serve worker (``allow_raw_hit=True``) and the filename
        # matches, forward the stored Zstd bytes directly over IPC with zero decompression,
        # zero JSON parsing, and zero recompression.
        if isinstance(cached, (bytes, bytearray)) and cached.startswith(b"BZ1\n"):
            header_end = cached.find(b"\n", 4)
            if header_end > 4:
                try:
                    cached_name, cached_raw_size = json.loads(bytes(cached[4:header_end]))
                    zstd_body = bytes(cached[header_end + 1 :])
                    if (
                        allow_raw_hit
                        and isinstance(cached_name, str)
                        and cached_name == filename
                        and is_zstd(zstd_body)
                    ):
                        _emit_extract_metric(
                            file_hash=file_hash,
                            filename=filename,
                            duration_ms=int((time.perf_counter() - started_at) * 1000),
                            cache_hit=True,
                            success=True,
                            error_kind=None,
                            result_json=None,
                            settings=self._settings,
                            request_id=request_id,
                            job_id=job_id,
                        )
                        return {
                            "success": True,
                            "paper_json": None,
                            "error": None,
                            "error_kind": None,
                            "_encoded_zstd": zstd_body,
                            "_encoded_size": (
                                int(cached_raw_size) if isinstance(cached_raw_size, int) else None
                            ),
                        }
                    # Different filename or direct Python caller expecting paper_json:
                    # strip envelope and decode below.
                    cached = zstd_body
                except (ValueError, TypeError):
                    logger.warning(
                        "Corrupt BZ1 response cache entry %s; deleting", cache_key, exc_info=True
                    )
                    await self._bounded_cache_call(self._cache.delete(cache_key), what="delete")
                    return None

        def _parse(raw: bytes | str) -> tuple[object, bytes | None, bytes | None]:
            raw_bytes: bytes | None = None
            zstd_reuse: bytes | None = None
            if isinstance(raw, bytes | bytearray):
                raw_b = bytes(raw)
                if is_zstd(raw_b):
                    raw_bytes = zstd_decompress(raw_b)
                    zstd_reuse = raw_b
                elif len(raw_b) >= 2 and raw_b[0] == 0x1F and raw_b[1] == 0x8B:
                    raw_bytes = gzip.decompress(raw_b)
                else:
                    raw_bytes = raw_b
                return loads_bytes(raw_bytes), raw_bytes, zstd_reuse
            return loads_bytes(raw), None, None

        # Decompress + deserialize off-loop: a multi-MB payload shouldn't stall
        # other in-flight requests on the worker's event loop.
        try:
            paper_json, raw_json_bytes, zstd_bytes = await asyncio.to_thread(_parse, cached)
            if not isinstance(paper_json, dict):
                raise ValueError("Expected a paper JSON object")
        except (ValueError, UnicodeDecodeError, TypeError, OSError):
            logger.warning("Corrupt response cache entry %s; deleting", cache_key, exc_info=True)
            await self._bounded_cache_call(self._cache.delete(cache_key), what="delete")
            return None
        # v11+: the input artifact's identity lives at the root ``source`` block.
        # When the cached filename already matches, preserve raw/zstd bytes so
        # worker.py skips re-serialization completely.
        source = paper_json.get("source")
        encoded_reuse: bytes | None = raw_json_bytes
        zstd_reuse: bytes | None = zstd_bytes
        if isinstance(source, dict) and source.get("file_name") != filename:
            source["file_name"] = filename
            encoded_reuse = None
            zstd_reuse = None
            if allow_raw_hit:

                def _repack() -> tuple[bytes, bytes]:
                    raw_out = dumps_bytes(paper_json, allow_nan=False)
                    return raw_out, zstd_compress(raw_out, level=3)

                encoded_reuse, zstd_reuse = await asyncio.to_thread(_repack)
        _emit_extract_metric(
            file_hash=file_hash,
            filename=filename,
            duration_ms=int((time.perf_counter() - started_at) * 1000),
            cache_hit=True,
            success=True,
            error_kind=None,
            result_json=paper_json,
            settings=self._settings,
            request_id=request_id,
            job_id=job_id,
        )
        out: dict[str, object] = {
            "success": True,
            "paper_json": paper_json,
            "error": None,
            "error_kind": None,
        }
        if zstd_reuse is not None:
            out["_encoded_zstd"] = zstd_reuse
            out["_encoded_size"] = len(encoded_reuse) if encoded_reuse is not None else None
        if encoded_reuse is not None:
            out["_encoded_json"] = encoded_reuse
        return out

    async def _read_cached_response(
        self,
        cache_key: str,
        *,
        file_hash: str,
        filename: str,
        started_at: float,
        request_id: str | None = None,
        job_id: str | None = None,
        allow_raw_hit: bool = False,
    ) -> dict | None:
        assert self._cache is not None
        cached = await self._bounded_cache_call(self._cache.get(cache_key), what="get")
        if not cached:
            return None
        return await self._decode_cached_response(
            cache_key,
            cached,
            file_hash=file_hash,
            filename=filename,
            started_at=started_at,
            request_id=request_id,
            job_id=job_id,
            allow_raw_hit=allow_raw_hit,
        )

    def _timed_out(self, inputs: dict, *, file_hash: str, started_at: float) -> HTTPException:
        """Record a request that ran out of PIPELINE_TIMEOUT; return the 504 to raise."""
        _emit_extract_metric(
            file_hash=file_hash,
            filename=inputs["filename"],
            duration_ms=int((time.perf_counter() - started_at) * 1000),
            cache_hit=False,
            success=False,
            error_kind="timeout",
            result_json=None,
            settings=self._settings,
            request_id=inputs.get("request_id"),
            job_id=inputs.get("job_id"),
        )
        return HTTPException(status_code=504, detail="Pipeline processing timed out")

    async def _run_pipeline(
        self,
        inputs: dict,
        *,
        config: RunConfig,
        file_hash: str,
        cache_key: str,
        deadline: float,
    ) -> dict:
        filename = inputs["filename"]

        # Gate entry into the expensive pipeline run. The async loop dispatches
        # unbounded concurrent predicts per worker; without this, a flood of
        # uploads would all render page images at once and exhaust host RAM.
        # The slot is released as soon as process_file returns (cache write +
        # encode happen outside the gate).
        inflight_sem = getattr(self, "_inflight_sem", None)
        gate = inflight_sem if inflight_sem is not None else _NULL_GATE
        process_kwargs = {
            "paper_id": file_hash,
            "content": inputs["content"],
            "config": config,
        }
        if inputs.get("content_hash") is not None:
            process_kwargs["content_hash"] = inputs["content_hash"]
        if inputs.get("companion_pdf_bytes") is not None:
            process_kwargs["companion_pdf_bytes"] = inputs["companion_pdf_bytes"]

        async def _gated_run() -> dict:
            async with gate:
                raise_if_gpu_lost()
                kwargs = dict(process_kwargs)
                # Drop our reference to the raw upload bytes once handed to the
                # pipeline so free_pre_ocr() can actually reclaim them mid-run.
                process_kwargs.pop("content", None)
                process_kwargs.pop("companion_pdf_bytes", None)
                if inputs.get("_release_content"):
                    inputs.pop("content", None)
                    inputs.pop("companion_pdf_bytes", None)
                return await self._pipeline.process_file(filename, **kwargs)

        run_start = time.perf_counter()
        try:
            # The slot wait counts against the request's deadline, and a
            # deadline already spent waiting upstream never starts the run.
            result_json = await asyncio.wait_for(
                _gated_run(), timeout=deadline - asyncio.get_running_loop().time()
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:  # noqa: UP041  # forward-compat: keep prefixed form
            raise self._timed_out(inputs, file_hash=file_hash, started_at=run_start) from None
        except (HTTPException, GpuContextLostError):
            raise
        except Exception as e:
            failure = self._translate_error(filename, e)
            safe_diagnostics = e.safe_diagnostics if isinstance(e, ProcessingError) else None
            _emit_extract_metric(
                file_hash=file_hash,
                filename=filename,
                duration_ms=int((time.perf_counter() - run_start) * 1000),
                cache_hit=False,
                success=False,
                error_kind=failure.get("error_kind"),
                result_json=None,
                settings=self._settings,
                error_code=failure.get("error_code"),
                safe_diagnostics=safe_diagnostics,
                request_id=inputs.get("request_id"),
                job_id=inputs.get("job_id"),
            )
            return failure

        # An optional model may have failed and left a partial result.
        raise_if_gpu_lost()

        run_duration_ms = int((time.perf_counter() - run_start) * 1000)
        encoded_json: bytes | None = None
        encoded_zstd: bytes | None = None
        if self._cache and _is_final_result(result_json):
            from bibr.utils.compression import zstd_compress
            from bibr.utils.json_fast import dumps_bytes

            def _encode_and_compress() -> tuple[bytes, bytes, bytes]:
                raw = dumps_bytes(result_json, allow_nan=False)
                zbytes = zstd_compress(raw, level=3)
                header = json.dumps([filename, len(raw)], separators=(",", ":")).encode("utf-8")
                envelope = b"".join((b"BZ1\n", header, b"\n", zbytes))
                return raw, zbytes, envelope

            # Serialize + Zstd-3 compress ONCE off-loop: store BZ1 envelope in
            # cache AND reuse exact zstd bytes over worker IPC + HTTP response.
            encoded_json, encoded_zstd, envelope = await asyncio.to_thread(_encode_and_compress)
            raise_if_gpu_lost()
            await self._bounded_cache_call(self._cache.set(cache_key, envelope), what="set")
        elif self._cache:
            logger.info("[%s] not caching a result shaped by a failure", filename)

        _emit_extract_metric(
            file_hash=file_hash,
            filename=filename,
            duration_ms=run_duration_ms,
            cache_hit=False,
            success=True,
            error_kind=None,
            result_json=result_json,
            settings=self._settings,
            request_id=inputs.get("request_id"),
            job_id=inputs.get("job_id"),
        )
        out: dict[str, object] = {
            "success": True,
            "paper_json": result_json,
            "error": None,
            "error_kind": None,
        }
        if encoded_zstd is not None:
            out["_encoded_zstd"] = encoded_zstd
            out["_encoded_size"] = len(encoded_json) if encoded_json is not None else None
        if encoded_json is not None:
            out["_encoded_json"] = encoded_json
        return out

    async def encode_response(self, output: dict):
        if not output["success"]:
            status = _ERROR_KIND_TO_HTTP.get(output.get("error_kind") or "", 500)
            message = output.get("error") or "Internal server error"
            error_code = output.get("error_code")
            detail = {"message": message, "error_code": error_code} if error_code else message
            if output.get("outage") is True:
                # Says the paper was not at fault: a client may run it again later.
                detail = {"message": message, "error_code": error_code, "outage": True}
            raise HTTPException(
                status_code=status,
                detail=detail,
            )
        if output.get("paper_json") is None and isinstance(output.get("_encoded_zstd"), bytes):
            from bibr.serve.worker import PreEncodedJson

            raw_size = output.get("_encoded_size")
            return PreEncodedJson(
                zstd=output["_encoded_zstd"],
                raw_size=raw_size if isinstance(raw_size, int) else None,
            )
        # The producing bibr version is carried in the export schema at
        # ``extraction.producer.version`` (set at export time, so it reflects
        # the bibr that produced the result even on cache hits). No serve-side
        # stamp.
        return output["paper_json"]

    def _effective_mode(self, requested: str | None) -> RunMode:
        """Resolve a request's ``mode`` the way the pipeline will: its value, else the deployment's."""
        from bibr.run_mode import normalize_mode, resolve_mode

        norm_requested = normalize_mode(requested)
        if norm_requested in ("standard", "xl"):
            return cast("RunMode", norm_requested)
        pipeline = getattr(self, "_pipeline", None)
        deployment_mode = normalize_mode(getattr(getattr(pipeline, "_config", None), "mode", None))
        if deployment_mode in ("standard", "xl"):
            return cast("RunMode", deployment_mode)
        return resolve_mode(self._settings, backend="cloud")

    @staticmethod
    def _cache_key(
        content_hash: str,
        start_page: int | None,
        end_page: int | None,
        include_figures: bool,
        include_regions: bool,
        consolidate: str | None,
        refs: str | None = None,
        ref_seg: str | None = None,
        crossref: bool = False,
        input_format: str | None = None,
        include_region_meta: bool = False,
        include_diagnostics: bool = False,
        mode: str | None = None,
        ocr_route: str | None = None,
        companion_pdf_hash: str | None = None,
    ) -> str:
        """Response-cache key: the full SHA-256 of the upload (never the 16-hex
        ``file_hash`` display id) plus every option that changes the export.
        An option at its default adds nothing, so a new option leaves every
        existing key — and the results cached under it — as it was. A standard-mode
        run is the default and adds nothing; an XL run adds ``:xl``. A
        deployment on the text-layer route adds ``:textlayer``, so one that
        shares its cache with an OCR deployment never answers with the other's
        reading of a PDF."""
        key = f"json:{content_hash}"
        if start_page is not None:
            key += f":sp{start_page}"
        if end_page is not None:
            key += f":ep{end_page}"
        if include_figures:
            key += ":fig"
        if include_regions:
            key += ":reg"
        if include_region_meta:
            key += ":rmeta"
        if include_diagnostics:
            key += ":diag"
        if consolidate and consolidate != "off":
            key += f":con:{consolidate}"
        if refs:
            key += f":refs:{refs}"
        if ref_seg:
            key += f":rseg:{ref_seg}"
        if crossref:
            key += ":enrich"
        if mode == "xl":
            key += ":xl"
        if ocr_route == "text-layer":
            key += ":textlayer"
        if input_format:
            key += f":fmt:{input_format.lstrip('.').lower()}"
        if companion_pdf_hash:
            key += f":cpdf:{companion_pdf_hash}"
        return key

    @staticmethod
    def _translate_error(filename: str, exc: Exception) -> dict:
        """Map pipeline exceptions back to the wire error-kind taxonomy."""
        from bibr.exceptions import (
            InputValidationError,
            LlmCallError,
            LlmInvalidOutputError,
            LlmTruncatedError,
            ProcessingError,
            UpstreamServiceError,
        )
        from bibr.utils.model_overrides import find_model_override_error
        from bibr.utils.redact import redact_urls

        detail = str(exc)
        override = find_model_override_error(exc)
        if override is not None:
            # The server's own setting names a model that does not load or keeps
            # raising: not the paper's fault, and no retry helps. The text names
            # the operator's model paths, so it stays in the log.
            kind = "model_override"
            message = (
                "A model setting of this server names a model that cannot be used; "
                "the server log says which (model_override_failed)"
            )
            detail = str(override)
        elif isinstance(exc, InputValidationError):
            kind = "input_validation"
            message = detail
        elif isinstance(exc, (LlmTruncatedError, LlmInvalidOutputError)):
            # The model answered, but the answer was cut off or malformed.
            # The same request fails the same way again, so this is a 422
            # with its code, not a 502 that clients would retry.
            kind = "processing"
            message = detail
        elif isinstance(exc, UpstreamServiceError):
            kind = "upstream_service"
            message = detail
        elif isinstance(exc, ProcessingError):
            kind = "processing"
            message = _client_processing_message(exc)
        else:
            kind = "unexpected"
            message = "Internal processing error"
        error_code = exc.error_code if isinstance(exc, (ProcessingError, LlmCallError)) else None
        if override is not None:
            from bibr.batch.ledger import MODEL_OVERRIDE_FAILED

            error_code = MODEL_OVERRIDE_FAILED
        safe_diagnostics = exc.safe_diagnostics if isinstance(exc, ProcessingError) else None
        # Only a 422 needs this: clients already retry a 502.
        outage = isinstance(exc, ProcessingError) and exc.outage
        log_name = _escape_controls(filename)
        # An unclassified LLM failure may be a bug in the call path: keep its
        # traceback like any other uncoded error.
        if error_code and type(exc) is not LlmCallError:
            logger.error("[%s] %s (%s): %s", log_name, kind, error_code, detail)
        else:
            logger.exception("[%s] %s: %s", log_name, kind, exc)
        return {
            "success": False,
            "paper_json": None,
            # The 4xx/5xx body and the job error reach the caller: they never
            # name an internal endpoint (the log line above keeps it). URLs go
            # and credential shapes are masked, as describe_error does.
            "error": redact_urls(message),
            "error_kind": kind,
            "error_code": error_code,
            "outage": outage,
            "safe_diagnostics": (
                safe_diagnostics.to_dict() if type(safe_diagnostics) is SafeLlmDiagnostics else None
            ),
        }

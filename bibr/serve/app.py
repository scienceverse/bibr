"""HTTP application entry point — ``bibr serve`` CLI.

Builds a FastAPI app in this process and one spawned inference worker
(``bibr.serve.worker``) hosting the full bibr pipeline. The server exposes:
  - ``POST /papers/extract``           — multipart upload, returns the bibr JSON schema
  - ``POST /papers/jobs``              — submit an async extraction job (202)
  - ``GET  /papers/jobs/{id}``         — poll job status
  - ``GET  /papers/jobs/{id}/result``  — fetch the paper_json once succeeded
  - ``GET  /papers/jobs/{id}/references`` — its reference list (CSL-JSON, BibTeX, RIS)
  - ``DELETE /papers/jobs/{id}``       — cancel a job that is still queued
  - ``GET  /``                         — where the docs, probes and extract route are
  - ``GET  /health``                   — liveness: ``ok`` once the inference worker is ready
  - ``GET  /ready``                    — custom readiness probe (OCR + Redis + job store)

Every response carries ``x-request-id`` (echoed from the request when a sane
one is supplied, else generated) and ``x-bibr-duration-ms``; one structured
JSON record per request is emitted on the ``bibr.serve.metering`` logger. Both
the async-job API (``JOBS_ENABLED``) and metering (``METER_ENABLED``) are
on by default and independently toggleable.
"""

import functools
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bibr.pipeline.context import RunMode
    from bibr.serve.ingress import UploadStore

logger = logging.getLogger(__name__)


#: How long a non-``ok`` classifier verdict stays cached on ``/ready``. A probe
#: that arrives while the worker is still downloading weights must not pin the
#: process at 503 forever; a cached ``ok`` is never re-probed on the request
#: path (no model load there), while failures are retried after this interval.
_CLASSIFIER_CHECK_RETRY_SECONDS = 30.0

#: How long one round of ``/ready``'s network probes (OCR, Redis, job store)
#: answers later probes. ``/ready`` is public, so without this every anonymous
#: request cost two OCR requests and the store pings.
_READINESS_PROBE_TTL_SECONDS = 2.0

#: The ``ocr`` check of a deployment on the text-layer route, which has no OCR
#: server: nothing was probed, so it does not say ``ok``.
_TEXT_LAYER_OCR_CHECK = "not_used (text layer)"


def classifier_artifact_readiness(
    settings, *, snapshot_download=None, standard: bool = False
) -> tuple[str, bool]:
    """Verify configured classifier snapshots exist locally without downloading.

    The front-matter tagger's bundle is checked first. In a standard deployment
    (``standard=True``) it alone reads the title, authors and abstract: without it every
    paper comes back with those fields empty, so the deployment is not ready, whatever
    ``ML_CLASSIFIERS_REQUIRED`` says (``bibr chew`` stops for the same reason). Where an LLM
    is asked second, a missing bundle only degrades the deployment. A null
    ``ML_FRONT_TAGGER_MODEL_ID`` is a choice to serve without the tagger and is not checked.
    """
    if snapshot_download is None:
        from huggingface_hub import snapshot_download

    def present(model_id, revision, *, onnx_only: bool) -> None:
        """Raise when the model is not available locally."""
        # A local directory or file counts as present when the
        # configured runtime could load from it (resolve_runtime)
        # without loading any model: torch loads the directory
        # itself, so the ONNX bundle is required only when
        # ML_RUNTIME=onnx. snapshot_download rejects
        # filesystem paths outright, so without this a baked-in
        # classifier is reported missing. Local-only: no Hub access,
        # so this never slows the readiness probe.
        if Path(str(model_id)).expanduser().exists():
            from bibr.utils.ml_runtime import find_onnx_bundle, resolve_runtime

            if onnx_only:
                # The tagger has no torch form: only an onnx/ bundle will load.
                if find_onnx_bundle(model_id, revision) is None:
                    raise FileNotFoundError(model_id)
                return
            resolve_runtime(
                "classifier",
                settings=settings,
                bundle=functools.partial(find_onnx_bundle, model_id, revision),
                bundle_hint="publish an onnx/ bundle or run a torch runtime",
            )
            return
        snapshot_download(model_id, revision=revision, local_files_only=True)

    from bibr.run_mode import front_tagger_mode

    state = "ok"
    if (standard or front_tagger_mode(settings) != "off") and settings.ml.front_tagger_model_id:
        try:
            present(
                settings.ml.front_tagger_model_id,
                settings.ml.front_tagger_revision,
                onnx_only=True,
            )
        except Exception:  # noqa: BLE001 - readiness reports missing/corrupt cache
            if standard:
                return ("failed_required", False)
            state = "degraded"
    try:
        for model_id, revision in (
            (settings.ml.paper_classifier_model_id, settings.ml.paper_classifier_revision),
            (settings.ml.section_classifier_model_id, settings.ml.section_classifier_revision),
        ):
            if model_id:
                present(model_id, revision, onnx_only=False)
    except Exception:  # noqa: BLE001 - readiness reports missing/corrupt cache
        if settings.ml.classifiers_required:
            return ("failed_required", False)
        return ("degraded", True)
    return (state, True)


def _request_metering_line(
    *, request_id: str, method: str, path: str, status: int, duration_ms: int, outstanding: int
) -> str:
    """One JSON metering line, shared by the normal and 500 request paths."""
    return json.dumps(
        {
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": duration_ms,
            "inference_outstanding": outstanding,
        }
    )


def readiness_payload(
    status: str,
    checks: dict[str, str],
    settings,
    *,
    include_detail: bool = True,
    mode: str | None = None,
) -> dict[str, object]:
    """Build the readiness body.

    ``/ready`` is unauthenticated (probes carry no credentials), so per-service
    health and the deployment ``build_sha`` are disclosed only to authenticated
    callers — anonymous callers get just the overall status (audit L1). Probes
    rely on the HTTP status code, not the body, so nothing operational is lost.
    The deployment's run ``mode`` (standard or xl) is detail of the same kind.
    """
    if not include_detail:
        return {"status": status}
    payload: dict[str, object] = {
        "status": status,
        "checks": checks,
        "build_sha": settings.BIBR_BUILD_SHA,
    }
    if mode is not None:
        payload["mode"] = mode
    return payload


# Metering records (one JSON line each) go through ``bibr.serve.logsetup``; the
# names stay importable from here for the middleware below and for tests.
from bibr.serve.logsetup import (  # noqa: E402
    configure_metering_logging as _configure_metering_logging,
)
from bibr.serve.logsetup import metering_logger  # noqa: E402


def _safe_cors_credentials(origins: list[str], allow_credentials: bool) -> bool:
    """Never combine wildcard origins with credentials.

    Starlette's CORSMiddleware, given ``allow_origins=["*"]`` and
    ``allow_credentials=True``, reflects the request ``Origin`` back — letting
    *any* site make credentialed cross-origin requests. Production already rejects
    ``*`` outright; this closes the same hole in dev mode (audit L3).
    """
    if allow_credentials and "*" in origins:
        logger.warning(
            "CORS: allow_credentials with wildcard origins would reflect any origin; "
            "disabling credentials. Set CORS_ORIGINS to explicit origins to allow them."
        )
        return False
    return allow_credentials


def _check_model_overrides(settings) -> None:
    """Refuse to start when a model override's local files cannot be used."""
    from bibr.run_mode import run_settings
    from bibr.utils.model_overrides import check_model_overrides

    problems: list[str] = []
    for mode in ("xl", "standard"):
        found, _warnings = check_model_overrides(run_settings(settings, mode=mode), load=False)
        problems.extend(line for line in found if line not in problems)
    if problems:
        from bibr.exceptions import ConfigurationError

        raise ConfigurationError(
            "Model override problem: " + "; ".join(problems), problems=problems
        )


def _compose_lifespan_cleanup(app, cleanup) -> None:
    """Run bibr's cleanup after the app lifespan, router shutdown handlers included."""
    from contextlib import asynccontextmanager

    inner = app.router.lifespan_context

    @asynccontextmanager
    async def _lifespan(lifespan_app):
        try:
            async with inner(lifespan_app):
                yield
        finally:
            await cleanup()

    app.router.lifespan_context = _lifespan


#: The host names ``bibr serve`` binds, as before (``validate_bind_auth`` then
#: decides whether the bind needs an API key).
_BINDABLE_HOSTS = ("0.0.0.0", "127.0.0.1", "::")  # noqa: S104 - choices, gated by auth


class BibrServer:
    """The built app and the inference worker it dispatches to."""

    def __init__(self, app, worker) -> None:
        self.app = app
        self.worker = worker

    def run(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        log_level: str = "info",
        log_config=None,
        ready_line: str | None = None,
    ) -> None:
        """Bind, start the worker, serve until a signal or a fatal worker exit.

        The socket is bound before the worker loads its models, so a port in
        use fails at once. A worker that exits with ``PIPELINE_RESTART_WORKERS``
        off stops the server (exit status 1) after its waiters are answered.
        *ready_line*, when given, is printed to stderr once the worker is ready.
        """
        import uvicorn

        try:
            port = int(port)
        except ValueError:
            raise ValueError(f"port must be a value from 1024 to 65535 but got {port}") from None
        if not 1024 <= port <= 65535:
            raise ValueError(f"port must be a value from 1024 to 65535 but got {port}")
        if host not in _BINDABLE_HOSTS:
            raise ValueError(f"host must be '0.0.0.0', '127.0.0.1', or '::' but got {host}")

        config = uvicorn.Config(
            app=self.app,
            host=host,
            port=port,
            log_level=log_level,
            log_config=log_config,
            timeout_graceful_shutdown=30,
            timeout_keep_alive=25,
        )
        sock = config.bind_socket()
        server = uvicorn.Server(config)

        def _fail_stop() -> None:
            logger.error(
                "The inference worker died; stopping bibr serve "
                "(PIPELINE_RESTART_WORKERS=false). Restart it with your supervisor."
            )
            server.should_exit = True

        self.worker.on_fatal = _fail_stop
        try:
            self.worker.start()
            if ready_line:
                print(ready_line, file=sys.stderr, flush=True)
            server.run(sockets=[sock])
        finally:
            self.worker.stop()
            sock.close()
        if self.worker.died:
            raise SystemExit(1)


def build_server() -> BibrServer:
    """Construct the configured server and clean partial build resources."""
    upload_stores: list[UploadStore] = []
    try:
        return _build_server(upload_stores)
    except BaseException:
        for upload_store in upload_stores:
            try:
                upload_store.close_sync()
            except OSError:
                logger.exception("Failed to clean upload root after server construction error")
        raise


def _build_server(upload_stores: list["UploadStore"]) -> BibrServer:
    """Construct the configured app and its (not yet started) inference worker."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from starlette.middleware.gzip import GZipMiddleware

    from bibr.config import Settings, validate_production_settings
    from bibr.serve.admission import base64_envelope, route_path
    from bibr.serve.auth import PUBLIC_PATHS, check_bearer, check_keyless_request
    from bibr.serve.deployments.pipeline import BibrPipelineAPI
    from bibr.serve.ingress import (
        GZIP_COMPRESSLEVEL,
        GZIP_MIN_BYTES,
        BodySizeLimit,
        InferenceDispatchTracker,
        UploadStore,
        configure_multipart_spooling,
        register_extract_route,
    )
    from bibr.serve.paths import MCP_MOUNT_PATH
    from bibr.serve.worker import InferenceWorker

    # Fail fast on misconfigured production deployments (missing Redis
    # password / API key, wildcard CORS) before any model loads.
    validate_production_settings(Settings)

    # An explicit XL mode (--xl, PIPELINE_MODE=xl) with no LLM would answer
    # every request with a credential error. Standard/auto never gets here: with
    # no LLM it is standard.
    from bibr.run_mode import llm_configured, resolve_mode

    if resolve_mode(Settings, backend="cloud") == "xl" and not llm_configured(
        Settings, backend="cloud"
    ):
        from bibr.exceptions import ConfigurationError

        raise ConfigurationError(
            "bibr serve was told to run in XL mode, but no LLM is configured. "
            "Set LLM_API_KEY (or a provider, model and base URL), or run in standard mode "
            "(bibr serve --standard, PIPELINE_MODE=standard), which needs none."
        )

    # A model setting changed from its default whose local files are missing or
    # wrong would fail every request (bibr.utils.model_overrides). The workers
    # load the models, so only the files are checked here, for standard and XL
    # requests alike; a model that fails later answers model_override_failed.
    _check_model_overrides(Settings)

    # The outer body cap is the file limit plus multipart headroom — except that the
    # MCP endpoint carries its file base64-encoded inside a JSON-RPC body, so with
    # MCP enabled the cap must fit a max_file_size file in that form (4/3 inflation)
    # or chew_paper would refuse files well under the advertised limit.
    max_payload_size = Settings.pipeline.max_file_size + Settings.pipeline.multipart_overhead_bytes
    if Settings.mcp.enabled:
        max_payload_size = max(
            max_payload_size,
            base64_envelope(Settings.pipeline.max_file_size)
            + Settings.pipeline.multipart_overhead_bytes,
        )

    upload_store = UploadStore.create(
        max_size=Settings.pipeline.max_file_size,
        spool_memory_bytes=Settings.pipeline.upload_spool_memory_bytes,
        stale_after_seconds=max(Settings.pipeline.timeout + 60, 120),
    )
    upload_stores.append(upload_store)
    api = BibrPipelineAPI(upload_root=upload_store.root, settings=Settings)
    # Exactly one inference worker, by design and not by default. One worker
    # already serves many requests concurrently on its async loop, and the
    # layout/segmenter GpuBatcher coalesces their GPU work into single forward
    # passes — a second worker would duplicate the models (~1.5 GB RSS each),
    # give each its own batcher (so batches shrink as workers rise), and
    # parallelize only GIL-bound Python, since torch/ONNX intra-op threads
    # already use every core from one process. Scale with
    # PIPELINE_MAX_INFLIGHT_REQUESTS and the batch-timeout knobs instead.
    worker = InferenceWorker(
        api,
        timeout=Settings.pipeline.timeout,
        restart=Settings.pipeline.restart_workers,
    )
    app = FastAPI()
    server = BibrServer(app, worker)
    # Innermost first: gzip (level 3 from 1000 bytes; excludes already-compressed
    # .bibr and Parquet responses, and guarded so gzip;q=0 is respected), then
    # the body cap, which also covers bodies sent without a length.
    from bibr.serve.ingress import (
        ARCHIVE_MEDIA_TYPE,
        PARQUET_MEDIA_TYPE,
        GZipAcceptEncodingGuard,
    )

    gzip_kwargs: dict[str, Any] = {
        "minimum_size": GZIP_MIN_BYTES,
        "compresslevel": GZIP_COMPRESSLEVEL,
    }
    try:
        from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES

        gzip_kwargs["exclude_content_types"] = (
            *DEFAULT_EXCLUDED_CONTENT_TYPES,
            ARCHIVE_MEDIA_TYPE,
            PARQUET_MEDIA_TYPE,
        )
    except ImportError:
        pass
    app.add_middleware(GZipMiddleware, **gzip_kwargs)
    app.add_middleware(GZipAcceptEncodingGuard)
    app.add_middleware(BodySizeLimit, max_size=max_payload_size)

    configure_multipart_spooling(Settings.pipeline.upload_spool_memory_bytes)
    inference_tracker = InferenceDispatchTracker(
        dispatch=worker.dispatch,
        store=upload_store,
        worker_restarting=lambda: worker.restarting,
    )
    app.state.upload_store = upload_store
    app.state.inference_tracker = inference_tracker
    app.state.inference_worker = worker
    register_extract_route(app, upload_store, inference_tracker)
    _register_health_route(app, worker)
    _register_index_route(app)

    # Gate every other route too (/openapi.json, /docs, …) — FastAPI's
    # metadata endpoints leak deployment details. Middleware so
    # future routes are covered by default; only the probe paths stay public.
    # Exceptions raised in middleware bypass FastAPI's handlers, so respond
    # directly instead of raising HTTPException.
    from fastapi.responses import JSONResponse

    # This gate is registered before the auth middleware so auth remains
    # outside it in the request stack. Authenticated upload floods are rejected
    # before Starlette parses multipart bodies.
    from bibr.serve.admission import add_upload_admission

    admission_gate = add_upload_admission(
        app,
        Settings.pipeline.max_active_uploads,
        # A large /mcp body holds a slot while it is received; the chew tools take
        # their own slot for the extraction (bibr.serve.mcp).
        body_gated_paths=(MCP_MOUNT_PATH, MCP_MOUNT_PATH + "/") if Settings.mcp.enabled else (),
        body_threshold=Settings.pipeline.upload_spool_memory_bytes,
        max_body=max_payload_size,
        max_file_size=Settings.pipeline.max_file_size,
    )
    app.state.upload_admission_gate = admission_gate

    from starlette.datastructures import Headers, MutableHeaders

    class AuthGateMiddleware:
        """Raw ASGI auth & keyless-host gate (avoids BaseHTTPMiddleware overhead)."""

        def __init__(self, asgi_app) -> None:
            self.app = asgi_app

        async def __call__(self, scope, receive, send) -> None:
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return
            # Gate on the path the router dispatches, never on request.url, which
            # older Starlette rebuilds from the client's Host header.
            path = route_path(scope)
            headers = Headers(scope=scope)
            # Keyless (loopback-only) serve: refuse DNS-rebound hosts and cross-site
            # browser requests on every path, /mcp and the probes included.
            refusal = check_keyless_request(scope.get("method", ""), headers)
            if refusal is not None:
                response = JSONResponse({"detail": refusal[1]}, status_code=refusal[0])
                await response(scope, receive, send)
                return
            if path not in PUBLIC_PATHS:
                detail = check_bearer(headers.get("authorization"))
                if detail is not None:
                    response = JSONResponse(
                        {"detail": detail},
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                    await response(scope, receive, send)
                    return
            await self.app(scope, receive, send)

    app.add_middleware(AuthGateMiddleware)

    # Per-request usage metering (D2). Registered AFTER the auth gate so it is
    # the OUTER of the two — 401s from the gate are still timed and logged —
    # but BEFORE CORS, which stays outermost. Skips /health and /ready (noise).
    from bibr.serve.jobs import _sanitize_request_id

    _configure_metering_logging(Settings)

    class MeteringMiddleware:
        """Raw ASGI request-metering middleware (zero body buffering)."""

        def __init__(self, asgi_app) -> None:
            self.app = asgi_app

        async def __call__(self, scope, receive, send) -> None:
            if (
                scope.get("type") != "http"
                or not Settings.metering.enabled
                or route_path(scope) in ("/health", "/ready")
            ):
                await self.app(scope, receive, send)
                return
            headers = Headers(scope=scope)
            request_id = _sanitize_request_id(headers.get("x-request-id")) or uuid.uuid4().hex
            state = scope.setdefault("state", {})
            state["request_id"] = request_id
            start = time.perf_counter()
            method = scope.get("method", "")
            req_path = scope.get("path", "")
            status_code: int | None = None

            async def send_with_metering(message) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    duration_ms = int((time.perf_counter() - start) * 1000)
                    out_headers = MutableHeaders(scope=message)
                    out_headers["x-request-id"] = request_id
                    out_headers["x-bibr-duration-ms"] = str(duration_ms)
                await send(message)

            try:
                await self.app(scope, receive, send_with_metering)
            except Exception:
                duration_ms = int((time.perf_counter() - start) * 1000)
                metering_logger.info(
                    _request_metering_line(
                        request_id=request_id,
                        method=method,
                        path=req_path,
                        status=500,
                        duration_ms=duration_ms,
                        outstanding=state.get(
                            "inference_outstanding",
                            app.state.inference_tracker.outstanding,
                        ),
                    )
                )
                raise
            duration_ms = int((time.perf_counter() - start) * 1000)
            metering_logger.info(
                _request_metering_line(
                    request_id=request_id,
                    method=method,
                    path=req_path,
                    status=status_code if status_code is not None else 500,
                    duration_ms=duration_ms,
                    outstanding=state.get(
                        "inference_outstanding",
                        app.state.inference_tracker.outstanding,
                    ),
                )
            )

    app.add_middleware(MeteringMiddleware)

    # Async job API (D1). JOBS_STORE picks the in-process store (lives on the
    # single API-server process pinned in main()) or the Redis store shared
    # between replicas; build_job_store fails fast on a Redis store without a
    # URL or the redis package. Routes are auth-gated by the middleware above
    # (not in PUBLIC_PATHS). The dispatcher closes in the router's shutdown
    # handlers first; the store closes after it, once no runner can write.
    if Settings.jobs.enabled:
        from bibr.serve.jobs import build_job_store, register_job_routes

        job_store = build_job_store(Settings)
        app.state.job_store = job_store
        register_job_routes(
            app,
            store=job_store,
            upload_store=upload_store,
            tracker=inference_tracker,
        )
        app.router.add_event_handler("shutdown", job_store.close)

    # MCP endpoint (opt-in): streamable-HTTP Model Context Protocol tools at
    # /mcp, riding the same upload store and inference dispatch as
    # /papers/extract. Covered by the auth-gate middleware above (/mcp is not
    # in PUBLIC_PATHS); its session manager is composed into the app lifespan.
    if Settings.mcp.enabled:
        try:
            from bibr.serve.mcp import mount_mcp
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] == "mcp":
                from bibr.exceptions import ConfigurationError

                raise ConfigurationError(
                    "MCP_ENABLED=true requires the optional 'mcp' dependency — install "
                    "it with: uv tool install 'bibr[mcp]' "
                    "(in a source checkout: uv sync --extra mcp)."
                ) from e
            raise
        mount_mcp(
            app,
            Settings,
            upload_store=upload_store,
            tracker=inference_tracker,
            admission_gate=admission_gate,
        )

    # CORS added last so it wraps the auth gate — 401s from it still get
    # Access-Control-Allow-Origin, and preflights short-circuit before auth.
    if Settings.cors.origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=Settings.cors.origins,
            allow_credentials=_safe_cors_credentials(
                Settings.cors.origins, Settings.cors.allow_credentials
            ),
            allow_methods=Settings.cors.allow_methods,
            allow_headers=Settings.cors.allow_headers,
            expose_headers=[
                "Content-Disposition",
                "X-Bibr-Succeeded-Count",
                "X-Bibr-Missing-Count",
            ],
        )

    # Scrub credential-shaped substrings from server logs, including SDK
    # tracebacks logged with exc_info that can embed ?key=… URLs (audit L12).
    # main() installs the serve sink.
    from bibr.serve.logsetup import scrub_library_handlers

    scrub_library_handlers()

    _register_readiness_route(server, Settings)

    async def _close_ingress_resources() -> None:
        try:
            await inference_tracker.close()
        finally:
            await upload_store.close()

    _compose_lifespan_cleanup(app, _close_ingress_resources)
    return server


#: What ``GET /`` answers: where to go next. Paths only, so it says nothing
#: about the deployment.
INDEX_PAYLOAD = {
    "service": "bibr",
    "docs": "/docs",
    "openapi": "/openapi.json",
    "health": "/health",
    "ready": "/ready",
    "extract": "POST /papers/extract",
}


def _register_index_route(app) -> None:
    """Answer ``GET /`` with :data:`INDEX_PAYLOAD`.

    Left out of the OpenAPI schema. The auth gate middleware treats ``/`` like
    any other route: it is not one of the public probe paths.
    """
    from fastapi.responses import JSONResponse

    async def index() -> JSONResponse:
        return JSONResponse(INDEX_PAYLOAD)

    app.add_api_route("/", index, methods=["GET"], include_in_schema=False)


def _display_base_url(host: str, port: int) -> str:
    """The URL to open for a server bound to *host*:*port*."""
    if host == "0.0.0.0":  # noqa: S104 — a display name, not a bind address
        host = "127.0.0.1"
    elif host == "::":
        host = "[::1]"
    return f"http://{host}:{port}"


def _ready_line(base_url: str) -> str:
    """The line ``bibr serve`` prints once the inference worker is ready."""
    return (
        f"bibr serve is ready: {base_url}  (API docs {base_url}/docs, "
        f"health {base_url}/health; Ctrl-C stops it)"
    )


def _register_health_route(app, worker) -> None:
    """``/health``: plain ``ok`` (200) while the inference worker is ready, else 503."""
    from fastapi import Response

    @app.get("/health")
    async def health():  # pyright: ignore[reportUnusedFunction]
        if worker.ready:
            return Response(content="ok", status_code=200)
        return Response(content="not ready", status_code=503)


def _register_readiness_route(server, Settings) -> None:
    """Mount a /ready probe that checks downstream services from the API process.

    The server takes connections only once the inference worker is ready
    (``/health`` reports it), so this only probes
    external dependencies: the OCR server (unless the deployment reads the
    text layer, see ``serve_ocr_route``), Redis (when the cache is enabled),
    and the shared job store (when ``JOBS_STORE=redis``).
    """
    import asyncio
    import json

    import httpx
    from fastapi import Request, Response

    from bibr.ocr.http_security import normalize_ocr_base_url, ocr_request_headers
    from bibr.ocr.profiles import GLM_SERVED_MODEL_ALIAS
    from bibr.ocr.registry import TEXT_LAYER_BACKEND
    from bibr.run_mode import resolve_mode
    from bibr.serve.auth import check_bearer
    from bibr.serve.pipeline import serve_ocr_defaults, serve_ocr_route

    app = server.app

    # A deployment on the text-layer route has no OCR server to probe, and
    # whatever OCR_BASE_URL holds there is neither validated nor contacted.
    text_layer_route = serve_ocr_route(Settings) == TEXT_LAYER_BACKEND
    ocr_base_url = ""
    ocr_headers: dict[str, str] = {}
    if not text_layer_route:
        ocr_base_url = normalize_ocr_base_url(Settings.OCR_BASE_URL)
        ocr_headers = ocr_request_headers(
            ocr_base_url,
            Settings.ocr.api_key,
            allow_insecure_http=Settings.ocr.allow_insecure_http,
        )
    # The served-model alias extraction requires on /v1/models — the same
    # alias ServePipeline asks the server for, so /ready fails while the
    # server is still loading it or serves a different name.
    expected_ocr_model, _ = serve_ocr_defaults(Settings)
    expected_ocr_model = expected_ocr_model or GLM_SERVED_MODEL_ALIAS
    state: dict[str, Any] = {}

    async def _get_http_client() -> httpx.AsyncClient:
        client = state.get("http_client")
        if not isinstance(client, httpx.AsyncClient) or client.is_closed:
            client = httpx.AsyncClient(timeout=5.0, headers=ocr_headers)
            state["http_client"] = client
        return client

    def _has_redis_cache_url() -> bool:
        url = (Settings.redis.url or "").strip().lower()
        return bool(Settings.cache.enabled and url.startswith(("redis://", "rediss://", "unix://")))

    async def _get_cache():
        if not _has_redis_cache_url():
            return None
        cached_client = state.get("cache")
        if cached_client is not None:
            return cached_client
        try:
            from bibr.cache import ResponseCache
        except ImportError:
            return None

        client = ResponseCache(
            redis_url=Settings.redis.url,
            ttl_seconds=Settings.cache.ttl_seconds,
            connect_timeout=Settings.redis.connect_timeout_seconds,
            socket_timeout=Settings.redis.socket_timeout_seconds,
            prefix=f"bibr:{Settings.cache.version}",
        )
        state["cache"] = client
        return client

    async def _probe_services() -> tuple[dict[str, str], list[bool]]:
        """Check OCR, Redis and the job store concurrently."""
        ocr_res, redis_res, jobs_res = await asyncio.gather(
            _probe_ocr_result(),
            _probe_redis_result(),
            _probe_jobs_store_result(),
        )
        checks: dict[str, str] = {"ocr": ocr_res[0]}
        check_results: list[bool] = [ocr_res[1]]
        if redis_res is not None:
            checks["redis"] = redis_res[0]
            check_results.append(redis_res[1])
        if jobs_res is not None:
            checks["jobs_store"] = jobs_res[0]
            check_results.append(jobs_res[1])
        return checks, check_results

    async def _probe_ocr_result() -> tuple[str, bool]:
        if text_layer_route:
            return _TEXT_LAYER_OCR_CHECK, True
        client = await _get_http_client()
        try:
            resp = await client.get(f"{ocr_base_url}/health")
            if resp.status_code != 200:
                return f"unhealthy ({resp.status_code})", False
            # /health answers without auth and before any model loads;
            # extraction needs /v1/models to list the served alias with
            # the same headers the backend sends, so probe that too.
            try:
                models_resp = await client.get(f"{ocr_base_url}/v1/models")
                if models_resp.status_code == 401:
                    return "unauthorized (401; check OCR_API_KEY)", False
                if models_resp.status_code != 200:
                    return f"unhealthy ({models_resp.status_code})", False
                try:
                    served_ids = [item["id"] for item in models_resp.json()["data"]]
                except Exception:
                    return "unhealthy (bad /v1/models body)", False
                if expected_ocr_model in served_ids:
                    return "ok", True
                return f"model_missing ({expected_ocr_model})", False
            except Exception:
                logger.warning("Readiness OCR model check failed", exc_info=True)
                return "unreachable", False
        except Exception:
            logger.warning("Readiness OCR check failed", exc_info=True)
            return "unreachable", False

    async def _probe_redis_result() -> tuple[str, bool] | None:
        if not _has_redis_cache_url():
            return None
        try:
            cache = await _get_cache()
            if cache is None:
                return None
            # Bound the ping so an unresponsive (vs unreachable) Redis
            # can't hang the readiness probe indefinitely.
            await asyncio.wait_for(cache._redis.ping(), timeout=3.0)
            return "ok", True
        except Exception:
            logger.warning("Readiness Redis check failed", exc_info=True)
            return "error", False

    async def _probe_jobs_store_result() -> tuple[str, bool] | None:
        # The shared job store is a hard dependency of the job routes when it is
        # configured: a replica that cannot reach it answers 503 on every job call,
        # so it must not receive traffic. The memory store needs no probe.
        job_store = getattr(app.state, "job_store", None)
        if not (Settings.jobs.enabled and Settings.jobs.store == "redis" and job_store is not None):
            return None
        try:
            await asyncio.wait_for(job_store.ping(), timeout=3.0)
            return "ok", True
        except Exception:
            logger.warning("Readiness job-store check failed", exc_info=True)
            return "error", False

    async def _refresh_services() -> tuple[dict[str, str], list[bool]]:
        result = await _probe_services()
        state["services"] = (time.monotonic(), result)
        return result

    async def _cached_services() -> tuple[dict[str, str], list[bool]]:
        # /ready is public, so anonymous traffic must not multiply requests to
        # OCR and the stores: one probe round answers every call for a short
        # while, and concurrent calls share the round in flight. The round is
        # the same for both views; what a caller sees is decided per request.
        cached: tuple[float, tuple[dict[str, str], list[bool]]] | None = state.get("services")
        if cached is not None and time.monotonic() - cached[0] < _READINESS_PROBE_TTL_SECONDS:
            return cached[1]
        probe = state.get("services_probe")
        if probe is None or probe.done() or probe.get_loop() is not asyncio.get_running_loop():
            probe = asyncio.ensure_future(_refresh_services())
            state["services_probe"] = probe
        # A caller that disconnects must not cancel the round others wait on.
        return await asyncio.shield(probe)

    async def _cached_classifier() -> tuple[str, bool]:
        # A cached ``ok`` stands: re-probing it on every request would put
        # model resolution on the probe path. Anything else is retried after a
        # bounded interval, so a probe that raced worker startup (or a local
        # path that has since appeared) recovers without a restart.
        cached: tuple[float, tuple[str, bool]] | None = state.get("classifier_check")
        if cached is not None:
            checked_at, verdict = cached
            if (
                verdict[0] == "ok"
                or time.monotonic() - checked_at < _CLASSIFIER_CHECK_RETRY_SECONDS
            ):
                return verdict
        result = await asyncio.to_thread(
            classifier_artifact_readiness,
            Settings,
            standard=resolve_mode(Settings, backend="cloud") == "standard",
        )
        state["classifier_check"] = (time.monotonic(), result)
        return result

    @app.get("/ready")
    async def ready(request: Request):
        # Disclose per-service health + build_sha only to authenticated callers.
        # check_bearer returns None both when auth is disabled (dev, single-tenant)
        # and when a valid bearer is presented; a non-None detail string means the
        # anonymous caller gets status-only (audit L1).
        include_detail = check_bearer(request.headers.get("authorization")) is None
        service_checks, service_results = await _cached_services()
        classifier_status, classifier_ok = await _cached_classifier()

        # A fresh dict (the probe round is shared), in the usual order: ocr,
        # classifiers, then the stores. If the managed inference worker is
        # restarting or dead, fail closed so load balancers stop routing here.
        checks = {"ocr": service_checks["ocr"], "classifiers": classifier_status, **service_checks}
        worker = getattr(server, "worker", None)
        worker_ok = True if worker is None else bool(worker.ready)
        if not worker_ok:
            checks["worker"] = "not_ready"
        all_ok = worker_ok and classifier_ok and all(service_results)
        status = "ready" if all_ok else "not_ready"
        return Response(
            content=json.dumps(
                readiness_payload(
                    status,
                    checks,
                    Settings,
                    include_detail=include_detail,
                    mode=resolve_mode(Settings, backend="cloud"),
                )
            ),
            media_type="application/json",
            status_code=200 if all_ok else 503,
        )

    async def _close_readiness_resources() -> None:
        client = state.pop("http_client", None)
        if isinstance(client, httpx.AsyncClient) and not client.is_closed:
            await client.aclose()
        cache = state.pop("cache", None)
        if cache is not None:
            close = getattr(cache, "close", None)
            if callable(close):
                res = close()
                if asyncio.iscoroutine(res):
                    await res

    _compose_lifespan_cleanup(app, _close_readiness_resources)


#: The import names the ``serve`` extra provides, and the packages they come from.
_SERVE_EXTRA_MODULES = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "python_multipart": "python-multipart",
}


def require_serve_extra() -> None:
    """Stop with an install hint when the ``serve`` extra is not installed."""
    import importlib.util

    missing = [
        package
        for module, package in _SERVE_EXTRA_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        from bibr.exceptions import ConfigurationError

        raise ConfigurationError(
            f"bibr serve needs the optional 'serve' dependencies (missing: {', '.join(missing)}) "
            "— install them with: uv tool install 'bibr[serve]' "
            "(in a source checkout: uv sync --extra serve; with pip: pip install 'bibr[serve]')."
        )


def main():
    """CLI entry point for ``bibr serve``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="bibr serve",
        description="bibr HTTP API — scientific paper extraction pipeline",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind to (default: %(default)s)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind to (default: %(default)s)"
    )
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--standard",
        action="store_true",
        help="Serve in standard mode (default): local metadata extraction with no LLM call "
        "(PIPELINE_MODE=standard). OCR (--ocr text-layer vs configured OCR_BASE_URL / "
        "OCR_BACKEND) and Crossref enrichment remain configured separately. A request's "
        "mode field can still ask for xl where an LLM is configured.",
    )
    run_mode.add_argument(
        "--lite",
        dest="standard",
        action="store_true",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    run_mode.add_argument(
        "--fast",
        dest="standard",
        action="store_true",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    run_mode.add_argument(
        "--xl",
        action="store_true",
        help="Serve in XL mode: adds OCR and the configured LLM for uncertain fields "
        "(PIPELINE_MODE=xl). Refuses to start with no LLM configured.",
    )
    run_mode.add_argument(
        "--full",
        dest="xl",
        action="store_true",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--ocr",
        choices=["text-layer"],
        help="text-layer: read each PDF's own text layer and contact no OCR server "
        "(OCR_BACKEND=text-layer). Reads born-digital PDFs and eligible searchable scans; "
        "image-only scans are refused with code scan_needs_ocr. A standard server with none of "
        "OCR_BACKEND, OCR_MODEL, OCR_PROFILE and OCR_BASE_URL set does this by default. An OCR "
        "server is chosen with OCR_BASE_URL.",
    )

    args = parser.parse_args()
    require_serve_extra()

    # The worker (a fresh interpreter) reads the mode from the environment.
    chosen_mode: RunMode | None = "standard" if args.standard else "xl" if args.xl else None
    if chosen_mode:
        os.environ["PIPELINE_MODE"] = chosen_mode
    if args.ocr:
        os.environ["OCR_BACKEND"] = args.ocr

    from bibr.config import Settings
    from bibr.serve.auth import validate_bind_auth
    from bibr.serve.logsetup import configure_serve_logging

    if chosen_mode:
        # Settings may have been built before the flag was parsed; the master's
        # own copy follows the flag too.
        Settings.pipeline.mode = chosen_mode
    if args.ocr:
        Settings.ocr.backend = args.ocr

    # The CLI's own logging setup never runs for `serve`; install the serve sink
    # first so every warning below (and every bibr.* record) is formatted and
    # scrubbed rather than falling through logging.lastResort.
    configure_serve_logging(Settings)

    validate_bind_auth(args.host, Settings.auth.api_key)

    server = build_server()
    from bibr.serve.pipeline import SERVE_HTTP_BACKEND, serve_ocr_route

    if serve_ocr_route(Settings) == SERVE_HTTP_BACKEND:
        logger.info("OCR route: the OCR server at OCR_BASE_URL")
    else:
        logger.info(
            "OCR route: text layer (no OCR server; image-only scanned PDFs are refused). "
            "Set OCR_BASE_URL to send regions to an OCR server instead."
        )
    logger.info("bibr serving on %s:%d", args.host, args.port)

    # One API process: upload-root ownership, dispatch tracking, admission,
    # readiness state and optional jobs are process-local. log_config=None
    # keeps uvicorn from installing its own handlers, so its records propagate
    # to the serve sink (formatted, scrubbed) instead. uvicorn handles SIGTERM
    # as it does Ctrl-C, and the worker is stopped once it has shut down.
    server.run(
        host=args.host,
        port=args.port,
        log_level=Settings.SERVE_LOG_LEVEL,
        log_config=None,
        ready_line=_ready_line(_display_base_url(args.host, args.port)),
    )

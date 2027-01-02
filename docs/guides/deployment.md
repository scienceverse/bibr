# Production deployment

`bibr serve` runs the pipeline that `bibr chew` runs behind an HTTP API, for
other programs, a team or a web front end. It needs no other infrastructure:
by default it serves in standard mode (local models only, no LLM and
no API key) and reads each PDF from its own text layer, on a CPU. An OCR
server (for scanned PDFs), an LLM (XL mode) and Redis caching are optional additions.
This guide covers running it: the API itself, its concurrency model,
authentication, the OCR server, the bundled Docker stack, reference
extraction at scale, and hardware sizing.

## One-machine API

```bash
bibr serve                                                  # wait for "bibr serve is ready"
curl http://127.0.0.1:8000/health                           # ok
curl -X POST http://127.0.0.1:8000/papers/extract -F "file=@paper.pdf" -o paper.json
```

The interactive API docs are at <http://127.0.0.1:8000/docs>, and `GET /`
lists the main paths. The server loads its models before it answers: the line
`bibr serve is ready: http://127.0.0.1:8000  (API docs …)` comes once the
inference worker is ready and requests are answered. Stop it with Ctrl-C, or
SIGTERM (`kill <pid>`, `docker stop --time 40`): requests in flight get
30 seconds to finish, then the API and the inference worker stop.

This starts a FastAPI application, served by uvicorn, exposing the full
extraction pipeline over HTTP, bound by default to loopback at
`127.0.0.1:8000`. It needs the `serve` extra (`uv tool install 'bibr[serve]'`,
or `uv sync --extra serve` in a source checkout); without it `bibr serve` exits
with that hint. `--host` and `--port` set the bind address; the other flags
choose the run mode and the OCR route:

| Flag | Description | Default |
|---|---|---|
| `--host` | Address to bind to: `127.0.0.1`, `0.0.0.0` or `::` | `127.0.0.1` |
| `--port` | Port to bind to | `8000` |
| `--standard` | Use local metadata extraction with no LLM checks. Check OCR and enrichment settings separately (`PIPELINE_MODE=standard`) | follow `PIPELINE_MODE` (default: `standard`) |
| `--xl` | Serve in XL mode, with OCR and the configured LLM; refuses to start with none (`PIPELINE_MODE=xl`) | follow `PIPELINE_MODE` (default: `standard`) |
| `--ocr text-layer` | Read each PDF's own text layer and contact no OCR server (`OCR_BACKEND=text-layer`); a scanned PDF is refused | text layer for a standard server with no OCR setting, else the server at `OCR_BASE_URL` |

With neither flag, `PIPELINE_MODE` defaults to `standard` (set `PIPELINE_MODE=xl`
to serve XL by default, or `PIPELINE_MODE=auto` to follow whether an LLM is
configured). A request can name its own `mode` form field (`standard` or `xl`);
`mode=xl` on a server with no LLM is refused with a 400 before any job is created, and
`/ready` names the server's mode to authenticated callers only.

The worker warms local models for its default request. Standard mode
loads the front-matter tagger and maps LLM reference settings to the
local parser. With `REF_PARSE_STRATEGY=off`, the worker skips the NER
parser. A request that overrides the defaults can still load a model
on first use. Set `BIBR_SERVE_PRELOAD_STANDARD=0` to skip this warmup.

```bash
bibr serve --host 127.0.0.1 --port 9000
```

Binding to a non-loopback address is refused unless `AUTH_API_KEY` is set
and is at least 32 characters long. Core installs run local layout and
classifiers through ONNX Runtime, and so does the bundled serve image by default;
see [local model runtime](configuration.md#local-model-runtime).
Add `cache` to use Redis and `mcp` for the optional agent endpoint.

The REST surface itself — `/papers/extract`, the async job API, health
and readiness probes, request/response shapes, caching, and error codes —
is documented in the [REST API reference](../reference/rest-api.md); this
page focuses on running the server. `/ready` checks the OCR endpoint,
configured classifier artifacts, and Redis when response caching is enabled.
With `AUTH_API_KEY` set, callers without a valid bearer token get only the overall
status. Authenticated callers, and all callers of a server without a key, also get
`checks`, `mode` and `build_sha` (from `BIBR_BUILD_SHA`). The OCR, Redis
and job-store results are reused for 2 seconds, so probe traffic, which needs
no credentials, cannot multiply requests to those services.

## Upload ingress and worker handoff

`POST /papers/extract` is the public `multipart/form-data` ingress. It hands
each upload to the inference worker as a private descriptor; there is no second
upload API, and the old private dispatch path `POST /_bibr/inference` answers
`404` like any other unknown path.

The API process accepts exactly one `file` part, an optional `companion_pdf`
for XML and the eleven documented options, each at most once. It ignores
unknown text fields, up to 27 text parts in all. A duplicate field, an
unexpected file, more text parts or any option value over 64 bytes is
rejected with `400` before descriptor creation.
Starlette retains at most 1 MiB of each file in API memory by default before
its multipart spool rolls to disk, then bibr streams it into an owner-only
directory inside the temporary directory. When a clean-up removes it from under a
running server, the next upload makes it again (and refuses a folder replaced by
a symlink or another user); the temporary directory itself must stay. The default
limits are separate:

| Variable | Default | Applies to |
|---|---:|---|
| `PIPELINE_MAX_FILE_SIZE` | 50 MiB | Combined file bytes after multipart parsing |
| `PIPELINE_MULTIPART_OVERHEAD_BYTES` | 1 MiB | Extra headroom for boundaries, headers, and form fields |
| `PIPELINE_UPLOAD_SPOOL_MEMORY_BYTES` | 1 MiB | Upload bytes retained in API memory before disk spill |

Consequently, the default complete multipart-body envelope is 51 MiB while the
uploaded files together remain capped at 50 MiB. Increasing envelope headroom does not
increase the accepted file size. With `MCP_ENABLED=true` the envelope grows to
fit a 50 MiB file in base64 form (about 68 MiB), because `chew_paper` carries
its upload inside a JSON-RPC body; the file limit is unchanged.

Only an opaque descriptor crosses the pipe to the inference worker: the
canonical UUID, filename, byte size, SHA-256, and extraction options. Neither
file content nor a filesystem path is queued. The worker derives the owned
path from the UUID, opens only a regular non-symlink file, reads and verifies
it once, and deletes it after that read even when integrity validation fails.
The API-side store leases each persisted UUID through synchronous dispatch or
the complete queued-job lifetime. Stale sweeping skips leased entries and only
removes unowned orphans; remove, completion, failure, queued discard, and
shutdown release ownership. The original Starlette spool is closed immediately
after private persistence, before long-running inference begins. Graceful
application shutdown removes remaining entries and the temporary root.

The API process binds the port, starts the worker and waits for its models to
load before it takes connections; a worker whose setup fails stops the start.
When the worker dies, every request in flight on it is answered at once with a
`503` whose detail has the code `inference_worker_stopped` (so `bibr batch
--serve-url` resubmits it, a bounded number of times, as it does a job whose
replica died), `/health` answers `503`, and new extract requests get a `503`
until a worker is ready again. With
`PIPELINE_RESTART_WORKERS=false` (the default) the server then stops with exit
status 1, for an external supervisor to restart; with `true` a new worker is
started in place. New async jobs, and those that no worker had taken yet, then
stay `queued` until it is ready; after 10 minutes without one they fail with a
`503` too. Neither replays a lost request: uploads and dispatch are
process-local. Redis-backed job status/results can survive an instance restart,
but do not replay a lost upload.

An invalid paper or an upstream error leaves the worker available for the next
request. If a local model loses its CUDA context during startup, the worker
fails setup before it reports ready. If that happens while serving, the worker
exits with status 76 and leaves the incomplete result out of the cache.
Requests in flight get the same `503` and a fresh worker reads the next papers.
With `PIPELINE_RESTART_WORKERS=false`
this needs a supervisor that starts the server again when it exits, such as
Docker's `restart: unless-stopped` or systemd's `Restart=on-failure`. Docker does
not restart a container for being `unhealthy`. `/ready` does not read a paper: to
know that papers are read, send a small one at regular times and alert on failure.

The worker boundary (status and detail of a worker error, the generic `500`,
the `504` for a request that waited past `PIPELINE_TIMEOUT` for the worker, the
death and restart paths) is covered by real spawned-process tests
(`tests/serve/test_worker_contract.py`).

## Concurrency model

`BibrPipelineAPI` runs as a single async worker that serves many requests
concurrently on one event loop, overlapping the I/O-bound stages
(OCR/LLM/Crossref HTTP calls) instead of blocking one request at a time.
The GPU-bound stages — layout detection and sentence segmentation — don't
duplicate this way: they route through a shared `GpuBatcher` (one
collector coroutine + one worker thread per model) that serializes
forward passes and coalesces concurrent requests' pages/texts into fuller
batches, so peak VRAM stays bounded to one batch regardless of how many
requests are in flight. When a batch fails, each of its items is run once on
its own, so a page or text that breaks the model fails only the request it
came from.

Scale concurrency with these settings:

| Variable | Default | Meaning |
|---|---|---|
| `PIPELINE_MAX_ACTIVE_UPLOADS` | `8` | Fail-fast API-server admission cap applied before multipart parsing; excess uploads receive `429`. An upload that sends nothing for 60 seconds, or does not finish within 10 minutes, is answered `408` and gives its place back. Also covers the MCP chew tools: a large `/mcp` body holds a slot while it is received, and the tool holds one during extraction. |
| `PIPELINE_MAX_INFLIGHT_REQUESTS` | `8` | Max requests running the pipeline concurrently per worker (`0` = unlimited). Bounds peak host RAM (page images) under an upload flood. |
| `PIPELINE_RESTART_WORKERS` | `false` | On worker death, stop the server for a supervisor to restart (`false`) or start a new worker in place (`true`). The requests in flight on the dead worker get a `503` either way; with `true`, async jobs still in the queue wait for the new worker. |
| `PIPELINE_MAX_PAGES` | `200` | Hard per-file processing cap for compact many-page PDF protection. |
| `LAYOUT_MAX_RENDER_PIXELS` | `25000000` | Pixel budget for one rasterized PDF page. A page over it (or over `LAYOUT_MAX_RENDER_DIMENSION` on a side) at the configured DPI renders at the largest DPI that fits, down to 24, with a `PAGE_DPI_REDUCED` warning; a page that does not fit even at 24 DPI is rejected before rasterization. |
| `LAYOUT_MAX_RENDER_DIMENSION` | `10000` | Largest rasterized width or height for one PDF page, handled like `LAYOUT_MAX_RENDER_PIXELS`. |
| `LAYOUT_BATCH_TIMEOUT_MS` | `5` | Coalescing window for the layout `GpuBatcher` — how long it waits for more concurrent pages before flushing a partial batch. |
| `BIBR_GPU_LAYOUT_PREPROCESS` | `1` | Use GPU resizing for compatible PP-DocLayoutV4 ONNX models on CUDA. Set to `0` for CPU resizing. The server selects a single queue format when the detector starts. Restart the worker after changing this setting. |
| `SEGMENTER_BATCH_TIMEOUT_MS` | `5` | Same coalescing window for the sentence segmenter's `GpuBatcher`. |
| `LLM_MAX_CONCURRENCY` | `6` in serve | Shared limit for concurrent LLM calls. An explicit setting overrides the server default. |
| `JOBS_MAX_RUNNING` | `8` | Maximum async jobs dispatched to inference at once. |
| `JOBS_MAX_ACTIVE` | `32` | Maximum queued plus running async jobs. |
| `JOBS_MAX_RETAINED` | `1024` | Maximum completed job results kept, in memory or, with `JOBS_STORE=redis`, across all replicas. The oldest are evicted first. |
| `JOBS_DEDUPE_INFLIGHT` | `false` | Answer an upload whose file, filename and options match a job this replica still has queued or running with that job. Single-tenant deployments only: every caller shares the one API key. |

`PIPELINE_MAX_PAGES` caps the requested processing range; raise it explicitly
for longer documents and size memory for the concurrent file count.
`PIPELINE_TIMEOUT` (default 300 seconds) bounds a whole extraction request,
not only the pipeline run: time spent waiting for a
`PIPELINE_MAX_INFLIGHT_REQUESTS` slot or for an identical extraction (the
response cache's single-flight) counts against it, and a request that runs
out answers `504`.

### Why there is no worker-count setting

`bibr serve` runs **exactly one inference worker**, pinned in `build_server()`
and not configurable. That is a deliberate design point, not a conservative
default, so scale with the async concurrency settings above instead.

Additional workers would duplicate model weights and runtime memory, and split
the requests that the shared batchers combine. The supported scaling controls
are async request concurrency, model batch sizes, and the coalescing windows.

`PIPELINE_WORKERS_PER_DEVICE` was removed. Left in an existing `.env` it is
ignored rather than rejected, but it no longer does anything and should be
deleted.

`bibr serve` always uses one HTTP API-server process, even when jobs are
disabled. The upload root, leases,
dispatch tracker, admission accounting, readiness state, and the job queue are
process-local and share one destructive cleanup lifecycle. To add capacity
beyond one instance, run more *instances* of `bibr serve` — each with its own
API process, inference worker, and upload root — behind a load balancer, and
share job state between them through Redis as described next.

## Multiple bibr-serve replicas

One instance scales by async concurrency (above). Past that, run several
instances — *replicas* — behind a load balancer. `/papers/extract` needs
nothing extra: each request is served entirely by the replica that receives
it. The async job API does, because a status poll can land on a different
replica than the upload did. `JOBS_STORE=redis` moves job state into a Redis
that every replica shares:

| Shared through Redis | Stays on the replica that took the upload |
|---|---|
| Job status and timestamps (`GET /papers/jobs/{id}`) | The uploaded file, in that replica's owner-only temporary directory |
| Results (`GET /papers/jobs/{id}/result`; stored Zstd-compressed under their own key) | Execution: the replica's own `JOBS_MAX_RUNNING` dispatcher runs the job through its inference worker |
| The active-job cap: `JOBS_MAX_ACTIVE` counts queued + running jobs across all replicas | Admission (`PIPELINE_MAX_ACTIVE_UPLOADS`) and the in-flight limits |
| Retention: `JOBS_TTL_SECONDS`, `JOBS_MAX_RETAINED`, `JOBS_MAX_RETAINED_BYTES` bound the whole namespace, oldest first | |

Every job status carries `replica`, the id of the instance executing it.

```bash
# .env on every replica
JOBS_STORE=redis
# Redis for job state. Unset it to reuse the cache's REDIS_URL / REDIS_PASSWORD
# (the usual choice); set it to keep job state on a separate Redis or database.
# REDIS_PASSWORD is added to it when it names the same host and port as REDIS_URL.
JOBS_REDIS_URL=redis://redis-host:6379/1
JOBS_KEY_PREFIX=bibr:jobs   # identical on every replica that shares a namespace
JOBS_REPLICA_ID=api-1       # optional; defaults to <hostname>:<pid>
```

Point the load balancer at every replica's `/ready` and use plain round-robin;
no session affinity is needed. A replica that cannot reach the job store reports
`"jobs_store": "error"` (HTTP `503`) there, and until Redis is back its job routes
answer `503 {"detail": "job store unavailable"}` — the upload is dropped and nothing
is queued, so the client can simply retry. Every job-store call is bounded by
`REDIS_CONNECT_TIMEOUT_SECONDS` + `REDIS_SOCKET_TIMEOUT_SECONDS`, the same budgets
the response cache uses, so a stalled Redis cannot wedge a request. TLS termination,
the bearer token, and `/papers/extract` are unchanged. Replicas that share a Redis
but must not see each other's jobs (staging next to production, say) get distinct
`JOBS_KEY_PREFIX` values.

If Redis is temporarily unreachable as a job finishes, the replica retries
recording the outcome with backoff for up to a minute. Only the replica
holding the job's lease can record a worker result. Any replica can cancel
a queued job. Once a job finishes, a delayed worker or duplicate write
cannot change its verdict, replace the result or extend its retention time.

Two consequences of keeping execution on the receiving replica:

- Each queued/running job carries a one-minute lease in Redis that the replica
  executing it keeps renewing. A replica that *crashes* mid-job (or cannot reach
  Redis for longer than that minute) stops renewing; once the lease runs out, the
  next poll for the job or upload to any replica marks the job `failed` with `503` and
  `{"detail": "replica lost the job before it finished", "error_code": "job_lost"}`
  and frees its cap slot, so clients know to resubmit. Jobs accepted by a replica
  running a bibr release without job leases still wait for the 24-hour safety TTL
  (mixed versions during a rolling upgrade are fine). A clean
  shutdown fails the jobs it abandons at once, with `503 replica shut down before the
  job finished` (it gives up after five seconds if Redis does not answer, and leaves
  the rest to the leases). Drain a replica before stopping it (stop routing new
  uploads to it, let its running jobs finish) to avoid even that.
- Work spreads by which replica receives the upload, not by queue depth.

**ROR request budget.** ROR matching, which runs with enrichment on, keeps its
request budget per process: each replica, like each `bibr batch` or `bibr chew`
process, sends at most 1000 ROR requests per 5 minutes (2000 with
`ROR_CLIENT_ID`), and a replica's concurrent requests and `JOBS_MAX_RUNNING`
jobs share that one budget. ROR allows 2000 requests per 5 minutes per IP
address, shared by every bibr process and any other ROR client behind one
outgoing address, so with N of them set `ROR_REQUESTS_PER_5MIN` to at most
2000/N on each (500 for four replicas). If ROR still answers 429, that process
pauses ROR lookups for 5 minutes (api.ror.org sends no `Retry-After`) and
halves its budget, not below 50. The first ROR lookup after an hour without a
429 doubles it back, and the next doubling needs another such hour, up to the
setting, so a process that sat idle for hours gains one doubling, not one per
idle hour. A 403 means ROR has blocked the address, or `ROR_URL` names a
wrong path: the process logs a warning that quotes ROR's answer and pauses ROR
lookups for 5 minutes, without halving. Strings skipped during a pause stay
unmatched, and the paper gets `ROR_MATCHING_FAILED`.

**Follow-up (not implemented): a shared queue.** Letting an idle replica execute a
job another replica accepted would need the upload bytes on shared storage and a
Redis work queue with a visibility timeout, so a dead replica's jobs are re-run
instead of stranded. The job record already separates state from executor; the
queue and the upload hand-off are the missing pieces.

## Logging and metering

`bibr serve` configures one log sink per process: the API process and the
spawned inference worker each write formatted lines (`time level logger:
message`) to stderr, where Docker and systemd collect them. `SERVE_LOG_LEVEL`
(default `info`) sets the level for bibr's own loggers and is handed to
uvicorn; HTTP client libraries are held at `warning` so request URLs are
not logged. Every sink carries the secret scrubber, so bearer tokens, API-key
headers, URL credentials, `?key=`-style query strings and URL signatures,
quoted `"api_key": "…"` entries (any key ending in `api_key`, `token`,
`secret` or `password`) and known key shapes (Google, OpenAI, Anthropic,
Groq, Hugging Face, GitHub, AWS access key IDs) are masked before they are
written, tracebacks included. Enrichment warnings in the export name
a failed lookup by its error type and HTTP status, not by its request URL.

Metering (`METER_ENABLED`, default on) emits one JSON line per HTTP request
from the API process and one per extraction — with LLM token usage — from the
worker. With `METER_LOG_PATH` unset they go to stderr with the other logs; set
it to route them to size-rotated JSONL files instead (`METER_LOG_MAX_BYTES`,
`METER_LOG_BACKUP_COUNT`). The API process writes `METER_LOG_PATH` itself
(request records), while the worker writes the sibling
`<stem>.worker<suffix>` file (extraction records, the only ones carrying
`llm_usage_totals`): each process rotates only its own file, so tallying
usage from `METER_LOG_PATH` alone misses every extraction — read both files.
Metering does not follow `SERVE_LOG_LEVEL`.

## Authentication

```bash
# .env
AUTH_API_KEY=<output of: openssl rand -hex 32>
```

When `AUTH_API_KEY` is set, every route except `/health` and `/ready`
requires an `Authorization: Bearer <token>` header — the probes stay open
so orchestrators (Docker, Kubernetes) can check liveness/readiness without
credentials.

```bash
curl -X POST http://localhost:8000/papers/extract \
  -H "Authorization: Bearer your-secret-token" \
  -F "file=@paper.pdf"
```

Without `AUTH_API_KEY` the server binds only `127.0.0.1`, and it refuses
requests that a web page open in your browser could make on your behalf: any
request whose `Host` header is not `localhost`, `127.0.0.1` or `[::1]` (any
port; a DNS-rebinding page sends its own) gets a `421`, and a `POST` or other state-changing
request from another site's `Origin` (or with `Sec-Fetch-Site: cross-site`)
gets a `403`. REST routes and `/mcp` apply the same rule. `bibr batch
--serve-url`, MCP clients, curl, and your own browser on
`http://127.0.0.1:8000/docs` keep working; origins listed by name in
`CORS_ORIGINS` are accepted too, but `CORS_ORIGINS=*` admits none here. To
put a reverse proxy or tunnel in front of the server, set `AUTH_API_KEY`:
with a key the bearer token is the boundary and these checks are off.

When `ENVIRONMENT=production`, the server refuses to start at all unless
its production hardening checks pass:

- `AUTH_API_KEY` is set — an unauthenticated production deployment is
  refused outright, and the key must be at least 32 characters.
- `REDIS_PASSWORD` is set.
- `CORS_ORIGINS` does not contain `*` — set it to an explicit list of
  allowed origins instead.

## MCP endpoint (optional)

With the `mcp` extra installed (`Dockerfile.serve` bakes it in, so the
Compose image needs no custom build), `MCP_ENABLED=true` mounts a
[Model Context Protocol endpoint](mcp.md#remote-mcp-on-bibr-serve) at
`/mcp` (streamable HTTP), so remote agents can chew and query papers as
tools. It shares the bearer auth above and dispatches extraction through
the same worker path as `POST /papers/extract`.

## OCR server

`bibr serve` reads PDFs by one of two routes, fixed when the server starts.

**The text layer, with no OCR server.** A standard server where nobody chose an OCR
route (none of `OCR_BACKEND`, `OCR_MODEL`, `OCR_PROFILE` and `OCR_BASE_URL` is
set) reads each PDF from its own text layer, as a standard `bibr chew` does. So
does any server started with `bibr serve --ocr text-layer` or
`OCR_BACKEND=text-layer`. This needs no GPU and no second service:

```bash
bibr serve                    # standard mode, no OCR setting: the text layer
bibr serve --ocr text-layer   # the text layer, whatever else is configured
```

On this route `/ready` reports `ocr: not_used (text layer)` and probes no OCR
server, and `OCR_BASE_URL` is neither validated nor contacted. Born-digital
PDFs only: a local table model and a local formula model read tables and display
formulas (see `LIMITATIONS.md`), and a scanned PDF is answered with
`422` and `error_code: scan_needs_ocr`. A request's `mode` field does not
change the route.

A standard server reads the title, the authors and the abstract with the
front-matter tagger alone. When the model named by `ML_FRONT_TAGGER_MODEL_ID`
is not on the machine, `/ready` answers `503` with `classifiers:
failed_required`, whatever `ML_CLASSIFIERS_REQUIRED` says: the server would
otherwise return every paper with those three fields empty. Setting
`ML_FRONT_TAGGER_MODEL_ID` to null serves without the tagger on purpose.

An XL server with one of bibr's own models asks the tagger first, and the LLM for what the
tagger misses (`ML_FRONT_TAGGER_MODE`). Without the tagger's model it asks the LLM for
everything; `/ready` stays `200` and says `classifiers: degraded`.

**An OCR server.** Every other server sends the PDF regions that need
recognition to the external OCR service at `OCR_BASE_URL` (default
`http://localhost:8080`; Compose overrides it with its private `bibr-ocr`
service name). `bibr serve` has no in-process OCR model. Native document
formats skip OCR, and eligible PDF regions use embedded text; the server checks
the OCR service in `/ready`. A PDF job needs that service to be reachable, even
for a born-digital paper: tables, formulas and regions without usable embedded
text go to OCR, and when the service cannot be reached the whole job fails
after about two minutes with `OCR server is unreachable`. A standard server with an
OCR server on the default address must say so (`OCR_BASE_URL=http://localhost:8080`),
or it reads the text layer.

`OCR_BASE_URL` is the server **root**: bibr appends `/v1/models` and
`/v1/chat/completions` itself and probes `/health` at the root, so do not
include a `/v1` suffix (a trailing `/v1` is stripped with a warning). For a
PaddleOCR-VL-1.8 service behind an OpenAI-compatible endpoint, name the server
family with `OCR_BACKEND=paddle-http`; that alone selects the Paddle served-model
alias and profile, and `OCR_MODEL` / `OCR_PROFILE` override them:

```bash
OCR_BACKEND=paddle-http
OCR_BASE_URL=https://ocr.example.internal
OCR_MODEL=paddle-ocr-vl-1.8   # optional under paddle-http
OCR_PROFILE=paddle            # optional under paddle-http
```

The bundled `bibr-ocr` Compose service is an explicit GLM-OCR compatibility
deployment — an SGLang server, GPU required — covered in [Docker
deployment](#docker-deployment) below. To use it or another GLM service, opt
in explicitly:

```bash
python -m sglang.launch_server \
  --model zai-org/GLM-OCR \
  --revision ca5d8b3e287e52589e37c28385d9655ee4372f9d \
  --port 8080 --served-model-name glm-ocr

OCR_BACKEND=glm-http
OCR_MODEL=glm-ocr
OCR_PROFILE=glm
```

If your server serves a model under a different name, set `OCR_MODEL` to
match. On a mismatch `/ready` answers `503` with `model_missing (<model>)`, and an
extraction that needs OCR fails with `502` once `PIPELINE_DEPLOYMENT_READY_TIMEOUT`
(120 seconds by default) is over. Custom aliases additionally require `OCR_PROFILE`
so bibr can choose the correct prompt and output normalizer.

Remote OCR URLs must use HTTPS by default. Set `OCR_API_KEY` to send a
bearer token. Plain HTTP to a non-loopback host requires the explicit
`OCR_ALLOW_INSECURE_HTTP=true` override and should only be used on a trusted
private network.

The local `paddle-*` and `glm-*` backends, and the cloud vision OCR providers
(`gemini`/`openai`/`anthropic`), are `bibr chew` options for single-machine
runs; off the text-layer route, `bibr serve` always expects an external HTTP OCR endpoint. Its runtime
selection is explicit, so serving GLM does not create a silent per-request GLM
fallback for a configured Paddle endpoint.

## Docker deployment

The public release provides Dockerfiles and Compose configuration for
building locally. Prebuilt GHCR images are not part of the release.
Start from the source of the release you want: replace `<VERSION>` with a
version number such as `0.9.3`, without the `v` that the tags in the
[release list](https://github.com/scienceverse/bibr/releases) carry
(`bibr --version` prints the one you have installed):

```bash
git clone --branch v<VERSION> --depth 1 https://github.com/scienceverse/bibr.git
cd bibr
```

`docker-compose.yml` defines three services:

| Service | Built from | Purpose | Enabled by |
|---|---|---|---|
| `redis` | `redis:7-alpine` | Response caching | Always (no profile) |
| `bibr-ocr` | `Dockerfile.ocr` | SGLang server for GLM-OCR | `--profile ocr` |
| `bibr-serve` | `Dockerfile.serve` | HTTP API + pipeline orchestrator + GPU models (layout, segmenter) | `--profile serve` |

Redis has no profile, so it always starts; `bibr-serve` and `bibr-ocr` are
opt-in via profile flags. Plain `docker compose up` therefore only starts
Redis — bring up the API and/or OCR sidecar explicitly:

```bash
# All-in-one on a single GPU host
cp .env.example .env      # set your LLM provider + API key
# Also set REDIS_PASSWORD and a 32+ character AUTH_API_KEY.
# Select the bundled GLM service explicitly in .env:
# OCR_BACKEND=glm-http
# OCR_MODEL=glm-ocr
# OCR_PROFILE=glm
# Remove a copied OCR_BASE_URL=http://localhost:8080 so Compose uses bibr-ocr.
docker compose --profile serve --profile ocr up -d --build

# Verify readiness (OCR, classifier artifacts, and enabled Redis cache)
curl http://localhost:8000/ready
```

Compose publishes the API on the host's loopback interface only
(`127.0.0.1:8000`): Docker bypasses host firewalls for ports it publishes on
`0.0.0.0`, and the API speaks plaintext HTTP with a bearer token. Put a
TLS-terminating reverse proxy in front for remote clients, or set
`BIBR_PUBLISH_HOST=0.0.0.0` when you deliberately want the port exposed.
`REDIS_PASSWORD` reaches `bibr-serve` as its own variable and is URL-encoded
into `REDIS_URL` at startup, so passwords containing `@`, `:`, `/`, `?`
or `#` work.

**Split deployment** (bibr-serve and the OCR server on different hosts):
the bundled OCR container has no published host port. Expose it through a
reverse proxy or an explicit Compose override before pointing another host at
it, and set the same `OCR_API_KEY` in the `.env` on both hosts: `bibr-ocr`
then rejects requests without it as a bearer token (its `/health` stays open
for health checks), and `bibr-serve` sends it. For example, publish port 8080
only on the GPU host's private interface:

```yaml
# compose.ocr-port.yml — replace the address with your GPU host's private IP
services:
  bibr-ocr:
    ports:
      - "10.0.0.10:8080:8080"
```

```bash
# Both hosts, in .env: OCR_API_KEY=<output of: openssl rand -hex 32>

# GPU host — OCR only
docker compose -f docker-compose.yml -f compose.ocr-port.yml --profile ocr up -d

# CPU (or smaller-GPU) host — API, pointed at the GPU host
# The bundled bibr-ocr server speaks plain HTTP; put a TLS-terminating
# reverse proxy in front of it if you need OCR_BASE_URL to be https://.
OCR_BASE_URL=http://10.0.0.10:8080 docker compose --profile serve up -d
```

This HTTP example relies on Compose's explicit
`OCR_ALLOW_INSECURE_HTTP=true` default for a trusted private network. For an
external endpoint, use HTTPS and set `OCR_ALLOW_INSECURE_HTTP=false`. Redis is
also private to the Compose network; plain `docker compose up` does not expose
a Redis port to a host-side `bibr chew` process.

`bibr-ocr` requests an NVIDIA GPU via Compose's device reservations
(`OCR_LOCAL_GPUS`, default `1`, also sets tensor parallelism) and needs
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
on the host. `bibr-serve`'s own GPU models (layout detector, sentence
segmenter) are lighter; building with `--build-arg WITH_GPU=true` swaps in
the `onnxruntime-gpu` build `uv.lock` pins, but the compose file only
declares a GPU device reservation for `bibr-ocr` — add one to `bibr-serve` too (or rely on
`nvidia` as the Docker default runtime) if you want its models on GPU as
well. Without a GPU, `bibr-serve` starts and its layout detector and
segmenter fall back to CPU (see `LAYOUT_USE_GPU` / `SEGMENTER_USE_GPU`
below). Compose always gives `bibr-serve` an `OCR_BASE_URL` (its private
`bibr-ocr` service unless you set another), so on a host without a GPU,
where `bibr-ocr` cannot run, choose one of two routes:

- **No OCR server (CPU only).** Read each PDF from its own text layer, as
  `bibr serve --ocr text-layer` does. Born-digital PDFs and eligible searchable
  scans work; an image-only scan is answered with `422` and
  `error_code: scan_needs_ocr`. In `.env`:

    ```bash
    OCR_BACKEND=text-layer     # takes precedence over OCR_BASE_URL: no OCR server is contacted
    REDIS_PASSWORD=...         # Compose runs with ENVIRONMENT=production,
    AUTH_API_KEY=...           # which requires both (the key: 32+ characters)
    ```

    ```bash
    docker compose --profile serve up -d --build    # no --profile ocr
    curl http://localhost:8000/ready                # "ready"; checks.ocr: not_used (text layer) with the token
    ```

- **An OCR server on another host**, set as `OCR_BASE_URL` (see the split
  deployment above).

The image builds on the ONNX stack by default: no PyTorch and no `ml` extra, every
model, layout included, runs on ONNX Runtime, and the image pins `ML_RUNTIME=onnx`.
`--build-arg ML_STACK=torch` builds the PyTorch stack, which can use torch.compile on
layout, and pins `ML_RUNTIME=torch`. It runs the default layout model,
PP-DocLayoutV4, too. On the Torch stack, to run PP-DocLayoutV3 instead, pass
`--build-arg LAYOUT_MODEL_ID=PaddlePaddle/PP-DocLayoutV3_safetensors
--build-arg LAYOUT_MODEL_REVISION=97d101e6db2642e162a1d05392d1b0231c91033e`. Either stack bakes the front-matter
tagger's `onnx/` bundle, which reads titles, authors and abstracts.

The image holds most of the models. It does not hold the table and formula models,
which a new container downloads when it first needs them, or the optimised copies
of the model graphs (several GB on a CPU). A new container writes those copies
again, in the `bibr` user's `~/.cache/bibr/ort_opt`, as it first loads each model.
To keep them between containers, mount a named volume at `/app/.onnx_models` (the
folder exists in the image and belongs to the `bibr` user) and set
`BIBR_ORT_CACHE_DIR=/app/.onnx_models/ort_opt`. Use a separate volume for each type
of processor. bibr keeps the copies of the processor types it can tell apart under
different names, but one folder shared by different machines is not tested.

### Environment variables

Set these in `.env` (run `bibr config example --full` or see the
[settings reference](../reference/settings.md) for the full list):

| Variable | Description | Default |
|---|---|---|
| `PIPELINE_MODE` | Run mode: `standard` (local metadata extraction), `xl` (OCR + LLM) or `auto` | `standard` |
| `LLM_PROVIDER` | LLM backend in XL mode: `google`, `openai`, `anthropic`, `groq` (needs the `groq` package, which the image does not hold), or `ollama` | `google` |
| `LLM_MODEL` | Model for the selected provider. Unset, it follows `LLM_PROVIDER`: `claude-haiku-5-5` for `anthropic`, `gpt-6-luna` for `openai`, `qwen/qwen3.8-27b` for `groq`, `qwen4:35b-a3b` for `ollama`. Set it for an `openai` provider with `LLM_BASE_URL` | `gemini-helium` |
| `GOOGLE_API_KEY` | Google AI API key (`google` provider; overridden if `LLM_API_KEY` is set) | — |
| `LLM_API_KEY` | OpenAI-compatible API key (`openai` provider); when set, takes precedence over `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, and `GROQ_API_KEY` | — |
| `ANTHROPIC_API_KEY` | Anthropic API key (`anthropic` provider; overridden if `LLM_API_KEY` is set) | — |
| `GROQ_API_KEY` | Groq API key (`groq` provider; overridden if `LLM_API_KEY` is set) | — |
| `OCR_BACKEND` | Which family of server sits at `OCR_BASE_URL`: `paddle-http` (Paddle alias + profile defaults) or `glm-http` (GLM defaults); or `text-layer` for no OCR server at all. `bibr serve` otherwise proxies over HTTP; the local `paddle-*`/`glm-*` runtimes are `bibr chew` only | `paddle` (GLM defaults for `bibr serve`; set `paddle-http` for a Paddle endpoint) |
| `OCR_BASE_URL` | External OCR server root URL, without a `/v1` suffix | `http://localhost:8080` (Compose: private `bibr-ocr`) |
| `OCR_MODEL` | Served model name | `glm-ocr`; `paddle-ocr-vl-1.8` under `OCR_BACKEND=paddle-http` |
| `OCR_PROFILE` | `paddle` or `glm`; required for custom aliases | inferred for known names |
| `OCR_API_KEY` | Bearer credential sent to a protected OCR server; Compose's `bibr-ocr` requires it when set | — |
| `OCR_ALLOW_INSECURE_HTTP` | Permit non-loopback plain HTTP (private networks only) | `false` (Compose: `true`) |
| `WTPSPLIT_MODEL` | Short wtpsplit name, full Hugging Face repo ID, or existing local bundle directory written as a path (absolute, or starting with `./`, `../` or `~`) | `scienceverse/bibr-sat-6l-sm-v31` |
| `WTPSPLIT_THRESHOLD` | Optional explicit sentence-boundary threshold in `[0, 1]` | wtpsplit model default |
| `WTPSPLIT_BLOCK_SIZE` | Optional explicit inference block size; set with `WTPSPLIT_STRIDE` | wtpsplit model default |
| `WTPSPLIT_STRIDE` | Optional explicit inference stride; set with `WTPSPLIT_BLOCK_SIZE` | wtpsplit model default |
| `AUTH_API_KEY` | API bearer token; at least 32 characters for network binds or production | — |
| `REDIS_PASSWORD` | Redis password (required when `ENVIRONMENT=production`) | — |
| `ENVIRONMENT` | `development` or `production` | `development` |

### Common commands

```bash
docker compose --profile serve --profile ocr logs -f bibr-serve  # tail logs
docker compose --profile serve --profile ocr up -d --build        # rebuild after code changes
docker compose down                                                # stop everything
docker compose down -v                                             # also clear the Redis cache volume
```

### Custom sentence segmenter

The scholarly multilingual `scienceverse/bibr-sat-6l-sm-v31` is the default (with pinned
commit, calibrated threshold `0.85`, and `256/128` windowing applied automatically). A
deployment can opt into another Hugging Face repo ID, upstream `sat-6l-sm`, or an existing
local ONNX bundle:

```bash
# Hugging Face deployment bundle
WTPSPLIT_MODEL=scienceverse/bibr-sat-science-en
WTPSPLIT_THRESHOLD=0.47
WTPSPLIT_BLOCK_SIZE=256
WTPSPLIT_STRIDE=128

# Local bundle containing model_optimized.onnx, config.json, and tokenizer assets
WTPSPLIT_MODEL=/models/bibr-sat-science-en
```

Sealed training bundles include `segmenter_manifest.json` with a calibrated `threshold`.
bibr validates its schema, optimized-model identity, every declared checksum, and the exact
bundle file set before loading; unsealed, tampered, path-escaping, or symlinked bundles are
rejected. A legacy manifestless local directory can still be selected explicitly, but it
supplies no manifest settings. Threshold precedence is an explicit Python constructor value,
then `WTPSPLIT_THRESHOLD`, then a validated local manifest. Windowing precedence is the
paired `WTPSPLIT_BLOCK_SIZE`/`WTPSPLIT_STRIDE` settings, then a validated local manifest. If
absent, bibr preserves wtpsplit's model defaults. Remote model IDs do not supply implicit
manifest settings, so set all three values from their release metadata. Every explicit
threshold must be between 0 and 1 inclusive, and stride cannot exceed block size.

To bake a full Hugging Face bundle into the serve image with the same resolver used at
runtime:

```bash
docker build -f Dockerfile.serve \
  --build-arg WTPSPLIT_MODEL=scienceverse/bibr-sat-science-en \
  -t bibr-serve:science .

# Or copy a bundle directory from the Docker build context into the image
docker build -f Dockerfile.serve \
  --build-arg WTPSPLIT_LOCAL_BUNDLE=models/bibr-sat-science-en \
  --build-arg WTPSPLIT_MODEL=/app/segmenter_bundle \
  -t bibr-serve:science-local .
```

`WTPSPLIT_LOCAL_BUNDLE` is a directory relative to the Docker build context. Alternatively,
mount a local bundle read-only at runtime and set its in-container path as
`WTPSPLIT_MODEL`. The v1 scientific bundle is English-only and bibr does not auto-detect
language or switch models per request. Roll back by setting `WTPSPLIT_MODEL=sat-6l-sm` and
removing `WTPSPLIT_THRESHOLD`, `WTPSPLIT_BLOCK_SIZE`, and `WTPSPLIT_STRIDE`.

### Production considerations

- Compose forces `ENVIRONMENT=production`; set `REDIS_PASSWORD`, a strong
  `AUTH_API_KEY`, and non-wildcard `CORS_ORIGINS` (see
  [Authentication](#authentication) above).
- Put a reverse proxy (nginx, Caddy) in front for TLS.
- `/health` (liveness) and `/ready` (readiness) are standard Docker/Kubernetes
  health-check endpoints.

## Reference extraction at scale

Reference segmentation and parsing have two independent controls:

```bash
# .env
REF_SEG_STRATEGY=geom   # "geom" (default) | "region" | "llm" | "crf"
REF_PARSE_STRATEGY=ner  # "ner" (default) | "llm" | "llm-chunked" | "ref-llm" | "off"
```

By default, segmentation runs on a local geometry model (`geom`), and parsing
runs on a local encoder-CRF model (`ner`), so a reference costs no LLM call. In XL
mode, bibr asks the LLM for help when the geometry model is unsure. There,
`REF_PARSE_STRATEGY=llm` parses the bibliography with the configured LLM, in
batches of `REF_PARSE_BATCH_SIZE` references (default `15`). Standard mode uses
`ner` instead. `REF_PARSE_STRATEGY=off` skips reference extraction: `bib` and
`bib_match` stay empty and `xref` holds no citations. Core metadata and links to
figures and tables stay. See [Architecture](architecture.md) for how the
segmentation cascade and parsing strategies fit together internally.

Crossref reference enrichment is off by default (`CROSSREF_ENRICH=false`):
requests get the extracted `bib` table with an empty `bib_match`. Set
`CROSSREF_ENRICH=true` to enrich every request, or let callers decide per
request with the `crossref=true|false` form field on `/papers/extract` (and
the `crossref` knob on the MCP `chew_paper`/`chew_url` tools), which
overrides the setting either way. The response cache keys on the effective
value, so an enriched and an unenriched result for the same file never
collide. Deployments that upgraded from a version where enrichment was on
by default must now set `CROSSREF_ENRICH=true` to keep that behaviour.

At volume, Crossref enrichment is rate-limited (`CROSSREF_RATE_LIMIT_RPM`,
default `200`). Until you set `CROSSREF_API_EMAIL`, the limit is 60 requests a
minute, also with an API key. The answers can be cached in Redis across requests:
set `CROSSREF_REDIS_CACHE=true` (off by default), and `CROSSREF_CACHE_REDIS_URL` if
that Redis is not the one at `REDIS_URL`.
With `REDIS_URL` set, every process that uses it shares one Crossref rate
limit through Redis. The LLM rate limit is shared per provider and model:
processes with the same `LLM_PROVIDER` and `LLM_MODEL` share one
`LLM_RATE_LIMIT_RPM` budget, and a process calling another provider or model
has its own. While a rolling upgrade from an earlier release is in progress,
old and new replicas meter LLM calls separately. If Redis stops answering, each
process keeps enforcing the limit on its own, logs one warning, and tries
Redis again every 30 seconds.
Both cache tiers also remember a DOI lookup's 404 for
`CROSSREF_NOT_FOUND_TTL_SECONDS` (default one day; `0` disables), so a
re-run does not spend a request on each DOI Crossref has no record of.
`CROSSREF_CONSOLIDATE` (`off`, `fill` or `replace`; default `off`) controls whether
accepted Crossref matches get merged back into `bib`, or left only in `bib_match`.
The `consolidate` form field on `/papers/extract` takes only `fill` or `replace`;
without it, a request follows the setting.
`CROSSREF_VERIFY` (default `true`) checks each reference's parsed volume,
issue and pages against its confident match before that: a value the parser
missed or misread is replaced by the match's value only when the reference
string prints it, and every comparison is recorded in
`extraction.diagnostics.verification`.

### Optional external resolver (`BIBR_RESOLVER_URL`)

bibr can query the optional bibr-resolver service for reference matching and
fall back to Crossref when unmatched. In the default non-authoritative mode
(`BIBR_RESOLVER_AUTHORITATIVE=false`), resolver searches and Crossref bulk DOI
lookups are prefetched concurrently so Crossref requests can still occur even
when the resolver finds a match; set `BIBR_RESOLVER_AUTHORITATIVE=true` to
treat a clean resolver miss as final. It's off by default — leaving
`BIBR_RESOLVER_URL` unset keeps bibr's enrichment behavior unchanged.
bibr-resolver is not publicly released yet, so leave `BIBR_RESOLVER_URL` unset
unless you run one. It is only queried when Crossref enrichment is on
(`--crossref` or `CROSSREF_ENRICH=true`).

| Env var | Default | Meaning |
|---|---|---|
| `BIBR_RESOLVER_URL` | _(unset)_ | Resolver base URL, e.g. `http://resolver-host:2010`. Unset = disabled. |
| `BIBR_RESOLVER_ENRICH` | `true` | Master gate; `false` disables even when a URL is set. |
| `BIBR_RESOLVER_TIMEOUT` | `30.0` | Per-request timeout (seconds). |
| `BIBR_RESOLVER_RETRIES` | `3` | Times a call is tried again after a busy answer (429/502/503/504), a timeout (once at most) or a dropped connection. `0` disables retries. |
| `BIBR_RESOLVER_RETRY_BACKOFF` | `1.0` | First wait (seconds) before a retry; it doubles each time, with jitter. A longer `Retry-After` in seconds from the resolver replaces it. No wait is longer than 30 s. |
| `BIBR_RESOLVER_MAX_CONCURRENCY` | `8` | Max resolver requests in flight across all papers in one bibr process. `0` = no cap. |
| `BIBR_RESOLVER_LIMIT` | `20` | Max candidates requested from `/search`. |
| `BIBR_RESOLVER_SEARCH_CONCURRENCY` | `4` | Max concurrent `/search` calls when prefetching one paper's title searches. |
| `BIBR_RESOLVER_SOURCES` | `crossref` | Comma-separated primary search sources. An empty list selects the resolver's default. |
| `BIBR_RESOLVER_FALLBACK_SOURCES` | _(empty)_ | Extra sources for unmatched references, in order. Duplicates and primary sources are skipped. |
| `BIBR_RESOLVER_FALLBACK_SEARCH_CONCURRENCY` | `4` | Concurrent searches per paper during each fallback pass. |
| `BIBR_RESOLVER_FALLBACK_TIMEOUT` | `30.0` | Seconds allowed per paper for each fallback pass. |
| `BIBR_RESOLVER_RAW_SEARCH` | `true` | Search again with the whole reference string for references the title searches left unmatched, accepting a candidate only when its title, year and first author (or volume and first page) are printed in it, and never a work another reference of the paper already holds. |

By default, resolver misses and errors fall through to Crossref. With
`BIBR_RESOLVER_AUTHORITATIVE=true`, a successful query with no accepted
match skips Crossref. An empty `candidates` array qualifies. A missing
or null array, a non-object entry or a transport error still triggers
the Crossref fallback for that reference.

`BIBR_RESOLVER_SEARCH_CONCURRENCY` applies per paper, so a batch with many
papers open at once multiplies it; `BIBR_RESOLVER_MAX_CONCURRENCY` is the cap
for the whole process. When several bibr processes or machines share one
resolver, keep their caps together at or below the resolver's own
`search_concurrency` (16 by default), or it queues and answers "busy".

## Hardware sizing

Size the API host separately from the OCR and LLM services. The default serve
image includes the layout model, the classifiers and the sentence segmenter, and no
PyTorch. An image built with `--build-arg ML_STACK=torch` is larger.
The API can run these local stages on CPU. The bundled SGLang OCR service
requires an NVIDIA GPU. Exact RAM and VRAM requirements depend on the model,
PDF page dimensions, batch sizes, and concurrently processed pages; measure a
representative workload before raising concurrency.

For local CLI runtime and platform choices, see
[Installation](../getting-started/install.md) and
[Quickstart](../getting-started/quickstart.md).

`bibr serve` keeps its GPU models resident for the life of the process —
there's no per-run memory mode like `bibr chew`'s `--memory` flag. On a
box that co-locates the OCR server and is tight on VRAM, force the layout
detector and/or sentence segmenter to CPU independently with
`LAYOUT_USE_GPU=false` / `SEGMENTER_USE_GPU=false` (both auto-detect CUDA
by default).

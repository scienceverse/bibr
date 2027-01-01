# REST API

`bibr serve` runs a FastAPI application (under uvicorn, from the `serve`
extra) exposing the bibr extraction pipeline over HTTP. See
[Production deployment](../guides/deployment.md) for running the server
(Docker, concurrency, hardware sizing); this page documents the REST
surface — endpoints, request/response shapes, caching, and error codes.

The server binds to `127.0.0.1:8000` by default. Interactive docs are at
`/docs` (Swagger UI) and `/redoc`; these and `/openapi.json` require the same
bearer token as extraction when authentication is enabled. `GET /` answers with
the paths to start from: `{"service": "bibr", "docs": "/docs", "openapi":
"/openapi.json", "health": "/health", "ready": "/ready", "extract": "POST
/papers/extract"}` (also behind the token when one is set).

## Endpoints

### Health

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe -- plain-text `ok` (status `200`) while the inference worker is ready, `not ready` (`503`) otherwise |
| `GET` | `/ready` | Readiness probe -- checks OCR service (not on the text-layer route, where `checks.ocr` reads `not_used (text layer)`), configured classifier artifacts, and Redis when response caching is enabled; `200` when ready, `503` otherwise |

The probes are public. With authentication enabled, an anonymous `/ready`
response contains only `{"status": "ready"}` or `{"status": "not_ready"}`.
A valid bearer token also exposes `checks`, the server's resolved `mode`, and
the deployment `build_sha`.
`/ready` reuses its OCR, Redis and job-store results for 2 seconds, and
concurrent probes share one round of checks, so a change in those services
shows within 2 seconds and probe traffic does not multiply requests to them.

### Papers

#### `POST /papers/extract`

Extract metadata from a scientific paper synchronously. Returns JSON by
default; pass `?format=bibr` (or `Accept: application/vnd.bibr.archive+zip`)
for a lossless Zstd-compressed `.bibr` archive, or `?format=parquet` (or
`Accept: application/vnd.apache.parquet`) for nested Parquet. `?tables=`
projects JSON/Parquet responses to selected root tables alongside the identity
envelope (`paper_id`, `schema_version`, `source`) and cannot be combined with
`?format=bibr`.

**Request:** `multipart/form-data`

This is the only public synchronous extraction ingress. The complete multipart
body is limited to 51 MiB by default, including boundaries, headers, and form
fields. The combined file bytes are limited to 50 MiB (with `MCP_ENABLED`
the body cap grows to fit a 50 MiB file in base64 form — see the MCP guide).
Each file spills to disk after 1 MiB by default. Supply exactly one `file`
and optionally one `companion_pdf` for XML. The eleven optional text fields
below must each appear at most once and are capped at 64 bytes. Duplicate
parts, an unexpected file part or more than 27 text parts in all return `400`.
A text field the route does not know is ignored, and up to 16 of them fit
alongside every field below. When no part of the body arrives for 60 seconds, or
an upload does not finish arriving within 10 minutes, the request is answered `408`
and the connection is closed: send it again.

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | Yes | Paper file (PDF, DOCX, [JATS/BITS XML or bundle](../guides/library.md#jats-bits-and-article-bundles), HTML, or ePub) |
| `companion_pdf` | file | No | PDF of the same article for a JATS/BITS input. The combined size of both files must fit the upload limit. |
| `start_page` | int | No | Start page for PDFs (0-indexed, inclusive) |
| `end_page` | int | No | End page for PDFs (0-indexed, inclusive) |
| `include_figures` | bool | No | Emit figure images as `data:` URIs (default: `false`) |
| `include_regions` | bool | No | Emit the `extraction.regions` layout debug payload (default: `false`). Contains per-region geometry and recognition content; response size depends on the document. |
| `include_region_meta` | bool | No | Emit `extraction.text_regions`: the page, box (PDF points from the top-left), font and region type of each `text` row, keyed by `text_id` (default: `false`). This is what a viewer needs to highlight a sentence on the source PDF; it adds about a fifth to the response. Text without page layout (DOCX, XML, HTML and ePub input) has no row, and neither have captions and footnotes. For a scanned PDF read by OCR the fonts are `null`. |
| `include_diagnostics` | bool | No | Emit the candidate details of citations, captions and reference yield in `extraction.diagnostics` (default: `false`). |
| `crossref` | bool | No | Run Crossref/resolver reference enrichment for this request (`true`) or skip it (`false`). Omit to follow the server's `CROSSREF_ENRICH` setting, which is off by default. The response cache keys on the effective value. |
| `consolidate` | `fill` \| `replace` | No | Merge accepted Crossref matches into `bib` before export (`fill` fills only missing fields, `replace` also overwrites disagreeing ones, but only from a match carrying the reference's printed DOI; a match's catch-all `bib_type` `other` fills a missing type but never replaces a printed one). Omit to defer to the server's `CROSSREF_CONSOLIDATE` setting. |
| `refs` | `ner` \| `llm` \| `llm-chunked` \| `ref-llm` \| `off` | No | Per-request override of the reference-parsing strategy (`REF_PARSE_STRATEGY`). `llm`, `llm-chunked` and `ref-llm` call an LLM: in Standard mode the server refuses them with `400`, unless you also send `mode=xl`. |
| `ref_seg` | `geom` \| `region` \| `llm` \| `crf` | No | Per-request override of the reference-segmentation strategy (`REF_SEG_STRATEGY`). `llm` needs `mode=xl` in the same way. |
| `mode` | `standard` \| `xl` \| `auto` | No | Run mode for this request: `standard` makes no LLM call, `xl` uses the server's LLM, `auto` (or omitted) follows the server's mode (`PIPELINE_MODE`, default `standard`). `xl` on a server with no LLM configured is refused with `400`. Legacy aliases `lite`, `fast` and `full` are also accepted. |

The response follows the [v{{ schema_version }} JSON schema](schema.md).
All root keys are present and empty record tables are `[]`.

**Top-level keys, grouped by role** — identity (`paper_id`, `schema_version`, `source`), paper details (`metadata`, `author`, `affiliation`, `funding`), content (`section`, `text`, `url`, `xref`, `figure`, `table`, `footnote`, `equation`, `stat`), references (`bib`, `bib_author`), publisher data (`supplement`, `subject`, `contributor`, `review`, `review_text`), registry matches (`metadata_match`, `affiliation_match`, `funding_match`, `bib_match`) and processing details (`extraction`).

- `paper_id` is the first 16 hex characters of `source.sha256`. The CLI
  and Python library normally derive IDs from filenames, so use `source.sha256`
  to match the same file across interfaces.
- `metadata` includes scalar fields such as `title` and lists such as `keywords`.
  Content tables use IDs local to the paper. Join `stat.text_id` to
  `text.text_id` for reported comparisons. Standalone formulas in `equation`
  have a null `text_id` and can carry a `paragraph_id`.
- `bib` holds the printed references and `bib_author` their structured names.
  The `*_match` tables hold results from external registries. See the
  [output guide](../getting-started/output.md) for all content tables.
- `extraction` records engines, settings, timings, usage, enrichment,
  diagnostics and warnings. Optional blocks include `extraction.validation`
  (counts, disposition and issues) and `extraction.fields` (each tracked
  field's `state`, source and reasons). Request `regions` with
  `include_regions=true` and `text_regions` with `include_region_meta=true`.

Check the major version in `schema_version` and allow new fields and enum
values in minor releases. See [schema compatibility](../guides/architecture.md#schema-compatibility).

**Example:**

```bash
curl -X POST http://localhost:8000/papers/extract -F "file=@paper.pdf" -o paper.json
```

Send both files in the same request to add PDF page locations to XML.
The same multipart fields work on `POST /papers/jobs`.

```bash
curl -X POST http://localhost:8000/papers/extract \
  -F "file=@paper.nxml" -F "companion_pdf=@paper.pdf" \
  -F "include_region_meta=true" -o paired.json
```

Form fields go beside the file. `crossref=true` also checks the references
against Crossref, which needs outbound network access from the server:

```bash
curl -X POST http://localhost:8000/papers/extract \
  -F "file=@paper.pdf" \
  -F "include_figures=true" \
  -F "crossref=true"
```

The API process hands the inference worker an opaque disk descriptor; there
is no HTTP route for it. Only the upload UUID, filename, size, SHA-256, and
extraction options cross to the worker; neither bytes nor a filesystem path do. Worker decode securely
reads and verifies the owned file once, then deletes it.

### Async jobs

Holding an HTTP connection open for a full extraction (tens of seconds) is
fragile behind proxies and load balancers. These routes offer a
fire-and-poll alternative instead:

#### `POST /papers/jobs`

Accepts the same `multipart/form-data` fields as `/papers/extract`.
Returns `202` immediately with `{"job_id", "status": "queued",
"status_url"}` and runs the extraction in the background. It persists the
upload once and dispatches the same opaque descriptor to the worker; it
does not rebuild or self-proxy a multipart request.

#### `GET /papers/jobs/{id}`

Returns the job's status (`queued`, `running`, `succeeded`, or `failed`)
plus timestamps — no result body. A `succeeded` status includes a
`result_url` pointing at the next endpoint.

#### `GET /papers/jobs/{id}/result`

Returns the extracted paper JSON once the job has `succeeded` (same shape
as `/papers/extract`'s response, including optional `?format=json|parquet|bibr`,
`Accept` negotiation, and `?tables=` projection for JSON/Parquet). Responds
`409` while the job is still queued/running, or the job's original error and
status code if it failed.

#### `POST /papers/jobs/status`

Returns the status of up to 500 jobs in one request. The body is JSON:
`{"job_ids": ["…", "…"]}`. The answer has the statuses by job id, as
`GET /papers/jobs/{id}` returns them, and the ids that the store does not have:

```json
{"jobs": {"3f2a…": {"job_id": "3f2a…", "status": "succeeded", "…": "…"}}, "missing": ["9c1b…"]}
```

#### `POST /papers/jobs/results`

Returns the results of up to 500 finished jobs in one response. The JSON body has these keys:

| Key | Default | Meaning |
|---|---|---|
| `job_ids` | (required) | The jobs, as a list of ids |
| `format` | `jsonl-zst` | `jsonl-zst` or `jsonl`: one export per line, with or without Zstandard compression (`Content-Encoding: zstd`). `parquet`: one Parquet file with a row per paper. `bibr`: a single multi-paper `.bibr` archive (`application/vnd.bibr.archive+zip`; duplicate `paper_id` values return `409`, and batches exceeding 128 MiB of raw JSON return `413`) |
| `profile` | `full` | For `format: "bibr"`, `"full"` or `"core"` |
| `tables` | all | The export keys to keep, as a list or a comma-separated string. `paper_id`, `schema_version` and `source` are always there. Cannot be combined with `format: "bibr"` |

Results come in the order of `job_ids`. A job that has not succeeded, or whose
result is gone, is left out: the headers `X-Bibr-Succeeded-Count` and
`X-Bibr-Missing-Count` give the numbers, and the status route says which jobs
are missing.

The body of both routes is limited to 1 MiB (`413` above it; 500 ids are about
18 KB). Invalid JSON, more than 500 ids, an unknown `format` or an unknown table
name return `400`.

#### `GET /papers/jobs/{id}/references`

Returns the job's reference list as a file a reference manager imports, and
answers like `/result` while there is no result (`404`, `409`, or the job's
error). The query parameters are:

| Parameter | Default | Values |
|---|---|---|
| `format` | `csl-json` | `csl-json`, `bibtex`, `ris` |
| `prefer` | `printed` | `printed`, `record` |
| `check_note` | `true` | `false` leaves out both reference-check notes and `prefer=record` source notes |

| `format` | `Content-Type` | File name |
|---|---|---|
| `csl-json` | `application/vnd.citationstyles.csl+json; charset=utf-8` | `{id}.json` |
| `bibtex` | `application/x-bibtex; charset=utf-8` | `{id}.bib` |
| `ris` | `application/x-research-info-systems; charset=utf-8` | `{id}.ris` |

The file name comes in a `Content-Disposition: attachment` header. Any other
`format` or `prefer` answers `422`. With the default `prefer=printed`, values
come from the stored `bib` rows (strictly printed values unless the job ran
with `consolidate` enabled); `prefer=record` lets a matched Crossref record
fill or replace them on export, with a note naming the values it supplied
(omitted when `check_note=false`). The values written are those of
[`Result.to_bibtex()`](../guides/library.md#reference-manager-files):

```bash
curl -H "Authorization: Bearer $KEY" -o refs.bib \
  "http://localhost:8000/papers/jobs/$JOB/references?format=bibtex"
```

#### `DELETE /papers/jobs/{id}`

Cancels a job that is still `queued`. The job is failed at once with the
error `{"detail": "job cancelled before it started", "error_code":
"job_cancelled"}`: it stops counting against `JOBS_MAX_ACTIVE`, its upload is
deleted, and `/result` answers `410`. Clients that poll for `succeeded` or
`failed` therefore stop as they do for any failed job. Returns `200` with the
job's status (also when it was already cancelled), `409` with
`{"detail", "status"}` for a job that is `running` or finished (a running
extraction cannot be stopped yet), and `404` for an unknown job. With the
Redis job store, a job cancelled through a replica other than the one that
accepted it keeps its upload on that replica's disk until a job worker there
reaches it or that replica's queue fills up to `JOBS_MAX_ACTIVE` entries.

With `JOBS_DEDUPE_INFLIGHT=true` (default `false`), a `POST /papers/jobs`
whose file (SHA-256), filename and options match a job the same server still
has queued or running answers `202` with that job's `job_id`, its current
`status` and `"duplicate": true`, instead of running the paper a second time.
Options are compared by value (`1`/`true`, `02`/`2`); an option left out does
not match the same option sent with its default, and a renamed copy of a file
runs again (the export names the file it was sent as). The `JOBS_MAX_ACTIVE`
cap is checked before the duplicate lookup, so a full server answers a
duplicate with `429` like any other upload. bibr serve has one principal (the
shared API key), so every caller can be handed every other caller's job: enable
it only when that is fine, and deduplicate per user in a multi-user front end
instead.

Jobs are held in an in-process store and purged after `JOBS_TTL_SECONDS`
(default `3600`, at least `1`); `JOBS_MAX_ACTIVE` (default `32`) caps concurrently
active jobs, returning `429` past the cap, and `JOBS_MAX_RUNNING` (default
`8`) caps how many run at once. Completed results are also evicted
oldest-first beyond `JOBS_MAX_RETAINED` results (default `1024`) or
`JOBS_MAX_RETAINED_BYTES` of encoded JSON (default 256 MiB; `0` disables the
byte budget); the newest result is always kept, so a fetch of `/result` can
answer `404` once a result has been evicted. The whole async API can be
disabled with `JOBS_ENABLED=false`. By default (`JOBS_STORE=memory`) the job
queue, status, and results are process-local and a server restart loses them.
`JOBS_STORE=redis` keeps status and results in Redis instead, so any replica of
a load-balanced deployment answers the polls for a job another replica accepted
and the active-job cap spans all replicas — see
[Multiple bibr-serve replicas](../guides/deployment.md#multiple-bibr-serve-replicas).
Each status carries `replica`, the instance executing the job; with the Redis
store unreachable the job routes answer `503`. A job whose replica stopped before
it finished is failed with `503`, so the client resubmits it: with `error_code`
`job_lost` when the replica died (by the first poll or upload after its one-minute
lease in Redis runs out), or `{"detail": "replica shut down before the job finished"}` after
a clean shutdown. The service always pins one HTTP
API process per instance—even with jobs disabled—because upload ownership and
dispatch tracking are process-local. A job running when the inference worker
dies fails with `503` and `error_code` `inference_worker_stopped`.
`PIPELINE_RESTART_WORKERS=false` then stops the server, and the jobs still in
the queue fail too; `true` starts a new worker, and those jobs stay `queued`
until it is ready, for up to 10 minutes. Neither makes jobs durable.

## Authentication

Set `AUTH_API_KEY` to require a bearer token on every route except
`/health` and `/ready`:

```bash
curl -X POST http://localhost:8000/papers/extract \
  -H "Authorization: Bearer your-secret-token" \
  -F "file=@paper.pdf"
```

A missing or wrong token gets a `401` with a `WWW-Authenticate: Bearer`
header. A key with non-ASCII characters matches whether the client sends it
UTF-8-encoded (curl) or latin-1-encoded (browsers, Python's `http.client`).
When `AUTH_API_KEY` is unset, the CLI permits loopback-only serving,
and the server then refuses non-loopback `Host` headers (`421`) and
state-changing requests from other sites (`403`); network-visible binds
require a key at least 32 characters long.
See [Authentication](../guides/deployment.md#authentication) in the
deployment guide for the production-hardening checks (`ENVIRONMENT=production`)
that force it on.

## Caching

When `CACHE_ENABLED=true` (the default) and Redis is configured, the API caches
successful extraction responses that are final: a response shaped by a failure
a retry could avoid is not cached, so the next request runs the extraction
again. That covers a blocking validation issue other than a front-matter
abstention (`VAL_METADATA_MULTI_ITEM`), incomplete enrichment, and warnings
such as `OCR_REGION_FAILED`, `OCR_SPECIALIST_FAILED`,
`CROSSREF_ENRICHMENT_TIMEOUT` or an LLM task's
`*_LLM_FAILED`. A deterministic failure, such as `REF_SEG_FAILED`, fails the
same way on every run, so its response is cached. Keys distinguish file
content (its full SHA-256), the file extension (which picks the parser), page
range, figure/region output, consolidation and reference strategies.
An omitted `refs` or `ref_seg` uses the deployment's default for the
requested mode. Supplying the same strategy explicitly shares the entry.
The cache namespace includes a settings fingerprint and code version.
If you pin `CACHE_VERSION`, change it when upgrading to avoid reusing
older results. Identical concurrent misses share one extraction.
Redis operations have a timeout so extraction can continue without the cache.

Configure caching:

| Variable | Description | Default |
|---|---|---|
| `CACHE_ENABLED` | Enable response caching when Redis is configured | `true` |
| `REDIS_URL` | Redis connection URL | (none) |
| `REDIS_PASSWORD` | Redis password | (none) |
| `CACHE_VERSION` | Cache key prefix version | auto-computed from source hash |
| `CACHE_TTL_SECONDS` | Cache TTL (`0` = no expiry) | `86400` (24h) |
| `CACHE_OPERATION_TIMEOUT_SECONDS` | Maximum wait for one cache operation | `5` |

## Request metering

With `METER_ENABLED=true` (the default), non-probe HTTP responses carry
`x-request-id` and `x-bibr-duration-ms`. A valid client-supplied `x-request-id`
is echoed; otherwise the server generates one. Request and extraction records
go to the `bibr.serve.metering` logger; `METER_LOG_PATH` optionally adds
rotating JSONL files: the API process writes request records to `METER_LOG_PATH`
itself, while the worker writes extraction records (the only ones carrying
LLM token usage) to the sibling `<stem>.worker<suffix>` file. Each process
rotates only its own file, so usage tallies must read both files. Cache hits
do not count the original extraction's LLM tokens as new usage.

## Error responses

| Status | Meaning |
|---|---|
| `400` | Invalid input (missing filename, malformed/bounded option, duplicate multipart part, an unexpected file part, too many text parts, a JSON body that cannot be read) |
| `401` | Missing or invalid bearer token (`AUTH_API_KEY` set) |
| `404` | Unknown job id (expired past `JOBS_TTL_SECONDS`, evicted by the retention limits, or never existed) |
| `408` | No part of the request body arrived for 60 seconds, or the body did not finish arriving within 10 minutes; send the request again |
| `409` | Job result or reference list requested before the job finished, or `DELETE` on a job that is running or finished |
| `410` | Result or reference list of a cancelled job (`error_code: job_cancelled`) |
| `413` | Upload limit exceeded (50 MiB file / 51 MiB multipart envelope), or a body over 1 MiB on the two bulk job routes |
| `422` | Extraction processing error, including an LLM response that was truncated at its token limit (`error_code: llm_truncated`) or failed validation (`llm_invalid_output`); retrying the same request fails the same way. A failure caused by an internal or library exception only names its stage and code (`Processing failed in layout (layout_failed)`); the exception text goes to the server log, not the response. When a service or model the pipeline needs was down (an OCR server that refused or dropped the connection, a layout model or LLM server that could not start), the detail also carries `"outage": true` and the message ends in `: service temporarily unavailable`: the same request may succeed later |
| `429` | Upload admission or async-job active cap reached |
| `500` | Unexpected internal error, or a model setting of the server that names a model that cannot be loaded or keeps raising (`error_code: model_override_failed`; the server log names the setting). No retry helps, and `bibr batch --serve-url` stops on it |
| `502` | Upstream service failed (OCR server, LLM API); an LLM failure carries `error_code` `llm_timeout` or `llm_failed` |
| `503` | `/ready` reports an unavailable dependency, unready inference worker, or missing required classifier artifact; or the job store is unreachable (`JOBS_STORE=redis`, upload dropped and nothing queued — retry later) |
| `504` | The request ran out of `PIPELINE_TIMEOUT`, counted from when the worker took it up: waiting for an in-flight slot or for an identical extraction counts too |
| `507` | Insufficient temporary storage for the disk-backed upload spool |

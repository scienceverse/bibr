# Batch runs

`bibr batch` processes a folder or list of papers and records each outcome in a
**ledger**. Run the same command again to resume after an interruption.

For a folder of non-confidential papers in Google Drive, you can also
[open the Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
and use the Drive batch section. Colab runs on Google's infrastructure.
For sensitive papers, [check your local settings](privacy.md#keep-a-paper-on-the-machine).

```bash
bibr batch papers/ --out results/                     # local: one warm pipeline
bibr batch papers/ --format json --out json-batch/   # per-paper JSON and flat Parquet
bibr batch manifest.txt --out results/ --refs llm     # a manifest, LLM reference parsing
bibr batch manifest.txt --out results/ \
    --serve-url https://bibr.example.org              # remote: a bibr serve job API
bibr batch manifest.txt --out results/ --dry-run      # the plan, nothing processed
bibr batch report results/                            # summarise the ledger
bibr inspect results/                                 # list the papers; --paper-id shows one
```

Re-running the **same command** continues where the previous run stopped.
When nothing is left to do, it says so (`nothing to do: N papers already ok
in the ledger`) instead of printing an empty report; `bibr batch report <out>`
summarises the whole ledger.

The default writes partitioned Parquet under `results/tables/`. To get
JSON from an existing batch, run `bibr export-json results/ -o papers-json/`.
The `--json` flag controls the report. Use `--format json` to choose JSON
for the papers themselves. See [Output layout](#output-layout).

While it runs, `bibr batch` prints the progress of each chunk, one line per
paper and any warnings. The line of a failed paper comes when its chunk ends,
or with `--serve-url` as soon as its result arrives. Successful papers get theirs
when their results are [published](#when-results-are-published), so these lines
arrive in groups. `-v` adds bibr's log (stage decisions, model loads,
fallbacks), and `-vv` debug detail.

## Inputs

Any mix of:

| Input | Behaviour |
|---|---|
| a manifest text file (`.txt`, `.lst`, `.list`, `.manifest`, or no extension) | one path per line; blank lines and lines starting with `#` are ignored; relative entries resolve against the manifest's directory; a directory entry is walked recursively |
| a directory | walked recursively for `.pdf`, `.docx`, `.xml`, `.nxml`, `.jats`, `.tar.gz`, `.tgz`, `.html`/`.htm`, `.epub`, sorted |
| a file | processed as given |
| any other file | skipped with a warning (a stray binary in a shell glob never aborts the run) |

Local batches pair one same-stem JATS or BITS XML file and PDF in the same
directory by default. Use `--no-pair-pdf` to read both independently. Remote
batches submit each file separately. Directory discovery skips declared
supplements and ZIPs. Name a [single-article ZIP](library.md#jats-bits-and-article-bundles)
explicitly in the command or manifest.

Missing entries are reported (and counted in the dry run) but never abort the
run. Each file gets a **`paper_id`** based on its file stem. The same id
identifies its rows in Parquet and names its export in JSON mode. Two inputs whose stems a
filesystem would not tell apart (case-insensitively, as macOS and Windows
compare, and with NFC and NFD spellings equal, as APFS compares) would
overwrite each other, so colliding files get `<stem>-<sha256[:8]>` instead.
So do a file named `run_info`, whose export would replace the run's own
`run_info.json`, a file named like a Windows device (`CON`, `PRN`, `AUX`,
`NUL`, `COM1`…`COM9`, `LPT1`…`LPT9`, also before a dot: `nul.tar` becomes
`nul-<sha256[:8]>.tar`), and a stem longer than 200 bytes, which is cut to fit
(an export name and its sidecars must stay under the 255-byte file-name
limit). The mapping is printed by `--dry-run` and recorded under `collisions`
in `run_info.json`, and every ledger line carries the original `stem`.

A file keeps the id the ledger recorded for it — found by its path, however
it is spelled (relative or absolute, from another working directory, through
a manifest's `..`), else by its sha256 — and an id recorded for other bytes is
never given to another file. So a corpus can grow, and several directories can
share one `--out`: a second `paper.pdf`, from another directory or another
run, gets a suffix and never renames, re-processes or overwrites the paper
already done. A file whose bytes changed (a different size at the same path)
is a new paper too, with its own suffixed id; the earlier export stays.
For speed, resume checks only the size of the primary file at the recorded
path. Use `--force` to refresh it after an edit that leaves the size unchanged.

Local batches pair a JATS XML file with a sibling PDF of the same stem when
both are in the input list. Discovery checks the first 8 KiB for an
`<article>` root and validates the whole XML if it fits. A PMC wrapper
must fit in that sample and contain exactly one article. Ambiguous names
or an indeterminate root leave both files independent. A pair counts as
one paper even if the XML later fails validation or the documents disagree.

The XML keeps its `paper_id`. Adding or removing
the companion, or changing its SHA-256 digest, reruns a previously successful
paper under that same id. Resume reads each paired PDF to check its contents.
Older verdicts without companion fields count as unpaired, so a pair runs
once on upgrade. If the PDF ran alone before the XML arrived, its original
export stays and the XML gets a separate id. Use `--no-pair-pdf` to process
both files separately. Remote batches always process them separately.

Selection flags: `--limit N` processes at most N papers this run (after
resume filtering), `--shuffle` randomises the order (`--seed` makes it
reproducible; the seed used is recorded in `run_info.json`), `--deadline`
(ISO-8601 or epoch seconds) stops *submitting* new papers after that time —
in-flight papers finish, and the next run picks up the rest.

## When results are published

Parquet and JSONL+Zstd results are published one shard at a time: when the
shard holds `--shard-size` papers (1,000 by default), when 10 minutes have
passed since the last shard, and when the run ends, also after Ctrl-C. bibr
checks the time after each chunk, or after each paper with `--serve-url`. The
success lines, on screen and in `outcomes.jsonl`, come with each shard.

A run that is killed outright (out of memory, a power cut, a removed container
or Colab machine) keeps every published shard, as long as the output folder
itself survives. The next run repeats the papers that finished after the last
shard, at most about 10 minutes' worth, and those that were running when it was
killed: up to two chunks, or the papers in flight with `--serve-url`. With
`--format json`, each paper's file is written when its result comes in, so only
the running papers are repeated.

A slow run leaves more and smaller parts. At 30 seconds per paper, each part
holds about 20 papers. The readers under [Output layout](#output-layout) treat
all parts as one corpus. A Parquet part has one file per table, so a run of a
day or more leaves thousands of files. A JSONL+Zstd part is a single file.

## Resumability

Resume checks the latest verdict for each `paper_id` against its input and,
for sharded output, the committed part. These rules apply to unchanged inputs.

| latest line | default | `--retry-failed` | `--force` |
|---|---|---|---|
| none | run | run | run |
| `ok` | skip | skip | run |
| `ok` but the recorded shard is missing or incomplete | run | run | run |
| `ok`, with a `MODEL_OVERRIDE_INFERENCE_FAILED` warning: an overridden model raised on the paper and it fell back | run until the paper has fallen back 3 times in a row, then skip | run | run |
| `failed` | skip | run | run |
| `failed` before the paper got a verdict: `error_code` `interrupted`, `model_override_failed`, `http_401` or `http_403` | run | run | run |
| `failed` during shard publication (`output_write_failed` with `failed_stage` set to `shard`) | run | run | run |
| `failed` on a crash, service outage or individual export error (`chunk_error`, `upstream_unavailable`, other `output_write_failed`, or `transient_exhausted: true`) | run until the paper has failed this way 3 times, then skip | run | run |
| `started` with no verdict after it: the run was killed outright (after an `ok`, the `ok` row applies unless an unfinished `--force` pass is continuing) | as a crash: run (alone) until it happened 3 times, then skip | run | run |

An interrupted, deadline-stopped, or killed `--force` run records its pending
paper list in `run_info.json`. A subsequent plain resume (without `--force`)
automatically finishes the papers not yet refreshed in that pass instead of
skipping pre-pass `ok` results, while still enforcing the three-attempt cap on
repeated crashes and model-override fallbacks. Passing `--force` again starts a
new forced pass (carrying over remaining papers when combined with `--limit`).

A paper the run was interrupted on (Ctrl-C), whose upload the serve refused
because of the token, or that was running when the run stopped on a model
override (see [Running a candidate model](model-runtime.md#running-a-candidate-model)), never got a
verdict, so it always runs again. A paper on which an overridden model raised
was written with the fallback, so its export does not hold the candidate's
answer: a resumed run takes it again too, without `--retry-failed`, until it
has fallen back three times in a row. The end-of-run summary counts the
papers a model override stopped as `not finished`, not as failed, and names
the papers that fell back (`run_info.json` lists them under
`override_fallbacks`) with the re-runs each has left. Once a paper has fallen
back three times in a row, a resumed run skips it and says so apart from the
failed papers ("fell back on a model override 3 times in a row ... rerun with
`--retry-failed` after fixing the model"; `run_info.json`
`n_skipped_override_capped`), and a run that has nothing else to do exits 1. A crash or
a service outage — the OCR or LLM server unreachable or unable to start, a
serve that kept answering 502/503 until the retries ran out, an export that
could not be written (a full disk, a permission) — is usually the machine's
or the service's, so it runs again too. It can also be the paper's own: a bug
its content triggers, a prompt that brings the LLM server down, a model reply
the serve reports as a 502. So a paper that has failed this way three times
since its last success waits for `--retry-failed`, and a batch still
finishes. A timeout is in neither group: a paper can be too slow on its own,
and re-running it by default would never finish.

Sharded runs keep a temporary `.batch-pending` journal of summaries until
the shard is published and all its verdicts are in the ledger. Leave it in
place after an interruption. On the next run, bibr restores missing verdicts
for published papers and retries papers whose shard never appeared. It also
removes the temporary `tables/.bibr-shard-*` folder that a killed run leaves
behind. A failed shard does not count towards any paper's crash limit. A dry
run previews the same decisions without changing any file in `<out>`. It still
makes the checks of a real start: a local run can download the front-matter model,
and the dry run exits with 1 when a check fails.

An older ledger may lack shard numbers. If it records a single success,
bibr checks that the paper exists. Multiple successes for the same id leave
the intended version uncertain, so bibr refreshes the paper once.

The local executor appends a `started` line for each paper before its chunk
runs. A run killed outright — the out-of-memory killer, a native crash in an
OCR or layout library — leaves that line without a verdict, and the next run
counts it as a crash: it runs each such paper again in a chunk of its own,
after all the others, so a paper that kills the run takes neither its chunk
neighbours nor the rest of the batch with it, and waits for `--retry-failed`
once it has done so three times.

Every attempt appends a new verdict line with an incremented `attempt`
counter (a local run writes the attempt's `started` line first, with the same
counter) — nothing is ever rewritten, so `outcomes.jsonl` is a full history.
A run killed mid-write (out of memory, a full disk) can leave a torn last
line, even in the middle of a UTF-8 character. The reader skips the damaged
line with a warning and the next run starts on a fresh line.

One run at a time uses an out dir: a run holds an exclusive lock on
`<out>/.lock` (released when it ends, also when it is killed), and a second
run on the same `--out` — an overlapping cron job, say — stops at once with
"another bibr batch run is using `<out>`" and exit code 2. `--dry-run` and
`bibr batch report` do not take the lock.

Ctrl-C is graceful in both executors: the local executor records the chunks
that were running as `interrupted`; the remote executor stops submitting,
waits up to 30 s for in-flight jobs, cancels the ones still queued on the
serve and records the rest as `interrupted`.
A second Ctrl-C exits immediately; while the remote executor still waits for the
serve to become ready, only the second one stops it. SIGTERM and SIGHUP (`kill`, `docker stop`,
a closed SSH session) are handled the same way, so managed local servers are
shut down rather than left holding GPU memory. The end-of-run table counts
those papers as `interrupted`, apart from `failed`, and the run ends with how
many are left and "re-run the same command to continue". The process exits with 130
when interrupted (by Ctrl-C, SIGTERM or SIGHUP alike), 2 on a usage error or when
nothing can go on (the serve refuses the token, `--ready-timeout` runs out, a
model override fails), 1 when any paper failed, and 0 otherwise.

## Local vs remote

**Local** (the default) builds one reusable pipeline (`bibr.api.Chewer`) and feeds
it chunks of `--batch-size` files (auto-sized from the memory mode like
`bibr chew`; model residency follows the active memory mode). Inside a chunk,
how many files move through layout, text layer, and OCR together depends on the
active OCR backend and memory mode (bounded by `OCR_MAX_CONCURRENT_FILES` and
the backend's window/concurrency settings), so only the active files' page
images stay in memory. With a managed local LLM or `aggressive` memory, the later
stages start when the whole chunk has been read. Each paper's `started` line is written as its chunk begins. Success
appears in the ledger once the file or shard is published. All of `bibr chew`'s
pipeline flags apply: `--ocr`, `--ocr-url`, `--llm`, `--refs`, `--ref-seg`,
`--consolidate`, `--no-crossref`, `--no-llm`, `--pages`, `--memory`,
`--device`, `--figure-images`, `--include-regions`, `--preset`, …

On the streaming path (a cloud LLM or a standard run, memory mode not
`aggressive`), a chunk starts as soon as the chunk before it has read its last
page, so its pages are read while the last papers of the chunk before are
parsed and exported. Without that, the reading of pages, the slowest part of a
standard run, waited for each chunk's last paper. At most two chunks are in flight.
They share the limit on papers in the later stages at once: two, or
`PIPELINE_MAX_CONCURRENT_POST_PARSE` (default 4) when the text layer is read, as in
standard mode. The executor passes their results to the writer in chunk order. A paper
run in a chunk of its own after a crash never overlaps another chunk.
`PIPELINE_OVERLAP_CHUNKS=false` runs each chunk after the one before has
ended, as before. The other plans, a managed local LLM or `aggressive` memory,
always run their chunks one after another.

After each chunk the local executor returns the memory the chunk freed to the
system (`malloc_trim` on Linux with glibc, its counterpart on macOS). Without
that, freed page images stay in the allocator and a long run keeps every chunk's
high-water mark.
`PIPELINE_HEAP_TRIM` sets when this happens: `chunk` (the default), `window`
(also between the render windows inside a chunk: a lower footprint with a large
`--batch-size`, at a speed cost; a 24-paper chunk ran 20-30% slower) or
`off`. Before the first chunk it also limits the allocator to two arenas
(`PIPELINE_MALLOC_ARENAS`, default `2`; `0` keeps glibc's default of eight per
CPU core). Each arena keeps the memory freed into it, and a batch's threads
otherwise spread over dozens of them. A `MALLOC_ARENA_MAX` already set in the
environment wins. The arena limit exists only on Linux with glibc.

Outside a batch, memory goes back after each paper in a warm `Chewer`, the demo
and the MCP server, when a `bibr serve` worker has no request left running, and
when a pipeline closes, as at the end of a one-shot `bibr.chew()`. The
`bibr serve` worker, the demo and the MCP server also set the arena limit when
they start. A single-paper library call does not: the limit would hold for your
whole program and cannot be undone. Start Python with `MALLOC_ARENA_MAX=2` if
you want it there.

**Remote** (`--serve-url URL`) submits papers to a
[`bibr serve`](deployment.md) async job API (`POST /papers/jobs`, poll
`GET /papers/jobs/{id}`, fetch `…/result`); the client needs only core bibr, the
server the `serve` extra. The bearer token comes from
`--token`, else `AUTH_API_KEY` / `BIBR_SERVE_TOKEN` in the environment, else
`AUTH_API_KEY` in bibr's `.env`. The token rides every request, so a plain
`http://` serve URL is accepted only for a loopback or private-network host
(a LAN or tailnet address, a single-label name such as `gpu-box`, or a
`.local`/`.internal`/`.lan`/`.ts.net` name); a public host needs `https://`
or an explicit `--allow-insecure-http`. Plain `http://` to a LAN host still
shows the token to anyone on that network, so the run warns about it; a TLS
reverse proxy, an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 gpu-box`, then
`--serve-url http://127.0.0.1:8000`) or a tailnet address avoids that. The
run waits for `GET /ready` first and records the serve's `build_sha` in every
ledger line. The readiness budget (`--ready-timeout`, 900 seconds by default)
includes the requests themselves and the waits between them.

`--deadline` also stops readiness checks and submission retries, including
retries after a 429. If a submission already in flight returns a job ID,
the client keeps polling and fetches the result, even after the deadline.
Papers still waiting to submit or retry get no new ledger entry and can
resume on the next run.

The options the job API accepts are passed through — `--standard` and `--xl` (as
`mode`), `--crossref`, `--refs`, `--ref-seg`, `--consolidate`, `--pages` (as
`start_page`/`end_page`), `--figure-images`, `--include-regions`, `--region-meta`,
`--diagnostics` — plus arbitrary `--form k=v` fields; the pipeline flags
that configure a *local* pipeline are ignored with a warning (the serve's own
settings apply).

Concurrency adapts to the serve:

- `--concurrency` jobs start in flight (default 2).
- A **429** on submit is the serve's queue cap (`JOBS_MAX_ACTIVE`) or its cap on
  uploads at once (`PIPELINE_MAX_ACTIVE_UPLOADS`) — normal under load. In-flight
  drops to `--min-concurrency` and the submit waits 5 seconds, then longer each time
  up to 60, or as long as the serve's `Retry-After` says, plus jitter. An individual 429
  does not count as a failed paper. A full hour waiting for a slot
  exhausts a submission attempt.
- **502/503/504** answers to a submit or poll (an open circuit breaker on
  the serve answers 502), a **408** to a submit (the upload stopped on its way;
  bibr 0.9.6 and older record it as a final failure), connection errors, and
  a job the serve failed because a service or model it needs was down (OCR
  server unreachable, a layout model or LLM server that could not start: the
  job's error says `"outage": true`) are *transient*: in-flight shrinks by one
  and the paper is retried with backoff up to `--retries` times (default 3). If
  it never recovers, the last transient code is recorded, and the next run
  picks the paper up again.
- Every success grows in-flight by one, back toward `--max-concurrency`.
- A job the serve failed with **504** ran out of the serve's
  `PIPELINE_TIMEOUT`, which counts the wait for a free pipeline slot as well
  as the run: the serve is up and the paper was too slow. It is
  submitted once more (the serve's OCR and LLM are shared with other jobs)
  without shrinking in-flight, then recorded as `pipeline_timeout`.
- Other 4xx answers are the paper's own problem — recorded once, no retry. A
  401/403 stops the whole run; the papers it failed are picked up again once
  the token is fixed. An LLM response truncated at its token limit or rejected
  by validation is a 422 with `error_code` `llm_truncated` or
  `llm_invalid_output`, since the same request fails the same way again.
- `--poll-timeout` (default 2400 s) bounds the time spent polling each
  accepted job. Submission and result download have separate timeouts.
  Expiry is recorded as `poll_timeout` without a retry.
- A job that vanished from the serve — while polled, or after it succeeded
  but before its result was fetched (results expire and are evicted) — is
  re-submitted like any transient failure and recorded as `job_lost` if it
  never comes back.
- A job the run walks away from (re-submitted after errors, past
  `--poll-timeout`, or still in flight after Ctrl-C) is cancelled with
  `DELETE /papers/jobs/{id}`, so a job still queued never runs for nothing or
  holds a `JOBS_MAX_ACTIVE` slot. The serve can only cancel a queued job: one
  already running finishes, unread.
- An export of the current schema major that the lenient reader rejects is
  recorded as `invalid_remote_export` and not written to `<out>`.

The serve dispatches at most `JOBS_MAX_RUNNING` jobs at once, so a client
in-flight much above that only lengthens the queue.

## Output layout

Choose one format per output directory. To change formats, use a new
`--out` directory. A shard holds at most `--shard-size` papers, and fewer when
[10 minutes pass first](#when-results-are-published).

| Format | Published files |
|---|---|
| `--format parquet` (default) | `tables/<table>/part-00001.parquet`, then numbered parts for later shards |
| `--format bibr` | `shards/part-00001.bibr`, then numbered parts for later shards (deduplicated Zstd-19 archival container; supports `--profile core` and `--compression-level`) |
| `--format jsonl-zst` | `shards/part-00001.jsonl.zst`, then numbered parts for later shards |
| `--format json` | `<paper_id>.json` for each paper and derived `tables/<table>.parquet` files |
| `--no-tables` alone or with `--format json` | `<paper_id>.json` for each paper |

All formats also write these files.

```
<out>/
  outcomes.jsonl      the ledger — a verdict line per attempt (local: a started line first)
  run_info.json       the latest run: options, executor, redacted settings, counts
  runs.jsonl          the start of every run (run_info without end time, counts and reason), appended
  .lock               held by the running run
```

Sharded formats append new parts. A `--force` run leaves earlier versions on
disk. For Parquet, the `paper` file is published last in each shard. The
newest committed part for a paper supplies **all** its child rows, including
empty tables. A raw scan across all files may include superseded versions
or child files left behind by a process that died before publishing `paper`.

Use `bibr export-json` to reconstruct the newest committed version per id.
It accepts a batch root, a tables directory, a `.bibr` archive or shard
directory, or plain or compressed JSONL files and directories. If several
corpora share a directory, pass the specific tables or shard path. Batch logs
are excluded. For JSON-only batches, use the existing JSON files directly.
Use `bibr pack` to consolidate the latest committed versions from any batch
into one portable `.bibr` archive.

```bash
bibr export-json results/ -o papers-json/
bibr export-json results/ --paper-id study -o study.json
bibr pack results/ -o corpus.bibr
bibr tables papers-json/ --out flat/
bibr references papers-json/ -o refs.bib
```

The flat files contain one snapshot of the corpus. To find the sentence for
each reported comparison, join `flat/stat.parquet` to `flat/text.parquet` on
both `paper_id` and `text_id`. Different papers reuse sentence IDs. Display
formulas are in `flat/equation.parquet`. The [Python guide](library.md#read-a-batch-or-convert-it-to-flat-tables)
shows how to read the partitioned dataset directly or convert it without
writing JSON.

In JSON mode, bibr rebuilds the flat tables from successful exports when
they change. `tables/.batch-source` records the inputs. Older schema majors
are skipped with a warning. Once flat tables exist, omitting them on a later
run would leave stale data, so use `--format json` again or a new directory.
See the [Python guide](library.md#corpus-tables-parquet) for the flat layout.

The `bibr references` command above collects the reference lists from
`papers-json/` into one BibTeX file with unique cite keys. To read directly
from the Parquet batch, use `bibr references results/tables/ -o refs.bib`.
A `.ris` name writes RIS and a `.json` name writes CSL-JSON.
`bibr statistics results/ -o statistics.csv` lists every statistic of the batch with
its sentence in one [spreadsheet](../getting-started/output.md#a-spreadsheet-of-the-statistics).
`bibr references`, `bibr statistics` and `bibr tables` skip `run_info.json` without a warning, as
it is bibr's own file, not an export. Given only files that are not exports (a
PDF instead of its export, say), they write nothing and exit 1. The
[Python guide](library.md#reference-lists) describes which values are written.

`run_info.json` carries the `run_id` that stamps this run's ledger lines,
`started_at`/`finished_at`, the invocation (`options`, without the token),
`bibr_version`, `build_sha` (the serve's for remote runs, the checkout's git
head or `BIBR_BUILD_SHA` locally), the resume counts, the shuffle seed, the
collision map, and `settings` — every non-default bibr setting as
`bibr config show` renders it, secrets masked.

## Ledger schema

One JSON object per line of `outcomes.jsonl`:

| Field | Type | Meaning |
|---|---|---|
| `paper_id` | str | corpus key, usually the file stem with a hash suffix on collisions |
| `shard_index` | int | numbered part for a sharded export attempt |
| `shard_bytes`, `shard_mtime_ns` | int | size and modification time used to avoid rereading unchanged JSONL+Zstd and `.bibr` shards |
| `stem` | str | the original file stem |
| `path` | str | input path as given |
| `sha256`, `bytes` | str, int | identity and size of the input |
| `companion_path`, `companion_sha256` | paired inputs only | path and SHA-256 of the companion PDF (`null` digest if unreadable) |
| `status` | `ok` / `failed` / `started` | `started` lines are described below |
| `error_code` | str / null | see below |
| `failed_stage` | str / null | pipeline stage that failed, when known |
| `error` | str / null | error text, clipped to 800 characters |
| `started_at`, `finished_at` | ISO-8601 UTC | for local runs the chunk's start/end |
| `duration_s` | float | remote: submit-to-result wall clock; local: the export's own pipeline time, else the chunk's |
| `pipeline_seconds` | float / null | `extraction.timings.total_seconds` from the export |
| `stage_times` | {stage: seconds} / null | `extraction.timings.stages` from the export |
| `llm_tokens`, `llm_input_tokens`, `llm_output_tokens` | int | from `extraction.usage.totals` (legacy: `llm_usage`) |
| `n_refs`, `n_matched` | int | `bib` rows and accepted `bib_match` rows (falls back to `extraction.enrichment.refs_enriched`) |
| `n_sentences` | int | `text` rows |
| `warnings` | `{count, first, codes}` | `extraction.warnings` (legacy: `processing_warnings`): total, the first three (as `CODE: message`), and a frequency map by warning code |
| `n_validation_errors`, `n_validation_warnings` | int | from the export's `extraction.validation` block |
| `bibr_version`, `build_sha` | str, str or null | the bibr that ran the batch, also for remote runs; `build_sha` is the serve's build for remote runs. The serve's version is in each export, `extraction.producer.version` |
| `executor` | `local` / `remote` | |
| `attempt` | int | 1 for the paper's first attempt, +1 per further attempt; a `started` line and its verdict share one |
| `run_id` | str | the run that wrote the line (matches `run_info.json`) |
| `job_id`, `retries`, `http_status`, `transient_exhausted` | remote only | serve job id, transient retries used, the failure's HTTP status |

A local run also writes a **`started`** line for each paper just before its
chunk runs: `paper_id`, `stem`, `path`, `sha256`, `bytes`,
`companion_path` and `companion_sha256` when paired,
`status: "started"`, `started_at`, `bibr_version`, `build_sha`, `executor`,
`attempt` and `run_id`. The verdict line (`ok` or `failed`) that follows
repeats its `attempt`; a `started` line with no verdict after it is a run
killed mid-paper (see [Resumability](#resumability)). `Ledger.read()` defaults
to verdict lines only (pass `started=True` to include `started` lines), while
`bibr batch report` reads `started` lines too so it distinguishes unfinished
papers, papers currently in progress in an active run, and papers capped as
`process_killed` after three unclosed attempts. When you read
`outcomes.jsonl` yourself, drop the `started` lines first
(`df[df.status != "started"]`). An older bibr resuming such a ledger treats
a killed paper as failed: it waits for `--retry-failed`.

`error_code` values: locally, the pipeline's own code (`ChewFailure.error_code`, e.g.
an OCR or reference-parse code) or `processing_error`, `upstream_unavailable`
(an OCR or LLM service was down or could not start, or a required classifier
failed to load: `ChewFailure.outage`),
`chunk_error` (the pipeline crashed on the paper: a chunk that crashes runs its
papers again one by one, so only a paper that crashes on its own gets it, or
the whole chunk when the pipeline could not run at all), `interrupted`;
in both executors, `output_write_failed` (the export could not be written to
`<out>`: a full disk, a permission, a value JSON cannot hold);
remotely, the serve's `error_code` when it gave one, else `job_failed_<status>`
for a job that failed and `http_<status>` for a request that did,
`connection_error`, `upstream_unavailable`, `job_lost`,
`submit_wait_exhausted`, `pipeline_timeout`, `poll_timeout`,
`bad_submit_response`, `bad_result_json`, `invalid_remote_export`,
`client_error`, `unreadable_input`, `interrupted`.

## Comparing two runs

`python -m bibr.export.compare RUN_A RUN_B` compares two folders of JSON exports
(from `--format json`, or made with `bibr export-json`) paper by paper, matched by
file name, and counts what differs per place in the schema:

```
60 papers in both folders: 57 the same, 3 differ (2 outside the extraction record)
papers  places  kind     path
     2       2  length   .affiliation[]
     1       1  value    .extraction.warnings[].message
```

It leaves out what a run writes about itself (`extraction.completed_at`,
`extraction.timings`, `extraction.producer`) and treats two numbers closer than
`--tolerance` (default 0.0001) as equal, because classifier scores differ in
their last digits between CPUs. Whole numbers are compared exactly. Rows are
compared by position, and two lists of different length count as one `length`
difference. It exits 0 when both folders hold the same content and 1 otherwise,
so it can gate a script; `--json` prints the counts and the changed papers.

On the CPU path (standard mode on the text-layer route) two runs of one build should
give the same content, so a difference there is a change in what bibr read. In
our check, 60 papers run on two x86 desktops, one of them capped at 8 GB and so
in the other memory mode, came out the same; the largest score difference was
0.0000016. (That 8 GB run finished with little room to spare; LIMITATIONS.md
says how far a standard batch goes under 8 GB.) A route through an OCR or LLM
server is not exactly repeatable, and the comparison says little about it. The same functions
are importable: `bibr.export.compare.diff_exports` for two exports and
`compare_export_dirs` for two folders.

## Reading the report

`bibr batch report <out>` (or `--report`, and `--json` for the same as JSON)
prints one compact table; every run that processed papers ends with the same
table for its own lines:

```
bibr batch report · results/
  papers       412 ok · 9 failed · 421 total (430 attempts)
  version      0.10.0
  window       2026-09-02 10:00:00 → 2026-09-03 04:12:31 (18 h 12 min)
  throughput   22.6 papers/h
  per paper    half within 128.4s · 9 in 10 within 301.0s · longest 812.7s
  stage share  reading 63% · extract 24% · enrich 8% · parsing 3% · layout 2%
  llm tokens   41,220,118 total · 100,049 / paper
  references   19,870 refs · 17,102 matched (86%) · 48.2 / paper
  failures     scan_needs_ocr ×5: wu2020, li2019, diaz2018, roy2018, kim2017 · encrypted_file ×4: adams2021, novak2021, brown2016, meyer2015
  gaps         3 papers may lack content · text: smith2019, lopez2021 · references: ito2020
  notes        140 papers · statement found by its wording ×98 · OCR region failed ×4
```

- **papers** counts the *latest* attempt per paper; **attempts** is the
  number of verdict lines (a resumed run's earlier failures are history, not
  state; `started` lines are not counted). Papers last left `interrupted` are
  counted as such, not as failed (`papers.interrupted` in the JSON).
- **version** is the bibr that read the papers. A run that you resume after an update
  keeps the papers the old version has finished, and their results can differ from the
  new ones. The run says so when it starts and in its table at the end, and the report
  counts the papers of each version. `--force` reads every paper again.
- **window** runs from the first start to the last end, on the clock of this computer
  (the JSON has UTC). For a directory that holds several runs, it spans all of them, and
  so does **throughput**, the successful papers per hour of the window.
- **latency** percentiles are over successful attempts' `duration_s`.
- **stage share** is each stage's share of the *summed* stage time across
  successful attempts — where the pipeline spends its time, not a per-paper
  mean. `reading` is the text of the page, from an OCR model or from the PDF itself
  (`ocr` in the JSON), and `parsing` puts it into sections, tables and figures
  (`parse_segment`). Stages under half a percent are left out of the table, not of the JSON.
- **llm tokens** is there only when a language model was used.
- **references** also says how many were matched if the run looked them up in Crossref.
- **failures** names the papers whose latest attempt failed, by `error_code`, up to five for
  each code. The JSON has all of them (`failures.papers`). When the run knows the step that
  failed, it is at the end (`stage`).
- **same file** is there only when one file was read under several names. Each name counts as
  a paper, so count those files once in your results (`same_file` in the JSON).
- **gaps** names the papers that may lack something, and what: text, tables, figures,
  title and authors, authors, or references. Look at these first:
  `bibr inspect results/ --paper-id smith2019` says more about one of them. The table names up
  to five papers for each part, the JSON all of them (`warnings.incomplete`).
- **notes** counts the papers with a note of any kind and lists the ten most
  frequent ones (`extraction.warnings[].code`), the common codes as short
  phrases ("OCR region failed" for `OCR_REGION_FAILED`) and any other as its
  code. Most only say how bibr read something, and need no action. The JSON keeps the
  codes, under `warnings`. Legacy `LLM_SKIPPED` warnings from older
  fast/lite exports are not counted: the JSON keeps them under
  `warnings.expected`. An export older than 12.0 has prose
  warnings, counted by the text before the first colon
  (`VALIDATION:<severity>:<CODE>` for validation findings).

The ledger is plain JSONL, so anything else is one `pandas.read_json(...,
lines=True)` away.

# Configuration

Default extraction needs no configuration. To change how bibr reads a PDF,
checks metadata or looks up references, [pick a mode](#pick-a-mode) for one
run or save settings for later. The [Settings reference](../reference/settings.md)
lists every public variable and its default (run
`bibr config example --full --include-internal` for internal research flags too).

## Start here

`bibr config show --sources` lists the settings you have set, where each comes from
and what its default is. `bibr config show --all` lists every setting.
To see the plan for one paper without processing it, run
`bibr chew paper.pdf --dry-run`.

bibr reads `~/.bibr/.env`, then `./.env`. Environment variables take precedence
over both. `bibr config set KEY VALUE` writes one setting to `./.env`, for runs in
this folder, or to `~/.bibr/.env` if only that file exists, and says where it applies.
`bibr config set --global KEY VALUE` always writes it to `~/.bibr/.env`, for all runs.
`bibr config unset KEY` takes a setting out again, so that the default applies.
You can also use `bibr setup` to choose a configuration for your machine.
Command-line flags, a saved preset (`--preset`) or Python arguments can
override settings for one run. In a uv project or source checkout, prefix
commands with `uv run`.

| Setting | Default | What it does |
|---|---|---|
| `PIPELINE_MODE` | `standard` | `standard` uses local metadata extraction. `xl` requests OCR and the configured LLM by default. `auto` picks `xl` when an LLM is configured and `standard` otherwise. |
| `LLM_PROVIDER` | `{{ default_llm_provider }}` | The provider for LLM checks when requested. Choose `google`, `openai`, `anthropic`, `groq` or `ollama`. |
| API key | none | `google`: `GOOGLE_API_KEY` (also read as `GEMINI_API_KEY`). `anthropic`: `ANTHROPIC_API_KEY`. `groq`: `GROQ_API_KEY`. `openai`: `LLM_API_KEY`. `ollama`: no key. `LLM_API_KEY` works for every provider that needs a key and takes precedence over provider-specific keys when set — clear `LLM_API_KEY` when switching to a provider-specific key. |
| `LLM_MODEL` | follows the provider | The model to call; see [Choosing an LLM](#choosing-an-llm). |
| `OCR_BACKEND` | not set | The [PDF reader](#ocr-backends). A saved backend also applies to plain standard runs. |
| `CROSSREF_ENRICH` | `false` | `true` looks each reference up in Crossref. `--crossref` / `--no-crossref` choose for one run. |
| `CROSSREF_API_EMAIL` | not set | Your e-mail address, sent to Crossref with enrichment lookups for its "polite pool". |

## Pick a mode

**Standard mode** uses local models for metadata and references. You can
add OCR to read page images, or an LLM to check uncertain fields. **bibr XL**
uses both. With no saved settings, `bibr chew` and `bibr batch` use the following
combinations.

| Example | PDF reader | Metadata extraction |
|---|---|---|
| `bibr chew paper.pdf` | PDF text layer | Local models |
| `bibr chew scan.pdf --ocr` | Automatic local OCR | Local models |
| `bibr chew paper.pdf --llm` | PDF text layer | With LLM checks |
| `bibr chew scan.pdf --xl` | Automatic local OCR | With LLM checks |

**Override saved settings for one run**

- `--ocr` uses the configured OCR backend, or a model on your computer
  if no backend is set or the setting is `text-layer`. Name a specific
  backend with `--ocr local` or `--ocr anthropic`. Use `--no-ocr` to read
  selectable text even when OCR is configured.
- `--llm` requests the configured LLM. It does not by itself start OCR.
  A saved OCR backend or XL preset still applies. Use `--llm --no-ocr`
  to keep the PDF text layer, or `--xl` to request both OCR and LLM checks.
- `--standard` overrides a saved XL plan and resets the PDF reader to the
  text layer unless you supply an explicit OCR option. For example,
  `--standard --ocr local` reads scans with local OCR and skips LLM checks.
  `--standard` rejects conflicting LLM flags. Enrichment remains independent.
- `--no-llm` requests structure only. It skips inline statistics, citation
  linking and enrichment. For PDFs and Word documents it also skips authors. It
  reads references only from JATS XML that tags their parts. It requests OCR for
  PDFs by default. Use `--standard` to
  keep local metadata extraction.

**Choose where the models run**

`bibr setup` detects your hardware and proposes a plan. Use
`bibr setup --advanced` for individual provider, OCR, Crossref and cache settings.

| Goal | Setup |
|---|---|
| Run on this machine | Use the defaults for PDFs with selectable text. For local OCR and LLM checks, choose a local plan in `bibr setup`. See [hardware requirements](windows-gpu.md) and [model choices](extraction-models.md). |
| Use a cloud LLM | Set `LLM_PROVIDER` and its API key, then use `--llm`. For scans choose an OCR backend as well. The hosted Claude plan in `bibr setup` uses Anthropic for both. |
| Use your own server | Set `LLM_PROVIDER=openai`, `LLM_BASE_URL` and `LLM_MODEL` for an OpenAI-compatible endpoint. For OCR set `OCR_BACKEND=paddle-http` or `glm-http` with `OCR_BASE_URL`. See [Docker deployment](deployment.md#docker-deployment). |

A key alone leaves the default standard run unchanged. `PIPELINE_MODE=auto`
can select XL when it finds an LLM provider, backend or key. An explicit
`--llm` overrides a saved `PIPELINE_MODE=standard`. Reference options such
as `--refs llm` and `--ref-seg llm` alone cannot override that saved setting.

## What leaves your machine

Local extraction with default settings keeps the paper on your machine.
A cloud LLM receives text, a cloud OCR backend receives page images, and
Crossref enrichment sends bibliographic details. These options work
independently. See [What leaves your machine](privacy.md) for a local
command that disables all three.

## OCR backends

**Optical character recognition** (OCR) reads text from page images.
Without an OCR setting, bibr reads the PDF's own text layer by default.
`--xl` and `--ocr` request automatic local OCR unless you choose a backend.
A saved `OCR_BACKEND`, `OCR_MODEL` or `OCR_PROFILE` also selects an OCR route.
`OCR_BASE_URL` alone selects none, except in `bibr serve`, where it selects the
OCR server at that address. `bibr doctor` checks your setup. To install what local OCR
needs, follow [Read scanned PDFs](scans.md).

| Request or runtime | When it's used |
|---|---|
| `text-layer` | Reads embedded text without a GPU or OCR server. Use `--no-ocr` or `--ocr text-layer` to force this for a run. If fewer than half of the text regions are readable, bibr reports `scan_needs_ocr`. See [Known limitations](../limitations.md#the-text-layer-route-cannot-read-image-only-scans). |
| `local` | Automatic selector, the default in XL mode. bibr picks the first runtime of the list that can start on your computer. `paddle`, its older name, means the same. Linux x86_64 with an NVIDIA GPU that has at least 8 GB of memory and compute capability 8.0 or higher (Ampere or newer): `paddle-vllm`, then `glm-llama`. Other Linux machines, and runs whose LLM uses `llama-cpp`: `glm-llama`. Apple Silicon: `paddle-rapid-mlx`, `paddle-mlx-vlm`, `glm-rapid-mlx`, then `glm-llama`. Windows: `glm-llama`. |
| `paddle-vllm` | Explicit managed PaddleOCR-VL-1.8 vLLM runtime on Linux/CUDA. |
| `paddle-rapid-mlx` / `paddle-mlx-vlm` | Explicit PaddleOCR-VL-1.8 Apple-Silicon runtimes. Both use the quantized `mlx-community/PaddleOCR-VL-1.8-8bit` default. |
| `paddle-http` | Explicit external Paddle server, addressed by the served alias `paddle-ocr-vl-1.8`. |
| `glm-rapid-mlx`, `glm-llama`, `glm-http` | Explicit GLM-OCR compatibility choices. They are also the ordered startup fallback candidates for `local` where listed above. The older `glm-mlx` (vllm-mlx) backend is disabled and refuses to start; use `glm-rapid-mlx`. |
| `gemini` / `openai` / `anthropic` | Vision-LLM OCR via a cloud provider — no local GPU needed, useful for a laptop or a low-resource box. Page images leave your machine. |

`OCR_FALLBACK_TO_TEXT_LAYER` decides what happens when no runtime of the
automatic `local` selector can start on the machine (no NVIDIA GPU for vLLM,
no llama.cpp, no Apple Silicon for MLX; checked without starting one). `off`
(the default) stops with an error. `auto` warns once, reads born-digital PDFs
from their text layer as `text-layer` does, and marks each export
`OCR_BACKEND_UNAVAILABLE`; scanned PDFs then fail, since they need OCR. A
runtime that is installed but fails to start is still an error.

`OCR_HYBRID_TEXT_LAYER` (`false` by default) is an opt-in mode for `--ocr` and
`--xl` runs. When `true`, born-digital pages with a clean text layer keep their
native text, headings, captions, and accepted AE3-TL tables while dispatching
scans, broken fonts, display formulas, unreadable regions, and doubtful tables
to the configured VLM OCR backend (falling back to the native table with
`OCR_TEXT_LAYER_FALLBACK` if OCR fails or returns blank). Its OCR cache entries
are keyed separately from full-page OCR.

The `local` selector's fallback between candidates is **startup-only**: a
candidate must construct and pass its
readiness check before it is selected. Once one has started, bibr records its
identity and does not silently send failed individual OCR requests to GLM.
Choose a concrete backend with `--ocr <name>` (or `OCR_BACKEND` in `.env`).
`--ocr-url` (and the library's `ocr_url`) routes to an external Paddle
endpoint (`paddle-http`) by default; specify `--ocr glm-http` (or any `glm`
backend, or set `OCR_BACKEND` to one) for a GLM endpoint. An explicit
`--ocr gemini`, `openai` or `anthropic` ignores the URL with a warning. A
cloud vision `OCR_BACKEND` does not override a URL you pass: the run uses
that server as `paddle-http` and sends no page image to the cloud provider.
The cloud vision backends call the model in `OCR_VISION_MODEL`. When the setting
is unset, each backend uses its provider default: `gemini-helium` for
`--ocr gemini`, `claude-haiku-5-5` for `--ocr anthropic`, and `gpt-6-luna` for
`--ocr openai`. In `bibr chew` and `bibr batch`, a cloud OCR backend
with no API key stops the run before any model loads. The Python library does not
check the key first.
For example:

```bash
bibr chew paper.pdf --ocr paddle-http --ocr-url https://ocr.example.org
bibr chew paper.pdf --ocr glm-http --ocr-url https://ocr.example.org
```

Each cloud vision OCR call asks for at most `OCR_VISION_MAX_TOKENS` output
tokens (16384 by default). With `anthropic`, a region asks for one token per 32
pixels of its crop at 200 DPI (fewer pixels per token at a lower `LAYOUT_DPI`),
at least 2048 and never more than the setting, so a model that loops on a small
region stops sooner. Gemini and the OpenAI backend keep the full setting:
Gemini's thinking tokens and an OpenAI-compatible reasoning model's reasoning
tokens count against the same limit.

Remote OCR requires HTTPS by default. For a trusted private network without
TLS, explicitly set `OCR_ALLOW_INSECURE_HTTP=true`; loopback HTTP is allowed.

### Model and profile overrides

The automatic selector, which tries PaddleOCR-VL first, is:

```bash
# .env
OCR_BACKEND=local
```

Do not combine this automatic selector with global `OCR_MODEL` or
`OCR_PROFILE`: those overrides could pin the Paddle profile/model while the
Linux fallback starts GLM. `OCR_MODEL` is a model/served-name override for a
concrete backend. Known Paddle and GLM names infer their request prompt and
normalizer, but a custom alias is intentionally not guessed: set
`OCR_PROFILE=paddle` or `OCR_PROFILE=glm` with it.

An external Paddle server needs its address. bibr asks it for the model
`paddle-ocr-vl-1.8`:

```bash
OCR_BACKEND=paddle-http
OCR_BASE_URL=https://ocr.example.org
```

If the server uses another name for the model, set `OCR_PADDLE_SERVED_MODEL`.
`bibr chew` and the library ignore `OCR_MODEL` here; only `bibr serve` reads it:

```bash
OCR_BACKEND=paddle-http
OCR_BASE_URL=https://ocr.example.org
OCR_PADDLE_SERVED_MODEL=team-science-ocr
```

For a single run, pass `--ocr-model team-science-ocr --ocr-profile paddle` instead.

Profiles also preserve output semantics. The Paddle profile decodes OTSL table
markers (`<fcel>`, `<lcel>`, `<nl>`, `<ecel>`) into HTML. It reads the LaTeX that the
model writes inside text and table cells as the page prints it
(`Smith\(^{1,2}\)` becomes "Smith1,2" with a raised "1,2"), and removes one outer
Markdown/LaTeX fence or balanced display wrapper from formulas. The GLM profile
leaves the output as it is. Both retain the unmodified model response as
`raw_ocr_content` in the opt-in `extraction.regions` diagnostic payload. The selected backend, model, and
profile are included in `extraction.ocr` and in the OCR-cache identity, so a
cache hit never crosses a Paddle/GLM or normalizer boundary.

## Choosing an LLM

Use `--llm` to check uncertain fields with the configured model, or `--xl`
to add OCR as well. The default local run needs no API key.

### Cloud providers

`LLM_PROVIDER` selects the provider used for metadata extraction and LLM
fallbacks such as section classification and citation linking: `{{ default_llm_provider }}`
(the default), `openai`, `anthropic`, `groq` (needs `pip install groq`), or
`ollama` (a local Ollama server). `LLM_MODEL` picks the model for that provider. Left unset, it
follows the provider: `{{ default_llm_model }}` for `google`,
`claude-haiku-5-5` for `anthropic`, `gpt-6-luna` for `openai`,
`qwen/qwen3.8-27b` for `groq` and `qwen4:35b-a3b` for `ollama`, the same
models `bibr setup` writes. An `openai` provider pointed at your own server
with `LLM_BASE_URL` keeps `{{ default_llm_model }}`, so name the served model
there.

Recommended current models for hosted and OpenAI-compatible setups include
**Claude 5.5 Haiku** (`claude-haiku-5-5`), **GPT-6 Luna** (`gpt-6-luna`),
**Gemini Helium** (`gemini-helium`), **Muse Ember 1.1** (`muse-ember-1.1` /
`meta/muse-ember-1.1`), **Muse Glimmer 1.5** (`meta/muse-glimmer-1.5` /
`muse-glimmer-1.5-30b`), **Qwen 4 A3B** (`qwen4:35b-a3b` / `qwen4-35b-a3b`),
and **Mistral 5 Nano** (`mistral-5-nano`).

The key each provider reads is in [Start here](#start-here).

### Ollama and your own server

For Ollama, `LLM_OLLAMA_BASE_URL` names the server (default
`http://localhost:11434`). bibr talks to Ollama's OpenAI-compatible API under
`/v1`, so both `http://localhost:11434` and `http://localhost:11434/v1` work.

`LLM_BACKEND=cloud` is the default: bibr uses the configured provider/endpoint.
That endpoint can also be your own OpenAI-compatible server:

```bash
LLM_BACKEND=cloud
LLM_PROVIDER=openai
LLM_BASE_URL=http://gpu-host:8000/v1
LLM_MODEL=your-served-model
LLM_API_KEY=your-endpoint-key
```

Before the first prompt, bibr asks such a server, or the Ollama server, what
it is. An Ollama or llama.cpp server runs one fixed context and rejects or
cuts a longer prompt, so bibr reads its window (Ollama's `/api/ps` or the
model's `num_ctx`, llama.cpp's `/props`), cuts long inputs to fit it, and
applies the caps of the managed llama.cpp server, scaled to the window: at
16,384 tokens `LLM_MAX_INPUT_CHARS=24000`, `LLM_REF_SEG_WINDOW_CHARS=12000`
and `LLM_MAX_TOKENS=4096`. An Ollama model that is not loaded yet and sets no
`num_ctx` gets the 16,384-token caps, and bibr asks again on a later call
(after 30 seconds, then after twice as long each time, up to once every 10
minutes) until Ollama gives its window. When an Ollama or llama.cpp server
rejects a request as too long and names its window, the caps move to that
window too. A vLLM server is not sized in advance: bibr learns its window
when the server rejects a request as too long. A call whose window leaves
fewer than 256 tokens for the paper text, when that text would have to be
cut, is not sent: its fields are marked failed, or the step falls back where
it has one (the NER parser for references, the positional heuristic for the
abstract; headers keep their alias prior).

With `LLM_CONTEXT_TOKENS` you set the window yourself, and long inputs are
cut to fit it on any server. For an Ollama or llama.cpp server it also wins
over the window the server reports, and the caps above follow it; set it when
the server runs a smaller context than it reports. Caps you set yourself
(`LLM_MAX_INPUT_CHARS`, `LLM_MAX_TOKENS`, `LLM_REF_SEG_WINDOW_CHARS`) are
kept, with a warning when they exceed the cap for a known window.

An `LLM_BASE_URL` (or `OCR_VISION_BASE_URL`, or `REF_LLM_BASE_URL` with
`REF_LLM_API_KEY`) that receives an API key may use plain `http://` for
loopback and private-network hosts — a local vLLM or Ollama, a GPU box on the
LAN or tailnet. For a public host bibr refuses to send the key over plain HTTP
unless `LLM_ALLOW_INSECURE_HTTP=true`; the pipeline, `bibr setup` and
`bibr doctor` apply the same rule. The vision endpoint receives the LLM
provider's key, so the LLM setting governs it too, not
`OCR_ALLOW_INSECURE_HTTP`.

The libraries of the cloud providers can also take their address from the
environment: `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`
and `GROQ_BASE_URL`. The same rule holds for these, and the message names the
variable. An `LLM_BASE_URL` goes before `OPENAI_BASE_URL`.

### Local models

`--llm local` starts a managed server. It resolves to Rapid-MLX on Apple
Silicon when that executable is available, otherwise vllm-mlx; llama.cpp on
Windows, CUDA cards below 10 GB and CUDA cards older than Ampere (compute
capability below 8.0); and vLLM on other Linux/CUDA systems with at least
10 GB (or when VRAM detection is unavailable). To add local OCR as well, use
`--llm local --ocr local`. This combination usually matches the local plan
from `bibr setup`, with one exception on 10–11 GB cards (see
[choosing an extraction model](extraction-models.md#on-10-and-11-gb-cards)).
Explicit choices are `vllm`, `vllm-mlx`, `rapid-mlx`, `llama-cpp`, and `llmster`.
The OCR and LLM choices are independent, so local OCR with a cloud LLM is a
supported hybrid configuration.

Run `bibr setup` to choose the model as well as the runtime.
[Choosing an extraction model](extraction-models.md) lists the model for each
card, the memory it needs and how it scores, and the hosted model setup
recommends when no local model fits. `LLM_LOCAL_MODEL` selects managed local
weights; `LLM_MODEL` and `--llm-model` select the provider model.

[Local model runtime](model-runtime.md) covers how bibr shares GPU memory
between its servers (`LLM_LOCAL_MEM_FRACTION`, `LLM_LOCAL_MIN_VRAM_GB`),
pinned model revisions, speculative decoding (`LLM_VLLM_SPEC_DECODE`), the
managed llama.cpp flags (`LLM_LLAMA_CPP_EXTRA_ARGS`) and how managed servers
start and stop.

For `--llm llmster`, install LM Studio's `lms` CLI and download the desired model
first, then set `LLM_LLMSTER_MODEL` to its model key. Bibr can start its daemon
and API server and load that existing model. It does not install the runtime
or download a model, and cleans up only resources it started.

Local inference speed depends on the runtime, model, hardware, and document.
Validate the fields you need on representative papers before choosing a model
for a large run. Cloud LLMs or an external OpenAI-compatible server can be used
with local OCR when local LLM throughput is insufficient.

### Structured output and pointer answers

`LLM_STRUCTURED_BACKEND=auto` uses Instructor. The experimental
`nuextract-native` backend, for a NuExtract server you run yourself, is
explicit-only and needs `pip install 'bibr[nuextract]'`, because bibr no longer
installs numind by default.

`LLM_POINTER_OUTPUTS=true` is experimental and off by default. It shortens the
answers of the two front-matter calls; see
[choosing an extraction model](extraction-models.md#pointer-answers-llm_pointer_outputs)
for what it does and why it stays off.

### Rate limits, retries and caching

`LLM_RATE_LIMIT_RPM` defaults to 60 requests per minute to stay inside a cloud
provider's quota. For a server bibr starts itself, and for an `LLM_BASE_URL` on
loopback, a private network or a tailnet, bibr uses 600 instead, so the server's
own queue and `LLM_MAX_CONCURRENCY` set the pace. The `ollama` provider gets 10.
Setting `LLM_RATE_LIMIT_RPM` yourself overrides all of these.

`PIPELINE_MAX_CONCURRENT_POST_PARSE` sets how many papers of a chunk are in
extraction at once. It defaults to 4. For a vLLM server bibr starts itself
(the `vllm` runtime of `--llm local`) bibr uses 16, because that server
answers many requests in one batch. Setting the variable yourself overrides
both; lower it if a slow GPU runs into LLM request timeouts.

The provider SDK sends each LLM request once and gives it up after twice
`LLM_TIMEOUT_SECONDS`. bibr retries rate limits (429), server errors (5xx),
request timeouts and conflicts (408, 409) and dropped connections itself, up
to three attempts per call, so every retry waits for `LLM_RATE_LIMIT_RPM`; a
`Retry-After` hint is honoured up to 60 seconds. An attempt that fails with a
server error, a 408, a timeout or a dropped connection counts toward the
circuit breaker; a 429 or 409, like any other 4xx answer, does not, since the
provider is up. The `anthropic` provider does
not stream, so it caps the output of one call at 16,384 tokens (8,192 for
Claude Opus 4 and 4.1) even when `LLM_MAX_TOKENS` is higher. A
`LLM_THINKING_BUDGET` above that cap less 1,024 tokens leaves too little room
for the answer, so calls are then sent without thinking and a warning is
logged. Claude Opus 4.7 and 4.8, Haiku 5.5 and the Sonnet 5, Opus 5, Fable 5
and Mythos 5 families (5.5, 5.1 and 5.2 included) reject any `temperature`, so
calls to them carry none and the model samples at its own default; the same
paper can then come back slightly different between runs. They take adaptive
thinking instead of a token budget, which bibr does not send yet, so
`LLM_THINKING_BUDGET` is ignored for them and a warning is logged. Claude
Sonnet 5.5, Opus 5.5 and Fable and Mythos 5.1 and 5.2 also reject a forced
tool call, so bibr offers them its one answer tool without forcing it; an
answer that comes back without the tool call is retried like any other
invalid answer. The
`anthropic` provider needs the anthropic SDK below 1.0, which the `anthropic`
extra installs (`uv add 'bibr[anthropic]'`; `bibr setup` installs it when you pick
Anthropic). Without it, or with 1.0 or later, bibr stops before the first call
with an error that names the fix. The `google` provider likewise needs the
`google` extra (google-genai).

`CACHE_LLM=true` keeps structured LLM responses on disk (`CACHE_LLM_DIR`,
default `~/.cache/bibr/llm`), readable by your user only. Reuse requires
the same provider, endpoint, model, call parameters, response schema,
system prompt and ordered messages. Message roles, individual content
blocks and their order all matter. A request with unsupported values
such as binary objects in a message goes straight to the provider.
The first run with the new keys ignores older entries and may incur
provider charges.

Changing `LLM_LLMSTER_MODEL`, `LLM_MODEL_REVISION` or `LLM_JINJA_SHA256`
also changes the key. If you replace weights behind an unchanged model
name and URL, update the revision or clear the cache directory.

## References

### Crossref enrichment

Reference enrichment itself is opt-in: `CROSSREF_ENRICH` defaults to `false`,
so a plain `bibr chew` (or `POST /papers/extract`) never calls Crossref or the
resolver and the `bib_match` table stays empty. Set `CROSSREF_ENRICH=true` to
enrich by default, or switch it per run — `bibr chew --crossref` /
`--no-crossref`, `bibr.chew(..., crossref=True)`, or the `crossref=true|false`
form field on `/papers/extract` — which wins over the setting either way.
Matches stay in `bib_match` and do not become values of the references in
`bib`, unless you opt in with `CROSSREF_CONSOLIDATE=fill` or `replace` (off by
default). With enrichment on, `CROSSREF_VERIFY` (default `true`) checks each
reference's parsed volume, issue and pages against its matched record and
reports disagreements; it fills or corrects one of those values only when
the record's value is printed in the reference string, so a value the paper
did not print is never added. The optional resolver's
`BIBR_RESOLVER_RAW_SEARCH` (default `true`) only finds matches: it searches
again with the whole reference string for references the title searches
left unmatched; see
[Reference extraction at scale](deployment.md#reference-extraction-at-scale).

### Reference-extraction strategies

Reference parsing has its own strategy knob, `--refs` (or `REF_PARSE_STRATEGY`):

- **`ner`** (default) — the default `geom` segmentation locates each
  reference with the local line tagger and geometry model, cascading through
  layout-region anchors, optional LLM segmentation, and the ONNX text reference
  tagger (or legacy torch ModernBERT+CRF when `REF_TEXT_SEG_MODEL_ID=null`)
  when earlier tiers cannot resolve it; a segmentation of the section's printed
  lines replaces a fallback, under-yielding or clearly weaker result. A local
  encoder-CRF model parses the resulting entries. The core install
  supports geometry and ONNX parsing. When a dedicated fine-tuned endpoint is
  configured, flagged entries receive bounded model review with NER retention
  on failed or weaker results. Without that endpoint, parsing is local.
  `REF_SEG_STRATEGY=crf` runs the ONNX text reference segmenter by default; the
  older torch ModernBERT+CRF segmenter runs only with
  `REF_TEXT_SEG_MODEL_ID=null` and requires the `torch` extra.
- **`llm`** — parses references with the configured LLM in batches of up to
  `REF_PARSE_BATCH_SIZE` entries (default 15), with NER recovery for failed
  batches when available.
- **`llm-chunked`** (experimental) — lets the LLM find reference boundaries and
  fields inside region-aligned chunks instead of requiring one entry per input.
  In a JATS reference list the XML already defines the boundaries. For those
  entries bibr uses the numbered batches from `llm` so it can identify a
  skipped reference and keep the remaining citations aligned.
- **`ref-llm`** — sends one printed reference at a time to a
  dedicated fine-tuned Qwen3.5-0.8B server using the `ref-llm-sft@1` prompt
  and 14-field JSON contract. It retains the entry's language and year suffix.
  Invalid, truncated, unsupported or timed-out responses recover through NER
  in their original positions; successful model entries survive a recovery
  failure. This endpoint is configured separately from the metadata LLM.
- **`off`** — skips reference extraction entirely (empty bibliography/match/
  citation-link tables) while keeping everything else — titles, authors,
  sections, equations.

`--ref-seg` (or `REF_SEG_STRATEGY`) overrides just the segmentation step
independently of parsing. The full set of strategies and how they cascade is
covered in [Architecture](architecture.md).

With `ner`, the same parser also reads the citation a paper prints of itself
on its first page ("Citation: ...", "To cite this article: ...") and fills
the journal, volume, issue, pages and publication year the extraction left
empty, and the title and authors when it found none, once the line is shown
to be about this paper (same DOI, else same title, else a matching first
author, else a label that names this article). It never replaces a value;
`extraction.diagnostics.self_citation` says what it did. The other strategies,
and `--no-llm`, do not read the line.

Most journals print the volume and the pages in the running heads too
("BMC Psychology (2026) 14:1934"). bibr reads from there what is still
missing of the journal, volume, issue and pages, with every strategy, when the
head names the paper's journal or DOI or stands on two pages. Set
`SELF_CITATION_METADATA=false` to turn both off.

Standard mode enables `EXPORT_UNMATCHED_CITATIONS` by default. Set it to
`false` to keep only linked citations. Other modes default to `false`.
When enabled, bibr emits `xref` rows with
`target_id: null` for parenthetical, `et al.`, or co-author citations that have
no matching entry in a paper's reference list, gated by a heuristic
bibliography-completeness check (at least 5 references, 3 accepted author-year
citations, and 65% linked share) so narrative year mentions and truncated
reference lists are not flagged. In a paper with bracket citations linked in
at least three sentences, bibr can also retain a single missing bracketed
number when both neighbouring numbers were cited and linked.

### Dedicated fine-tuned reference parser

To enable automatic NER-to-Qwen review, configure both the dedicated endpoint
and the trained adapter alias:

```dotenv
REF_PARSE_STRATEGY=ner
REF_LLM_BASE_URL=http://127.0.0.1:30210/v1
REF_LLM_MODEL=bibr-ref-qwen35-08b-balanced
REF_NER_LLM_FALLBACK=true
```

Review is on by default when that endpoint and alias are configured and the run
uses an LLM (`--llm`, `--xl` or `PIPELINE_MODE=xl`). Standard mode skips it. Failed
or weaker reviews retain NER results. Set `REF_NER_LLM_FALLBACK=false` for local NER
only, or select `--refs ref-llm` to parse all entries with the dedicated model and
aligned NER recovery. A run with `--refs ref-llm` also needs the metadata LLM, and
`PIPELINE_MODE=standard` refuses it. The reference model has its own endpoint
settings, separate from those of the metadata LLM.

See [Fine-tuned reference model](reference-model.md) for the pinned adapter
download, serving command, request limits and export diagnostics. The base
Qwen3.5-0.8B checkpoint alone is not the fine-tuned parser. Routing checks are
observable source signals, not calibrated confidence.

## Pages and memory

`--pages` (`pages=` in the Python API) processes only part of a PDF. Pages are
1-based: `--pages 1-5` reads the first five pages, `--pages 3` only the third.

`PIPELINE_MAX_PAGES` (default 200) caps how many pages of one PDF bibr
processes, counted from the first page it processes: with no `--pages`, pages
1 to 200; with `--pages 150-400`, pages 150 to 349. Pages past the cap are
dropped without a warning in the console or the export. To check a long
document, compare the length of the export's `extraction.pages` list with the
PDF's page count, and raise `PIPELINE_MAX_PAGES` if you need more pages; the
cap exists so that a long PDF cannot exhaust the memory used to render pages.

`--memory` (or `PIPELINE_MEMORY_MODE`) sets how many models stay loaded at
once: `aggressive` loads and unloads them stage by stage, `balanced` keeps the
layout and sentence models loaded, and `keep_all` keeps everything. Left
unset, bibr chooses from system RAM, CUDA VRAM and the LLM backend;
[choosing an extraction model](extraction-models.md#defaults-by-card) shows the
choice for each card.

## Presets

If you switch between setups often — cloud vs. local, different models for different
corpora — save each as a named preset instead of
hand-editing `.env` every time:

```bash
bibr preset save fast-gemini        # snapshot the current .env
bibr preset list                     # show all saved presets
bibr preset use fast-gemini          # apply a preset to .env
bibr preset show fast-gemini         # display a preset's contents
bibr preset diff fast-gemini         # compare a preset against the current .env
bibr preset rm fast-gemini --yes     # delete a preset (without --yes, it asks first)
bibr preset deactivate               # clear the active-preset marker (no other changes)
```

The "current `.env`" is the file whose values win: `./.env` when the working
directory has one, otherwise `~/.bibr/.env` (or the last existing file in
`BIBR_ENV_FILE`). `save`, `use` and `deactivate` name the file they read or
changed.

Presets are stored as JSON under `~/.bibr/presets/` (or `BIBR_PRESETS_DIR`),
readable only by you when bibr creates them. Secrets (API keys and similar,
and URLs such as `REDIS_URL` that carry a password or `?key=`) are excluded
when saving, and `save` names the URL settings it left out; endpoint URLs and
other private configuration may still be present. `show`, `diff` and `use`
mask secrets and URL credentials when they print values.

A preset can change where bibr sends requests while your API keys stay in
`.env`, or what it launches. When `bibr preset use` changes a `*_URL`,
`*_ARGS` or `*_EXECUTABLE` setting (`LLM_BASE_URL`, `OCR_BASE_URL`,
`LLM_LLAMA_CPP_EXTRA_ARGS`, ...), it names those settings; check them before
running bibr with a preset someone else gave you.

You can also apply a preset for a single run without touching `.env`:

```bash
bibr chew paper.pdf --preset fast-gemini
```

## Local model runtime

bibr runs all of its own models on your machine. Four of them (the
PP-DocLayoutV4 layout detector, the section classifier, the paper classifier
and the encoder+CRF reference parser) have both an ONNX Runtime and a PyTorch
implementation, and `ML_RUNTIME` picks which one loads; the default reference
parser ships as an ONNX bundle alone
([details](model-runtime.md#default-models-and-earlier-versions)). An ONNX bundle is `onnx/model.onnx` and
`onnx/bibr_onnx.json`, plus `onnx/tokenizer.json` for the text models, in the
model's Hub repo at its pinned revision:

| `ML_RUNTIME` | Behaviour |
|---|---|
| `auto` (default) | Use the ONNX bundle if it resolves; otherwise fall back to PyTorch if `torch` is importable; otherwise raise a `ConfigurationError` naming the model, `pip install 'bibr[torch]'`, and the setting that points at a local bundle. |
| `onnx` | The ONNX bundle must resolve, or `ConfigurationError`. |
| `torch` | `torch` must be importable, or `ConfigurationError`. |

This is what makes the [core install](../getting-started/install.md) able to run
the full HTTP-service path — OCR and the LLM over HTTP, every bibr-owned model
through ONNX Runtime — with no `torch`, `transformers` or OpenCV in the
environment. The `torch` extra remains the training-parity runtime, the Apple
MPS path, and the `torch.compile` path `bibr serve` uses for layout.

Standard mode reads title, authors, abstract and keywords with the front-matter tagger
alone. With one of bibr's own LLMs (`scienceverse/bibr-extract-...`, which `--llm local`
loads unless you name another), the tagger is asked first, and the LLM only for what the
tagger misses or more likely has wrong than right, and for the authors of a scanned page. Any
other LLM is asked for everything, because we have not measured the tagger against it. `ML_FRONT_TAGGER_MODE` changes this for
every LLM: `first` works as with bibr's own, `primary` asks the LLM wherever the tagger is
in doubt, `off` asks it for everything. The default is `auto`.

Set `ML_FRONT_TAGGER_MODE=first` if you use another LLM for papers with a title page in two
languages, as in most Chinese and many German journals. Without the tagger, bibr cannot tell
the two versions from two papers and leaves title, authors and abstract empty.

These bundles are published, so a core install needs no configuration:

| Model | Repo | Pinned revision |
|---|---|---|
| Layout | `scienceverse/bibr-layout-onnx` | `4b2f0ed6` |
| Section classifier | `scienceverse/bibr-section-classifier-v7-mmbert-small` | `2be80ea3` |
| Paper classifier | `scienceverse/bibr-paper-classifier` | `4b137b22` |
| Reference parser | `scienceverse/bibr-parser-v8-mmbert-small` | `5723be8a` |
| Geometry line tagger | `scienceverse/bibr-ref-line-tagger-v2` | `e22fe891` |
| Text reference segmenter | `scienceverse/bibr-ref-text-segmenter-v2` | `529dd7e4` |
| Statement tagger | `scienceverse/bibr-statement-tagger-v2` | `2c6cf05a` |
| Front-matter tagger | `scienceverse/bibr-front-tagger` | `3af857ad` |
| Formula specialist | `strangelab/pix2text-mfr-1.5-onnx-cache` | `876b9db2` |
| Table structure specialist | `scienceverse/bibr-ae3-tl` | `14d6d8bb` |

`--device cpu` runs the layout detector, the front-matter tagger, the formula
specialist and the table structure specialist on the CPU. To keep every model off an
NVIDIA GPU, set `CUDA_VISIBLE_DEVICES=""`. Loading rules, earlier model
versions, GPU and Mac execution, CPU threads and memory, and how to try a
retrained model are in [Local model runtime](model-runtime.md#bibrs-onnx-models).

## How settings resolve

For settings loaded from the environment, the order is:

1. **Environment variables** — always win.
2. **`.env` files** — both `~/.bibr/.env` and the current working directory's
   `.env` are read and merged key-by-key; where both set the same key, the
   CWD file wins. So a global config in `~/.bibr/.env` still applies when
   you run `bibr` from a directory that doesn't have its own `.env`, and a
   local `.env` can override individual keys from it.
3. **Built-in defaults** — used when a setting isn't in either of the above.

`BIBR_ENV_FILE` replaces layer 2 outright when you need to control it exactly:
set it to a specific path (or several, separated by `:` on Linux/macOS or `;`
on Windows, merged in the same last-wins order), or to an empty value to skip
`.env` loading altogether. The
empty form is useful in containers, CI, and test runs, where picking up
whatever `.env` happens to sit in the working directory is a surprise rather
than a convenience. `${NAME}` inside a `.env` value remains literal; bibr does
not interpolate it from another environment variable.

Explicit run flags such as `--ocr`, `--llm`, `--refs`, and `--memory` override
their corresponding settings for that invocation.

Set `BIBR_DISABLE_DOTENV=1` to skip both `.env` files entirely. Benchmark
harnesses and CI should do this so every setting a run records came from the
process environment, not from whatever `.env` happened to be in the checkout.

While `BIBR_DISABLE_DOTENV` or an empty `BIBR_ENV_FILE` turns `.env` loading
off, the configuration tools follow it: `bibr config show --sources` and
`bibr config path` report no `.env` file, and `bibr config set`, `bibr preset
save/use/deactivate/diff` and `bibr setup` refuse to run, naming the variable,
instead of writing a file bibr would not read.

### What `bibr setup` writes

`bibr setup` writes `./.env`, or the last file `BIBR_ENV_FILE` lists, since
that file's values win; it stops before asking anything when that file's
folder does not exist. Every run writes `PIPELINE_MODE` (`standard` or `xl`), so
the mode is explicit; a `.env` from an earlier version without `PIPELINE_MODE`
defaults to `standard` (set `PIPELINE_MODE=xl` or `PIPELINE_MODE=auto` to keep
XL active). Fully local
runs can be slower, especially on weaker hardware and Apple Silicon, and first
runs may download several GB of model weights. If your machine is too weak but privacy still matters, use the
private-server path: run the Docker OCR/API stack on a GPU machine and point
your laptop's `.env` at that server.

Re-running `bibr setup` merges into an existing `.env` by default and keeps
values it does not ask about. When you choose an LLM provider, it also writes
`LLM_BACKEND=cloud`, blanks `LLM_API_KEY` for non-Ollama providers when you did
not enter one, and blanks `LLM_BASE_URL` for OpenAI when you left it unset, so
an older value in `./.env` or `~/.bibr/.env` cannot override the new selection.

Environment variables still override it: when your
shell exports a setting the wizard writes (`LLM_API_KEY`, `LLM_BASE_URL`,
`LLM_PROVIDER`, ...), or another name bibr reads it under (`GEMINI_API_KEY`
for `GOOGLE_API_KEY`), with a different value, the wizard names it, so you
can unset or update it before running bibr.

### Namespaces

There's no global `BIBR_` prefix. Instead, each settings group has its own
short prefix — `LLM_` for the LLM client, `OCR_` for the OCR backend,
`CROSSREF_` for reference enrichment, `PIPELINE_` for orchestration, and so
on (the full list is in the [Settings reference](../reference/settings.md)).

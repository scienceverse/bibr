# What leaves your machine

A default local install downloads models from Hugging Face and processes the
paper on your computer. Where you run bibr matters. A hosted demo or notebook
receives your file even when the extraction models run locally on its server.

## Keep a paper on the machine

For a private document, [install bibr](../getting-started/install.md) on your
own computer. For a PDF with selectable text, preview the plan first.

```bash
bibr chew paper.pdf --standard --no-ocr --no-crossref --dry-run
```

Look for `ocr text-layer`, `llm disabled` and `crossref disabled` in the
plan. Then extract the paper with the same settings.

```bash
bibr chew paper.pdf --standard --no-ocr --no-crossref -o paper.json
```

- **`--standard`** turns off LLM checks for this run. An explicit OCR option
  still applies, and `--standard` alone leaves enrichment settings in effect.
- **`--no-ocr`** reads the PDF's own text. For an image-only scan, replace this
  with `--ocr local` to use [local OCR](scans.md#on-your-computer). Check that
  `OCR_CONSENSUS_BACKEND` is unset so no second service receives scanned regions.
- **`--no-crossref`** disables enrichment even if `CROSSREF_ENRICH=true` is saved.
- **Offline use.** `bibr models download` fetches all models, so that no paper needs
  the internet later. See [Work without internet](offline.md). The setting
  `HF_HUB_OFFLINE` controls model downloads only, also those of the programs that bibr
  starts for `--ocr local` and `--llm local`. It leaves OCR, LLM and enrichment choices
  unchanged: `--crossref` still asks Crossref.

Use `bibr config show --sources` to check settings inherited from your shell
and `.env` files. [Configuration](configuration.md#pick-a-mode) explains how
command-line flags override them.

## Hosted options

| Where you run bibr | What happens to your file |
|---|---|
| [Public Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr) | Choosing a file uploads it to a shared server. Use the sample or a non-confidential document. Uploads and downloads become eligible for periodic cleanup after five minutes. |
| [Google Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb) | Google hosts your runtime. Files you upload and files the notebook reads from Drive are processed there. Results saved to Drive remain there. Selecting a cloud OCR backend also sends page images to its provider. |
| [Local web demo](demo.md#install-the-extra) | By default your browser connects to the demo on this machine. Check the same OCR, LLM and enrichment settings as for a local command. If you connect to someone else's demo, that machine receives your file. |

Keep confidential papers, unpublished manuscripts and peer-review materials
off the public Space. Check your data handling requirements before using a
cloud notebook, a shared demo or an external provider.

## Every route

These settings can apply together. For example, a local LLM can be paired
with cloud OCR.

| Setup | What is sent | Where |
|---|---|---|
| Default local extraction with no OCR service, LLM or enrichment | Nothing from the paper | — |
| A local OCR or LLM server that bibr starts (`--ocr local`, `--llm local`, `--llm vllm`) | OCR receives page images and the LLM receives text | A server on your computer |
| A server you specify (`--ocr-url`, `OCR_BASE_URL` with an HTTP backend, `OCR_VISION_BASE_URL` with `--ocr openai`, or `LLM_BASE_URL` with `LLM_PROVIDER=openai`) | OCR receives page images and the LLM receives text | The server at that address |
| Dedicated reference parser (`REF_LLM_BASE_URL` and `REF_LLM_MODEL`) | Printed references selected for parsing or review | The configured reference server |
| A cloud OCR model (`--ocr anthropic`, `gemini` or `openai`, also as `OCR_BACKEND`, `OCR_CONSENSUS_BACKEND` or `OCR_ESCALATION_BACKEND`) | Images of the paper's pages, or parts of them | The OCR provider |
| A cloud LLM (`LLM_PROVIDER` set to `google`, `openai`, `anthropic` or `groq`) | Text from the paper | The LLM provider |
| Enrichment (`--crossref`, or `CROSSREF_ENRICH=true`) | Bibliographic data, affiliations and funder names as described [below](#crossref-enrichment) | Crossref, ROR and any configured resolver |
| `bibr batch --serve-url` | The whole file | The bibr server you name |
| The MCP tool `chew_url` | A request for the URL it is given | The site that hosts it |

### LLM routes

When you request LLM checks with `--llm`, `--xl` or a saved configuration,
the provider determines where the text goes.

| `LLM_PROVIDER` or `--llm` | Where the text goes |
|---|---|
| `google` (the default provider) | Google's Gemini API |
| `openai` | OpenAI, or the server at `LLM_BASE_URL` when you set one |
| `anthropic` | Anthropic |
| `groq` | Groq |
| `ollama` | The Ollama server at `LLM_OLLAMA_BASE_URL` (default `http://localhost:11434`) |
| `--llm local` (or `vllm`, `llama-cpp`, `vllm-mlx`, `rapid-mlx`) | A server bibr starts on this machine, listening on `127.0.0.1` |
| `--llm llmster` | LM Studio's server on this machine, run through its `lms` CLI |

The libraries of the four cloud providers can take another address from your
environment: `GOOGLE_GEMINI_BASE_URL`, `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`
or `GROQ_BASE_URL`. If one is set, the text and your key go there.

The dedicated reference parser can use a separate server. With LLM checks
enabled, `--refs ref-llm` sends every reference to that server. With
`--refs ner`, bibr can send uncertain references there when both
`REF_LLM_BASE_URL` and `REF_LLM_MODEL` are set. Set `REF_NER_LLM_FALLBACK=false`
to skip that review. Standard mode turns off both routes.

bibr sends the key of a cloud provider, an LLM server or a reference server over plain
`http://` only to loopback and private-network hosts, unless you set
`LLM_ALLOW_INSECURE_HTTP=true`.
An OCR server on another computer needs `https://`, also in a private network, unless
you set `OCR_ALLOW_INSECURE_HTTP=true`. The Docker Compose file sets it to `true`, for
the OCR server it starts on Docker's private network.

### Cloud OCR

The cloud OCR backends (`gemini`, `openai`, `anthropic`) send images of a
paper's pages, or of regions of them, to that provider. An explicit
`--ocr-url` overrides a saved cloud `OCR_BACKEND`. If you also pass an
explicit cloud backend such as `--ocr anthropic`, the cloud backend takes
precedence. Check the [OCR settings](configuration.md#ocr-backends) before
processing a paper. When `bibr setup` configures the hosted Claude Haiku 5.5
plan, it also sets Claude for OCR (`OCR_BACKEND=anthropic`), so page images
go to Anthropic as well as text.

### Crossref enrichment

Enrichment is off by default. With `--crossref` or `CROSSREF_ENRICH=true`,
bibr looks up the paper itself and each reference at Crossref. It sends the paper's
DOI and the references' DOIs, titles, author names and years; for a reference without a
title also its journal, volume and first page. Affiliation strings and funder names go
to ROR (`api.ror.org`) unless `ROR_ENRICH=false`. Both services also receive your
`CROSSREF_API_EMAIL` if you set one. An enabled resolver at `BIBR_RESOLVER_URL` can also
receive the paper's DOI and reference details, including the full printed reference for
some lookups.

## What happens without a setting of yours

- **Model downloads.** The first run downloads bibr's models from the Hugging
  Face Hub. Those requests name the models and the library versions. They
  do not include paper content.
- **API keys in your environment.** An API key by itself leaves default
  extraction unchanged. A saved `PIPELINE_MODE=auto` can enable LLM checks when
  bibr finds credentials. A saved cloud `OCR_BACKEND` can send page images
  even with `PIPELINE_MODE=standard`.

bibr has no usage reporting of its own, and turns off that of the programs it
builds on:

- **ONNX Runtime**, which runs the local models, by default reports to Microsoft
  which models it opens, how fast they run, its errors and the operating system,
  with an identifier of the computer. On Windows it gives this to Windows, which passes
  it on only if you allow optional diagnostic data. bibr turns this off since version
  0.10.0 (`bibr --version` shows yours). With an older bibr, update, or set the environment
  variable `ORT_DISABLE_TELEMETRY=1` yourself. On Windows, switch off optional diagnostic
  data in the settings instead. That also covers the one message that ONNX Runtime still
  gives to Windows when bibr starts: its own version, the processor, the memory and the
  graphics cards. It says nothing about models or papers.
- **vLLM** servers that bibr starts (`VLLM_NO_USAGE_STATS`). A vLLM server you run
  yourself keeps vLLM's default.
- **Rapid-MLX** servers that bibr starts (`RAPID_MLX_TELEMETRY=0` turns off PostHog
  usage reports, and `RAPID_MLX_DISABLE_VERSION_CHECK=1` turns off startup version
  checks). A Rapid-MLX server you run yourself keeps Rapid-MLX's defaults.
- **Gradio**, in the web demo (`GRADIO_ANALYTICS_ENABLED`).

If you have set one of these variables yourself, bibr leaves it as it is.

# Troubleshooting and FAQ

Run `bibr doctor` to check your installation and `.env` files.
Run `bibr chew paper.pdf --dry-run` to preview one paper's settings,
downloads and startup blockers without extracting it.

These commands assume you [installed the command-line tool](install.md#install-from-pypi).
In a uv project, prefix each command with `uv run`.

## A scanned PDF stops with "no usable text layer"

```text
  ✗ scan.pdf: no usable text layer: only 0/1 text regions could be read from the PDF text layer (0% < 50% threshold; 1 of 1 pages: no text layer (a scanned page)). This looks like a scanned PDF, or one whose fonts carry no usable text, and needs an OCR backend. Use --ocr local to read it on this computer, --ocr-url for your server or --ocr anthropic to send page images to Anthropic. See https://bibr.org/guides/scans/
         A scanned PDF needs an OCR backend; see which can run here with: bibr doctor
```

**Why.** The default PDF reader needs selectable text. A scan may contain
only page images. A PDF with broken font encoding can produce the same error.
The command exits with status 1.

**Fix.** Try a copy with selectable text or choose one of these ways.

- **Local OCR.** Run `bibr chew scan.pdf --standard --ocr local` to read
  the page images with a local OCR model and extract metadata without LLM
  checks. [Read scanned PDFs](../guides/scans.md) shows what to install first, and
  how long a page takes with and without a graphics card.
- **Your server.** Point `--ocr-url` at an [OCR server you run](../guides/deployment.md).
- **Cloud OCR.** For example, install the `anthropic` extra, set
  `ANTHROPIC_API_KEY` and run `bibr chew scan.pdf --ocr anthropic`.
  This sends page images to Anthropic.
- **No local installation.** For non-confidential papers, choose an
  `OCR_BACKEND` other than `text-layer` in the
  [Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).
  Check [where your files go](../guides/privacy.md#hosted-options) first.
  For PDFs, the public Hugging Face Space requires selectable text.

Word, JATS, HTML and ePub files never need OCR.

## "File is password-protected"

**Why.** The file opens only with a password, and bibr has no option for one.

**Fix.** Save a copy without the password. This works on your own computer, without internet.

- **PDF.** Open it in your browser and enter the password. Print it, and choose "Save as
  PDF" in place of a printer. Check that you can still select the text of the copy.
- **Word.** Open it, then choose File > Info > Protect Document > Encrypt with Password,
  delete the password and save a copy.

## "No local OCR runtime can start on this machine"

```text
  ✗ No local OCR runtime can start on this machine for PDF input:
  - glm-llama: llama.cpp is not installed. Install with: curl -LsSf https://llama.app/install.sh | sh  (llama.cpp's own installer).
Setup, step by step: https://bibr.org/guides/scans/
Alternatives: point --ocr-url at an external OCR server, use a cloud vision backend (--ocr gemini|openai|anthropic), or read born-digital PDFs from their text layer without OCR (--ocr text-layer, or OCR_FALLBACK_TO_TEXT_LAYER=auto).
```

**Why.** The run requested local OCR but none of the available runtimes
can start. Look for an OCR flag, `--xl`, a saved `PIPELINE_MODE=xl` or
`auto`, or a setting such as `OCR_BACKEND`, `OCR_MODEL` or `OCR_PROFILE`.
The legacy `--no-llm` option requests structure only and can also start
OCR. `--llm` alone leaves the default PDF reader on the text layer.

**Fix.** For a PDF with selectable text, add `--no-ocr`. To keep authors
and references without LLM checks, use `--standard`. Check
`bibr config show --sources` for unexpected settings. For scans, follow
[Read scanned PDFs](../guides/scans.md) or choose another
[OCR backend](../guides/configuration.md#ocr-backends).

## A run uses XL mode when you expected standard mode

Look at the mode line near the start of the output. For example, a run
with both OCR and a cloud LLM may show this combination.

```text
  mode bibr XL (OCR + LLM) · OCR glm-llama (automatic) · llm cloud · memory aggressive
```

**Why.** `PIPELINE_MODE=xl` or `full` can come from `.env` or your shell.
`PIPELINE_MODE=auto` can select XL when it finds a configured LLM. A key
alone leaves the default standard mode unchanged. With no saved settings,
`--llm` gives `standard + LLM`. Adding `--ocr` requests both.

**Fix.** Run `bibr config show --sources` to find the setting. Use
`bibr config set PIPELINE_MODE standard` to change the saved default.
For one run, use `--standard` to skip LLM checks and reset the PDF reader
unless you pass an explicit OCR option. Enrichment has its own switch,
`--no-crossref`. See [What leaves your machine](../guides/privacy.md).

## A run without a key stops with "Google API key required"

```text
  ✗ Google API key required. Set LLM_API_KEY or GOOGLE_API_KEY environment variable.
    Run bibr setup to configure an LLM provider, or pass --standard to run on the local models alone (--no-llm for structural output only).
```

**Why.** You asked for XL mode or an LLM (`--xl`, `--refs llm`, `--llm` …) but none is
configured, so bibr falls back to its default cloud provider, Google, which needs a key.

**Fix.** Remove the LLM option and use `--standard`, or configure an LLM
with `bibr setup`. An explicit `--llm` overrides a saved
`PIPELINE_MODE=standard`. A conflicting `--standard` on the same command
produces an error.

```text
  ✗ Invalid option: --refs llm calls an LLM, which standard mode (--standard) never does. Run in XL mode (--xl) to use the LLM, or drop the option.
```

## A Gemini or Claude run stops with "needs the … extra"

```text
  ✗ LLM_PROVIDER=google needs the google-genai and jsonref packages, which the 'google' extra installs and this environment lacks. Install it with: pip install "bibr[google]" (in a uv project: uv add "bibr[google]"; in a bibr source checkout: uv sync --extra google)
```

**Why.** The Google and Anthropic SDKs are extras, not part of core bibr. A run whose
LLM needs one stops before any work. With `--ocr gemini` or `--ocr anthropic`, a PDF
that needs OCR fails when the OCR starts.

**Fix.** Install the [extra](install.md#extras) in the environment where
bibr runs. For example, use `uv tool install --python 3.13 'bibr[google]'`
for the CLI or `uv add 'bibr[google]'` in a uv project. For Claude, replace
`google` with `anthropic`. `bibr setup` can install the extra for you.

## `bibr.chew()` fails in Jupyter

```text
RuntimeError: bibr.chew() cannot run inside an active event loop (e.g. Jupyter) — use 'await bibr.achew(...)' instead.
```

**Why.** Jupyter already runs an event loop, and `bibr.chew()` needs to start its own.

**Fix.** In a notebook cell, use the async form:

```python
result = await bibr.achew("paper.pdf")
```

The [Python guide](../guides/library.md#async) covers the async API and warm sessions.

## The first run is slow, or seems to hang

**Why.** bibr downloads models from Hugging Face when it first needs
them. For the sample PDF with an empty cache, that is about 2 GB.
On a CPU, the first run also writes optimised copies of the model graphs to
`~/.cache/bibr/ort_opt` (about 3 GB), so allow about 6 GB of free disk in all.
The terminal shows a progress bar during downloads. When you pipe output,
the same stage can appear to sit still until the download finishes.

**Fix.** Run `bibr models download` once. It fetches all models with a progress
bar, and later runs start without a download. `bibr models` lists them, with
their sizes and which ones are on your computer. Local OCR and LLM weights can
add several GB. The first server startup can also take minutes.

## "HF_HUB_OFFLINE is set, so nothing can be downloaded"

**Why.** The setting `HF_HUB_OFFLINE` keeps bibr from downloading models, and one
is missing, for example after an update.

**Fix.** Turn it off once, fetch the models, and turn it on again:

```bash
bibr config set --global HF_HUB_OFFLINE false
bibr models download
bibr config set --global HF_HUB_OFFLINE true
```

If bibr says that your environment has its own value, unset that variable in your
shell first. See [Work without internet](../guides/offline.md).

## "You are sending unauthenticated requests to the HF Hub"

```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN ...
```

**Why.** Hugging Face says this when models download without an account token. It is
advice, not an error. `bibr chew` and `bibr batch` leave it out unless you pass `-v`;
you can still meet it in Python, in `bibr serve` or in the web demo's log.

**Fix.** Nothing is required. A free Hugging Face token in `HF_TOKEN` gives higher
download rate limits and silences the notice.

## "The web demo needs Gradio" from `bibr demo`

```text
  ✗ The web demo needs Gradio, which is not installed.
    Add the demo extra: uv tool install 'bibr[demo]' if bibr is installed as a tool, or uv add 'bibr[demo]' in a uv project.
```

**Why.** The web demo is an optional extra.

**Fix.** Installed as a uv tool, run `uv tool install --python 3.13 'bibr[demo]'`, then
`bibr demo`. In a uv project, run `uv add 'bibr[demo]'`, then `uv run bibr demo`. With
pip: `python -m pip install 'bibr[demo]'`. See [Web demo](../guides/demo.md).

## `uv` or `bibr`: command not found

**Why.** uv is not installed, `uv`'s tool bin directory is not on your `PATH` yet, or
`bibr` is installed inside a project environment that your shell does not see.

**Fix.** Install uv ([instructions](https://docs.astral.sh/uv/getting-started/installation/)).
If you installed with `uv tool install --python 3.13 bibr`, run `uv tool update-shell`
and open a new terminal. In a uv project, run bibr as `uv run bibr ...` from the project
folder. If `bibr` is missing after a `pip install`, check `python --version`.
Outside the [supported range](install.md#requirements) of Python 3.11.5 through
3.14, pip may select an older release or an empty placeholder.

## Where do my settings come from?

bibr reads `~/.bibr/.env`, then the `.env` in the current folder; environment
variables override both. To see which files exist:

```bash
bibr config path
```

```text
  /path/to/paper-extraction/.env — missing
  ~/.bibr/.env — missing
none found — `bibr config set` will create /path/to/paper-extraction/.env
```

To see every setting that differs from the default, and where it comes from:

```bash
bibr config show --sources
```

On a fresh install this prints `No non-default settings found.` A safe starting
`.env`, with every setting commented out, comes from `bibr config example`.
See [Configuration](../guides/configuration.md) and the
[settings reference](../reference/settings.md).

## How do I see more detail?

- `bibr chew paper.pdf -o paper.json -v` shows stage decisions, model loads
  and fallbacks as bibr runs. Use `-vv` for more detail.
- `bibr inspect paper.json` summarizes a result, with its warnings.
- `bibr doctor` checks the installation and configuration. Look for warnings
  or failures and the commands that fix them.

## Reporting a problem

Open an issue at [github.com/scienceverse/bibr/issues](https://github.com/scienceverse/bibr/issues/new/choose).
Pick **Wrong extraction** when bibr ran but a field is missing or wrong, and
**Crash or install problem** when it failed. Please include:

1. The exact command and its full output (add `-v` for more).
2. The output of `bibr --version` and `bibr doctor`.
3. Your operating system, and for GPU problems the output of `nvidia-smi`.
4. The paper, or its extracted JSON, if it may be shared.

Issues are public: remove API keys and paths you don't want to share, and attach only
papers that may be shared. Security problems go to the
[private advisory form](https://github.com/scienceverse/bibr/security/advisories/new)
instead.

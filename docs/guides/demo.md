# Web demo

`bibr demo` opens a page in your browser where you drop in one paper and see what bibr
extracts: the title, authors and abstract, the reference list, the full text, the tables,
and downloads in several formats. It runs the same pipeline as `bibr chew`, on the
machine where you start it. Use it to try bibr, to check a paper before you rely on it,
or to show bibr to someone. For many papers, use `bibr chew` on a folder or
[`bibr batch`](batch.md).

![The web demo after a run of the sample paper](../assets/demo.png)

## Install the extra

The demo needs Gradio, which comes with the `demo` extra:

```bash
uv tool install --python 3.13 'bibr[demo]'  # bibr installed as a tool
uv add 'bibr[demo]'                         # in a uv project
python -m pip install 'bibr[demo]'          # in a pip environment
```

Without the extra, `bibr demo` stops with a message that names the first two commands.
See [Installation](../getting-started/install.md#extras) for the other extras.

## Start it

```bash
bibr demo
```

(In a uv project, prefix with `uv run`: `uv run bibr demo`.) The demo
prints where it runs and opens that page in your browser:

```text
bibr demo is running at http://127.0.0.1:7860/
  Standard mode: local models only, no AI language model. PDFs are read from their text layer, so scanned PDFs can't be read.
  Press Ctrl+C to stop.
```

Press **Ctrl+C** in that terminal to stop it. If port 7860 is taken (another demo is
running, for example), it says so and suggests the next one; pick a port with
`--port`, as in `bibr demo --port 7861`.

The terminal shows warnings only. `--log-level info` shows bibr's log as well, and
`--log-level debug` everything.

By default, the demo runs in **standard mode**: local models only, no LLM
(large language model), no API key, and PDFs read from their text layer. On a fresh
machine, the demo shows a notice under the status line (and in the terminal banner)
telling you how much will download from Hugging Face on the first paper and why the first
paper takes longer; once the first paper finishes, the notice disappears and later papers
reuse the cached, loaded models.

## What you see

1. A line under the title says how the demo reads papers, followed by the first-paper
   notice until the first run warms the models and an **Extraction mode** toggle
   (**Standard** vs. **XL**). When an LLM is configured (and `--standard` was not passed),
   you can switch between Standard and XL right on the page without restarting the demo.
   **Settings in use** opens the details: the mode, how PDF text is read, the LLM, and
   the reference parser (`bibr demo --help` lists the startup options).
2. Choose a paper: a PDF, Word (.docx), JATS XML, HTML or ePub file, up to 10 MB by default. Then
   click **Extract**. **Try a sample paper** runs the short, made-up paper that ships
   with bibr, the one `bibr chew --sample` reads, so you can try the demo without a
   paper at hand.
3. The result starts with what you would look for first: the title, the authors (`*`
   marks a corresponding author), the journal, year, volume, pages and DOI (a link to
   doi.org), the keywords and the abstract. Below them are the paper type and field,
   and counts of what was found.
4. **Notes on this extraction** says in plain words what the run did differently (for
   example, if tables were rebuilt from the text layer) and which fields bibr is less
   sure of, so you can check them against the paper. The full list is in
   `extraction.warnings` and `extraction.validation` of the JSON
   ([What you get](../getting-started/output.md#validation-and-warnings)).
5. The tabs:

    | Tab | What it shows |
    |---|---|
    | **References** | The reference list: title, authors, year, venue and DOI, with a search box. With Crossref enrichment on (`CROSSREF_ENRICH=true`, see [Configuration](configuration.md#crossref-enrichment)), the Crossref matches are listed under it. |
    | **Full text** | The text by section, with figure and table captions where they occur, and the footnotes at the end. |
    | **Tables & figures** | Each table with its caption, and the figures with their captions. |
    | **Authors & sections** | The authors with affiliation, ORCID, email and corresponding author; the section headings and the kind of section each was read as. |
    | **More** | In-text citations and what each points to, statistics reported in the text (such as t(28) = 2.10), links, and the whole JSON. |

When a paper cannot be read, the result area says what happened and what to do next,
and stays until you run another paper. Choosing another file clears the last
paper's results.

## Downloads

| Button | What you get |
|---|---|
| **Download JSON** | The full export, the same file `bibr chew -o` writes. See [What you get](../getting-started/output.md). |
| **BibTeX**, **RIS** | The paper's reference list, for a reference manager. `bibr references` writes the same from saved exports. Shown when the paper has references. |
| **Data tables (Parquet, .zip)** | One Parquet file per table (authors, references, sentences, ...), keyed by `paper_id`, as `bibr tables` writes them. |
| **Download these tables as CSV (.zip)** | On the **Tables & figures** tab: one CSV file per table printed in the paper. |

With `FIGURE_IMAGES=true` the JSON carries the figure images, and a **JSON without
images** button gives the same file without them.

The demo deletes uploaded papers and downloads after an hour (see
[Settings for a shared demo](#settings-for-a-shared-demo)), so save what you need.

## Scanned PDFs

In standard mode the demo reads a PDF's text layer: the text a born-digital PDF carries. A
scan has only page images, so the demo says **This PDF is a scan, so the demo can't read
it**. Word, JATS XML, HTML and ePub files never need OCR (optical character recognition,
which reads text from page images).

To read scans, start the demo with an OCR backend:

- `bibr demo --ocr anthropic` sends the page images to Anthropic's cloud model. Set
  `ANTHROPIC_API_KEY` first. The page images leave your machine
  ([What leaves your machine](privacy.md)).
- On a machine with an NVIDIA GPU or Apple Silicon, `bibr setup` can configure a local
  OCR model; restart the demo after it. [Configuration](configuration.md#ocr-backends)
  lists every backend, and `bibr doctor` shows which can run on your machine.

The hosted demo at [try.bibr.org](https://try.bibr.org) reads scans too.

## bibr XL, presets and other options

The demo picks its mode as `bibr chew` does: **standard mode** by default, or **XL
mode** when `--xl` is passed, `PIPELINE_MODE=xl` is set (for example by `bibr setup`),
or an explicit LLM option (`--llm`, `--refs llm`) is given. In XL mode, the configured
LLM reads what the local models are unsure of; parts of the paper's text then go to that
LLM's provider. The options:

| Option | What it does |
|---|---|
| `--standard` | Standard mode whatever is configured: local models only, no LLM call. |
| `--xl` | XL mode, with OCR and the configured LLM. |
| `--llm BACKEND` | The LLM backend: `cloud`, or a managed local server (`local`, `vllm`, `vllm-mlx`, `rapid-mlx`, `llama-cpp`, `llmster`). |
| `--refs llm` / `--refs ner` | Parse references with the LLM, or with the local model (the default). |
| `--ocr BACKEND` | The OCR backend, as above. |
| `--memory MODE` | `aggressive`, `balanced` or `keep_all`: how many models stay loaded at once ([Pages and memory](configuration.md#pages-and-memory)). Left out, bibr chooses from the machine. |
| `--presets` | A preset menu under **Settings in use**, listing the presets saved with `bibr preset save NAME` ([Presets](configuration.md#presets)). A switch applies to everyone using the demo. |
| `--no-browser` | Do not open the demo URL in a local browser on startup (also disabled automatically when `--host` is non-loopback). |

`--standard` together with `--llm` or `--refs llm` is refused, since both call an LLM.

## Settings for a shared demo

These are process environment variables, not `.env` keys: set them in the shell that
starts the demo. In PowerShell, for example: `$env:DEMO_CACHE_TTL_SECONDS="1800"`.

- `DEMO_MAX_FILE_SIZE_MB` (default 10) limits uploads. A larger upload is refused while
  it arrives. A value that is not a positive whole number stops the demo at start.
- `DEMO_MAX_PAGES` (default 0, no limit) limits PDF page count before extraction starts.
  Set a positive whole number (for example `50`) on a shared CPU demo so a long book or
  thesis cannot exhaust memory. Any value that is not a non-negative whole number stops
  the demo at start.
- `DEMO_QUEUE_MAX_SIZE` (default 0, Gradio's default) caps the Gradio request queue with
  a concurrency limit of 1 (for example `16`) so burst traffic cannot pile unbounded
  requests into memory. Any value that is not a non-negative whole number stops the demo
  at start.
- `DEMO_PUBLIC_NOTICE` (unset by default) renders a warning banner directly above the
  file uploader and redacts uploaded filenames in server logs (logging only the file
  extension, such as `uploaded .pdf file`). Set it to `true` (or `1` / `default`) for
  bibr's built-in confidentiality warning, or to any custom Markdown text.
- `DEMO_WARMUP` (unset by default) loads the Standard models directly onto the demo's
  pipeline ahead of the first paper. Set `true` to finish loading before the page is
  served (~7 seconds on two CPU cores with cached graphs), or `background` to bind the
  web port immediately and warm the pipeline in a background thread (faster cold wakeups
  on Spaces; a request arriving mid-warmup waits seamlessly for it to finish). Ignored in
  XL mode and with `DEMO_ZEROGPU`.
- `DEMO_ZEROGPU` (unset by default) runs paper extraction inside Hugging Face ZeroGPU's
  `@spaces.GPU`, in a step that keeps CUDA out of the process that serves the page. It
  is off on ZeroGPU hardware too unless you set it to `true`: see
  [Hosting on Hugging Face Spaces](#hosting-on-hugging-face-spaces) for what it costs.
- `DEMO_ZEROGPU_DURATION` (default 60) sets the per-request ZeroGPU lease duration in
  seconds (`@spaces.GPU(duration=...)`). Any value that is not a positive whole number
  stops the demo at start.
- `DEMO_CACHE_TTL_SECONDS` (default 3600) is how long uploaded papers and downloads are
  kept. Gradio looks for old files every five minutes, so a file is deleted at most five
  minutes after it reaches that age. All of them are deleted when the demo stops. `0`
  keeps them. Any other value that is not a whole number of seconds stops the demo at
  start.

While the demo deletes its files, it leaves the OCR disk cache off unless you set
`CACHE_OCR` yourself. With `DEMO_CACHE_TTL_SECONDS=0` it turns that cache on, so a paper
you run again skips OCR. The cache keeps each paper's OCR text, with no expiry, in
`CACHE_OCR_DIR` (default `$XDG_CACHE_HOME/bibr/ocr`, or `~/.cache/bibr/ocr` when
`XDG_CACHE_HOME` is unset). On a demo other people upload to, keep the cleanup on and do
not turn `CACHE_OCR` on, in the shell or in `.env`.

Gradio deletes the files but not the folders they were in: an empty folder for each
paper's downloads, and one named after a hash of each uploaded paper. Its cleanup also
runs as one background task that stops for good after an error. Unless `GRADIO_TEMP_DIR`
is set, `bibr demo` creates a private `bibr-demo-*` temp folder (mode 0700) and removes it
on exit, rather than using Gradio's shared `<tmp>/gradio`. For a hosted demo on Linux,
give the demo a temp folder of your own with `GRADIO_TEMP_DIR` and sweep it from
cron as well, with an age above `DEMO_CACHE_TTL_SECONDS`. For the default hour, every 15
minutes:

```bash
# Before starting the demo:
export GRADIO_TEMP_DIR=/srv/bibr-demo/tmp
# crontab entry (one line):
*/15 * * * * find /srv/bibr-demo/tmp -mindepth 1 -type f -mmin +75 -delete; find /srv/bibr-demo/tmp -mindepth 1 -type d -empty -mmin +5 -delete
```

The demo turns off Gradio's usage analytics (`GRADIO_ANALYTICS_ENABLED`) unless you set
that variable yourself.

## Security: sharing the demo

By default the demo listens on `127.0.0.1`, so only your own machine can reach it.
Anyone who reaches a demo can process papers on your machine, and on your LLM quota in
XL mode, and with `--presets` switch the configuration for everyone. So:

- Without `GRADIO_PASSWORD`, `bibr demo` refuses to start with `--share` (a temporary
  public link from Gradio) or with a `--host` other than a loopback address, such as
  `0.0.0.0`. It exits with status 2 before any model loads.
- With `GRADIO_PASSWORD` set, the page asks for a username and that password. The
  username is `GRADIO_USERNAME`, or `demo` when it is unset.
- `--allow-unauthenticated` starts it open to anyone who reaches it. Use it only on a
  network you trust.

To show the demo to someone elsewhere, run it on the machine that has bibr configured,
with a username and a strong password. In PowerShell:

```powershell
$env:GRADIO_USERNAME="supervisor"
$env:GRADIO_PASSWORD="replace-with-a-long-random-password"
uv run bibr demo --share
```

On macOS or Linux, use `export GRADIO_USERNAME=...` and `export GRADIO_PASSWORD=...`
instead. The demo prints the public link. Send the link and the password separately.
That machine downloads the models and processes the uploaded papers; the other person
needs only a browser. Treat a share link as a temporary evaluation endpoint, stop the
demo after the session, and do not use it for confidential papers unless the hosting
and data handling have been approved.

For a production service, see [Production deployment](deployment.md).

## Hosting on Hugging Face Spaces

The repository includes a ready-to-deploy Gradio SDK Space scaffold under
`spaces/huggingface/` in the [bibr repository](https://github.com/scienceverse/bibr/tree/main/spaces/huggingface)
for hosting a public, Standard-mode demo on Hugging Face's free CPU basic tier or any
larger one:

- Loads the models once directly onto the shared CPU pipeline in the background while the
  Space serves the page (`DEMO_WARMUP=background`), so waking a sleeping Space takes ~15
  seconds instead of waiting for every model first, and each paper takes its reading time
  only (~5 seconds for the 2-page sample and ~34 seconds for a 15-page paper on free
  2-vCPU hardware; ~3x faster on 8-vCPU CPU upgrade).
- Keeps the model files in the Space's image: `README.md` lists the files Standard mode
  loads, at the commits bibr pins, under `preload_from_hub`, and Hugging Face downloads
  them when it builds the image. It accepts at most 10 repositories, so the list has the
  10 largest (all but about 20 MB). At start, `prefetch_models.py` finds them in the
  cache and downloads the rest, and whatever a newer bibr pins (it never initializes
  CUDA). Print the list for the installed bibr with
  `python prefetch_models.py --print-preload`.
- Leaves **ZeroGPU** off unless you set the Space variable `DEMO_ZEROGPU=true` on
  ZeroGPU hardware; `app.py` then swaps in `onnxruntime-gpu[cuda,cudnn]` and runs
  extraction inside `@spaces.GPU`. ZeroGPU starts a new worker for each request, and
  that worker loads every model again: the one-page sample took 56 seconds on the public
  Space, most of it loading. Each request also reserves `DEMO_ZEROGPU_DURATION` seconds
  (times a platform factor, 1.5 when this was measured) of the visitor's daily ZeroGPU
  quota, so with the Space's 120 seconds a visitor who is not signed in gets one paper a
  day. It pays off for long papers on a Space whose visitors sign in.
- Reads scanned PDFs when you set the Space variable `OCR_BACKEND` to an
  [OCR backend](configuration.md#ocr-backends) the Space can reach, such as `paddle-http`
  with `OCR_BASE_URL`, or a cloud vision model with its key as a Space secret and its
  extra in `requirements.txt`. The page stays in Standard mode.
- Enables the public confidentiality warning and log filename redaction
  (`DEMO_PUBLIC_NOTICE=true`), caps uploads at 10 MB and 50 PDF pages, caps the queue at
  16 requests, and deletes uploads/downloads after 5 minutes (`DEMO_CACHE_TTL_SECONDS=300`)
  alongside a background temp-folder sweeper in `app.py`.
- Can be uploaded manually with `huggingface_hub` (`hf upload`) or synced automatically
  when `PUBLISH_HF_SPACE=true` and `HF_SPACE_TOKEN` (in the `huggingface-space` GitHub
  environment) are configured: `release.yml` updates the Space to the exact released
  version right after `publish-pypi` succeeds, and `hf-space.yml` syncs changes to
  `spaces/huggingface/` on `main` (or via manual `workflow_dispatch`) against the latest
  stable PyPI release. That sync is skipped while the latest release is older than the
  scaffold needs (0.9.6, the first whose demo reads the public-demo settings above); pass
  `bibr_spec` to publish another build.

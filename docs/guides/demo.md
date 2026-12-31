# Web demo

Open the [Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr)
to read one paper in your browser and download the results. The two-page
sample lets you try it without uploading a file. For a folder of papers,
use the [Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).

!!! warning "The Space runs on a public server"
    Choosing a file uploads it to Hugging Face. Keep confidential papers,
    unpublished manuscripts and peer-review files on your own machine.
    [Run the demo locally](#install-the-extra) and check
    [what leaves your machine](privacy.md).

## What you see

1. Choose **Try a sample paper**. This runs the same synthetic paper as
   `bibr chew --sample`. If the Space is waking up, the first run can take longer.
2. Check the title, authors and abstract. On the sample, look for Ada Vole
   and Boris Capybarov, ten references and one table. A `*` beside an author
   marks a corresponding author.
3. Look at **Notes on this extraction** when it appears. It flags fields to
   double-check and explains decisions such as rebuilding a table from the
   PDF text layer. The JSON includes [validation details](../getting-started/output.md#validation-and-warnings).
4. Open **Tables & figures** to check the table against the paper, then
   **Download JSON** to save the complete result.

![Results from the bundled sample paper in the bibr web demo](../assets/demo.png)

| Tab | What to look for |
|---|---|
| **References** | Search the bibliography by title, author, year, venue or DOI. A demo with [Crossref enrichment](configuration.md#crossref-enrichment) enabled also shows matches. |
| **Full text** | Read by section, with captions in place and footnotes at the end. |
| **Tables & figures** | Check table cells, figures and captions. |
| **Authors & sections** | Check affiliations, ORCID, email, corresponding authors and section types. |
| **More** | Follow citations to references, inspect reported statistics and links, or view the JSON. |

**Try your own file.** The Space accepts a single PDF with selectable text,
Word (`.docx`), JATS XML, HTML or ePub, up to 10 MB and 50 PDF pages.
Choose the file, then click **Extract**. Choosing another file clears the
previous result and stops a paper that is still being read. If the demo cannot
read your paper, the result area shows the problem and what to try next.

For [scanned PDFs](#scanned-pdfs) or a Google Drive folder, use the
[Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
with non-confidential files. Google hosts the notebook. For a local
collection, use [batch processing](batch.md).

## Downloads

| Button | What you get |
|---|---|
| **Download JSON** | The full export, as written by `bibr chew -o`. See [What you get](../getting-started/output.md). |
| **BibTeX**, **RIS** | The paper's reference list for a reference manager. These appear when bibr finds references. `bibr references` exports the same formats from saved results. |
| **Parquet (.zip)** | One Parquet file per table (authors, references, sentences and more), keyed by `paper_id`, as written by `bibr tables`. |
| **Download these tables as CSV (.zip)** | One CSV file per table printed in the paper. Find this on **Tables & figures**. |
| **Download these statistics as CSV** | Every statistic in the text with its page and sentence, for a spreadsheet. Find this on **More**. `bibr statistics` writes the same [columns](../getting-started/output.md#a-spreadsheet-of-the-statistics). |

With `FIGURE_IMAGES=true`, the JSON includes figure images. **JSON without
images** gives you the same file with those images removed.

Save your results promptly. Uploads and downloads become eligible for
periodic cleanup after five minutes on the public Space, or an hour on a
local demo with [default settings](#settings-for-a-shared-demo).

## Install the extra

For a browser interface running on your own computer, install the `demo`
extra. It includes Gradio. Use the command that matches your
[installation](../getting-started/install.md#extras).

| Environment | Command |
|---|---|
| Command-line tool | `uv tool install --python 3.13 'bibr[demo]'` |
| uv project | `uv add 'bibr[demo]'` |
| Python environment with pip | `python -m pip install 'bibr[demo]'` |

## Start it

```bash
bibr demo
```

In a uv project, run `uv run bibr demo`. The command opens your browser and
prints the address in the terminal, usually `http://127.0.0.1:7860/`.
Press **Ctrl+C** in that terminal to stop it. If the port is taken, use
`bibr demo --port 7861`. For more log detail add `--log-level info` or
`--log-level debug`.

With default settings the demo runs on your computer, reads selectable text
and needs no API key. The first run may download models from Hugging Face.
A notice explains what to expect. Later papers reuse the loaded models.

Check **Settings in use** for the mode, PDF reader, language model and
reference parser. If an LLM is configured and the demo allows switching,
use **Extraction mode** to switch between Standard and XL. The switch applies
to everyone using the demo: a page that still shows the old settings reads no
paper until it shows those in use. To keep the PDF reader on selectable text
and turn off LLM checks, start with `bibr demo --standard --ocr text-layer`.
For private work also check that `CROSSREF_ENRICH=false`, the default.

## Scanned PDFs

If the demo says **This PDF is a scan, so the demo can't read it**, try a
copy with selectable text. For an image-only PDF, choose optical character
recognition (OCR). The public Space has no OCR backend.

- **On your computer**, start with `bibr demo --standard --ocr paddle` to
  add local OCR without LLM checks. Run `bibr doctor` to check your setup.
  See [Read scanned PDFs](scans.md).
- **In Colab**, choose an OCR backend in the first cell of the
  [notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
  before running it. Use non-confidential files.
- **With a cloud OCR provider**, page images leave the machine running the
  demo. For example, install the `demo` and `anthropic` extras, set
  `ANTHROPIC_API_KEY` and start `bibr demo --standard --ocr anthropic`.
- **With `--ocr paddle-http`**, page images go to the server at `OCR_BASE_URL`.
  Check who runs that server before uploading a paper.

Word, JATS XML, HTML and ePub files are parsed directly. See
[all OCR backends](configuration.md#ocr-backends) and
[what leaves your machine](privacy.md).

## bibr XL, presets and other options

The local demo reads your configuration at startup. Standard mode uses
local models for metadata. XL requests OCR and LLM checks. In the demo
launcher, `--ocr` and `--llm` each take a backend name. To use LLM checks
with selectable text, specify `--ocr text-layer` as well as an LLM backend.

| Option | What it does |
|---|---|
| `--standard` | Disable LLM checks and lock the mode switch. Check OCR and enrichment separately. |
| `--xl` | Request both OCR and the configured LLM. |
| `--llm BACKEND` | Choose `cloud` or a managed local server (`local`, `vllm`, `vllm-mlx`, `rapid-mlx`, `llama-cpp`, `llmster`). |
| `--refs llm` / `--refs ner` | Parse references with the LLM or the local model (default). |
| `--ocr BACKEND` | Choose the PDF reader, including `text-layer`. |
| `--memory MODE` | Choose how many models stay loaded with `aggressive`, `balanced` or `keep_all`. By default bibr chooses based on the machine. See [Pages and memory](configuration.md#pages-and-memory). |
| `--presets` | Show [presets](configuration.md#presets) saved with `bibr preset save NAME` under **Settings in use**. A switch applies to everyone using the demo. |
| `--no-browser` | Skip opening the demo in a local browser at startup. This is automatic for a non-loopback `--host`. |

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
- `DEMO_CACHE_TTL_SECONDS` (default 3600) sets the age at which uploads and
  downloads become eligible for cleanup. Gradio checks every five minutes or
  at this interval if shorter. Cleanup is periodic and can fail. A value of
  `0` disables the periodic cleanup. Invalid values stop the demo at startup.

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
bibr demo --share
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
  that worker loads every model again. Each request reserves time against
  the visitor's ZeroGPU quota based on `DEMO_ZEROGPU_DURATION`. This is most
  useful for longer papers.
- Reads scanned PDFs when you set the Space variable `OCR_BACKEND` to an
  [OCR backend](configuration.md#ocr-backends) the Space can reach, such as `paddle-http`
  with `OCR_BASE_URL`, or a cloud vision model with its key as a Space secret and its
  extra in `requirements.txt`. The page stays in Standard mode.
- Enables the public confidentiality warning and log filename redaction
  (`DEMO_PUBLIC_NOTICE=true`), caps uploads at 10 MB and 50 PDF pages, caps the queue at
  16 requests, and sets a five-minute cleanup threshold for uploads and
  downloads (`DEMO_CACHE_TTL_SECONDS=300`). A second background task in
  `app.py` also checks for old files.
- Can be uploaded manually with `huggingface_hub` (`hf upload`) or synced automatically
  when `PUBLISH_HF_SPACE=true` and `HF_SPACE_TOKEN` (in the `huggingface-space` GitHub
  environment) are configured: `release.yml` updates the Space to the exact released
  version right after `publish-pypi` succeeds, and `hf-space.yml` syncs changes to
  `spaces/huggingface/` on `main` (or via manual `workflow_dispatch`) against the latest
  stable PyPI release. Automatic sync requires bibr 0.10.0 or newer for the
  public-demo settings above. Pass `bibr_spec` to publish a specific build.

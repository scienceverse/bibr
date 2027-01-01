# Quickstart

Try bibr on the two-page sample, check one result against the paper, then
export its references. You can start without a file of your own.

- **One paper.** Choose **Try a sample paper** in the
  [Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr).
  The public Space also accepts non-confidential files up to 10 MB. PDFs
  need selectable text and can have up to 50 pages.
- **Several papers or a Google Drive folder.** In the
  [Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb),
  run the setup and sample cells first. Google hosts the notebook. GPU availability
  varies. For scans, choose an OCR backend in the setup cell.
- **Private or unpublished papers.** Follow the local steps below. The defaults
  keep the paper on your machine. Check [what leaves your machine](../guides/privacy.md)
  if you have saved settings.

## 1. Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
this command in a terminal. It installs Python 3.13 if needed.

```bash
uv tool install --python 3.13 bibr
```

You can now run `bibr` from any folder. If your shell cannot find it, run
`uv tool update-shell` once and open a new terminal.

For a Python project, use `uv add bibr` and prefix the commands below with
`uv run`. See [Installation](install.md) for pip, extras and updates.

## 2. Chew a paper

Start with the included synthetic PDF. On first use, bibr downloads its
models from Hugging Face. To see which ones and how large they are, run
`bibr models`.

```bash
bibr chew --sample -o sample.json
```

Look for `✓ Wrote sample.json` in the terminal. The file appears in your
current folder. The first run can take a few minutes. Later runs reuse
the downloaded models.

By default, bibr reads the PDF's **text layer**, the text you can select
on the page. It uses local models and needs no GPU or API key. A PDF made
entirely of page images [needs OCR](troubleshooting.md#a-scanned-pdf-stops-with-no-usable-text-layer).

## 3. Look at the result

Print a summary of the extracted paper and any warnings.

```bash
bibr inspect sample.json
```

The sample should have two authors (Ada Vole and Boris Capybarov), one table
and ten references. The [full summary](output.md#the-summary) also shows
12 reported statistics. To check the first one, open `sample.json` and find
`d = 0.82` in the `stat` table. Its `text_id` points to sentence 4 in `text`,
in the abstract on page 1. [Follow the links in Python](output.md#following-the-links).

Always compare important fields with the original. A clean validation report
means the checks passed, and extraction errors can still slip through.

**Export the references** for a reference manager.

```bash
bibr references sample.json -o refs.bib
```

This writes ten entries in BibTeX. Use `refs.ris` for RIS or `refs.json`
for CSL-JSON. Zotero imports all three.

**List the statistics** with their sentences for Excel or LibreOffice.

```bash
bibr statistics sample.json -o statistics.csv
```

[A spreadsheet of the statistics](output.md#a-spreadsheet-of-the-statistics) explains the columns.

**Try your own paper.** Replace `paper.pdf` with the path to your file.

```bash
bibr chew paper.pdf -o paper.json
bibr inspect paper.json
```

The same command reads Word (`.docx`), [JATS/BITS XML and article bundles](../guides/library.md#jats-bits-and-article-bundles),
HTML and ePub files directly.
[What you get](output.md#files-next-to-the-result) explains the extra
`.core.json` and `.receipt.json` files.

## 4. Common variations

| Goal | Command |
|---|---|
| Save one JSON file per paper in a folder | `bibr chew papers/ -o results/` |
| Read only pages 1 to 3 | `bibr chew paper.pdf --pages 1-3` |
| Skip the reference list | `bibr chew paper.pdf --refs off` |
| Look up the references and the paper's DOI at Crossref, and institutions and funders at ROR | `bibr chew paper.pdf --crossref` |
| Preview the plan without processing the paper | `bibr chew paper.pdf --dry-run` |
| See more detail while bibr runs | `bibr chew paper.pdf -v` |
| Export all reference lists from a folder of results | `bibr references results/ -o refs.bib` |
| List all p-values from a folder of results in a spreadsheet | `bibr statistics results/ -o p-values.csv --p-values` |
| Save Parquet tables for pandas, DuckDB or R | `bibr tables results/ --out tables/` |
| Process a large folder and resume after an interruption | `bibr batch papers/ --out corpus/` |
| Export the latest paper JSON files from that batch | `bibr export-json corpus/ -o exports/` |
| Write per-paper JSON and flat Parquet tables during a batch | `bibr batch papers/ --out json-corpus/ --format json` |
| Check your setup | `bibr doctor` |

For `bibr chew`, a folder, a glob or several inputs write one JSON file per
paper into the `-o` directory. Only a single input file can take a file name
as `-o`. For `bibr batch`, `--out` always names a directory. See the
[batch layout](../guides/batch.md#output-layout) and the [CLI reference](../reference/cli.md).

## 5. Optional: bibr XL (OCR + LLM)

Choose optical character recognition (OCR) to read page images, a large
language model (LLM) to check uncertain fields, or both. With default
settings, these commands select each combination.

| Command | PDF reader | Metadata extraction |
|---|---|---|
| `bibr chew paper.pdf` | Selectable text | Local models |
| `bibr chew scan.pdf --ocr` | OCR | Local models |
| `bibr chew paper.pdf --llm` | Selectable text | With LLM checks |
| `bibr chew scan.pdf --xl` | OCR | With LLM checks |

`--xl` is shorthand for `--ocr --llm`. A saved OCR setting also applies to
`--llm`. Use `--no-ocr` to force the text layer. Use `--standard` to skip
LLM checks and reset the PDF reader unless you also specify an OCR option.
[Enrichment](../guides/privacy.md#crossref-enrichment) is independent.

To choose and configure the models for your machine, run the setup wizard.

```bash
bibr setup
```

Press Enter to keep standard mode. Answer **No** to see an XL plan for your
hardware. Options include local models on an NVIDIA GPU or Apple Silicon,
a server you run, and Claude Haiku 5.5 with an Anthropic API key. The Claude
plan sends page images and extracted text to Anthropic and asks for your
consent first.

The wizard writes your choices to `.env`. It can install extras and test
one page of the sample. See [Choosing an extraction model](../guides/extraction-models.md),
[Configuration](../guides/configuration.md) and
[Windows and GPU setups](../guides/windows-gpu.md).

## Where to go next

- [Read the JSON and check warnings](output.md)
- [Fix an error or a slow first run](troubleshooting.md)
- [Use bibr in Python](../guides/library.md)
- [Read the results in R or Metacheck](../guides/r.md)
- [Process a large collection](../guides/batch.md)

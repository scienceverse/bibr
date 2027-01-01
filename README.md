# [![bibr 🦫 — bibr chew paper.pdf | bibr.org](https://raw.githubusercontent.com/scienceverse/bibr/main/docs/assets/readme-banner.png)](https://bibr.org)

<!-- badges: start -->
[![PyPI version](https://img.shields.io/pypi/v/bibr.svg)](https://pypi.org/project/bibr/)
[![Docs](https://img.shields.io/badge/docs-bibr.org-blue)](https://bibr.org)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-thesanogoeffect%2Fbibr-yellow)](https://huggingface.co/spaces/thesanogoeffect/bibr)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
![Made in Europe](https://img.shields.io/badge/Made_in_Europe-003399?logo=european-union&logoColor=FFCC00)
[![codecov](https://codecov.io/gh/scienceverse/bibr/graph/badge.svg?token=Mt0vQyE4qX)](https://codecov.io/gh/scienceverse/bibr)
<!-- badges: end -->

**bib**liography **r**odent turns scientific papers (PDF, Word DOCX, JATS XML, HTML and
ePub) into structured JSON: title, authors and affiliations, abstract, sections and
sentences, tables, figures, equations and a parsed reference list. Follow a statistic back
to its sentence and, when available, its page in the source.
It runs on a laptop with no API key. bibr was built for
[Metacheck](https://github.com/scienceverse/metacheck) and metascience research, and works
on its own.

> **Alpha.** Expect bugs and uneven extraction quality, and check important fields against
> the paper. On [300 new open-access papers](https://bibr.org/limitations/#on-300-new-papers),
> 98% passed our check of title, DOI, author names and reference list with bibr 0.10.0,
> and in 88% the title, the DOI and all author names were right and no reference was
> missing or extra. Affiliations, grant numbers, in-text citations and the numbers in
> tables need a closer look: see
> [where bibr is strong and where it isn't](https://bibr.org/limitations/). Evaluation is
> strongest for English-language social-science papers. The
> [JATS benchmark](https://github.com/scienceverse/bibr-jats-eval), an earlier test of
> bibr's XL mode against GROBID on 300 other papers, is public with its papers, answer
> key and scores.

## Try it

- [**Try on Hugging Face**](https://huggingface.co/spaces/thesanogoeffect/bibr).
  Run the sample or upload one non-confidential paper to a public server.
  PDFs need selectable text. The limits are 10 MB and 50 PDF pages.
- [**Open in Colab**](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).
  Process one paper or a Drive folder on Google's infrastructure. For scans, choose
  an OCR backend in the first cell. GPU availability varies.
- [**Install locally**](https://bibr.org/getting-started/install/).
  Keep sensitive papers on your own computer. Check
  [what leaves your machine](https://bibr.org/guides/privacy/) before enabling
  cloud OCR, a hosted LLM or enrichment.

To try the sample locally, install [uv](https://docs.astral.sh/uv/getting-started/installation/).
It installs Python for you.

```bash
uv tool install --python 3.13 bibr
bibr chew --sample -o sample.json   # the sample paper that ships with bibr
bibr inspect sample.json            # a summary of the result
```

If your shell cannot find `bibr` right after installing, run `uv tool update-shell` and
open a new terminal. Your own paper works the same way from any folder:
`bibr chew paper.pdf -o paper.json`.

To use bibr as a Python library in a project, run `uv add bibr` in a uv project (or
`python -m pip install bibr` in an existing Python 3.11.5–3.14 environment).

There is nothing to configure. By default, bibr runs locally with its own models,
no LLM and no API key.

- **First run.** With an empty cache, the sample downloads about 2 GB of models
  from Hugging Face. `bibr models` lists them, and `bibr models download` fetches all
  of them at once, so that you can [work without internet](https://bibr.org/guides/offline/).
- **After that:** in our tests, about half a minute for a full-length paper on a CPU,
  and under 10 seconds for the two-page sample.
- **Disk and memory.** Allow about 6 GB of free disk and 8 GB of memory. Besides the
  download, bibr on a CPU writes about 3 GB of optimised model graphs to
  `~/.cache/bibr/ort_opt`, and the Python packages take about 0.55 GB.
- **Scanned PDF?** Standard mode reads the text layer that a born-digital PDF carries
  (and can automatically recover eligible searchable scans that carry an embedded OCR
  text layer). An image-only scan has none and needs OCR (`--ocr` or `--xl`). It can run on
  your computer after [one more install](https://bibr.org/guides/scans/): a page takes
  about 8 seconds on a small NVIDIA card and about a minute on a laptop without one.
  Word, JATS, HTML and ePub files need no OCR.

Have the publisher's XML? Run `bibr chew paper.nxml -o paper.json`.
Add `--pdf paper.pdf --region-meta` to locate matching sentences on the PDF.
See [JATS, BITS and article bundles](docs/guides/library.md#jats-bits-and-article-bundles)
for supported formats and limits.

## What you get

Running `bibr inspect sample.json` on the bundled sample gives this summary.

```text
Title: The Coefficient of Rodential Efficiency: A Synthetic Benchmark
Authors: 2 (Ada Vole, Boris Capybarov)
DOI: —
Paper type: empirical
Extracted by: bibr 0.10.0

Sections: 7
Sentences: 33
Tables: 1   Figures: 0   Footnotes: 0   Equations: 0   Stats: 12

References
  Bibliography entries: 10
  In-text citations: 22 linked → 10 of 10 references cited (100%)
  Enrichment: not present

Validation
  clean (0 errors, 0 warnings)
```

The JSON links tables by ID. In this excerpt, the first reported statistic
points to sentence 4 in the abstract. Its `start` and `end` locate the exact
phrase in that sentence. Mathematical formulas have a separate `equation`
table, which is empty for this sample.

```json
{
  "paper_id": "sample_paper",
  "schema_version": "13.0",
  "metadata": {"title": "The Coefficient of Rodential Efficiency: A Synthetic Benchmark",
               "language": "en", "paper_type": "empirical", "doi": null},
  "author": [{"author_id": 1, "given": "Ada", "family": "Vole", "orcid": null}],
  "section": [{"section_id": 2, "header": "Abstract", "section_type": "abstract"}],
  "text": [{"text_id": 4, "section_id": 2, "page_number": 1, "kind": "abstract",
            "text": "Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of d = 0.82."}],
  "stat": [{"stat_id": 1, "text_id": 4, "start": 134, "end": 142,
            "verbatim": "d = 0.82", "lhs": "d", "comp": "=", "rhs": "0.82"}],
  "equation": [],
  "bib": [{"bib_id": 1, "title": "Synthetic coefficients for pipeline testing", "year": 2023,
           "container": "Journal of Fabricated Metrics", "doi": "10.9999/jfm.2023.0145"}],
  "extraction": {"validation": {"errors": 0, "warnings": 0}, "settings": {"mode": "standard"}}
}
```

[What you get](https://bibr.org/getting-started/output/) walks through every table, the
validation block and the files written next to the result.

## Next steps

**Folders and corpora.**

```bash
bibr chew papers/ -o results/          # every paper in a folder, one JSON each
bibr batch papers/ --out corpus/       # resumable Parquet parts in corpus/tables/
bibr export-json corpus/ -o exports/   # latest version of each paper as JSON
bibr tables results/ --out tables/     # JSON results → one Parquet file per table
bibr references results/ -o refs.bib   # reference lists → BibTeX (.ris, CSL-JSON .json)
bibr statistics results/ -o stats.csv  # statistics in the text, with their sentences → CSV
```

For per-paper JSON and one Parquet file per table in the same run, use
`bibr batch papers/ --format json --out json-corpus/`. See
[Batch runs](https://bibr.org/guides/batch/).

**Python.**

```python
import bibr

result = bibr.chew("paper.pdf")
print(result.title)
references = result.references.df  # pandas DataFrame
result.save("result.json")

bibr.write_tables(bibr.chew("papers/"), "tables/")  # corpus → Parquet, keyed by paper_id
bibr.write_references(result, "refs.bib")  # reference list → BibTeX, RIS, or CSL-JSON
```

In Jupyter, or anywhere an event loop is already running, use
`result = await bibr.achew("paper.pdf")` instead. See the
[Python guide](https://bibr.org/guides/library/).

**R.** Read the JSON with jsonlite, the Parquet tables with arrow, or hand the JSON to
Metacheck: [R and Metacheck](https://bibr.org/guides/r/).

**Agents and services.** With `uv tool install --python 3.13 'bibr[mcp]'`, `bibr mcp`
exposes extraction as [MCP tools](https://bibr.org/guides/mcp/) for agents such as
Claude Code. With `uv tool install --python 3.13 'bibr[serve]'`, `bibr serve` runs an
[HTTP API](https://bibr.org/guides/deployment/).

**Web demo.** `uv tool install --python 3.13 'bibr[demo]'`, then `bibr demo` opens the
web demo on your machine ([Web demo](https://bibr.org/guides/demo/)).

![The bibr web demo showing an extracted paper](https://raw.githubusercontent.com/scienceverse/bibr/main/docs/assets/demo.png)

## Optional OCR and LLM checks

Standard bibr reads a PDF's text layer and extracts metadata with local models.
Add OCR for scans and complex tables, an LLM to check uncertain fields, or
both for **bibr XL**. With the default settings, these commands select each combination.

| Command | PDF reader | Metadata extraction |
| --- | --- | --- |
| `bibr chew paper.pdf` | Text layer | Local models |
| `bibr chew scan.pdf --ocr` | Configured OCR or a local model | Local models |
| `bibr chew paper.pdf --llm` | Text layer | With LLM checks |
| `bibr chew scan.pdf --xl` | Same as `--ocr --llm` | With LLM checks |

You can name a backend, for example `--llm local` or `--ocr local`.
A saved `OCR_BACKEND` also applies to LLM runs. Use `--no-ocr` to force the
text layer. The older `--no-llm` requests structure only (skipping authors and references
for PDF and DOCX inputs, while keeping preparsed metadata from JATS XML, HTML,
and ePub, and tagged structured references from JATS XML; OCR remains
configured separately). Run
`bibr setup` and answer **No** to keeping standard mode
to configure one of the XL options.

- bibr's fine-tuned local model, on an NVIDIA GPU with 5 GB of memory or more, or on
  Apple Silicon;
- an OCR/LLM server you run yourself; or
- Claude Haiku 5.5 in the cloud, with your Anthropic API key. This sends page images and
  extracted text to Anthropic, and setup asks for your consent first.

Setup writes a `.env` file (with `PIPELINE_MODE=xl`), installs the provider SDK it
configures (the Anthropic and Google SDKs are the `anthropic` and `google` extras), and
can run a one-page test. The [model guide](https://bibr.org/guides/extraction-models/)
compares the options.

With the defaults, the content of your papers stays on your machine, even if an
API key such as `GOOGLE_API_KEY` is in your environment. For a PDF with selectable
text, preview a local run with `bibr chew paper.pdf --standard --no-ocr --no-crossref --dry-run`.
`--no-ocr` and `--no-crossref` disable OCR and enrichment, and `--dry-run` previews
the run without processing. `--standard` alone still
allows explicit OCR options and Crossref lookups enabled by `CROSSREF_ENRICH=true`.
[What leaves your machine](https://bibr.org/guides/privacy/) covers cloud OCR,
LLMs, enrichment and the two hosted options.

## Documentation

- [Quickstart](https://bibr.org/getting-started/quickstart/) and
  [Troubleshooting](https://bibr.org/getting-started/troubleshooting/).
- [Configuration](https://bibr.org/guides/configuration/): settings, OCR backends,
  LLMs, presets.
- [CLI](https://bibr.org/reference/cli/), [settings](https://bibr.org/reference/settings/)
  and [JSON schema](https://bibr.org/reference/schema/) references.
- [Known limitations](https://bibr.org/limitations/),
  [evaluating extraction quality](https://bibr.org/contributing/evaluation/) on your own
  papers, and [how bibr uses LLMs](https://bibr.org/llm-use/).

## Citation

If you use bibr in research, please cite the software and report the version you
used. Use GitHub's **Cite this repository** button or the
[citation metadata](https://github.com/scienceverse/bibr/blob/main/CITATION.cff)
to generate a citation. When a Zenodo archive is available for your release,
cite its version-specific DOI so readers can identify the exact software used.
Otherwise, cite the repository URL together with the version or commit.

## Contributing

Bug reports, test papers, and contributions are welcome. See
[CONTRIBUTING.md](https://github.com/scienceverse/bibr/blob/main/CONTRIBUTING.md)
for development setup, tests, and pull requests, and the
[project history](https://bibr.org/about/history/) for how the public repository began.

---

## Acknowledgments

Special thanks to **[Daniël Lakens (@Lakens)](https://github.com/Lakens)** and **[Lisa DeBruine (@debruine)](https://github.com/debruine)**, for putting faith and patience in the project, and being generous with their time and insight
 to help make bibr 🦫 better for everyone.

Also thanks to the whole [Metacheck](https://www.scienceverse.org/metacheck/) team, and **TU Eindhoven**.

We are grateful to the open-source projects that bibr builds on:

- [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (PaddlePaddle) — default OCR recognizer
- [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) (Z.ai / Tsinghua University) — explicit compatibility backend and fallback
- [Qwen3.5](https://huggingface.co/Qwen) (Alibaba Qwen) — base of bibr's fine-tuned extraction models
- [GROBID](https://github.com/kermitt2/grobid) — a major source of inspiration for structured scientific document parsing
- [FastAPI](https://fastapi.tiangolo.com) and [Uvicorn](https://www.uvicorn.org) — the `bibr serve` HTTP API
- [PP-DocLayoutV4](https://github.com/PaddlePaddle/PaddleOCR) (PaddlePaddle) — document layout analysis
- [AE3-TL](https://huggingface.co/APEXE3HQ/ae3-tl) (APEX:E3) — rows and columns of tables in standard mode
- [wtpsplit](https://github.com/segment-any-text/wtpsplit) — sentence segmentation
- [Crossref](https://www.crossref.org/) — reference metadata enrichment

---

## License

[AGPL-3.0-or-later](https://github.com/scienceverse/bibr/blob/main/LICENSE.md).
You can use bibr for any purpose, also on a server for other people. If you change bibr and
pass your version on, or let others use it over a network, offer them its source code.
The export schema documents in [`docs/schema/`](https://github.com/scienceverse/bibr/tree/main/docs/schema) are dedicated to
the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/),
so other tools can adopt the format freely.

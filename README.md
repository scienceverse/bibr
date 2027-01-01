# [![bibr, the bibliography rodent: bibr chew paper.pdf, bibr.org](https://raw.githubusercontent.com/scienceverse/bibr/main/docs/assets/readme-banner.png)](https://bibr.org)

<!-- badges: start -->
[![PyPI version](https://img.shields.io/pypi/v/bibr.svg)](https://pypi.org/project/bibr/)
[![Docs](https://img.shields.io/badge/docs-bibr.org-blue)](https://bibr.org)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
![Made in Europe](https://img.shields.io/badge/Made_in_Europe-003399?logo=european-union&logoColor=FFCC00)
[![codecov](https://codecov.io/gh/scienceverse/bibr/graph/badge.svg?token=Mt0vQyE4qX)](https://codecov.io/gh/scienceverse/bibr)
<!-- badges: end -->

bibr (**bib**liography **r**odent) turns scientific papers into structured data: the text by
section and sentence, authors, references, tables, figures and statistics.

- 98% of new papers pass our check of title, DOI, authors and reference list. With GROBID,
  54% do.
- It finds 97% of the p-values in tables. GROBID finds 65%.
- It reads up to 21,000 papers an hour on one RTX 5090. A desktop without a graphics card
  reads 300 in 20 minutes.
- It runs on your own computer. You need no API key and no account, and your papers stay
  with you.
- You can check what it says. A statistic leads back to its sentence, and a citation to its
  reference.
- It reads PDF, Word, JATS XML, HTML and ePub, and scans if you turn on OCR.
- It is free and open source, and works from the command line, Python and R.

[How we measured this](#how-good-is-it) is below.

## Try it

In the browser: [Hugging Face](https://huggingface.co/spaces/thesanogoeffect/bibr) for one
paper, or [Google Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
for a folder. Both run on someone else's server, so keep confidential papers out.

On your own computer, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run:

```bash
uv tool install --python 3.13 bibr
bibr chew --sample -o sample.json   # a short paper that comes with bibr
bibr inspect sample.json            # what it found
```

Then try one of yours with `bibr chew paper.pdf -o paper.json`. The first run downloads about
2 GB of models. Allow 6 GB of disk and 8 GB of memory. If your shell cannot find `bibr`, run
`uv tool update-shell` and open a new terminal.

## What you get

One JSON file per paper, made of tables that point to each other. Here the statistic
`d = 0.82` belongs to sentence 4, in the abstract on page 1:

```json
{
  "schema_version": "13.0",
  "metadata": {"title": "The Coefficient of Rodential Efficiency: A Synthetic Benchmark",
               "paper_type": "empirical"},
  "author": [{"author_id": 1, "given": "Ada", "family": "Vole"}],
  "text": [{"text_id": 4, "section_id": 2, "page_number": 1,
            "text": "Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of d = 0.82."}],
  "stat": [{"stat_id": 1, "text_id": 4, "start": 134, "end": 142,
            "verbatim": "d = 0.82", "lhs": "d", "comp": "=", "rhs": "0.82"}],
  "bib": [{"bib_id": 1, "title": "Synthetic coefficients for pipeline testing", "year": 2023,
           "doi": "10.9999/jfm.2023.0145"}],
  "extraction": {"settings": {"mode": "standard"}}
}
```

The [output guide](https://bibr.org/getting-started/output/) explains every table.

## What it is for

**Giving papers to a language model.** Most people upload the PDF and hope for the best. Run
bibr first, and the model gets the sections, tables and references as data. You can then look up
the sentence behind an answer. `bibr mcp` lets agents such as Claude Code
[do this themselves](https://bibr.org/guides/mcp/).

**Checking papers.** bibr was built for [Metacheck](https://github.com/scienceverse/metacheck),
which looks for statistical errors, missing data statements and other problems.

**Studying many papers at once.** One command reads a folder, and you can stop and resume it.

```bash
bibr batch papers/ --out corpus/       # a folder of papers, as Parquet tables
bibr chew papers/ -o results/          # or one JSON file per paper
bibr statistics results/ -o stats.csv  # all statistics with their sentences
bibr references results/ -o refs.bib   # all references, for Zotero or LaTeX
bibr chew scan.pdf --ocr               # a scanned paper
```

In Python:

```python
import bibr

result = bibr.chew("paper.pdf")
references = result.references.df  # a pandas DataFrame
```

There are guides for [Python](https://bibr.org/guides/library/),
[R](https://bibr.org/guides/r/), [large batches](https://bibr.org/guides/batch/),
[scans](https://bibr.org/guides/scans/) (one more install) and
[running it as a server](https://bibr.org/guides/deployment/).

By default bibr uses small local models and no language model. `--llm` adds one that checks
uncertain fields, and `--xl` adds both that and OCR. They can run on your own graphics card or in
the cloud, and `bibr setup` [helps you choose](https://bibr.org/guides/extraction-models/).
[What leaves your machine](https://bibr.org/guides/privacy/) says what each option sends, and where.

## How good is it?

We took 300 open-access papers from November and December 2026 that bibr was not tuned on, and
compared the results with the publishers' own XML. We scored them once, on 24 December 2026.

| Of 300 new papers | bibr 0.10.0 | GROBID 0.9.1 |
| --- | ---: | ---: |
| Papers that pass our check | 98% | 54% |
| Papers with no mistake in title, DOI, authors and reference list | 88% | 23% |
| In-text citations found | 96% | 85% |
| Numbers in tables found | 98% | 61% |
| p-values in tables found | 97% | 65% |

A paper passes if the title and DOI are right, and the lists of authors and references nearly so.
GROBID fails most Frontiers papers because it lists their editors as authors. Without those, it
passes 64%.

**bibr is in alpha, and it still makes mistakes.** It is good enough to search, sort and screen
papers. Look up a single value in the paper before you rely on it, above all a number from a table,
an affiliation, or a claim that a reference is never cited. Nearly all papers we tested are recent
and in English. [Known limitations](https://bibr.org/limitations/) has every score and every
weak spot we know.

**Speed.** With bibr 0.9.5 and an RTX 5090, seven short runs of 60 to 300 papers reached 8,400 to
21,000 papers an hour, not counting the time to load the models. Without a graphics card, a Ryzen 7
9800X3D read the 300 papers in 20 minutes with 0.10.0. A single paper takes about half a minute on a
laptop. GROBID is faster on a processor.

We make bibr and ran these tests ourselves. An earlier test, with its papers, answer key and scores,
is [public](https://github.com/scienceverse/bibr-jats-eval), so you can check our work.

## Help wanted

So far bibr is mostly the work of one person, and it needs more people. You don't have to write code.

- Run it on papers from your field and
  [report what it gets wrong](https://github.com/scienceverse/bibr/issues/new?template=wrong-extraction.yml).
  One bad paper with a clear description is a real contribution.
- Try it on papers that are older, or not in English. We know least about those.
- Use it in your own project and tell us what is missing.
- Pick an [open issue](https://github.com/scienceverse/bibr/issues).
  [CONTRIBUTING.md](https://github.com/scienceverse/bibr/blob/main/CONTRIBUTING.md) explains the setup.

If you want to work on something larger together,
[open an issue](https://github.com/scienceverse/bibr/issues/new/choose) and say so.

## Citing bibr

Use GitHub's **Cite this repository** button or
[CITATION.cff](https://github.com/scienceverse/bibr/blob/main/CITATION.cff), and give the version
you used. `bibr inspect` shows which version read a paper.

## Thanks

Special thanks to **[Daniël Lakens](https://github.com/Lakens)** and
**[Lisa DeBruine](https://github.com/debruine)**, for putting faith and patience in the project, and
being generous with their time and insight to help make bibr 🦫 better for everyone. Also thanks to
the whole [Metacheck](https://www.scienceverse.org/metacheck/) team, and **TU Eindhoven**.

bibr builds on [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) and
[PP-DocLayoutV4](https://github.com/PaddlePaddle/PaddleOCR) (PaddlePaddle),
[GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) (Z.ai and Tsinghua University),
[Qwen3.5](https://huggingface.co/Qwen) (Alibaba),
[AE3-TL](https://huggingface.co/APEXE3HQ/ae3-tl) (APEX:E3),
[wtpsplit](https://github.com/segment-any-text/wtpsplit),
[FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org) and
[Crossref](https://www.crossref.org/). [GROBID](https://github.com/kermitt2/grobid) showed how this
is done, and is a major source of inspiration.

## License

[AGPL-3.0-or-later](https://github.com/scienceverse/bibr/blob/main/LICENSE.md). You can use bibr for
any purpose, also on a server for other people. If you change bibr and pass your version on, or let
others use it over a network, offer them its source code. What bibr writes about your papers is
yours. The [export format](https://github.com/scienceverse/bibr/tree/main/docs/schema) is in the
public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)), so other tools can
use it too.

---
title: bibr
description: Extract text, authors, citations, tables and statistics from research papers using bibr. Try the sample on Hugging Face, open a Colab notebook or install locally.
hide:
  - navigation
  - toc
---

<div class="bibr-home" markdown>

# Extracting data from research papers

**bibr** (bibliography rodent) extracts text, authors, references, tables and
statistics from PDF, Word DOCX, JATS XML, HTML and ePub files. In the JSON output, you
can trace a statistic back to its sentence or follow a citation to the bibliography.

<div class="bibr-options" id="use-it-your-way" markdown>

[Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr)
:   Try the sample or upload a non-confidential paper. PDFs need selectable text.

[Google Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
:   Run the notebook on individual files or a Google Drive folder.

[Local installation](getting-started/install.md)
:   Work with private papers on your computer. No API key needed by default.

</div>

## Sample output

Compare an excerpt from the synthetic [sample paper](https://github.com/scienceverse/bibr/blob/main/bibr/data/sample_paper.pdf)
with the corresponding fields in the JSON.

=== "Statistic"

    > Using simulated burrowing-agent trajectories across four experimental groups, CRE
    > separates the groups with a reported effect size of <mark>d = 0.82</mark>.

    ```json title="stat[0]" hl_lines="3"
    {
      "text_id": 4,
      "verbatim": "d = 0.82",
      "lhs": "d",
      "rhs": "0.82"
    }
    ```

=== "Reference"

    > [1] Vole, A., & Capybarov, B. (2023). Synthetic coefficients for pipeline testing.
    > Journal of Fabricated Metrics, 12(3), 145-158. https://doi.org/<mark>10.9999/jfm.2023.0145</mark>

    ```json title="bib[0]" hl_lines="4"
    {
      "text_id": 23,
      "year": 2023,
      "doi": "10.9999/jfm.2023.0145"
    }
    ```

=== "Table"

    | Group | N | Mean CRE | SD |
    |---|---|---|---|
    | A | 12 | <mark>0.91</mark> | 0.14 |
    | B | 12 | 0.77 | 0.18 |
    | C | 12 | 0.69 | 0.21 |
    | Control | 12 | 0.42 | 0.16 |

    ```json title="table[0].contents[1]"
    ["A", "12", "0.91", "0.14"]
    ```

Read the [full sample output](getting-started/output.md) or the
[JSON schema v{{ schema_version }}](reference/schema.md).

## Run the sample locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these
commands in a terminal. The first run downloads about 2 GB of models. Allow about
6 GB of free disk, because on a CPU bibr also writes optimised copies of the model
graphs.

```bash
uv tool install --python 3.13 bibr
bibr chew --sample -o sample.json
bibr inspect sample.json
```

The [quickstart](getting-started/quickstart.md) shows how to check the results
and export references. For [scanned PDFs](guides/scans.md),
add an OCR model. Check [what leaves your machine](guides/privacy.md)
before using external services.

After the downloads, a full-length article takes about half a minute on a laptop's
processor. [Batch runs](guides/batch.md) read many at once and can use a graphics card.

**bibr is in alpha.** Check important fields against the paper. Evaluation is
strongest for English-language social science papers. See
[known limitations](limitations.md) and [evaluation methods](contributing/evaluation.md).

bibr is free software under the
[AGPL-3.0-or-later](https://github.com/scienceverse/bibr/blob/main/LICENSE.md). You can use it
for any purpose, also on a server for other people. If you change bibr and pass your version
on, or let others use it over a network, offer them its source code. What bibr writes about
your papers is yours, and the format of its files is in the public domain (CC0), so other
tools can read them freely.

There are guides for [Python](guides/library.md), [R and Metacheck](guides/r.md),
[batch runs](guides/batch.md), the [web demo](guides/demo.md) and the
[MCP server](guides/mcp.md), and a reference for the [CLI](reference/cli.md) and
[REST API](reference/rest-api.md).

</div>

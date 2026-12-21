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

<div class="bibr-example">
<fieldset>
<legend>Choose an example from the sample paper</legend>
<input type="radio" name="example" id="example-stat" checked>
<label for="example-stat">Statistic</label>
<section aria-label="Statistic from the abstract">
<div class="bibr-paper">
<div>Abstract, page 1 · text_id 3</div>
<p>Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of <mark>d = 0.82</mark>.</p>
</div>
<div class="bibr-record">
<div>stat[0]</div>
<pre>{
  "text_id": 3,
  "verbatim": <strong>"d = 0.82"</strong>,
  "lhs": "d",
  "rhs": "0.82"
}</pre>
</div>
</section>
<input type="radio" name="example" id="example-ref">
<label for="example-ref">Reference</label>
<section aria-label="Parsed reference">
<div class="bibr-paper">
<div>References, page 2 · text_id 22</div>
<p>[1] Vole, A., &amp; Capybarov, B. (2023). Synthetic coefficients for pipeline testing. Journal of Fabricated Metrics, 12(3), 145-158. https://doi.org/<mark>10.9999/jfm.2023.0145</mark></p>
</div>
<div class="bibr-record">
<div>bib[0]</div>
<pre>{
  "text_id": 22,
  "year": 2023,
  "doi": <strong>"10.9999/jfm.2023.0145"</strong>
}</pre>
</div>
</section>
<input type="radio" name="example" id="example-table">
<label for="example-table">Table</label>
<section aria-label="Extracted table cells">
<div class="bibr-paper">
<div>Table 1, page 1 · text_id 32</div>
<p>Table 1. Simulated sample characteristics by group.</p>
<table aria-label="Simulated sample characteristics by group">
<thead><tr><th>Group</th><th>N</th><th>Mean CRE</th><th>SD</th></tr></thead>
<tbody>
<tr><td>A</td><td>12</td><td><mark>0.91</mark></td><td>0.14</td></tr>
<tr><td>B</td><td>12</td><td>0.77</td><td>0.18</td></tr>
<tr><td>C</td><td>12</td><td>0.69</td><td>0.21</td></tr>
<tr><td>Control</td><td>12</td><td>0.42</td><td>0.16</td></tr>
</tbody>
</table>
</div>
<div class="bibr-record">
<div>table[0].contents[1]</div>
<pre>["A", "12", <strong>"0.91"</strong>, "0.14"]</pre>
</div>
</section>
</fieldset>
</div>

[Explore the sample output](getting-started/output.md) · [JSON schema v{{ schema_version }}](reference/schema.md)

## Run the sample locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these
commands in a terminal. The first run downloads about 2.5 GB of models.

```bash
uv tool install --python 3.13 bibr
bibr chew --sample -o sample.json
bibr inspect sample.json
```

The [quickstart](getting-started/quickstart.md) shows how to check the results
and export references. For [scanned PDFs](guides/configuration.md#ocr-backends),
choose an OCR backend. Check [what leaves your machine](guides/privacy.md)
before using external services.

**bibr is in alpha.** Check important fields against the paper. Evaluation is
strongest for English-language social science papers. See
[known limitations](limitations.md) and [evaluation methods](contributing/evaluation.md).

[Python](guides/library.md) · [R and Metacheck](guides/r.md) · [Batch processing](guides/batch.md) ·
[Web demo](guides/demo.md) · [CLI](reference/cli.md) · [REST API](reference/rest-api.md) · [MCP](guides/mcp.md)

</div>

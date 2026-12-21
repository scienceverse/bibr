---
title: bibr
description: Turn research papers into structured data. Try bibr online or run it locally to extract authors, references, tables and statistics from PDF, DOCX, JATS XML, HTML and ePub.
hide:
  - navigation
  - toc
---

<div class="bibr-home" markdown>
<div class="bibr-hero" markdown>
<div markdown>

<p class="bibr-eyebrow">Open-source paper extraction</p>

# Turn research papers into <span>structured data.</span>

Extract authors, text, tables, statistics and references from PDF, Word DOCX, JATS XML,
HTML and ePub. Trace a result to the sentence it came from.

<div class="bibr-actions" markdown>
[Try on Hugging Face](https://huggingface.co/spaces/thesanogoeffect/bibr){ .md-button .md-button--primary }
[Open in Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb){ .md-button }
</div>

Working with a private paper? [Install locally](getting-started/install.md)
{ .bibr-private }

</div>
<div class="bibr-example" markdown>
<fieldset>
<legend>Explore the synthetic sample paper</legend>
<input type="radio" name="example" id="example-stat" checked>
<label for="example-stat">Statistic</label>
<section aria-label="Statistic from the abstract">
<div class="bibr-paper">
<div><span>sample_paper.pdf</span><span>Abstract · p. 1 · ID 3</span></div>
<p>Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of <mark>d = 0.82</mark>.</p>
</div>
<div class="bibr-record">
<div><span>stat[0]</span><span>JSON excerpt</span></div>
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
<div><span>sample_paper.pdf</span><span>References · p. 2 · ID 22</span></div>
<p>[1] Vole, A., &amp; Capybarov, B. (2023). Synthetic coefficients for pipeline testing. Journal of Fabricated Metrics, 12(3), 145-158. https://doi.org/<mark>10.9999/jfm.2023.0145</mark></p>
</div>
<div class="bibr-record">
<div><span>bib[0]</span><span>JSON excerpt</span></div>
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
<div><span>sample_paper.pdf</span><span>Table 1 · p. 1 · ID 32</span></div>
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
<div><span>table[0].contents[1]</span><span>JSON excerpt</span></div>
<pre>["A", "12", <strong>"0.91"</strong>, "0.14"]</pre>
</div>
</section>
</fieldset>
<p markdown="span">[Explore the sample output →](getting-started/output.md)</p>
</div>
</div>

## Where will you run bibr? { #use-it-your-way }

<div class="bibr-routes" markdown>
<div markdown>

### One public paper

Start with the sample or upload a non-confidential paper to the Space. PDFs need
selectable text. The limits are 10 MB and 50 PDF pages.

[Try the Space ↗](https://huggingface.co/spaces/thesanogoeffect/bibr)

</div>
<div markdown>

### A folder of papers

Process files from Drive on Google's infrastructure. Export Parquet and BibTeX.
For scans, choose an OCR backend in the first cell.

[Open the notebook ↗](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)

</div>
<div markdown>

### On your computer

Run bibr in your terminal, Python or a local browser. Default extraction needs no
API key. Check [what leaves your machine](guides/privacy.md) before enabling extra services.

[Run the local sample →](getting-started/quickstart.md)

</div>
</div>

<div class="bibr-start" markdown>
<div markdown>

## Try a local extraction

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these
commands. The first run downloads the models. The sample is a synthetic two-page paper.

</div>
<div markdown>

```bash
uv tool install --python 3.13 bibr
bibr chew --sample -o sample.json
bibr inspect sample.json
```

</div>
</div>

**bibr is in alpha.** Check important fields against the original paper.
The strongest evidence is for English-language social science papers.
[Known limitations](limitations.md) · [Evaluation methods](contributing/evaluation.md)

[Python](guides/library.md) · [R and Metacheck](guides/r.md) · [Batch processing](guides/batch.md) ·
[Scanned PDFs](guides/configuration.md#ocr-backends) · [Web demo](guides/demo.md) ·
[CLI](reference/cli.md) · [JSON schema v{{ schema_version }}](reference/schema.md) ·
[REST API](reference/rest-api.md) · [MCP](guides/mcp.md)

</div>

# LLM use

> [!NOTE]
> **Work in progress:** This section needs further work and will be revised.

bibr selectively uses different approaches to deal with the diverse formatting
of scientific papers and support richer extraction. We want to make accurate
extraction practical with small, open-source models, while giving researchers
control over how their papers are processed.

## Development

bibr 🦫 was developed together with AI agentic tools and workflows. Still,
it took me months to iteratively develop and manually validate as much of
the pipeline as possible. Without these tools, building something of this
scope on my own would probably have taken years. GROBID's long-standing work
set the bar bibr measures itself against.

## Extraction

bibr combines native parsing, rules, specialized ML models, and selected LLM
calls. LLMs help with tasks such as front-page metadata, where publishers
arrange titles, authors, and affiliations differently.

On bibr's development papers, large models barely differ, while smaller ones
lose accuracy: off the shelf, 4–8B models pass 6 to 11 points fewer papers than
Qwen3.8-27B. Fine-tuning on bibr's own tasks closes about half of that gap, so
bibr's local defaults are fine-tuned Qwen3.5 models: in our development-set
benchmark of the earlier fine-tuned revisions (`6ab47a4e` / `81d0442d`), the 4B
model was 2.8 points behind the 27B and the 2B model 6.3 points behind. The
hosted recommendation, Claude Haiku 5.5, is within a point of the 27B. Current
pinned revisions are listed alongside those development-set numbers and their
limits in [choosing an extraction model](docs/guides/extraction-models.md).

- By default, bibr runs in standard mode and makes no LLM call: its own local
  models read the paper. Pass `--xl` (or set `PIPELINE_MODE=xl` via
  `bibr setup`) to add OCR and an LLM; `--standard` returns metadata extraction
  to local models with no LLM call even when XL mode is configured. For a
  strictly local text-layer run without external OCR services or Crossref/ROR
  lookups, pass `--standard --no-ocr --no-crossref` (see
  [what leaves your machine](docs/guides/privacy.md)).
- OCR and extraction models can run locally or through cloud providers.
- `--no-llm` is a structure-only run, with reduced output (no authors or
  references for PDF and DOCX). PDF OCR is configured separately and may still
  use vision-language models or remote services.

See [configuration](docs/guides/configuration.md) for options,
[evaluation guidance](docs/contributing/evaluation.md) for checking your own outputs, and
[known limitations](LIMITATIONS.md) for accuracy and language/domain coverage.

---
title: bibr
emoji: 🦫
colorFrom: purple
colorTo: amber
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: agpl-3.0
pinned: false
short_description: Extract structured JSON, tables, stats, and references from scientific papers
models:
  - scienceverse/bibr-layout-onnx
  - scienceverse/bibr-paper-classifier
  - scienceverse/bibr-section-classifier-v6-mmbert-base
  - scienceverse/bibr-front-tagger
  - scienceverse/bibr-front-role-v2
  - scienceverse/bibr-parser-v8-mmbert-small
  - scienceverse/bibr-statement-tagger-v2
  - scienceverse/bibr-ref-line-tagger-v2
  - scienceverse/bibr-ref-text-segmenter-v2
---

# bibr 🦫

**bib**liography **r**odent turns scientific papers (PDF, Word `.docx`, JATS XML, HTML, and ePub)
into structured JSON, BibTeX/RIS references, and relational Parquet tables.

> **Public demo — do not upload confidential papers.**
> This Space is hosted independently on Hugging Face public cloud infrastructure (not
> operated by Scienceverse or any affiliated institution). Never submit unpublished
> manuscripts, peer-review files, or sensitive data here. Uploads and downloads are
> deleted automatically after 5 minutes, and server logs redact filenames.

## What this Space runs

- **Standard mode** (local ONNX models only, no LLM and no API key).
- Runs on **free CPU basic** by default and automatically accelerates with **ZeroGPU**
  (`@spaces.GPU`) when switched to ZeroGPU hardware in Space settings.
- Reads born-digital PDFs (from their text layer), plus Word, JATS XML, HTML, and ePub files.
- Limits uploads to **10 MB** and **50 PDF pages** to keep the shared demo responsive.

## Need scanned PDFs, private offline runs, or batch processing?

- **Scanned PDFs or bibr XL (OCR + LLM):** try [try.bibr.org](https://try.bibr.org).
- **Batch a Google Drive folder on a free GPU:** open the
  [official Google Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).
- **Private / offline on your own machine:**
  ```bash
  uv tool install --python 3.13 bibr
  bibr chew paper.pdf -o paper.json
  ```
- **Documentation & source:** [bibr.org](https://bibr.org) ·
  [github.com/scienceverse/bibr](https://github.com/scienceverse/bibr) (AGPL-3.0-or-later).

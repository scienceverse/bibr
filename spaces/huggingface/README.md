---
title: bibr
emoji: 🦫
colorFrom: purple
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: agpl-3.0
pinned: false
short_description: Extract JSON, tables, stats, and references from papers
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
# The files bibr's Standard mode loads, at the commits bibr pins, downloaded into
# the image when it is built: a restart of the Space then downloads nothing.
# Print this list for the installed bibr with
# `python prefetch_models.py --print-preload`.
preload_from_hub:
  - scienceverse/bibr-section-classifier-v6-mmbert-base onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json d6db9e633be995d15de75aad72d35c078ee8fd6a
  - scienceverse/bibr-paper-classifier onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json a1d0b7f239953f9ad8dc1971b750e56c00b6267f
  - scienceverse/bibr-parser-v8-mmbert-small onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 5723be8a47f07dee397afac7d26107310a324234
  - scienceverse/bibr-ref-text-segmenter-v2 onnx/model.onnx,onnx/segmenter.json,onnx/tokenizer.json 529dd7e40f7a2809da54daea513f8288d6cc929c
  - scienceverse/bibr-front-tagger onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 3af857ad9ba4821f5e7033389a7b565d2a1d9107
  - scienceverse/bibr-statement-tagger-v2 onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 2c6cf05ab6f120a3accdec7db77df041eae66173
  - scienceverse/bibr-layout-onnx onnx/bibr_onnx.json,onnx/model.onnx 4b2f0ed6ff146a92f59bace402c0666e636d80aa
  - strangelab/pix2text-mfr-1.5-onnx-cache LICENSE,README.md,benchmark-followups.json,benchmark.json,config.json,decoder_model_merged.onnx,encoder_model.onnx,generation_config.json,preprocessor_config.json,special_tokens_map.json,tokenizer.json,tokenizer_config.json 876b9db2c04562782a112fa036f8e2abec20e431
  - Xenova/table-transformer-structure-recognition-v1.1-all onnx/model.onnx 76c3afa174a0f36bafa9438934f57dcdb6e486a5
  - scienceverse/bibr-front-role-v2 front_role.json,front_role.npz 460d701f4b39a12a11b0d17e33da771d4e71588d
  - scienceverse/bibr-ref-line-tagger-v2 gate.json,onnx/tagger.json,onnx/tagger.onnx e22fe891d5fab467d1f5a66e7f4bf5ec0bf53464
  - scienceverse/bibr-geom-segmenter-v1 geom_segmenter.joblib,geom_segmenter.json,geom_segmenter.npz 88a292ffc709e5338dc5faf078fd8337b3ff962d
  - segment-any-text/sat-6l-sm config.json,model_optimized.onnx d85d2b6ddfb19036c4c8e8b3b7ca45da684b0905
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
- The models are in the Space's image and are loaded once, when the Space starts. A paper
  then takes its reading time only: a few seconds for a short one.
- Reads born-digital PDFs (from their text layer), plus Word, JATS XML, HTML, and ePub files.
- Limits uploads to **10 MB** and **50 PDF pages** to keep the shared demo responsive.

## Running your own copy

Duplicate the Space, or upload `spaces/huggingface/` from the
[bibr repository](https://github.com/scienceverse/bibr/tree/main/spaces/huggingface).

- **Hardware:** it runs on the free **CPU basic** tier (2 vCPU). Reading time grows with
  the page count and shrinks with the cores, so **CPU upgrade** (8 vCPU) reads a paper
  about three times as fast.
- **ZeroGPU** is off unless you set the Space variable `DEMO_ZEROGPU=true` on ZeroGPU
  hardware. ZeroGPU starts a new worker for each request, which loads every model again
  (about 50 seconds before the first page is read), and each request reserves
  `DEMO_ZEROGPU_DURATION` seconds of the visitor's daily GPU quota. It pays off for long
  papers on a Space whose visitors sign in.
- **Scanned PDFs:** set the Space variable `OCR_BACKEND` to an OCR route bibr can reach
  from the Space, for example `paddle-http` with `OCR_BASE_URL` for an OCR server you run, or a
  cloud vision model with its API key as a Space secret and its extra in
  `requirements.txt`. The page stays in Standard mode. See
  [OCR backends](https://bibr.org/guides/configuration/#ocr-backends).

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

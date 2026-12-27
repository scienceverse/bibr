---
title: bibr
emoji: 🦫
colorFrom: purple
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: agpl-3.0
pinned: false
short_description: Extract JSON, tables, stats, and references from papers
models:
  - scienceverse/bibr-layout-onnx
  - scienceverse/bibr-paper-classifier
  - scienceverse/bibr-section-classifier-v7-mmbert-small
  - scienceverse/bibr-sat-6l-sm-v31
  - scienceverse/bibr-front-tagger
  - scienceverse/bibr-front-role-v2
  - scienceverse/bibr-parser-v8-mmbert-small
  - scienceverse/bibr-statement-tagger-v2
  - scienceverse/bibr-ref-line-tagger-v2
  - scienceverse/bibr-ref-text-segmenter-v2
  - scienceverse/bibr-ae3-tl
# The files bibr's Standard mode loads, at the commits bibr pins, downloaded into
# the image when it is built. Hugging Face takes at most 10 entries: these are
# the 10 largest repositories (all but about 20 MB), and the Space fetches the
# rest when it starts. Print this list for the installed bibr with
# `python prefetch_models.py --print-preload`.
preload_from_hub:
  - scienceverse/bibr-sat-6l-sm-v31 config.json,model_optimized.onnx 4e99a8878d1775a5acd48e503f9ffcc4231935c0
  - scienceverse/bibr-paper-classifier onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 4b137b2203d1f5d7d84fcf3bb2f8b50dbfae3596
  - scienceverse/bibr-section-classifier-v7-mmbert-small onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 2be80ea3cef22e8d8c01421235b4906e20ac0920
  - scienceverse/bibr-parser-v8-mmbert-small onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 5723be8a47f07dee397afac7d26107310a324234
  - scienceverse/bibr-ref-text-segmenter-v2 onnx/model.onnx,onnx/segmenter.json,onnx/tokenizer.json 529dd7e40f7a2809da54daea513f8288d6cc929c
  - scienceverse/bibr-front-tagger onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 3af857ad9ba4821f5e7033389a7b565d2a1d9107
  - scienceverse/bibr-statement-tagger-v2 onnx/bibr_onnx.json,onnx/model.onnx,onnx/tokenizer.json 2c6cf05ab6f120a3accdec7db77df041eae66173
  - scienceverse/bibr-layout-onnx onnx/bibr_onnx.json,onnx/model.onnx 4b2f0ed6ff146a92f59bace402c0666e636d80aa
  - strangelab/pix2text-mfr-1.5-onnx-cache decoder_model_merged.onnx,encoder_model.onnx,tokenizer.json 876b9db2c04562782a112fa036f8e2abec20e431
  - scienceverse/bibr-ae3-tl weights/ae3tl_pages_v3_ep1_fp32_opset17.onnx 14d6d8bbdc89b0d5ccf7eb832b8ccc2fbd323c4f
---

# Explore one paper with bibr

Start with the bundled sample. Inspect the authors, references, tables and statistics,
then download the results as JSON, BibTeX, RIS or Parquet.

**This Space runs on a public server.** Keep confidential, unpublished and peer-review
files on your own computer. This independently hosted demo runs on Hugging Face
infrastructure. It redacts filenames in application logs and periodically cleans up
uploads and downloads once they are at least five minutes old.

## Choose a paper

Upload one PDF with selectable text, Word DOCX, JATS XML, HTML or ePub file.
The limits are **10 MB** and **50 PDF pages**. Standard mode runs on a shared CPU
without an LLM or API key. The first request may take longer while models load.

- For scans, [set up OCR](https://bibr.org/guides/configuration/#ocr-backends)
  or choose an OCR backend in the [Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).
  The notebook also handles Google Drive batches on Google infrastructure.
- In the result of a Word file, check the authors and affiliations. Standard mode
  reads its title page with a model that learned from PDF pages.
- For private files, [install bibr locally](https://bibr.org/getting-started/install/)
  and [review your settings](https://bibr.org/guides/privacy/).
- [Understand the output](https://bibr.org/getting-started/output/) and
  [check the limitations](https://bibr.org/limitations/) before relying on a field.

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

# bibr examples

[Open the quickstart in Google Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)
or [try the Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr).
Both process papers on hosted infrastructure. For confidential files, see
[local installation](https://bibr.org/getting-started/install/) and
[privacy settings](https://bibr.org/guides/privacy/).

- [Google Colab quickstart](colab_quickstart.ipynb) starts with the bundled sample.
  Then upload files to download JSON, Parquet and BibTeX, or run a resumable
  batch over a Drive folder. Colab can use a GPU when available. Choose an OCR
  backend for scans. The public Space reads PDFs with selectable text.
- [Python library](python_library_demo.ipynb): `await bibr.achew_file()` in
  Jupyter on the bundled sample paper, then the metadata, tables and references.
- [Python REST client](python_api_demo.ipynb): call your local `bibr serve` instance.
- [R REST client](r_api_demo.qmd): the same API through `httr2`.
- [R library and JSON](r_library_demo.qmd): call `bibr.chew_file()` through
  reticulate, or read an existing export with the shared R helper.
- [Google Colab large-scale validation](colab_large_scale_validation.ipynb):
  mount Google Drive for persistent caches and run resumable multi-worker GPU
  extraction (`--standard --ocr text-layer`), unlabeled quality triage, and
  paired A/B regression gating (with headless multi-GPU CLI companion
  [scripts/colab_validate.py](../scripts/colab_validate.py)).

## Running the local examples

Run the Python and R examples from this folder in a clone of the bibr
repository. By default, bibr reads each PDF’s text layer with local models
and needs no API key. The R library notebook reads
`../scripts/read_json_response.R` and uses `../.venv` (from `uv sync`) when
it exists.

Set `PAPER_PATH` to an input paper (the Python library notebook falls back to
the bundled sample). REST clients default to localhost; set `BIBR_API_URL` for
another bibr server and `BIBR_API_KEY` to match its `AUTH_API_KEY` if
authentication is enabled. To start with an existing JSON export in the R
library notebook, skip its extraction section and set `BIBR_JSON_PATH`.

The separately deployed Scienceverse platform has its own `/jobs` API and
credentials. Its optional clients live under [examples/platform](../examples/platform/README.md).

# bibr examples

- [Google Colab quickstart](colab_quickstart.ipynb)
  ([Open in Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb)):
  zero-setup official notebook that installs released `bibr` in an isolated `uv`
  environment (reusing Colab's Python and CUDA GPU), keeps a warm local `bibr serve`
  worker for ~1–3 s/paper extraction on T4, supports single or multi-file uploads, and
  runs resumable `bibr batch` over a Google Drive folder with DuckDB Parquet queries.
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

None of them needs `bibr setup`: by default, bibr runs in standard mode
(local models only, no API key) and reads each PDF's own text layer. The
notebooks are written for a clone of the bibr repository: they link to its
`docs/`, and the R library notebook reads `../scripts/read_json_response.R` and
uses `../.venv` (from `uv sync`) when it exists. Run them from this folder.

Set `PAPER_PATH` to an input paper (the Python library notebook falls back to
the bundled sample). REST clients default to localhost; set `BIBR_API_URL` for
another bibr server and `BIBR_API_KEY` to match its `AUTH_API_KEY` if
authentication is enabled. To start with an existing JSON export in the R
library notebook, skip its extraction section and set `BIBR_JSON_PATH`.

The separately deployed Scienceverse platform has its own `/jobs` API and
credentials. Its optional clients live under [examples/platform](../examples/platform/README.md).

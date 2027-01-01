# Python library

Use `chew()` to extract a paper or a batch, and `Chewer` to reuse a pipeline
across calls. `import bibr` stays light: pipeline stages and their ML
dependencies are loaded lazily.

In Jupyter, or anywhere else an event loop is already running, call
`await bibr.achew(...)` instead of `bibr.chew(...)` (see [Async](#async)).

## One file

```python
import bibr

result = bibr.chew("paper.pdf")

result.title            # metadata fields pass through as attributes
result.references        # list of dicts (alias for the schema's "bib" table)
result.save("paper.json")
```

## JATS, BITS and article bundles

Use the publisher's XML directly when you have it. bibr reads JATS and
NLM articles from `.xml`, `.nxml` or `.jats` files. It also reads one
BITS book part, a single-article `pmc-articleset`, or a live OAI-PMH
`GetRecord` containing one such document. Multi-article sets, multi-part
books, OAI-PMH lists, GROBID TEI and Elsevier ScienceDirect XML are unsupported.

```bash
bibr chew paper.nxml -o paper.json
bibr chew paper.jats --pdf paper.pdf --region-meta -o paired.json
bibr chew article.tar.gz --figure-images -o article.json
```

```python
import bibr

article = bibr.chew_file("paper.nxml")
paired = bibr.chew_file("paper.jats", pdf="paper.pdf", include_region_meta=True)
print(paired.data["source"]["input_format"])  # jats
```

The XML supplies the text, one main abstract when present, section parents,
publisher metadata, tables and references. bibr keeps display formulas in
`equation`. Look up `text_id` and the character range `[start, end)` in
the same export to check a citation or statistic against its sentence.
IDs can change when a paper is reprocessed. A PDF of the same article can
add page numbers, boxes and figure crops. Check `extraction.warnings` for
mismatches and use only the locations bibr supplies. Automatic sibling
pairing applies to [batches](#batch).

For a PMC bundle, supply a `.tar.gz`, `.tgz` or explicitly named `.zip`
containing one JATS or BITS document. A same-stem PDF, or a sole PDF that
the XML does not list as a supplement, is used automatically. An explicit
PDF takes precedence. Directory discovery skips ZIP files and skips
declared sibling supplements. Name a supplement explicitly to read it separately.

The XML reader never downloads a DTD, image or linked supplement. With
`figure_images=True`, a local XML file can include raster images from its
directory. Serve and MCP requests only use images inside the uploaded or
requested file. Standalone XML is limited to 32 MiB. Bundles are limited to
1,000 entries and 128 MiB compressed and expanded, with further limits on
compression ratio, PDFs and images. Nested archives, unsafe paths and
archive links are refused. For fully offline operation, see
[Work without internet](offline.md).

## Standard mode and bibr XL

By default, `chew()` runs in **standard mode**: local models only, no LLM call
and no API key. A PDF is read from its own text layer, so no OCR model, GPU or
OCR server is needed (the export records this as
`extraction.ocr.backend == "text-layer"`). That works for born-digital PDFs
(and eligible searchable scans carrying a usable embedded OCR layer; see
`OCR_TEXT_LAYER_READ_OCR_LAYER`). An image-only scanned PDF has no usable text
layer and fails with the error code `scan_needs_ocr` until you pass
`mode="xl"` or choose an OCR backend with `ocr=` or `ocr_url=` (see
[Errors](#errors)).

Choose the PDF reader and LLM checks independently. Run the example that
matches your setup. OCR and LLM options require the corresponding models
or services. The same options work with `achew()` and `Chewer`.

```python
result = bibr.chew("paper.pdf")                  # local models and PDF text
scan = bibr.chew("scan.pdf", ocr=True)           # --ocr
checked = bibr.chew("paper.pdf", llm="local")   # --llm local
xl = bibr.chew("scan.pdf", ocr=True, llm=True)  # --xl or mode="xl"
```

- `ocr=True` selects `OCR_BACKEND`, or `local` if the setting is
  absent or `text-layer`. An explicit OCR backend, model, profile or server
  also opts into that route. A configured cloud OCR backend can send page
  images to its provider. Use `ocr=False` or `ocr="text-layer"` to force
  the text layer, even with XL.
- `llm=True` selects `LLM_BACKEND` (default `cloud`). A key by itself leaves
  the default run unchanged. `llm=False` keeps local metadata and reference
  extraction. The older `no_llm=True` requests structure only.
- `PIPELINE_MODE=xl` enables both by default. `auto` retains the historical
  choice of XL when an LLM is configured. An explicit LLM request can
  override a saved standard preset and does not by itself start OCR.
  `mode="standard"` refuses conflicting LLM requests. Pass `ocr=False,
  llm=False` to disable both regardless of saved routes. Add `crossref=False`
  to disable [enrichment](privacy.md#crossref-enrichment) as well.

In schema 13, `extraction.settings.mode` is `standard` when you opt into
OCR alone. LLM checks use `xl` even with the text layer. A structure-only
run records `xl` with `extraction.llm` set to null. The reader and model
are recorded separately. Engine details and token counts can be absent,
so check for them before reading their fields.

```python
extraction = result.extraction
reader = extraction.get("ocr") or {}
llm = extraction.get("llm") or {}
usage = extraction.get("usage") or {}
print(reader.get("backend"), llm.get("model"), usage.get("totals"))
```

## What a Result holds

For a single file, `chew()` returns a `Result`. You can access every top-level
key as an attribute, including `result.paper_id` and `result.extraction`.
The fields of `metadata` and `source` also work as attributes, including
`result.title`, `result.doi`, `result.file_name`, `result.sha256` and
`result.input_format`.

Each table is a `Records` object, a list of row dictionaries. Its `repr()`
shows the row count and column names, and Jupyter displays the rows as a
table. Use `.df` to get a pandas DataFrame.

```python
result.references.df         # bibliography as a pandas DataFrame
result.bib_authors.df        # authors of the works in the bibliography
result.authors.df            # authors of the paper itself
result.data                  # the raw export dict backing the Result
result.model.metadata.title  # validated Pydantic model access
```

You can use the schema names directly, such as `result.bib`, `result.funding`
and `result.bib_match`. These aliases also work.

| Schema keys | Result aliases, in the same order |
|---|---|
| `author`, `affiliation`, `section` | `authors`, `affiliations`, `sections` |
| `bib`, `bib_author`, `url` | `references`, `bib_authors`, `urls` |
| `figure`, `table`, `footnote` | `figures`, `tables`, `footnotes` |
| `equation`, `stat` | `equations`, `stats` |
| `supplement`, `subject`, `contributor` | `supplements`, `subjects`, `contributors` |
| `review`, `review_text` | `reviews`, `review_texts` |

All v13 tables are present, including empty ones. Each `result.text` row
has a `kind`. Select `body` for the main text or `abstract`, `reference`,
`caption` and `footnote` for other content. Captions and notes can hold
multiple sentences in one row.

`result.equations` holds display equations from PDF, JATS and DOCX.
Use `paragraph_id` when available to place them among the paragraphs,
keeping each paragraph's sentences in `text_id` order. Inline math stays
in `result.text`. The `latex` field can contain plain text, including Word
equations and flattened MathML.

`result.stats` holds the comparisons that sentences print, such as `t(28) = 2.10`. See
[what is not in it](../getting-started/output.md#what-is-not-in-the-list).
Setting `equations=False` skips this statistical extraction and still
exports display equations. The [output guide](../getting-started/output.md#following-the-links)
shows how to follow a statistic to its sentence and an equation reference
to its expression.

`result.paper_id` defaults to the input file's name without its extension
(`paper.pdf` gives `paper`). Pass `paper_id=` to override it for one file.
Batch calls disambiguate duplicate stems. The [REST API](../reference/rest-api.md#post-papersextract)
uses the first 16 characters of the file's SHA-256. Match a local result
to a served result for the same file using `source.sha256`.

To reopen the JSON saved in [One file](#one-file), wrap the dictionary in
`bibr.Result`.

```python
import json
from pathlib import Path

import bibr

result = bibr.Result(json.loads(Path("paper.json").read_text(encoding="utf-8")))
print(result.paper_id, result.title, len(result.stats), len(result.equations))
```

The reader accepts 13.x exports, including later minor versions with new
fields and enum values. Unknown keys are kept in `result.data` and in the
model's `model_extra`. A different major version raises a validation error.

## Batch

Directories and lists of paths run on a single pipeline. A batch returns
`bibr.BatchResults`, a list with **one outcome per paper**. Each paper
gets a `Result` on success or a `ChewFailure` on failure.

By default (`pair_pdf=True`), a JATS XML file and a PDF with the same
stem in the same directory form one paper. Both must be in the input.
The list keeps the order of the primary files, with each pair in the XML
file's position. For example, when `a.xml` is JATS, this batch has two
outcomes and three input paths.

```python
paths = ["a.xml", "a.pdf", "b.pdf"]
results = bibr.chew_many(paths)
for path, outcome in results.by_input:
    print(path, outcome.ok)

bibr.write_tables(results, "tables/")  # the pair appears once
```

`results.by_input` is a tuple of `(Path, outcome)` pairs in the original
input order, including repeated paths. Both files of a pair point to the
same outcome, even on failure. In that case `ChewFailure.path` names the
XML. A successful outcome can still carry a warning if the PDF could
not be used. Editing the list leaves the original mapping intact.
The mapping belongs to this run and stays out of saved paper exports.

For **one independent outcome per path**, pass `pair_pdf=False`. Use this
option when zipping an input list with the results.

```python
results = bibr.chew_many(paths, pair_pdf=False)
for path, outcome in zip(paths, results, strict=True):
    print(path, outcome.ok)
```

Nothing is printed while a batch runs in Python. To follow a long one, use
[`bibr batch`](batch.md), which shows each paper, or read the files one by one with a
[warm session](#warm-sessions) and print after each.

`bibr.chew("papers/")` discovers {{ supported_extensions }} files in sorted
order, skips subdirectories and uses the same [pairing rules](batch.md#inputs).
A directory with no supported files raises `ValueError`. An empty list returns an empty
batch. Single-file failures [raise an exception](#errors).

```python
good = [r for r in results if r.ok]   # ChewFailure.ok is False

for r in results:
    if isinstance(r, bibr.ChewFailure):
        print(r.path, r.error, r.failed_stage)
```

`ChewFailure.outage` is `True` when an OCR or LLM service was unreachable
or a model or server could not start. Retry the file when the service
recovers. If the pipeline crashes on a chunk of files, bibr retries the
unfinished files one by one. A file that crashes the pipeline on its own
gets `error_code="chunk_error"`.

Files that share a stem (`a/paper.pdf`, `b/paper.pdf`, `paper.xml`) get IDs such
as `<stem>-<sha256[:8]>`. Identical bytes under one stem can also receive
a numeric suffix. This keeps `paper_id` unique for joins and for
`bibr.write_tables()`.

Use `chew_file()` and `chew_many()` for a fixed return type.

```python
result = bibr.chew_file("paper.pdf")          # Result
results = bibr.chew_many(["a.pdf", "b.pdf"])  # BatchResults
```

Their async equivalents are `achew_file()` and `achew_many()`. The same
four methods are available on `Chewer`. File-specific methods reject
directories. Batch-specific methods take an explicit sequence of paths.

## Corpus tables (Parquet)

`bibr.write_tables()` takes one paper or many (a result, an export dictionary, the
path of an export file, a folder of them, or a list of these) and writes a flat
directory of Parquet files. Each
table has a fixed set of columns from the schema. `paper.parquet` holds
one row per paper, and `extraction_*.parquet` files hold processing details.
The report lists failed batch slots and skipped files, such as a receipt
or an export from another schema major, in `report.skipped`.

```python
import bibr
import pandas as pd

report = bibr.write_tables(bibr.chew("papers/"), "tables/")
papers = pd.read_parquet("tables/paper.parquet")
refs = pd.read_parquet("tables/bib.parquet")
papers["year"] = papers["published_date"].str[:4].astype("Int64")
```

`published_date` is text, as exact as the paper prints it: `2023`, `2023-05` or
`2023-05-17`. The last line above takes the year out of it as a number.

Content IDs start at 1 in each paper. To find the sentence containing each
reported statistic across the corpus, join on **both** `paper_id` and
`text_id`. Likewise, join `bib_author` to `bib` on `paper_id` and `bib_id`.

```python
stats = pd.read_parquet("tables/stat.parquet")
text = pd.read_parquet("tables/text.parquet")
reported = stats.merge(
    text[["paper_id", "text_id", "kind", "page_number", "text"]],
    on=["paper_id", "text_id"],
    validate="many_to_one",
)
results = reported[reported["kind"].isin(["body", "abstract"])]
print(results[["paper_id", "verbatim", "page_number", "text"]].head())
```

The rows left out come from captions and notes. There, `* p < .05` explains the
stars of a table and is no result. `bibr statistics results/ -o statistics.csv`
writes the same list, with its place, as a [spreadsheet](../getting-started/output.md#a-spreadsheet-of-the-statistics).

Each paper needs a unique `paper_id`. For files with the same stem, process
them in one batch or give each single-file call its own `paper_id=`.
The CLI equivalent for a folder of JSON exports is
`bibr tables results/ --out tables/`. It skips the core, receipt,
enrichment and quarantine files that `bibr chew -o` writes beside the results.

### Read a batch or convert it to flat tables

`bibr batch papers/ --out batch/` writes numbered parts such as
`batch/tables/bib/part-00001.parquet`. After a rerun, multiple parts may
contain the same paper. Use `bibr.iter_papers_from_tables()` to read the
latest committed version of each paper. It selects all that paper's rows
from the same part. To convert those results to flat files for pandas
or [R](r.md), write them to a separate directory.

```python
import bibr

exports = bibr.iter_papers_from_tables("batch/tables/")
report = bibr.write_tables(exports, "flat/")
print(report.papers, report.skipped)
```

For one paper, use `bibr.Result.from_tables("batch/tables/", paper_id)`
or `bibr.read_paper_from_tables("batch/tables/", paper_id)` for the raw dict.
These readers also accept flat table directories.

To request one JSON file per paper and derived flat tables from the CLI,
use `bibr batch papers/ --format json --out json-batch/`. To reconstruct
JSON from an existing Parquet batch, use
`bibr export-json batch/ -o papers-json/`. See the
[batch output layout](batch.md#output-layout) for details.

## Archival containers (`.bibr`)

Save one `Result` or a multi-paper corpus into a compressed, lossless `.bibr`
archive container with `Result.save()`, `bibr.write_archive()` and
`bibr.ArchiveWriter`.

```python
import bibr

result = bibr.chew("paper.pdf")
result.save("paper.bibr")                        # lossless full profile (zstd-19)
same = bibr.Result.load("paper.bibr")

results = bibr.chew("papers/")
report = bibr.write_archive(results, "corpus.bibr", profile="full")
print(report.papers, f"{report.compression_ratio:.1f}x")

paper = bibr.Result.load("corpus.bibr", paper_id="study")
info = bibr.inspect_archive("corpus.bibr")       # fast index read without decoding papers
for doc in bibr.iter_archive("corpus.bibr"):
    print(doc["paper_id"], doc["metadata"]["title"])
```

Pass `profile="core"` to store the portable Core Paper Schema without internal
extraction receipts, or `compression_level=1..22` (default `19`). `write_archive()`
accepts `Result` objects, raw export dicts, `.json`/`.jsonl.zst`/`.bibr` paths,
Parquet tables directories and `bibr batch` directories.

## Options

`chew()` (and `Chewer`, below) accept keyword options that mirror the `bibr
chew` CLI flags:

| Option | CLI equivalent | Description |
|---|---|---|
| `mode` | `--standard` / `--xl` | `"standard"` uses local metadata extraction (unlike `bibr chew --standard`, which resets a saved `OCR_BACKEND` to text-layer, Python `mode="standard"` keeps an explicitly saved `OCR_BACKEND` unless you also pass `ocr=False`; both CLI and Python honor `CROSSREF_ENRICH=true` unless you pass `--no-crossref` / `crossref=False`). `"xl"` requests OCR and the configured LLM. `"auto"` requests XL when an LLM is configured. Omit to follow `PIPELINE_MODE` |
| `ocr` | `--ocr` / `--no-ocr` | `True` selects configured OCR or `paddle`, `False` reads PDF text. Backend names include `"text-layer"` (the PDF's own text, no OCR model; what a standard run uses when no OCR backend is set), `"paddle"` (picks a local PaddleOCR-VL or GLM-OCR runtime, see [OCR runtime selection](#ocr-runtime-selection-and-diagnostics)), `"paddle-http"`, `"paddle-vllm"`, an explicit `"glm-*"` backend, or a cloud vision backend (`"gemini"`, `"openai"`, `"anthropic"`). An unknown name raises `InvalidOptionError` at once |
| `llm` | `--llm` | `True` selects the configured backend, `False` keeps local metadata extraction. Backend names include `"cloud"`, or a managed local server (`"local"`, `"vllm"`, `"vllm-mlx"`, `"rapid-mlx"`, `"llama-cpp"`, `"llmster"`) |
| `memory` | `--memory` | Memory mode: `"aggressive"`, `"balanced"`, `"keep_all"` (default: selected from hardware) |
| `refs` | `--refs` | Reference parser: `"ner"` (default), `"llm"` (batched LLM), `"llm-chunked"` (region-aligned chunk parsing), `"ref-llm"` (dedicated fine-tuned parser), or `"off"` / `False` to skip references |
| `ref_seg` | `--ref-seg` | Reference segmentation strategy: `"geom"` (default), `"region"`, `"llm"`, `"crf"` |
| `no_llm` | `--no-llm` | Structure only. Skips LLM calls, inline statistics, bibliography linking and Crossref, plus the authors of a PDF or DOCX. References are read only from JATS XML that tags their parts (`<element-citation>`). For a born-digital PDF, add `ocr=False` to read the text layer. Use `mode="standard"` to keep local metadata extraction |
| `device` | `--device` | Force compute device: `"cuda"`, `"mps"`, `"cpu"` |
| `crossref` | `--crossref` / `--no-crossref` | Tri-state: `True` runs Crossref/resolver reference enrichment for this call, `False` skips it, omitted/`None` follows `CROSSREF_ENRICH` (off by default) |
| `equations` | `--no-equations` (inverted) | Control extraction of inline statistics into `stat` |
| `pages` | `--pages` | Page range to process, 1-based (e.g. `"1-5"`) |
| `figure_images` | `--figure-images` | Include figure images in the output, as `data:` URIs |
| `include_diagnostics` | `--diagnostics` | Include candidate details for citations, captions and reference yield |
| `include_regions` | `--regions` | Include the `extraction.regions` debug payload (per-region bbox/font/content) |
| `include_region_meta` | `--region-meta` | Include `extraction.text_regions`: per-sentence layout features (`bbox`, `font_size`, `region_type`, …) keyed by `text_id` (opt-in v4-training metadata, distinct from `extraction.regions`) |
| `ocr_url` | `--ocr-url` | URL for an external OCR server: Paddle (`paddle-http`) unless `ocr` (or, without `ocr`, `OCR_BACKEND`) names a GLM backend, then `glm-http`; an explicit cloud vision `ocr` ignores it |
| `ocr_model` | `--ocr-model` | OCR model path or served model alias |
| `ocr_profile` | `--ocr-profile` | `"paddle"` or `"glm"`; required when a custom model alias does not identify its family |
| `start_page`, `end_page` | `--pages` | Lower-level zero-based, inclusive page indices; use these or `pages`, not both (both raise `TypeError`) |
| `pdf` | `--pdf` | Companion PDF for one JATS XML file |
| `pair_pdf` | `--no-pair-pdf` (inverted) | Pair same-stem JATS XML and PDF inputs in batches (default `True`) |
| `paper_id` | `--paper-id` | Paper ID override (single-file calls only) |
| `batch_size` | `--batch-size` | Files per chunk in batch processing (batch calls only) |
| `consolidate` | `--consolidate` | Merge accepted Crossref matches into `bib` before export: `True` / `"fill"` fills only missing fields, `"replace"` also overwrites disagreeing ones, but only from a match carrying the reference's printed DOI (a match's catch-all `bib_type` `other` fills a missing type but never replaces a printed one); `False` forces it off |
| `settings` | `.env` / environment | A `GlobalSettings` instance copied into the pipeline at construction |

`ocr_backend`, `llm_backend` and `memory_mode` are accepted as other names for
`ocr`, `llm` and `memory`. An option name `chew()` does not know raises
`TypeError` listing the valid ones. A wrong value for `ocr`, `refs`, `ref_seg`,
`mode` or `consolidate` (`refs="x"`, `mode="fastest"`) raises `InvalidOptionError`,
also a `ValueError`. An unknown `llm` raises `InputValidationError`, and wrong
`pages` a `ValueError`. bibr does not check `memory`, `device` and `crossref` before
it starts.

```python
result = bibr.chew("paper.pdf", refs="off", pages="1-5")
```

`refs="off"` is equivalent to `bibr chew paper.pdf --refs off`. It keeps
core metadata, display equations and statistics while skipping reference segmentation, parsing,
bibliographic citation linking, and inline Crossref enrichment.

Backend and processing defaults also come from `.env` or environment
settings such as `LLM_PROVIDER`, `REF_SEG_STRATEGY`, and
`CROSSREF_CONSOLIDATE`. File-specific options such as `paper_id` and `pages`
are call arguments. See the [Settings reference](../reference/settings.md).

Use a settings snapshot to configure independent pipelines without mutating
the global `Settings` object:

```python
from bibr.config import GlobalSettings

settings = GlobalSettings()
settings.crossref.enrich = False
result = bibr.chew_file("paper.pdf", settings=settings)
```

`Chewer` snapshots settings when it is constructed, even though its pipeline
is built on the first call. Later changes to the source settings do not
change an existing session.

Calling `.consolidate()` on a `Result` merges matches already in `bib_match`
without querying Crossref. It returns a new `Result` and leaves the original
untouched.

```python
result = bibr.chew("paper.pdf", crossref=True)
enriched = result.consolidate()          # mode="fill" by default
updated = enriched.consolidate("replace")
```

Only a match with the reference's printed DOI can replace printed values.
If `fill` supplied the DOI, the second call can still fill gaps. The
receipt at `extraction.diagnostics.consolidation` records which fields came
from matches and survives JSON and Parquet round trips. Keep it with the
bibliography. Older receipts that list `doi` count as registry-supplied even
when the earlier version only changed its spelling. A `Result` needs the full
export, with its `extraction` block.

## Reference lists

### Reference-manager files

`result.to_csl_json()`, `result.to_bibtex()` and `result.to_ris()` give the
reference list in the formats reference managers import: CSL-JSON (Zotero,
Mendeley, Pandoc and other citeproc tools), BibTeX and RIS (EndNote, Zotero,
Mendeley). `bibr.write_references()` writes one file from one result or many,
with results, export dicts or export JSON paths as for `write_tables()`; it
takes the format from the file's extension (`.json`, `.bib`, `.ris`) unless
`format=` says otherwise, and cite keys are unique across the file:

```python
items = result.to_csl_json()                       # a list of dicts
bibr.write_references(result, "refs.bib")
bibr.write_references(bibr.chew("papers/"), "refs.ris")
bibr.write_references(results, "refs.txt", format="csl-json", prefer="record")
```

The export itself is never changed. Which values are written:

- **Stored `bib` values (`prefer="printed"`, default).** Reads the export's
  stored `bib` fields without applying `bib_match` overrides. On an
  unconsolidated export, each field is what the reference printed and missing
  fields (a DOI, pages, or journal) stay empty; the registry record only feeds
  the check note. If you already ran `consolidate()` (or `consolidate=True`),
  registry-filled fields stored in `bib` are emitted too — keep an
  unconsolidated export (`consolidate=False`) when strictly printed values are
  required.
- **`prefer="record"` (opt-in).** A matched record's values are taken over
  the printed ones, and the record fills what the reference does not print
  (a missing DOI, journal or page range). Each such entry gets a note naming
  the values that came from the record ("bibr: from the Crossref record, not
  the paper: pages, DOI"). This needs enrichment (`--crossref`); without it
  there is no record and the output is as printed.
- **Only a matching record.** With `prefer="record"`, a record is used only
  when it agrees with the reference: bibr compares the two when writing
  (title, first author, year and DOI after folding case, accents and
  punctuation, plus the volume, issue and pages from verification). A
  reference whose record disagrees with it, or that has no record, is written
  as printed; without enrichment, every value is the printed one.
- **Names.** The printed list is split into names (with `prefer="record"`, a
  matched record's family and given names are used instead). "Smith, J. A., &
  Doe, B.", "Smith JA, Doe B", "J. A. Smith and B. Doe", "John Smith,
  Jane Doe", Chicago's "Smith, John, and Jane Doe" and "Smith, J.; Doe, A." are
  read, with particles ("van der Berg") and suffixes ("Jr.") kept with their
  name. Two full names in a row are always two people. An organization ("World
  Health Organization") is one name: a CSL `literal`, a braced BibTeX name, one
  RIS `AU` line. So is a name in Chinese, Japanese or Korean script, and an entry
  that cannot be read, such as "Roe C2" in "Doe B, Roe C2, Poe D". A list that
  mostly fits none of these styles is written as one such name rather than split
  wrongly. "et al." becomes "and others" in BibTeX and
  is left out of CSL-JSON and RIS. A rule ("——") repeats the previous
  reference's authors.
- **Pages.** An abbreviated last page is written in full ("1267–89" as
  1267–1289); an article number ("e0123456") is the first page only.
- **Notes.** When the title, first author, year or DOI clearly differs from
  the matched record, or two smaller details do, a note names the fields that
  differ. It comes after any note the reference printed. A single small
  difference gets no note; bibr does not independently check for retractions,
  though it can report notices present on a matched record.
  `check_note=False` leaves out both discrepancy check notes and
  `prefer="record"` record-source notes. In CSL-JSON the note is `note`, which
  Zotero keeps in the Extra field.

| `bib_type` | CSL-JSON | BibTeX | RIS |
|---|---|---|---|
| `journal_article` | `article-journal` | `@article` | `JOUR` |
| `book` | `book` | `@book` | `BOOK` |
| `book_chapter` | `chapter` | `@incollection` | `CHAP` |
| `conference_paper` | `paper-conference` | `@inproceedings` | `CPAPER` |
| `report` | `report` | `@techreport` | `RPRT` |
| `thesis` | `thesis` | `@phdthesis` | `THES` |
| `dataset` | `dataset` | `@misc` | `DATA` |
| `software` | `software` | `@misc` | `COMP` |
| `preprint` | `article` | `@misc` | `UNPB` |
| `other` | `document` | `@misc` | `GEN` |

The printed type is used (with `prefer="record"`, a matched record's type
unless that type is the catch-all `other`), and a reference without a type that names a journal with a volume, issue or page is a
journal article. Dates, bare
lowercase DOIs, URLs, editors, edition, series, PMID, arXiv identifiers and
"in press" (CSL `status`, BibTeX `pubstate`) are written too. Cite keys are
the first author's family name and the year (`Smith2020`, then `Smith2020a`,
`Smith2020b`), folded to ASCII; keys that differ only in case count as the same
key, as they do in BibTeX.

The CLI equivalent is `bibr references results/ -o refs.bib` (`--format`,
`--prefer record`, `--no-check-note`; without `-o` it writes to standard
output and needs `--format`). bibr serve answers `GET /papers/jobs/{id}/references?format=` (see the
[REST API](../reference/rest-api.md#get-papersjobsidreferences)), and the MCP
servers have `export_references` and, over stdio, `save_references` (see
[MCP](mcp.md)).

## Warm sessions

Calling `chew()` repeatedly builds and tears down a pipeline (and its
models) every time. For repeated calls over time — notebooks, queue workers
— `Chewer` keeps a pipeline warm across calls instead:

```python
with bibr.Chewer() as chewer:
    r1 = chewer.chew("a.pdf")
    r2 = chewer.chew("b.pdf")   # reuses the pipeline and retained models
```

Choose pipeline options such as `pages` when you create the `Chewer`.
Every call uses them, and `chewer.chew("a.pdf", pages="1-2")` raises
`TypeError`. Pass `paper_id` and `pdf` per file, or `pair_pdf` and
`batch_size` per batch. The session's `chew()` and `achew()` also accept
`progress` per call.

`Chewer` builds the pipeline on the first call and releases it when the
`with` block ends. You can also call `close()` explicitly.

```python
chewer = bibr.Chewer(refs="off")
try:
    r1 = chewer.chew("a.pdf")
    r2 = chewer.chew("b.pdf")
finally:
    chewer.close()
```

Use one mode per instance: sync `.chew()` calls drive a private event loop
that async calls don't share. Inside a running event loop, use the async
form instead:

```python
async with bibr.Chewer() as chewer:
    r1 = await chewer.achew("a.pdf")
```

Run one call at a time on an instance that manages local servers (local OCR,
`llm="local"`): await each `achew()` before starting the next, because bibr may
stop one managed server to free GPU memory for the next stage.

## Async

Inside Jupyter or any other already-running event loop, `chew()` raises —
use the async twin instead:

```python
result = await bibr.achew("paper.pdf")
```

`achew()` mirrors `chew()`'s signature and options exactly, including batch
input (`await bibr.achew(["a.pdf", "b.pdf"])`) and per-call `paper_id` /
`batch_size`.

## Errors

A single-file call raises; in a batch the same failures become `ChewFailure`
slots with the same `error_code`. Every bibr exception is a `bibr.BibrError`,
and the ones you are most likely to catch are importable from `bibr`:

| Exception | Raised when | Also a |
|---|---|---|
| `bibr.InputFileNotFoundError` | the path does not exist (`error_code` `"file_not_found"`), before any model loads | `InputValidationError`, `FileNotFoundError` |
| `bibr.InputValidationError` | the file is refused as input, such as a legacy `.doc` (`error_code` `"invalid_input"`), or `llm=` names an unknown backend | |
| `bibr.ProcessingError` | the file could not be processed; `error_code` says why, `failed_stage` where | |
| `bibr.InvalidOptionError` | the value of `ocr=`, `refs=`, `ref_seg=`, `mode=` or `consolidate=` is not accepted, before any model loads | `ConfigurationError`, `ValueError` |
| `bibr.ConfigurationError` | a setting in `.env` or the environment is invalid, or a local LLM backend cannot start | |
| `bibr.UpstreamServiceError` | an OCR server, LLM or other service the run needs failed | |

`ProcessingError.error_code` values you can act on:

| `error_code` | Meaning |
|---|---|
| `unsupported_format` | Not a file type bibr reads ({{ supported_extensions }}), or content that does not match its extension |
| `corrupted_file` | The file could not be read |
| `encrypted_file` | The PDF is password-protected |
| `scan_needs_ocr` | A scanned PDF (no usable text layer) in a run without an OCR backend: pass `ocr=` or `ocr_url=` |
| `ocr_failed`, `ocr_mostly_failed` | The OCR backend failed, or returned too little text |
| `chunk_error` | The pipeline crashed on this file (batch slots only) |

Other codes name the stage that failed (`layout_failed`, `parse_failed`,
`export_failed`, …). `ProcessingError.outage` (and `ChewFailure.outage`) is
`True` when a service or model the run needs was down: the same file may well
succeed later.

```python
import bibr

try:
    result = bibr.chew("paper.pdf")
except FileNotFoundError as e:
    print("no such file:", e.filename)
except bibr.ProcessingError as e:
    if e.error_code == "scan_needs_ocr":
        print("This scan needs OCR. Try ocr='local' to read it on this computer.")
    else:
        print(f"failed at {e.failed_stage}: {e}")
```

These expected errors log no traceback. bibr logs to the `bibr` logger and adds
no handler of its own beyond a `NullHandler`, so a script or notebook that
configures no logging prints nothing extra; the notes a run records are in
`result.extraction["warnings"]`. To see bibr's log, configure logging, for
example `logging.basicConfig(level=logging.INFO)`.

## OCR runtime selection and diagnostics

`ocr="local"` asks for an OCR model on your computer and lets bibr pick the
runtime (`ocr="paddle"`, the older name, does the same). It
is what an XL run uses when no OCR backend is set; a standard run reads the text
layer instead. It chooses one runtime at startup. Linux x86_64 tries `paddle-vllm`
when it finds an NVIDIA GPU with at least 8 GB of memory and compute capability 8.0
or higher (Ampere or newer), followed by `glm-llama`. Other Linux machines, and runs
whose LLM uses `llama-cpp`, go directly to `glm-llama`. Apple Silicon tries `paddle-rapid-mlx`,
`paddle-mlx-vlm`, `glm-rapid-mlx`, then `glm-llama`.
Fallback is startup-only, so a ready Paddle runtime is not silently replaced
with GLM for a failed recognition call. Pass a concrete `ocr="glm-*"` value
when GLM is the deliberate choice.

An external Paddle server needs its address, and the name of the model if the
server does not call it `paddle-ocr-vl-1.8`. The library ignores `OCR_MODEL` here:

```bash
OCR_BACKEND=paddle-http
OCR_BASE_URL=https://ocr.example.org
OCR_PADDLE_SERVED_MODEL=team-science-ocr
```

Custom `ocr_model` aliases must also set `OCR_PROFILE` (`paddle` or `glm`) so
the model prompt and normalizer are unambiguous. Paddle table output is decoded
from OTSL to HTML, inline LaTeX is read as printed, and formulas are normalized
to their LaTeX body. To inspect those transformations, request
`include_regions=True`; `extraction.regions` preserves the canonical content and
`raw_ocr_content`. The export
`extraction.ocr` and OCR cache identity retain the selected
backend/model/profile.

The equivalent per-call configuration is:

```python
result = bibr.chew_file(
    "paper.pdf",
    ocr="paddle-http",
    ocr_url="http://localhost:8080",
    ocr_model="my-paddle-model",
    ocr_profile="paddle",
)
```

An `ocr_url` follows the same rule as `bibr chew --ocr-url`: a bare URL
connects to a Paddle server (`paddle-http`), and `ocr="glm"` (or
`"glm-http"`, or any `"glm-*"` backend) connects to a GLM server
(`glm-http`) instead. Without `ocr`, the configured `OCR_BACKEND` decides
the same way, so `OCR_BACKEND=glm-http` keeps GLM. An explicit cloud vision
backend (`ocr="gemini"`, `"openai"` or `"anthropic"`) ignores `ocr_url`,
logs a warning and drops the URL; set `OCR_VISION_BASE_URL` to change its
endpoint. A cloud vision `OCR_BACKEND` in `.env` never overrides a URL you
pass: the run connects to that server as `paddle-http` and sends no page
image to the cloud provider.

## Escape hatch: `LocalPipeline`

`chew()` and `Chewer` cover single calls, batches, and warm sessions. For
full control over the pipeline — custom orchestration, holding a pipeline
across a larger application, or driving `process_chunk()` directly — build
`LocalPipeline` yourself:

```python
import asyncio
from bibr import LocalPipeline

async def main():
    pipeline = LocalPipeline(memory_mode="balanced")
    try:
        return await pipeline.process_file("paper.pdf")
    finally:
        await pipeline.aclose()

data = asyncio.run(main())
```

The returned dict matches the bibr v{{ schema_version }} JSON schema —
`chew()` wraps that same dict in a `Result` view. See the
[Architecture](architecture.md) guide for how the pipeline stages
(validate, input, structure, extract, enrich, export) fit together.

## Memory modes

The `memory` option (`--memory` on the CLI) controls how aggressively
models are loaded and unloaded to fit available GPU/RAM:

| Mode | Description | Use when |
|---|---|---|
| `balanced` | Keeps layout + segmenter loaded; OCR stays resident unless a local LLM needs the memory | Default when neither low-memory condition below applies |
| `aggressive` | Loads/unloads models between phases | Auto-selected for ≤8 GB system RAM, a CUDA GPU below 12 GB of VRAM that a managed local LLM server shares, or one of 8 GB or less (unless nothing in the run can load onto the card: a CPU-only install that reads the text layer, uses cloud OCR, or gets `ocr_url=` or `--ocr-url` for the run; `OCR_BASE_URL` does not count) |
| `keep_all` | Keeps models loaded for the duration of the run | Explicit opt-in when all selected models fit in memory |

Leave `memory` unset to get the auto-detected default; pass it explicitly
(or set `PIPELINE_MEMORY_MODE`) to override. `bibr setup` does not write
`PIPELINE_MEMORY_MODE`: the mode is chosen for each run.

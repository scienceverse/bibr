# R and Metacheck

Run bibr in a terminal or from R. Read a single paper with
[jsonlite](https://cran.r-project.org/package=jsonlite), or analyse a
corpus with [Arrow](https://cran.r-project.org/package=arrow) and dplyr.
To check papers with Metacheck, install both and go to [Metacheck](#metacheck).

## Before you start

Install bibr as in the [quickstart](../getting-started/quickstart.md).
`uv tool install --python 3.13 bibr` puts `bibr` on your `PATH`. If you used
`uv add bibr` inside a project, prefix the terminal commands with `uv run`.
Standard mode runs local models and needs no API key.

Install the R packages once.

```r
install.packages(c("jsonlite", "arrow", "dplyr"), repos = "https://cloud.r-project.org")
```

## Run bibr

To try the single-paper examples with bibr's bundled sample, run this
command in a terminal.

```bash
bibr chew --sample -o paper.json
```

For your own paper, use `bibr chew paper.pdf -o paper.json` or run the same
command from R with `system2()`.

```r
status <- system2("bibr", c("chew", "paper.pdf", "-o", "paper.json"))
if (status != 0) stop("bibr chew failed with exit status ", status)
if (!file.exists("paper.json")) stop("Check the output path and _quarantine/")
```

If `Sys.which("bibr")` is empty, run `uv tool update-shell` and restart R,
or pass the full path to `system2()`. Choose a fresh output path. A paper
with blocking validation issues can go to `_quarantine/` even when the
command exits with status 0.

For many papers, use [batch mode](#read-a-corpus-as-parquet-tables).

## Read one result

In schema 13, `metadata` holds the paper-level fields. With
`simplifyVector = TRUE`, jsonlite reads nonempty record arrays as data
frames. An empty array becomes an empty list, so check for rows before
selecting columns.

```r
library(jsonlite)
library(dplyr)

paper <- read_json("paper.json", simplifyVector = TRUE)
paper$schema_version          # "13.0"
paper$metadata$title
paper$metadata$doi            # NULL if absent

if (NROW(paper$author) > 0) {
  select(paper$author, given, family, literal, orcid)
}
if (NROW(paper$bib) > 0) {
  select(paper$bib, bib_id, authors, year, title, doi)
}
```

A reference that bibr could not link to its printed entry has `NA` as its
`text_id`. Add the printed entries with `left_join()`, because `inner_join()`
drops these references.
In `paper$table`, the first row of `contents` is the header. `header_rows`
counts rows of `html` and does not apply to `contents`.

Join text to sections by `section_id` to find sentences in Methods.
The `kind` filter keeps body text. The [JSON schema reference](../reference/schema.md)
lists the other text and section types.

```r
if (NROW(paper$text) > 0 && NROW(paper$section) > 0) {
  paper$text |>
    inner_join(paper$section, by = "section_id") |>
    filter(kind == "body", section_type == "method") |>
    select(text_id, header, text)
}
```

Reported comparisons such as `p < .05` are in `stat`. Join them to their
sentences by `text_id`. Formulas are in `equation`. A standalone display
formula has no `text_id` and keeps its place in the document through
`paragraph_id`. Use exact names because R's `$` can silently match the old
`eq` name to `equation`. The filter on `kind` leaves out captions and notes, where
`* p < .05` explains the stars of a table and is no result.

```r
if (NROW(paper[["stat"]]) > 0) {
  paper[["stat"]] |>
    inner_join(paper$text, by = "text_id") |>
    filter(kind %in% c("body", "abstract")) |>
    select(stat_id, verbatim, text)
}
if (NROW(paper[["equation"]]) > 0) {
  select(paper[["equation"]], equation_id, paragraph_id, label, latex)
}
```

The repository's [`read_json_response.R`](https://github.com/scienceverse/bibr/blob/main/scripts/read_json_response.R)
provides `read_bibr_json()` if you want every record table as a data frame,
including empty tables.

## Read a corpus as Parquet tables

By default, `bibr batch` writes [numbered Parquet parts](batch.md#output-layout)
such as `batch/tables/paper/part-00001.parquet`. Repeat the command to resume.

```bash
bibr batch papers/ --out batch/
```

A rerun with `--force` can leave several versions of a paper on disk.
The newest part containing its `paper` row supplies **all** of that paper's
rows, even when the newer reference list is empty. Arrow's `add_filename()`
records the part path before `collect()` brings the selected columns into R.

```r
library(arrow)
library(dplyr)

read_parts <- function(name, fields) {
  open_dataset(file.path("batch", "tables", name), format = "parquet") |>
    select(paper_id, all_of(fields)) |>
    mutate(part = add_filename()) |>
    collect() |>
    mutate(part = as.integer(sub("^part-([0-9]+)\\.parquet$", "\\1", basename(part))))
}

papers <- read_parts("paper", c("title", "doi", "paper_type")) |>
  slice_max(part, n = 1, by = paper_id)
stopifnot(!anyDuplicated(papers$paper_id))

current_rows <- function(name, fields) {
  read_parts(name, fields) |>
    semi_join(papers, by = c("paper_id", "part")) |>
    select(-part)
}

counts <- current_rows("bib", "bib_id") |> count(paper_id, name = "references")
papers |>
  left_join(counts, by = "paper_id") |>
  mutate(references = coalesce(references, 0L))
```

Once you have selected the current version, include `paper_id` in joins.
Local IDs such as `section_id`, `text_id` and `bib_id` start again in each
paper.

```r
sentences <- current_rows("text", c("text_id", "section_id", "kind", "text"))
sections <- current_rows("section", c("section_id", "header", "section_type"))

sentences |>
  inner_join(sections, by = c("paper_id", "section_id")) |>
  filter(kind == "body", section_type == "method") |>
  select(paper_id, header, text)

current_rows("stat", c("text_id", "verbatim")) |>
  inner_join(sentences, by = c("paper_id", "text_id")) |>
  select(paper_id, verbatim, text)
```

### One file per table

For a flat snapshot of an existing batch, reconstruct the latest committed
export per paper, then build tables from the JSON files. Use fresh output
directories for each snapshot.

```bash
bibr export-json batch/ -o exports/
bibr tables exports/ --out flat/
```

```r
papers_flat <- arrow::read_parquet("flat/paper.parquet")
bib_flat <- arrow::read_parquet("flat/bib.parquet")
dplyr::count(bib_flat, paper_id, name = "references")
```

For a new batch, `--format json` writes one JSON file per paper and builds
flat Parquet files such as `json-batch/tables/paper.parquet` at the end of
the run. Keep using that format when resuming the batch.

```bash
bibr batch papers/ --out json-batch/ --format json
```

In either flat layout, `extraction_validation_issues.parquet` lists issues
by `paper_id`, `code`, `severity` and `message`.

## Reference lists for Zotero and BibTeX

`bibr references` accepts a Parquet batch or a single JSON result.
The extension selects CSL-JSON (`.json`), BibTeX (`.bib`) or RIS (`.ris`).

```bash
bibr references batch/ -o references.json
bibr references paper.json -o references.bib
```

Zotero imports all three formats. Values come from the export's stored `bib`
rows (what the paper printed unless `consolidate` already merged registry
fields into `bib`). See `bibr references --help` for filling gaps from
Crossref matches.

## Call a bibr server from R

Install bibr with the `serve` extra using
`uv tool install --python 3.13 'bibr[serve]'` and install
[httr2](https://cran.r-project.org/package=httr2) with
`install.packages("httr2")`. Start the server in a terminal.

```bash
bibr serve
```

The server listens on `http://127.0.0.1:8000` and runs in standard mode
by default. Send a paper in the multipart field `file`. The response
has the same JSON format as `bibr chew` writes.

```r
library(httr2)

resp <- request("http://127.0.0.1:8000") |>
  req_url_path_append("papers", "extract") |>
  req_body_multipart(file = curl::form_file("paper.pdf")) |>
  req_timeout(300) |>
  req_perform()

paper <- jsonlite::fromJSON(resp_body_string(resp), simplifyVector = TRUE)
paper$metadata$title
```

If the server sets `AUTH_API_KEY`, add `req_auth_bearer_token(key)` to
the request before `req_perform()`. The
[REST API reference](../reference/rest-api.md) lists every endpoint, including
async jobs for long papers, and [production deployment](deployment.md) covers
running a shared server. The repository's
[`call_api.R`](https://github.com/scienceverse/bibr/blob/main/scripts/call_api.R)
and [`r_api_demo.qmd`](https://github.com/scienceverse/bibr/blob/main/notebooks/r_api_demo.qmd)
are longer examples.

## Metacheck

[Metacheck](https://www.scienceverse.org/metacheck/) checks papers for
research best practices. With R 4.5 or newer on Windows or a Mac, this
installs it in seconds, without developer tools.

```r
install.packages("metacheck", repos = c(
  "https://scienceverse.r-universe.dev",
  "https://cloud.r-project.org"
))
```

There are no ready-made packages for an older R. On Windows, update R first.
On a Mac with an older R, and on Linux, install it with pak, which can take a
few minutes.

```r
install.packages("pak")
pak::pkg_install("scienceverse/metacheck")
```

Metacheck 0.6.2.18 and later read the JSON that this version of bibr writes
(`schema_version` 13.0). `packageVersion("metacheck")` shows yours. Read one
JSON export, or the folder of paper JSON files produced by `bibr export-json`
above.

```r
paper <- metacheck::read("paper.json")
papers <- metacheck::read("exports")
```

Point folder readers at a directory containing only paper exports.
A `bibr chew` output directory also contains `.core.json` files that repeat
the paper IDs. A JSON batch directory includes `run_info.json`.

This writes Metacheck's report on the paper as a web page:

```r
metacheck::report(paper, output_file = "report.html")
```

The report needs [Pandoc](https://pandoc.org/installing.html), which comes with RStudio.
If you use R without RStudio, `rmarkdown::pandoc_available()` may be `FALSE`. Then install
Pandoc. Without administrator rights, take its zip file for Windows from
[the Pandoc releases](https://github.com/jgm/pandoc/releases/latest), unpack it, and tell R
where it is, before you call `report()`:

```r
Sys.setenv(RSTUDIO_PANDOC = "C:/path/to/pandoc-3.15")  # the folder that holds pandoc.exe
```

See the [Metacheck manual](https://www.scienceverse.org/metacheck_book/)
and the [`report()` reference](https://www.scienceverse.org/metacheck/reference/report.html).
To send papers directly to a bibr server, see
[`convert_bibr()`](https://www.scienceverse.org/metacheck/reference/convert_bibr.html)
with `backend = "selfhosted"`. Set `BIBR_API_URL` to the server address
and `BIBR_API_KEY` if it requires a token.

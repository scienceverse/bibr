# What you get

A single `bibr chew` export is a JSON object containing the paper and
a record of how bibr read it. To follow along, run this command after the
[quickstart installation](quickstart.md#1-install) or choose **Try a sample paper**
and **Download JSON** in the [Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr).
Save the file as `sample.json`.

```bash
bibr chew --sample -o sample.json
```

To trace a result to the original paper, [follow the links](#following-the-links)
between a statistic and its sentence. See the [JSON schema reference](../reference/schema.md) for all fields
and types in schema v{{ schema_version }}.
[Batch runs](../guides/batch.md#output-layout) write partitioned Parquet by
default. Use `bibr batch --format json` for one JSON file per paper.

!!! info "Five terms used on this page"
    - **Standard mode** uses bibr's local models by default. It needs no LLM or API key.
    - **bibr XL** (`--xl`) combines OCR with a configured LLM. You can also [use either separately](../guides/configuration.md#pick-a-mode).
    - The **text layer** is the text a born-digital PDF already carries. Standard mode
      reads it by default. A scanned page can lack usable text.
    - An **OCR backend** reads text from page images using a local model, a server
      you run or a cloud vision model.
    - **Enrichment** looks up references in Crossref and affiliations and funders in
      ROR. It is off by default. Pass `--crossref` to enable it.

## The summary

`bibr inspect` prints what a result contains and what to double-check.

```bash
bibr inspect sample.json
```

```text
bibr inspect — sample.json

Title: The Coefficient of Rodential Efficiency: A Synthetic Benchmark
Authors: 2 (Ada Vole, Boris Capybarov)
DOI: —
Published: —
Paper type: empirical
Extracted by: bibr 0.10.0

Sections: 7
Sentences: 33
Tables: 1   Figures: 0   Footnotes: 0   Equations: 0   Stats: 12

References
  Bibliography entries: 10
  First: Vole, A., & Capybarov, B. (2023). Synthetic coefficients for pipeline testing
  Last: Marmot, T. Q., Gopher, L. M., & Prairie, D. (2021). A synthetic benchmark corpus for scientific doc…
  In-text citations: 22 linked → 10 of 10 references cited (100%)
  Enrichment: not present

Validation
  clean (0 errors, 0 warnings)

Processing notes
  none

LLM usage
  not present
```

Compare the first and the last reference with the paper: a list that was cut
short shows there. For the folder of a [batch run](../guides/batch.md), `bibr inspect results/`
lists the papers and marks those that may lack something or have a warning to review. Add
`--paper-id` and the name of a paper to see this summary for it.

The sample contains 12 reported statistics and no display equations.
Model versions and settings can change these counts. See
[Validation and warnings](#validation-and-warnings) for how to read
the checks and processing notes.

## The JSON at a glance

Every v13 export has all these keys. A table with no rows is `[]`.

| Key | What it holds |
|---|---|
| `paper_id`, `schema_version`, `source` | Paper ID, schema version and input identity (file name, SHA-256 and format). |
| `metadata` | Paper-level fields such as title, abstract, DOI, language, paper type, journal, dates, license and statements. |
| `author`, `affiliation`, `funding` | The byline, affiliations and funders. |
| `section`, `text` | The section hierarchy, sentences, captions and notes. |
| `bib`, `bib_author` | The reference list and the authors of the cited works. |
| `xref`, `url` | Cross-references and hyperlinks. |
| `figure`, `table`, `footnote` | Figures, tables with their cells, and notes. |
| `equation` | Mathematical expressions such as display equations, with their labels and locations. |
| `stat` | Comparisons printed in sentences, such as `d = 0.82` or `p < .05`. |
| `supplement`, `subject`, `contributor`, `review`, `review_text` | Supplementary files, subject terms and badges, editors and reviewers, and published peer review with its paragraphs. |
| `metadata_match`, `affiliation_match`, `funding_match`, `bib_match` | What external registries returned. Empty unless you turn on enrichment. |
| `extraction` | Run settings, engines, timings, validation results, processing notes and other provenance. |

Content tables use integer IDs such as `author_id`, `text_id` and `bib_id`,
numbered from 1 within each paper. Use these IDs for links across tables.
A match row points back to the item it describes, so several matches can
share one `bib_id`. When combining papers, include `paper_id` in the join.
Missing scalar values such as an unknown DOI appear as `null`.

## Example rows

These excerpts show selected fields from `sample.json`. The figure and
display equation examples come from JATS XML. See the
[schema reference](../reference/schema.md#nested-record-fields) for the full rows.

**`metadata`** is one object for the whole paper.

```json
{
  "title": "The Coefficient of Rodential Efficiency: A Synthetic Benchmark",
  "doi": null,
  "language": "en",
  "paper_type": "empirical",
  "oecd_l1": "Natural Sciences",
  "journal": null
}
```

**`author`** has one row per author, in byline order.

```json
{"author_id": 1, "given": "Ada", "family": "Vole", "email": null, "corresponding": false,
 "orcid": null, "role": [], "credit_roles": []}
```

`role` holds what the author-contributions statement says of this author, in the words
of the paper, and `credit_roles` the [CRediT](https://credit.niso.org/) terms among
them. Local rules read the statement; XL mode asks the LLM where they read nothing. Both
are empty when the paper has no statement, or when it names nobody ("All authors
approved the manuscript").

Each **`affiliation`** row lists the authors at that affiliation in `author_ids`.

```json
{"affiliation_id": 1,
 "text": "Department of Synthetic Studies, Institute for Fictional Research",
 "institution": "Institute for Fictional Research",
 "department": "Department of Synthetic Studies", "city": null, "country": null,
 "author_ids": [1, 2], "ror": null}
```

`text` is the affiliation as printed. Standard mode splits it into institution,
department, city and country with local rules; XL mode asks the LLM. A part that is
not printed, or that the rules cannot tell from the rest, is `null`.

**`funding`** has one row per funder that the funding statement names, with the grant
numbers printed for it in `award_ids`. The statement itself is
`metadata.funding_statement`. Standard mode reads the funders with local rules; XL mode
asks the LLM. A number that belongs to no named funder is left out.

**`section`** gives each heading a `section_type` such as `intro`, `method`,
`results` or `references`. A subsection points to its parent via `parent_section_id`.
The boxes that a journal prints on the first page, such as Citation or Copyright, are
sections, too. Their type is `unknown`, so choose sections by type to leave them out.
From a PDF, the `level` of a heading comes from its section number or, where it has
none, from the way it is printed: size, weight, italics, case, and whether it is centred.

```json
{"section_id": 4, "header": "2. Methods", "level": 1, "parent_section_id": null,
 "section_type": "method"}
```

**`text`** holds one sentence per row for the body and the abstract. A caption, a
note or a reference occupies one row even if it contains several sentences; from a
PDF, one row can hold several references. Only the references of Word files are
split into sentences.
Use `kind` to select `body`, `abstract`, `reference`, `caption` or `footnote`.
`page_number` can be `null` for unpaginated sources.

```json
{"text_id": 4, "paragraph_id": 2, "section_id": 2, "page_number": 1, "kind": "abstract",
 "text": "Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of d = 0.82.",
 "formatted": null}
```

`text` is plain. The optional formatting in `formatted` uses only `<i>`, `<b>`,
`<sub>` and `<sup>`, with no attributes. Removing the tags and decoding
`&amp;`, `&lt;` and `&gt;` gives the original text. The same rules apply to
`metadata.title_formatted` and `metadata.abstract_formatted`. All three
formatted fields are `null` when there is no formatting to show.

Formatting can come from the fonts and baselines of a PDF's text layer,
the LaTeX scripts (`$R^{2}$`) and emphasis an OCR model writes, or the markup of
JATS, HTML, ePub and Word files. A paragraph or title set entirely in italics
or bold is treated as a typeface choice.

**`bib`** contains one row per reference. Its `text_id` points to the printed
entry or to the note that first cites the work. It can be `null` if bibr
could not link the entry to a text row. Such a reference is still part of
the list and can be cited, so keep it when you join `bib` to `text`.

```json
{"bib_id": 1, "text_id": 23, "bib_type": "journal_article",
 "authors": "Vole, A., & Capybarov, B.", "year": 2023,
 "title": "Synthetic coefficients for pipeline testing",
 "container": "Journal of Fabricated Metrics", "volume": "12", "issue": "3",
 "first_page": "145", "last_page": "158", "doi": "10.9999/jfm.2023.0145"}
```

**`bib_author`** separates the cited names in `bib.authors`. Join on `bib_id`
and sort by `position` for author order within a reference. `literal` holds a
group name, a name in Chinese, Japanese or Korean script, or a list that bibr
could not split into names.

```json
{"bib_author_id": 1, "bib_id": 1, "position": 1, "given": "A.", "family": "Vole",
 "suffix": null, "literal": null}
```

**`xref`** records a mention and its target. The source is the row named
by `text_id`. The destination is the row named by `target_id` in the table
given by `xref_type`. An unresolved target has `target_id: null`.

```json
{"xref_id": 1, "target_id": 1, "xref_type": "table", "contents": "Table 1",
 "text_id": 14, "start": 0, "end": 7}
```

Here sentence 14 mentions table 1. A mention with several targets produces
a row for each. In the sample, `[1, 2]` in sentence 6 gives two rows with
`xref_type` equal to `bib`, pointing to `bib_id` 1 and 2.

A mention of a figure or table is matched to its printed `label`. If bibr
could not read that label, the link can still be worked out from the labels
around it: an unlabelled figure between Figures 2 and 4 is Figure 3. If no
figure has a label, the third one is Figure 3.
`extraction.diagnostics.xref_tier` says `position` for such links, `label` for
the others, and `native` for links that JATS XML declares itself.

**`table`** gives the cells as a list of rows (`contents`) and as HTML.
Its `text_id` points to the caption (row 33), while `section_id` identifies
the section where the table appears. The sample has one header row.

```json
{"table_id": 1, "label": "1", "section_id": 4, "text_id": 33, "page_number": 1,
 "caption": "Table 1. Simulated sample characteristics by group.",
 "header_rows": 1,
 "contents": [["Group", "N", "Mean CRE", "SD"], ["A", "12", "0.91", "0.14"],
              ["B", "12", "0.77", "0.18"], ["C", "12", "0.69", "0.21"],
              ["Control", "12", "0.42", "0.16"]]}
```

`contents` repeats a merged cell in every row and column that it covers. A
p-value printed once for three rows is there three times. `html` has the cell
once, with `rowspan` or `colspan`.

The first row of `contents` is the header. If a PDF, HTML or ePub table
prints several header rows, bibr joins them into that row, as in
`Group A / Mean`. `header_rows` is the number of printed header rows that bibr
recorded, so don't use it to skip rows of `contents`. It is `null` for Word tables
and `1` for a table whose source marks no header cells. In JATS XML and Word files, bibr takes
only the first printed row as the header. Further header rows stay in the data.
If an HTML or ePub table marks no header cells with `<th>` or `<thead>`, the
first row holds column numbers and the printed header stays in the data.

**`figure`** can include an image as a data URI if you pass `--figure-images`.
This JATS example has no page number.

```json
{"figure_id": 1, "label": "1", "section_id": 3, "text_id": 5, "image": null,
 "caption": "Figure 1 Mean scores for the two groups.",
 "page_number": null}
```

**`stat`** splits each comparison that a sentence prints into its left-hand side, degrees
of freedom (when printed), comparator and right-hand side. `grp_id` groups
statistics reported together. See also [what is not in it](#what-is-not-in-the-list).

```json
{"stat_id": 1, "text_id": 4, "start": 134, "end": 142, "grp_id": 1,
 "verbatim": "d = 0.82", "lhs": "d", "df": null, "comp": "=", "rhs": "0.82"}
```

Statistics and cross-references use zero-based offsets into the plain text,
counted in Unicode code points. A span includes `start` and excludes `end`,
so `sentence["text"][134:142]` gives `d = 0.82` for sentence 4. Both offsets
can be `null` if the exact span is unknown.

**`equation`** holds mathematical expressions. A display equation occupies
its own position in the document and has a null `text_id`. Use `paragraph_id`
to place it among the paragraphs and `section_id` to find its heading when
those IDs are available. The `latex` field can contain LaTeX or plain text,
including flattened MathML and Word equations. Inline math stays in the text.

```json
{"equation_id": 1, "label": "1", "latex": "d=(x-y)/s", "section_id": 2,
 "paragraph_id": 3, "text_id": null, "page_number": null}
```

### Following the links

Join `stat.text_id` to `text.text_id` to print the sample's first two
statistics with their source sentences.

```python
import json

with open("sample.json", encoding="utf-8") as f:
    paper = json.load(f)

sentences = {row["text_id"]: row for row in paper["text"]}
for stat in paper["stat"][:2]:
    sentence = sentences[stat["text_id"]]
    print(stat["verbatim"], "| page", sentence["page_number"], "|", sentence["text"])
```

`sentence["kind"]` tells a result in the text (`body` or `abstract`) from a note under
a table such as `* p < .05` (`footnote` or `caption`). To get all of them in a
spreadsheet without programming, use [`bibr statistics`](#a-spreadsheet-of-the-statistics).

```text
d = 0.82 | page 1 | Using simulated burrowing-agent trajectories across four experimental groups, CRE separates the groups with a reported effect size of d = 0.82.
M = 0.91 | page 1 | Simulated group A showed the highest mean CRE (M = 0.91, SD = 0.14), followed by group B (M = 0.77, SD = 0.18) and group C (M = 0.69, SD = 0.21).
```

To follow an equation reference, filter `xref` by type before looking up
`target_id`. The sample has no display equations, so the loop below prints
nothing for it. With the JATS example above, a mention of “Equation (1)”
in the text leads to `d=(x-y)/s` in the Methods section.

```python
equations = {row["equation_id"]: row for row in paper["equation"]}
sections = {row["section_id"]: row["header"] for row in paper["section"]}
for link in paper["xref"]:
    if link["xref_type"] == "equation" and link["target_id"] is not None:
        equation = equations[link["target_id"]]
        print(link["contents"], equation["latex"], sections.get(equation["section_id"]))
```

## Validation and warnings

The `extraction` object records how bibr produced the result.
`extraction.validation` summarizes checks on the export. In this sample,
all checks passed.

```json
{"errors": 0, "warnings": 0, "blocking": 0, "promotable": true, "issues": []}
```

- A **warning** means bibr could not confirm a field or found something
  unusual. Check the named field against the paper before relying on it.
- An **error** signals a more serious problem. A **blocking** issue makes
  `promotable` false. The CLI then writes the output to a
  [quarantine folder](#files-next-to-the-result).
- Each issue has a stable `code` and a `message`. The `evidence_ids` can
  point to the rows involved (`author:1` means `author_id` 1).

One warning names the tables that standard mode found hard to read. Check them
against the PDF before you use their numbers.

```json
{"code": "VAL_TABLE_SUSPECT", "severity": "warning",
 "message": "check Table 2 (page 5) and Table S1 (page 9) against the PDF: some values may stand in the wrong row or column",
 "origin_stage": "export", "evidence_ids": ["table:2", "table:4"], "count": 2,
 "blocking": false}
```

Nearly half of the tables it names have a mistake. A table that it does not name can
have one too, see [Known limitations](../limitations.md).

`extraction.warnings` is a separate list of processing notes. Some say that content
may be missing, for example a table that could not be read. `bibr chew` and
`bibr inspect` then say that the tables, references or another part “may be
incomplete”, and `bibr inspect` marks these notes with `!`. Other notes only record how
bibr worked. A table rebuilt from the PDF's own text can produce this one.

```json
{"code": "TEXT_LAYER_TABLE_REBUILT",
 "message": "1 table(s) were rebuilt from the positions of the words on the page, not read by a table model"}
```

See the [warning codes](../reference/schema.md#warning-codes) for their meanings.

`extraction.fields` records what happened to each tracked field.
For the sample, `extraction.fields.title.state` is `extracted` and
`extraction.fields.title.source` is `front_tagger`. The DOI state is
`absent`.

| State | Meaning |
|---|---|
| `extracted` | A value was exported. |
| `absent` | bibr looked and found none. |
| `abstained` | bibr found candidates but declined to choose between them. |
| `failed` | The step that produces the field failed. |
| `not_attempted` | The run skipped this field. |

`extraction.ocr.backend` identifies the PDF reader (`text-layer` here).
`extraction.llm` is null in this run. When present, `extraction.llm.model`
names the model, and `extraction.usage` can provide token counts in
`totals` and a `breakdown` by kind of call (`label`), provider and model.

Validation checks consistency. A valid file can still contain mistakes.
See [Known limitations](../limitations.md) for how accurate each field is.

## Files next to the result

With `-o sample.json`, bibr writes the following files.

| File | What it is |
|---|---|
| `sample.json` | The result. |
| `sample.core.json` | The extraction before any enrichment. Without `--crossref` (the default) it has the same content as `sample.json`. |
| `sample.json.receipt.json` | Where the result went (`destination_path`), its `disposition` (`promotable` for a normal result, `null` when the paper failed and there is no result) and the steps completed. |
| `sample.json.enrichment.json` | What enrichment returned when you enable `--crossref`. |

A result that is not promotable, for example one with a blocking validation error, goes
to `_quarantine/<disposition>/sample.json` beside the requested path instead (with its
`.core.json`). The receipt stays next to the requested path and records the
disposition, and the console says where the result went. Writing a single-paper
[`.bibr` archive](#archival-containers-bibr) with `-o sample.bibr` follows the same
protocol using `sample.core.bibr` and `sample.bibr.receipt.json`.

`bibr tables`, `bibr references`, `bibr statistics` and `bibr pack` skip the side files when you
point them at a folder.

## References, statistics and tables out of the JSON

Use `bibr references` to export the bibliography for Zotero, EndNote or another reference
manager.

```bash
bibr references sample.json -o refs.bib    # or refs.ris, or refs.json (CSL-JSON)
```

```text
  ✓ 10 references from 1 paper → refs.bib (bibtex)
```

```bibtex
@article{Vole2023,
  author = {Vole, A. and Capybarov, B.},
  title = {Synthetic coefficients for pipeline testing},
  journal = {Journal of Fabricated Metrics},
  year = {2023},
  volume = {12},
  number = {3},
  pages = {145--158},
  doi = {10.9999/jfm.2023.0145},
  url = {https://doi.org/10.9999/jfm.2023.0145}
}
```

Point it at a folder of results to get one file for all of them.

### A spreadsheet of the statistics

Use `bibr statistics` to write the statistics in the text of a paper into a CSV file, each
with its page and its sentence. Excel, LibreOffice and R open it. It takes one result or a
folder of results.

```bash
bibr statistics sample.json -o statistics.csv
bibr statistics results/ -o p-values.csv --p-values    # only the p-values
```

| Column | What it holds |
|---|---|
| `paper_id`, `file`, `doi` | The paper. |
| `page`, `section` | Where the sentence stands. A caption or a note has no section. |
| `place` | `body`, `abstract`, `caption` or `footnote`. A note under a table, such as `* p < .05`, is no result: leave out `caption` and `footnote` before you count p-values. |
| `group` | Statistics with the same number are reported together, such as the *t* and the *p* of one test. |
| `statistic`, `df`, `comparator`, `value` | The parts, such as `t`, `28`, `=` and `2.10`. `value` normalizes typographic minus signs, decimal commas, mid-dot decimals and powers of ten into spreadsheet numbers, and compact degree-of-freedom pairs such as `F(1,24)` get a space (`1, 24`) so spreadsheets do not coerce them into a single number. |
| `printed`, `sentence` | The statistic as the paper originally prints it, and the whole sentence. |

`--p-values` also finds the names that papers give them in Standard and XL modes, such as
`P`, `ps`, `p's`, `p_FDR`, `p-value`, `P for trend`, `P for interaction`, `Pinteraction` or
`Pmeta`, with their printed labels, comparators, scientific notation and decimal commas
preserved, while excluding non-p-value measures such as `PR`, `PNFI`, `PCFI`, `PGFI`, `PAR`
and `pH`.

#### What is not in the list

The list holds what a sentence prints with a sign, such as `α = .94`. So it leaves out:

- values in words, such as "α was .94";
- numbers that are only in a table. They are in the table's `contents`, and the
  [web demo](../guides/demo.md#downloads) saves the tables of a paper as CSV files;
- a result on a line of its own, printed like a formula. It is in `equation`.

It also holds comparisons that are no results, such as a setting (`λ = 0.5`) or a criterion
("we took `p < .05` as significant"). Read the sentence before you count them.

If Excel shows everything in one column, it expects a semicolon, as in countries that write
a decimal comma. Open an empty sheet and choose **Data**, then **From Text/CSV**.

### Tables for pandas, DuckDB or R

Use `bibr tables` to write one Parquet file per table for pandas, Polars,
DuckDB or R. Each row includes the `paper_id`.

```bash
bibr tables sample.json --out tables/
```

This writes `tables/paper.parquet`, `tables/author.parquet`, `tables/text.parquet`,
`tables/bib.parquet` and so on, plus `extraction_*.parquet` files such as
`extraction_warnings.parquet` and `extraction_validation_issues.parquet`.

```python
import pandas as pd

bib = pd.read_parquet("tables/bib.parquet")
print(bib[["paper_id", "bib_id", "year", "title"]].head(3).to_string(index=False))
```

```text
    paper_id  bib_id  year                                                             title
sample_paper       1  2023                       Synthetic coefficients for pipeline testing
sample_paper       2  2022               Burrowing-agent simulations for software benchmarks
sample_paper       3  2024 Reproducible placeholder documents for text-extraction evaluation
```

See [R and Metacheck](../guides/r.md), [Batch runs](../guides/batch.md) and
the [Python library](../guides/library.md) for working with a corpus.

## Archival containers (`.bibr`)

For compact long-term storage of one paper or a whole collection, write a
`.bibr` archive instead of plain JSON.

```bash
bibr chew paper.pdf -o paper.bibr           # one paper → one .bibr archive
bibr chew papers/ -o corpus.bibr            # 2+ papers → one multi-paper .bibr archive
bibr pack results/ -o corpus.bibr           # pack JSON, Parquet tables or batch outputs
```

A `.bibr` file is an uncompressed ZIP container holding standard Zstandard-compressed
columnar JSON blocks (up to 64 papers per block for cross-paper compression and fast
random access), a compressed paper index with `export_sha256` and `content_sha256`
digests, and content-addressed raw binary figure blobs (when `--figure-images` is used).

By default (`--profile full`), decoding reconstructs the exact canonical v13 JSON export
without losing any fields, including forward-compatible 13.x extensions. Pass
`--profile core` to store the portable Core Paper Schema without internal extraction
receipts, or `--compression-level 1..22` (default `19`) to trade speed for size.

Every downstream command reads `.bibr` archives directly:

```bash
bibr inspect corpus.bibr                    # archive summary and paper index
bibr inspect corpus.bibr --paper-id paper1  # one paper inside the archive
bibr export-json corpus.bibr -o json/       # reconstruct exact v13 JSON files
bibr tables corpus.bibr --out tables/       # convert to Parquet tables
bibr references corpus.bibr -o refs.bib     # export bibliography
bibr statistics corpus.bibr -o stats.csv    # list the statistics
```

`bibr tables`, `bibr references` and `bibr statistics` refuse a folder that holds archives beside JSON or
JSONL exports, because these are most often the same papers. Pass the files of one kind.

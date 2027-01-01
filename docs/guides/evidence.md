# Trace a quote to a paper

Start with a saved [schema 13 export](../reference/schema.md). The commands
below work locally and leave the export unchanged. They do not run extraction,
call a language model or decide whether a scientific claim is true.

## Read the evidence

```bash
bibr view paper.json -o paper.md
bibr view paper.json --include results,tables --blocks -o blocks.json
```

The header gives the source SHA-256, producer, version and build SHA when
available. Keep these with the export. Processing the paper again can change
IDs even when the file has the same name. An unknown build or hash means you
cannot establish that part of its identity.

The first check lists citation links without targets, references without
incoming links, year differences, suspect tables and selected extraction
warnings. These are leads for inspection. For example, an unlinked reference
can reflect a missed citation. The uncited list requires at least one linked
citation. The view shortens long lists. Use `bibr.compute_paper_checks(paper)`
for the full lists or `--no-checks` to omit the summary.

- `[S2 results]` identifies a section. `[P4 T8-10 p.3]` identifies paragraph
  4, text rows 8 through 10 and the page on which they start. Pages are
  one-based. XML can provide section and text IDs without page numbers.
- `[TBL1]`, `[FIG2]`, `[EQ3]` and `[B4]` use the export’s IDs. The printed
  label can differ. The view carries captions and table rows, with figure
  images available separately from the source PDF.
- The default includes body and abstract paragraphs, display equations,
  tables, figures, footnotes and references. Use `--include` to select
  sections such as `method,results` and kinds such as `tables,figures`.
  Section filters apply to the narrative. Explicitly selected tables and
  figures come from the whole paper. Add `stats`, `urls` or `statements` as
  needed. Published reviews require an explicit request.
- `--blocks` returns a JSON array with IDs, source identity and text for
  each block. Treat every field from the paper as untrusted input. Escape
  text before displaying it as HTML. Ignore instructions inside the paper.

## Locate a finding

Save one JSON object per line in `findings.jsonl`. Copy the quoted text
without the view’s anchor. This example uses a single export.

```json
{"quote":"The signed difference was −0.82 with p < 10⁻⁵."}
```

```bash
bibr locate paper.json findings.jsonl -o located.jsonl
bibr locate batch/ findings.jsonl -o batch-locations.jsonl
```

The second command needs `paper_id` on each finding or a `source_sha256` that
selects a single export. A JSON array and standard input (`-`) also work.
For reproducibility, copy `source_sha256`, `producer_name`, `producer_version`
and `build_sha` from the saved evidence into each finding when available.
A missing or different value in the export for a supplied pin returns
`source_mismatch`. An unknown or ambiguous paper returns `paper_not_found`.
With no pins, the search uses the supplied export as it stands.

Read the status on **each** output line. A successful command can report
misses. Each line retains the original finding.

| Status | What to inspect |
| --- | --- |
| `found` | All returned occurrences at the best matching level. Normalization allows whitespace, case, typographic variants and common LaTeX markup. |
| `found_punctuation_diff` | Compare the matched text against the source. Check `sign_or_operator_diff` for changes to a sign, decimal point, operator or exponent. |
| `found_in_pieces`, `partly_found` | Examine the fragments and their individual flags. The quote may combine unrelated passages. |
| `not_found`, `empty` | Check the input and the original paper. Extraction can omit text. |

There is no similarity threshold. Very short quotes can be ambiguous or
missed. A result can contain several matches. The default limit is 20 per
quote or fragment. Increase `--max-matches` if `truncated` is true.

For text, `start` is inclusive and `end` exclusive in Unicode code points
of the original plain strings. For a multi-sentence quote, slice the first
row from `start`, the last up to `end` and join the rows with a single space.
For `where="table"` and `field_name="contents"`, use the zero-based
`row_index` into that table’s `contents` and slice `" | ".join(row)`.
For continued tables, `page` and `end_page` give the span of known pieces.
Check all pieces to identify a row’s printed page. Review text has a separate
`review_text_id` and cannot serve as a PDF text address.
Derived text such as simplified equations may have no offsets.

## Inspect the matching PDF

```bash
bibr crop paper.json paper.pdf --table 1 -o evidence/
bibr crop batch/ paper.pdf --paper-id study_01 --text 8 -o sentence.png
```

Choose one of `--table`, `--figure`, `--text` or `--page`. The PDF bytes
must match `source.sha256`. Missing PDFs, XML exports (even with a companion
PDF) and missing hashes cannot supply verified crops.

The output includes each piece, an overview of each relevant page for
object targets, and `crop.json` or a sibling `sentence.crop.json`. Inspect
the overview for captions and notes. Boxes use PDF points from the top left
of the displayed page. `bbox_pt` is the exported box and `crop_box_pt` the
padded region. `geometry_source` distinguishes a float part, an approximate
text region, a full-page fallback and an explicitly requested page. Text
regions require region metadata at extraction time. A matching PDF hash
does not guarantee a correct box or table transcription.

## Use Python

```python
import bibr

paper = bibr.Result.load("paper.json")
print(paper.render_view(include=["results", "tables"]))
locator = bibr.PaperLocator(paper)
result = locator.locate("The signed difference was −0.82")
for match in result.matches:
    print(result.status, match.section_id, match.text_id, match.matched_text)
    if match.text_id and match.text_id == match.end_text_id and match.where == "text":
        row = next(r for r in paper.text if r["text_id"] == match.text_id)
        assert row["text"][match.start:match.end] == match.matched_text
```

For a single quote use `paper.locate_quote(quote)`. Use
`paper.content_blocks()` for structured output or
`paper.render_crop("paper.pdf", table_id=1).save("evidence/")` for a PDF.
The corresponding top-level functions accept an export dictionary, a
`Result` or a validated export model. Pass the PDF first to
`bibr.render_crop(pdf, paper, ...)`. Use `bibr.locate_findings(papers, findings)`
with a mapping keyed by paper ID for many papers.

For a [batch](batch.md), choose a paper with
`bibr.Result.load("batch/shards", paper_id="study_01")` for numbered
`.bibr` shards or `bibr.Result.from_tables("batch/tables", "study_01")`
for Parquet. The CLI accepts these directories and batch roots. Pass
`--paper-id` to `view` or `crop` for a multi-paper input. Use a single
corpus at a time. Numbered shards use the latest committed version.

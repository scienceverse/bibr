# Scoring your own extractions

This directory distributes generic validation scorers and statistical
comparators without bundled gold datasets. Bring your own reference gold JSON
and prediction directories; this directory does not include corpora,
predictions, or private experiment runners.

Every scorer pairs **simple, human-explanatory metrics** (exact match rates,
pass/fail counts `k/n`, win/loss/tie counts, truncation/residue rates) with
**advanced structural and statistical metrics** (95% document-clustered
bootstrap / exact Clopper-Pearson confidence intervals, McNemar tests, TEDS,
GriTS, ROUGE-L, NED).

## Modules

- `evaluate.py` (`metrics_version: 9`): metadata, references, and diagnostics
  scoring with provenance digests and `--threshold` / `--min-pass-rate` /
  `--max-missing-rate` / `--max-unmatched` metadata gates, plus `--sections`
  for section text-recall scoring (separate from the metadata gates).
- `stats.py`: document-clustered bootstrap 95% CIs, exact Clopper-Pearson
  bounds, Wilson CIs, paired bootstrap delta CIs, and exact McNemar p-values.
- `compare_runs.py`: paired A/B comparator and `--fail-on-regression` release
  gate with optional `--facets` subgroup slicing (`language`, `domain`,
  `is_scan`, `input_format`) and Markdown/JSON reporting.
- `table_metrics.py`: `table[]` scorer (detection F1, exact
  row/col/shape/header accuracy, numeric cell F1, LaTeX residue rate, TEDS,
  TEDS-Struct, GriTS-Top, GriTS-Con).
- `aspect_metrics.py`: supervised scorers (against user-supplied gold) for URLs,
  in-text citation/figure/table cross-references, research-integrity statements,
  equations/statistical triples (accepting both v13 grouped `stat[]` rows and
  legacy combined stat dicts), and structured author affiliations.
- `jats_metrics.py`: scores p-values, test statistics, tables, headings,
  paragraphs, statements and grant numbers against the publisher's XML. The
  rules are in three small modules: `jats_text.py` (text of the XML, numbers,
  p-values), `jats_statements.py` (headings of statements) and
  `jats_tables.py` (is a number in the right row and column?).
- `jats_import_metrics.py` checks native imports against an independent XML
  reading. It reports heading parents and depths, declared roles, disclosure
  text, abstract selection and row parity, licence links, powers of ten in
  prose and both table representations, reference DOIs, citation targets and
  spans. It also checks the 13.0 schema and verifies a full archive round trip.
- `paper_shares.py`: for each measure in a file of scores, the share of papers
  without any mistake, and those with something missing, something false, or both.

Run from a development checkout with independently prepared gold JSON and
a directory of per-paper predictions. For a Parquet batch, first run
`bibr export-json batch/ -o predictions/`. Save metrics outside that
directory. The `prediction_provenance` summary records OCR backends, LLM
models and field states from each prediction when available.

### Measuring XML imports

Put each source in `raw/ID/jats.xml` or `raw/ID.xml` (also `.nxml` or `.jats`),
and each JSON export in `predictions/ID.json`. To score just the IDs in a list
without scanning the directory, use one basename per line in `ids.txt`.

```sh
python -m evaluation.jats_import_metrics raw predictions import.json --ids ids.txt
python -m evaluation.jats_metrics raw predictions xml.json --ids ids.txt --xml-only
```

For paired comparisons, place `paper.pdf` beside each `jats.xml` and omit
`--xml-only` from the second command. The PDF supplies evidence of printed
content. Keep the two metric families separate. Use the same scorer revision
and IDs for both builds. A missing prediction is listed in the import report
and excluded from its rates. Report missing counts alongside the rates.

Abstract correctness requires one section containing the same rows as the
metadata and the same normalized letters and digits as the selected source.
A paper without a main abstract should export none. Heading comparisons use
printed headings in occurrence order. Power counts compare exponent multisets
within each paper and representation. A valid citation destination or exact
text span alone does not establish that the intended work was cited.

```sh
uv run python -m evaluation.evaluate \
  --results-dir /path/to/predictions \
  --gold-dirs /path/to/gold \
  --expected-ids /path/to/cohort-ids.json \
  --max-missing-rate 0 \
  --max-unmatched 0 \
  --output /path/to/metrics.json

# Paired A/B regression check against a recorded baseline:
uv run python -m evaluation.compare_runs \
  /path/to/baseline.json /path/to/candidate.json \
  --fail-on-regression --markdown /path/to/diff.md
```

Always pass the same `--expected-ids` cohort list (and `--max-missing-rate` /
`--max-unmatched`) to both baseline and candidate runs so dropped predictions
cannot silently pass a paired comparison on a shrinking intersection.

See the [evaluation guide](../docs/contributing/evaluation.md) for the input
format, cohort accounting, metric definitions, and regression gates.

## Scoring GROBID with the same evaluator

`grobid_run.py` sends a directory of PDFs to a GROBID server with fixed
parameters and records a manifest; `grobid_tei.py` writes GROBID's TEI as
bibr exports, so the unchanged evaluator scores both tools the same way:

```sh
uv run python -m evaluation.grobid_run --grobid-url http://localhost:8070 \
  --pdf-dir /path/to/pdfs --ids-file cohort-ids.txt --out grobid-tei/
uv run python -m evaluation.grobid_tei --tei-dir grobid-tei/ --out grobid-json/
uv run python -m evaluation.evaluate --results-dir grobid-json/ \
  --gold-dirs /path/to/gold --expected-ids grobid-tei/manifest.json \
  --output grobid-eval.json
```

`cohort-ids.txt` lists the paper ids bibr is scored on, one per line, so both
tools are scored against the same `--expected-ids` list. For the headline
comparison, read `pass_rate` in both runs, and for front-matter metrics that
emit `mean_incl_abstained` (title, authors, abstract — DOI and reference metrics
are unaffected by front-matter abstention and report `mean` only), compare
bibr's `mean_incl_abstained` (or `mean` when absent) with GROBID's `mean`:
bibr's `mean` leaves out the papers where it abstained, and GROBID never
abstains. The
[evaluation guide](../docs/contributing/evaluation.md#scoring-grobid-output)
explains both. The converter's module docstring lists what it maps and what it
leaves out.

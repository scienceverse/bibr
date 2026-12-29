# Evaluation

bibr's evaluation harness scores saved extraction JSON against printed-paper
ground truth. It reports title, DOI, abstract, author, and reference metrics,
plus paper-level pass rates and cohort coverage. **Primary** metrics participate
in the optional `--threshold` mean gate. **Diagnostic** metrics support analysis
and do not participate in that gate.

For ongoing runs with only a sample of independently checked papers, see
[Monitoring extraction quality](extraction-quality.md). It covers how to
count failures, sample for review and compare automated checks with reviewers.

!!! note "Source checkout required"
    Run `uv run python -m evaluation.evaluate` from a source checkout with the
    development dependencies installed. The harness is not part of the
    published `bibr` package.

!!! note "Bring your own ground truth"
    Reference corpora and extraction captures are not distributed with bibr.
    Supply independently prepared gold exports with `--gold-dirs`. The harness
    fails when no gold directory exists or no predictions match ground truth.

## Quick start

```bash
# Use your own predictions and independently prepared gold exports
uv run python -m evaluation.evaluate \
    --results-dir outputs/local \
    --gold-dirs /path/to/gold \
    --output outputs/local-eval.json
```

Gold directories contain one bibr-shaped JSON export per paper. The harness
matches each prediction by filename (exact basename or stem) first, and by
normalized DOI only when its filename matches no gold. It scores each gold record
once: the first prediction, in the order of the filenames, takes it. So keep
predictions without a gold record out of the folder. Such a file that carries the
DOI of another paper can take that paper's gold, and the paper's own prediction is
then skipped as a duplicate.
Keep gold independent of the predictions being evaluated;
copying an extraction into gold would preserve the same errors on both sides.

### Fixed cohorts and regression gates

```bash
uv run python -m evaluation.evaluate \
    --results-dir outputs/local \
    --gold-dirs /path/to/gold \
    --expected-ids /path/to/expected-paper-ids.json \
    --output outputs/local-eval.json \
    --threshold 0.80
```

`--expected-ids` accepts a JSON file containing a list of paper IDs or an
object with `members` or `ids`. Expected IDs without a prediction are added
with zero scores on the paper-level floor metrics. Otherwise, missing files
would disappear from the denominator. `--ids-file` separately restricts scoring
to prediction filenames listed one per line (without `.json`).

The `--threshold` flag exits with status 1 if any primary metric's mean
(using `mean_incl_abstained` whenever front-matter abstentions occurred) is
`NaN` or drops below the supplied value. Pair it with `--min-pass-rate`,
`--max-missing-rate`, `--max-abstention-rate`, and `--max-unmatched` for full
cohort gating, or use `python -m evaluation.compare_runs` for paired A/B
statistical regression gating with 95% confidence intervals and subgroup
`--facets` slicing. Choose a threshold from a recorded baseline scored with the
same metric version and cohort; `0.80` above is only an example.

Public CI tests the evaluator using small synthetic examples. It checks scoring
behavior and software contracts; passing CI does not establish extraction
accuracy for your papers.

## Ground truth

Always provide `--gold-dirs` explicitly. Gold represents what is printed in
your papers, including reference fields; enrichment output is not extraction
ground truth. Keep the gold revision fixed when comparing saved runs and record
how each field was checked against its source.

A paper can print its title or an author's name in two languages or scripts.
Gold then lists the other printed versions as `metadata.title_alternatives` (a
list of titles) and, for an author, `name_alternatives` (a list of `given` and
`family`). The extraction is scored against the version that fits it best. A
title or a name that mixes two versions is still wrong. A Chinese, Japanese or
Korean name is often printed in one piece, so that nothing on the page tells
where the family name ends. List that form, too, with the whole name as
`family` and an empty `given`.

## Running extraction for evaluation

Evaluate against exports produced by your own `bibr chew` run:

```bash
uv run bibr chew papers/ -o outputs/local/
uv run python -m evaluation.evaluate \
    --results-dir outputs/local/ \
    --gold-dirs /path/to/gold
```

For a batch, supply per-paper JSON to `--results-dir`. Either run
`bibr batch papers/ --out outputs/local/ --format json` or convert a
partitioned Parquet or JSONL batch first.

```bash
uv run bibr export-json outputs/batch/ -o outputs/local/
```

Use a fresh directory for each set of predictions and write scores outside
it. The evaluator reads top-level `*.json` files, skipping `run_info.json`,
`validation_report.json` and the core, receipt and enrichment files written
alongside `bibr chew` exports. The same selection controls the prediction
digest and provenance counts.

## Metrics reference

Metric scores are in [0, 1], with higher being better. A metric can be `null`
when gold provides nothing to score; those entries are excluded from its mean.
The current definitions are **`metrics_version: 9`**, recorded in every saved
evaluation, including section-text results. Re-score predictions when
definitions change rather than comparing means from different versions:
scores with `metrics_version` 4, 5, 7, 8, and 9 do not compare. Version 5 skips a
batch's `run_info.json`, counts the gold references of a paper with no matched
pair carrying a field as misses in the micro-averaged reference scores, and
tokenizes section text in every script (see below). Version 7 matches reference
lists printed without titles and sets aside gold references that carry nothing
to match on: see `ref_matching_f1` below. Version 8 normalizes NFKC/diacritics
across title/abstract/affiliation scorers, applies Unicode/CJK tokenization to
`abstract_rouge_l`, closes `authors_fullname_f1` token-coverage bypasses, aligns
DOI normalization with `bibr.utils.text`, enforces deterministic reference tie-breaking
and 1-to-1 filename-first gold joins, hardens `--threshold` and cohort gates,
and records simple explanatory companions alongside advanced metrics. Version 9
hardens cluster uncertainty (`n_clusters < 2` reports `insufficient_clusters`
instead of degenerate intervals), adds full-cohort end-to-end table metrics
(`teds_e2e` / `teds_e2e_macro`) alongside matched `teds`, fixes per-table JATS
scoring, comparators, decimal commas, and printed-text statement exemptions, and
tracks furniture URL retention. There is no version 6.

### Title

| Metric | Tier | Description |
|---|---|---|
| `title_soft` | primary | Exact match after case, punctuation, and whitespace normalization, or a word-aligned prefix retaining at least 70% of the longer normalized title. The shorter side needs at least two words, or six characters in supported scripts without inter-word spaces. |

### DOI

| Metric | Tier | Description |
|---|---|---|
| `doi_match` | primary | 1.0 for equal normalized DOIs. An asserted DOI against empty gold scores 0; when both are empty there is no score. |

### Abstract

| Metric | Tier | Description |
|---|---|---|
| `abstract_rouge_l` | primary | ROUGE-L F1 score using the same tokenizer as section-text evaluation (see below) and longest common subsequence |
| `abstract_ned` | diagnostic | Normalized Edit Distance similarity (1 - NED), following OmniDocBench methodology |

Predictions are scored from `metadata.abstract` only. Exports older than schema
11 name that block `info`, and the evaluator still reads it. The evaluator does
not recover an absent exported abstract from section text. Gold may use its
abstract-typed sections because some gold records store their abstract there.

### Authors

| Metric | Tier | Description |
|---|---|---|
| `authors_fullname_f1` | primary | F1 on full printed names ("given family") using fuzzy similarity — boundary-insensitive to the given/family split |
| `authors_exact_f1` | diagnostic | F1 on full names whose words equal the gold's after lowercasing and removing diacritics and punctuation, in any order. Unlike `authors_fullname_f1`, a glued letter or an extra word makes the name a miss |
| `authors_f1` | diagnostic | F1 on normalized family names with fuzzy, globally greedy bipartite matching |
| `first_author` | diagnostic | Fuzzy similarity (token_sort_ratio) on the first author's family name |

Per-author front-matter fields (`affiliation_sim`, `email_f1`, `orcid_f1`, `corresponding_acc`) and `keywords_f1` are also emitted as diagnostics; they score only over papers whose gold carries the field.

### References

| Metric | Tier | Description |
|---|---|---|
| `ref_matching_f1` | primary | F1 for individual reference matching using a five-level cascade: DOI match (1.0) > fuzzy title match (0.9) > same year, volume and first page (0.8) > first author + year (0.7) > unstructured citation string (0.6). Uses globally-greedy bipartite matching. The first author is compared by name words, so "J. M. Smith", "Smith, J. M." and "John Smith" all match the family name Smith; the levels below the title are what match a reference list printed without titles, as many chemistry and physics journals do. A gold reference with nothing to match on (no DOI, no title, no year with a first author or with volume and first page, no citation string) is set aside: it leaves the recall denominator, and one unmatched extracted reference per such gold reference leaves the precision denominator. Publisher XML gives some references as plain text, and a gold record made from it holds an empty entry for each; counted as misses, they capped a perfect extraction below 1.0. `null` when every gold reference is of that kind. The per-paper count is `ref_field_counts.gold_refs_unmatchable` |
| `ref_title_acc` | primary | Among matched GT references that have titles, fraction with a correct title (fuzzy token_sort_ratio >= 85) |
| `ref_year_acc` | primary | Among matched GT references that have years, fraction with a correct year |
| `ref_doi_recall` | primary | Among **all** gold references with DOIs, fraction recovered with the correct DOI. Unmatched gold references with DOIs count as misses. |
| `ref_count_ratio` | diagnostic | min/max ratio of reference counts |
| `ref_author_acc` | diagnostic | Among matched gold references with authors, fraction where every gold surname is recalled and the F1 of the author names is at least 0.65, so a list with many extra authors fails. `ref_author_recall` checks the recall alone; `ref_author_f1` is the average F1 |
| `ref_journal_acc` | diagnostic | Among matched GT references with a container/journal, fraction correct |
| `ref_volume_acc` | diagnostic | Among matched GT references with a volume, fraction correct |
| `ref_pages_acc` | diagnostic | Among matched GT references with page ranges, fraction correct |

!!! note "Sparse GT fields"
    The `ref_*_acc` metrics use matched pairs where gold has the field.
    `ref_doi_recall` instead uses all gold references with a DOI. Saved results
    include field coverage, counts, and micro-averaged scores to make these
    denominators visible.

A paper whose gold references carry a field but whose matched pairs do not, for
example because extraction lost the bibliography, scores 0.0 on that `ref_*_acc`
metric. The micro average (`micro_mean`, `micro_correct`, `micro_denominator`)
counts that paper's gold references with the field as misses, so it does not
leave out the papers the mean scores lowest. A paper whose gold lacks the field
is null and counts in neither.

## Output format

`--output` writes a JSON artifact containing:

| Fields | Meaning |
|---|---|
| `metrics_version`, `generated_at`, `bibr_commit` | Metric definitions, scoring timestamp, and commit of the evaluator checkout |
| `predictions_dir`, `predictions_tree_sha256` | Prediction source and content digest; the evaluator commit alone does not identify the code that produced these predictions |
| `prediction_provenance` | Counts of producers, modes, recorded OCR backends, LLM models, per-field states and issue codes. Multiple producers, builds or modes set `mixed_run`. |
| `papers_attempted`, `papers_evaluated`, `papers_missing`, `missing_ids` | Cohort accounting, including missing expected predictions |
| `papers_unmatched`, `unmatched_ids` | Predictions that matched no gold record and were excluded from aggregates |
| `metrics` | Per-metric mean, p10, median, min, max, and non-null count `n`, with additional abstention and reference-coverage fields where applicable |
| `pass_rate`, `pass_rate_n` | Fraction passing the paper-level floors and the exact denominator used |
| `abstention_rate`, `n_abstained`, `abstained_ids` | Front-matter abstentions and their share of evaluated predictions |
| `per_paper` | Individual scores, flags, and reference-field counts for investigation |

`pass_rate` uses these floors: `title_soft >= 0.9`, `doi_match >= 1.0`,
`authors_fullname_f1 >= 0.9`, and `ref_matching_f1 >= 0.8`. A null field is
excluded from that paper's floor checks. Missing expected predictions and
front-matter abstentions count as failures in the headline rate. The legacy
survivors-only rate is retained separately as `pass_rate_excl_abstained` with
its own denominator; it is not interchangeable with `pass_rate`.

Front-matter abstentions suppress affected field scores from ordinary metric
means. `mean_incl_abstained` reports the companion mean including their
pre-suppression scores. Always read mean accuracy alongside abstention and
cohort coverage.

## Section-text evaluation

The same entry point can score saved exports against `*.sectiongold.json`
artifacts:

```bash
uv run python -m evaluation.evaluate \
    --results-dir outputs/local \
    --sections \
    --section-gold-dirs /path/to/section-gold \
    --output outputs/local-sections.json
```

This mode emits section recall, coverage, and a drop report. It has a separate
output shape from metadata scoring, and returns before the metadata
`--threshold` gate. Per-type section recall is diagnostic.

Recall and precision count tokens. Section text is casefolded and NFKD
normalized, diacritics are removed from Latin letters, and the text is split
on runs of non-word characters (`[\W_]+`), so letters and digits of every
script count. "Straße" is one token, and combining marks on letters of other
scripts stay inside their word. Scripts written without spaces between words
(Han, hiragana and katakana, Thai) give one token per character.

### Paired A/B comparisons, tables, and aspect scorers

- **Paired comparisons (`evaluation.compare_runs`)**: compares two saved
  `evaluate.py` JSON artifacts on their paired paper intersection with simple
  win/loss/tie counts, top-N paper regressions, paired bootstrap 95% CIs, exact
  McNemar p-values, optional `--facets` stratified slicing, and
  `--fail-on-regression` exit gating.
- **Table extraction (`evaluation.table_metrics`)**: scores
  `table[]` exports using simple metrics (detection F1, exact row/column/shape
  and header-row accuracy, cell text F1, numeric cell F1, raw LaTeX residue
  rate) paired with TEDS, TEDS-Struct, GriTS-Top, and GriTS-Con.
- **Additional aspects (`evaluation.aspect_metrics`)**: scorers that compare with
  your own gold, for URLs (`score_urls`), cross-references (`score_xrefs`), research-integrity
  statements (`score_statements`), equations & statistical triples
  (`score_equations`), and structured affiliations (`score_affiliations`).

### Scores against the publisher's XML

Where a paper has JATS XML, `evaluation.jats_metrics` scores what the gold
export does not hold: p-values and test statistics in the text, tables and
their numbers, headings, paragraphs, statements (data, conflicts of interest,
funding, ethics) and grant numbers.

```bash
# RAW/<id>/ holds jats.xml and paper.pdf
uv run python -m evaluation.jats_metrics RAW outputs/local jats-scores.json
uv run python -m evaluation.paper_shares outputs/local-eval.json jats-scores.json
```

Each measure gives four counts per paper: `[found, given, asked, right]`.
Recall is found / asked and precision is right / given. The module docstring
lists the measures. These rules need a word:

- **Powers of ten** (`p_power`): "p < 10⁻⁴" often comes out as "p < 10-4". A
  program reads that as another number, so it is wrong. 10⁻⁴, 10^-4, 1e-4 and,
  in the HTML of a table, 10`<sup>`-4`</sup>` are right. These p-values have
  their own measure and do not count in `p_text` or `tab_p`. The measures for
  all numbers of a table still hold them.
- **Degrees of freedom** (`stat_text`): some publishers mark a printed
  "t(31) = 20.20" as t with a subscript 31. It is asked for when the text layer
  of the PDF shows it in brackets. Where the page prints a subscript, it counts
  neither way.
- **Statements**: `st_*` asks whether at least half of the statement stands
  under its heading or in the reader's field (such as
  `metadata.ethics_statement`). It also counts where the reader took the heading
  for text and the statement stands right after it, because `heading` already asks
  whether headings are marked. `stf_*` asks whether the field holds the statement and
  little else: the other text is no longer than the statement, or than 150
  letters.
- **Cells of tables** (`cell_place`, `cell_named`): the rows and then the
  columns of the two tables are paired by what stands in them, in order. A
  number counts as placed when it stands in the paired row and column. It is
  named when the label of the row and the whole name of the column are right,
  too (at least 90% alike). Where the first cell of a row names a group of rows,
  the next label in the row must be right as well. A merged cell counts once, and
  a table in several pieces counts as one. The XML decides where the header ends.
  It marks this wrongly in a few tables, and then a correct reader gets the names
  wrong. GROBID does not say where the header ends, so each of its tables gets
  the number of header rows, 1 to 6, that suits it best. A table that a reader
  gives turned by 90 degrees has almost no number in its place.

`evaluation.paper_shares` reads the files of both scorers and gives the share of
papers without any mistake, with something missing, with something false, and
with both. Averages hide this: when 96% of all citations are found, more than
half of the papers can still miss one. For headings, "false" includes printed
headings that the XML does not mark, such as "Publisher's note".

## Scoring GROBID output

The harness can score [GROBID](https://github.com/kermitt2/grobid) with the
same metrics as bibr. `evaluation.grobid_run` sends each PDF to a GROBID
server's `/api/processFulltextDocument` with consolidation off (bibr is scored
before enrichment) and the printed reference and affiliation strings included.
It writes one TEI file per paper, a failure record for each paper that did not
convert, and a `manifest.json` with the GROBID version, the request
parameters, and each PDF's SHA-256, wall time and attempts.
`evaluation.grobid_tei` then writes each TEI file as a bibr export, with
`extraction.producer` naming GROBID and `extraction.converter` the converter:

```bash
uv run python -m evaluation.grobid_run --grobid-url http://localhost:8070 \
    --pdf-dir papers/ --ids-file cohort-ids.txt --out grobid-tei/
uv run python -m evaluation.grobid_tei --tei-dir grobid-tei/ --out grobid-json/
uv run python -m evaluation.evaluate \
    --results-dir grobid-json/ \
    --gold-dirs /path/to/gold \
    --expected-ids grobid-tei/manifest.json \
    --output grobid-eval.json
```

Score both tools against the same `--expected-ids` list. `cohort-ids.txt`
holds the paper ids (PDF stems) of the cohort bibr is scored on, one per line,
with `#` starting a comment line. The runner then processes exactly those
papers, and the manifest's `ids` are the same ids as bibr's `--expected-ids`
file. A paper GROBID failed on has no prediction file, and the manifest keeps
it in the denominator as a failure. Without `--ids-file` every PDF in
`--pdf-dir` enters the manifest, so a GROBID failure on a PDF outside the
cohort would count against GROBID but not against bibr.

A failure is recorded per paper, whatever its cause, and the run goes on. The
converter does the same for a TEI file it cannot read or convert. `--resume`
continues an interrupted run in the same `--out` directory, over the same
paper ids, so pass the `--pdf-dir` and `--ids-file` the run started with. It
refuses other paper ids, a server that reports another GROBID version, and
other request parameters. It also refuses a `--grobid-image` other than the
one the manifest records, including one given when the first run named none.
A resume without `--grobid-image` keeps the recorded image and checks none.
The version check reads only the version string the server reports, so two
images of one GROBID release, such as its CRF-only and full images, are told
apart only when the first run and every resume name `--grobid-image`. The
server's model configuration is not checked.

For the headline comparison, read `pass_rate` in both runs, and compare
bibr's `mean_incl_abstained` with GROBID's `mean` for the front-matter fields.
`pass_rate` counts missing papers and abstentions as failures for both tools.
bibr's per-field `mean` leaves out the papers where its front matter
abstained, but converted GROBID output never abstains, so GROBID's `mean`
covers every paper it returned. The evaluator writes `mean_incl_abstained`
only for the fields an abstention suppresses, and only when bibr abstained on
at least one paper. Where it is absent, bibr's `mean` already covers every
paper.

The converter carries over every field the metrics credit when GROBID emits
it, including reference DOIs at any level, editors kept apart from authors,
and given names. GROBID does not classify body sections, so its body text is
typed `unknown`. In the section-text benchmark only the label-independent
`layout_recall` is comparable between the two tools.

GROBID puts the end matter in typed blocks (conflict, funding, availability,
acknowledgement, contribution). A block often holds the next sections, too:
"Publisher's note" can stand in the conflict block. From converter 1.1 on, the
sections whose heading names the type of the block get that type, and the
others are `unknown`. If no heading fits, or nothing stands under it, all
sections of the block keep the type. In a contribution block, lines such as
"Data curation: Ada Quill", which GROBID takes for headings, keep it as well.

## The public JATS benchmark

The [bibr JATS benchmark](https://github.com/scienceverse/bibr-jats-eval) is the
whole-paper test on the [limitations page](../limitations.md), made public: 300
CC BY papers from PMC Open Access, gold built by a script from the publishers'
JATS and checked against the PDF text, per-paper scores for bibr and GROBID
0.9.0, and the scripts behind them. Its README shows how to download the exact
PDFs and score your own outputs with `evaluation.evaluate`. Scores taken after
the benchmark was published are not held-out results.

## Interpreting results

Compare runs on the same papers, gold revision, metric version, and extraction
configuration. Record the extraction build and model identities separately from
the scoring commit. Review missing and unmatched papers before interpreting
accuracy changes, and use `per_paper` to separate OCR/native-text failures,
metadata errors, and reference segmentation or parsing errors. Historical
scores without this provenance are not a baseline for current `main`.

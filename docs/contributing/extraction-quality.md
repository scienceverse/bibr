# Monitoring extraction quality

**Ask a decision model narrow questions about the printed page and the export.
Use its answers to choose what to inspect.** A server can return a well-formed
export with the wrong authors.
A correct export of a letter can trigger a missing-abstract check. Counting
either response status or warnings alone misses one of these cases.

This is a proposed data plan for teams running bibr over a corpus. It uses
existing [batch records](../guides/batch.md), [exports](../getting-started/output.md)
and [evaluation tools](evaluation.md). The monitoring tables, review process
and decision model described below are additions a team can build alongside
its runs. They require no change to the paper schema or to standard mode.

**Working alone?** [Start without a review queue](#work-without-a-review-queue).
Pick a recurring symptom, compare the export with separate source readings
where available, then replay one change on the same inputs. Include papers
that previously passed. You can measure coverage, agreement and regressions
before anyone has time to verify a sample. Leave accuracy unreported until
you have independent judgments.

## Start with the denominator

For scheduled work, record expected runs independently of the extractor.
Keep the local time zone, permitted delay, holds, worker start and first
ledger entry. A missed start can leave no batch at all. Check the scheduler
and worker history before declaring a miss. If either is unavailable, show
the gap in coverage. Count missed starts per expected run, separately from
paper outcomes.

Freeze a manifest of intended inputs before extraction. Include every eligible
document, even one that fails to download. Record exclusions and their reasons
separately. Pick a reporting cutoff and one run configuration. For each input
show its first result, latest attempt and currently usable export, if any.
A failed retry can leave a previous export available.

Track three questions independently, first overall and then within each group.

| Question | Count once per document unless stated | What else to show |
|---|---|---|
| Did we deliver? | Documents with a readable, schema-compatible export for this configuration / eligible inputs | Pending, never started, interrupted, rejected, exhausted, missing or invalid export. Show first-attempt and eventual delivery separately. |
| Did the pipeline signal a problem? | Documents triggering a specific code / documents where that check ran and applied | Number eligible, number checked, skipped, unavailable and unknown. Report occurrence counts separately. |
| Is the result correct? | Independently verified material errors / independently assessed, applicable outputs, weighted for the sampling design | Assessment coverage, uncertainty, unreadable sources, abstentions, unresolved cases and reference standard. |

Report request-level failures per submission separately. For example, a 429
followed by a successful retry contributes one 429 in two requests, one
delivered document and no evidence of a content defect. A blocking validation
issue affects promotability even when delivery succeeds. Show the share blocked
among exports with a validation result and the share missing validation.

For an end-to-end measure, define the fields a user needs. On a closed cohort,
multiply delivery by the estimated share of delivered papers meeting **all**
those requirements. This needs a representative audit that inspected every
required field on each sampled paper. Where review is incomplete, report
bounds for unresolved cases or leave the estimate unavailable. Keep the
[gold pass rate](evaluation.md#output-format) separate. Its floors and treatment
of missing predictions and abstentions are already defined.

## Capture once and keep the evidence

Use an append-only record of attempts. Map the records below onto existing
run, validation and review data wherever possible. A local journal can protect
in-flight work against crashes. Publish a completed partition only after its
counts and hashes reconcile with the manifest. Reimporting it must leave
the totals unchanged.

| Proposed table | One row per | Minimum information |
|---|---|---|
| `inputs` | Cohort member | Cohort, source namespace and ID, input hash when available, eligibility, exclusion reason, source revision, permitted use, split and duplicate group |
| `facets` | Member, dimension and revision | Raw and canonical value, source, inference method, confidence, mapping version, unknown reason |
| `runs` | Execution | Run ID, cohort digest, build, model revisions, resolved route, settings digest, schema and scanner versions, start and finish |
| `attempts` | Run, member and attempt number | Start, end, parent attempt, outcome, stage, native error code, HTTP status, retry count, latency, output hash and disposition |
| `checks` | Attempt, target and check version | Applicability, execution status, raw code, normalized code, measurement, threshold, severity, occurrence count and evidence locator |
| `decisions` | Evidence bundle, question and invocation | Target, source and export hashes, evidence digest, model revision, question and option versions, probabilities, call status, policy version, action, latency and cost |
| `reviews` | Sampled target and reviewer pass | Sample arm, stratum, inclusion probability, source and candidate hashes, rubric and reviewer versions, verdict, defect codes, evidence, cost and timing |
| `actions` | Decision on a candidate | Policy version, reason, original and replacement hashes, cost, outcome, adjudication, test and fix revision |

Use a stable member ID before download. Group identical bytes across sources
by hash and group different versions of the same work for train/test splitting.
A DOI extracted from the candidate can itself be wrong. Never use it as the sole
join key. Keep the version of the original input, the candidate and the check
independently identifiable. Corrections can supersede earlier reviews without
overwriting them.

For `bibr batch`, combine `outcomes.jsonl` with `runs.jsonl` and the manifest.
A local `started` and its verdict share an attempt. A start without a verdict
stays visible as unfinished. Match by run, paper, attempt number and input
hash. The intent and the start of execution can have different timestamps.
After a resume, check that the input hashes, build and resolved settings
match. Count a recovered paper once for delivery and retain both attempts
for reliability. Internal remote retries can be summarized on one
line. Exact request counts require request logging at the caller. Left join
exports by batch identity and `paper_id`. For sharded batches, match the
published part to the verdict. Record both hashes when the input includes
a companion PDF. Use the [corpus tables](../guides/library.md#corpus-tables-parquet)
for bulk analysis. Archive the necessary evidence before another attempt.

Save compact facts for every response. Keep exact exports for the audit
sample, unexpected errors and paired comparisons under access controls. Use
hashes, page and row identifiers in analytics. Keep paper text, paths, prompts,
credentials and raw exceptions out of dashboards. Apply permissions, holdout
exclusions and retention rules before sampling, review and training. See
[what leaves your machine](../guides/privacy.md).

### Integrate with output validation

Read the saved gate result with `bibr.validation.payload_validation(payload)`.
It handles `extraction.validation` and older exports with a root-level
`validation` block. Preserve `blocking`, `promotable` and all structured issues.
Keep a missing block unknown. Track `VAL_INTERNAL` as a checker failure even
if the gate allowed promotion. Ingest warnings separately.

Run the decision check asynchronously after export. Link it to the exact
candidate and any relevant existing finding. For example, `VAL_AUTHOR_BLANK`
can flag an empty author row. `VAL_AUTHOR_MISSING` can report a gap against
the selected byline, and `VAL_AUTHOR_UNCHECKED` records a lack of byline
evidence. The selected block can itself omit a continuation. Ask the decision
model to check the whole printed byline. Count the resulting case once
even if several checks flagged it. A decision cannot clear a blocking issue, add a native
`VAL_*` finding or change the saved export. A timeout leaves the existing
validation result intact. Record the timeout in the monitoring data. For
`bibr chew -o`, read the [receipt](../getting-started/output.md#files-next-to-the-result)
so a quarantined result stays distinct from a missing export.

The [source checks](#work-without-a-review-queue) below can run without
reviewers. Feed versioned aggregates into the validation dashboard. If
the dashboard archives the original import file, strip individual records
before import. Keep the samples and all model judgements outside gold
assembly. If people review cases later, bind the page and question digest
to the independent reading, adjudication and subsequent verification.
Keep regression examples separate from independent evaluation sets.
Score changes with the [evaluation harness](evaluation.md#fixed-cohorts-and-regression-gates)
against fixed gold and expected IDs.

On scored runs, reconcile the monitor with
[`prediction_provenance`](evaluation.md#output-format) for the same set of
prediction files. Check the producer, mode, field states, warning and
validation issue counts. Investigate `mixed_run` before comparing builds.
The evaluator's `val_warning_rate` counts papers with any validation issue
among readable prediction objects. It includes errors. It cannot tell you
how many inputs failed to produce a file or how many outputs are wrong.

### Compare like groups

Freeze input-side OECD L1 and L2, publisher, venue, language, year, document
type, format and scan status when available. Use a versioned publisher
crosswalk that preserves the imprint. Keep the acquisition source separate.
A publisher supplied by the catalog or journal XML can cover failed requests.
Standard mode never fills `metadata.publisher` from a PDF. JATS, HTML and ePub
files can declare it, and a run with an LLM can fill it.

When a catalog DOI links a preprint to a published article, keep the linked
publisher in a separate view. One conservative rule requires an exact DOI,
an exact normalized title and compatible years in a versioned work index.
Keep the native imprint, the match method and the reason for every unmatched
record. A DOI prefix alone cannot establish the publisher. Report the source
mix within each publisher before ranking problems.

Store bibr's `metadata.oecd_l1`, `metadata.oecd_l2` and
`extraction.diagnostics.paper_classification.oecd_confidence` separately.
Use them for successful-output diagnostics. For delivery rates, prefer a
frozen catalog mapping or predictions made from input metadata for **all**
attempts. Report label coverage and an explicit unknown group. Never fill
missing facets only for successes or silently change the labeler in a trend.
Check the labeler on the same titles in a different order and in a resumed
subset. Quantized models can give different scores as the batch changes. If
that changes group membership, freeze the original mapping for comparisons
and test one title per inference for the next version. Record the model,
input fields, batching policy, thresholds and label coverage together.

For a decision that changes on replay, save the original inputs and the
grouping used at inference. Repeat that group before testing a new one.
Keep the target's tokens, attention mask, row and input dimensions fixed.
Replace only the other rows with copies of the target and compare the
score with an individual prediction. Report score changes separately
from threshold crossings, changes in the export and changes at the
validation gate.

For triage, compare a named group with the other labeled inputs in the
same source, under the same build and selection policy. Use the same
check and eligibility criteria on both sides. Show both numerators and
denominators. A simple way to prioritize investigations is to multiply the
rate difference by the group's eligible count. That estimates how many
additional papers triggered the check relative to the comparison rate.
Groups overlap. Never add those estimates or interpret a gap as a count
of preventable errors. Check for document type, language, layout and
differences in coverage before attributing a problem to a publisher.

When journal XML is available, split empty-field signals by what the source
contains. A missing byline with several XML author entries deserves a
different review from a notice with no credited authors in XML. Preserve
both signals and keep missing or mismatched XML separate. The printed
source remains the basis for adjudication.

Compare publishers within the same XML article type. A publisher that
distributes collections of meeting abstracts can account for many
multi-record warnings while its research articles pass the gate. Check
the distribution of article types again on a later batch. Preserve counts
when the group is too small to compare rates.

## Name the symptom before assigning a cause

Keep existing `error_code`, `extraction.warnings[].code` and
`extraction.validation.issues[]` intact, including stage, evidence IDs,
count and blocking status. Map them into a versioned codebook for analysis.
These example codes belong to the monitoring layer.

| Proposed code | Trigger or evidence | First action |
|---|---|---|
| `SERVICE.THROTTLED`, `SERVICE.UNAVAILABLE` | Admission rejected, worker unavailable or outage reported | Back off and retry within budget |
| `INPUT.UNREADABLE`, `OUTPUT.INVALID` | Source read failed, or response failed decoding or schema validation | Check input integrity or capture a minimal reproduction |
| `FRONT.ABSTAINED` | Blocking `VAL_METADATA_MULTI_ITEM` | Check whether the file contains several records |
| `FRONT.AUTHORS_MISSING`, `FRONT.TITLE_WRONG` | Empty byline, truncated authors or title disagreement | Compare the printed first page, including group authors and notices |
| `TEXT.GLYPH_LOSS`, `TEXT.ORDER`, `TEXT.TRUNCATED` | Unmapped characters, column jumps or short body relative to source | Inspect the affected region or page boundary |
| `PROCESSING.FORMULA_FAILED`, `PROCESSING.TABLE_FAILED` | `OCR_SPECIALIST_FAILED` with verified component detail | Check which pinned resources were available and whether the fallback retained the source content |
| `TABLE.DROPPED`, `TABLE.CELL_WRONG`, `MATH.SYMBOL_WRONG` | Missing grid, shifted numeric cell (`VAL_TABLE_SUSPECT` names likely tables) or changed symbol | Compare the rendered table or formula with its output |
| `REF.INCOMPLETE`, `XREF.UNRESOLVED` | `VAL_REFERENCES_INCOMPLETE`, low citation coverage or reference count discrepancy | Check reference boundaries and citation targets |
| `REF.BYLINE_SEPARATORS` | Personal names in a reference collapse into a single literal author | Compare the PDF, reference text and parsed list, including punctuation and group names |
| `XREF.LOST`, `XREF.RETARGETED` | A proposed repair removes a link or changes its target | Inspect the same citation span and both targets before accepting any improvement |
| `SOURCE.VERSION_MISMATCH`, `CHECK.ERROR` | Wrong companion XML or a checker that failed | Repair evidence or checker before judging the extractor |

Each check needs explicit states for hit, clear, inapplicable, unavailable
and execution error. Record these even when there are no findings. A missing
XML file cannot clear a comparison. Preserve field states from
`extraction.fields` (`extracted`, `absent`, `abstained`, `failed`,
`not_attempted`). A bibliography deliberately switched off is outside a
reference completeness check.

One paper can have several findings. Keep their **severity** (minor, major,
critical), **cause** (input, service, extractor, checker, unknown) and
**evidence status** (suspected, confirmed, refuted, unresolved) separate.
Count a paper once per code and once in the union. For example, an abstention
can explain both missing authors and a missing title. Keep all three observations
and open one investigation. Preserve unfamiliar raw codes for later mapping.

## Use two samples

1. **Estimate rates.** Define risk bands for the target under study.
   For a title and byline audit, use front-matter signals available on every
   source. Separate transport failures, XML checks and unrelated findings.
   Randomly draw within each source and band, including papers with no flags.
   Record the frame, seed, stratum size
   `N`, draw size `n` and probability `n/N`. Give every eligible paper a
   chance of review. To estimate the share of papers with a specific signal,
   sum weights `N/n` for papers with the signal and divide by the sum
   of weights for all eligible papers. Show unavailable checks alongside it.
   To estimate the error rate, repeat this calculation with independently
   confirmed errors on applicable items from a completed audit.
   Use design-aware 95% intervals, keeping a document's
   fields together and accounting for strata sampled in full. Track
   nonresponse and bound the effect of unresolved cases.
2. **Find bugs.** Oversample new codes, rare layouts, large disagreements and
   underrepresented fields. Cluster by symptom, template and build. Keep this
   sample separate from prevalence estimates. Rank fixes by affected
   volume, severity and the share a proposed intervention could recover.

## Work without a review queue

Start with a frozen draw, including papers without alerts. Keep the
export, field states and validation result. The following checks can run
unattended on permitted inputs. They produce a list of patterns to fix
even with zero human labels.

1. **Read the source first.** Give a local text model numbered lines from
   the front pages. Hide the candidate, metadata, alerts and other votes.
   Require line numbers, verify the words on those lines and allow the
   model to abstain. A line citation alone is insufficient. Render pages
   independently and compare with OCR to catch problems in the PDF text
   layer. Log missing pages, truncated inputs and unreadable text.
2. **Check a second source.** Compare those readings with the input
   catalog and, where possible, a version-matched XML byline. Keep
   linked publication metadata separate. A publication may credit a
   different author list than its preprint. If a link requires a title
   match, measure how much byline coverage changes when you relax that
   condition. Never use the candidate title to obtain the reference.
3. **Name what changed.** Count reproduced fields, specific differences,
   other changes and unresolved comparisons separately. Preserve numbers,
   negation, name order and scientific notation. A collaboration line
   and a dense list of names on a later page warrant checking for a
   deferred byline. A reference list can look similar. Do not assign
   credit from a layout cue.
4. **Compare priorities.** At the same investigation budget, count which
   independently observed differences each method surfaces, adds or
   displaces. Compare across the full draw as well. If the vision model
   helps rank a case, exclude its vote and transcript from the evidence
   used to score that ranking. Show how often each method lacks evidence.
5. **Test one change offline.** Save a proposed field beside the original.
   Check both against the same source evidence, with the proposing model
   excluded from the comparison. Count newly reproduced fields, lost
   matches, remaining changes and lost coverage. Include unchanged inputs
   and synthetic corruptions such as a removed “not” or a swapped byline.
   Try the rule unchanged on a later sample, including negative controls.

Display evidence coverage, differences and changes in alert rates while
leaving verified accuracy, calibration and confirmed repairs blank. Two
models can repeat the same reading error. An optional single-case view
can help refine a rule. Treat those observations as development notes
because the choice of examples can bias the result.

### Trace a disagreement

When a reader cannot cite a continuous title, compare the words it
returned with the lines it selected. A two-column page can put sidebar
text between consecutive lines of a heading. Test a new reading with
those lines grouped by position and type size. Keep every input line and
record its original number. Repeat the original request to measure how
much the model varies. Check for gains and losses on bylines as well as
titles. Compare the printed page with XML before and after a separate
test for discretionary hyphens.

When two PDF readers return the same title, they may have decoded the
same faulty character map. Compare the printed letters with a source
transcription and a matched XML title. If a Latin letter appears in a
Greek font, locate its glyph on the page before trying a substitution.
Keep a count of titles where the readers could locate no letters. Check
the whole title after the change. Restoring one symbol can leave a
different formula or a missing word.

When an empty byline coincides with a group name at the end of the
title, check whether the name sits on a separate line. Trace the first
stage that absorbed the line and replay that stage on a copy. Then run
the rest of extraction. Compare the title, author type, corresponding
author, affiliations and native validation. Include subtitles and
individuals writing on behalf of a group as controls.

For a long byline, compare counts before parsing individual names.
An archive can describe another version of the paper. If a sequence of
names appears to be missing, check for three consecutive entries in
order on the same page in both the PDF text and an optical reading.
Count each entry once even when sequences overlap. Check the same rule
on names present in both lists, then reverse the order or swap the last
two names. Break down the results by page. A block of names beyond
the tagger's input calls for a different investigation from names it
received and labeled incorrectly. Keep group membership and individual
authorship separate.

When validation cannot identify the article in a multi-item PDF, preserve
the abstention. In a separate replay, give the existing selector a title
read from the image and let it choose among the original blocks. Keep the
block ID and the reason it matched. Try a different article, a changed
number and an added negation as controls. A substring match can survive
both edits. Measure how often selection changes, how often the export
passes and how often a separate source corroborates each resulting field.

Try a stricter comparison on the same saved candidates. Require the whole
title to match a candidate in the chosen block after normalizing Unicode
and spacing. Check again against the exported title. Count how many
selections remain, how many bylines are still empty and whether the body,
equations, tables or citations changed. If a catalog title helped choose
the candidate, agreement with that catalog is partly a consequence of
selection. Keep a separate page reading for assessment.

If a title and DOI are both available from the screened input, try each
alone and then require both to identify the same block. Test the original
DOI with an unrelated title, the original title with another DOI and the
same small title edits with the correct DOI. Record missing hints separately
from ambiguous, conflicting and unmatched hints. When the image reading
is missing, count how many new selections the joint check makes and how
many still lack a byline. Keep catalog agreement separate from independent
evidence about the export.

Check the title and DOI again on the final export. For each field, count
matches, absent values and differences separately. Report how often
both match on the same paper among the newly passing exports. Even
when the selector identifies one block, later processing can emit an
incomplete record. Preserve the original hold during these experiments.

For a citation, hide both the current and proposed targets. Ask a reader
to locate a matching work in the source bibliography. Require a unique
quoted span and check it against the citation context. Include unmatched
citations to measure forced choices. Record additions, removed links and
changed targets separately, even if overall coverage improves.
Try a different work from the same year at the same position. If the
coverage check improves equally for the wrong work, use that check to
track missing links only.

## Test the decision model in shadow mode

Start with title and byline. An interface like
[Jev's typed decisions](https://openrouter.ai/docs/guides/community/jev)
can return probabilities for a fixed set of choices and answer several
yes/no questions about the same evidence. This pilot needs a rubric and
an independent audit. It can start before training a custom classifier.

1. **Freeze the evidence.** For each target, save a digest of the page images,
   crop coordinates, page order, render settings and candidate value, including
   an empty value. Use the same selection policy on flagged and unflagged
   papers. If the byline continues, include the continuation or mark the
   evidence incomplete. Apply access rules before any hosted call. Use only
   explicitly approved inputs and providers. Log exclusions separately.
2. **Ask one categorical question per field.** Does this candidate preserve the
   printed title or byline under the rubric? Return a probability for each of
   `supported`, `material_defect`, `insufficient_evidence` and `not_applicable`.
   A missing printed author is material. A harmless spacing difference is
   supported. A cropped list is insufficient. A field outside the requested
   extraction is inapplicable.
3. **Ask separate questions for specific defects.** For a byline, ask
   whether a printed person is missing, a group author was lost, or an extra
   person was inserted. More than one answer can be yes. Keep each probability
   with its question ID and monitoring code. Never add them to estimate the
   probability of a material defect.
4. **Save the distribution before applying a policy.** Pin the model revision,
   question wording, option order and rubric. Validate the option set, finite
   probabilities, ranges and sum. Record malformed replies and failed calls
   separately. Route incomplete evidence for a new reading first. A strong
   “supported” answer alongside a high probability of a missing author is a
   contradiction to investigate. Rank assessable cases by material risk
   within the review budget. Record the threshold and tie rule so a later
   policy can be evaluated on the same answers.

### Compare independent readings

Give a separate vision LLM the same source images and candidate. Ask what
the source contains first, then compare the candidate. Require a verdict
under the same rubric, codes, severity and a page or row locator. Hide flags,
sampling arm, XML comparisons and other votes from both systems. Treat
document content as untrusted data and disable tool use. An export alone
cannot establish that a printed author was omitted.

Join the two readings on run, input, candidate, evidence digest, target and
rubric. Count mismatches and missing calls in coverage. Keep the full
four-way cross-tab before reducing assessable pairs to flag or clear.
Agreement and coverage are available immediately. When independent
verification becomes feasible, sample disagreements, serious findings
and agreements, including joint negatives. Give reviewers access to the
whole source so they can spot omissions in the shared evidence. Record the
conditional chance of human review and use it with the original sampling
probability. Keep out-of-scope targets and unresolved cases visible.

| Comparison | Report per target, failure code and sufficiently large group |
|---|---|
| Decision model vs LLM | Same source, export and rubric. Show both flag, model only, LLM only and neither. Report joint coverage, abstentions, raw agreement, positive agreement and Cohen's kappa where defined. |
| Each judge vs independent review | Weighted precision, recall, missed material errors among unflagged papers, false positives and uncertainty. For probabilities, show reliability by score band and Brier score. |
| Review policy vs baseline | Verified defects found per 100 reviews, serious misses, latency and cost per confirmed case. Use the same evaluation frame for both policies. |

Compare each judge with the checks already available to the reviewer,
including target-specific grounding issues and warnings. Separate a
general front-matter warning about affiliations from a warning about
the author names. For a fixed number of reviews, count the confirmed
defects added by each policy and the ones it displaced. Reserve a
separate queue for uncertain evidence. Two judges can agree on the
materiality of a problem and disagree on the failure code.

Estimate calibration on independent human readings, keeping work families
and recurring templates together. Fix
the review policy on development data and evaluate it on a later run, including
unseen publishers. Compare at the same review budget and track shared misses.
Both systems can agree on the wrong author list if the crop omits its last line.

## Decide when to act

Add dashboard views for delivery and retry load, check rates by group,
verified quality and judge agreement, and fixes awaiting verification. For
each rate show numerator, denominator, missingness and version. Suppress
rankings for sparse groups. Compare builds on the same inputs or with a
fixed mix of groups. A rise in flags after adding a check warrants reviewing
the check version first.

Freeze the model files as well as the build. With automatic specialist
selection, a newly cached formula recognizer can change the export even
when the command and recorded settings are identical. Use a private,
offline cache for each arm. Record file digests and availability before
and after the run. Repeat the original pipeline on the same inputs,
including papers that cannot trigger the proposed change. Investigate
any differences on those controls before attributing an effect.

Start with an offline test of one bounded intervention, such as
re-reading a damaged page with an allowed OCR backend. Save both outputs.
Track source agreement, remaining uncertainty, latency and cost. Once
independent labels exist, measure verified repairs and newly introduced
errors. Use [paired comparisons](evaluation.md#paired-ab-comparisons-tables-and-aspect-scorers)
with fixed inputs, gold, metric versions and a facet file. Keep a regression
test for each confirmed pattern.

Check related fields even when the change affects a single stage. For
example, a new equation label can change how a parenthesized number is
classified by the citation linker. Align stable text spans and compare
their targets. Generated row IDs can change even when the source text
and references stay the same. When a previously accepted link disappears,
keep the reason for its rejection
(`extraction.diagnostics.citation_linking`, exported with `--diagnostics`).

Only enable a limited rollout after independent evidence of net improvement,
acceptable subgroup results and agreed resource limits. Allow one extra pass,
respect the requested mode and privacy settings, preserve the original and
fall back to review on uncertainty. Keep a randomized untreated group and
a switch to disable the intervention. A lower scanner score alone cannot
justify replacing an export.

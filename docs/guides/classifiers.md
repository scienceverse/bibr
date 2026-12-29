# Classifiers

bibr combines alias rules, local classifiers, and, in runs with an LLM (`--llm` or
`--xl`), LLM fallbacks for section types, paper types, OECD domains, and citation
linking. Standard mode, the default, makes no LLM call: where this page names the LLM,
it stops at the local classifier (section threshold `0.5`) or uses rules instead
(citations). Multi-study heading
scopes keep repeated Methods and Results sections attached to the right study.

## Section classifier

**Module:** `bibr/structure/section_classifier.py`

The section classifier maps paper section headers to canonical IMRaD+ categories. It uses a three-tier cascade:

### Tier 1: Lookup-based matching

First, headers are matched against a dictionary of known aliases (`CANONICAL_SECTION_ALIASES` in `paper_contents.py`). This handles common headers like "Introduction", "Methods", "Results", etc.

- **Exact match** -- normalized header text matches an alias directly (confidence: 1.0), bypassing both later tiers
- **Substring match** -- a trusted alias appears as a word-boundary substring of the header (confidence: 0.95), also bypassing both later tiers
- A generic alias hit that isn't trusted is kept as a low-confidence prior, used only if both later tiers return `unknown`

A substring hit is trusted when the aliases of its type cover at least 60% of
the normalized heading (lowercase, digits and dots removed). The table also
holds the printed part names of research papers in other languages, among them
Russian, Ukrainian, Polish, Czech, German, Dutch, French, Spanish, Portuguese,
Italian, Indonesian, Turkish, Chinese, Japanese, Korean and Arabic, with the
longer forms some journals print whole ("Материалы и методы исследования",
"Resultados e discussão", "Fazit für die Praxis"), since a short part name
inside them covers too little of the heading to be trusted. Results merged
with discussion is `results`; conclusions are `discussion`. The same labels
inside a structured abstract that a keywords line, a numbered heading or an
introduction closes are typed `abstract`.

### Tier 2: Trained classifier

For lookup misses, headers route through a trained mmBERT-small two-head model
(`ML_SECTION_CLASSIFIER_MODEL_ID`, default `scienceverse/bibr-section-classifier-v7-mmbert-small`).
It predicts the canonical type and whether the heading is top-level, using
relative position and neighboring headings. Predictions below
`ML_SECTION_CLASSIFIER_MIN_CONFIDENCE` collapse to `unknown`. Left unset, the
threshold is `0.9` while `ML_SECTION_CLASSIFIER_LLM_ESCALATION` is on, so the
LLM types the headers the model is less sure of, and `0.5` when escalation is
off, where a collapsed header stays `unknown`. A value you set applies either way.
If the model is disabled or unavailable, the pipeline uses the LLM path.
Classifier load and inference failures are recorded as degraded operation;
`ML_CLASSIFIERS_REQUIRED=true` makes configured classifier availability a
requirement instead. A required classifier that fails to load fails every file
with `classifier_required_failed`, flagged as an outage (`ChewFailure.outage`),
so a resumed `bibr batch` runs those papers again. The failure is kept for the
pipeline's lifetime, so later chunks fail before rendering or OCR.

### Tier 3: LLM-based classification

Headers that remain `unknown` and eligible for escalation (when `ML_SECTION_CLASSIFIER_LLM_ESCALATION` is on, the default) or that skip Tier 2 entirely are sent to the configured LLM provider in a batch. The LLM returns one of the canonical section values for each header (confidence: 0.85). Results are validated against the known section types. Ambiguous headings can include body-text snippets and study-scope context.

The export records each section's `score` and `source` in
`extraction.diagnostics.section_classification`, keyed by `section_id`, so
consumers can distinguish model, lookup, LLM, and later hierarchy decisions. With `no_llm=True`, heading classification
uses the lookup-only path.

Some sections have no printed heading: an abstract or introduction found by its
position, an abstract found by the words of `metadata.abstract` (source
`abstract_text`), a section named after a layout region, and a statement split off the
paragraph or section it was printed in. Their `section[].header` is bibr's own
wording ("Abstract", "Introduction", "Acknowledgments", "Author contributions")
or the label the statement opens with ("Funding"), and their row in
`extraction.diagnostics.section_classification` carries `header_supplied: true`.
The key is absent for a printed heading. To list the headings a paper prints,
leave out the sections whose row has it.

### Canonical section types

| Type | Value | Examples |
|---|---|---|
| Title | `title` | Paper title (root/level-0 heading) |
| Abstract | `abstract` | Abstract, Summary, Executive Summary, Statement of Relevance |
| Introduction | `intro` | Introduction, Background, Related Work, Literature Review |
| Methods | `method` | Methods, Materials and Methods, Study Design, Participants |
| Results | `results` | Results, Findings, Experimental Results |
| Discussion | `discussion` | Discussion, General Discussion, Limitations, Conclusion |
| References | `references` | References, Bibliography, Works Cited |
| Acknowledgment | `acknowledgment` | Acknowledgments, Acknowledgements |
| Author Contributions | `author_contributions` | Author Contributions, CRediT Authorship Contribution Statement |
| Conflict of Interest | `coi` | Conflict of Interest, Competing Interests, Declaration of Interest |
| Ethics | `ethics` | Ethics Statement, IRB Approval, Informed Consent |
| Funding | `funding` | Funding, Financial Support |
| Keywords | `keywords` | Keywords |
| Endnote | `endnote` | Supplementary Material(s), Supplementary Information, Supporting Information, Extended Data, Publisher's Note; also printed Notes, Endnotes and Footnotes headings, and labels such as Correspondence, Author details or ORCID iDs |
| Appendix | `appendix` | Appendix, Appendices, Appendix A |
| Data Availability | `data_availability` | Data Availability, Code Availability, Reproducibility Statement |
| Unknown | `unknown` | (fallback for unrecognized headers; also headings that name no section type: cover-sheet labels, grouping headings such as Declarations, and printed Tables/Figures headings whose items live in their own tables) |

The two back-matter types that are neither a statement nor the reference list have one definition each. `endnote` is end matter around the article: the heading over a pointer to the supplementary material, under any wording, and publisher's notes. `appendix` is an appendix, content printed after the article's last part. Footnotes, figures, and tables live in their own top-level tables (`footnote`, `figure`, `table`), so their synthetic sections are not emitted in `section[]`.

### IMRaD enforcement

After classification, `enforce_imrad_order()` deduplicates sections that should only appear once. Most section types are **repeatable** -- real papers often have multiple subsections with the same classification.

Only two types are **unique**:

- **Abstract** -- a paper has one abstract
- **References** -- a paper has one bibliography

For duplicate Abstract or References sections, the highest-trust
`classification_source` wins; document order breaks ties. Other candidates
are reset to `unknown` with `classification_source="imrad_dedup"`. A later
clean alias heading can therefore supersede an earlier weak classification.
Deduplication is global, including across study scopes. Every other canonical
type is allowed to repeat, and section order is not forced into IMRaD order.

### Reviews and commentaries

A review or commentary argues rather than reports, and the classifier types
each heading alone, so it reads many topical headings as introduction,
methods or results. Once the paper type is known, the guessed introduction,
methods and results sections after the first introduction of such a paper
become `discussion` (source `positional`), as the convention for a paper with
no methods or results part has it. The subsections of the introduction stay
introduction, and so does a heading that names its own part ("Historical
background", "Theoretical framework"). The setting
`PIPELINE_NON_IMRAD_BODY_AS_DISCUSSION` controls this rule (`true` by default;
set it to `false` to switch the rule off).

The paper type is a guess too, so the rule leaves a paper alone when it prints
a methods or results part: a heading typed from its own words ("Methods",
"Participants", "Материалы и методы"), or a guess on a heading that names the
part ("Data and methods", "Main findings") or is a methods subsection name
("Data", "Sample", "Study area"). A guess on a topical heading
("Accountability") does not count. Systematic, scoping and umbrella reviews
and meta-analyses named in the title or abstract are left alone as well.

### Layout hints

When the layout model tags a region as abstract or reference, `PDFParser._handle_section_hint` uses that label to create or reuse an implicit section for it directly — independent of, and prior to, header-based classification. This doesn't override an existing classification score; it's how sections without a text heading (e.g. a layout-detected reference block) get a section in the first place.

## Front-role classifier

**Module:** `bibr/extract/front_role.py` (bundle loading, scoring), `bibr/extract/front_role_features.py` (the feature contract shared with the trainer), consumed by `bibr/extract/front_matter.py` and `bibr/extract/ref_locator.py`

A gradient-boosted model, on by default, scores every OCR text region with a distribution over
eleven roles: `title`, `byline`, `affiliation`, `abstract`, `keywords`, `doi_line`,
`masthead`, `heading`, `ref_header`, `body`, `other`. Its features are the region's
geometry in a page-relative frame, its font relative to the largest type on the page, and
script-independent text shape (initial density, separator counts, affiliation and
correspondence cues). It is trained from publisher JATS projected onto
cached OCR regions, so its labels are verbatim ground truth rather than an LLM's opinion.

The scores are **evidence, not decisions**. Front-matter ownership (`resolve_front_matter`)
keeps its lexical heuristics and adds the model's roles on top:

- a region the model calls a byline (probability at or above
  `ML_FRONT_ROLE_MIN_CONFIDENCE`, default `0.5`) is admitted as a byline even when the
  English byline shape or the 45-word cap rejects it (consortium bylines, separator-rich
  house styles, non-Latin scripts), including page-1 rows the section classifier mistyped;
- a model title seeds a record for scripts the uppercase test cannot read;
- affiliation and abstract roles are added the same way;
- a confident masthead (`ML_FRONT_ROLE_MASTHEAD_CONFIDENCE`, default `0.8`) cannot root a
  record unless layout labelled the region `doc_title`;
- a row the heuristics seeded as a title but the model confidently types as something else
  (`ML_FRONT_ROLE_RECORD_ROOT_CONFIDENCE`, default `0.9`) keeps the title role and loses
  only the right to root a *second* record. `Correspondence`, `A R T I C L E I N F O`,
  `CITATION` and `Key Features` all score `heading` at 1.00 and all sit above an abstract,
  which is anatomy enough to develop a record, so without the veto a correct byline
  admitted above them would cut the real title away from its own abstract. Layout's `doc_title` and a match
  against the reference parser's detected title both outrank the veto, and `1.0` disables
  it.

`RefLocator` finds most reference headings, also in other languages, by their wording. A
heading it does not know is accepted when the model scores it as `ref_header` and the
section holds at least one entry with a year.

`ML_FRONT_ROLE_MODEL_ID` defaults to `scienceverse/bibr-front-role-v2`, pinned to a commit
by `ML_FRONT_ROLE_REVISION` so a hub push cannot change front-matter output. Set the id to
null to fall back to the lexical heuristics alone, or `ML_FRONT_ROLE_ENABLED=false` to keep
a configured bundle unloaded. The bundle is a pickle-free `bibr-gbm/1` bundle
(`front_role.json` and the trees in `front_role.npz`), read with numpy alone, so the model
runs on a core install with neither torch nor scikit-learn. `scripts/export_gbm_bundle.py`
converts a trainer's joblib bundle into this form and checks that it scores rows exactly as
scikit-learn does.
Loading the default bundle is soft: when it is unavailable, bibr logs a warning and runs
on the heuristics alone. A bundle you set yourself that cannot be loaded stops the run
(`ModelOverrideError`). Resolutions influenced by the model carry the `front_role_model` reason
flag, and every candidate records the roles the model contributed (`model_roles`) with its
top scores (`model_scores`). Native DOCX/JATS/HTML inputs have no OCR regions and are never
scored.

## Paper type classifier

**Module:** `bibr/structure/paper_classifier.py` (taxonomy constants), `bibr/extract/core_metadata.py` (LLM classification, via `CoreMetadataExtractor`; `bibr/extract/extractor.py` delegates to it)

The default `scienceverse/bibr-paper-classifier` model is a multilingual,
hierarchical multitask classifier with a `jhu-clsp/mmBERT-small` encoder
(512-token context, task-specific multi-layer attention pooling, row-wise INT8
token-embedding ONNX bundle). For v2 bundles (`doc_context_v2`), it reads the
resolved title, page-1 article-type banner, journal, keywords, bucketed
document structure stats, section headings, abstract, and (when an abstract is
absent or short) opening body excerpt; legacy `title_abstract_v1` bundles
remain supported. `ML_PAPER_CLASSIFIER_MODEL_ID` selects the model, and
`ML_PAPER_CLASSIFIER_REVISION` pins its revision. See the
[model card](https://huggingface.co/scienceverse/bibr-paper-classifier/blob/4b137b2203d1f5d7d84fcf3bb2f8b50dbfae3596/README.md)
for training data, calibration temperatures, and multi-domain/multilingual
evaluation details.

When the paper-type confidence falls below
`ML_PAPER_CLASSIFIER_MIN_CONFIDENCE` (default `0.5`), the pipeline can ask the
LLM paper-type labeler to resolve it. This escalation is controlled by
`ML_PAPER_CLASSIFIER_LLM_ESCALATION` (default `true`). If no model result is
available, core metadata extraction falls back to LLM classification of
paper type and OECD domains. The exported `paper_type_confidence` records
the model or escalation confidence when available.

The output supports these types; notice labels are also handled by title
guards during core metadata extraction:

| Type | Description |
|---|---|
| `empirical` | Original research with data collection/analysis |
| `review` | Systematic review, literature review, scoping review |
| `meta_analysis` | Quantitative synthesis of multiple studies |
| `case_study` | Case study, case report, case series |
| `commentary` | Commentary, editorial, opinion piece |
| `corrigendum` | Notice amending a previously published article |
| `erratum` | Notice amending a previously published article |
| `retraction` | Notice withdrawing a previously published article |

The default v2 model's paper-type head natively predicts all 8 canonical types,
including `corrigendum`, `erratum`, and `retraction`. The title guard remains
active during core metadata extraction as a precision safeguard for explicit
correction and retraction notices (mapping titles such as `Corrigendum: ...`
and `Correction to ...` to `corrigendum` and suppressing fabricated fields).

Unrecognized or uncertain values are coerced to `null` when the type cannot be determined, rather than an `unknown` sentinel.

## OECD domain classifier

**Module:** `bibr/structure/paper_classifier.py` (taxonomy constants), `bibr/extract/core_metadata.py` (LLM classification, via `CoreMetadataExtractor`; `bibr/extract/extractor.py` delegates to it)

The same multitask classifier predicts the broad domain and subdomain in
bibr's [OECD Frascati Manual](https://www.oecd.org/en/publications/frascati-manual-2015_9789264239012-en.html)
taxonomy. On the trained-model path, OECD labels are not sent to an LLM for
confidence escalation. For v2 bundles (`constrain_l2=true`), L2 decoding is
strictly constrained to children of the predicted L1 parent using calibrated
joint probability `P(L1, L2) = P(L1) * P(L2 | L1)`, preventing cross-domain
taxonomy violations. Optional `ML_PAPER_CLASSIFIER_L1_MIN_CONFIDENCE` (default
`0.0`, disabled) abstains on both L1 and L2 when L1 confidence falls below the
gate; a subdomain below `ML_PAPER_CLASSIFIER_L2_MIN_CONFIDENCE` (default `0.5`)
is exported as `null` (`0.0` disables the gate). `oecd_confidence` records the
calibrated L1 confidence.

### Level 1: Broad domain (6 categories)

| Domain |
|---|
| Natural Sciences |
| Engineering and Technology |
| Medical and Health Sciences |
| Agricultural and Veterinary Sciences |
| Social Sciences |
| Humanities and the Arts |

### Level 2: Subdomain

Each L1 domain has 4-10 subcategories. For example, "Social Sciences" includes: Psychology and Cognitive Sciences, Economics and Business, Education, Sociology, Law, Political Science, Social and Economic Geography, Media and Communications.

The default v2 model covers all 36 of the 36 OECD Frascati subdomains,
including Environmental Biotechnology, Industrial Biotechnology,
Nano-technology, and Agricultural Biotechnology.

When the trained classifier is disabled or unavailable, the LLM fallback
returns both L1 and L2. Its labels are canonicalized against the taxonomy;
a recognized L2 also determines its parent L1. Native formats that already
provide structured metadata can bypass the core extraction/classification
path entirely.

## Multi-study hierarchy

**Module:** `bibr/structure/section_tree.py`

Headings such as `Study 1`, `Study II`, and `Experiment A` establish scopes
before classification. A combined heading such as `Study 2: Methods` can
supply both a study marker and a section label. Hierarchy reconstruction
uses numbering, classifier top-level predictions, and scoped IMRaD anchors
to keep one study's sections from becoming children of another study.

## Citation linking

**Module:** `bibr/structure/citation_linker.py`

The citation linker detects inline citations in text and resolves them to bibliography entries. It uses a 3-tier hybrid approach:

### Tier 1: Numeric citations
Bracket citations `[1]`, `[3-5]`, `[1, 2, 3]` and superscript citations
`^{3}`, `^{15,16}` are detected and checked against bibliography IDs.
Parenthesized numeric and flattened superscript styles have additional
document-style and local-context guards to avoid treating equations,
measurements, and ordinary digits as citations.

Numbers in parentheses are citations only in a paper that cites this way: at least
three sentences must hold a number that can hardly mean anything else, and the
reference list must print its numbers. Once that is shown, doubtful numbers count
as well: behind a name that ends in a digit (`CRISPR-Cas9 (47)`), next to words in one
bracket (`(PHQ-9; 58)`), and in captions and notes. The steps of a scale (`(1–5)`),
degrees of freedom, ranges of values, equation numbers and the numbers of a list stay
out.

Each place where the text cites a work gives a row, so a sentence that cites it twice
has two rows in `xref`.

### Tier 2: Author-year citations
Parenthetical `(Smith, 2020)` and narrative `Smith (2020)` citation patterns are detected via regex and fuzzy-matched against reference author/year fields.

In Standard mode, where no LLM follows, rules read more forms. A group of works that
runs over several rows, or whose bracket is never closed, is put together first. A work
is found by its second author, by the letter behind its year, by initials, or by the
short form of an organisation. A work of several authors that the list gives one year
earlier or later is linked if no other citation names it by the year in the list. Where
two works fit equally well, neither is linked.

### Tier 3: LLM fallback
Remaining ambiguous or unresolved citation candidates are sent to the LLM for resolution against the reference list.

Resolved citations are stored as `PaperXref` objects with `xref_type="bib"`.
With `--diagnostics`, the exported `extraction.diagnostics.citation_linking` receipt records
candidate spans, evidence, accepted/rejected decisions, and coverage; this makes unresolved citations
visible alongside the successful `xref` rows. Rejected numeric candidates
do not automatically become LLM requests.

A candidate's `start` and `end` are offsets into the exported `text[].text`
of its sentence, like the `xref` spans, and follow the text cleaning that
runs after linking. A citation the exported sentence no longer prints, such
as a superscript marker removed from the text, has an empty span (`start`
equals `end`) at about the place it stood; its `raw` keeps the printed form.
A `flattened-superscript` candidate, whose `raw` is bare digits, points at
digits glued to a word as the tier read them ("CD4", "cells2,3"), never at
the same digits inside a number or another citation.

`refs="off"` skips reference extraction, so there is nothing that a citation could be
linked to; a run with an LLM still sends it the citations. `no_llm=True` skips citation linking as part of its reduced
post-processing path.

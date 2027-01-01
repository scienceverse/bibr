# Known limitations

Last updated: 2027-01-01

bibr is alpha software. It already exports rich paper structure, metadata,
references, cross-references, tables, figures, equations, and provenance fields,
but not every exported field has the same level of empirical validation.

This file is deliberately conservative. A capability listed here may work well
on many papers, but it should not yet be treated as fully verified across the
range of scholarly publishing.

## Where bibr is strong, and where it isn't

We rate each part of bibr on two things: **how well it works** on the papers we
tested, and **how we know**, meaning how strong that evidence is.

Many results come from development sets: papers we looked at while building
bibr. That flatters bibr. Two tests used papers that we kept out of development:

- bibr 0.10.0 read [300 new papers](#on-300-new-papers) from November and December
  2026.
- An earlier build read 300 papers from July to October 2026. Those papers, their
  answer key and the scores are now public as the
  [bibr JATS benchmark](https://github.com/scienceverse/bibr-jats-eval), so new
  scores on them no longer count as sealed.

Every result has a date, because bibr changes every week.

**How well it works**

- 🟢 **Strong**: right on nearly every paper we tested (about 9 in 10 or better)
- 🟡 **Good**: right on most papers, with known weak spots
- 🟠 **Fair**: useful, but check what it gives you
- 🔴 **Weak**: often wrong or missing, so treat it as a first draft
- ⚪ **Not measured**: bibr exports it, but we have no answer key for it yet

**How we know**

- **New papers**: scored once, on the 300 papers from November and December 2026.
- **Sealed test**: scored on other papers that were kept out of development.
- **Answer key**: scored against a labelled answer key. Our answer keys were
  transcribed from the PDFs by language models (Claude and Gemini) and
  spot-checked by people, not checked line by line.
- **Spot checks**: a small sample checked by hand.
- **None yet**: no systematic measurement.

### Standard mode, the default

**Standard mode** uses local models only, with no language model and no API key.
We checked bibr 0.10.0 twice on born-digital PDFs: on new papers, which show how
well it reads a paper it has never seen, and on the papers of the release check,
which show whether a version got worse.

#### On 300 new papers

These open-access papers were published between 26 November and 21 December 2026.
200 are about psychology, psychiatry, education or behaviour, and 100 are from other
fields, mostly medicine and biology. We drew them at random from Europe PMC, with a
limit per journal and without corrections, editorials, letters and case reports.
bibr was not tuned on them. We scored them once, on 24 December 2026, against the
publishers' own XML.

| Measure | Papers | GROBID 0.9.1 | Standard | `--xl` (4B) | Standard: psychology | Standard: other fields |
|---|---:|---:|---:|---:|---:|---:|
| Papers that pass: title, DOI, author names and reference list all clear their thresholds | 300 | 54.0 | 98.0 | 98.3 | 98.5 | 97.0 |
| Title, share right | 300 | 92.3 | 99.0 | 99.3 | 99.5 | 98.0 |
| DOI, share right | 300 | 97.7 | 99.7 | 99.7 | 100.0 | 99.0 |
| Author names, F1 | 300 | 86.7 | 98.9 | 99.3 | 98.9 | 99.0 |
| Affiliations, exactly right | 299 | 73.4 | 86.3 | 88.3 | 89.5 | 80.1 |
| Corresponding author, share right | 293 | 50.9 | 91.8 | 96.6 | 92.3 | 90.8 |
| Abstract, text overlap (ROUGE-L) | 296 | 90.1 | 95.8 | 95.9 | 96.5 | 94.4 |
| Reference list, F1 | 300 | 97.0 | 99.6 | 99.6 | 99.6 | 99.8 |
| In-text citations, linked to the right reference | 300 | 84.9 / 97.2 | 95.9 / 98.0 | 96.1 / 97.9 | 95.4 / 98.4 | 96.9 / 97.2 |
| Section headings | 300 | 89.3 / 86.1 | 93.7 / 85.6 | 93.5 / 84.5 | 94.2 / 85.7 | 92.6 / 85.3 |
| Text of the paragraphs, share found | 300 | 97.1 | 99.0 | 99.0 | 99.1 | 98.8 |
| p-values in the text | 209 | 97.9 / 97.2 | 99.0 / 99.6 | 99.0 / 97.7 | 98.8 / 99.7 | 99.3 / 99.5 |
| Test statistics in the text, like t(23) = 2.45 | 37 | 96.6 / 88.4 | 96.6 / 93.1 | 98.1 / 92.1 | 95.3 / 90.7 | 100.0 / 100.0 |
| Tables | 263 | 73.2 / 100.0 | 98.1 / 92.7 | 97.7 / 85.6 | 98.7 / 92.8 | 96.2 / 92.3 |
| Numbers in tables | 250 | 61.1 / 98.2 | 97.9 / 97.7 | 98.1 / 93.2 | 98.8 / 97.4 | 95.5 / 98.9 |
| Numbers in tables, under the right column name | 244 | 51.4 / 82.9 | 92.7 / 92.2 | 94.7 / 90.1 | 92.9 / 91.1 | 92.2 / 95.5 |
| p-values in tables | 118 | 64.5 / 87.5 | 96.6 / 96.1 | 98.3 / 92.5 | 96.6 / 96.0 | 96.7 / 96.7 |
| Web links | 115 | 93.3 / 91.2 | 97.1 / 94.4 | 97.1 / 93.2 | 96.9 / 94.6 | 97.6 / 94.2 |
| Data availability statement, share found | 257 | 92.2 | 95.3 | 95.7 | 94.8 | 96.4 |
| Conflict of interest statement, share found | 297 | 76.4 | 96.3 | 96.3 | 94.9 | 99.0 |
| Funding statement, share found | 264 | 92.4 | 96.2 | 96.6 | 95.6 | 97.5 |
| Ethics statement, share found | 208 | 69.2 | 90.4 | 90.9 | 89.3 | 93.2 |

All scores are percentages. In a cell with two numbers, the first is the share of
the items in the publisher's XML that were found, and the second the share of the
given items that are in the XML, both over all papers together. Title, DOI,
corresponding author and the statements are shares of papers; a statement counts as
found when at least half of its text is there. The other scores are averages over the
papers. F1 counts missing and extra items alike. The
[next section](#on-the-papers-of-the-release-check) says when a paper passes.

These averages tell you what to expect over many papers. For a single paper, the
share of papers without any mistake says more:

| No mistake in the paper (% of papers) | Papers | GROBID 0.9.1 | Standard | `--xl` (4B) |
|---|---:|---:|---:|---:|
| DOI | 300 | 97.7 | 99.7 | 99.7 |
| Title | 300 | 92.3 | 99.0 | 99.3 |
| Author names | 300 | 49.7 | 98.3 | 98.7 |
| Abstract (at least 95% the same) | 296 | 73.3 | 92.2 | 90.9 |
| p-values in the text | 210 | 84.3 | 91.9 | 85.2 |
| Reference list | 300 | 46.7 | 90.0 | 90.3 |
| Web links | 117 | 79.5 | 88.9 | 86.3 |
| p-values in tables | 123 | 37.4 | 88.6 | 89.4 |
| Affiliations | 299 | 41.5 | 79.3 | 80.6 |
| Numbers in tables | 254 | 17.3 | 63.4 | 57.9 |
| Numbers in tables, under the right column name | 252 | 11.1 | 52.4 | 52.8 |
| In-text citations | 300 | 20.0 | 45.7 | 46.3 |
| Title, DOI, author names and reference list together | 300 | 23.0 | 87.7 | 88.3 |

A missing or extra item counts as a mistake here. For the reference list, details inside
a reference do not count: the title, the year and all surnames of every reference were
right as well in 191 of the 300 papers in standard mode, and in 56 with GROBID.

- **What to check.** bibr is good enough to find, sort and screen papers without
  checking each one. Look a single value up in the paper before you rely on it, above
  all a number from a table, an affiliation, or a claim that a reference is never
  cited.
- **Rows of tables.** The tables above do not test whether a number stands in the
  right row. In a separate count, 93% of the numbers in standard mode had the right
  neighbour in their row, and 97% with `--ocr` and `--xl`. About half of the papers
  with tables had at least one number in the wrong row or under a wrong column name; with
  `--ocr` or `--xl` it was a little over a third.
- **Tables with AE3-TL (included in 0.10.0).** The numbers above were measured on 24 December
  2026 before Standard mode switched to the AE3-TL table model for the 0.10.0 release. On the
  same 300 papers, 96% of the numbers then have the right neighbour, and 13% of the tables have
  a number in the wrong row, or a wrong row or column name (down from 26%). We also used these
  papers to improve the new version, but the gain holds: in 300 other papers from July to
  October 2026, the share fell from 24% to 14%.
  In 2 to 5% more of the tables, only a number reads differently than in the publisher's
  version. Two numbers from neighbouring rows can still end up in one cell.
- **Which mode?** For born-digital PDFs, start with standard mode. `--ocr` and
  `--xl` keep the rows and column names of tables together better, and `--xl` is
  better at corresponding authors and affiliations. Scans need `--ocr` or `--xl`.
- **Figures with `--ocr` and `--xl`.** These modes also read numbers printed in
  figures, such as forest plots, and give them as tables without a number. The XML has
  figures only as pictures, so those numbers and p-values count as wrong in the tables
  above. Without such tables, 99% of the numbers in tables are right with `--ocr` and
  `--xl`, and 98% in standard mode. p-values from figures can also turn up in the text,
  as footnotes, so more papers have a mistake there.
- **GROBID** ran as its full image, without consolidation (its look-up in Crossref).
  It passed 3 of the 52 Frontiers papers, because it lists the handling editor and
  reviewers as authors. Without those papers it passed 159 of 248 (64.1%), and bibr
  242 (97.6%). With editors and reviewers taken out of its author lists, GROBID would
  pass 200 of the 300 (66.7%). Our script is unfair to GROBID on conflicts of interest:
  it also counts the section that follows, and with the statement's own section alone
  GROBID has about 90%. GROBID has no field for ethics statements. It does not say
  which rows of a table are headers either, so its tables got the number of header
  rows that suits it best.
- **The answer key** has mistakes too, and some scores are lower than they should be.
  All test statistics that count as wrong in standard mode are from one paper whose XML
  writes t(31) in another way than the page. In 9 papers the XML counts boxes such as
  "Highlights" as abstract; measured against the abstract alone, bibr has 98.2 and
  GROBID 88.2. Most headings that count as wrong are labels that the page prints, such
  as "Funding" or "Open Access". When a language model read 112 other papers from
  images of their pages, it agreed with their XML on all titles and author names and
  on 99.5% of the numbers in tables. No person has checked that reading.
- **What this does not show:** All of these papers are recent and open access, and
  all but one are in English; that one, in Korean, did not pass in any mode. The test
  statistics of the other fields come from three papers. All results are from one Linux
  computer with an NVIDIA GPU. On Windows and macOS, `--ocr` and `--xl` use other
  programs and partly other models. Older papers, other languages and other journals
  can score lower.
- **One mishap:** about an hour before the last change to the program, a search for a
  spelling fault showed us about ten words that bibr 0.9.5 had read in five of these
  papers, and one or two words from a few others. The fault was known from two other
  papers. Its repair is part of 0.10.0 and also helps these five. Without them, no
  score in the first table changes by more than 2.3 points.

#### On the papers of the release check

These papers were used while bibr was developed, and some fixes were written
from them, so new papers can score lower. The scores are from 30 December 2026, on a
CPU, with scorer version 9.

| Measure | 120 development papers: bibr | 300 public JATS papers: bibr | Same 300 papers: GROBID 0.9.1 |
|---|---|---|---|
| Papers that pass: title, DOI, author names and reference list all clear their thresholds | 112 (93.3%) | 300 (100.0%) | 198 (66.0%) |
| Title, share right (small differences allowed) | 0.992 (119) | 1.000 (300) | 0.910 |
| DOI, share right | 0.990 (105) | 1.000 (300) | 0.983 |
| Author full names, F1 | 0.996 (119) | 1.000 (300) | 0.905 |
| Abstract, text overlap (ROUGE-L) | 0.956 (113) | 0.994 (300) | 0.874 |
| Reference list, F1 | 0.981 (120) | 0.997 (300) | 0.976 |
| Journal name of a reference, share right | 0.945 (117) | 0.987 (300) | 0.962 |
| Pages of a reference, share right | 0.976 (115) | 0.996 (300) | 0.918 |
| Author–affiliation pairs, F1 (a partly matching affiliation counts) | 0.931 (118) | Not scored | Not scored |
| Corresponding author, share right | No answer key | 0.990 (289) | 0.616 |
| In-text citations of references, F1 (strict scorer v9) | 0.776 (118) | No answer key | No answer key |
| Links to tables, F1 (strict scorer v9) | 0.822 (79) | No answer key | No answer key |
| Links to figures, F1 (strict scorer v9) | 0.733 (75) | No answer key | No answer key |

Below the first row, each score is an average over the number of papers in
brackets; GROBID was scored on the same papers as bibr (with scorer version 8). A paper passes when the
title matches (ignoring case and punctuation; a title cut short still counts if
at least 70% of it is there), the DOI is exact, author full-name F1 is at least
0.9 and reference F1 is at least 0.8, each where the answer key has the field.
If the whole affiliation has to be the same, the exact author–affiliation pair F1 is 0.848
(and exact affiliation string F1 is 0.882; table structure TEDS is 0.898).

- The 120 development papers come from many fields, were published from 2015 to
  2025 and are mostly in English. Language models transcribed their answer keys
  from the PDFs; for affiliations, in-text citations and links, 62 of the 120
  keys come from the publishers' own XML. For one paper bibr returned no title,
  authors or abstract. It counts as failed and is left out of those three
  averages.
- The 300 papers are the
  [bibr JATS benchmark](https://github.com/scienceverse/bibr-jats-eval), scored
  against the publishers' own XML. The sealed test in the next table used the
  same papers, with an earlier build and an older scorer that counted references
  left empty in the answer key as missed.
- In an earlier release check (before the late-December front-matter and model
  updates), XL mode with bibr extract 4B passed 109 of the 120 and 298 of the 300.
- GROBID's output is its stored run of 24 November 2026, without consolidation,
  converted and scored again with the same scorer and answer key as bibr. GROBID
  passed none of the 34 Frontiers in Psychology papers, because it lists the
  handling editor and reviewers as authors. Without those papers it passed 198
  of 266, and bibr all 266.
- GROBID is faster. It read the 300 new papers in 14 minutes on a laptop, six at a
  time. We did not time both programs on the same computer.

### Reading the paper, in XL mode and earlier builds

Results on the 300 new papers are for bibr 0.10.0 in standard mode. Unless a row
says otherwise, the other results below were measured in **XL mode**
(OCR + LLM), with a language model reading the front matter, by builds and
scorer versions older than the tables above. Do not compare numbers across the
tables.

Most of these results use Qwen3.8-27B, a large open model, to read the front
matter (title, authors, abstract and so on). The sealed whole-paper test used
bibr extract 4B, the fine-tuned model `bibr setup` picks for most GPUs. On our
development papers the smaller models score lower than the 27B; see
[Choosing an extraction model](#choosing-an-extraction-model).

| Part | What it does | Rating | How we know | Latest result |
|---|---|---|---|---|
| Whole paper | Title, DOI, author names and reference list all clear their thresholds | 🟢 Strong | New papers; sealed test, now public | 98.0% of the 300 new papers (GROBID 0.9.1: 54.0%); title, DOI and all author names right and no reference missing or extra, 87.7% (23.0%). Dec 2026. An earlier build in XL mode: 91.0% of 200 recent behavioural-science papers and 91.0% of 100 from 8 other fields, published July to October 2026 and kept out of development (GROBID 0.9.0: 61.5% and 63.0%). With bibr extract 4B, against the publishers' JATS XML checked against the PDF. Papers, answer key and per-paper scores: [bibr JATS benchmark](https://github.com/scienceverse/bibr-jats-eval). bibr's lead is in the front matter; references were roughly a tie, with GROBID slightly ahead on journal, volume and pages. The papers are English, open-access articles from selected journals, not a random sample, and GROBID failed every Frontiers paper because it lists the handling editor and reviewers as authors. On 200 social-science papers from our development sets, the 15 October build with the 4B passed 91.0% (GROBID 0.9.1: 52.5%). On 6 October, an earlier build with the 27B passed 96.0% of them, and 89.1% of 192 papers across fields (46.4%). Oct 2026 |
| Title and DOI | The paper's own title and DOI | 🟢 Strong | New papers; answer key | Title right 99.0%, DOI 99.7%, on the 300 new papers. Dec 2026. Title exactly right 98.4%, DOI 100%, on 192 papers. Oct 2026 |
| Author names | Every author's full name. The order, and where a name splits into given name and surname, are not scored | 🟢 Strong | New papers; answer key | 0.99 F1 on the 300 new papers. In 16 of them a name splits in another place than the publisher's, and in one the first author stands fifth. Dec 2026. 0.99 F1 on 192 papers. Oct 2026 |
| Abstract | The abstract text | 🟢 Strong | New papers; answer key | 0.96 text overlap (ROUGE-L) on 296 of the new papers. Dec 2026. 0.94 on 178 papers. Oct 2026 |
| Affiliations | Which institution each author belongs to | 🟡 Good | New papers; answer key | Exactly right 86% on the new papers, 88% with `--xl`. Dec 2026. Author–affiliation pairs: 0.90 F1 on 120 papers that weren't used to build this part, 0.96 on 99 that were. Oct 2026 |
| Corresponding author | Who to write to | 🟡 Good | New papers; answer key | Right in 92% of 293 new papers, 97% with `--xl`. Dec 2026. 0.807 on 643 papers in the 1,226-paper evaluation with the 0.9.3 4B revision (up from 0.505 on the earlier revision; 0.74 F1 on 300 biomedical papers in Oct 2026). See [extraction models](docs/guides/extraction-models.md). Dec 2026 |
| Reference list | Finds and splits every printed reference | 🟢 Strong | New papers; answer key | 0.996 F1 on the 300 new papers. Dec 2026. 0.96 F1 on 188 papers, 0.98 on 200. Oct 2026 |
| Reference details | Authors, title, year, DOI, journal and pages of each reference | 🟢 Strong for English reference lists | New papers; answer key; sealed test for footnote styles | Of the 16,413 references in the 300 new papers, each of these fields was right in 98.9% to 99.7%, with small differences allowed (GROBID: 85% to 96%). Dec 2026. Authors 0.98, titles 0.96, years 0.98, DOIs 0.93 on 192 papers (Oct 2026). Journal names and pages: see the standard mode table above. Footnote styles and other languages are harder: every field right on 42% of 9,728 German, Italian and English footnote references (sealed test) and 56% of 10,000 RenoBench references |
| Reference reviewer (opt-in, experimental) | A small fine-tuned model (0.8B) double-checks the parsed references. Needs a GPU server and a run with an LLM (`--llm` or `--xl`) | 🟡 Good, for the model on its own | Sealed test | Every field right on 82.6% of the sealed footnote references above (built-in parser: 42.4%), and on 68.0% of RenoBench references it never saw (55.7%). Not yet measured inside bibr. Oct 2026 |
| Scanned papers | Scans and image-only PDFs, read with bibr's own OCR | 🟡 Good | Answer key; sealed test for simulated scans, now public | With 0.10.0, 58 of 76 real scans from 1914 to 1999 pass with `--ocr`, and 60 with `--xl` and the 4B. Of 90 papers turned into image-only scans, 89 pass either way. bibr was checked on these scans before. Dec 2026. 80.0% of 80 real scans from before 2000 pass with the 15 October build and the 4B (GROBID: 23.8%). On 6 October, an earlier build with the 27B passed 82.5%, including all 8 scans with no text layer at all, where GROBID passed none. When 90 of the sealed-test papers were turned into image-only scans, bibr passed 94.4%, about the same as on the originals; GROBID can't read image-only PDFs. Slower than born-digital PDFs. Oct 2026 |
| Body text and headings | The running text, its headings and how they nest | 🟡 Good | New papers; answer key | On the 300 new papers, 94% of the headings were found, 86% of the given headings were right, and 99% of the text of the paragraphs was there. Dec 2026. Sections recovered 0.81, headings found 0.85, nesting right 0.89. Oct 2026 |
| Section types | Labels sections as introduction, methods, results and so on | 🟡 Good in English · ⚪ Not measured again in other languages | Answer key, earlier model | 88% of sections typed right on 119 papers with the classifier of bibr 0.7.1, which was weak in other languages. Since 0.9.5, bibr has a new, multilingual classifier, which has not been scored on these papers yet. Oct 2026 |
| Tables | Finds each table and its caption | 🟡 Good | New papers; answer key, not yet checked by people | On the new papers, 98% of the tables were found, and 93% of the given tables were right. 95% of the numbers in tables were found under the right column name. 96% of the captions were at least 90% the same as the publisher's. Dec 2026. An earlier test on other papers: tables found 0.92 F1, captions 0.56 similarity. Oct 2026. Cell structure in standard mode: 0.887 (TEDS) on 281 tables in 76 papers. Dec 2026 |
| Figures | Finds each figure and its caption | 🟡 Good | Answer key, not yet checked by people | Figures found: 0.88 F1. Captions 0.73 similarity. Oct 2026 |
| Equations | Equation regions and their text | ⚪ Not measured | None yet | Exported, no answer key |
| In-text citations | Links "(Smith, 2020)" to the right reference | 🟡 Good | New papers; answer key | On the 300 new papers, 96% of the citations were found, and 98% of the given ones were right. Links to tables and figures are harder: see the table of the release check above. Dec 2026 |
| URLs | Every URL printed in the paper | 🟡 Good | New papers; answer key | On the new papers, 97% of the links in the text were found, and 94% of the given ones were right. Dec 2026. 0.81 F1 on 92 papers. Oct 2026 |
| Statements | Funding, conflicts of interest, ethics approval, data availability | 🟡 Good | New papers; answer key | Found on the new papers: 95% of the data availability statements, 96% on conflicts of interest, 96% on funding and 90% on ethics. A statement counts as found when at least half of its text is there. On 111 development papers, 4 of the 22 papers without an ethics statement got one. Dec 2026 |
| Paper type | Research article, review and so on | 🟡 Good | Answer key (MEDLINE / multi-domain labels) | v2 mmBERT-small hierarchical classifier predicts all 8 paper types from document context (replaced the Jul 2026 v1 MiniLM model, which scored 0.94 macro F1 on MEDLINE). Dec 2026 |
| Research field | OECD field of science (6 L1, 36 L2) | 🟠 Fair | Rough labels only | v2 mmBERT-small hierarchical classifier predicts L1 and L1-conditioned L2 domains (replaced the Jul 2026 v1 model, ~0.68 L1 macro F1 against OpenAlex labels). Dec 2026 |
| Word files (DOCX) in standard mode | Read natively, without OCR | 🟡 Good for title, authors and abstract · 🟠 Fair for affiliations | Small sample, answers written by hand | On 30 new manuscripts from Zenodo the title was right in 25 of 29, the full author list in 20 of 24, all affiliations in 14 of 18 and the abstract in 16 of 21. Dec 2026 |
| JATS, HTML and ePub files | Read natively, without OCR | ⚪ Not measured | None yet | All our benchmarks are PDFs |

Most of these papers are in English, and most are from the social sciences.
Other languages and fields are less tested. Of the 29 non-English papers in our
model comparison, Claude Haiku 5.5 and the fine-tuned 4B each passed 2 fewer
than the 27B, and the 2B passed 4 fewer.

### Checking references against the record

| Part | What it does | Rating | How we know | Latest result |
|---|---|---|---|---|
| Crossref enrichment (opt-in) | Looks each reference up and keeps the record in `bib_match`. Corrects volumes, issues and pages where the reference prints the record's value. With `--consolidate`, it also fills in missing DOIs and other empty fields | 🟡 Good | Answer key, partial | On 630 papers it left the parsed reference list unchanged and raised correct volumes from 86% to 93% and pages from 81% to 84%. DOI precision stayed at about 96%. Most filled-in values can't be checked against our key, which only has the DOIs papers print. Sep 2026 |
| Whole-reference search (needs Crossref enrichment and a bibr resolver) | Searches with the full reference text when a title search finds nothing | 🟡 Good | Spot checks | Found a record for 106 of 923 previously unmatched references on 119 papers; a hand check of the riskiest found one wrong version. Where a match already existed, it agreed on the DOI 98.6% of the time. Oct 2026 |

### Choosing an extraction model

With `--llm` or `--xl`, a language model checks titles, authors and other
front matter. bibr's own language models are asked only for what its small model for
title pages misses; in the comparison below they still read everything.
`--xl` requests OCR as well. `bibr setup` suggests a model
for your machine. We scored the following models the same way on
252 development papers in October 2026. A paper passes when its title, DOI,
author names and reference list are all right.

| Model | Runs on | Papers passed | Compared with the 27B |
|---|---|---|---|
| Qwen3.8-27B | Your own model server on a 24 GB GPU | 223 of 252 (88.5%) | Reference |
| Claude Haiku 5.5 | Anthropic's API, with your key. Page images and text from your papers go to Anthropic. Setup offers it when there's no suitable GPU | 221 of 252 | −0.8 points |
| bibr extract 4B (Qwen3.5-4B, fine-tuned for bibr), an earlier revision | bibr's default wherever one of its builds fits: on vLLM with a Linux NVIDIA GPU of 10 GB or more; on llama.cpp on Windows, NVIDIA GPUs of 5 to 9 GB and cards older than Ampere; on Apple Silicon (experimental) | 216 of 252 | −2.8 points |
| bibr extract 2B (Qwen3.5-2B, fine-tuned for bibr), an earlier revision | Not a default on NVIDIA GPUs of 5 GB or more; on smaller ones, `--llm local` uses it. `bibr setup --advanced` offers it on vLLM from 12 GB, and its llama.cpp builds for smaller cards. Setup picks it on an Apple Silicon Mac with too little memory for the 4B | 207 of 252 | −6.3 points |

The current revisions of the 4B and the 2B were not part of this comparison. On
1,226 papers, the current 4B passed 92.0%, against 90.1% for the revision before it.

On Windows, on NVIDIA GPUs with 5 to 9 GB and on cards older than Ampere, setup
runs a compressed build of the 4B through llama.cpp, which you install yourself;
on a 10 or 11 GB card it does so too when it finds a CUDA build of llama.cpp. On
550 papers, its 8-bit build passed as many as the full model (94.7%), and its 4-bit
build 95.1%. On Apple Silicon
Macs, setup runs a Mac build of the 4B, or of the 2B on a Mac with less memory.
We have only smoke-tested these, so `bibr setup --advanced` marks them as
experimental. Haiku's result used bibr's own OCR. When setup offers
Haiku, it uses Claude for the OCR too, which we haven't scored yet. The
[extraction model guide](docs/guides/extraction-models.md) has the full
comparison, and the [configuration guide](docs/guides/configuration.md) shows
how to use another model.

**Standard mode** (the default) uses none of these models, and is not part of
this comparison; its scores are [above](#standard-mode-the-default). It needs no
GPU: it reads born-digital PDFs from their text layer
(see [the text-layer route](#the-text-layer-route-cannot-read-image-only-scans)),
and an image-only PDF needs OCR (`--ocr` or `--xl`). On 70 scanned papers of a
development set, reading the scans' own OCR text layer let a standard run read 64
instead of 5, and 38 of the 59 it added met the pass floors (title, authors,
reference matching), against 41 when the same build read them with an OCR model
and 47 for bibr 0.8.0 with an OCR model and the LLM. Under an 8 GB memory limit,
a standard batch of 60 papers peaked at 4.7 GB.

On a computer with only a CPU, scanned PDFs, and the automatic OCR that XL mode
starts, need llama.cpp (which takes [one to three minutes a page](https://bibr.org/guides/scans/#how-long-it-takes)
there), your own OCR and model server, or cloud processing. Word, JATS, HTML and ePub
files need no OCR.

**Found a paper bibr gets wrong?** Please tell us with the
[wrong-extraction form](https://github.com/scienceverse/bibr/issues/new?template=wrong-extraction.yml).
The issue tracker is public. Attach a paper only if you can share it publicly.

## Accuracy and scope

bibr will never be error-free across all papers. Its ML models can miss,
misinterpret, or invent details, and errors can propagate between pipeline
stages. These risks remain as the software matures: a larger model, more
training data, or a perfect score on one benchmark cannot guarantee correct
extraction from a new paper. Important fields still need checking against the
source.

bibr is currently optimized for social science papers in English. We are
actively working to improve support for other languages and disciplines, so
researchers beyond our original use case can benefit too. Working with a wider
range of papers also helps us find and fix problems that affect our own
research workflows. Support for a language or field should be distinguished
from evidence that extraction works reliably on it.

## Evaluation coverage is still uneven

The strongest evaluation coverage is around core bibliographic extraction:
titles, DOIs, abstracts, authors, and references. Coverage is strongest for
English social science papers and familiar publisher layouts.

Less is known about performance on:

- Non-English papers, including differences in scripts, terminology, and
  publisher conventions.
- Physics, chemistry, mathematics, engineering, computer science, humanities, law
  and other fields. Most of the papers we test on are from the social sciences. The
  100 new papers from other fields are mostly from medicine and biology.
- Papers with very dense equations, unusual table layouts, heavy appendices,
  multilingual content, non-standard reference styles, or unusually complex
  author/affiliation blocks.
- Low-quality scans, OCR-hostile PDFs, publisher proof PDFs, theses, books,
  proceedings, reports, and other non-article formats. Scanned PDFs deserve
  extra care; see the next section.

- Inputs that are not PDFs. DOCX, JATS XML, HTML, and ePub files are parsed
  natively and skip OCR, which makes them fast and cheap. JATS, HTML and ePub
  files also skip the core LLM extraction: their metadata comes from the file's
  own markup. The benchmark sets are PDF-only, so field coverage for these inputs
  is less measured.

- JATS and BITS inputs must describe one article or chapter. A publisher can
  omit identifiers, supply multiple representations of a reference, or use
  custom tags whose meaning bibr cannot infer. Check complex table spans,
  formulas, translated abstracts and unlinked citations against the XML.
  XML alone gives no page locations. A companion PDF can differ in pagination
  or content. Check each highlighted passage before quoting it, especially
  when the PDF and XML come from different versions.

- Word files. Standard mode reads the title page with a model that learned from PDF
  pages (numbers in the
  [table above](#reading-the-paper-in-xl-mode-and-earlier-builds)). Check the authors
  and affiliations, above all where degrees follow the names. A manuscript that prints
  no abstract can get its introduction as the abstract. Text that Word hides
  stays in the `text` rows, so a blinded file can still contain a hidden name.

If you use bibr in a new domain, treat the first batch as a validation run:
inspect representative JSON output manually, run `bibr inspect`, and keep an
eye on `extraction.warnings`.

## Scanned PDFs are slower and less verified

bibr can process scanned PDFs in practice, but scanned and OCR-heavy inputs are
not yet covered by the same validation work as born-digital PDFs with usable
native text.

Known caveats:

- A scanned PDF usually has to go through the full OCR path. Runtime can vary a
  lot by OCR backend, hardware, page count, image quality, and whether models
  are already warm.
- OCR output is the only text signal for scanned pages. When there is no native
  PDF text layer, downstream stages lose useful native-text cues that help with
  ordering, line boundaries, and reference segmentation.
- Reference segmentation accuracy is expected to be worse on OCR-only inputs.
  Adjacent references may be merged, long references may be split, and some
  references may be missed entirely.
- Scanned papers with skewed pages, low contrast, dense footnotes, two-column
  reference lists, or noisy page artifacts need manual spot-checking before the
  extracted `bib`, `xref`, and `bib_match` fields are trusted.

## Results can differ between processors

On a CPU, bibr runs some models with 8-bit integer (INT8) weights. Processors with
AVX-512 can differ from others in a few sentences and references: their
floating-point results have other last digits, and rounding to INT8 magnifies the
difference. We read 420 papers on a processor with AVX-512 and on one without it.
Of about 147,000 sentence breaks 313 differed, in 178 papers. Compare two versions
of bibr on the same machine.

bibr 0.9.5 also read worse on x86 processors without VNNI instructions (AMD before
Zen 4 and many Intel processors before 2021): it joined neighbouring sentences and
lost some publication years. Read a paper again if it was read there.

## The text-layer route cannot read image-only scans

By default, bibr reads each PDF from its embedded text layer (and can
automatically recover eligible searchable scans that already carry a usable
embedded OCR layer; see the last bullet below). Image-only scans have no text
layer and need OCR. This route needs no GPU or OCR server. `--no-ocr` or
`--ocr text-layer` selects this reader even with LLM checks. A saved OCR
setting may choose a different reader. Check the plan with
`bibr chew paper.pdf --dry-run`.

With `--regions` (`include_regions=true` in the API),
`extraction.regions[].read_as` records how bibr read each region.

- A line can stand in the text twice, in 3 of 246 new papers (December 2026). This
  happens where the boxes of the layout model overlap and hold two kinds of text, such
  as a note and a caption, or where one box is drawn around a whole list of references.
- A passage can be missing from the text, without a warning. In 2 of the
  [300 new papers](#on-300-new-papers), one or more paragraphs of results were lost or
  stood inside a table.
- A printed line can be missing where no box of the layout model holds it. bibr takes such
  a line up if it goes on a text next to it or is a heading. Other lines stay out, for
  example those in the margins of the page.
- Some fonts name the wrong character, and bibr does not warn about it. A minus or ±
  can come out as `�`, so `r = −0.87` becomes `r = �0.87` (14 of the new papers,
  most of it in one). In one paper every `=` became `5`, so `N = 674` reads
  `N 5 674`; in two, χ² became `c²` or `c2`; and in two a minus stands before powers
  of ten that have none (`5 × 10⁴` became `5× -104`).
- A heading printed at the start of its paragraph ("Participants. We recruited …")
  stays in the paragraph. Only the labels of statements and of the reference list
  become sections of their own.
- `text.text` and `table.contents` give superscripts as plain characters, so 10⁻¹⁰
  becomes 10−10, and a reader can take `p < 10⁻¹⁰` for `p < 10`. This concerns about
  50 p-values in 12 of the new papers. The superscript is kept in `text.formatted` and
  `table.html`, though OCR can lose it there as well.
- The local table model looks at the page and says where rows and columns are, and
  bibr puts the PDF's words into them (`table_tsr`). It can take two narrow columns
  or rows for one. When bibr uses glyph positions alone (`table_rebuilt`,
  `TEXT_LAYER_TABLE_REBUILT`), a merged cell may split or a wrapped line may
  become a new row. Check merged headers and row counts against the PDF.
- The local formula model can recover LaTeX for display equations
  (`formula_latex`). When bibr falls back to plain text (`formula_plain`,
  `TEXT_LAYER_FORMULA_TEXT`), superscripts, subscripts and fractions can
  flatten.
- Private-use glyphs, such as publisher icons and symbols a font draws without
  mapping them to text, are dropped and counted (`TEXT_LAYER_PRIVATE_USE_DROPPED`)
  in body text, references, captions and tables. In titles, headings, abstracts,
  footnotes, headers and footers they can stay in the text, uncounted. A display
  formula with such glyphs is `unread` unless the formula model recovers its LaTeX.
  A letter a font draws that way inside a word is missing from the text, so a name
  or term can be misspelt; the warning's count of glyphs next to a letter or digit
  shows where to look.
- Some PDFs draw a sign or a Greek letter with a symbol font that reports another
  character, such as `,` for `<`, `7` for `±` or `m` for `μ`. bibr corrects the
  fonts it knows, among them those of PLOS papers up to 2015. With an unknown one
  the wrong character stays in the text, and no warning says so. Compared with the
  publisher's XML, signs or units were wrong in 27 of 326 open papers from 2003 to
  2014, 19 of 301 from 2015 to 2019 and 6 of 279 from 2020 on (PLOS not counted).
  Check such values in older papers against the PDF.
- A scan needs a real OCR route. A page with no usable text layer (a scan, or
  text in a broken font encoding) stays unread (`TEXT_LAYER_PAGE_UNUSABLE`,
  `read_as: unread`), and the rest of the file is still read. A file with fewer
  than half of its text regions readable is refused as `scan_needs_ocr`.
  Use `--ocr paddle` for local OCR, `--ocr-url` for your own server or
  `--ocr anthropic` to send page images to Anthropic. See the
  [OCR options](docs/guides/configuration.md#ocr-backends).
- Many scans carry an OCR text layer of their own: invisible text over the page
  image, added by the scanner or the publisher. This route leaves it unread by
  default, because it is somebody else's OCR and is often less accurate than an
  OCR model, unless the file would otherwise be refused as `scan_needs_ocr`:
  then it reads the layer in place of refusing, when most of the layer's words
  are known words. `OCR_TEXT_LAYER_READ_OCR_LAYER=true` reads it on every scanned
  page, and `OCR_TEXT_LAYER_READ_OCR_LAYER=false` never reads it, so such a file
  is refused. Either way it reads only pages where the image covers the page, and
  names those pages in a `TEXT_LAYER_OCR_LAYER_READ` warning. A scan cropped to
  its text block, or with no such layer, is still refused. On 70 scanned papers of a development set the setting let a standard run
  read 64 instead of 5. Of the 59 it added, 38 met the pass floors (title,
  authors, reference matching), against 41 when the same build read them with an
  OCR model and 47 for bibr 0.8.0 with an OCR model and the LLM.
- Standard mode uses this route, so the
  [standard mode scores](#standard-mode-the-default) above are for it. Its accuracy
  on formulas is not measured.
- Memory. Under an 8 GB limit bibr runs batches of 3, and a standard batch of 60
  papers now finishes with swap off: it peaked at 4.7 GB, and the memory it keeps
  between papers stayed at 1.6 to 2.0 GB. Before 0.9.1 the same runs stopped after 33
  to 51 papers, because each model's onnxruntime CPU memory arena kept its largest
  allocation and the batch grew from paper to paper (see the
  [changelog](https://github.com/scienceverse/bibr/blob/main/CHANGELOG.md)).
  `ML_ONNX_CPU_ARENA_SHRINK=false` turns off post-run arena shrinkage and brings
  back that growth (`ML_ONNX_CPU_ARENA=false` disables CPU memory arenas
  altogether).
- `bibr serve` takes this route under the same rule as the command line: a standard
  server with no OCR setting, or any server started with `--ocr text-layer`. It
  answers a scanned PDF with a 422 and `error_code: scan_needs_ocr`. The route
  belongs to the server; a request cannot change it.

## `xref` is not yet a fully trusted citation graph

The top-level `xref` array records detected in-text references to bibliography
items and other document objects such as figures, tables, equations, sections,
and footnotes. This is useful for audit trails and navigation, but it is not yet
a fully verified citation graph.

Known caveats:

- Bibliography xrefs have automated checks, but their extraction-quality
  validation is less mature than that of core metadata and references.
- Non-bibliography xrefs, including figure/table/equation/section links, are
  pattern-based and have less empirical coverage than core metadata fields.
- Edge cases such as long multi-citation spans, flattened superscripts,
  footnote-heavy styles, unusual author-year punctuation, and OCR-damaged
  citation text can still be missed or linked incorrectly. A range of numbers in
  square brackets can be taken for citations, and so can a digit in the name of a gene
  or cell line (ABA2, OCI-AML3). In 161 of 298 [new papers](#on-300-new-papers), at
  least one citation was missing or wrong.
- Standard mode doesn't link a citation that fits two entries equally well, for example
  "Smith, 2020" where the list has 2020a and 2020b by the same authors.
- In Standard mode, selected unmatched author–year citations and bracket gaps are
  exported in `xref` with `target_id: null` (`EXPORT_UNMATCHED_CITATIONS` defaults to
  on in Standard mode and off with `--llm` / `--xl`). Unmatched citations outside those
  cases (and in `--llm` / `--xl` unless enabled) are still omitted, so an empty set of
  null-target `xref` rows does not prove that every in-text citation appears in the
  reference list.
- `xref.target_id` values should be treated as best-effort links. Downstream systems
  should tolerate missing links and verify important links against the source
  text or PDF.

## Tracing evidence

`bibr locate` searches extracted text. A match says where a passage occurs.
It cannot establish that the paper supports a claim. Check multiple hits,
fragments and sign or punctuation differences by hand. Normalization can
hide distinctions, and an export can already have lost a minus sign or
superscript. `bibr view` preserves validated subscript and superscript
markup where available. Tables can still have misplaced cells or missing
notes. The view's checks cover only the links and warnings in the export.

Keep the original export with its source hash and producer build. IDs can
change across runs. `bibr crop` requires the original PDF and a matching
hash in a PDF export. XML has no verified PDF geometry. A table spanning
pages has one merged grid, so inspect all pieces to find a particular row.
Text regions are approximate and the crop can fall back to the full page.

## Equation fidelity

bibr exports mathematical expressions in `equation`. Reported comparisons
such as `p < .05` have their own `stat` rows linked to the source sentence.
Extraction preserves structure where possible. It does not verify the math.

Known caveats:

- Equation detection and equation text are not yet covered by the same kind of
  broad gold evaluation as title/author/reference extraction.
- Complex multi-line equations, dense notation, alignment environments, mixed
  inline/display math, equation numbers, and formulas embedded inside tables may
  be incomplete, normalized oddly, or missed.
- Local OCR/model choices can affect equation quality. Smaller or heavily
  quantized local models may be faster or cheaper while losing table/equation
  fidelity.
- MathML in JATS and Word equations in DOCX may become plain text. An
  image-only formula may have no extractable expression.
- If equations matter for your workflow, compare `equation`, nearby `text`
  and any page information with the original document.

## Tables and figures still need task-specific checking

Tables and figures are useful for locating content and preserving extracted
captions, but they are not yet a complete substitute for human review.

Known caveats:

- Table HTML can flatten hierarchy, merged cells, nested headers, footnotes, and
  multi-page tables.
- A column name can be wrong. Where narrow headers stand close together, a word can
  end up in the name of the next column. On the [new papers](#on-300-new-papers),
  standard mode found 95% of the printed numbers under the right column name.
- Long tables, and tables printed sideways, go wrong more often. In our tests of standard
  mode, a table with 25 rows or more had a mistake twice as often as a shorter one, and a
  sideways table three times as often as an upright one.
- Standard mode names tables that are hard to read in the warning `VAL_TABLE_SUSPECT`.
  Check them first, but not only them. In our tests on 712 papers, nearly half of the
  named tables had a mistake, such as a number in the wrong row or under a wrong column
  name, and so had one in ten of the others. The warning finds about half of the tables
  with a mistake.
- A whole table can be missing. This happened in 6 of the 252 new papers with numbered
  tables in standard mode, and in 4 with `--ocr` or `--xl`. Compare the number of
  tables with the paper.
- In a scan, `Table 1` can come out as `Table I`. The links from the text to that table
  are then lost.
- About one table in eleven has no number (`label`) in standard mode, and one in seven
  with `--ocr` or `--xl`. Many of these are boxes, lists or figures, not tables.
- Figure exports preserve detected figure regions/captions, but bibr does not
  yet provide verified visual figure understanding or generated figure
  descriptions. We are looking into figure-evidence extraction, including
  high-level figure metadata and cautious chart-data reconstruction, but this is
  not available yet.
- Captions and table/figure links can be affected by OCR ordering and layout
  segmentation, especially in multi-column or publisher-specific layouts.

## Field correctness is stronger than full downstream readiness

The JSON schema validates output shape, not factual truth. A schema-valid export
can still contain a wrong DOI, a missed affiliation, a partial reference, a
misclassified paper type, or a low-confidence enrichment result.

Pay extra attention to:

- Authors of the works in the reference list (`bib_author`). Where a list prints given
  names first, the first part of a double surname can end up in the given name: 15 of
  64,263 authors in 448 papers kept for this test. A list in no usual style stays in one
  piece, in `literal`: 6 of 16,474 lists. `bib.authors` has every list as printed.
- The abstract. Where a paper prints none, as a letter or an editorial, a paragraph of the
  text can be taken for it: in 11 of 74 such papers in Standard mode.
- Author affiliations. They may be missed, merged, attached to the wrong author,
  or copied only partially when the source has dense, footnote-style, or
  publisher-specific affiliation blocks. We are actively looking into improving
  affiliation extraction. Standard mode splits an affiliation into institution,
  department, city and country with rules. They can take a research institute for
  the institution when they do not recognise the organisation above it, and they
  leave the institution empty when names run together.
- Author roles (`role` and `credit_roles`). Rules read them from the
  author-contributions statement. In 200 new papers they found 97% of the roles in the
  publisher's XML, and 98% of the roles they gave were right (45 of these papers had
  roles in their XML). An author gets no role when their initials fit two authors of the
  paper, or when the statement prints letter codes instead of words. XL mode asks its
  language model where the rules read nothing.
- Crossref enrichment and consolidation. Enrichment is opt-in (off unless
  `CROSSREF_ENRICH=true`, `--crossref`, or the API's `crossref=true` turns it
  on), and when it runs the external metadata can be missing, rate-limited,
  stale, or matched to the wrong record.
- OECD/domain and paper-type classification outside familiar evaluation
  domains.
- Funders in Standard mode (`funding`). Rules read them from the funding statement. In
  200 new papers they found 89% of the funders in the publisher's XML, and 79% of the
  grant numbers stood with the right funder (84 of these papers had funders in their
  XML). Two language models compared 133 of the statements with the result; 91 had no
  mistake. The most frequent mistakes were a programme or a project listed as a funder,
  and a funder listed twice under two names. We have repaired some of them since.
- Funding, conflicts of interest, author contribution roles, ethics statements,
  and other research-integrity fields, which are newer than the core
  bibliography metrics.
- Local/offline model configurations. The same paper can produce different
  results with different OCR, LLM, reference parsing, or quantization settings.
- References parsed with the default local parser (`--refs ner`), which trades
  some field precision for speed and zero token cost; `--refs llm` is more
  precise and sends every reference to the LLM.
- Silent fallbacks are no longer silent, but they still change results. When a
  trained section or paper-type classifier cannot load or fails, a run with an LLM
  (`--llm` or `--xl`) lets the LLM classify instead (for JATS, HTML and ePub files,
  only the sections) and records `SECTION_CLASSIFIER_DEGRADED` or
  `PAPER_CLASSIFIER_DEGRADED` in `extraction.warnings`. Standard mode has no LLM:
  headings keep the type that their wording gives, or `unknown`
  (`SECTION_CLASSIFIER_FAILED`), and `paper_type` and the OECD fields stay empty
  (`PAPER_CLASSIFICATION_FAILED`). Treat those exports as less validated than a
  clean run.

## Benchmark results depend on the evaluation protocol

Some development datasets overlap the training data of the default reference
models. Results on those datasets measure fit to familiar examples, not
performance on unseen papers. Even a set excluded from model training stops
being a blind test once its errors guide development. Use a fresh independent
sample for a new accuracy claim, and report the exact models, settings and
software version alongside any result.

## `bibr serve` and the MCP endpoint are single-tenant

The HTTP API and the remote MCP endpoint authenticate with one shared bearer
key: every caller is the same principal, job results and MCP paper stores are
not isolated per user, and unguessable job ids are the only thing keeping one
caller's results from another. By default, results live in the memory of a single API process; the optional
Redis store shares them across replicas. Both stores evict results by age,
count and size, so a client must fetch a result within `JOBS_TTL_SECONDS`. Put the service behind your own gateway when
you need per-user access control, quotas, or durable results.

## Recommended use

- Use bibr as a structured extraction and preprocessing tool, not as an
  unquestioned authority.
- Validate representative samples before using a field in a decision pipeline.
- Keep raw PDFs and bibr JSON together so any surprising field can be traced
  back to source regions.
- Prefer downstream logic that can handle missing, partial, or uncertain fields.
- When publishing metrics or comparisons, report the corpus, backend, model,
  settings, and whether references, xrefs, equations, and enrichment were
  enabled.

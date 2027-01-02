# Architecture

## Pipeline overview

bibr processes scientific papers through six logical phases. The shared
stage plan lives in `bibr/pipeline/plans.py`; local and served pipelines
use the same parsing, extraction, validation, and export stages.

```
File / bytes --> Validate
                   ├── DOCX / JATS / HTML / ePub --> Native parse ─────────┐
                   └── PDF --> Render --> Layout --> Native text / OCR ──┤
                                                                        v
                                                      Structure / sentence segmentation
                                                                        v
                                                      Extract --> Identity validation
                                                                        v
                                                      Core checkpoint --> Enrich --> Export
```

Two runtime options are available:

- **`bibr chew` / Python library** (`bibr/local/pipeline.py`) -- `LocalPipeline` manages model lifetimes on one machine. OCR uses the selected Paddle-first runtime, an explicit HTTP backend, or a cloud vision provider.
- **`bibr serve`** (`bibr/serve/app.py`) -- FastAPI HTTP API with disk-backed
  multipart ingress and one spawned inference worker hosting the pipeline GPU
  models (layout, segmenter).

Pipeline shutdown releases owned models, servers, and clients. Cancellation
during local server startup or sentence segmentation waits for the underlying
worker to finish before disposing its result or releasing the model lock.
The startup of a local OCR or LLM server receives a stop signal and ends within
seconds. Sentence segmentation and calls to `llmster` have none, so cancelling
them can take as long as the operation itself.

## Pipeline stages

### 1. Validate (`bibr/input/validate.py`)

Checks MIME type, file corruption and encryption for {{ supported_extensions }}.
Explicitly named ZIPs must pass the [article bundle checks](library.md#jats-bits-and-article-bundles).
Generic ZIP, executable, TeX and legacy Word files are refused.

### 2. Input (`bibr/ocr/`, `bibr/input/docx_native.py`)

- DOCX and JATS/BITS XML files are parsed natively, skipping OCR. The XML parser reads the validated tree once and keeps its declared section parents and types. Optional PDF alignment adds locations to matching passages.
- HTML (`.html`/`.htm`) and ePub (`.epub`) files are also parsed natively — `HtmlHandlingStage` (`bibr/pipeline/stages/html.py`), backed by `bibr/input/html_native.py` and `bibr/input/epub_native.py` — skipping OCR the same way as DOCX/JATS
- PP-DocLayoutV4 detects PDF regions (headings, body text, tables, formulas, figures, and more); regions then flow through native-text inspection and recognition
- A standard run that names no OCR route reads PDFs with the text-layer backend and starts no OCR model (see below). In XL mode (or when an OCR route is chosen), `OCR_BACKEND=paddle` selects one Paddle-first OCR runtime transactionally at startup; explicit `paddle-*`, `glm-*`, and cloud backends remain available through `OcrOptions`

**PDF limits.** `PIPELINE_MAX_PAGES` limits the processed page count
(default 200), counted from the first page processed (the start of `--pages`,
or page 1). Pages beyond the cap are dropped without a warning in the
console or the export; for a long document, compare the length of the export's
`extraction.pages` list with the PDF's page count. A page over the render-pixel
or dimension limits is rendered at the largest whole DPI that fits, down to 24
(`PAGE_DPI_REDUCED`); a page that is still too large is rejected before
rasterization. Size memory for the processed pages and concurrent files.

**DOCX limits.** A table cell spanning more than 1,000 grid columns is read as
1,000 wide. A table's grid cells are its rows × its widest row, plus 100 for
each column; a merged cell counts once per grid cell it covers, text included.
A table of more than 1,000,000 grid cells, or one that takes the document past
4,000,000 grid cells or 64 MiB of table HTML, is dropped with a
`DOCX_TABLE_DROPPED` warning; its caption stays in the body text. The HTML is
measured as rendered: escaped text and cell markup in every grid cell, at the
bytes per character its widest character needs. Pictures past the first 1,000
are dropped (`DOCX_FIGURES_DROPPED`). Figures carry at most 128 MiB of image data in
total, an image counting once per figure that shows it; the figures past that
keep their caption without an image (`DOCX_FIGURE_IMAGES_OMITTED`). A note,
hyperlink, text box or equation nested inside another of its kind is read as
part of the outermost one, and a picture inside nested drawings is one figure.

**Sentence positions.** DOCX, JATS, HTML and ePub use the character position
of a hyperlink to find its sentence after segmentation. DOCX footnotes and
endnotes have one body per note and one reference per citing sentence within
a paragraph. A mark at a sentence boundary belongs to the preceding sentence.
Word fields occupy no characters in the exported text, so their `start` and
`end` stay null. If the paragraph yields no prose, bibr uses the preceding
prose sentence or the first available one. A document without prose retains
the note body without a source reference.

**Display math.** PDF, JATS and DOCX displays appear in `equation`. Use
`paragraph_id` to place them between `text` rows. Inline math stays in its
sentence. For a JATS display, bibr prefers a supplied TeX alternative or
a TeX annotation for the full expression. It can also read plain text or
flatten MathML. DOCX uses the text of the Word equation. Flattening can
lose layout such as the distinction between a fraction and adjacent symbols.
In JATS and DOCX, a separate printed label stays out of the expression. In a PDF,
a printed number next to the formula is added to it, as `\tag{1}` or, for plain
text, as `(1)`, and also recorded in `label`. A JATS display with only a label and
an image has no expression to export.

JATS section, equation and supplement links follow the declared XML ID
through renumbering. A missing or ambiguous target leaves `target_id` null.
For mentions without an ID, the exporter can use printed labels. An equation
number can stand for its position when the paper has no equation labels.

**HTML and ePub limits.** An HTML file over 48 MiB is rejected at validation
as invalid input, before the HTML parser (`lxml`, or `html5lib` with
`PIPELINE_HTML_PARSER=html5lib`) reads it. HTML is read in the encoding its
byte-order mark names (UTF-8, or UTF-16 as Word's "Save as Unicode" writes it),
else as UTF-8 when the bytes decode as UTF-8, else in the encoding its `<meta charset>` or XML declaration names. A page that
names none is read as windows-1252, with two exceptions: when its letters
clearly fit a Central European, Baltic or Turkish alphabet better, it is read as
windows-1250, ISO-8859-2, windows-1257 or windows-1254; when it is mostly in
another script, the encoding is guessed from its bytes. An ePub chapter is read
in the encoding its byte-order mark or XML declaration names.

**Headings and reference lists in DOCX and HTML.** DOCX headings come from
Word's heading styles (`Title`, `Heading 1`-`6`) and outline levels; HTML
headings from `<h1>`-`<h6>`. A manuscript whose author bolded the headings by
hand has few or none of these. So in an HTML file with no heading element, or a
DOCX with fewer than three section headings by style or outline level, a short
paragraph that is bold throughout is a level-1 heading (not one opening "Figure" or "Table", ending in `,` `;` `:`, or a
sentence of more than six words ending in a full stop). In any document, a
paragraph whose whole text is a references heading ("References", "6.
Literatur", the languages of the reference-heading grammar) heads the
reference list. A list a reference manager generated is found even under no
heading: in DOCX, paragraphs in the `Bibliography`, `EndNote Bibliography` or
`Citavi Bibliography Entry` style or inside an EndNote, Zotero, Mendeley,
Citavi, Papers or Word bibliography field; in HTML, Word's `MsoBibliography`
and `EndNoteBibliography` paragraphs and a container named `refs`,
`references`, `bibliography`, `csl-bib-body`, `ref-list` or `reflist`
(pandoc and Quarto's citeproc output). Such a list under no references
heading gets a "References" section. A paragraph without a year after the
list ends it, and goes back to the section open before the references
heading. HTML text outside any paragraph element (`<div>text</div>`, a
`<dd>`) is read as a paragraph of its own, as a browser lays it out.

**Authors behind the text in standard mode.** Many letters and editorials name their
authors below the last paragraph, with the addresses under them. If the first pages
print no author in front of the text, the front-matter tagger reads the title and
these rows as one title page (`bibr/front_tagger/closing_byline.py`). The answer
counts only when its authors are exactly the people whom the rows name.

**Title page of a Word file in standard mode.** The front-matter tagger reads
the title, authors, affiliations, abstract and keywords from the regions of a
PDF's first pages. For a DOCX, bibr makes such regions from the paragraphs the
document opens with (`bibr/input/docx_front.py`): their text, style, type size,
bold, alignment and page breaks. Where the file does not record its page ends,
bibr estimates them from the amount of text. Tables and text boxes count, since
a title page is often set in one. Headers, footers, comments, deleted or hidden
text and the file's properties do not: what the document does not print is not
taken for its title or an author. The `text` rows still contain hidden text. A
running head typed into the text ("Running head: ...") is left out too. Where no
heading names an abstract, a passage is taken for it only when the tagger is
sure, since a Word file can also be a letter or a questionnaire. What the tagger
found is checked against the text of those pages. A file with the title pages of
several papers gives no front matter, as for a PDF. In a run with an LLM, the LLM
reads the document's text instead.

**Title pages in two languages.** Most Chinese journals and many
German ones print title, authors and abstract a second time, in English. When the
tagger has read one version with everybody's full name, that block is the paper's
title page (`_select_whole_byline` in `bibr/extract/front_matter.py`). This holds in
standard mode and in a run whose LLM is asked after the tagger. A run without the
tagger gives no front matter for such a page. A guideline
signed by a society names nobody; there the block with the title the tagger has read
is taken, if the only other title is its translation right below. bibr still
gives no front matter when another block can be a second paper: one in the same
language with a title of its own, one with other authors, or one that stands apart.
A supplement, an appendix or a reviewer's report is none (`_is_part_of_paper`). It
names authors of the paper and nobody else, or it starts below the first heading of the
body, prints no abstract and has no second list of references behind it.
Chinese or Russian names can't be compared with names in Latin letters, so a paper by
other people that follows directly in such a pair is not noticed, unless it names less
than half as many. The names under a Chinese title are read by rules
(`bibr/front_tagger/chinese_names.py`), since the tagger has learned from few Chinese
papers. Japanese names are left to the tagger.
The author for correspondence comes from the notes of a Chinese title page
("通信作者：…"), and in German papers from the address under "Korrespondenzadresse" at
the end (`bibr/front_tagger/contact_label.py`).

**Table structure.** HTML and ePub readers extract tables inside a
`<figure>`. For a table wrapper, the first visible table can use the
`<figcaption>` when it lacks a caption of its own. A separate image or
an explicit figure label keeps the figure and its caption alongside the
table. HTML, PDF table markup and JATS use the same span placement.
A row-spanning value stays in its original column even when a short row
leaves gaps before it. Those gaps count toward the table limits.

**HTML table limits** (HTML and ePub tables, and the table HTML OCR returns).
A `rowspan` ends at the table's last row, as a browser draws it, and more
than 100 header rows are read as data rows. A table may be at most twice as
wide as its widest row of cells plus 20 columns, and hold at most 20 slots for
each cell and row it has plus 1,000. A `colspan` ends at that width, so a
footnote row with `colspan="100"` under five columns gives 30 columns. A
table wider than that all the same (one wide row padding many short rows, or
rowspans piling up row after row) gets no `contents`. A table is also
measured as its HTML renders, as DOCX tables are: escaped text and cell markup
in every slot, a spanned cell's text once for every slot it fills, at the
bytes per character its widest character needs. A table of more than 16 MiB
gets no `contents` either. In HTML and ePub input, neither does a table that
takes the document past 64 MiB of tables or 4,000,000 table cells (rows ×
widest row); an ePub's chapters are one document. Like a table without cells,
an HTML table then keeps its caption and markup when the caption labels it
("Table 3. …") and is dropped otherwise, and a `TABLE_CONTENTS_OMITTED`
warning counts these tables. An OCR table that cannot be read is dropped with
`OCR_TABLE_DROPPED`.

**JATS table limits.** Each JATS table or CALS group tracks its own open
rowspans. The HTML table limits allow at most 20 slots for
each cell and row plus 1,000, 16 MiB per table measured as rendered, and
64 MiB and 4,000,000 cells for the document's tables together. A `<table>`
nested in another is read once: its rows follow the row holding it, and its
text is left out of the cell around it. A table over the limits gets no
`contents` and a `TABLE_CONTENTS_OMITTED` warning; its `table-wrap` is kept
when it has a label or caption and dropped otherwise.

**Native text bypass and recognition.** `bibr/ocr/pdf_inspection.py` inspects
embedded PDF text, metadata, outline headings, and reference-line geometry
under one PDFium walk. With `OCR_NATIVE_TEXT_ENABLED=true` (the default),
qualifying text regions are filled from the PDF text layer and bypass OCR.
Acceptance uses character-count and printable-text checks
(`OCR_NATIVE_TEXT_MIN_CHARS=20`, `OCR_NATIVE_TEXT_MIN_PRINTABLE_RATIO=0.85`)
plus guards for corrupt text. A scanned page whose text layer is invisible
text over a page-sized image (the layer an OCR engine adds to a scan) is read
by OCR instead (`OCR_NATIVE_TEXT_REJECT_INVISIBLE_LAYER=true`, the default);
its layer text is used only when OCR returns no text for the page, or for a
region whose OCR request failed; the page then carries an
`OCR_TEXT_LAYER_FALLBACK` warning, and the OCR cache does not store the file.
Remaining regions use the selected OCR runtime.
Disabling the bypass leaves metadata, outline, and geometry inspection available.

The boxes of the layout model can leave out a printed line: the last line of a paragraph
whose box is a little too small, or a heading between two paragraphs. Before any region is
read, bibr looks for such lines in the PDF's own text
(`bibr/ocr/lines_without_box.py`). It widens the box of the paragraph, note or reference
that the line goes on, by the distance, the size of the print, the indent and the length of
the line above. A line in larger, bold or italic print, or alone after the end of a
paragraph, gets a heading's box. Lines in the margins of the page stay out, as running heads
and page numbers do.

Captions come from the text layer too, on pages where it passes the checks of the
route without OCR. An OCR model sees only what is inside a layout box, and the box
of a caption often leaves out its label ("FIGURE 1" on a line of its own). bibr
therefore completes these boxes with the words of the page before it reads them. The
same step reads lists of abbreviations as text that the layout model takes for tables.

A PDF does not say whether the hyphen at the end of a line belongs to the word.
bibr reads the word as the rest of the document prints it, with a hyphen or
without. Where the document does not tell, it asks a dictionary
(`bibr/input/consolidate_text.py`). Chinese and Japanese print no space between
words, so bibr joins their lines without one, and closes the gaps that a PDF leaves
between the letters of a filled line. Rows of names keep theirs. A line that opens
something new stays apart: a name, an address, the text under a heading, or an entry
of a list of references.

The layout model can draw two text boxes that overlap, so that both hold the same
printed line. bibr leaves the line to the box where it belongs. It goes by the print:
the end of a sentence, a short last line, a list number, a label, bold type. Two boxes
that hold one paragraph, heading or reference between them become one
(`bibr/ocr/shared_lines.py`). Only boxes read from the PDF's own text are compared,
not those read by OCR.

When a hyphenated word joins two regions on a page, bibr combines their
formatting and exports one enclosing region. It keeps both original boxes
for matching PDF annotations so that a link between columns cannot attach
to the joined text.

**Text-layer backend.** `bibr/ocr/text_layer.py` reads embedded PDF text
without starting an OCR server. This is the default for `bibr chew`, even
when `--llm` alone adds metadata checks. `--no-ocr` and `--ocr text-layer`
force this reader for a run. See [PDF reader selection](configuration.md#pick-a-mode)
for the interaction with saved settings.

A page must pass the coverage, corrupt-text and lexical checks in
`bibr/ocr/text_layer_quality.py`. Otherwise it receives a
`TEXT_LAYER_PAGE_UNUSABLE` warning and its regions stay unread. Low coverage alone
does not make a page a scan where only artwork is missing: the letters of a
figure can be part of its picture. A caption or a long paragraph then has to be
readable, and every empty box has to lie inside a picture, unless the page has
none. Neither is a page a scan whose tables were read and fill more of it than
the empty boxes.

Private-use code points are dropped and counted. The signs that some publishers' math fonts
draw without a character mapping, such as `=`, `<` and `−` in APA's journals,
are read from the PDF's own glyph names. The bare codes of the Symbol font, and of the
symbol fonts in older PLOS papers, are read as the signs and Greek letters that they draw
(`bibr/ocr/math_font_repair.py`). For the PLOS fonts, bibr keeps the characters supplied
by the PDF's `ToUnicode` table. A missing entry can still need repair even when PDFium
reports a printable character for it. Fonts for formulas
often name a styled letter (`𝑝` for `p`), the same letter twice or, in many
Springer PDFs from 2026, a false one. Fonts of some publishers name only the
first letter of a joined glyph such as "fi", or a private code. bibr corrects
these names in the file's bytes before PDFium opens it
(`bibr/ocr/font_tables.py`). Other glyphs with no character mapping are shown as
U+FFFD and counted (`TEXT_LAYER_GLYPHS_UNMAPPED`). A region bibr itself fails
to read stays empty (`TEXT_LAYER_READ_ERROR`). A file with fewer than
`OCR_MIN_SUCCESS_RATE` (default 0.5) of its text regions readable stops with
`scan_needs_ocr`. `OCR_FALLBACK_TO_TEXT_LAYER=auto` also selects this backend
if the automatic OCR chain cannot start.

The optional `extraction.regions[].read_as` field records how each region
was read. The initial text-layer pass uses `text`, `table_rebuilt` (glyph
positions), `formula_plain` or `unread`. The specialist pass can change the
table and formula values to `table_tsr` and `formula_latex`.

**Formula and table recognition.** On eligible text-layer pages,
`bibr/pipeline/ocr_specialists.py` can upgrade display formulas to LaTeX
and refine table structure. A failed batch gets a second attempt one
formula or page at a time. If a specialist is unavailable or a crop or
prediction still fails, bibr keeps the affected region's text-layer reading
and adds `OCR_SPECIALIST_FAILED` to that paper. Both the OCR disk cache and
the serving cache skip the affected paper. Other papers in the batch
remain eligible. A prediction rejected by the quality checks is a
completed decision and can be cached.

The table model (`bibr/ocr/table_tsr.py`) looks at the image of a page that
has a table and says where the rows, columns, header and merged cells are. It
does not read text: every word and number comes from the PDF. Where the printed
words show more than the model found, bibr corrects it. It adds missed rows and
columns, divides printed rows that share a box, counts all lines of the header,
and gives a note below the last row a row of its own. In a list without a header,
such as one of abbreviations, each entry is a row. The table rebuilt from glyph
positions stays when the model finds no rows and columns, or when more than a fifth
of the letters or a tenth of the numbers found no cell.

Five signs show that a table was hard: a row or a column that the model is unsure
about or that bibr added, more than 150 cells, more than three merged cells, and a
cell with words in a column of numbers. A table with two of them is named in the
warning `VAL_TABLE_SUSPECT` of the export. So is a table in which bibr misses a
printed number, sign or raised mark or finds a printed line in two rows, and a table
rebuilt from glyph positions that has a column of numbers.

**Scan path (`bibr/scan/`).** Each inspected page is classed as born-digital,
born-digital with a broken text layer (most of its text regions failed the
corruption gates), or a scan (no text layer, or an invisible OCR layer). Two
opt-in steps act on scanned pages only. With `OCR_CONSENSUS_BACKEND` set
(`glm-http` or `paddle-http` with `OCR_CONSENSUS_URL`, or a cloud vision
provider), a second recognizer re-reads every OCR'd text region of a scanned
page; regions whose two readings differ by at least `OCR_CONSENSUS_THRESHOLD`
(normalized edit distance, default 0.15) are ranked and the worst
`OCR_CONSENSUS_ESCALATE_SHARE` (default 7%) escalated. An
`OCR_ESCALATION_BACKEND` re-reads those and the reading closest to the other two
is kept; without one the primary reading stays and the region is flagged. A
GLM-OCR server used this way needs `--max-model-len` above the GLM profile's
16384 generation tokens, or every request is refused. A paper with a region over
the threshold gets an `OCR_RECOGNIZERS_DISAGREE` warning; the export names the
second recognizer as `ocr_backend` where its reading was kept. With `PIPELINE_SCAN_ARTICLE_SPLIT=true`,
the parse stage drops the regions of neighbouring articles from scanned pages:
the previous article's tail when it holds that article's references, floats
above the paper's title, and everything from a later `doc_title` that follows
the paper's own references (`SCAN_ARTICLE_SPLIT` warning).

Born-digital PDFs get the same without a setting, but on stronger proof. Journals cut
the PDF of a short article from whole pages of an issue, so its first page can start
with the end of the article before and its last page can end with the start of the next
one, or with a filler. The parse stage drops what stands above the title on the first
page when it holds at least two references, and everything from another title on the
last page that follows the references and other text of the paper on that page
(`NEIGHBOUR_ARTICLES_DROPPED` warning). A title is a `doc_title` over a line of authors
or over "Author affiliations:", or a plain heading over both. A known filler ("EID
Podcast") needs neither. PDFs of one page are left alone, and so is a title within the
paper's reference list.

### 3. Structure (`bibr/structure/pdf_parser.py`)

`PDFParser` converts OCR regions into `PaperContents`:

- Corrects labels of the layout model by the print and the place of a line. One in the type of the paper's headings is a heading, also in one box with the text below it (`printed_headings.py`). One between the first and the last line of a page's text is no running head (`margin_lines.py`)
- Maps region labels to content handlers via `LABEL_TREATMENT` dispatch dict
- Runs sentence segmentation through the pipeline's wtpsplit-lite segmenter (local or served), and cuts behind the clear full stops of Chinese and Japanese that the model missed (`bibr/utils/wide_stops.py`)
- Reconstructs heading hierarchy from section numbers, from the names and order of the headings and, where they carry no numbers, from the way they are printed (`heading_styles.py`); uses the PDF outline as a hint when `PIPELINE_OUTLINE_HEADINGS=true` (off by default), and handles multi-study scopes
- Extracts tables, figures, footnotes, URL links, and inline figure/table references
- Assigns captions globally using geometry, document-wide usual caption position (above vs below floats) and intervening-caption checks, abstaining (`VAL_CAPTION_OWNERSHIP`) rather than attaching a wrong caption when a float body is missing and ownership is ambiguous; preserves ordered physical parts when figures or tables span multiple regions/pages

### 4. Extract (`bibr/extract/extractor.py`, `bibr/paper.py`)

Post-parse pipeline runs after structure parsing:

- **Section classification** -- three-tier cascade maps headers to canonical IMRaD categories: alias lookup table, then a trained classifier model, then LLM fallback (`section_classifier.py`; see [Classifiers](classifiers.md)). The text of a manuscript below its title printed a second time is the Introduction (`implicit_sections.py`)
- **Study hierarchy** -- regex markers such as Study 1 and Experiment A establish separate section scopes before classification (`section_tree.py`)
- **Metadata extraction** -- selected front-matter rows ground title, authors, abstract, and publication fields. JATS and HTML/ePub can supply preparsed metadata, avoiding the core metadata LLM call
- **Page labels** -- once the metadata is read, headings that name no section are taken out of the list: an article type, a badge or another short line in capitals over the title is left out like a running head, and an author's name in the byline or the line with the dates of submission becomes a text row again; a name that signs the text stays a heading (`page_labels.py`)
- **Paper classification** -- the default v2 `jhu-clsp/mmBERT-small` hierarchical multitask model (`scienceverse/bibr-paper-classifier`) predicts paper type and OECD L1/L2 domains from structured document context (title, page-1 banner, journal, keywords, structure stats, section headings, abstract, and opening excerpt); confidence gates and LLM fallback are described in [Classifiers](classifiers.md)
- **Reference extraction** -- segmentation (default `geom`: a line tagger, then a geometry model; when neither is confident, region anchors, the LLM in XL mode, and a text segmenter follow. Unless the line tagger answered confidently, the result is then checked against a segmentation of the section's printed lines that pools the geometry model's line votes with numbering, author/year onsets, hanging indent, layout boxes and DOI links, and replaces a fallback, under-yielding or clearly weaker result) locates each reference; parsing (default `ner`, a local encoder-CRF model, with `llm` for opt-in batched LLM parsing) extracts structured fields
- **Citation linking** -- 3-tier hybrid approach: numeric bracket/superscript citations, author-year citations, then LLM fallback (`citation_linker.py`). Captions and footnotes are read for author-year citations, for bracketed or raised numbers when the text itself cites with them, and for numbers in parentheses when the text cites in no other way
- **Equation extraction** -- regex + LLM fallback for statistical reporting decomposition (`equation_extractor.py`), including named and plural p-value forms (`P for trend`, `P for interaction`, `ps`, `Pinteraction`, `Pmeta`) with printed labels, scientific notation and decimal commas preserved
- **IMRaD enforcement** -- deduplication of Abstract and References by classification-source trust; repeated Methods/Results/Discussion remain valid
- **Source ownership** -- abstract spans, author grounding, and integrity-statement evidence are resolved against the selected article block. Ambiguous front matter can yield validation issues instead of metadata taken from another article in the file
- **Field decisions** -- the title, authors, abstract, keywords, publication date, journal, publisher, paper type, integrity statements, structured funding and affiliations are each decided once, by one rule in `bibr/extract/field_decisions.py`, from the candidates their producers propose: the model's answer and its grounding repairs, the printed-row title fallbacks (`title_candidates.py`), the Abstract and Keywords sections, the PDF doc-info, the empty-author recovery and CRediT statement, the paper classifier, the integrity-statement resolver. The rule is the field's only writer; its receipt (the candidates considered, the one used, the rule) stays on `Paper.field_decisions` and gives `extraction.fields` its `source` and `rule`. The DOI is the identity stage's; the fields a record is built with (volume, issue, pages, ISSN, licence, language, identifiers) have one producer each; the JATS and HTML readers build the record they hand over; a run without an LLM decides no structured affiliations or funding, except what the standard-mode rules read: funders and award numbers (`bibr/extract/funding_rules.py`) and the institution, department, city and country of each affiliation (`bibr/extract/affiliation_rules.py`). The structured-integrity call adds contribution roles to the decided authors afterwards, in place; the author receipt records it as a `contribution_roles` transform

**Reference model reuse.** `bibr/extract/ref_models.py` keeps one successful
load per model setting. A missing default geometry model lets the next
segmentation method try. An unusable explicit override raises an error.
The NER parser also checks the requested runtime, device, encoder and
ONNX CPU options before reuse. A CPU fallback keeps the request's
thread and spin-wait settings. If a running parser exhausts GPU memory,
its fallback session also disables the CPU memory arena.

For JATS, each `<ref>` keeps its position, list and printed label through
parsing. A structured reference bypasses the parser. If a plain-text entry
cannot be recovered, `REF_PARSE_LOST` records the loss. The remaining entries
receive consecutive `bib_id` values. [Citation linking](../getting-started/output.md)
uses the original XML positions to resolve tagged mentions and the printed
labels to resolve untagged numbers. In a partially tagged group, bibr infers
an intermediate number only for a range whose two separately tagged endpoints
agree with the numbering of the same list.

Identity validation and a core checkpoint run before enrichment. The identity
stage alone sets the paper's DOI: it chooses among the DOIs the paper prints
(sentences, page furniture, the input's structured metadata and, for a PDF,
the text layer of pages 1 and 2) and records every candidate in
`extraction.identity.receipt`. A DOI in the page furniture of only one or two
pages, all behind the fifth, counts as that of a cited work, unless it stands
at the foot of the last page: the layout model labels lines of the reference
list as furniture, too. A DOI only the PDF's metadata or a link target
carries is recorded in the receipt as an agreement-only row: it takes no part
in the selection and is never exported.

The identity stage also reads the citation a paper prints of itself on its
first page ("Citation: ...", "To cite this article: ...";
`bibr/extract/self_citation.py`). Post-parse finds the line and parses it with
the reference parser right after the reference list, while that parser is
still loaded (aggressive memory mode unloads it after post-parse); the
identity stage compares it with the extraction once the DOI is chosen. It is
taken to be this paper's when its DOI is the paper's, else when its title
matches the extracted title, else when its first author is one of the
extracted authors, else only when its label names this article. It then fills
only what the extraction left empty (journal, volume, issue, pages, year; the
title and authors only when none were found), through
`field_decisions.fill_empty` for the decided fields, and records the check,
the fields filled and where the two agree in
`extraction.diagnostics.self_citation`. It runs only with the `ner` parse
strategy.

The running heads come after that line (`bibr/extract/page_head_citation.py`).
Post-parse collects the ones that print a volume, in the forms journals use; the
identity stage takes the one that is the paper's own (it prints the paper's DOI
or journal, or stands on two pages, and its year fits) and fills what is still
empty of the volume, issue and pages, and the journal when none was found. No
model reads them. `SELF_CITATION_METADATA=false` turns both off.

Extraction and enrichment have separate completion evidence, so a failed or delayed
external lookup need not force OCR and extraction to run again. The
integrity-statement resolver defaults to `PIPELINE_INTEGRITY_STATEMENT_MODE=shadow`:
it exports the same statement fields as before and only logs, at `DEBUG` level, how its
own choice compares with them.

When neither these rules nor the statement tagger find a data statement,
`bibr/extract/data_sentence.py` looks for a sentence of the text that says where data,
code or materials are ("All data are available at https://osf.io/..."). A sentence right
beside it that says what cannot be shared goes with it. `bibr/extract/plain_statements.py`
does the same for a missing statement on ethics, funding or interests: "The study was
approved by the University of ...", "We received funding from ...", "The authors have nothing
to declare." Of several sentences the one that says most counts, for ethics an approval
before rules that were followed, and these before a consent. In the introduction, methods,
results and discussion only the funding of the study itself counts, and no interests are
looked for. The approval of an earlier study or of others' studies does not count in the
introduction, results and discussion. Neither step ever replaces a statement that was found.

### 5. Enrich (`bibr/enrich/references.py`)

Replaying an enrichment sidecar requires a matching core hash, schema
and settings digest. The `crossref-v2` digest covers the ordered primary
and fallback resolver sources, lookup strategy, timeouts and cache limits.
The fallback list excludes duplicates and sources already queried in the
primary pass. Older digests lack source information, so regenerate those
sidecars before replaying them against current settings. The core schema
and sidecar format are unchanged.

Opt-in Crossref (and optional bibr-resolver) enrichment of extracted references:

- DOI lookup for direct matches
- Bibliographic search as fallback (fuzzy title matching)
- Matches stay in `bib_match` and `metadata_match`; explicit `fill`/`replace` consolidation can merge accepted reference fields into `bib`
- Crossref records also bring identifiers: author ORCIDs and affiliation ROR IDs, funders (Open Funder Registry DOI, ROR ID, awards) and the version-of-record license, which land on the match rows
- With enrichment on, affiliation strings and funder names are matched to ROR (`bibr/clients/ror.py`, `ROR_ENRICH`, default on) into `affiliation_match` and `funding_match`. Only ROR's own `chosen` match is kept. Each process sends at most 1000 ROR requests per 5 minutes (2000 with `ROR_CLIENT_ID`; `ROR_REQUESTS_PER_5MIN` sets it), half ROR's limit of 2000 per IP address; a 429 from ROR pauses ROR lookups in the process for its `Retry-After` (at most 5 minutes) and halves the process's budget (not below 50), and the first lookup after an hour without a 429 doubles it back, one doubling per such hour; a 403 means ROR has blocked the address and pauses ROR lookups for 5 minutes without halving; a string whose request could not start within the paper's ROR time budget is left unmatched at once instead of waiting; strings not matched within `ROR_ENRICH_TIMEOUT`, or whose lookup failed, stay unmatched with a warning, and a malformed ROR record counts as no match. ROR never marks enrichment partial
- Off by default. `CROSSREF_ENRICH=true` enables it for a deployment; per run, `bibr chew --crossref` / `--no-crossref`, `chew(crossref=True|False)` and the serve API's `crossref` form field override the setting either way (`extraction.settings.crossref_enrich` in the output records the effective value)
- A served request can enable both reference parsing and Crossref even when
  `REF_PARSE_STRATEGY=off` is the deployment default. Enrichment is skipped when
  the effective reference parsing strategy remains off.
- When enabled, the up-front network work (resolver health probe and title searches, Crossref bulk DOI lookup) starts as soon as the references are parsed and overlaps the rest of the extract stage (citation linking, structured integrity), so it no longer adds serial wall time after extraction; the core checkpoint still sees unenriched references

### 6. Export (`bibr/export/`)

**JSON** (`bibr/export/json_export.py`):

- JSON-serializable dict matching the bibr v{{ schema_version }} paper schema
- Top-level keys, grouped by role: the paper and its input file — `paper_id`, `schema_version`, `source`; what the paper says — `metadata`, `author`, `affiliation`, `funding`, `text`, `section`, `url`, `bib`, `bib_author`, `xref`, `figure`, `table`, `footnote`, `equation`, `stat`; what a publisher's XML declares beyond the text — `supplement`, `subject`, `contributor`, `review`, `review_text`; what external registries returned — `metadata_match`, `affiliation_match`, `funding_match`, `bib_match`; how bibr produced the output — `extraction`. Every top-level key is always present (empty tables as `[]`).
- Content rows carry no processing fields. Engines, settings, timings, LLM usage, enrichment, warnings (each a stable `code` and a `message`), qualification provenance, the output-validation result, diagnostics receipts (section classification, citation-detector tiers, paper-classification confidences, consolidation), the page and bbox of every figure/table piece (`float_parts`) and the opt-in layout payloads all live under `extraction`, keyed by the content rows' IDs. A Paper exported outside the pipeline gets a minimal `extraction` block.
- Join content rows by ID within a paper. For example, `stat.text_id` points to `text.text_id`. Match rows refer to the paper or the content they enrich. In a corpus, include `paper_id` in the join.
- `xref`, `url` and `stat` rows carry `start`/`end` character spans within their sentence's `text` when available. Printed values can have normalized companions including `metadata.published_date` (ISO 8601), `license_url`/`license_spdx`, `author.credit_roles` (CRediT URIs), and declared `language`/`pmid`/`pmcid`/`arxiv`.
- Every bounding box is `[x0, y0, x1, y1]` in PDF points on the page as displayed, measured from its top-left corner; `extraction.pages` gives each page's width and height.
- Figure and table rows describe the whole object: a figure assembled from several panel crops gets a composited `image`, and a table continued across pages keeps each printed piece's HTML in `html` and all rows in `contents`. A continued page with more or fewer columns joins only when its column names are among those of the first page, in the same order; otherwise it is a table of its own.
- `metadata` includes scalar fields such as `title` and arrays such as `keywords`. Missing scalar values can be `null`.
- IDs identify records within one export. Use the actual ID fields for lookups. A display formula in `equation` uses `paragraph_id` to indicate its position among the text paragraphs and has a null `text_id`.
- Caption and footnote sentences appear after the body in `text` with a null `section_id`. Each `figure` and `table` points to its caption with `text_id` and to its containing section with `section_id`. A `footnote` reference targets one `footnote` row per footnote or endnote.
- Enrichment matches are in a separate top-level `bib_match` array (flat, keyed by `bib_id` + `service`)
- `bibr chew` uses `--paper-id` or the input file stem as `paper_id`. `bibr batch` resolves name collisions across the corpus and uses the resulting ID in every format.
- Optional `extraction.regions` debug payload (per-region bbox/font/content) is opt-in via `include_regions=True` on `Paper.export_to_json()` / `export_paper_to_json()` / the `include_regions` form field on `POST /papers/extract` / the `--regions` CLI flag. It also carries `raw_ocr_content`, the unmodified model response of each OCR'd region, so diagnostics can compare the original model output with canonical content (they differ where Paddle normalization decoded a table or formula).

**Parquet** (`bibr/export/tables.py`). `bibr tables <exports> --out DIR`,
`bibr.write_tables()` and `bibr batch --format json` write one Parquet file
per table. By default, [batch](batch.md#output-layout) publishes numbered
parts under `<out>/tables/<table>/`. The `paper` part commits the shard.
Readers select its latest version for each `paper_id` and use the same part
number for the content, match and `extraction_*` tables. Every row starts
with `paper_id` and column types come from the export models.

**Reference lists** (`bibr/export/citations.py`): `Result.to_csl_json()`,
`to_bibtex()` and `to_ris()`, `bibr.write_references()`, `bibr references`, the
serve route `GET /papers/jobs/{id}/references` and the MCP tools
`export_references` and `save_references` write an export's references as
CSL-JSON, BibTeX or RIS for reference managers. They read the export and never
change it; see the [Python guide](library.md#reference-lists).

### Schema compatibility

A root `schema_version` identifies v11 and later exports. Check its major
version before reading the tables. In v13, `stat` holds reported comparisons
formerly in `eq`, `equation` holds mathematical expressions, and `bib_author`
adds structured names for printed references. A later minor version may add
fields and enum values. Readers should tolerate both.

- [Producer schema](../schema/bibr-export-v13.schema.json) and `PaperExport`
  describe exactly what this release writes, including `schema_version`
  `{{ schema_version }}`. Unknown keys fail validation.
- [Reader schema](../schema/bibr-export-v13-reader.schema.json) and
  `PaperExportReader` accept `13.x`, additional keys and new vocabulary values.
- [Core schema](../schema/bibr-export-v13-core.schema.json) and
  `CorePaperExport` describe the portable paper content and external matches
  with a minimal, extensible `extraction` header.

To test a program that reads bibr's JSON, compare what it finds in this
[example export](https://github.com/scienceverse/bibr/blob/main/tests/fixtures/schema_conformance/valid/reader_contract.json)
with the
[expected values](https://github.com/scienceverse/bibr/blob/main/tests/fixtures/schema_conformance/expected/reader_contract.json).

Each schema has a stable `$id` under `https://bibr.org/schema/`. The older
[v12](../schema/bibr-export-v12.schema.json)
([v12 reader](../schema/bibr-export-v12-reader.schema.json)),
[v11](../schema/bibr-export-v11.schema.json) and
[v10](../schema/bibr-export-v10.schema.json) schemas remain available.

### OCR selection and evidence

PDF OCR starts with PP-DocLayoutV4 regions. A standard run that names no OCR route
reads them from the text layer and starts no OCR runtime. In XL mode (or when an
OCR route is chosen), `OCR_BACKEND=paddle` selects a
concrete runtime transactionally at startup: Linux x86_64 tries
`paddle-vllm` (PaddleOCR-VL-1.8) when it finds an NVIDIA GPU of the Ampere generation
or newer with at least 8 GiB of memory and the run's LLM does not use llama.cpp, then
`glm-llama`; otherwise it uses `glm-llama` directly.
Apple Silicon tries
`paddle-rapid-mlx`, `paddle-mlx-vlm`, `glm-rapid-mlx`, then `glm-llama`.
The selected backend/model/profile becomes the OCR runtime identity used in
the OCR-cache key and export `extraction.ocr`, so cache entries and
provenance cannot be confused across recognizers or normalizers. There is no
silent per-request GLM fallback after a concrete runtime has passed startup.

OCR cache entries retain page-attempt and page-failure counts with extraction
warnings. Cache hits apply the current `OCR_MIN_SUCCESS_RATE`, so tightening
the threshold also rejects cached OCR that falls below it. After an update
that changes the cache format, papers are read again.

Paddle table output uses OTSL markers (such as `<fcel>`, `<lcel>`, `<nl>`, and
`<ecel>`) that bibr decodes into canonical HTML. In text and table cells the
model writes raised characters, symbols and most statistics as LaTeX.
`bibr/ocr/inline_math.py` turns that into the printed characters and a styled
source, as a PDF text layer gives them, so the steps after OCR need no LaTeX
rules. `bibr/ocr/orcid_icons.py` drops the ORCID icon, which the model reads as a
word ("iD") behind an author's name. Paddle formula output has one outer
Markdown/LaTeX fence or balanced display delimiter removed; the LaTeX body is
otherwise preserved. The normalized value feeds parsing, while the raw model
output of either profile remains available in `raw_ocr_content` through
`extraction.regions`.

## Key data structures

### PaperContents (`bibr/paper_contents.py`)

Holds parsed text content built by the native input parsers or `PDFParser`:

- `sections` -- list of `PaperSection` (header, section_type, classification_score)
- `sentences` -- list of `PaperSentence` (text, section_id, paragraph_id, page_number)
- `tables` -- list of `PaperTable` (caption, HTML markup, cells, physical parts)
- `links` -- list of `PaperURLLink`
- `figures` -- list of `PaperFigure` (caption, optional base64 image, physical parts)
- `xrefs` -- list of `PaperXref` (inline citations, table/figure refs)
- `equations` -- list of `PaperEquation` (lhs, comp, rhs)
- `text_df`, `links_df`, `sentences_df`, `equations_df` -- cached DataFrame properties

### Paper (`bibr/paper.py`)

Top-level dataclass wrapping `PaperContents` + `PaperMetadata`:

- `metadata` -- `PaperMetadata` (title, authors, DOI, keywords, references, matches, paper type, OECD domain)
- `contents` -- `PaperContents`
- `export_to_json()` -- serialize to dict

### PaperMetadata (`bibr/models.py`)

Pydantic model for the paper's own fields and reference list:

- `doi`, `title`, `keywords` -- core identifiers
- `paper_type`, `paper_type_confidence` -- paper type and confidence from the local classifier or LLM fallback
- `oecd_l1`, `oecd_l2`, `oecd_confidence` -- OECD Frascati domain taxonomy
- `authors` -- list of `PaperAuthor` (given, family, affiliation, email, orcid, role)
- `references` -- list of `PaperReference` (BibTeX fields + nested `match` dict with `ExternalMatch` per service)

### Exported section types (`CanonicalSection`, `bibr/paper_contents.py`)

Exported `section[].section_type` values (internal `CanonicalSection` values
`open_data` and `footnote` map to `data_availability` and `endnote`, and
internal `figure`/`table` map to `unknown` on export):

| Value | Description |
|---|---|
| `title` | Paper title (root/level-0 heading) |
| `abstract` | Abstract / Summary |
| `intro` | Introduction / Background |
| `method` | Methods / Materials |
| `results` | Results / Findings |
| `discussion` | Discussion / Conclusion / Outlook |
| `references` | References / Bibliography |
| `acknowledgment` | Acknowledgments |
| `funding` | Funding information |
| `keywords` | Keywords |
| `endnote` | End matter around the article: supplementary-material pointer, extended data, publisher's note |
| `appendix` | Appendix |
| `data_availability` | Data availability / code availability |
| `author_contributions` | Author Contributions / CRediT statement |
| `coi` | Conflict of Interest / Competing Interests |
| `ethics` | Ethics statement / IRB approval / Informed consent |
| `unknown` | Unclassified (fallback) |

## External services

| Service | Purpose | Required |
|---|---|---|
| OCR runtime (`paddle-*` by default in XL mode; `glm-*` explicit/fallback; none for the text layer, which a standard run with no OCR setting uses) | PDF recognition after layout detection | `bibr chew` selects a local runtime; `bibr serve` proxies to an explicit external OCR service |
| LLM API (Google/OpenAI/Anthropic/Groq/Ollama or managed local server) | Metadata extraction and fallback tasks | XL extraction path (`--xl`); standard mode uses local models only, and `no_llm=True` keeps structure only |
| Crossref API | Reference enrichment (DOI lookup + search) | Optional |
| Redis | Response caching (`bibr serve` mode) | Optional |

## Deployment architecture

### `bibr` (single-machine)

Pipeline orchestrator (`bibr/local/pipeline.py`). Loads models sequentially to fit within limited GPU memory. Components:

| Module | Purpose |
|---|---|
| `bibr/local/cli/` | CLI entry point (`bibr chew`, `bibr batch` and the other subcommands) |
| `bibr/local/pipeline.py` | `LocalPipeline` orchestrator with memory management |
| `bibr/local/layout.py` | PP-DocLayoutV4 layout detector |
| `bibr/local/segmenter.py` | wtpsplit-lite sentence segmenter |
| `bibr/local/ocr.py`, `bibr/local/vllm_ocr.py`, `bibr/local/mlx_vlm_ocr.py`, `bibr/local/rapid_mlx.py`, `bibr/local/ocr_cloud.py` | OCR backends behind `bibr/ocr/registry.py`: managed `paddle-vllm` / `glm-llama` / `paddle-rapid-mlx` / `paddle-mlx-vlm` / `glm-rapid-mlx` servers, `paddle-http` / `glm-http` external servers, and the cloud vision LLMs |
| `bibr/pipeline/` | The stage pipeline (`stages/`), run context, resources and caches shared by the local and serve entry points |

Memory management modes control GPU VRAM usage: `aggressive` (load/unload per phase), `balanced` (keep layout + segmenter resident; OCR also stays resident across chunks unless a local LLM server needs the VRAM), `keep_all` (everything loaded).

Auto-selection uses `aggressive` with ≤8 GB system RAM, a CUDA card below 12 GB
that a managed local LLM server shares, or a CUDA card of 8 GB or less;
otherwise it uses `balanced`. A card that nothing in the run can load onto is
left out of the rule: no managed LLM server, an OCR route that starts no engine
(the text layer, a cloud vision backend or an OCR URL), and an install whose
onnxruntime has no CUDA provider and that has no torch. On Linux, system RAM is the machine's RAM or a
smaller cgroup memory limit (a container, or a batch job's allocation). With a cloud LLM and non-aggressive memory
mode, `PIPELINE_STREAM_BACKHALF=true` allows completed files' parsing,
extraction, enrichment, and export to overlap subsequent OCR work. In
`bibr batch`, `PIPELINE_OVERLAP_CHUNKS=true` (the default) also starts the
next chunk once a chunk has read its last page, so that chunk's last back
halves overlap the next chunk's reading too; at most two chunks are in flight
and they share the back-half limit. Managed
local LLMs retain the stage barrier for the OCR-to-LLM memory handoff.

### `bibr serve`

`bibr serve` runs the HTTP API (FastAPI under uvicorn) in one process and the
pipeline in one spawned inference worker (`bibr/serve/worker.py`).
Public multipart bodies never cross that process boundary. The request flow is:

```
POST /papers/extract
  -> API admission + explicit multipart bounds
     (one file, eleven unique options at most 64 bytes each)
  -> one multipart spool (at most 1 MiB in memory)
  -> owner-only disk file (50 MiB file limit; 51 MiB body envelope)
  -> leased UUID/size/SHA-256/options descriptor
  -> pipe to the inference worker
  -> worker verifies one read, deletes file, and runs the pipeline
```

A descriptor contains no file bytes and no filesystem path. The worker
answers each with the encoded result, or with the status and detail of an
`HTTPException`; any other worker error is logged there and answered with a
generic `500`.

| Component | Module | Purpose |
|---|---|---|
| `build_server()` | `bibr/serve/app.py` | Builds the FastAPI app, public multipart route, private descriptor dispatch, and owned upload lifecycle; `BibrServer.run()` binds, starts the worker and serves |
| `InferenceWorker` | `bibr/serve/worker.py` | Spawns the worker, dispatches descriptors to it, answers its waiters when it dies, and restarts or fail-stops |
| `UploadStore` / `InferenceDispatchTracker` | `bibr/serve/ingress.py` | Persists bounded uploads, queues opaque descriptors, and cleans files on consumption, cancellation, failure, or shutdown |
| `BibrPipelineAPI` | `bibr/serve/deployments/pipeline.py` | Main processing orchestrator |
| `LayoutDetector` | `bibr/serve/deployments/layout.py` | PP-DocLayoutV4 layout detection (GPU/CPU) |
| `SentenceSegmenter` | `bibr/serve/deployments/segmenter.py` | wtpsplit-lite sentence segmentation (GPU/CPU) |

Exactly one inference worker is pinned in `build_server()`, with no setting to
change it: another worker means another model copy (~1.5 GB RSS), CUDA context,
and `GpuBatcher`, so batches shrink as workers rise. Async I/O and the GPU
batchers provide concurrency within that one worker, and the heavy CPU stages
already use every core from one process — see
[Production deployment](deployment.md#why-there-is-no-worker-count-setting).
When the worker dies, the requests in flight on it are answered with a `503`
(`inference_worker_stopped`) at once; the server then stops for a supervisor to
restart (`PIPELINE_RESTART_WORKERS=false`, the default) or starts a new worker
(`true`).

Async jobs persist through the same upload store and submit the same descriptor
to the worker. The queue remains in the HTTP API process;
`JOBS_STORE=memory` keeps results there too, while `JOBS_STORE=redis` shares
status and results between replicas. The server pins exactly one API process
per instance, including with jobs disabled.
Upload leases keep queued and dispatched descriptors out of stale sweeping.

## Configuration

Settings are managed by `GlobalSettings` (`bibr/config.py`) using pydantic-settings.
Values are read from environment variables or a `.env` file. Each pipeline
owns a settings snapshot; per-run choices such as page range and reference
strategies travel through `RunConfig`, without changing process-global defaults.

Key settings:

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | LLM backend | `{{ default_llm_provider }}` |
| `LLM_MODEL` | LLM model name | `{{ default_llm_model }}` |
| `LLM_REASONING_EFFORT` | Default reasoning effort for OpenAI models | `minimal` |
| `LLM_REASONING_EFFORT_AUTHORS` | Reasoning effort override for author extraction | `low` |
| `LLM_REASONING_EFFORT_CITATIONS` | Reasoning effort override for citation resolution | `low` |
| `OCR_BACKEND` | OCR runtime selector/backend | `paddle` (a standard run with no OCR setting uses `text-layer`) |
| `OCR_BASE_URL` | Base URL for an external HTTP OCR server | `http://localhost:8080` |
| `CROSSREF_ENRICH` | Enable Crossref/resolver reference enrichment (per-run override: `--crossref`/`--no-crossref`, `chew(crossref=...)`, serve `crossref` field) | `false` |
| `EQUATION_EXTRACTION` | Extract inline statistical expressions into `stat` | `true` |
| `FIGURE_IMAGES` | Include figure images in output, as `data:` URIs | `false` |
| `REF_SEG_STRATEGY` | Reference segmentation strategy (`geom`, `region`, `llm`, or `crf`) | `geom` |
| `REF_PARSE_STRATEGY` | Reference parsing strategy (`ner`, `llm`, `llm-chunked`, `ref-llm`, or `off`) | `ner` |
| `REF_TRAINING_DATA_DIR` | Save raw bib text + LLM extracts (parser data); LLM segmentation spans in `segmentation/` subdir (segmenter data) | disabled |
| `ENVIRONMENT` | Runtime mode (`development`/`production`) | `development` |

For the complete reference, run `bibr config example --full` or see the
[Settings reference](../reference/settings.md).
